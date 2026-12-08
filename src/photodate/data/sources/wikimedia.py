"""Wikimedia Commons adapter: per-year photograph categories -> labelled thumbnails.

Discovery
---------
Commons sorts photographs by the year they were taken under
``Category:<YYYY> photographs`` (one per year, 1860-1999 all exist). Most files
sit in subcategories (``1923 photographs of France``, ``1923 photographs by
Agence Rol``, ``Photographs taken on 1923-06-05``, ...). For each year we walk
that tree breadth-first, lazily, to a bounded depth, and only follow a
subcategory whose title names that year and no other (keeps the walk on topic
and breaks the cycles Commons category graphs contain). Files are fetched with
one Action API request per page of a category::

    generator=categorymembers & gcmtype=file & prop=imageinfo
    & iiprop=url|size|mime|extmetadata & iiurlwidth=<standard width>

Categories are visited round-robin, one page each, so photos are spread across
categories; years are served lowest-count-first, so photos are spread across
the years of a decade.

Labels
------
The label is the category year, accepted only if the file's own date
(``extmetadata.DateTimeOriginal``, the ``date`` field of its description page)
agrees: either it has no year at all, or it parses (``photodate.data.dates``) to
an interval that passes the label policy *and* contains the category year.
Approximate, decade-only and explicitly undated file dates are rejected even when
the category is precise. ``extmetadata.DateTime`` is deliberately ignored: it is
the file's upload/modification timestamp, not the photo date.

Politeness (Wikimedia robot policy and API rate limits, checked December 2026)
---------------------------------------------------------------------------
* Action API: serial requests, at most 200 requests/minute for unauthenticated
  clients with a compliant User-Agent, ``maxlag=5``, back off on ``maxlag`` /
  ``ratelimited`` errors and HTTP 429, and pause 5 s after any request that took
  more than 1 s to serve.
* Media (``thumb.wikimedia.org`` / ``upload.wikimedia.org``): at most 2 concurrent
  requests and 25 Mbit/s; only *standard* thumbnail widths may be requested (the
  CDN rejects others since 2026). We use the thumbnail URL the API returns and,
  when a wider thumbnail is needed, swap its width for another standard width.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import logging
import os
import random
import re
import tempfile
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Final, Protocol
from urllib.parse import urlsplit, urlunsplit

import requests

from photodate import paths
from photodate.config import DataConfig, ImageConfig, LabelConfig, WikimediaConfig
from photodate.data.dates import (
    Rejection,
    YearInterval,
    YearLabel,
    label_from_interval,
    parse_date_string,
)
from photodate.data.http import DownloadTooLargeError, PoliteSession, build_user_agent
from photodate.data.images import ImageRejectedError, SavedImage, process_and_save
from photodate.data.schema import PhotoRecord, RecordWriter, iter_records, make_photo_id

log = logging.getLogger(__name__)

SOURCE: Final = "wikimedia"

# --- Wikimedia policy constants (not tunables) -------------------------------
# https://www.mediawiki.org/wiki/Common_thumbnail_sizes ($wgThumbnailSteps). The CDN
# refuses any other width for directly requested thumbnails (T414805).
STANDARD_THUMB_WIDTHS: Final[tuple[int, ...]] = (
    20,
    40,
    60,
    120,
    250,
    330,
    500,
    960,
    1280,
    1920,
    3840,
)
# https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits: 200 req/min for
# unauthenticated clients with a compliant User-Agent.
ACTION_API_MIN_INTERVAL_S: Final = 60 / 200
# https://wikitech.wikimedia.org/wiki/Robot_policy, "Media API rules".
MEDIA_MAX_CONCURRENCY: Final = 2
# Robot policy, "Action API rules": if a request takes > 1 s, wait 5 s.
SLOW_REQUEST_S: Final = 1.0
SLOW_REQUEST_PAUSE_S: Final = 5.0
# https://www.mediawiki.org/wiki/Manual:Maxlag_parameter (5 is the documented norm).
MAXLAG_S: Final = 5
DEFAULT_RETRY_AFTER_S: Final = 5.0
# A standard thumbnail is a few hundred kB; anything this big is not one.
MAX_THUMB_BYTES: Final = 20 * 1024 * 1024
# Upper bound on pages of one prop-continuation batch (guards against API loops).
_MAX_CONTINUATIONS: Final = 50

RASTER_MIME_TYPES: Final = frozenset({"image/jpeg", "image/png", "image/tiff", "image/webp"})
EXTMETADATA_FIELDS: Final = (
    "DateTimeOriginal",
    "ObjectName",
    "LicenseShortName",
    "UsageTerms",
    "Credit",
    "Categories",
)
_RETRYABLE_API_ERRORS: Final = frozenset({"maxlag", "ratelimited", "readonly"})
_BASE_PARAMS: Final[Mapping[str, str]] = {
    "action": "query",
    "format": "json",
    "formatversion": "2",
    "maxlag": str(MAXLAG_S),
}


@dataclass(frozen=True, slots=True)
class HarvestSettings:
    """Crawl knobs; values come from ``sources.wikimedia`` in configs/data.yaml."""

    max_depth: int  # category levels below Category:<YYYY> photographs
    page_size: int  # files per category visit (round-robin granularity)
    max_saved_per_category: int  # no single category dominates a year
    thumb_workers: int
    thumb_min_interval_s: float
    use_cache: bool = True

    @classmethod
    def from_config(cls, wm: WikimediaConfig, **overrides: Any) -> HarvestSettings:
        """Settings from the config, with any non-``None`` keyword overrides applied."""
        values: dict[str, Any] = {
            "max_depth": wm.max_depth,
            "page_size": wm.page_size,
            "max_saved_per_category": wm.max_saved_per_category,
            "thumb_workers": wm.thumb_workers,
            "thumb_min_interval_s": wm.thumb_min_interval_s,
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def __post_init__(self) -> None:
        if not 1 <= self.thumb_workers <= MEDIA_MAX_CONCURRENCY:
            raise ValueError(
                f"thumb_workers must be 1..{MEDIA_MAX_CONCURRENCY} (Wikimedia media policy)"
            )
        if not 1 <= self.page_size <= 500:
            raise ValueError("page_size must be 1..500 (API limit for non-bots)")
        if self.max_depth < 0 or self.max_saved_per_category < 1:
            raise ValueError("max_depth must be >= 0 and max_saved_per_category >= 1")
        if self.thumb_min_interval_s < 0:
            raise ValueError("thumb_min_interval_s must be >= 0")


# --- text helpers -----------------------------------------------------------

# Commons date templates append machine-readable data in a hidden element, e.g.
# '1923<div style="display: none;">date QS:P571,+1923-00-00T00:00:00Z/9</div>'.
_HIDDEN_RE = re.compile(r"<(div|span)\b[^>]*display\s*:\s*none[^>]*>.*?</\1\s*>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_YEAR_TOKEN_RE = re.compile(r"(?<!\d)(1[5-9]\d{2}|20\d{2})(?!\d)")


def strip_html(value: object) -> str:
    """Plain text of an extmetadata value: hidden elements and tags removed.

    >>> strip_html('1923<div style="display: none;">date QS:P571,+1923</div>')
    '1923'
    >>> strip_html("Taken in&nbsp;<b>May</b> 1923")
    'Taken in May 1923'
    """
    if value is None:
        return ""
    text = _HIDDEN_RE.sub(" ", str(value))
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def extmeta(info: Mapping[str, Any], key: str) -> str:
    """HTML-stripped ``extmetadata[key].value`` ('' if absent)."""
    entry = (info.get("extmetadata") or {}).get(key) or {}
    return strip_html(entry.get("value"))


def years_in(text: str) -> set[int]:
    """All four-digit years 1500-2099 mentioned in ``text``."""
    return {int(y) for y in _YEAR_TOKEN_RE.findall(text)}


def year_root_category(year: int) -> str:
    return f"Category:{year} photographs"


# --- filters ----------------------------------------------------------------
# Commons categories mostly describe what a photo *depicts* ("Advertisements in
# Paris", "Paintings in the Louvre" on a photo of a gallery), so category-based
# filters only use words that name a *medium* (plural, as categories are named),
# and title-based filters only phrases such as "painting by" / "map of". Missed
# reproductions of old objects are mostly caught by date reconciliation instead
# (a modern photo carries a modern date).

_COLORIZED_RE = re.compile(
    r"\b(?:colou?ri[sz](?:ed|ation|ing)|re-?colou?red|hand[- ]colou?red|hand[- ]tinted)\b",
    re.I,
)
_ALTERED_RE = re.compile(
    r"\b(?:ai[- ](?:generated|upscaled|enhanced|restored)|upscaled|deepfakes?)\b", re.I
)
_TITLE_NON_PHOTO_RE = re.compile(
    r"\b(?:(?:painting|drawing|sketch|engraving|lithograph|woodcut|watercolou?r|illustration"
    r"|poster|caricature|cartoon)s? (?:by|of)|maps? of|postage stamps?|screenshots?"
    r"|diagrams?)\b",
    re.I,
)
_CATEGORY_NON_PHOTO_RE = re.compile(
    r"\b(?:paintings|drawings|sketches|engravings|etchings|lithographs|woodcuts"
    r"|watercolou?rs|illustrations|maps|posters|postage stamps|caricatures|cartoons"
    r"|screenshots|diagrams|documents|manuscripts|banknotes|coins|logos|coats of arms"
    r"|photochroms?|infrared photographs|x-ray images|radiographs|micrographs"
    r"|satellite (?:images|photographs)|hubble)\b",
    re.I,
)
_MODERN_RE = re.compile(
    r"\b(?:museum exhibits?|exhibits? (?:in|at) (?:the )?[\w' -]*museum|on display"
    r"|displayed (?:in|at)|in (?:a )?(?:showcase|display case|vitrine)"
    r"|photographs? of (?:photographs?|paintings?))\b",
    re.I,
)
_LOC_RE = re.compile(r"library of congress|\bloc\.gov\b|\blccn", re.I)
# Per-year photo categories a file belongs to: "1923 photographs", "June 1923
# black and white photographs", "Photographs taken on 1923-06-05".
_YEAR_CATEGORY_RE = re.compile(
    r"^(?:[A-Za-z]+ )?(1[5-9]\d{2}|20\d{2}) (?:[^|]* )?photographs\b"
    r"|^photographs taken on (1[5-9]\d{2}|20\d{2})-",
    re.I,
)


def content_exclusion(title: str, categories: Iterable[str] = ()) -> str | None:
    """Reason a file is not a usable original photograph, from its title and
    categories (including the category it was found in); ``None`` if it passes.

    >>> content_exclusion("File:Paris 1923 (colorized).jpg")
    'colorized'
    >>> content_exclusion("File:X.jpg", ["1920s portrait paintings from Germany"])
    'non_photo'
    >>> content_exclusion("File:Etching and press class.jpg", ["1922 advertisements"]) is None
    True
    """
    cats = " | ".join(categories)
    both = f"{title} | {cats}"
    checks = (
        ("colorized", _COLORIZED_RE.search(both)),
        ("altered", _ALTERED_RE.search(both)),
        ("non_photo", _TITLE_NON_PHOTO_RE.search(title) or _CATEGORY_NON_PHOTO_RE.search(cats)),
        ("modern_reproduction", _MODERN_RE.search(both)),
    )
    return next((reason for reason, hit in checks if hit), None)


def is_loc_mirror(title: str, credit: str, categories: Iterable[str]) -> bool:
    """True if the file is a copy of a Library of Congress item (the LoC adapter
    collects those directly)."""
    return any(_LOC_RE.search(text) for text in (title, credit, *categories))


def category_years(categories: Iterable[str]) -> set[int]:
    """Years of the per-year photo categories among ``categories``."""
    years: set[int] = set()
    for cat in categories:
        match = _YEAR_CATEGORY_RE.search(cat.strip())
        if match:
            years.add(int(match.group(1) or match.group(2)))
    return years


def is_followable_category(title: str, year: int) -> bool:
    """Follow a subcategory only if it names exactly ``year`` and passes the
    content filters.

    >>> is_followable_category("Category:1923 photographs of France", 1923)
    True
    >>> is_followable_category("Category:Photographs by X (1920-1930)", 1923)
    False
    >>> is_followable_category("Category:Colorized 1923 photographs", 1923)
    False
    """
    return years_in(title) == {year} and content_exclusion("", [title]) is None


# --- dates ------------------------------------------------------------------

_FALLBACK_REJECTIONS: Final = frozenset({Rejection.EMPTY, Rejection.NO_YEAR})
# Commons appends upload timestamps to many date fields, e.g. "Taken in 1996
# 2 January 2006 (original upload date)"; they are not the photo date.
_UPLOAD_DATE_RE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}|\d{1,2} [^\W\d_]+ \d{4}|[^\W\d_]+ \d{1,2},? \d{4})"
    r"(?:,? \d{1,2}:\d{2}(?::\d{2})?)?\s*"
    r"\((?:(?:original |first )?upload(?:ed)? date|first version|last version)\)",
    re.I,
)


def without_upload_dates(text: str) -> str:
    """Drop upload/version timestamps from a Commons date field.

    >>> without_upload_dates("Taken in 1996 2 January 2006 (original upload date)")
    'Taken in 1996'
    """
    return _WS_RE.sub(" ", _UPLOAD_DATE_RE.sub(" ", text)).strip()


@dataclass(frozen=True, slots=True)
class DateDecision:
    label: YearLabel | None
    reason: str | None
    date_string: str
    category_only: bool = False  # True when the file itself states no year


def reconcile_date(raw: object, category_year: int, cfg: LabelConfig) -> DateDecision:
    """Combine a file's own date with the year of the category it was found in.

    * File date has no year (absent, only an upload timestamp, or e.g. a Japanese
      era date): label is the category year; ``date_string`` records the
      category and the file text.
    * File date is approximate / decade-only / undated: rejected with that reason.
    * File date is an interval that does not contain the category year:
      rejected as ``conflicting_dates``; one that does but fails the label policy
      (span > 5 years, out of range): rejected with the policy's reason.
    * Otherwise the label is the category year (the intersection of both
      statements), e.g. "Taken in 1923, published 1927" in 1923 -> 1923.

    Every label is produced by ``label_from_interval``.
    """
    text = strip_html(raw)
    parsed = parse_date_string(without_upload_dates(text))
    if parsed.interval is None:
        rejection = parsed.rejection or Rejection.EMPTY
        if rejection not in _FALLBACK_REJECTIONS:
            return DateDecision(None, rejection.value, text)
        category = year_root_category(category_year)
        date_string = f"{category}; file date: {text}" if text else category
        category_only = True
    else:
        if not parsed.interval.start <= category_year <= parsed.interval.end:
            return DateDecision(None, "conflicting_dates", text)
        _, rejection_or_none = label_from_interval(parsed.interval, cfg)
        if rejection_or_none is not None:
            return DateDecision(None, rejection_or_none.value, text)
        date_string = text
        category_only = False
    label, final_rejection = label_from_interval(YearInterval(category_year, category_year), cfg)
    if label is None:
        reason = final_rejection.value if final_rejection else Rejection.INVALID_INTERVAL.value
        return DateDecision(None, reason, text)
    return DateDecision(label, None, date_string, category_only)


# --- thumbnails -------------------------------------------------------------


def required_thumb_width(width: int, height: int, min_short_side: int) -> int | None:
    """Smallest standard thumbnail width whose short side is >= ``min_short_side``.

    MediaWiki scales height as ``round(height * w / width)``; flooring here keeps
    the guarantee conservative.

    >>> required_thumb_width(1745, 2192, 256)  # portrait
    330
    >>> required_thumb_width(6000, 4000, 256)  # 3:2 landscape
    500
    >>> required_thumb_width(4000, 1000, 256)  # 4:1 panorama
    1280
    """
    for step in STANDARD_THUMB_WIDTHS:
        if min(step, height * step // width) >= min_short_side:
            return step
    return None


def base_thumb_width(min_short_side: int) -> int:
    """The width requested in bulk via ``iiurlwidth``: enough for any portrait."""
    return next(w for w in STANDARD_THUMB_WIDTHS if w >= min_short_side)


def rescale_thumb_url(thumb_url: str, from_width: int, to_width: int) -> str | None:
    """Swap the ``<w>px-`` width of an API thumbnail URL for another standard one.

    Handles prefixes such as ``lossy-page1-330px-X.tif.jpg``. Returns ``None`` if
    the URL does not have the expected shape.

    >>> rescale_thumb_url("https://t.org/thumb/a/ab/X.jpg/330px-X.jpg?u=1", 330, 500)
    'https://t.org/thumb/a/ab/X.jpg/500px-X.jpg?u=1'
    """
    if to_width not in STANDARD_THUMB_WIDTHS:
        raise ValueError(f"{to_width}px is not a standard thumbnail width")
    parts = urlsplit(thumb_url)
    head, _, name = parts.path.rpartition("/")
    new_name, count = re.subn(rf"(^|-){from_width}px-", rf"\g<1>{to_width}px-", name, count=1)
    if count == 0 or "/thumb/" not in parts.path:
        return None
    return urlunsplit(parts._replace(path=f"{head}/{new_name}"))


def select_image_url(info: Mapping[str, Any], min_short_side: int) -> str | None:
    """The URL to download: the smallest standard thumbnail that keeps the short
    side >= ``min_short_side``, or the original if it is no wider than that."""
    width, height = int(info["width"]), int(info["height"])
    step = required_thumb_width(width, height, min_short_side)
    if step is None:
        return None
    if step >= width:
        return str(info["url"])  # small original: no larger thumbnail exists
    thumb_url, thumb_width = info.get("thumburl"), info.get("thumbwidth")
    if not thumb_url or not thumb_width:
        return None
    if step == int(thumb_width):
        return str(thumb_url)
    return rescale_thumb_url(str(thumb_url), int(thumb_width), step)


# --- one imageinfo page -> candidate -----------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """A labelled file that passed every metadata check and awaits download."""

    pageid: int
    photo_id: str
    title: str
    collection: str
    date_string: str
    label: YearLabel
    page_url: str
    image_url: str
    rights: str
    category_only_date: bool


@dataclass(frozen=True, slots=True)
class Rejected:
    reason: str


def file_categories(info: Mapping[str, Any]) -> list[str]:
    raw = extmeta(info, "Categories")
    return [c.strip().replace("_", " ") for c in raw.split("|") if c.strip()]


def rights_statement(info: Mapping[str, Any]) -> str:
    short, terms = extmeta(info, "LicenseShortName"), extmeta(info, "UsageTerms")
    if terms and terms.casefold() != short.casefold():
        return f"{short}; {terms}" if short else terms
    return short or "unknown"


def _screen(title: str, info: Mapping[str, Any], year: int, collection: str) -> str | None:
    """Metadata-only exclusions; returns a rejection reason or ``None``."""
    if info.get("mime") not in RASTER_MIME_TYPES:
        return "non_raster"
    cats = file_categories(info)
    if is_loc_mirror(title, extmeta(info, "Credit"), cats):
        return "loc_mirror"
    reason = content_exclusion(title, [collection, *cats])
    if reason is not None:
        return reason
    if category_years(cats) - {year}:
        return "conflicting_categories"
    return None


def _size_reason(width: int, height: int, cfg: ImageConfig) -> str | None:
    if min(width, height) < cfg.min_source_short_side:
        return "source_too_small"
    if max(width, height) / max(min(width, height), 1) > cfg.max_aspect_ratio:
        return "source_extreme_aspect"
    return None


def parse_file_page(
    page: Mapping[str, Any],
    *,
    year: int,
    collection: str,
    label_cfg: LabelConfig,
    image_cfg: ImageConfig,
) -> Candidate | Rejected:
    """Turn one ``query.pages[]`` entry (formatversion=2) into a candidate."""
    infos = page.get("imageinfo") or []
    if not infos or "width" not in infos[0]:
        return Rejected("no_imageinfo")
    info = infos[0]
    title = str(page["title"])
    reason = _screen(title, info, year, collection)
    if reason is not None:
        return Rejected(reason)
    raw_date = ((info.get("extmetadata") or {}).get("DateTimeOriginal") or {}).get("value")
    decision = reconcile_date(raw_date, year, label_cfg)
    if decision.label is None:
        return Rejected(decision.reason or "unlabelled")
    reason = _size_reason(int(info["width"]), int(info["height"]), image_cfg)
    if reason is not None:
        return Rejected(reason)
    image_url = select_image_url(info, image_cfg.min_source_short_side)
    if image_url is None:
        return Rejected("no_thumbnail")
    pageid = int(page["pageid"])
    name = extmeta(info, "ObjectName") or PurePosixPath(title.removeprefix("File:")).stem
    return Candidate(
        pageid=pageid,
        photo_id=make_photo_id(SOURCE, str(pageid)),
        title=name,
        collection=collection,
        date_string=decision.date_string,
        label=decision.label,
        page_url=str(info.get("descriptionurl") or ""),
        image_url=image_url,
        rights=rights_statement(info),
        category_only_date=decision.category_only,
    )


# --- Action API client --------------------------------------------------------


class _Response(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...

    @property
    def elapsed(self) -> Any: ...

    def json(self) -> Any: ...

    def raise_for_status(self) -> None: ...


class HttpGetter(Protocol):
    def get(self, url: str, **kwargs: Any) -> _Response: ...


class CommonsApiError(RuntimeError):
    def __init__(self, code: str, info: str = "") -> None:
        super().__init__(f"{code}: {info}" if info else code)
        self.code = code


@dataclass(slots=True)
class ApiStats:
    requests: int = 0
    cache_hits: int = 0
    slow_pauses: int = 0
    backoffs: int = 0


@dataclass(frozen=True, slots=True)
class CategoryInfo:
    title: str
    files: int
    subcats: int


def cache_key(params: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(dict(sorted(params.items()))).encode()).hexdigest()


class CommonsApi:
    """Serial MediaWiki Action API client with on-disk response cache.

    Responses are cached per exact parameter set (including continuation
    tokens), so a resumed crawl replays earlier pages without network traffic.
    """

    def __init__(
        self,
        session: HttpGetter,
        api_url: str,
        *,
        cache_dir: Path | None,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.session = session
        self.api_url = api_url
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.sleep = sleep
        self.stats = ApiStats()

    # cache ------------------------------------------------------------------
    def _cache_path(self, key: str) -> Path | None:
        return None if self.cache_dir is None else self.cache_dir / key[:2] / f"{key}.json.gz"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if path is None or not path.exists():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data: dict[str, Any] = json.load(fh)
        except (OSError, ValueError):
            log.warning("ignoring corrupt cache entry %s", path)
            return None
        return data

    def _cache_put(self, key: str, data: Mapping[str, Any]) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json.gz")
        try:
            with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as fh:
                json.dump(data, fh)
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # requests ---------------------------------------------------------------
    def request(self, params: Mapping[str, str]) -> dict[str, Any]:
        """One API call. Honours ``maxlag``/``ratelimited`` errors (HTTP 200 with
        an error body and ``Retry-After``) and pauses after slow responses."""
        full = {**_BASE_PARAMS, **params}
        key = cache_key(full)
        cached = self._cache_get(key)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached
        for attempt in range(self.max_retries + 1):
            response = self.session.get(self.api_url, params=full)
            self.stats.requests += 1
            response.raise_for_status()
            elapsed = getattr(response.elapsed, "total_seconds", lambda: 0.0)()
            if elapsed > SLOW_REQUEST_S:
                self.stats.slow_pauses += 1
                self.sleep(SLOW_REQUEST_PAUSE_S)
            data: dict[str, Any] = response.json()
            error = data.get("error")
            if error is None:
                for module, warning in (data.get("warnings") or {}).items():
                    log.debug("API warning (%s): %s", module, warning)
                self._cache_put(key, data)
                return data
            code = str(error.get("code", "unknown"))
            if code not in _RETRYABLE_API_ERRORS or attempt == self.max_retries:
                raise CommonsApiError(code, str(error.get("info", "")))
            delay = _retry_after(response.headers) * (attempt + 1)
            log.info("API %s; backing off %.0f s", code, delay)
            self.stats.backoffs += 1
            self.sleep(delay)
        raise CommonsApiError("retries_exhausted")  # pragma: no cover - loop always returns

    def fetch_batch(
        self, params: Mapping[str, str], cont: Mapping[str, str] | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, str] | None]:
        """One generator batch, merged across prop continuations.

        With ``generator=`` + ``prop=``, a response may hold only part of the
        props (``iicontinue``); the batch is complete when the response carries
        ``batchcomplete``, and its ``continue`` then points at the next batch.
        """
        pages: dict[int, dict[str, Any]] = {}
        current = dict(cont or {})
        for _ in range(_MAX_CONTINUATIONS):
            data = self.request({**params, **current})
            for page in (data.get("query") or {}).get("pages", []):
                merged = pages.setdefault(int(page.get("pageid", -len(pages) - 1)), {})
                for k, v in page.items():
                    merged.setdefault(k, v)
            next_cont = data.get("continue")
            if data.get("batchcomplete") or not next_cont:
                return list(pages.values()), dict(next_cont) if next_cont else None
            current = dict(next_cont)
        raise CommonsApiError("continuation_loop", str(params))

    def subcategories(self, title: str) -> list[CategoryInfo]:
        params = {
            "generator": "categorymembers",
            "gcmtitle": title,
            "gcmtype": "subcat",
            "gcmlimit": "max",
            "prop": "categoryinfo",
        }
        out: list[CategoryInfo] = []
        cont: dict[str, str] | None = None
        for _ in range(_MAX_CONTINUATIONS):
            pages, cont = self.fetch_batch(params, cont)
            for page in pages:
                info = page.get("categoryinfo") or {}
                out.append(
                    CategoryInfo(
                        str(page["title"]), int(info.get("files", 0)), int(info.get("subcats", 0))
                    )
                )
            if cont is None:
                break
        return sorted(out, key=lambda c: c.title)

    def file_page(
        self, title: str, *, limit: int, thumb_width: int, cont: Mapping[str, str] | None
    ) -> tuple[list[dict[str, Any]], dict[str, str] | None]:
        params = {
            "generator": "categorymembers",
            "gcmtitle": title,
            "gcmtype": "file",
            "gcmlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": str(thumb_width),
            "iiextmetadatalanguage": "en",
            "iiextmetadatafilter": "|".join(EXTMETADATA_FIELDS),
        }
        pages, next_cont = self.fetch_batch(params, cont)
        pages.sort(key=lambda p: str(p.get("title", "")))
        return pages, next_cont


def _retry_after(headers: Mapping[str, str]) -> float:
    try:
        return max(float(headers.get("Retry-After", DEFAULT_RETRY_AFTER_S)), 1.0)
    except ValueError:
        return DEFAULT_RETRY_AFTER_S


# --- harvesting ---------------------------------------------------------------


@dataclass(slots=True)
class CategoryStream:
    """A category being paged through, round-robin with its siblings."""

    title: str
    depth: int
    has_files: bool = True
    has_subcats: bool = True
    expanded: bool = False
    cont: dict[str, str] | None = None

    @property
    def collection(self) -> str:
        return self.title.removeprefix("Category:")


@dataclass(slots=True)
class YearState:
    year: int
    queue: deque[CategoryStream]
    visited: set[str]
    buffer: deque[Candidate] = field(default_factory=deque)
    saved: int = 0
    inflight: int = 0

    @classmethod
    def start(cls, year: int, saved: int = 0) -> YearState:
        root = year_root_category(year)
        return cls(year, deque([CategoryStream(root, 0)]), {root}, saved=saved)

    @property
    def load(self) -> int:
        return self.saved + self.inflight

    @property
    def exhausted(self) -> bool:
        return not self.queue and not self.buffer


@dataclass(slots=True)
class HarvestStats:
    target_per_decade: int = 0
    decades: list[int] = field(default_factory=list)
    saved_existing: Counter[int] = field(default_factory=Counter)  # by decade
    saved_new: Counter[int] = field(default_factory=Counter)  # by decade
    saved_by_year: Counter[int] = field(default_factory=Counter)  # total, by year
    rejections: Counter[str] = field(default_factory=Counter)
    image_rejections: Counter[str] = field(default_factory=Counter)
    candidates: int = 0
    duplicates: int = 0
    skipped_existing: int = 0
    category_cap_skips: int = 0
    category_only_dates: int = 0
    categories_expanded: int = 0
    file_pages: int = 0
    api_errors: int = 0
    thumbs_downloaded: int = 0
    thumb_bytes: int = 0
    exhausted_decades: list[int] = field(default_factory=list)
    interrupted: bool = False
    dry_run: bool = False
    elapsed_s: float = 0.0
    api: ApiStats = field(default_factory=ApiStats)

    def saved_total(self, decade: int) -> int:
        return self.saved_existing[decade] + self.saved_new[decade]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": SOURCE,
            "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "dry_run": self.dry_run,
            "interrupted": self.interrupted,
            "elapsed_s": round(self.elapsed_s, 1),
            "target_per_decade": self.target_per_decade,
            "decades": {
                str(d): {
                    "saved_total": self.saved_total(d),
                    "saved_this_run": self.saved_new[d],
                    "exhausted": d in self.exhausted_decades,
                    "by_year": {
                        str(y): self.saved_by_year[y]
                        for y in range(d, d + 10)
                        if y in self.saved_by_year
                    },
                }
                for d in self.decades
            },
            "this_run": {
                "candidates": self.candidates,
                "duplicates": self.duplicates,
                "skipped_existing": self.skipped_existing,
                "category_cap_skips": self.category_cap_skips,
                "category_only_dates": self.category_only_dates,
                "categories_expanded": self.categories_expanded,
                "file_pages": self.file_pages,
                "api_errors": self.api_errors,
                "thumbs_downloaded": self.thumbs_downloaded,
                "thumb_megabytes": round(self.thumb_bytes / 1e6, 1),
                "rejections": dict(self.rejections.most_common()),
                "image_rejections": dict(self.image_rejections.most_common()),
                "api": {
                    "requests": self.api.requests,
                    "cache_hits": self.api.cache_hits,
                    "slow_pauses": self.api.slow_pauses,
                    "backoffs": self.api.backoffs,
                },
            },
        }


def download_and_save(
    media: PoliteSession, candidate: Candidate, cfg: ImageConfig
) -> tuple[SavedImage, int]:
    """Worker: fetch the thumbnail and save the processed JPEG atomically."""
    raw = media.get_bytes(candidate.image_url, max_bytes=MAX_THUMB_BYTES)
    saved = process_and_save(raw, paths.image_path(SOURCE, candidate.photo_id), cfg)
    return saved, len(raw)


def _failure_reason(exc: BaseException) -> str:
    if isinstance(exc, ImageRejectedError):
        return exc.reason
    if isinstance(exc, DownloadTooLargeError):
        return "too_large"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"http_{exc.response.status_code}"
    if isinstance(exc, requests.RequestException):
        return "network_error"
    return type(exc).__name__


class WikimediaHarvester:
    """Fills each decade up to a target, spread across years and categories.

    The main thread does all Action API traffic (serially, as the policy asks)
    and writes CSV rows; a pool of at most two workers downloads thumbnails. A
    CSV row is written only after its JPEG is safely on disk, so an interrupted
    run never leaves a row without an image.
    """

    def __init__(
        self,
        cfg: DataConfig,
        settings: HarvestSettings,
        api: CommonsApi,
        *,
        media: PoliteSession | None,
        writer: RecordWriter | None,
        existing_rows: Iterable[Mapping[str, str]] = (),
    ) -> None:
        if (media is None) != (writer is None):
            raise ValueError("pass both media and writer, or neither (dry run)")
        self.cfg = cfg
        self.settings = settings
        self.api = api
        self.media = media
        self.writer = writer
        self.dry_run = writer is None
        self.thumb_width = base_thumb_width(cfg.images.min_source_short_side)
        self.stats = HarvestStats(dry_run=self.dry_run, api=api.stats)
        self._existing_ids: set[str] = set(writer.existing_ids) if writer else set()
        self._existing_by_year: Counter[int] = Counter()
        self._category_load: Counter[str] = Counter()
        for row in existing_rows:
            self._existing_ids.add(row["id"])
            self._existing_by_year[int(float(row["year"]))] += 1
            self.stats.saved_existing[int(row["decade"])] += 1
            self._category_load[row["collection"]] += 1
        self.stats.saved_by_year.update(self._existing_by_year)
        self._seen: set[int] = set()
        self._inflight: dict[Future[tuple[SavedImage, int]], tuple[Candidate, YearState]] = {}
        self._executor: ThreadPoolExecutor | None = None

    # public -------------------------------------------------------------------
    def run(self, decades: Sequence[int], target: int) -> HarvestStats:
        self.stats.decades = list(decades)
        self.stats.target_per_decade = target
        if not self.dry_run:
            self._executor = ThreadPoolExecutor(
                max_workers=self.settings.thumb_workers, thread_name_prefix="thumb"
            )
        try:
            for decade in decades:
                self._run_decade(decade, target)
        except KeyboardInterrupt:
            self.stats.interrupted = True
            log.warning("interrupted: finishing in-flight downloads, then stopping")
            raise
        finally:
            self._shutdown()
        return self.stats

    # decade loop --------------------------------------------------------------
    def _run_decade(self, decade: int, target: int) -> None:
        lc = self.cfg.labels
        states = [
            YearState.start(y, self._existing_by_year[y])
            for y in range(decade, decade + 10)
            if lc.min_year <= y <= lc.max_year
        ]
        log.info(
            "decade %ds: %d already saved, target %d", decade, sum(s.saved for s in states), target
        )
        while True:
            self._collect(block=False)
            if sum(s.load for s in states) >= target:
                if not self._inflight:
                    break
                self._collect(block=True)
                continue
            active = [s for s in states if not s.exhausted]
            if not active:
                if not self._inflight:
                    self.stats.exhausted_decades.append(decade)
                    log.warning("decade %ds exhausted below target", decade)
                    break
                self._collect(block=True)
                continue
            state = min(active, key=lambda s: (s.load, s.year))
            if state.buffer:
                self._submit(state.buffer.popleft(), state)
            else:
                self._step(state)
        log.info(
            "decade %ds done: %d saved (%s)",
            decade,
            sum(s.saved for s in states),
            ", ".join(f"{s.year}:{s.saved}" for s in states),
        )

    def _step(self, state: YearState) -> None:
        """Visit the next category of a year: expand it once, take one page."""
        stream = state.queue.popleft()
        try:
            if (
                not stream.expanded
                and stream.has_subcats
                and stream.depth < self.settings.max_depth
            ):
                self._expand(stream, state)
            if stream.has_files and self._category_load[stream.collection] < self._cap:
                pages, cont = self.api.file_page(
                    stream.title,
                    limit=self.settings.page_size,
                    thumb_width=self.thumb_width,
                    cont=stream.cont,
                )
                self.stats.file_pages += 1
                for page in pages:
                    self._consider(page, state, stream)
                if cont is not None:
                    stream.cont = cont
                    state.queue.append(stream)
        except CommonsApiError as exc:
            self.stats.api_errors += 1
            log.warning("skipping %s after API error: %s", stream.title, exc)

    def _expand(self, stream: CategoryStream, state: YearState) -> None:
        stream.expanded = True
        self.stats.categories_expanded += 1
        subcats = self.api.subcategories(stream.title)
        # Seeded shuffle: siblings are visited in a reproducible but not
        # alphabetical order (which would always favour e.g. "aerial photographs").
        random.Random(f"{self.cfg.seed}:{stream.title}").shuffle(subcats)
        for sub in subcats:
            if sub.title in state.visited:
                continue
            state.visited.add(sub.title)
            if (sub.files or sub.subcats) and is_followable_category(sub.title, state.year):
                state.queue.append(
                    CategoryStream(
                        sub.title,
                        stream.depth + 1,
                        has_files=sub.files > 0,
                        has_subcats=sub.subcats > 0,
                    )
                )

    def _consider(self, page: Mapping[str, Any], state: YearState, stream: CategoryStream) -> None:
        if "pageid" not in page or page.get("missing"):
            return
        pageid = int(page["pageid"])
        if pageid in self._seen:
            self.stats.duplicates += 1
            return
        self._seen.add(pageid)
        if make_photo_id(SOURCE, str(pageid)) in self._existing_ids:
            self.stats.skipped_existing += 1
            return
        result = parse_file_page(
            page,
            year=state.year,
            collection=stream.collection,
            label_cfg=self.cfg.labels,
            image_cfg=self.cfg.images,
        )
        if isinstance(result, Rejected):
            self.stats.rejections[result.reason] += 1
            log.debug("reject %s: %s", page.get("title"), result.reason)
            return
        self.stats.candidates += 1
        state.buffer.append(result)

    # downloads ----------------------------------------------------------------
    @property
    def _cap(self) -> int:
        return self.settings.max_saved_per_category

    @property
    def _max_inflight(self) -> int:
        return 2 * self.settings.thumb_workers  # keep workers busy during API calls

    def _submit(self, candidate: Candidate, state: YearState) -> None:
        if self._category_load[candidate.collection] >= self._cap:
            self.stats.category_cap_skips += 1
            return
        if candidate.category_only_date:
            self.stats.category_only_dates += 1
        self._category_load[candidate.collection] += 1
        if self._executor is None or self.media is None:  # dry run
            self._record_success(candidate, state)
            return
        while len(self._inflight) >= self._max_inflight:
            self._collect(block=True)
        future = self._executor.submit(download_and_save, self.media, candidate, self.cfg.images)
        self._inflight[future] = (candidate, state)
        state.inflight += 1

    def _collect(self, *, block: bool) -> None:
        if not self._inflight:
            return
        done, _ = wait(
            list(self._inflight), timeout=None if block else 0, return_when=FIRST_COMPLETED
        )
        for future in done:
            self._finish(future)

    def _finish(self, future: Future[tuple[SavedImage, int]]) -> None:
        candidate, state = self._inflight.pop(future)
        state.inflight -= 1
        if future.cancelled():
            self._category_load[candidate.collection] -= 1
            return
        exc = future.exception()
        if exc is not None:
            reason = _failure_reason(exc)
            self.stats.image_rejections[reason] += 1
            self._category_load[candidate.collection] -= 1
            log.debug("image %s rejected: %s", candidate.image_url, exc)
            return
        saved, nbytes = future.result()
        self.stats.thumbs_downloaded += 1
        self.stats.thumb_bytes += nbytes
        self._record_success(candidate, state, saved)

    def _record_success(
        self, candidate: Candidate, state: YearState, saved: SavedImage | None = None
    ) -> None:
        label = candidate.label
        if saved is not None and self.writer is not None:
            self.writer.write(
                PhotoRecord(
                    id=candidate.photo_id,
                    source=SOURCE,
                    collection=candidate.collection,
                    title=candidate.title,
                    date_string=candidate.date_string,
                    year_min=label.year_min,
                    year_max=label.year_max,
                    year=label.year,
                    decade=label.decade,
                    page_url=candidate.page_url,
                    image_url=candidate.image_url,
                    rights=candidate.rights,
                    width=saved.width,
                    height=saved.height,
                    source_width=saved.source_width,
                    source_height=saved.source_height,
                    sha256=saved.sha256,
                    downloaded_at=PhotoRecord.now(),
                )
            )
        state.saved += 1
        self.stats.saved_new[label.decade] += 1
        self.stats.saved_by_year[state.year] += 1
        total_new = sum(self.stats.saved_new.values())
        if total_new % 100 == 0:
            log.info(
                "saved %d new (%ds: %d); API requests %d, cache hits %d",
                total_new,
                label.decade,
                self.stats.saved_total(label.decade),
                self.api.stats.requests,
                self.api.stats.cache_hits,
            )

    def _shutdown(self) -> None:
        if self._executor is None:
            return
        self._executor.shutdown(wait=True, cancel_futures=True)
        for future in list(self._inflight):
            self._finish(future)
        self._executor = None


# --- entry point used by scripts/02_download_wikimedia.py ----------------------


def open_sessions(
    cfg: DataConfig, settings: HarvestSettings
) -> tuple[PoliteSession, PoliteSession]:
    """(Action API session, media session) with separate throttles.

    The API interval never goes below the published 200 requests/minute.
    """
    wm = cfg.sources.wikimedia
    if wm.min_interval_s < ACTION_API_MIN_INTERVAL_S:
        log.warning(
            "sources.wikimedia.min_interval_s=%.2f is below the Wikimedia limit of "
            "200 req/min; using %.2f s",
            wm.min_interval_s,
            ACTION_API_MIN_INTERVAL_S,
        )

    def session(min_interval_s: float, pool_size: int) -> PoliteSession:
        return PoliteSession(
            user_agent=build_user_agent(str(wm.contact_url)),
            min_interval_s=min_interval_s,
            timeout_s=cfg.download.http_timeout_s,
            max_retries=cfg.download.max_retries,
            backoff_factor=cfg.download.backoff_factor,
            pool_size=pool_size,
        )

    api = session(max(wm.min_interval_s, ACTION_API_MIN_INTERVAL_S), 1)
    media = session(settings.thumb_min_interval_s, settings.thumb_workers)
    return api, media


def run_download(
    cfg: DataConfig,
    settings: HarvestSettings,
    *,
    decades: Sequence[int],
    target: int,
    dry_run: bool,
    csv_path: Path,
) -> HarvestStats:
    """Run the crawl. Ctrl-C or a persistent HTTP failure returns partial stats
    with ``interrupted=True``; everything saved so far is consistent on disk."""
    started = time.monotonic()
    api_session, media_session = open_sessions(cfg, settings)
    cache_dir = paths.CACHE_DIR / SOURCE if settings.use_cache else None
    api = CommonsApi(
        api_session,
        str(cfg.sources.wikimedia.api_base),
        cache_dir=cache_dir,
        max_retries=cfg.download.max_retries,
    )
    existing_rows = _read_rows(csv_path)
    writer = None if dry_run else RecordWriter(csv_path)
    harvester = WikimediaHarvester(
        cfg,
        settings,
        api,
        media=None if dry_run else media_session,
        writer=writer,
        existing_rows=existing_rows,
    )
    try:
        harvester.run(decades, target)
    except KeyboardInterrupt:
        pass  # stats.interrupted is set; state on disk is consistent
    except requests.RequestException as exc:
        # Persistent HTTP failure (e.g. 429 after all retries): stop politely and
        # keep what was saved; a later run resumes from the CSV and cache.
        log.error("stopping after HTTP failure: %s", exc)
        harvester.stats.interrupted = True
    finally:
        if writer is not None:
            writer.close()
        api_session.close()
        media_session.close()
    harvester.stats.elapsed_s = time.monotonic() - started
    return harvester.stats


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    return list(iter_records(csv_path))


def format_summary(stats: HarvestStats) -> str:
    """Human-readable end-of-run table."""
    lines = [f"Wikimedia Commons download{' (DRY RUN)' if stats.dry_run else ''}", ""]
    lines.append(f"{'decade':>8} {'existing':>9} {'new':>6} {'total':>6} {'target':>7}  note")
    for d in stats.decades:
        note = "exhausted" if d in stats.exhausted_decades else ""
        lines.append(
            f"{d:>7}s {stats.saved_existing[d]:>9} {stats.saved_new[d]:>6} "
            f"{stats.saved_total(d):>6} {stats.target_per_decade:>7}  {note}"
        )
    lines.append(
        f"{'all':>8} {sum(stats.saved_existing[d] for d in stats.decades):>9} "
        f"{sum(stats.saved_new.values()):>6} {sum(stats.saved_total(d) for d in stats.decades):>6}"
    )
    lines += ["", f"passed metadata checks: {stats.candidates}", "rejections (metadata):"]
    lines += [f"  {k:<28} {v:>7}" for k, v in stats.rejections.most_common()]
    lines.append("image rejections (after download):")
    lines += [f"  {k:<28} {v:>7}" for k, v in stats.image_rejections.most_common()] or ["  none"]
    lines += [
        "",
        f"labels from category only (file had no year): {stats.category_only_dates}",
        f"duplicates across categories: {stats.duplicates}; already in CSV: "
        f"{stats.skipped_existing}; category-cap skips: {stats.category_cap_skips}",
        f"API: {stats.api.requests} requests, {stats.api.cache_hits} cache hits, "
        f"{stats.api.slow_pauses} slow pauses, {stats.api.backoffs} backoffs, "
        f"{stats.api_errors} errors",
        f"thumbnails: {stats.thumbs_downloaded} ({stats.thumb_bytes / 1e6:.1f} MB)",
        f"elapsed: {stats.elapsed_s / 60:.1f} min{' (INTERRUPTED)' if stats.interrupted else ''}",
    ]
    return "\n".join(lines)
