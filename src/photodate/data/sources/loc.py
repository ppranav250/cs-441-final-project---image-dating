"""Library of Congress (loc.gov) photo adapter.

Searches the loc.gov JSON API one **year** at a time, keeps only real
photographs whose catalogue date passes the label policy, downloads a modest
JPEG rendition and appends ``PhotoRecord`` rows to ``metadata/sources/loc.csv``.

API facts this module relies on (verified against https://www.loc.gov/apis/
and live responses, December 2026):

- ``/photos/?fo=json`` is the search endpoint for the "Photo, Print, Drawing"
  original format. ``dates=YYYY/YYYY`` restricts to items whose date overlaps
  that year; ``fa=online-format:image|access-restricted:false`` keeps items
  with a full-resolution image online; ``at=results,pagination`` trims the
  response; ``c`` is the page size and ``sp`` the 1-based page number.
- A search result already carries the full catalogue record under ``item``
  (date, genre, medium, rights, collection), so no per-item request is needed.
  That matters: the JSON API allows only **20 requests per minute** (exceeding
  it blocks the client for an hour), while the image host (tile.loc.gov)
  allows 150 per minute.
- ``item.date`` is a *normalised* year ("1925" for "[1925?]" or
  "1925 April."), so it hides the uncertainty markers the label policy needs.
  The verbatim MARC date lives in ``item.created_published_date`` (or, for
  some records, at the end of ``item.created_published``).
- ``image_url`` lists several renditions, most with a ``#h=..&w=..`` fragment
  giving their pixel size: Prints & Photographs items have ``_150px.jpg``,
  ``t.gif``, ``r.jpg`` (640 px long side) and ``v.jpg`` (1024 px); IIIF items
  have ``pct:12.5`` ... ``pct:100`` renditions. The archival TIFF is never
  listed there, so picking from this list never downloads a giant master.
- Under heavy load the API may answer 429 or an HTML CAPTCHA page even below
  the published rate; both are treated as "slow down", never retried hot.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import requests
from tqdm import tqdm

from photodate.config import DataConfig, LabelConfig
from photodate.data.dates import Rejection, YearLabel, label_from_string
from photodate.data.http import DownloadTooLargeError, PoliteSession
from photodate.data.images import ImageRejectedError, SavedImage, process_and_save
from photodate.data.schema import PhotoRecord, RecordWriter, make_photo_id
from photodate.logs import get_logger

log = get_logger(__name__)

SOURCE = "loc"

# --- loc.gov published limits (https://www.loc.gov/apis/json-and-yaml/working-within-limits/)
# These are properties of the provider, not tunables; the effective request
# interval is the slower of the configured interval and this limit with margin.
API_REQUESTS_PER_MINUTE = 20
IMAGE_REQUESTS_PER_MINUTE = 150
RATE_SAFETY = 0.85  # use at most 85% of a published limit

# --- request shape (API mechanics; does not change which photos are included)
SEARCH_PATH = "/photos/"
SEARCH_FACETS = "online-format:image|access-restricted:false"
# Latency is mostly per request (measured: 100 results in 10-20 s, 500 in ~8 s,
# ~3 MB), so big pages make the 20 req/min budget go much further. loc.gov
# recommends <= 1,000 per page.
PAGE_SIZE = 500
MAX_PAGE_FAILURES = 2  # consecutive failures of one page before a year is abandoned
BLOCK_BACKOFF_S = 60.0  # first pause after a 429/CAPTCHA; doubles each attempt
BLOCK_MAX_ATTEMPTS = 4  # ~7 min of patience, then stop cleanly (blocks last 1 h)
MAX_API_INTERVAL_S = 60.0  # adaptive slow-down never waits longer than this per request
MAX_CONSECUTIVE_IMAGE_BLOCKS = 5

# Search page caches are written under this name inside the cache directory.
_CACHE_SUFFIX = ".json.gz"


class LocBlockedError(RuntimeError):
    """loc.gov keeps answering 429 / CAPTCHA pages: stop and resume later."""


class FilterRejection(StrEnum):
    """Why a search result was dropped before its date was considered."""

    NO_ID = "no_item_id"
    RESTRICTED = "access_restricted"
    NOT_PHOTO = "not_photograph"
    NO_IMAGE = "no_suitable_image"


# ---------------------------------------------------------------------------
# Pure parsing: one search result -> candidate record
# ---------------------------------------------------------------------------

# Evidence that the catalogued object is a photograph (genre / medium text).
_PHOTO_RE = re.compile(
    r"negative|photograph|albumen|gelatin silver|silver gelatin|daguerreotype|ambrotype"
    r"|tintype|ferrotype|cyanotype|platinum print|salted paper|collodion|transparenc"
    r"|\bslides?\b|cartes? de visite|cabinet (?:card|photograph)|dry plate"
)
# Anything that makes the image not a single plain photograph: graphic arts,
# photomechanical reproductions (halftones, photochroms, postcards), hand
# colouring, stereo pairs (two side-by-side frames on a card or plate),
# printed trading/cigarette cards and motion-study grids. "Book
# illustrations" is deliberately *not* here: it also tags real albumen prints
# tipped into books (e.g. Gardner's Civil War sketch book); engraved
# illustrations already fail the photo-evidence test.
_NON_PHOTO_RE = re.compile(
    r"drawing|lithograph|engraving|etching|woodcut|poster|cartoon|caricature|\bmaps?\b"
    r"|painting|watercolor|gouache|photomechanical|photochrom|halftone|collotype"
    r"|post ?cards?|stereo|hand[- ]colou?red|hand[- ]tinted|motion stud|blueprint"
    r"|sketch|collage|letterpress|song sheet|broadside"
    # Photos mounted on printed advertising cards (Old Judge baseball cards).
    r"|baseball cards?|cigarette cards?|trading cards?"
    # Transliterated Russian media in World Digital Library records, which may
    # call a watercolour "1 photograph": akvarel' (watercolour), tush' (ink),
    # karandash (pencil), gravi͡ura (engraving), litografii͡a, maslo (oil).
    r"|akvarel|\btush|karandash|gravi|litograf|\bmaslo\b"
)
# Collections of graphic art (``partof`` names) never hold plain photographs,
# even when an item's medium says otherwise. Plain "prints" is not listed: it
# is in "Prints and Photographs Division".
_NON_PHOTO_COLLECTION_RE = re.compile(
    r"drawing|illustration|poster|cartoon|caricature|\bmaps?\b|graphic arts|fine prints"
    r"|lithograph|engraving|painting|watercolor|photochrom"
)
# Records describing several physical pieces ("5 photographs : color film
# negatives", "2 negatives") are strips, contact sheets or sets: one image file
# then shows several frames.
_MULTI_PIECE_RE = re.compile(
    r"(?:^|\|)\s*(?:[2-9]|\d{2,})\s+(?:photo|negative|print|slide|transparenc|daguerreotype"
    r"|ambrotype|tintype|item)"
)
# Photographs *of* artwork or documents are catalogued as negatives/prints but
# show no photographic scene; their titles usually say so.
_NON_PHOTO_TITLE_RE = re.compile(
    r"\b(?:painting|drawing|sketch|engraving|lithograph|etching|cartoon|caricature"
    r"|poster|illustration|maps?)\b|\bmap of\b",
)

_ITEM_ID_RE = re.compile(r"/item/([^?#]+?)/?$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_LOC_SUFFIX_RE = re.compile(r"\(library of congress\)", re.IGNORECASE)
_YEARISH_RE = re.compile(r"\d{4}")

# Umbrella groupings that say nothing about which collection an item is from.
_UMBRELLA_PARTOF = frozenset(
    {
        "catalog",
        "prints and photographs division",
        "prints & photographs online catalog (library of congress)",
        "library of congress online catalog",
        "american memory",
        "general collections",
        "world digital library",
        "meeting of frontiers",
    }
)
_GENERIC_GROUP_RE = re.compile(
    r"^(?:main-)?catalog(?:-split-\d+)?$|^paprika-|^prints-and-photographs-other$"
)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A search result that passed every metadata check; ready to download."""

    native_id: str
    photo_id: str
    title: str
    date_string: str
    label: YearLabel
    collection: str
    page_url: str
    image_url: str
    rights: str


def _texts(value: Any) -> list[str]:
    """Flatten a JSON field that may be a string, a list of strings, or absent."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return []


def _first_text(value: Any) -> str | None:
    texts = _texts(value)
    return texts[0] if texts else None


def native_item_id(result: dict[str, Any]) -> str | None:
    """The LoC item identifier, e.g. ``2016833508`` from ``.../item/2016833508/``.

    >>> native_item_id({"id": "http://www.loc.gov/item/2016833508/"})
    '2016833508'
    """
    for key in ("id", "url"):
        raw = result.get(key)
        if isinstance(raw, str) and (match := _ITEM_ID_RE.search(raw)):
            return match.group(1)
    return None


def raw_date_string(item: dict[str, Any]) -> str | None:
    """The most specific *verbatim* date text in a catalogue record.

    Order: ``created_published_date`` (the MARC date as transcribed),
    ``created_published`` (imprint, date at the end), then ``date`` (a
    normalised year, used only when nothing better exists). A field without a
    year in it (e.g. an imprint with no date) is skipped in favour of a later
    one; if no field has a year, the first non-empty one is returned so the
    rejection reason (``undated``, ``decade_only``...) stays informative.

    >>> raw_date_string({"date": "1925", "created_published_date": "[1925?]"})
    '[1925?]'
    >>> raw_date_string({"created_published": ["Moscow : Plakat"], "date": "1975"})
    '1975'
    """
    texts = [
        text
        for key in ("created_published_date", "created_published", "date")
        if (text := _first_text(item.get(key)))
    ]
    for text in texts:
        if _YEARISH_RE.search(text.replace("[", "").replace("]", "")):
            return text
    return texts[0] if texts else None


def _slugify(name: str) -> str:
    return _SLUG_RE.sub("-", _LOC_SUFFIX_RE.sub("", name).lower()).strip("-")


def collection_slug(result: dict[str, Any]) -> str:
    """Slug of the most specific collection an item belongs to.

    Prefers the Prints & Photographs ``item.part_of`` collection name, then
    ``item.source_collection``, then a specific loc.gov collection slug from
    ``group`` (e.g. ``stereograph-cards``), then the first specific ``partof``
    name. Umbrella groupings (``catalog``, division names) are never used.

    >>> collection_slug({"item": {"part_of": "Harris & Ewing photograph collection"}})
    'harris-ewing-photograph-collection'
    """
    item = result.get("item") or {}
    for key in ("part_of", "source_collection"):
        if name := _first_text(item.get(key)):
            return _slugify(name)
    for group in _texts(result.get("group")):
        if "-" in group and not _GENERIC_GROUP_RE.search(group):
            return group
    for name in _texts(result.get("partof")):
        if name.lower() not in _UMBRELLA_PARTOF:
            return _slugify(name)
    return "unknown"


def rights_text(result: dict[str, Any]) -> str:
    """The rights statement as published (advisory first; empty if none)."""
    item = result.get("item") or {}
    for value in (
        item.get("rights_advisory"),
        item.get("rights_information"),
        item.get("rights"),
        result.get("rights"),
    ):
        if texts := _texts(value):
            return " ".join(texts)
    return ""


def physical_description(item: dict[str, Any]) -> str:
    """Lower-cased genre + medium + format text used to classify the object."""
    parts: list[str] = []
    for key in ("genre", "medium", "mediums", "medium_brief"):
        parts.extend(_texts(item.get(key)))
    for fmt in item.get("formats") or []:
        if isinstance(fmt, dict):
            parts.extend(_texts(fmt.get("title")))
    return " | ".join(parts).lower()


def is_photograph(result: dict[str, Any]) -> bool:
    """True if the catalogue describes a single, plain photograph.

    Requires positive photographic evidence in genre/medium (so bare "print"
    records, which are usually lithographs, fail) and no graphic-art,
    photomechanical, hand-coloured or stereo marker, and a single physical
    piece; items in graphic-art collections and titles announcing a
    painting, drawing, map etc. (copy photographs of artwork) also fail.
    """
    item = result.get("item") or {}
    description = physical_description(item)
    if not _PHOTO_RE.search(description) or _NON_PHOTO_RE.search(description):
        return False
    if _MULTI_PIECE_RE.search(description):
        return False
    collections = [*_texts(result.get("partof")), *_texts(item.get("part_of"))]
    if any(_NON_PHOTO_COLLECTION_RE.search(name.lower()) for name in collections):
        return False
    title = (_first_text(item.get("title")) or _first_text(result.get("title")) or "").lower()
    return not _NON_PHOTO_TITLE_RE.search(title)


def rendition_size(url: str) -> tuple[int, int] | None:
    """``(width, height)`` from a loc.gov ``#h=..&w=..`` URL fragment, if present.

    >>> rendition_size("https://tile.loc.gov/x/07167r.jpg#h=640&w=523")
    (523, 640)
    """
    query = parse_qs(urlsplit(url).fragment)
    try:
        return int(query["w"][0]), int(query["h"][0])
    except (KeyError, ValueError, IndexError):
        return None


def pick_image_url(urls: list[str], min_short_side: int) -> str | None:
    """Smallest JPEG rendition whose short side is >= ``min_short_side``.

    Returns the URL without its size fragment, or ``None`` if no listed JPEG
    is big enough (we never upscale, and never fetch the archival TIFF).
    """
    best: tuple[int, str] | None = None
    for url in urls:
        parts = urlsplit(url)
        if not parts.path.lower().endswith((".jpg", ".jpeg")):
            continue
        size = rendition_size(url)
        if size is None or min(size) < min_short_side:
            continue
        area = size[0] * size[1]
        if best is None or area < best[0]:
            best = (area, urlunsplit(parts._replace(fragment="")))
    return best[1] if best else None


def parse_result(
    result: dict[str, Any], label_cfg: LabelConfig, min_short_side: int
) -> Candidate | Rejection | FilterRejection:
    """Turn one search result into a ``Candidate`` or the reason it was dropped.

    Checks run cheapest-first; the label comes only from
    ``photodate.data.dates.label_from_string`` so the policy lives in one place.
    """
    native_id = native_item_id(result)
    if native_id is None:
        return FilterRejection.NO_ID
    if result.get("access_restricted"):
        return FilterRejection.RESTRICTED
    if not is_photograph(result):
        return FilterRejection.NOT_PHOTO
    item = result.get("item") or {}
    date_string = raw_date_string(item)
    label, rejection = label_from_string(date_string, label_cfg)
    if label is None or date_string is None:
        return rejection or Rejection.EMPTY
    image_url = pick_image_url(_texts(result.get("image_url")), min_short_side)
    if image_url is None:
        return FilterRejection.NO_IMAGE
    title = _first_text(item.get("title")) or _first_text(result.get("title")) or ""
    return Candidate(
        native_id=native_id,
        photo_id=make_photo_id(SOURCE, native_id),
        title=title,
        date_string=date_string,
        label=label,
        collection=collection_slug(result),
        page_url=f"https://www.loc.gov/item/{native_id}/",
        image_url=image_url,
        rights=rights_text(result),
    )


# ---------------------------------------------------------------------------
# Search client with an on-disk page cache
# ---------------------------------------------------------------------------


def polite_interval(configured_s: float, requests_per_minute: int) -> float:
    """The slower of the configured interval and a published per-minute limit.

    >>> round(polite_interval(0.6, 20), 2)
    3.53
    """
    return max(configured_s, 60.0 / (requests_per_minute * RATE_SAFETY))


def search_params(year: int, page: int, page_size: int = PAGE_SIZE) -> dict[str, str]:
    """Query parameters for one page of photos dated to ``year``."""
    return {
        "fo": "json",
        "at": "results,pagination",
        "c": str(page_size),
        "sp": str(page),
        "dates": f"{year}/{year}",
        "fa": SEARCH_FACETS,
    }


@dataclass(frozen=True, slots=True)
class SearchPage:
    results: list[dict[str, Any]]
    has_next: bool
    total: int


class SearchCache:
    """Gzipped JSON responses keyed by request URL, written atomically."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, url: str) -> Path:
        return self.directory / (hashlib.sha256(url.encode()).hexdigest()[:24] + _CACHE_SUFFIX)

    def get(self, url: str) -> Any | None:
        path = self._path(url)
        if not path.exists():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError, EOFError):
            log.warning("discarding unreadable cache file %s", path.name)
            path.unlink(missing_ok=True)
            return None

    def put(self, url: str, data: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        dest = self._path(url)
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-", suffix=_CACHE_SUFFIX)
        try:
            with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as fh:
                json.dump(data, fh)
            Path(tmp).replace(dest)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def _looks_like_html(content_type: str | None, body: bytes) -> bool:
    """CAPTCHA / block pages come back as HTML where JSON or a JPEG was expected."""
    if content_type and "text/html" in content_type.lower():
        return True
    head = body[:64].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html"))


@dataclass
class ClientStats:
    api_requests: int = 0
    cache_hits: int = 0
    api_errors: int = 0
    block_events: int = 0


class LocSearchClient:
    """Fetches search pages politely, caching every successful response.

    The underlying ``PoliteSession`` already retries 429/5xx with backoff and
    honours ``Retry-After``. If loc.gov still answers 429 or a CAPTCHA page,
    this client doubles its request interval (adaptive slow-down), pauses for
    minutes, and finally raises ``LocBlockedError`` rather than hammering.
    """

    def __init__(self, session: PoliteSession, api_base: str, cache: SearchCache) -> None:
        self.session = session
        self.api_base = api_base.rstrip("/")
        self.cache = cache
        self.stats = ClientStats()

    def url_for(self, year: int, page: int) -> str:
        return f"{self.api_base}{SEARCH_PATH}?{urlencode(search_params(year, page))}"

    def search(self, year: int, page: int) -> SearchPage:
        url = self.url_for(year, page)
        data = self.cache.get(url)
        if data is not None:
            self.stats.cache_hits += 1
        else:
            data = self._fetch_json(url)
            self.cache.put(url, data)
        pagination = data.get("pagination") or {}
        results = [r for r in data.get("results") or [] if isinstance(r, dict)]
        return SearchPage(
            results=results,
            has_next=bool(pagination.get("next")) and bool(results),
            total=int(pagination.get("of") or 0),
        )

    def _fetch_json(self, url: str) -> Any:
        pause = BLOCK_BACKOFF_S
        for attempt in range(1, BLOCK_MAX_ATTEMPTS + 1):
            self.stats.api_requests += 1
            response = self.session.get(url)
            blocked = response.status_code == 429 or (
                response.ok and _looks_like_html(response.headers.get("Content-Type"), b"")
            )
            if not blocked:
                response.raise_for_status()
                return response.json()
            self.stats.block_events += 1
            self.session.min_interval_s = min(self.session.min_interval_s * 2, MAX_API_INTERVAL_S)
            log.warning(
                "loc.gov is throttling us (HTTP %s, attempt %d/%d); request interval now %.1f s",
                response.status_code,
                attempt,
                BLOCK_MAX_ATTEMPTS,
                self.session.min_interval_s,
            )
            if attempt < BLOCK_MAX_ATTEMPTS:
                log.warning("pausing %.0f s before retrying", pause)
                time.sleep(pause)
                pause *= 2
        raise LocBlockedError(f"loc.gov kept refusing {url}; re-run later to resume")


def decade_years(decade: int, label_cfg: LabelConfig) -> list[int]:
    """Years of ``decade`` inside the label range."""
    first = max(decade, label_cfg.min_year)
    last = min(decade + 9, label_cfg.max_year)
    return list(range(first, last + 1))


def iter_decade_results(client: LocSearchClient, years: list[int]) -> Iterator[dict[str, Any]]:
    """Search results for ``years``, interleaved one page per year at a time.

    Round-robin paging spreads candidates evenly over the decade's years and
    over whichever collections dominate each year. Pages are fetched lazily,
    so stopping iteration stops querying. A page that errors (e.g. a deep page
    timing out) is retried on the next pass; after ``MAX_PAGE_FAILURES``
    consecutive failures the year is abandoned. Throttling propagates as
    ``LocBlockedError``.
    """
    next_page = dict.fromkeys(years, 1)
    failures = dict.fromkeys(years, 0)
    while next_page:
        for year in list(next_page):
            page_no = next_page[year]
            try:
                page = client.search(year, page_no)
            except requests.RequestException as exc:
                client.stats.api_errors += 1
                failures[year] += 1
                if failures[year] >= MAX_PAGE_FAILURES:
                    log.warning("search %d p%d failed again (%s); giving up", year, page_no, exc)
                    del next_page[year]
                else:
                    log.warning("search %d p%d failed (%s); will retry", year, page_no, exc)
                continue
            failures[year] = 0
            if page_no == 1:
                log.debug("%d: %d search results", year, page.total)
            if page.has_next:
                next_page[year] = page_no + 1
            else:
                del next_page[year]
            yield from page.results


# ---------------------------------------------------------------------------
# Quotas and the download loop
# ---------------------------------------------------------------------------


class Admission(StrEnum):
    ACCEPT = "accept"
    DEFER = "defer"  # collection over its share; retried only if the decade runs short
    FULL = "full"
    NOT_SELECTED = "not_selected"


@dataclass
class DecadeQuota:
    """Per-decade targets with a soft per-collection share cap.

    Counts are "committed" photos: already on disk + saved this run + in flight.
    """

    target: int
    decades: frozenset[int]
    max_collection_share: float
    committed: Counter[int] = field(default_factory=Counter)
    by_collection: Counter[tuple[int, str]] = field(default_factory=Counter)

    @property
    def collection_cap(self) -> int:
        return max(1, math.ceil(self.target * self.max_collection_share))

    def is_full(self, decade: int) -> bool:
        return self.committed[decade] >= self.target

    def admit(self, decade: int, collection: str, *, enforce_share: bool = True) -> Admission:
        if decade not in self.decades:
            return Admission.NOT_SELECTED
        if self.is_full(decade):
            return Admission.FULL
        if enforce_share and self.by_collection[(decade, collection)] >= self.collection_cap:
            return Admission.DEFER
        return Admission.ACCEPT

    def commit(self, decade: int, collection: str) -> None:
        self.committed[decade] += 1
        self.by_collection[(decade, collection)] += 1

    def release(self, decade: int, collection: str) -> None:
        self.committed[decade] -= 1
        self.by_collection[(decade, collection)] -= 1


@dataclass
class RunStats:
    """Everything the run summary reports."""

    target_per_decade: int
    dry_run: bool
    existing: Counter[int] = field(default_factory=Counter)
    saved: Counter[int] = field(default_factory=Counter)
    saved_by_collection: Counter[str] = field(default_factory=Counter)
    results_seen: int = 0
    label_rejections: Counter[str] = field(default_factory=Counter)
    filter_rejections: Counter[str] = field(default_factory=Counter)
    image_rejections: Counter[str] = field(default_factory=Counter)
    skips: Counter[str] = field(default_factory=Counter)
    images_downloaded: int = 0
    bytes_downloaded: int = 0
    elapsed_s: float = 0.0
    status: str = "running"

    def to_dict(self, client: ClientStats, decades: list[int]) -> dict[str, Any]:
        per_decade = {
            str(d): {
                "existing": self.existing[d],
                "new": self.saved[d],
                "total": self.existing[d] + self.saved[d],
            }
            for d in decades
        }
        return {
            "source": SOURCE,
            "status": self.status,
            "dry_run": self.dry_run,
            "target_per_decade": self.target_per_decade,
            "elapsed_s": round(self.elapsed_s, 1),
            "per_decade": per_decade,
            "new_by_collection": dict(self.saved_by_collection.most_common()),
            "results_seen": self.results_seen,
            "label_rejections": dict(self.label_rejections.most_common()),
            "filter_rejections": dict(self.filter_rejections.most_common()),
            "image_rejections": dict(self.image_rejections.most_common()),
            "skips": dict(self.skips.most_common()),
            "api_requests": client.api_requests,
            "api_cache_hits": client.cache_hits,
            "api_errors": client.api_errors,
            "block_events": client.block_events,
            "images_downloaded": self.images_downloaded,
            "mb_downloaded": round(self.bytes_downloaded / 1e6, 1),
        }


@dataclass(frozen=True, slots=True)
class _Fetched:
    saved: SavedImage
    n_bytes: int


ImageFetcher = Callable[[str], bytes]


def make_image_fetcher(session: PoliteSession) -> ImageFetcher:
    """Download one rendition; a block page or persistent 429 raises ``LocBlockedError``."""

    def fetch(url: str) -> bytes:
        try:
            raw = session.get_bytes(url)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                raise LocBlockedError(f"image host kept answering 429 for {url}") from exc
            raise
        if _looks_like_html(None, raw):
            raise LocBlockedError(f"image host returned an HTML page for {url}")
        return raw

    return fetch


class LocDownloader:
    """Fills each decade up to its target from loc.gov search results.

    The main thread pages through search results and writes CSV rows; a small
    thread pool downloads and resizes images. ``RecordWriter`` is touched only
    from the main thread, and an image is written (atomically) before its CSV
    row, so an interruption can leave at most an orphan JPEG, which is simply
    re-downloaded and overwritten on the next run.
    """

    def __init__(
        self,
        *,
        cfg: DataConfig,
        client: LocSearchClient,
        fetch_image: ImageFetcher,
        writer: RecordWriter | None,
        image_path: Callable[[str], Path],
        existing_rows: list[dict[str, str]],
        decades: list[int],
        target: int,
        dry_run: bool = False,
        workers: int | None = None,
        max_collection_share: float | None = None,
        progress: bool = True,
    ) -> None:
        if writer is None and not dry_run:
            raise ValueError("a RecordWriter is required unless dry_run=True")
        self.cfg = cfg
        self.client = client
        self.fetch_image = fetch_image
        self.writer = writer
        self.image_path = image_path
        self.decades = sorted(decades)
        self.dry_run = dry_run
        # None -> the values in configs/data.yaml (sources.loc).
        workers = workers or cfg.sources.loc.image_workers
        if max_collection_share is None:
            max_collection_share = cfg.sources.loc.max_collection_share
        self.workers = workers
        self.max_inflight = workers * 12  # covers a ~10 s search request at image pace
        self.progress = progress
        self.quota = DecadeQuota(target, frozenset(decades), max_collection_share)
        self.stats = RunStats(target_per_decade=target, dry_run=dry_run)
        self.known_ids: set[str] = set()
        for row in existing_rows:
            self.known_ids.add(row["id"])
            decade = int(row["decade"])
            self.stats.existing[decade] += 1
            self.quota.commit(decade, row["collection"])
        self._seen: set[str] = set()
        self._inflight: dict[Future[_Fetched], Candidate] = {}
        self._bars: dict[int, tqdm[Any]] = {}
        self._image_blocks = 0

    # -- candidate stream ----------------------------------------------------

    def _parse_new(self, result: dict[str, Any]) -> Candidate | None:
        """Parse one result, counting why it is unusable or already handled."""
        self.stats.results_seen += 1
        parsed = parse_result(result, self.cfg.labels, self.cfg.images.min_source_short_side)
        if isinstance(parsed, Rejection):
            self.stats.label_rejections[parsed.value] += 1
        elif isinstance(parsed, FilterRejection):
            self.stats.filter_rejections[parsed.value] += 1
        elif parsed.photo_id in self.known_ids:
            self.stats.skips["already_saved"] += 1
        elif parsed.photo_id in self._seen:
            self.stats.skips["duplicate_result"] += 1
        else:
            return parsed
        return None

    def _candidates(self, decade: int) -> Iterator[tuple[Candidate, bool]]:
        """Admissible candidates for ``decade``; the flag says "ignore share cap".

        Candidates deferred by the collection share cap are replayed after the
        decade's search results are exhausted, so the cap shapes the mix but
        never leaves a decade short when the only remaining supply is capped.
        """
        deferred: dict[str, Candidate] = {}  # by id: range items recur across years
        years = decade_years(decade, self.cfg.labels)
        for result in iter_decade_results(self.client, years):
            parsed = self._parse_new(result)
            if parsed is None:
                continue
            admission = self.quota.admit(parsed.label.decade, parsed.collection)
            if admission is Admission.DEFER:
                # Not marked seen: if never replayed here, a later decade's
                # search can still pick it up.
                deferred.setdefault(parsed.photo_id, parsed)
                continue
            self._seen.add(parsed.photo_id)
            if admission is Admission.ACCEPT:
                yield parsed, False
            else:
                self.stats.skips[f"decade_{admission.value}"] += 1
            if self.quota.is_full(decade) and not self._inflight:
                return
        if deferred and not self.quota.is_full(decade):
            log.info(
                "%ds: replaying %d candidates held back by the collection cap",
                decade,
                len(deferred),
            )
        for candidate in deferred.values():
            if self.quota.is_full(decade) and not self._inflight:
                return
            if candidate.photo_id in self._seen or candidate.photo_id in self.known_ids:
                continue
            self._seen.add(candidate.photo_id)
            yield candidate, True

    # -- image work (runs in worker threads) ---------------------------------

    def _download(self, candidate: Candidate) -> _Fetched:
        raw = self.fetch_image(candidate.image_url)
        saved = process_and_save(raw, self.image_path(candidate.photo_id), self.cfg.images)
        return _Fetched(saved, len(raw))

    # -- bookkeeping (main thread only) --------------------------------------

    def _reap(self, futures: set[Future[_Fetched]]) -> None:
        for future in futures:
            candidate = self._inflight.pop(future)
            label = candidate.label
            try:
                fetched = future.result()
            except LocBlockedError:
                self.quota.release(label.decade, candidate.collection)
                self._image_blocks += 1
                if self._image_blocks >= MAX_CONSECUTIVE_IMAGE_BLOCKS:
                    raise
                log.warning("image host throttling (%d in a row)", self._image_blocks)
                continue
            except ImageRejectedError as exc:
                self._reject_image(candidate, exc.reason)
                continue
            except DownloadTooLargeError:
                self._reject_image(candidate, "too_large")
                continue
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "?"
                self._reject_image(candidate, f"http_{status}")
                continue
            except requests.RequestException:
                self._reject_image(candidate, "network_error")
                continue
            except Exception as exc:  # one bad file must not kill a multi-hour run
                log.warning("unexpected error for %s", candidate.page_url, exc_info=True)
                self._reject_image(candidate, f"error_{type(exc).__name__}")
                continue
            self._image_blocks = 0
            self._record(candidate, fetched)

    def _reject_image(self, candidate: Candidate, reason: str) -> None:
        self.quota.release(candidate.label.decade, candidate.collection)
        self.stats.image_rejections[reason] += 1
        log.debug("image rejected (%s): %s", reason, candidate.page_url)

    def _record(self, candidate: Candidate, fetched: _Fetched | None) -> None:
        label = candidate.label
        if fetched is not None:
            assert self.writer is not None
            saved = fetched.saved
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
            self.stats.images_downloaded += 1
            self.stats.bytes_downloaded += fetched.n_bytes
        self.known_ids.add(candidate.photo_id)
        self.stats.saved[label.decade] += 1
        self.stats.saved_by_collection[candidate.collection] += 1
        if bar := self._bars.get(label.decade):
            bar.update(1)

    def _wait_one(self) -> None:
        done, _ = wait(set(self._inflight), return_when=FIRST_COMPLETED)
        self._reap(done)

    # -- driver --------------------------------------------------------------

    def _fill_decade(self, decade: int, pool: ThreadPoolExecutor) -> None:
        for candidate, ignore_share in self._candidates(decade):
            label = candidate.label
            # Re-check: earlier submissions may have filled the decade or the
            # collection since this candidate was admitted.
            admission = self.quota.admit(
                label.decade, candidate.collection, enforce_share=not ignore_share
            )
            if admission is not Admission.ACCEPT:
                self.stats.skips[f"decade_{admission.value}"] += 1
                continue
            self.quota.commit(label.decade, candidate.collection)
            if self.dry_run:
                self._record(candidate, None)
                continue
            future = pool.submit(self._download, candidate)
            self._inflight[future] = candidate
            while len(self._inflight) >= self.max_inflight or (
                self._inflight and self.quota.is_full(decade)
            ):
                self._wait_one()
        while self._inflight:
            self._wait_one()

    def run(self) -> RunStats:
        """Fill every selected decade; always leaves CSV and images consistent."""
        start = time.monotonic()
        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="loc-img")
        try:
            for decade in self.decades:
                have = self.quota.committed[decade]
                if have >= self.quota.target:
                    log.info("%ds: already %d/%d, skipping", decade, have, self.quota.target)
                    continue
                log.info("%ds: %d/%d already saved; searching", decade, have, self.quota.target)
                with tqdm(
                    total=self.quota.target,
                    initial=have,
                    desc=f"loc {decade}s",
                    unit="img",
                    disable=not self.progress or None,
                    leave=True,
                ) as bar:
                    self._bars[decade] = bar
                    try:
                        self._fill_decade(decade, pool)
                    finally:
                        self._bars.pop(decade, None)
                got = self.quota.committed[decade]
                if got < self.quota.target:
                    log.warning("%ds: search exhausted at %d/%d", decade, got, self.quota.target)
            self.stats.status = "complete"
        except KeyboardInterrupt:
            self.stats.status = "interrupted"
            raise
        except LocBlockedError:
            self.stats.status = "blocked"
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            finished = {f for f in self._inflight if f.done() and not f.cancelled()}
            with contextlib.suppress(LocBlockedError):  # already stopping
                self._reap(finished)
            self._inflight.clear()
            self.stats.elapsed_s = time.monotonic() - start
        return self.stats


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_summary(summary: dict[str, Any]) -> str:
    """Human-readable table of a ``RunStats.to_dict`` summary."""
    lines = [
        f"LoC download {summary['status']}{' (dry run)' if summary['dry_run'] else ''}"
        f" in {summary['elapsed_s'] / 60:.1f} min; target {summary['target_per_decade']}/decade",
        "",
        f"{'decade':>8} {'existing':>9} {'new':>6} {'total':>6}",
    ]
    totals = Counter[str]()
    for decade, row in summary["per_decade"].items():
        lines.append(f"{decade + 's':>8} {row['existing']:>9} {row['new']:>6} {row['total']:>6}")
        totals.update(row)
    lines.append(f"{'all':>8} {totals['existing']:>9} {totals['new']:>6} {totals['total']:>6}")
    for key, heading in (
        ("label_rejections", "Date/label rejections"),
        ("filter_rejections", "Metadata filter rejections"),
        ("image_rejections", "Image rejections"),
        ("skips", "Skipped"),
    ):
        lines += ["", heading + ":"]
        counts = summary[key]
        lines += [f"  {reason:<24} {n:>7}" for reason, n in counts.items()] or ["  (none)"]
    lines += [
        "",
        f"results seen {summary['results_seen']}, API requests {summary['api_requests']} "
        f"(+{summary['api_cache_hits']} cached), images {summary['images_downloaded']} "
        f"({summary['mb_downloaded']} MB), throttle events {summary['block_events']}",
    ]
    return "\n".join(lines)


def write_json_atomic(data: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        Path(tmp).replace(dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
