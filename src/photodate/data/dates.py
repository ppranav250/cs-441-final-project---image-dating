"""Free-text date parsing and the labelling policy.

Two steps, deliberately separated:

1. ``parse_date_string`` turns a catalogue date string (``"1923"``,
   ``"between 1910 and 1915"``, ``"ca. 1900"``) into an inclusive year interval,
   or a rejection reason if the string is undated or vague.
2. ``label_from_interval`` applies the project's label policy to an interval:
   within ``[min_year, max_year]`` and span ``<= max_range_span`` -> label is
   the midpoint; otherwise rejected.

Source adapters that have *structured* dates (e.g. an API ``start``/``end``
field) may skip step 1, but every label must go through step 2 so the policy is
enforced in exactly one place.

Policy (logged in README "Data decisions"):
- Exact years and ranges are accepted; month/day detail is ignored.
- Approximate dates (``ca.``, ``circa``, ``about``, ``?``, ``~``) are vague and
  rejected: they carry no stated bound on the error.
- Decade-only dates (``1920s``, ``192-``, ``192X``) span 10 years and are rejected
  by the span rule.
- Square brackets (cataloguer-supplied date) are accepted unless the content is
  itself uncertain, e.g. ``[1923?]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from photodate.config import LabelConfig


class Rejection(StrEnum):
    """Why a date string or interval could not be turned into a label."""

    EMPTY = "empty"
    UNDATED = "undated"
    NO_YEAR = "no_year"
    APPROXIMATE = "approximate"
    DECADE_ONLY = "decade_only"
    SPAN_TOO_WIDE = "span_too_wide"
    OUT_OF_RANGE = "out_of_range"
    INVALID_INTERVAL = "invalid_interval"


@dataclass(frozen=True, slots=True)
class YearInterval:
    """Inclusive interval of candidate years."""

    start: int
    end: int

    @property
    def span(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class YearLabel:
    """Final training label for one photograph."""

    year_min: int
    year_max: int
    year: float  # midpoint; may be x.5 for even-width ranges
    decade: int


@dataclass(frozen=True, slots=True)
class ParseResult:
    interval: YearInterval | None
    rejection: Rejection | None

    @property
    def ok(self) -> bool:
        return self.interval is not None


# --- regular expressions ----------------------------------------------------

_YEAR = r"1[5-9]\d{2}|20\d{2}"
_YEAR_RE = re.compile(rf"(?<!\d)({_YEAR})(?!\d)")
_ISO_DATE_RE = re.compile(rf"(?<!\d)({_YEAR})-(\d{{2}})(?:-(\d{{2}}))?(?![\d])")
_SHORT_RANGE_RE = re.compile(rf"(?<!\d)({_YEAR})\s*[-/]\s*(\d{{2}})(?!\d)")
_UNDATED_RE = re.compile(r"\b(n\.\s?d\.?|undated|no date|unknown|date unknown|sans date|s\.d\.)")
_APPROX_RE = re.compile(
    r"(\bca\.?(?=\s|\d)|\bcirca\b|\bc\.\s*(?=\d)|\bapprox(?:\.|imately)?\b|\babout\b"
    r"|\baround\b|\bprobably\b|\bpossibly\b|\?|~)"
)
# "1920s", "1920's", "192-", "192X", "19th century", "early 1900s", and the
# Russian decade form "1870-e gg." (Latin or Cyrillic e, or transliterated kh)
_DECADE_RE = re.compile(
    r"(?<!\d)1[5-9]\d0'?s\b|(?<!\d)1[5-9]\d[-_xu](?![\d])|\bcentury\b|\bdecade\b"
    r"|(?<!\d)1[5-9]\d0-(?:e|\u0435|kh|\u0445)\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    # Brackets mark cataloguer-supplied dates; content is kept, brackets dropped.
    return re.sub(r"[\[\]]", "", text)


def parse_date_string(raw: str | None) -> ParseResult:
    """Parse a free-text date into an inclusive year interval.

    Examples
    --------
    >>> parse_date_string("1923").interval
    YearInterval(start=1923, end=1923)
    >>> parse_date_string("between 1910 and 1915").interval
    YearInterval(start=1910, end=1915)
    >>> parse_date_string("ca. 1900").rejection
    <Rejection.APPROXIMATE: 'approximate'>
    """
    if raw is None or not raw.strip():
        return ParseResult(None, Rejection.EMPTY)
    text = _normalise(raw)

    if _UNDATED_RE.search(text):
        return ParseResult(None, Rejection.UNDATED)
    if _APPROX_RE.search(text):
        return ParseResult(None, Rejection.APPROXIMATE)
    if _DECADE_RE.search(text):
        return ParseResult(None, Rejection.DECADE_ONLY)

    years: list[int] = []

    # ISO dates first so "1923-05-12" is not misread as the range 1923-1905.
    def _take_iso(match: re.Match[str]) -> str:
        years.append(int(match.group(1)))
        return " "

    remaining = _ISO_DATE_RE.sub(
        lambda m: _take_iso(m) if 1 <= int(m.group(2)) <= 12 else m.group(0), text
    )

    # Abbreviated ranges: "1910-15" -> 1910..1915 (only when the suffix is later).
    def _take_short_range(match: re.Match[str]) -> str:
        start = int(match.group(1))
        end = start - start % 100 + int(match.group(2))
        if end > start:
            years.extend((start, end))
            return " "
        return match.group(0)

    remaining = _SHORT_RANGE_RE.sub(_take_short_range, remaining)
    years.extend(int(y) for y in _YEAR_RE.findall(remaining))

    if not years:
        return ParseResult(None, Rejection.NO_YEAR)
    return ParseResult(YearInterval(min(years), max(years)), None)


def label_from_interval(
    interval: YearInterval, cfg: LabelConfig
) -> tuple[YearLabel | None, Rejection | None]:
    """Apply the label policy to a year interval."""
    if interval.end < interval.start:
        return None, Rejection.INVALID_INTERVAL
    if interval.span > cfg.max_range_span:
        return None, Rejection.SPAN_TOO_WIDE
    # The whole interval must be in scope; a range straddling a boundary
    # (e.g. 1858-1862) may describe an out-of-scope photograph.
    if interval.start < cfg.min_year or interval.end > cfg.max_year:
        return None, Rejection.OUT_OF_RANGE
    midpoint = (interval.start + interval.end) / 2
    decade = int(midpoint) - int(midpoint) % 10
    return YearLabel(interval.start, interval.end, midpoint, decade), None


def label_from_string(
    raw: str | None, cfg: LabelConfig
) -> tuple[YearLabel | None, Rejection | None]:
    """Convenience wrapper: ``parse_date_string`` then ``label_from_interval``."""
    parsed = parse_date_string(raw)
    if parsed.interval is None:
        return None, parsed.rejection
    return label_from_interval(parsed.interval, cfg)
