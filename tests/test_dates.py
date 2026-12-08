import pytest

from photodate.config import LabelConfig, load_data_config
from photodate.data.dates import (
    Rejection,
    YearInterval,
    label_from_interval,
    label_from_string,
    parse_date_string,
)

CFG = LabelConfig(min_year=1860, max_year=1999, max_range_span=5)


@pytest.mark.parametrize(
    ("raw", "start", "end"),
    [
        ("1923", 1923, 1923),
        ("[1923]", 1923, 1923),
        ("1923 May 4", 1923, 1923),
        ("May 12, 1923", 1923, 1923),
        ("1923-05-12", 1923, 1923),
        ("1923-05", 1923, 1923),
        ("1910-12", 1910, 1910),  # ISO year-month, not 1910-1912
        ("1910-15", 1910, 1915),
        ("1910–1915", 1910, 1915),
        ("between 1910 and 1915", 1910, 1915),
        ("1910 or 1911", 1910, 1911),
        ("1923-1925", 1923, 1925),
        ("1923, printed 1950", 1923, 1950),
        ("1899-1901", 1899, 1901),
        ("1920-early spring", 1920, 1920),
    ],
)
def test_parse_accepts(raw: str, start: int, end: int) -> None:
    result = parse_date_string(raw)
    assert result.ok, result.rejection
    assert result.interval == YearInterval(start, end)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (None, Rejection.EMPTY),
        ("   ", Rejection.EMPTY),
        ("n.d.", Rejection.UNDATED),
        ("Undated", Rejection.UNDATED),
        ("ca. 1900", Rejection.APPROXIMATE),
        ("circa 1900", Rejection.APPROXIMATE),
        ("c. 1900", Rejection.APPROXIMATE),
        ("[1923?]", Rejection.APPROXIMATE),
        ("about 1915", Rejection.APPROXIMATE),
        ("1920s", Rejection.DECADE_ONLY),
        ("192-", Rejection.DECADE_ONLY),
        ("192X", Rejection.DECADE_ONLY),
        ("19th century", Rejection.DECADE_ONLY),
        ("1870-e gg.", Rejection.DECADE_ONLY),
        ("1870-\u0435 \u0433\u0433.", Rejection.DECADE_ONLY),
        ("1880-kh godov", Rejection.DECADE_ONLY),
        ("Spring", Rejection.NO_YEAR),
    ],
)
def test_parse_rejects(raw: str | None, reason: Rejection) -> None:
    result = parse_date_string(raw)
    assert not result.ok
    assert result.rejection is reason


def test_place_names_are_not_mistaken_for_circa() -> None:
    assert parse_date_string("Jamaica, 1923").interval == YearInterval(1923, 1923)


@pytest.mark.parametrize(
    ("interval", "year", "decade"),
    [
        (YearInterval(1923, 1923), 1923.0, 1920),
        (YearInterval(1920, 1925), 1922.5, 1920),
        (YearInterval(1918, 1922), 1920.0, 1920),
        (YearInterval(1860, 1860), 1860.0, 1860),
        (YearInterval(1999, 1999), 1999.0, 1990),
    ],
)
def test_label_policy_accepts(interval: YearInterval, year: float, decade: int) -> None:
    label, reason = label_from_interval(interval, CFG)
    assert reason is None
    assert label is not None
    assert label.year == year
    assert label.decade == decade


@pytest.mark.parametrize(
    ("interval", "reason"),
    [
        (YearInterval(1920, 1926), Rejection.SPAN_TOO_WIDE),
        (YearInterval(1850, 1850), Rejection.OUT_OF_RANGE),
        (YearInterval(2000, 2000), Rejection.OUT_OF_RANGE),
        (YearInterval(1858, 1862), Rejection.OUT_OF_RANGE),
        (YearInterval(1925, 1920), Rejection.INVALID_INTERVAL),
    ],
)
def test_label_policy_rejects(interval: YearInterval, reason: Rejection) -> None:
    label, got = label_from_interval(interval, CFG)
    assert label is None
    assert got is reason


def test_label_from_string_end_to_end() -> None:
    label, reason = label_from_string("between 1910 and 1915", CFG)
    assert reason is None and label is not None
    assert (label.year_min, label.year_max, label.year) == (1910, 1915, 1912.5)


def test_project_config_matches_documented_policy() -> None:
    cfg = load_data_config().labels
    assert (cfg.min_year, cfg.max_year, cfg.max_range_span) == (1860, 1999, 5)
    assert cfg.decades == list(range(1860, 2000, 10))
