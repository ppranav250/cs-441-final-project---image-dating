"""Tests for the Library of Congress adapter.

Offline tests use ``tests/fixtures/loc/search_page.json``: real loc.gov search
results (December 2026) trimmed to the fields the adapter reads. The record
with id ``9999999999`` is a synthetic copy of the first one, marked restricted.
"""

from __future__ import annotations

import copy
import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import requests
from PIL import Image

from photodate.config import DataConfig, load_data_config
from photodate.data import sources
from photodate.data.dates import Rejection
from photodate.data.http import PoliteSession, build_user_agent
from photodate.data.schema import PhotoRecord, RecordWriter, iter_records
from photodate.data.sources import loc
from photodate.data.sources.loc import (
    Admission,
    Candidate,
    ClientStats,
    DecadeQuota,
    FilterRejection,
    LocBlockedError,
    LocDownloader,
    LocSearchClient,
    SearchCache,
    SearchPage,
    collection_slug,
    decade_years,
    is_photograph,
    iter_decade_results,
    native_item_id,
    parse_result,
    pick_image_url,
    polite_interval,
    raw_date_string,
    rights_text,
)

FIXTURE = Path(__file__).parent / "fixtures" / "loc" / "search_page.json"
CFG: DataConfig = load_data_config()
MIN_SHORT = CFG.images.min_source_short_side


@pytest.fixture(scope="module")
def page() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _by_id(page: dict[str, Any], native_id: str) -> dict[str, Any]:
    for result in page["results"]:
        if native_item_id(result) == native_id:
            return result
    raise KeyError(native_id)


# --- parsing real records ----------------------------------------------------


@pytest.mark.parametrize(
    ("native_id", "expected"),
    [
        ("2016833508", 1922.0),  # NPC glass negative, "[19]22 October 7."
        ("2018667053", 1865.0),  # Civil War glass negative, "1865 August."
        ("2007685833", 1865.0),  # albumen print, "1865, c1865." (c = copyright)
        ("2018687095", 1925.0),  # IIIF-only photo; imprint "... okti︠a︡br' 1925 g."
        ("2020729798", 1975.0),  # colour slide, "[1975]"
        ("cmns000354", 1995.0),  # folklife photo, imprint "1995/05"
        ("2018672101", FilterRejection.NOT_PHOTO),  # stereograph glass negative
        ("99614004", FilterRejection.NOT_PHOTO),  # wood engraving
        ("93504421", FilterRejection.NOT_PHOTO),  # stereo card
        ("2010715714", FilterRejection.NOT_PHOTO),  # drawing (also "[1925?]")
        ("2019646562", FilterRejection.NOT_PHOTO),  # strip of 5 film negatives
        ("2017895338", Rejection.SPAN_TOO_WIDE),  # "[between 1865 and 1880]"
        ("2019703206", Rejection.APPROXIMATE),  # "[approximately 1925 to 1946]"
        ("9999999999", FilterRejection.RESTRICTED),
    ],
)
def test_parse_result_on_real_records(
    page: dict[str, Any], native_id: str, expected: float | Rejection | FilterRejection
) -> None:
    parsed = parse_result(_by_id(page, native_id), CFG.labels, MIN_SHORT)
    if isinstance(expected, float):
        assert isinstance(parsed, Candidate), parsed
        assert parsed.label.year == expected
        assert parsed.photo_id == f"loc_{native_id}"
        assert parsed.page_url == f"https://www.loc.gov/item/{native_id}/"
        assert "#" not in parsed.image_url
    else:
        assert parsed == expected


def test_candidate_fields_for_npc_negative(page: dict[str, Any]) -> None:
    parsed = parse_result(_by_id(page, "2016833508"), CFG.labels, MIN_SHORT)
    assert isinstance(parsed, Candidate)
    assert parsed.date_string == "[19]22 October 7."  # verbatim, not the normalised "1922"
    assert parsed.collection == "national-photo-company-collection"
    assert parsed.image_url.endswith("/07167r.jpg")  # 523x640: smallest with short side >= 256
    assert parsed.rights.startswith("No known restrictions on publication")
    assert parsed.title == "Mr. Addison Southard, 10/7/22"


def test_iiif_rendition_is_smallest_qualifying(page: dict[str, Any]) -> None:
    parsed = parse_result(_by_id(page, "2018687095"), CFG.labels, MIN_SHORT)
    assert isinstance(parsed, Candidate)
    assert "/full/pct:12.5/0/default.jpg" in parsed.image_url  # 356x260
    assert parsed.collection == (
        "documents-and-photographs-from-the-kuzbass-autonomous-industrial-society"
    )


def test_every_fixture_record_parses_without_error(page: dict[str, Any]) -> None:
    outcomes = Counter(
        type(parse_result(r, CFG.labels, MIN_SHORT)).__name__ for r in page["results"]
    )
    assert sum(outcomes.values()) == len(page["results"])


# --- pure helpers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        ({"date": "1925", "created_published_date": "[1925?]"}, "[1925?]"),
        ({"date": "1925", "created_published_date": "1925 April."}, "1925 April."),
        (
            {"date": "1975", "created_published": ["Moscow, Russia : Plakat, 1975."]},
            "Moscow, Russia : Plakat, 1975.",
        ),
        ({"date": "1975", "created_published": ["Moscow : Plakat"]}, "1975"),
        ({"created_published_date": "[19]22 October 7.", "date": "1922"}, "[19]22 October 7."),
        ({"created_published": ["19th century"], "date": "1800/1899"}, "1800/1899"),
        ({"created_published": ["n.d."]}, "n.d."),
        ({}, None),
    ],
)
def test_raw_date_string_prefers_verbatim_field(item: dict[str, Any], expected: str | None) -> None:
    assert raw_date_string(item) == expected


def test_pick_image_url() -> None:
    base = "https://tile.loc.gov/storage-services/service/pnp/x/1"
    urls = [
        f"{base}_150px.jpg#h=150&w=118",
        f"{base}t.gif#h=150&w=118",
        f"{base}r.jpg#h=640&w=503",
        f"{base}v.jpg#h=1024&w=805",
    ]
    assert pick_image_url(urls, 256) == f"{base}r.jpg"
    # A wide image whose 640 px rendition is only 230 px tall needs the 1024 px one.
    wide = [f"{base}r.jpg#h=230&w=640", f"{base}v.jpg#h=368&w=1024"]
    assert pick_image_url(wide, 256) == f"{base}v.jpg"
    assert pick_image_url([f"{base}_150px.jpg#h=150&w=118"], 256) is None
    assert pick_image_url([f"{base}.gif#h=900&w=900", f"{base}.tif#h=900&w=900"], 256) is None
    assert pick_image_url([f"{base}.jpg"], 256) is None  # unknown size: never guess


@pytest.mark.parametrize(
    ("genre", "medium", "title", "expected"),
    [
        (["Glass negatives"], ["1 negative : glass ; 4 x 5 in."], "Mr. Smith", True),
        (["Gelatin silver prints"], ["1 photographic print"], "Street", True),
        (["Slides--Color--1970-1980"], ["1 photograph : color transparency"], "Shop", True),
        (["Daguerreotypes"], ["1 daguerreotype : sixth plate"], "Portrait", True),
        ([], ["1 print : lithograph, color."], "Battle", False),
        (["Portrait prints"], ["1 print : engraving"], "General", False),
        (["Photomechanical prints"], ["1 photomechanical print : photochrom"], "Bay", False),
        (["Postcards"], ["1 photographic print : postcard"], "Hotel", False),
        (["Stereographs"], ["1 photographic print on stereo card"], "Camp", False),
        (
            ["Baseball cards--1880-1890", "Albumen prints"],
            ["1 photographic print : albumen."],
            "Player",
            False,
        ),
        (
            ["Cabinet photographs"],
            ["1 photographic print on cabinet card : albumen"],
            "Family",
            True,
        ),
        (["Lantern slides--Hand-colored"], ["1 slide"], "Garden", False),
        (["Glass negatives"], ["1 negative : glass"], "Painting of George Washington", False),
        (["Film negatives"], ["5 photographs : color film negatives"], "Rally", False),
        ([], [], "Untitled", False),  # no photographic evidence at all
    ],
)
def test_is_photograph(genre: list[str], medium: list[str], title: str, expected: bool) -> None:
    result = {"item": {"genre": genre, "medium": medium, "title": title}}
    assert is_photograph(result) is expected


def test_wdl_watercolour_called_photograph_is_rejected() -> None:
    # Real World Digital Library record: a watercolour catalogued as "1 photograph".
    item = {
        "medium": ["1 photograph : 51.7 x 33.3 cm ; bumaga, akvarelʹ, tushʹ."],
        "title": "Oblozhka",
    }
    assert not is_photograph({"item": item})
    plain = {"medium": ["1 photograph : 5.8 x 8.2 cm ; photo paper, photographic print."]}
    assert is_photograph({"item": plain, "partof": ["prints and photographs division"]})
    in_drawings = ["drawings and illustrations by mikhail stepanovich znamenskii, 1858-1891"]
    assert not is_photograph({"item": plain, "partof": in_drawings})


def test_collection_slug_fallbacks() -> None:
    assert collection_slug({"item": {"part_of": "Bain News Service photograph collection"}}) == (
        "bain-news-service-photograph-collection"
    )
    assert collection_slug(
        {"item": {"part_of": ["Gottscho-Schleisner Collection (Library of Congress)"]}}
    ) == ("gottscho-schleisner-collection")
    groups = {
        "group": ["stereo", "catalog-split-12", "catalog", "stereograph-cards", "main-catalog"]
    }
    assert collection_slug({"item": {}, **groups}) == "stereograph-cards"
    umbrella = {
        "group": ["paprika-gdc"],
        "partof": ["catalog", "world digital library", "Kuzbass photos"],
    }
    assert collection_slug({"item": {}, **umbrella}) == "kuzbass-photos"
    assert collection_slug({"partof": ["catalog"]}) == "unknown"


def test_native_item_id_and_rights() -> None:
    assert native_item_id({"id": "http://www.loc.gov/item/2016833508/"}) == "2016833508"
    assert native_item_id({"id": "https://www.loc.gov/item/afc1999008/cmns000354/"}) == (
        "afc1999008/cmns000354"
    )
    assert native_item_id({"id": "https://www.loc.gov/resource/x/"}) is None
    assert rights_text({"item": {"rights": ["No known restrictions on use."]}}) == (
        "No known restrictions on use."
    )
    assert rights_text({"item": {}}) == ""


def test_polite_interval_respects_published_limits() -> None:
    # loc.gov JSON API: 20 req/min -> at least 3 s between requests.
    assert polite_interval(0.6, loc.API_REQUESTS_PER_MINUTE) >= 3.0
    assert polite_interval(10.0, loc.API_REQUESTS_PER_MINUTE) == 10.0
    assert polite_interval(0.0, loc.IMAGE_REQUESTS_PER_MINUTE) >= 0.4


def test_decade_years_clipped_to_label_range() -> None:
    assert decade_years(1860, CFG.labels) == list(range(1860, 1870))
    assert decade_years(1990, CFG.labels) == list(range(1990, 2000))


# --- search client, cache, throttling ----------------------------------------


class _Response:
    def __init__(
        self, status: int, body: Any = None, content_type: str = "application/json"
    ) -> None:
        self.status_code = status
        self.ok = status < 400
        self.headers = {"Content-Type": content_type}
        self._body = body

    def json(self) -> Any:
        return self._body

    def raise_for_status(self) -> None:
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _ScriptedSession:
    """Stands in for PoliteSession: replays responses, records URLs."""

    def __init__(self, responses: list[_Response]) -> None:
        self.responses = responses
        self.urls: list[str] = []
        self.min_interval_s = 3.5

    def get(self, url: str, **_: Any) -> _Response:
        self.urls.append(url)
        return self.responses.pop(0)


def test_search_cache_round_trip_and_corruption(tmp_path: Path) -> None:
    cache = SearchCache(tmp_path)
    assert cache.get("u") is None
    cache.put("u", {"a": [1, 2]})
    assert cache.get("u") == {"a": [1, 2]}
    next(tmp_path.glob("*.json.gz")).write_bytes(b"not gzip")
    assert cache.get("u") is None  # unreadable entries are dropped, not fatal


def test_client_caches_pages(tmp_path: Path, page: dict[str, Any]) -> None:
    session = _ScriptedSession([_Response(200, page)])
    client = LocSearchClient(session, "https://www.loc.gov/", SearchCache(tmp_path))  # type: ignore[arg-type]
    first = client.search(1922, 1)
    second = client.search(1922, 1)
    assert len(session.urls) == 1
    assert client.stats.api_requests == 1
    assert client.stats.cache_hits == 1
    assert first == second
    assert first.has_next
    url = session.urls[0]
    assert url.startswith("https://www.loc.gov/photos/?fo=json")
    assert "dates=1922%2F1922" in url and "sp=1" in url and f"c={loc.PAGE_SIZE}" in url


def test_client_slows_down_then_gives_up_when_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(loc.time, "sleep", sleeps.append)
    responses = [_Response(429)] + [_Response(200, None, "text/html")] * (
        loc.BLOCK_MAX_ATTEMPTS - 1
    )
    session = _ScriptedSession(responses)
    client = LocSearchClient(session, "https://www.loc.gov", SearchCache(tmp_path))  # type: ignore[arg-type]
    with pytest.raises(LocBlockedError):
        client.search(1900, 1)
    assert client.stats.block_events == loc.BLOCK_MAX_ATTEMPTS
    assert session.min_interval_s > 3.5  # adaptive slow-down
    assert sleeps == [loc.BLOCK_BACKOFF_S * 2**i for i in range(loc.BLOCK_MAX_ATTEMPTS - 1)]
    assert not list(tmp_path.glob("*.json.gz"))  # nothing cached


def test_client_recovers_after_one_throttle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: dict[str, Any]
) -> None:
    monkeypatch.setattr(loc.time, "sleep", lambda _s: None)
    session = _ScriptedSession([_Response(429), _Response(200, page)])
    client = LocSearchClient(session, "https://www.loc.gov", SearchCache(tmp_path))  # type: ignore[arg-type]
    assert len(client.search(1900, 1).results) == len(page["results"])


# --- fakes for the download loop ---------------------------------------------


def _jpeg(size: tuple[int, int] = (640, 512)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def _result(template: dict[str, Any], native_id: str, date: str, collection: str) -> dict[str, Any]:
    result = copy.deepcopy(template)
    result["id"] = result["url"] = f"http://www.loc.gov/item/{native_id}/"
    result["item"]["created_published_date"] = date
    result["item"]["part_of"] = collection
    result["image_url"] = [f"https://tile.loc.gov/img/{native_id}r.jpg#h=512&w=640"]
    return result


class _FakeClient:
    """Serves synthetic search pages: ``pages[year]`` is a list of result lists."""

    def __init__(self, pages: dict[int, list[list[dict[str, Any]]]]) -> None:
        self.pages = pages
        self.stats = ClientStats()
        self.calls: list[tuple[int, int]] = []

    def search(self, year: int, page: int) -> SearchPage:
        self.calls.append((year, page))
        year_pages = self.pages.get(year, [])
        results = year_pages[page - 1] if page <= len(year_pages) else []
        return SearchPage(results, has_next=page < len(year_pages), total=0)


class _FakeFetcher:
    def __init__(self, bad: set[str] | None = None) -> None:
        self.bad = bad or set()
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        return b"not an image" if url in self.bad else _jpeg()


def _downloader(
    tmp_path: Path,
    client: _FakeClient,
    fetcher: _FakeFetcher,
    *,
    target: int,
    decades: list[int],
    dry_run: bool = False,
    share: float = 0.4,
) -> tuple[LocDownloader, RecordWriter | None]:
    csv_path = tmp_path / "loc.csv"
    existing = list(iter_records(csv_path)) if csv_path.exists() else []
    writer = None if dry_run else RecordWriter(csv_path)
    downloader = LocDownloader(
        cfg=CFG,
        client=client,  # type: ignore[arg-type]
        fetch_image=fetcher,
        writer=writer,
        image_path=lambda pid: tmp_path / "images" / f"{pid}.jpg",
        existing_rows=existing,
        decades=decades,
        target=target,
        dry_run=dry_run,
        workers=2,
        max_collection_share=share,
        progress=False,
    )
    return downloader, writer


@pytest.fixture
def npc_template(page: dict[str, Any]) -> dict[str, Any]:
    return _by_id(page, "2016833508")


def _pages_1920s(template: dict[str, Any]) -> dict[int, list[list[dict[str, Any]]]]:
    """1921: 6 NPC photos then 2 Bain; 1922: 3 Harris & Ewing + junk."""
    npc = [_result(template, f"n{i}", f"[19]21 May {i + 1}.", "NPC") for i in range(6)]
    bain = [_result(template, f"b{i}", "1921", "Bain") for i in range(2)]
    he = [_result(template, f"h{i}", "[1922]", "Harris & Ewing") for i in range(3)]
    vague = _result(template, "v0", "[ca. 1922]", "Harris & Ewing")
    other_decade = _result(template, "o0", "1931", "Harris & Ewing")
    return {1921: [npc[:4], npc[4:] + bain], 1922: [[vague, *he, other_decade]]}


def test_download_fills_decade_with_collection_cap(
    tmp_path: Path, npc_template: dict[str, Any]
) -> None:
    client = _FakeClient(_pages_1920s(npc_template))
    fetcher = _FakeFetcher()
    downloader, writer = _downloader(tmp_path, client, fetcher, target=5, decades=[1920])
    assert writer is not None
    with writer:
        stats = downloader.run()
    assert stats.status == "complete"
    rows = list(csv.DictReader((tmp_path / "loc.csv").open(encoding="utf-8")))
    assert len(rows) == 5
    assert tuple(rows[0]) == PhotoRecord.COLUMNS
    by_collection = Counter(r["collection"] for r in rows)
    # cap = ceil(5 * 0.4) = 2 per collection while other collections still have supply
    assert max(by_collection.values()) <= 2
    assert set(by_collection) == {"npc", "bain", "harris-ewing"}
    assert all(r["decade"] == "1920" for r in rows)
    for r in rows:
        assert (tmp_path / "images" / f"{r['id']}.jpg").exists()
        assert r["image_url"].startswith("https://tile.loc.gov/img/")
    assert stats.label_rejections["approximate"] == 1
    assert stats.saved[1920] == 5


def test_download_replays_capped_candidates_when_supply_runs_out(
    tmp_path: Path, npc_template: dict[str, Any]
) -> None:
    only_npc = {1925: [[_result(npc_template, f"n{i}", "1925", "NPC") for i in range(5)]]}
    downloader, writer = _downloader(
        tmp_path, _FakeClient(only_npc), _FakeFetcher(), target=4, decades=[1920]
    )
    assert writer is not None
    with writer:
        stats = downloader.run()
    assert stats.saved[1920] == 4  # cap of 2 is soft: no other collection exists


def test_deferred_range_item_recurring_across_years_is_downloaded_once(
    tmp_path: Path, npc_template: dict[str, Any]
) -> None:
    # "1925-1927" shows up in the 1925, 1926 and 1927 searches; NPC is capped at 1.
    ranged = _result(npc_template, "r0", "between 1925 and 1927", "NPC")
    first = _result(npc_template, "n0", "1925", "NPC")
    pages = {1925: [[first, ranged]], 1926: [[ranged]], 1927: [[ranged]]}
    fetcher = _FakeFetcher()
    downloader, writer = _downloader(
        tmp_path, _FakeClient(pages), fetcher, target=2, decades=[1920], share=0.5
    )
    assert writer is not None
    with writer:
        stats = downloader.run()
    assert stats.saved[1920] == 2
    assert sorted(fetcher.urls) == [
        "https://tile.loc.gov/img/n0r.jpg",
        "https://tile.loc.gov/img/r0r.jpg",
    ]


def test_failed_image_releases_quota_and_is_counted(
    tmp_path: Path, npc_template: dict[str, Any]
) -> None:
    client = _FakeClient(_pages_1920s(npc_template))
    fetcher = _FakeFetcher(bad={"https://tile.loc.gov/img/n0r.jpg"})
    downloader, writer = _downloader(tmp_path, client, fetcher, target=5, decades=[1920], share=1.0)
    assert writer is not None
    with writer:
        stats = downloader.run()
    assert stats.image_rejections["undecodable"] == 1
    assert stats.saved[1920] == 5
    assert "loc_n0" not in writer.existing_ids


def test_rerun_skips_existing_work(tmp_path: Path, npc_template: dict[str, Any]) -> None:
    pages = _pages_1920s(npc_template)
    downloader, writer = _downloader(
        tmp_path, _FakeClient(pages), _FakeFetcher(), target=5, decades=[1920]
    )
    assert writer is not None
    with writer:
        downloader.run()
    fetcher = _FakeFetcher()
    client = _FakeClient(pages)
    downloader, writer = _downloader(tmp_path, client, fetcher, target=5, decades=[1920])
    assert writer is not None
    with writer:
        stats = downloader.run()
    assert fetcher.urls == []
    assert client.calls == []  # decade already full: no searching at all
    assert stats.existing[1920] == 5 and stats.saved[1920] == 0
    # Raising the target resumes from where the first run stopped.
    fetcher = _FakeFetcher()
    downloader, writer = _downloader(
        tmp_path, _FakeClient(pages), fetcher, target=7, decades=[1920], share=1.0
    )
    assert writer is not None
    with writer:
        stats = downloader.run()
    assert stats.saved[1920] == 2
    assert len(fetcher.urls) == 2
    assert len(list(iter_records(tmp_path / "loc.csv"))) == 7


def test_dry_run_downloads_and_writes_nothing(tmp_path: Path, npc_template: dict[str, Any]) -> None:
    fetcher = _FakeFetcher()
    downloader, writer = _downloader(
        tmp_path,
        _FakeClient(_pages_1920s(npc_template)),
        fetcher,
        target=5,
        decades=[1920],
        dry_run=True,
    )
    assert writer is None
    stats = downloader.run()
    assert stats.saved[1920] == 5
    assert fetcher.urls == []
    assert not (tmp_path / "loc.csv").exists()
    assert not (tmp_path / "images").exists()


def test_other_decade_results_fill_their_own_decade(
    tmp_path: Path, npc_template: dict[str, Any]
) -> None:
    downloader, _ = _downloader(
        tmp_path,
        _FakeClient(_pages_1920s(npc_template)),
        _FakeFetcher(),
        target=20,
        decades=[1920, 1930],
        dry_run=True,
        share=1.0,
    )
    stats = downloader.run()
    assert stats.saved[1930] == 1  # "1931" turned up while searching 1922
    assert stats.saved[1920] == 11


def test_unselected_decade_results_are_skipped(
    tmp_path: Path, npc_template: dict[str, Any]
) -> None:
    downloader, _ = _downloader(
        tmp_path,
        _FakeClient(_pages_1920s(npc_template)),
        _FakeFetcher(),
        target=20,
        decades=[1920],
        dry_run=True,
    )
    stats = downloader.run()
    assert stats.skips["decade_not_selected"] == 1


def test_round_robin_pages_across_years() -> None:
    def res(tag: str) -> dict[str, Any]:
        return {"id": tag}

    client = _FakeClient({1900: [[res("a1")], [res("a2")]], 1901: [[res("b1")]], 1902: []})
    out = [r["id"] for r in iter_decade_results(client, [1900, 1901, 1902])]  # type: ignore[arg-type]
    assert out == ["a1", "b1", "a2"]


class _FlakyClient(_FakeClient):
    """Fails each listed (year, page) the given number of times first."""

    def __init__(
        self, pages: dict[int, list[list[dict[str, Any]]]], fail: dict[tuple[int, int], int]
    ) -> None:
        super().__init__(pages)
        self.fail = dict(fail)

    def search(self, year: int, page: int) -> SearchPage:
        if self.fail.get((year, page), 0) > 0:
            self.fail[(year, page)] -= 1
            raise requests.ReadTimeout("slow page")
        return super().search(year, page)


def test_failed_page_is_retried_then_year_abandoned() -> None:
    def res(tag: str) -> dict[str, Any]:
        return {"id": tag}

    pages = {1900: [[res("a1")], [res("a2")]], 1901: [[res("b1")], [res("b2")]]}
    client = _FlakyClient(pages, {(1900, 2): 1, (1901, 2): loc.MAX_PAGE_FAILURES})
    out = [r["id"] for r in iter_decade_results(client, [1900, 1901])]  # type: ignore[arg-type]
    assert out == ["a1", "b1", "a2"]  # 1900 p2 recovered on retry; 1901 p2 gave up
    assert client.stats.api_errors == 1 + loc.MAX_PAGE_FAILURES


def test_quota_admission() -> None:
    quota = DecadeQuota(target=5, decades=frozenset({1920}), max_collection_share=0.4)
    assert quota.collection_cap == 2
    assert quota.admit(1930, "x") is Admission.NOT_SELECTED
    quota.commit(1920, "x")
    quota.commit(1920, "x")
    assert quota.admit(1920, "x") is Admission.DEFER
    assert quota.admit(1920, "x", enforce_share=False) is Admission.ACCEPT
    quota.release(1920, "x")
    assert quota.admit(1920, "x") is Admission.ACCEPT
    for c in "abcd":
        quota.commit(1920, c)
    assert quota.admit(1920, "y") is Admission.FULL


def test_summary_round_trips_to_json(tmp_path: Path, npc_template: dict[str, Any]) -> None:
    downloader, _ = _downloader(
        tmp_path,
        _FakeClient(_pages_1920s(npc_template)),
        _FakeFetcher(),
        target=5,
        decades=[1920],
        dry_run=True,
    )
    stats = downloader.run()
    summary = stats.to_dict(ClientStats(), [1920])
    loc.write_json_atomic(summary, tmp_path / "s.json")
    assert json.loads((tmp_path / "s.json").read_text())["per_decade"]["1920"]["new"] == 5
    text = loc.format_summary(summary)
    assert "1920s" in text and "approximate" in text


def test_sources_package_exposes_loc() -> None:
    assert sources.loc is loc


# --- live API -----------------------------------------------------------------


@pytest.mark.network
def test_live_search_page_parses(tmp_path: Path) -> None:
    user_agent = build_user_agent(str(CFG.sources.wikimedia.contact_url))
    with PoliteSession(user_agent=user_agent, min_interval_s=3.5) as session:
        client = LocSearchClient(session, str(CFG.sources.loc.api_base), SearchCache(tmp_path))
        result_page = client.search(1922, 1)
    assert result_page.total > 1000
    parsed = [parse_result(r, CFG.labels, MIN_SHORT) for r in result_page.results]
    candidates = [p for p in parsed if isinstance(p, Candidate)]
    assert candidates, Counter(str(p) for p in parsed)
    assert all(c.label.decade == 1920 for c in candidates)
