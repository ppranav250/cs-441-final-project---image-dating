"""Offline tests for the Wikimedia Commons adapter.

Fixtures under ``tests/fixtures/wikimedia/`` are trimmed real Action API
responses (``Category:1923 photographs``, December 2026).
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from photodate import paths
from photodate.config import ImageConfig, LabelConfig, load_data_config
from photodate.data.http import PoliteSession, build_user_agent
from photodate.data.schema import PhotoRecord, RecordWriter, iter_records
from photodate.data.sources import wikimedia as wm
from photodate.data.sources.wikimedia import (
    STANDARD_THUMB_WIDTHS,
    Candidate,
    CommonsApi,
    CommonsApiError,
    HarvestSettings,
    Rejected,
    WikimediaHarvester,
    category_years,
    content_exclusion,
    is_followable_category,
    is_loc_mirror,
    parse_file_page,
    reconcile_date,
    required_thumb_width,
    rescale_thumb_url,
    select_image_url,
    strip_html,
    without_upload_dates,
)

FIXTURES = Path(__file__).parent / "fixtures" / "wikimedia"
LABELS = LabelConfig(min_year=1860, max_year=1999, max_range_span=5)
IMAGES = ImageConfig(short_side=256, min_source_short_side=256, jpeg_quality=92, max_aspect_ratio=4)


def _settings(**overrides: Any) -> HarvestSettings:
    """Project-config crawl settings with test overrides (validated)."""
    return replace(HarvestSettings.from_config(load_data_config().sources.wikimedia), **overrides)


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


# --- text and dates -------------------------------------------------------------


def test_strip_html_drops_hidden_machine_data_and_entities() -> None:
    raw = (
        'circa 1923<div style="display: none;">date QS:P,+1923-00-00T00:00:00Z/9,'
        "P1480,Q5727902</div>"
    )
    assert strip_html(raw) == "circa 1923"
    assert strip_html('<span style="display:none">1999</span>1923 &amp; 1924') == "1923 & 1924"
    assert strip_html(None) == ""


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("Taken in 1996 2 January 2006 (original upload date)", "Taken in 1996"),
        ("Taken in 1921 19 April 2023, 09:17:32 (upload date)", "Taken in 1921"),
        ("23 September 2006 (original upload date)", ""),
        ("1923-05-01", "1923-05-01"),
    ],
)
def test_without_upload_dates(raw: str, cleaned: str) -> None:
    assert without_upload_dates(raw) == cleaned


@pytest.mark.parametrize(
    ("raw", "year", "date_string"),
    [
        ("1923", 1923, "1923"),
        ("Taken in 1923", 1923, "Taken in 1923"),
        ('1923<div style="display: none;">date QS:P571,+1923</div>', 1923, "1923"),
        ("1923-01-28", 1923, "1923-01-28"),
        ("01-14-1923", 1923, "01-14-1923"),
        # A consistent range narrows to the category year (intersection).
        ("Taken in 1923, Published on 26 June 1927", 1923, None),
        ("between 1920 and 1925", 1923, None),
        ("[1923]", 1923, "[1923]"),
        # Only an upload timestamp: the file states no photo date.
        (
            "23 September 2006 (original upload date)",
            1923,
            "Category:1923 photographs; file date: 23 September 2006 (original upload date)",
        ),
        (
            "Taken in 1996 2 January 2006 (original upload date)",
            1996,
            "Taken in 1996 2 January 2006 (original upload date)",
        ),
    ],
)
def test_reconcile_accepts_and_labels_with_category_year(
    raw: str, year: int, date_string: str | None
) -> None:
    decision = reconcile_date(raw, year, LABELS)
    assert decision.reason is None
    assert decision.label is not None
    assert decision.label.year == year
    assert (decision.label.year_min, decision.label.year_max, decision.label.decade) == (
        year,
        year,
        year - year % 10,
    )
    if date_string is not None:
        assert decision.date_string == date_string


@pytest.mark.parametrize("raw", [None, "", "   ", "大正12年撮影"])
def test_reconcile_falls_back_to_category_when_file_states_no_year(raw: str | None) -> None:
    decision = reconcile_date(raw, 1923, LABELS)
    assert decision.label is not None and decision.label.year == 1923
    assert decision.category_only
    assert decision.date_string.startswith("Category:1923 photographs")


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ('circa 1923<div style="display: none;">date QS:P,+1923</div>', "approximate"),
        ("c. 1920's?", "approximate"),
        ("1920s", "decade_only"),
        ("Unknown date", "undated"),
        ("1925", "conflicting_dates"),
        ("2015-06-01 12:00:00", "conflicting_dates"),  # modern photo of an old thing
        ("1920-1930", "span_too_wide"),
        ("1923; scanned 2010", "span_too_wide"),
    ],
)
def test_reconcile_rejections(raw: str, reason: str) -> None:
    decision = reconcile_date(raw, 1923, LABELS)
    assert decision.label is None
    assert decision.reason == reason


def test_reconcile_rejects_interval_straddling_label_range() -> None:
    assert reconcile_date("1858-1862", 1860, LABELS).reason == "out_of_range"


# --- thumbnails -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1745, 2192, 330),  # portrait
        (2784, 2784, 330),  # square
        (1000, 800, 330),  # 330 * 0.8 = 264
        (6000, 4000, 500),  # 3:2 landscape
        (2589, 1057, 960),  # 2.45:1
        (4000, 1000, 1280),  # 4:1 panorama
    ],
)
def test_required_thumb_width(width: int, height: int, expected: int) -> None:
    assert required_thumb_width(width, height, 256) == expected


def test_required_thumb_width_always_standard_and_large_enough() -> None:
    for width in range(256, 5000, 37):
        for height in range(256, 5000, 41):
            if max(width, height) / min(width, height) > 4:
                continue
            step = required_thumb_width(width, height, 256)
            assert step in STANDARD_THUMB_WIDTHS
            assert min(step, round(height * step / width)) >= 256


THUMB = (
    "https://thumb.wikimedia.org/wikipedia/commons/thumb/3/30/Manuel_Roxas.jpg/"
    "330px-Manuel_Roxas.jpg?utm_source=commons.wikimedia.org"
)


def test_rescale_thumb_url_swaps_only_the_width() -> None:
    assert rescale_thumb_url(THUMB, 330, 960) == THUMB.replace("/330px-", "/960px-")
    tif = "https://thumb.wikimedia.org/w/c/thumb/a/ab/X_330px.tif/lossy-page1-330px-X_330px.tif.jpg"
    assert rescale_thumb_url(tif, 330, 500) == tif.replace(
        "lossy-page1-330px-", "lossy-page1-500px-"
    )
    assert rescale_thumb_url("https://upload.wikimedia.org/x/X.jpg", 330, 500) is None
    with pytest.raises(ValueError, match="standard"):
        rescale_thumb_url(THUMB, 330, 400)


def test_select_image_url() -> None:
    info = {"width": 1745, "height": 2192, "url": "orig", "thumburl": THUMB, "thumbwidth": 330}
    assert select_image_url(info, 256) == THUMB
    wide = {**info, "width": 6000, "height": 4000}
    assert select_image_url(wide, 256) == THUMB.replace("/330px-", "/500px-")
    small = {**info, "width": 300, "height": 400, "thumburl": "orig", "thumbwidth": 300}
    assert select_image_url(small, 256) == "orig"  # no larger thumbnail exists
    assert select_image_url({**wide, "thumburl": None}, 256) is None


# --- filters ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "categories", "reason"),
    [
        ("File:Paris street 1923 (colorized).jpg", [], "colorized"),
        ("File:X.jpg", ["Colourised photographs of London"], "colorized"),
        ("File:X.jpg", ["Hand-colored photographs"], "colorized"),
        ("File:X (AI upscaled).jpg", [], "altered"),
        ("File:Map of Paris 1923.jpg", [], "non_photo"),
        ("File:Painting by Monet.jpg", [], "non_photo"),
        ("File:X.jpg", ["1920s portrait paintings from Germany (male)"], "non_photo"),
        ("File:X.jpg", ["Postage stamps of France"], "non_photo"),
        ("File:X.jpg", ["Museum exhibits in Berlin"], "modern_reproduction"),
        ("File:Locomotive on display in the museum.jpg", [], "modern_reproduction"),
    ],
)
def test_content_exclusion(title: str, categories: list[str], reason: str) -> None:
    assert content_exclusion(title, categories) == reason


@pytest.mark.parametrize(
    ("title", "categories"),
    [
        ("File:Man painting a fence, 1923.jpg", []),
        ("File:Etching and press class.jpg", ["1928 photographs"]),
        ("File:Shop front.jpg", ["1922 advertisements", "Menier chocolate advertising"]),
        ("File:X.jpg", ["Painters from France", "Comics artists", "Mapleton"]),
        ("File:X.jpg", ["Newspapers.com", "Wide World Photos"]),
    ],
)
def test_content_exclusion_keeps_photos_depicting_things(title: str, categories: list[str]) -> None:
    assert content_exclusion(title, categories) is None


def test_loc_mirror_detection() -> None:
    assert is_loc_mirror("File:Chief LCCN2014716146.jpg", "", [])
    assert is_loc_mirror("File:X.jpg", "", ["Images from the Library of Congress"])
    assert is_loc_mirror("File:X.jpg", "digital ID npcc.10140 https://hdl.loc.gov/x", [])
    assert not is_loc_mirror("File:X.jpg", "National Library of New Zealand", ["1923 photographs"])


def test_category_years() -> None:
    cats = [
        "1923 photographs",
        "June 1923 black and white photographs from Gallica",
        "Photographs taken on 1924-06-05",
        "Black and white photographs of Japan in the 1920s",
        "1923 in Paris",
        "Photographs by Gerard Dukker in Gouda (1995)",
    ]
    assert category_years(cats) == {1923, 1924}


@pytest.mark.parametrize(
    ("title", "followable"),
    [
        ("Category:1923 photographs by Agence Rol", True),
        ("Category:Photographs taken on 1923-06-05", True),
        ("Category:Images from LIFE Photo Archive, year 1923", True),
        ("Category:1923-1925 photographs of X", False),
        ("Category:Pillars of Creation", False),
        ("Category:1923 maps of Paris", False),
    ],
)
def test_is_followable_category(title: str, followable: bool) -> None:
    assert is_followable_category(title, 1923) is followable


# --- one real imageinfo page -> candidate -------------------------------------------

EXPECTED_1923 = {
    9678083: "loc_mirror",  # credit: Library of Congress Prints and Photographs
    67777154: "loc_mirror",  # LCCN in title
    53539690: "source_extreme_aspect",  # 6070x1322 panorama
    130026635: "approximate",  # "circa 1923"
    158240819: "approximate",  # "c. 1920's?"
    64519451: 960,  # Japanese era date -> category year; 2.45:1 -> 960 px thumbnail
    75444612: 330,
    80618694: 330,  # hidden "date QS" div stripped
    125578127: 330,  # PNG, "01-14-1923"
    128197899: 330,  # in "Newspapers.com" category, still a photo
    128802245: 330,  # "Taken in 1923, Published on 26 June 1927"
}


def test_parse_file_page_on_real_response() -> None:
    pages = _load("files_1923.json")["query"]["pages"]
    assert {p["pageid"] for p in pages} == set(EXPECTED_1923)
    for page in pages:
        result = parse_file_page(
            page, year=1923, collection="1923 photographs", label_cfg=LABELS, image_cfg=IMAGES
        )
        expected = EXPECTED_1923[page["pageid"]]
        if isinstance(expected, str):
            assert isinstance(result, Rejected), page["title"]
            assert result.reason == expected, page["title"]
            continue
        assert isinstance(result, Candidate), (page["title"], result)
        assert result.label.year == 1923
        assert result.photo_id == f"wikimedia_{page['pageid']}"
        assert f"/{expected}px-" in result.image_url
        assert result.image_url.startswith("https://thumb.wikimedia.org/")
        assert result.page_url.startswith("https://commons.wikimedia.org/wiki/File:")
        assert result.rights and "<" not in result.rights
        assert result.collection == "1923 photographs"


def test_parse_file_page_rejects_non_raster_and_other_year_categories() -> None:
    page = next(p for p in _load("files_1923.json")["query"]["pages"] if p["pageid"] == 75444612)
    info = page["imageinfo"][0]
    svg = {**page, "imageinfo": [{**info, "mime": "image/svg+xml"}]}
    assert parse_file_page(
        svg, year=1923, collection="c", label_cfg=LABELS, image_cfg=IMAGES
    ) == Rejected("non_raster")
    other = json.loads(json.dumps(page))
    other["imageinfo"][0]["extmetadata"]["Categories"]["value"] += "|1925 photographs"
    assert parse_file_page(
        other, year=1923, collection="c", label_cfg=LABELS, image_cfg=IMAGES
    ) == Rejected("conflicting_categories")
    assert parse_file_page(
        {"pageid": 1, "title": "File:X.jpg"},
        year=1923,
        collection="c",
        label_cfg=LABELS,
        image_cfg=IMAGES,
    ) == Rejected("no_imageinfo")


# --- API client -----------------------------------------------------------------------


class FakeResponse:
    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        slow: bool = False,
    ) -> None:
        self._data = data
        self.status_code = 200
        self.headers = dict(headers or {})
        self.elapsed = timedelta(seconds=2.0 if slow else 0.05)

    def json(self) -> Any:
        return json.loads(json.dumps(self._data))

    def raise_for_status(self) -> None:
        return None


class ScriptedSession:
    """Returns queued responses in order and records the params it was sent."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(dict(kwargs["params"]))
        return self.responses.pop(0)


def _api(session: Any, tmp_path: Path | None = None) -> tuple[CommonsApi, list[float]]:
    sleeps: list[float] = []
    api = CommonsApi(
        session, "https://commons.example/w/api.php", cache_dir=tmp_path, sleep=sleeps.append
    )
    return api, sleeps


def test_request_sends_etiquette_params_and_backs_off_on_maxlag() -> None:
    maxlag = FakeResponse(
        {"error": {"code": "maxlag", "info": "Waiting for db"}}, headers={"Retry-After": "5"}
    )
    ok = FakeResponse({"batchcomplete": True, "query": {"pages": []}})
    session = ScriptedSession([maxlag, ok])
    api, sleeps = _api(session)
    assert api.request({"list": "x"})["batchcomplete"] is True
    assert sleeps == [5.0]
    assert api.stats.backoffs == 1 and api.stats.requests == 2
    sent = session.calls[0]
    assert sent["maxlag"] == "5" and sent["format"] == "json" and sent["formatversion"] == "2"


def test_request_raises_on_non_retryable_error_and_pauses_after_slow_response() -> None:
    session = ScriptedSession(
        [FakeResponse({"error": {"code": "badvalue", "info": "nope"}}, slow=True)]
    )
    api, sleeps = _api(session)
    with pytest.raises(CommonsApiError, match="badvalue"):
        api.request({"list": "x"})
    assert sleeps == [wm.SLOW_REQUEST_PAUSE_S]


def test_request_uses_disk_cache(tmp_path: Path) -> None:
    session = ScriptedSession([FakeResponse({"batchcomplete": True, "query": {"pages": []}})])
    api, _ = _api(session, tmp_path)
    first = api.request({"list": "x"})
    second = api.request({"list": "x"})
    assert first == second
    assert api.stats.requests == 1 and api.stats.cache_hits == 1


def test_fetch_batch_merges_prop_continuation() -> None:
    """A generator batch split by ``iicontinue`` is merged before it is returned."""
    part1 = {
        "continue": {
            "iicontinue": "B.jpg|2020",
            "gcmcontinue": "file|C",
            "continue": "gcmcontinue||",
        },
        "query": {
            "pages": [
                {"pageid": 1, "title": "File:A.jpg", "imageinfo": [{"width": 1}]},
                {"pageid": 2, "title": "File:B.jpg"},
            ]
        },
    }
    part2 = {
        "batchcomplete": True,
        "continue": {"gcmcontinue": "file|C", "continue": "gcmcontinue||"},
        "query": {
            "pages": [
                {"pageid": 1, "title": "File:A.jpg"},
                {"pageid": 2, "title": "File:B.jpg", "imageinfo": [{"width": 2}]},
            ]
        },
    }
    session = ScriptedSession([FakeResponse(part1), FakeResponse(part2)])
    api, _ = _api(session)
    pages, cont = api.fetch_batch({"generator": "categorymembers"})
    assert {p["pageid"]: p["imageinfo"][0]["width"] for p in pages} == {1: 1, 2: 2}
    assert cont == {"gcmcontinue": "file|C", "continue": "gcmcontinue||"}
    assert session.calls[1]["iicontinue"] == "B.jpg|2020"


def test_subcategories_from_real_response() -> None:
    session = ScriptedSession([FakeResponse(_load("subcats_1923.json"))])
    api, _ = _api(session)
    subs = api.subcategories("Category:1923 photographs")
    by_title = {s.title: s for s in subs}
    assert "Category:1923 photographs by country" in by_title
    assert by_title["Category:1923 photographs by country"].subcats > 0
    assert session.calls[0]["gcmtype"] == "subcat"


# --- harvester (offline, against a fake Commons) ---------------------------------------


def _page(
    pageid: int, year: int, date: str | None = None, mime: str = "image/jpeg"
) -> dict[str, Any]:
    name = f"P{pageid}.jpg"
    meta: dict[str, Any] = {
        "Categories": {"value": f"{year} photographs"},
        "LicenseShortName": {"value": "Public domain"},
        "ObjectName": {"value": f"Photo {pageid}"},
    }
    if date is not None:
        meta["DateTimeOriginal"] = {"value": date}
    return {
        "pageid": pageid,
        "ns": 6,
        "title": f"File:{name}",
        "imageinfo": [
            {
                "width": 800,
                "height": 600,
                "mime": mime,
                "url": f"https://upload.wikimedia.org/wikipedia/commons/a/ab/{name}",
                "thumburl": f"https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ab/{name}/330px-{name}",
                "thumbwidth": 330,
                "thumbheight": 248,
                "descriptionurl": f"https://commons.wikimedia.org/wiki/File:{name}",
                "extmetadata": meta,
            }
        ],
    }


class FakeCommons:
    """Serves categorymembers queries from an in-memory category tree."""

    def __init__(self, tree: Mapping[str, tuple[list[str], list[dict[str, Any]]]]) -> None:
        self.tree = tree
        self.calls: list[dict[str, str]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        params = dict(kwargs["params"])
        self.calls.append(params)
        subcats, files = self.tree.get(params["gcmtitle"], ([], []))
        if params["gcmtype"] == "subcat":
            pages = [
                {
                    "pageid": abs(hash(t)) % 10**9,
                    "title": t,
                    "categoryinfo": {
                        "files": len(self.tree.get(t, ([], []))[1]),
                        "subcats": len(self.tree.get(t, ([], []))[0]),
                    },
                }
                for t in subcats
            ]
            return FakeResponse({"batchcomplete": True, "query": {"pages": pages}})
        start = int(params.get("gcmcontinue", "0"))
        limit = int(params["gcmlimit"])
        data: dict[str, Any] = {
            "batchcomplete": True,
            "query": {"pages": files[start : start + limit]},
        }
        if start + limit < len(files):
            data["continue"] = {"gcmcontinue": str(start + limit), "continue": "gcmcontinue||"}
        return FakeResponse(data)


def _tree() -> dict[str, tuple[list[str], list[dict[str, Any]]]]:
    tree: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}
    for year in range(1920, 1930):
        root = f"Category:{year} photographs"
        sub = f"Category:{year} photographs of France"
        base = year * 1000
        tree[root] = (
            [sub, "Category:Pillars of Creation", f"Category:{year} maps"],
            [_page(base + i, year, str(year)) for i in range(30)]
            + [_page(base + 900, year, "circa 1925")],
        )
        tree[sub] = ([], [_page(base + 100 + i, year) for i in range(30)])
        tree["Category:Pillars of Creation"] = ([], [_page(9_999_999, 1995, "1995")])
    return tree


def _harvester(
    session: Any, settings: HarvestSettings, **kwargs: Any
) -> tuple[WikimediaHarvester, Any]:
    cfg = load_data_config()
    api = CommonsApi(session, "https://commons.example/w/api.php", cache_dir=None)
    return WikimediaHarvester(cfg, settings, api, **kwargs), cfg


def test_dry_run_spreads_across_years_and_categories() -> None:
    fake = FakeCommons(_tree())
    settings = _settings(page_size=5, max_saved_per_category=8, max_depth=1)
    harvester, _ = _harvester(fake, settings, media=None, writer=None)
    stats = harvester.run([1920], target=100)
    assert stats.saved_new[1920] == 100
    assert all(stats.saved_by_year[y] == 10 for y in range(1920, 1930))
    # Round-robin + cap: every year drew from both its root and its subcategory.
    assert all(
        stats.saved_by_year[y] <= 2 * settings.max_saved_per_category for y in range(1920, 1930)
    )
    titles = {c["gcmtitle"] for c in fake.calls}
    assert "Category:Pillars of Creation" not in titles  # names no year
    assert "Category:1920 maps" not in titles  # non-photo medium
    assert "Category:1920 photographs of France" in titles


def test_dry_run_reports_exhaustion_and_rejections() -> None:
    fake = FakeCommons(_tree())
    settings = _settings(page_size=50, max_saved_per_category=500, max_depth=1)
    harvester, _ = _harvester(fake, settings, media=None, writer=None)
    stats = harvester.run([1920], target=1000)
    assert stats.saved_new[1920] == 600  # 60 accepted files per year
    assert stats.exhausted_decades == [1920]
    assert stats.rejections["approximate"] == 10
    assert stats.category_only_dates == 300  # subcategory files carry no date


class FakeMedia:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def get_bytes(self, url: str, *, max_bytes: int) -> bytes:
        self.urls.append(url)
        buf = io.BytesIO()
        width = int(re.search(r"/(\d+)px-", url).group(1))  # type: ignore[union-attr]
        size = (64, 64) if "P1920001" in url else (width, width * 3 // 4)  # one too small
        Image.new("RGB", size, (120, 110, 100)).save(buf, format="JPEG")
        return buf.getvalue()


def test_download_writes_rows_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "IMAGES_DIR", tmp_path / "images")
    csv_path = tmp_path / "wikimedia.csv"
    settings = _settings(page_size=5, max_saved_per_category=50, max_depth=0)

    media = FakeMedia()
    with RecordWriter(csv_path) as writer:
        harvester, _ = _harvester(FakeCommons(_tree()), settings, media=media, writer=writer)
        stats = harvester.run([1920], target=20)
    rows = list(iter_records(csv_path))
    assert len(rows) == 20 == stats.saved_new[1920]
    assert stats.image_rejections == {"too_small": 1}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        assert tuple(next(csv.reader(fh))) == PhotoRecord.COLUMNS
    row = rows[0]
    assert row["source"] == "wikimedia"
    assert row["collection"] == f"{int(float(row['year']))} photographs"
    assert row["image_url"] in media.urls and "/500px-" in row["image_url"]  # 4:3 needs 500
    assert (int(row["width"]), int(row["height"])) == (341, 256)
    assert (paths.IMAGES_DIR / "wikimedia" / f"{row['id']}.jpg").exists()
    assert {int(float(r["year"])) for r in rows} == set(range(1920, 1930))

    # Resume: existing rows count toward the target; nothing is downloaded again.
    media2 = FakeMedia()
    with RecordWriter(csv_path) as writer:
        harvester, _ = _harvester(
            FakeCommons(_tree()), settings, media=media2, writer=writer, existing_rows=rows
        )
        stats2 = harvester.run([1920], target=20)
    assert stats2.saved_existing[1920] == 20 and stats2.saved_new[1920] == 0
    assert media2.urls == []
    assert len(list(iter_records(csv_path))) == 20


def test_settings_enforce_media_policy() -> None:
    with pytest.raises(ValueError, match="thumb_workers"):
        _settings(thumb_workers=3)
    with pytest.raises(ValueError, match="page_size"):
        _settings(page_size=0)


def test_summary_mentions_every_decade() -> None:
    stats = wm.HarvestStats(decades=[1860, 1870], target_per_decade=10, dry_run=True)
    stats.saved_new[1860] = 4
    stats.rejections["approximate"] = 3
    text = wm.format_summary(stats)
    assert "1860s" in text and "1870s" in text and "approximate" in text and "DRY RUN" in text
    payload = stats.to_dict()
    assert payload["decades"]["1860"]["saved_this_run"] == 4
    json.dumps(payload)  # serialisable


# --- live API ---------------------------------------------------------------------------


@pytest.mark.network
def test_live_category_page_parses() -> None:
    cfg = load_data_config()
    session = PoliteSession(
        user_agent=build_user_agent(str(cfg.sources.wikimedia.contact_url)),
        min_interval_s=wm.ACTION_API_MIN_INTERVAL_S,
    )
    with session:
        api = CommonsApi(session, str(cfg.sources.wikimedia.api_base), cache_dir=None)
        pages, _ = api.file_page("Category:1923 photographs", limit=10, thumb_width=330, cont=None)
    assert pages
    results = [
        parse_file_page(
            p, year=1923, collection="1923 photographs", label_cfg=cfg.labels, image_cfg=cfg.images
        )
        for p in pages
    ]
    for result in results:
        if isinstance(result, Candidate):
            assert result.label.year == 1923
            assert any(f"/{w}px-" in result.image_url for w in STANDARD_THUMB_WIDTHS) or (
                "/thumb/" not in result.image_url
            )
