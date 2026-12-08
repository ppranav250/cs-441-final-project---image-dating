"""Find years written in the test photos with Apple Vision text recognition (macOS only).

Reads the test split of metadata/photos.csv and the ``ocr`` section of
configs/analysis.yaml. Each photo is read at every factor in ``ocr.upscales``
and the readings are unioned (a reading found at several factors is kept once,
from the smallest). Writes results/analysis/ocr_candidates.csv, one row per
(photo, recognised line, candidate year), and review sheets under
data/ocr_review/ (git-ignored: images are not redistributed) showing each
candidate photo at native size with its numbered hit boxes, the label year and
the recognised text, so every reading can be checked by eye.

    uv run python scripts/10_ocr_dates.py [--limit N]
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from photodate import paths
from photodate.atomic import write_atomic, write_csv
from photodate.config import load_analysis_config
from photodate.data.preview import format_label
from photodate.eval.ocr import ReviewItem, review_sheet, scan
from photodate.logs import setup_logging

log = logging.getLogger("ocr")

COLUMNS = [
    "id",
    "source",
    "label_year",
    "text",
    "candidate_year",
    "confidence",
    "x",
    "y",
    "w",
    "h",
    "upscale",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="analysis config YAML")
    parser.add_argument("--photos", type=Path, default=paths.METADATA_DIR / "photos.csv")
    parser.add_argument("--out", type=Path, default=paths.ANALYSIS_DIR / "ocr_candidates.csv")
    parser.add_argument("--review-dir", type=Path, default=paths.DATA_DIR / "ocr_review")
    parser.add_argument("--per-sheet", type=int, default=12, help="photos per review sheet")
    parser.add_argument("--limit", type=int, default=None, help="first N test photos only")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args(argv)
    if args.per_sheet < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--per-sheet and --limit must be positive")
    return args


def save_png(path: Path, image: Image.Image) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = buffer.getvalue()
    write_atomic(path, lambda fh: fh.write(data))


def write_sheets(items: list[ReviewItem], directory: Path, per_sheet: int) -> list[Path]:
    """Replace the review sheets in ``directory`` with sheets of ``per_sheet`` photos."""
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("sheet_*.png"):
        stale.unlink()
    written = []
    for start in range(0, len(items), per_sheet):
        path = directory / f"sheet_{start // per_sheet + 1:03d}.png"
        save_png(path, review_sheet(items[start : start + per_sheet]))
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    if sys.platform != "darwin":
        log.error("Apple Vision text recognition needs macOS")
        return 1
    start = time.perf_counter()
    cfg = load_analysis_config(args.config).ocr
    photos = pd.read_csv(args.photos, dtype={"id": str, "source": str, "split": str})
    test = photos[photos["split"] == "test"]
    if args.limit is not None:
        test = test.head(args.limit)
    if test.empty:
        log.error("no test photos in %s", args.photos)
        return 1

    rows: list[dict[str, object]] = []
    review: list[ReviewItem] = []
    for photo in tqdm(test.to_dict("records"), desc="ocr"):
        image = paths.image_path(photo["source"], photo["id"])
        found = scan(image, cfg)
        if not found:
            continue
        label = format_label(int(photo["year_min"]), int(photo["year_max"]), float(photo["year"]))
        # One numbered box per recognised line (a line may hold several years).
        scale_of = {s.candidate.hit: s.upscale for s in found}
        hits = list(scale_of)
        caption = [photo["id"], f"label {label} | {photo['date_string']}"]
        for n, hit in enumerate(hits, start=1):
            years = ", ".join(str(s.candidate.year) for s in found if s.candidate.hit == hit)
            caption.append(f"{n}. {hit.text!r} -> {years} ({hit.confidence:.2f}, x{scale_of[hit]})")
        review.append(ReviewItem(path=image, caption=caption, boxes=[h.bbox for h in hits]))
        rows.extend(
            {
                "id": photo["id"],
                "source": photo["source"],
                "label_year": photo["year"],
                "text": s.candidate.hit.text,
                "candidate_year": s.candidate.year,
                "confidence": round(s.candidate.hit.confidence, 3),
                **dict(zip("xywh", (round(v, 4) for v in s.candidate.hit.bbox), strict=True)),
                "upscale": s.upscale,
            }
            for s in found
        )

    write_csv(args.out, pd.DataFrame(rows, columns=COLUMNS))
    sheets = write_sheets(review, args.review_dir, args.per_sheet)
    print(
        f"\n{len(test)} test photos scanned; {len(review)} with >=1 candidate year; "
        f"{len(rows)} candidate rows -> {args.out}"
    )
    print(f"{len(sheets)} review sheets in {args.review_dir}")
    print(f"Done in {time.perf_counter() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
