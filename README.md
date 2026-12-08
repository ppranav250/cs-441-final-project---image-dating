# Dating Historical Photographs

Estimate the year (1860–1999) a historical photograph was taken, comparing
fine-tuning strategies for pretrained vision models. CS 441, UIUC, Fall 2026.

## Setup

macOS on Apple silicon, [uv](https://docs.astral.sh/uv/).

```bash
make setup   # install pinned dependencies
make check   # lint, type-check, test
```

Pipeline steps are numbered scripts in `scripts/` (`uv run python scripts/<step>.py --help`).
Configuration lives in `configs/`. Images and checkpoints are not committed.

## Data

Sources: Library of Congress ([loc.gov API](https://www.loc.gov/apis/)) and
Wikimedia Commons (`<year> photographs` categories). `metadata/photos.csv` lists
every photo with its source URL, date text, label, rights and split.

| | Decision |
|---|---|
| D1 | Years 1860–1999 (14 decades). |
| D2 | Label = exact year, or midpoint of a range spanning ≤ 5 years. |
| D3 | Approximate (`ca.`, `?`) and decade-only (`1920s`) dates excluded. |
| D4 | Photographs only: drawings, prints, maps, stereographs, colorized and hand-coloured images excluded. |
| D5 | Up to 1,500 photos per decade per source, with per-collection caps. |
| D6 | Commons: label = category year, kept only if the file's own date agrees; Library of Congress copies excluded. |
| D7 | Resized to 256 px short side; smaller sources or aspect > 4:1 excluded. |
| D8 | Duplicates (identical bytes, or CLIP ViT-B/32 cosine > 0.98) removed, one kept. |
| D9 | Look-alikes (cosine > 0.95) kept but never split across train/val/test; groups > 5 are train-only. |
| D10 | Per decade: test = min(100, 25%), val = 10% of the rest, remainder train. |

### Counts

| | Library of Congress | Commons | Total |
|---|---|---|---|
| Downloaded | 20,471 | 21,000 | 41,471 |
| After de-duplication | 20,410 | 20,896 | 41,306 |

| Train | Val | Test |
|---|---|---|
| 35,915 | 3,991 | 1,400 (100 per decade) |

Per decade, source and split: [`metadata/dataset_summary.csv`](metadata/dataset_summary.csv).

## Results

_Pending. Models are selected on validation; each final model is evaluated on test once._

Human baseline: one person, 100 test photos (stratified by decade, `results/human_baseline/`).

| Model | MAE (yr) [95% CI] | Within ±10 yr | Decade acc. |
|---|---|---|---|
| Human | 21.4 [17.8, 25.4] | 36% | 25% |
