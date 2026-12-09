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
| D11 | Held-out-archive runs only: LoC collections split into 2 folds with even decade mixes; each run drops one fold's train and val photos (test unchanged). |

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

Hyperparameters are selected on validation; each final model is evaluated on test once.
Test set: 1,400 photos (100 per decade); the human baseline is one person on a fixed,
decade-stratified 100 of them. CI: 95% bootstrap over photos.

| Model | MAE (yr) [95% CI] | Within ±10 yr | Decade acc. |
|---|---|---|---|
| Human (100 photos) | 21.4 [17.7, 25.3] | 36% | 25% |
| Median train year | 34.6 [33.6, 35.7] | 15% | 7% |
| CLIP + ridge | 13.1 [12.5, 13.7] | 51% | 28% |
| CLIP + logistic (argmax decade) | 11.9 [11.2, 12.8] | 64% | 47% |
| CLIP + logistic (expected year) | 10.5 [9.9, 11.2] | 63% | 40% |
| CLIP + KNN (k=5) | 11.6 [10.9, 12.2] | 60% | 38% |
| Random forest, pixel statistics | 18.8 [17.9, 19.8] | 42% | 24% |

Baselines: `results/baselines/`.

### Fine-tuned models

Each step was selected in order on a 25% decade-stratified subset of train (4 epochs);
final models were then trained on all of train (6 epochs).

| Step (val MAE, yr) | Options | Selected |
|---|---|---|
| Backbone (full fine-tuning) | CLIP ViT-B/32 11.1 · ConvNeXt-T 12.7 · ResNet-50 13.3 | CLIP |
| Head | expected year 11.1 · argmax decade 11.9 · regression 12.0 | expected year |
| Depth | last block 10.8 · full 11.1 · head only 11.6 | last block |
| Grayscale augmentation | off 10.8 · on 11.0 | off |

Final models (gray: test photos converted to grayscale):

| Model | Val MAE | Test MAE [95% CI] | Within ±10 yr | Decade acc. | Test MAE, gray |
|---|---|---|---|---|---|
| **CLIP, last block, expected year (selected)** | 8.96 | 8.9 [8.3, 9.4] | 71% | 52% | 12.1 |
| same run, argmax decade (own best epoch) | 9.60 | 9.9 [9.2, 10.6] | 68% | 55% | 13.7 |
| CLIP, last block, regression | 9.93 | 9.6 [9.1, 10.2] | 65% | 40% | 13.0 |
| CLIP, head only, expected year | 10.79 | 10.6 [10.0, 11.2] | 63% | 40% | 13.7 |
| CLIP, full, expected year | 8.37 | 8.4 [7.9, 9.0] | 74% | 54% | 12.3 |
| CLIP, last block, expected year, grayscale aug. | 9.25 | 9.0 [8.5, 9.6] | 71% | 50% | 10.1 |
| ResNet-50, full, expected year | 10.17 | 9.9 [9.2, 10.5] | 67% | 50% | 14.2 |

Learning curve (selected configuration), test MAE by share of train: 10% 11.4 · 25% 10.1 ·
50% 9.6 · 100% 8.9.

- On all of train, full fine-tuning beats last block on validation (8.37 vs 8.96):
  the depth chosen on the subset does not carry over. Retrained with five seeds each
  (`scripts/11_robustness.py`), it also wins on test: MAE 8.31 ± 0.08 vs 8.89 ± 0.06,
  difference 0.58 [0.48, 0.68] (Welch t over seeds). The selection stands as made on
  validation.
- ConvNeXt-T final run skipped: it needed ~171 min with 137 min left in the 10-hour budget.
- Runs, predictions and selections: `results/finetune/` (`summary.csv`, `decisions.json`).

### Analysis

[`notebooks/results.ipynb`](notebooks/results.ipynb) reads the saved test predictions
(tables in `results/analysis/`, figures in `results/figures/`).

Paired bootstrap over test photos, selected model minus comparison (Holm-adjusted p
across the four comparisons):

| Comparison | Photos | Δ MAE (yr) [95% CI] | p | Δ within ±10 yr [95% CI] | p |
|---|---|---|---|---|---|
| CLIP, full fine-tuning | 1,400 | +0.45 [−0.01, +0.92] | 0.058 | −2.9 pts [−5.2, −0.5] | 0.020 |
| CLIP, regression head | 1,400 | −0.77 [−1.14, −0.37] | < 0.001 | +5.4 pts [+3.0, +7.7] | < 0.001 |
| Best baseline (CLIP + logistic) | 1,400 | −1.69 [−2.18, −1.21] | < 0.001 | +7.4 pts [+4.9, +9.9] | < 0.001 |
| Human | 100 | −13.2 [−17.5, −9.1] | < 0.001 | +37 pts [+24, +49] | < 0.001 |

- **Source and archive.** LoC photos are dated 4.6 years better than Commons photos
  of the same decades [2.5, 6.8] (resampled by collection). The frozen-CLIP baseline
  shows the same gap (4.6) and the median-year predictor 0.7, so fine-tuning does not
  create it (held-out archives below show where it comes from). Within LoC, 5 of the
  12 largest archives score 3.5–6.2 years better than other LoC photos of the same decades
  (per-archive intervals, uncorrected); the mixed "high-demand" set scores 6.1 worse.
  Predictions lean toward the archive's typical train year (c = 0.13; 0.11–0.35
  leaving out any one archive), but the jackknife interval [−0.31, 0.57] includes
  zero.
- **Held-out archives.** The selected configuration was retrained without each half of
  the LoC archives (D11; five seeds per half). On LoC test photos, models that never saw
  the photo's archive err 13.6 years vs 6.2 for models with the same amount of data that
  did: +7.4 [5.1, 10.1] (resampled by collection). The LoC advantage over Commons flips
  to 2.4 years worse [−0.4, 4.8]: it comes from knowing the archive (its style or its
  typical years), not from general era cues. Test MAE overstates accuracy on photos
  from archives outside the training data.
- **Grayscale.** Gray copies of the test photos add 3.3 years of error to the
  selected model (4.0 full fine-tuning, 4.3 ResNet-50) and 1.0 with grayscale
  augmentation.
- **Dates written in the photo.** Text recognition found year-like text in 25 test
  photos; two readers who saw neither label nor recognised text agree that 15 show a
  legible year matching the label (`metadata/test_date_flags.csv`). The selected model
  lands within ±2 years of the label on 13% of them vs 23% elsewhere (MAE 12.8 vs
  8.8): no sign that it reads dates.
