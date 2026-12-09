# Plan

Deadline: Sun Dec 13 2026, 11:59 pm. Each stage stops for owner review.

## Stage 0: Repository setup
- [x] uv project, Python 3.12, PyTorch with MPS verified
- [x] Shared data utilities: config, paths, HTTP client, date/label policy, image processing, schema
- [x] Tests, ruff, mypy, CI (CPU-only PyTorch on Linux)
- [x] README with data-decision log

## Stage 1: Data
- [x] `scripts/01_download_loc.py`: LoC adapter (resumable, throttled)
- [x] `scripts/02_download_wikimedia.py`: Commons adapter (resumable, throttled)
- [x] `scripts/03_dedup.py`: exact + CLIP near-duplicate removal (greedy, > 0.98)
- [x] `scripts/04_split.py`: grouped split (look-alikes > 0.95 share a split), leakage check
- [x] `scripts/05_preview_test.py`: contact sheet of 20 random test photos
- [x] Full download run; dataset counts in README
- [x] **STOP: owner reviews counts and preview sheet** (approved)

## Stage 2: Human baseline tool
- [x] Local page: 100 test photos one at a time, no metadata, year guesses saved to CSV
- [x] **STOP: owner makes guesses** (100/100)

## Stage 3: Baselines
- [x] Median year; CLIP ViT-B/32 + ridge / logistic (argmax, expected year); KNN; RF on pixel statistics
- [x] Hyperparameters on val; each final baseline evaluated on test once

## Stage 4: Fine-tuning experiments
- [x] Time one epoch per backbone and depth (`results/finetune/timing.json`)
- [x] Tune on a 25% decade-stratified subset, in priority order: backbone (with lr grid)
      -> regression vs classification vs expected year -> depth -> grayscale augmentation
- [x] Final runs on all of train: selected config, other head and depths (required),
      then grayscale toggle, learning curve 10/25/50%, other backbones (as time allows)
- [x] Each final model evaluated on test once (colour and grayscale)
- [x] **STOP: owner reviews baselines and study results** (approved)

## Stage 5: Results notebook
Reads committed test predictions only; no model is evaluated on test again.
- [x] `configs/analysis.yaml`: bootstrap settings, model registry, comparisons, OCR settings
- [x] Paired bootstrap over test photos (MAE and within ±10 yr differences, 95% CI,
      two-sided p, Holm-adjusted over the four comparisons): selected model vs full
      fine-tune, vs regression head, vs best baseline by val (CLIP + logistic, expected
      year), vs human guesses (on the 100 photos the human dated)
- [x] MAE, % within ±10 yr, decade accuracy with bootstrap 95% CIs for every final model
- [x] Models vs human guesses; error by decade; decade confusion matrix
- [x] Best/worst prediction gallery (with source links); grayscale-converted test results
- [x] Test error by source (LoC vs Commons) and by the largest LoC collections, against
      the decade-matched expectation; regression of predicted year on true year and the
      collection's train-mean year to test for archive-style shortcuts
      (Commons `collection` is a topical year category, so this applies to LoC only)
- [x] Date written in the image: Apple Vision text recognition on the 256 px test images
      finds year-like numbers; each hit is checked by eye; `metadata/test_date_flags.csv`;
      model and human error with and without a legible year matching the label
- [x] `notebooks/results.ipynb` (executed, outputs committed); tables in `results/analysis/`,
      figures in `results/figures/`
- [x] README: paired tests, shortcut and date-in-image findings
- [x] **STOP: owner reviews results notebook**

## Stage 6: Seed and held-out archive runs
- [x] Selected and full fine-tuning configurations retrained with four more seeds each;
      each final run tested once (`scripts/11_robustness.py`)
- [x] LoC collections split into two folds with even decade mixes; selected configuration
      retrained without each fold's train and val photos, five seeds per fold
- [x] Notebook sections 10–11 (seed spread; unseen vs seen archive error, source gap)
- [x] README: D11, seed spread, held-out archive finding
- [ ] **STOP: owner reviews seed and held-out archive results**

## Review

### Stage 1
- 41,471 photos downloaded (LoC 20,471; Commons 21,000); 41,306 after
  de-duplication; 35,915 / 3,991 / 1,400 train/val/test, 100 test per decade.
- CLIP ViT-B/32 cosine 0.95 links distinct photos from homogeneous series
  (e.g. one photographer's yacht series); sampled pairs above 0.98 were true
  duplicates. Hence two thresholds: 0.98 removes, 0.95 groups within a split.
- Known residue: a few distinct yacht photos sit at 0.981-0.984 and are removed
  as duplicates (~5 photos).
- Risk for Stage 4: some decades lean on a few collections (e.g. 1950s
  architecture/fashion); watch for collection shortcuts in error analysis.

### Stage 4
- Study ran 02:14-08:12 within the 10-hour budget; all required comparisons ran.
  ConvNeXt-T's final run was skipped for time (~171 min needed, 137 left).
- Selected: CLIP ViT-B/32, expected year from decade probabilities, last block;
  test MAE 8.9 [8.3, 9.4] vs 10.5 for the best baseline.
- Depth ranking flips with data: last block won on the 25% subset, full
  fine-tuning wins on all of train (val 8.37 vs 8.96; test 8.4).
- Every model is 3-5 years worse on grayscale copies of the test photos; grayscale
  augmentation narrows that (gray test MAE 10.1 vs 12.1) at ~0.2 years in colour.
  Stage 5 should check how much colour/tone carries the prediction.

### Stage 5
- Paired tests: selected beats regression, best baseline and human (Holm p < 0.001);
  vs full fine-tuning MAE is not significantly different (+0.45, p = 0.058) but full
  fine-tuning has more predictions within ±10 yr (p = 0.020). Single seed per model:
  intervals cover test sampling only, not training variance.
- Source/archive: LoC dated 4.6 yr better than Commons in the same decades, equally
  for the frozen-CLIP baseline, so fine-tuning does not create it. Archive pull
  c = 0.13 but the leave-one-archive-out interval includes zero; the first cluster
  bootstrap rejected 10.5% under a simulated null and was replaced. Splits group
  look-alikes, not archives: a held-out-archive test is the open check.
- Written dates: OCR at upscales 1/2/4 found year-like text in 25 photos. A first,
  unblinded pass flagged 19; two blind readers (no label, no OCR text) agree on 15
  (4 marginal calls dropped). No sign models read dates.
- An independent review of the analysis code found the estimator and overclaim
  issues above; all fixed and covered by tests.

### Stage 6
- Seeds (5 each, test MAE): selected 8.89 ± 0.06, full fine-tuning 8.31 ± 0.08; full
  wins by 0.58 [0.48, 0.68] (Welch t). The single-seed paired test (+0.45, p = 0.058)
  understated a consistent gap. Selection unchanged: it was made on validation.
- Held-out archives: on LoC test photos, unseen-archive models err 13.6 yr vs 6.2 for
  seen-archive models with as much data (+7.4 [5.1, 10.1], by collection). The LoC
  advantage over Commons (−4.9 excess) flips to +2.4: it is archive-specific.
- The first launch crashed after run 1 on a log line reading a non-metric field of the
  test metrics file; fixed and resumed without retraining.
