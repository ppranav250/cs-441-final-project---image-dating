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
- [ ] **STOP: owner reviews baselines and study results**

## Stage 5: Results notebook
- [ ] MAE, % within ±10 yr, decade accuracy; bootstrap 95% CIs; paired bootstrap between models
- [ ] Models vs human guesses; error by decade; decade confusion matrix
- [ ] Best/worst prediction gallery; grayscale-converted test results
- [ ] Test error by source (LoC vs Commons) and by the largest collections, to check
      whether models learn archive style rather than era
      (LoC `collection` is an archive; Commons `collection` is a topical year
      category, so archive-level analysis applies to LoC only)
- [ ] Flag test photos with a date written in the image (mounts, captions) and report
      model and human error with and without them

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
