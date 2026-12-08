# Plan

Deadline: Sun Dec 13 2026, 11:59 pm. Each stage stops for owner review.

## Stage 0: Repository setup
- [x] uv project, Python 3.12, PyTorch with MPS verified
- [x] Shared data utilities: config, paths, HTTP client, date/label policy, image processing, schema
- [x] Tests, ruff, mypy, CI (CPU-only PyTorch on Linux)
- [x] README with data-decision log

## Stage 1: Data
- [ ] `scripts/01_download_loc.py`: LoC adapter (resumable, throttled)
- [ ] `scripts/02_download_wikimedia.py`: Commons adapter (resumable, throttled)
- [ ] `scripts/03_dedup.py`: exact (sha256) + CLIP/FAISS near-duplicate removal
- [ ] `scripts/04_split.py`: train/val/test, 75–100 test per decade, leakage check
- [ ] `scripts/05_preview_test.py`: contact sheet of 20 random test photos
- [ ] Full download run; dataset counts in README
- [ ] **STOP: owner reviews counts and preview sheet**

## Stage 2: Human baseline tool
## Stage 3: Baselines
## Stage 4: Fine-tuning experiments
## Stage 5: Results notebook

## Review
_Per-stage notes go here._
