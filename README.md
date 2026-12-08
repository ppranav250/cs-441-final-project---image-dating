# Dating Historical Photographs (1860–1999)

CS 441 (UIUC, Fall 2026) final project. Given a historical photograph, estimate
the year it was taken.

The core question, following instructor feedback, is **how to get the most out
of fine-tuning pretrained vision models** for this task: regression vs. decade
classification vs. decade probabilities → expected year, across backbones
(ResNet-50, ConvNeXt-Tiny, CLIP image encoder) and fine-tuning depths. Frozen
features with linear/KNN heads are reported as baselines only.

## Status

| Stage | Description | Status |
|---|---|---|
| 0 | Repository, environment, shared data utilities | ✅ done |
| 1 | Data: download, label, resize, de-duplicate, split | 🔄 in progress |
| 2 | Human-baseline guessing tool | ⏳ |
| 3 | Baselines (median, CLIP + ridge/logistic, KNN, image-stats RF) | ⏳ |
| 4 | Fine-tuning experiments | ⏳ |
| 5 | Results notebook | ⏳ |

## Quickstart

Requires macOS on Apple silicon (training uses PyTorch's MPS backend) and
[uv](https://docs.astral.sh/uv/).

```bash
make setup     # uv sync --locked: creates .venv with pinned dependencies
make check     # ruff + mypy + offline tests
```

Every pipeline step is a plain script under `scripts/`, run with `uv run`:

```bash
uv run python scripts/01_download_loc.py --help
```

Large artefacts go to `data/` (git-ignored; relocate with `PHOTODATE_DATA_DIR`).

## Repository layout

```
configs/            YAML configs; every tunable number lives here
src/photodate/      library code (imported by scripts and the notebook)
  data/             Stage 1: HTTP client, date parsing, image processing, schema
scripts/            numbered, runnable pipeline steps
metadata/           committed CSVs: per-source records, final pool with splits
results/            committed result tables and figures
notebooks/          the final results notebook (Stage 5)
tests/              pytest suite (offline by default)
data/               images, caches, embeddings (git-ignored)
checkpoints/        model checkpoints (git-ignored)
```

## Data sources and rights

| Source | Access | Rights handling |
|---|---|---|
| Library of Congress | [loc.gov JSON API](https://www.loc.gov/apis/) | Rights statement stored per photo (`rights` column) |
| Wikimedia Commons | [MediaWiki Action API](https://commons.wikimedia.org/w/api.php) | Licence stored per photo (`rights` column) |

Images are downloaded only for non-commercial academic research and are not
redistributed in this repository; only metadata (URLs, dates, rights) is
committed. Requests are throttled below each provider's published limits and
carry a descriptive User-Agent with a contact URL, per the
[Wikimedia User-Agent policy](https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy).

## Data decisions

Every decision that changes which photos are in the dataset, or what their
labels are, is logged here with its rationale. Config values live in
[`configs/data.yaml`](configs/data.yaml).

| # | Decision | Rationale |
|---|---|---|
| D1 | Label range is **1860–1999 inclusive** (14 decades, 1860s–1990s). | The brief says 1860–2000; including 2000 would create a 2000s "decade" with one valid year, a degenerate class for decade classification. |
| D2 | A label is an **exact year**, or a **range whose span (end − start) ≤ 5 years**, labelled by its **midpoint** (e.g. 1920–1925 → 1922.5). Month/day detail is ignored. | Project spec. Midpoint minimises worst-case label error (≤ 2.5 yr). |
| D3 | **Approximate dates are rejected**: `ca.`, `circa`, `c.`, `about`, `probably`, `?`, `~`. | "Skip vague dates": an approximate date has no stated error bound. |
| D4 | **Decade-only dates are rejected**: `1920s`, `192-`, `192X`, "19th century". | Span ≥ 9 years, violating D2. |
| D5 | **Bracketed dates are accepted** (`[1923]`) unless uncertain inside (`[1923?]`). | Brackets mean the date was supplied by the cataloguer, not printed on the item; it is still a definite date. |
| D6 | Ranges that **straddle a boundary** (e.g. 1858–1862) are rejected. | Part of the interval is out of scope. |
| D7 | Images are resized so the **short side is 256 px** (Lanczos), saved as JPEG q92. Sources with a short side **< 256 px** (never upscaled) or **aspect ratio > 4:1** are skipped. 16-bit scans are percentile-normalised to 8-bit. | Spec (256 px); upscaling or extreme strips/panoramas add little signal. |
| D8 | Collection is **capped per decade per source** (`target_per_decade_per_source`). | Prevents prolific eras (e.g. 1930s–40s FSA/OWI) from dominating the pool. |
| D9 | Near-duplicates are found with **CLIP ViT-B/32 image embeddings + FAISS**, cosine similarity **> 0.95**; one representative per duplicate cluster is kept. | Spec; removes re-scans, crops and prints of the same negative. |
| D10 | Train/val/test are drawn **at random from the combined pool** (not split by source), and **no photo or its near-duplicate appears in two splits**. | Instructor guidance; prevents leakage. |
| D11 | Test set targets **75–100 photos per decade** where possible. | Spec; balanced per-decade evaluation. |
| D12 | The HTTP User-Agent contact is the repository URL, never a personal email. | No personal information in the codebase. |

<!-- Stage 1 agents append D13+ below this line. -->

## Dataset counts

_Filled in when Stage 1 completes._

## Experiment results

_Filled in from Stage 3 onwards. Model selection uses the validation set only;
each final model is evaluated on the test set exactly once._
