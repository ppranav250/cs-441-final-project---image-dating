# Project guide for coding agents

CS 441 final project: estimate the year (1860–1999) a historical photo was taken.
The README is the source of truth for data decisions, dataset counts and results.

## Ground rules

- **Stages are gated.** Work happens in stages (see README "Status"); the owner
  reviews each one before the next begins. Do not start a later stage unasked.
- **Test set discipline.** Select every hyperparameter on validation. Each final
  model touches the test set once; log that run in the README.
- **Log data decisions.** Anything that changes which photos are included or how
  they are labelled gets a numbered row in README "Data decisions", plus its
  value in `configs/*.yaml` (no magic numbers in code).
- **No personal information** anywhere in the repo: no emails, names, local
  absolute paths, tokens. The HTTP contact is the repository URL.
- **Labels go through `photodate.data.dates.label_from_interval`.** Never
  reimplement the label policy in an adapter.
- **Device:** `photodate.device.get_device()` (MPS; CPU only with
  `PHOTODATE_ALLOW_CPU=1`). Hardware: 16 GB unified memory: size batches for it.
- **Long jobs** (downloads, training) must be resumable: skip finished work on
  restart, checkpoint every epoch, write outputs atomically.

## Layout

- `src/photodate/`: importable library; `scripts/NN_*.py`: thin CLIs (argparse,
  `setup_logging()`, call library code); `configs/`: YAML; `metadata/`,
  `results/`: committed outputs; `data/`, `checkpoints/`: git-ignored.
- Shared Stage 1 contract: `photodate.data.schema.PhotoRecord` columns, written
  with `RecordWriter` to `metadata/sources/<source>.csv`; images saved with
  `photodate.data.images.process_and_save` to `paths.image_path(source, id)`.

## Quality bar

```bash
make check   # ruff check + ruff format --check + mypy + pytest (offline)
```

All must pass before committing. New logic needs tests; network tests carry
`@pytest.mark.network`, model-weight downloads `@pytest.mark.slow`.

## Commits

Conventional Commits (`feat(data): …`, `fix(train): …`, `docs: …`), imperative
mood, subject ≤ 72 chars, body explains *why*. One logical change per commit.
