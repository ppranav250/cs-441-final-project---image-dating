# Lessons

Patterns learned from corrections, so the same mistake is not repeated.

- Verify third-party versions (GitHub Actions majors, library APIs) against
  current sources before pinning them; remembered versions go stale.
- Pin GitHub Actions by full commit SHA with a version comment. Some actions
  (e.g. setup-uv) publish only immutable exact tags, so a floating `@v10`
  does not resolve and CI fails at job setup.
- Run GitNexus with `--index-only`; the default mode injects its own rules into
  CLAUDE.md/AGENTS.md and adds skill files to the repo.
- Anchor root-level ignore patterns (`/data/`, not `data/`): an unanchored
  directory pattern also matches source packages with the same name
  (`src/photodate/data/`), silently leaving code out of commits. After the first
  commit, check `git ls-files` against the source tree.
- torch and faiss-cpu each bundle libomp on macOS; loading both in one process
  aborts (OMP Error #15). Keep FAISS code paths free of torch imports.
- Quote provider rate limits from their current docs, never from memory: the
  LoC limit is 20 req/min (1 h block), not the "20 req / 10 s" first written
  into the config. Adapters should enforce the published limit as a floor.
- Never keep a repo with a .venv inside an iCloud-synced folder
  (~/Documents, ~/Desktop): iCloud sets UF_HIDDEN on dot-directories and
  Python >= 3.12 skips hidden .pth files, silently breaking editable installs.
- Commit messages describe the change itself; no project-stage labels
  ("Stage 3 ...") and nothing from planning conversations.
- Never run CPU-heavy work (torch CPU tests, feature extraction) while timing
  or training on MPS: it starved kernel dispatch and halved ResNet-50
  throughput in the timing pass. Measure on a quiet machine.
- Do not set `channels_last` on MPS without measuring: it cut ResNet-50 and
  ConvNeXt training throughput by about 2x.
