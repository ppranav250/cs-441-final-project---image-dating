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
