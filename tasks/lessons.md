# Lessons

Patterns learned from corrections, so the same mistake is not repeated.

- Verify third-party versions (GitHub Actions majors, library APIs) against
  current sources before pinning them; remembered versions go stale.
- Pin GitHub Actions by full commit SHA with a version comment. Some actions
  (e.g. setup-uv) publish only immutable exact tags, so a floating `@v10`
  does not resolve and CI fails at job setup.
- Run GitNexus with `--index-only`; the default mode injects its own rules into
  CLAUDE.md/AGENTS.md and adds skill files to the repo.
