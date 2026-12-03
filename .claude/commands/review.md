---
description: Self-review the working tree against the project rules before committing
---
Review `git diff` (staged and unstaged) as a strict reviewer. Check, in order:

1. **Hard rules** in CLAUDE.md: synthetic data only, no real shell, tool output treated as data, approval gate + verify loop on every mutation, provider SDKs only in `src/responder/llm/`, no secrets.
2. **Spec conformance**: public interfaces match `docs/SPEC.md` Part C; if they differ, the doc is updated in the same change.
3. **Tests**: new behavior has tests; edge cases and failure paths covered; no skipped or weakened tests; tests need no network or API keys.
4. **Guidelines** in `docs/ENGINEERING.md` (Part A coding, Part C security): types, small functions, dependency injection, determinism, error handling, logging.
5. **Scope**: nothing unrelated to the task; no speculative features.

Output a short list: BLOCKERS (must fix), SHOULD FIX, NITS. Then fix the blockers and re-run `just ci`.
