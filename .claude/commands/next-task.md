---
description: Pick up and execute the next unchecked task from the implementation plan
argument-hint: [optional task id, e.g. T1.3]
---
Follow the autonomous loop in CLAUDE.md.

1. Read `docs/PROGRESS.md`. Task to do: `$ARGUMENTS` if given, otherwise the first unchecked task whose dependencies are done.
2. Read that task in `docs/PLAN.md` and only the `docs/SPEC.md` sections it links.
3. Write a short plan (files, tests, risks). If it conflicts with a hard rule in CLAUDE.md, stop and ask.
4. Write failing tests first, then implement.
5. Run `just ci` until green. Never weaken a test to pass.
6. Update `docs/PROGRESS.md` (tick, notes, blockers) and any changed contract docs.
7. Commit with a Conventional Commit message.
8. Report in 5 lines: what changed, tests added, `just ci` result, what is next, anything blocked.
