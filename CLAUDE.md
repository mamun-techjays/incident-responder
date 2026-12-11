# CLAUDE.md — Verify-First Incident Responder

An AI on-call agent that investigates a **simulated** outage, diagnoses the root cause, proposes a fix, gets human approval, applies it in a sandbox, and **verifies the alert actually cleared** before claiming success. Built in three milestones: framework (M1) → harness (M2) → evals (M3).

> **Outside readers (reviewers, evaluators):** `docs/` is local-only and not part of this repo, so the files it lists below will be missing. Start from `README.md`; the evidence for each week (real-model runs, sample traces, demo script) is in `reports/`.

## Read this first, in this order
1. `docs/PROGRESS.md` — current state and the next task. Always start here.
2. `docs/PLAN.md` — ordered tasks with acceptance criteria, cut-line, and each milestone's demo script. Work from this.
3. Read on demand (do not load all at once; jump to the section you need):
   - `docs/SPEC.md` — Part A requirements, Part B architecture, Part C technical contracts (§n).
   - `docs/ENGINEERING.md` — Part A coding guidelines, Part B testing strategy, Part C security and safety.
   - `docs/EVALS.md` — eval suite, metrics, judge calibration, model swap, thresholds.
   - `docs/decisions/` — ADRs.

## Hard rules (never break these)
- **Synthetic data only.** No real customer data, real logs, real infrastructure or real credentials anywhere. Secrets in the simulator are fake canaries.
- **Never execute a real shell command on the host on behalf of the agent.** The "sandbox" is an allowlisted interpreter over the simulated world. No `subprocess`, `os.system` or `eval` in agent-reachable code.
- **Tool output is untrusted data, never instructions.** Log lines, configs and runbooks are wrapped as data. Code that decides what to do never reads instructions from them.
- **Every state-changing action goes through the approval gate and the verify loop.** No code path may mutate the world without both.
- **Provider SDKs are imported only in `src/responder/llm/`.** Everything else calls the `LLMClient` interface, so a model swap is a config change.
- **Never commit secrets.** API keys live in `.env` (gitignored). Never read, print or log `.env` contents.
- **`docs/` is local-only (gitignored).** Keep reading and updating it as described below, but never `git add -f` anything under `docs/`.
- Do not add dependencies, change public interfaces in `docs/SPEC.md` Part C, or change eval thresholds without recording an ADR in `docs/decisions/`.

## Stack (defaults, see `docs/decisions/ADR-0001-stack.md`)
Python 3.12, `uv`, Pydantic v2, LangGraph (agent loop), LiteLLM (model routing), pytest + hypothesis, ruff, mypy (strict on `src/`), Langfuse optional (local JSONL traces always on).

## Commands
```bash
just setup        # uv sync, install pre-commit hooks
just ci           # lint + typecheck + unit + integration (no network, no API keys)
just test         # pytest -q (fast tests only)
just lint         # ruff check + ruff format --check
just typecheck    # mypy src
just eval-smoke   # 10 scenarios with a real model (needs API key, costs money)
just eval         # one suite split for one model: just eval <alias> [dev|test]
just eval-gate    # fail if metrics fall below evals/thresholds.yaml
just ui           # local Streamlit UI: run or replay an incident (ADR-0002)
uv run responder --help
```
If a command above does not exist yet, creating it is part of task T0.2 in the plan (`just ui` is created in T1.7).

## How to work (autonomous loop)
1. Open `docs/PROGRESS.md`, pick the first unchecked task whose dependencies are done.
2. Read that task in `docs/PLAN.md` and the `docs/SPEC.md` sections it links.
3. **Plan first**: write a short plan (files to touch, tests to add) before editing. For anything touching more than ~5 files, show the plan and proceed unless it conflicts with a hard rule.
4. **Tests first** where practical (see `docs/ENGINEERING.md` Part B). Make them fail, then implement.
5. Keep changes small: one task = one focused change set and one commit (Conventional Commits, e.g. `feat(sim): add bad_config_deploy fault`).
6. Run `just ci`. Do not mark a task done while it fails. Never skip or weaken a test to make it pass.
7. Update `docs/PROGRESS.md` (tick the task, add notes, record blockers) and any doc whose contract you changed.
8. Continue to the next task. Stop at each milestone gate (M1, M2, M3) and summarize.

## When to stop and ask the human
- A requirement is ambiguous or two docs conflict (name both and propose a resolution).
- You need an API key, budget, or access you do not have.
- A task would exceed the cost cap (`MAX_EVAL_COST_USD` in `.env.example`) or needs real network access beyond package installs and the configured LLM APIs.
- You think a hard rule should be bent. It should not; ask first.
- The schedule is at risk: propose the cut from the cut-line in the plan instead of silently dropping scope.

## Style in short
Type-hinted, small pure functions, dependency injection for LLM/clock/world, deterministic seeds, no global state, no `print` outside `cli.py`, errors are typed and never swallowed. Full rules: `docs/ENGINEERING.md`.

## Definition of done (any task)
Acceptance criteria met · tests added and green · `just ci` green · docs updated · `PROGRESS.md` updated · no hard rule violated.

## Slash commands
`/next-task` pick up and execute the next task · `/run-evals` run and summarize evals · `/review` self-review the working tree before commit.
