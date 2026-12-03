# Verify-First Incident Responder (SRE copilot)

An AI on-call agent that diagnoses a simulated outage, fixes it in a sandbox after human approval, and **verifies recovery** before reporting success. Built in three milestones: **framework → harness → evals**.

## What is in this folder
```
incident-responder/
├── CLAUDE.md                     # Claude Code reads this automatically every session
├── README.md                     # you are here
├── .gitignore
├── .claude/
│   ├── settings.json             # safe default permissions for Claude Code
│   └── commands/                 # /next-task, /run-evals, /review
├── docs/                         # LOCAL ONLY: gitignored, never committed
│   ├── PROGRESS.md               # living checklist; Claude Code's memory between sessions
│   ├── PLAN.md                   # ordered tasks, acceptance criteria, cut-line, demo scripts
│   ├── SPEC.md                   # requirements, architecture, technical contracts
│   ├── ENGINEERING.md            # coding guidelines, testing strategy, security and safety
│   ├── EVALS.md                  # suite design, metrics, judge calibration, model swap
│   └── decisions/ADR-0001-stack.md
├── runbooks/                     # agent-facing skills, one folder per fault class (created in M2)
├── evals/                        # suites, thresholds, calibration labels (created in M3)
└── scripts/
```
The code (`src/`, `tests/`, `pyproject.toml`, `justfile`) is created by Claude Code following the plan.

## Quick start
1. Copy this folder to where you want the repo, then:
   ```bash
   cd incident-responder && git init && git add -A && git commit -m "chore: initial project setup"
   ```
   `docs/` stays out of git (see `.gitignore`).
2. Install prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/), Claude Code.
3. Create `.env` from `.env.example` once task T0.1 has made it, and add your LLM API key(s). Never commit `.env`.
4. Start Claude Code in this folder: `claude`.
5. Paste the kickoff prompt below.

## Kickoff prompt (paste into Claude Code)
```
You are building the Verify-First Incident Responder. Read CLAUDE.md, then docs/PROGRESS.md and
docs/PLAN.md. Start with Milestone M1 (a working end-to-end vertical slice) and follow the
"M1 minimum" path in the plan first.
Work autonomously task by task using the loop in CLAUDE.md: plan, tests first, implement, run
`just ci`, update docs/PROGRESS.md, commit. Stop at the end of M1 and summarize what works, what
is cut, and what you need from me (API keys, model choices).
```
After M1, continue with: `Continue to M2 following CLAUDE.md.` and then `Continue to M3.`

## UI
Once task T1.7 is done, `just ui` opens a local Streamlit page. From there you can run an incident and follow each step, see the metric charts and the diagnosis, and click any piece of evidence to see the log line it cites. It can also replay a saved trace.

## Milestones
| Milestone | Theme |
| --- | --- |
| M1 | Framework: stand up the agent, with a local UI |
| M2 | Harness: safe and verified |
| M3 | Evals: prove it, swap models |

## Ground rules
**No real customer data**: synthetic or public data only. No real infrastructure or real credentials.
