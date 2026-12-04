**Name:** [Name] · **Team:** [Team] · **Track:** [Track] · **Week:** 1 · **Topic / blip:** Agentic frameworks: stand up the agent

## What I tried
I built an incident-response agent as a LangGraph state graph: triage, a bounded loop over five read-only tools, then a typed diagnosis whose evidence must cite tool output. It runs on a seeded outage simulator.

## What worked (and how I checked it)
- Gemini 3.8 Flash got 9 of 9 held-out scenarios right, scored by script against built-in ground truth. All 26 real runs ($0.49 total) had valid citations first time.
- 620 offline, keyless tests cover strict typing, byte-identical simulator output, fake-secret leaks and a headless UI.
- Not done: applying or verifying fixes, other models, a real eval.

## What I'd reuse
- A seeded simulator with ground truth and red herrings, for mechanical scoring.
- A scripted fake model that answers only from tool output, so CI needs no key.
- A `CLAUDE.md` context pack that keeps Claude Code on task.

## What I'd warn others about
- Define enum categories, don't just name them. Gemini described a dropped index but labelled it `bad_config_deploy` (3 of 7 right); definitions gave 8 of 8.
- `import litellm` fetches a price map online unless `LITELLM_LOCAL_MODEL_COST_MAP=True`.
- LangGraph's `add_node` needs a parameter named `state` under strict mypy.

## Where is the documentation / Repo
[repo link]. [`README.md`](../../README.md) "Week 1 evidence" reproduces the checks; [`RUNS.md`](RUNS.md) lists every real run.

## What I'll demo
Live: `uv run responder run --seed 1 --fault missing_index --model primary`, plus `just graph`. Fallback: `reports/week1/sample-traces/20261204T051646Z-517bd9.jsonl`, replayed with `RESPONDER_TRACE_DIR=reports/week1/sample-traces just ui`.
