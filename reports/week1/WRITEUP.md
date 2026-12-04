# Rise Up: Week 1 write-up (Engineering, frameworks)

**Name:** _(fill in)_ · **Team:** _(fill in)_ · **Track:** Engineering · **Week:** 1 · **Topic / blip:** LangGraph, a verify-first incident-response agent

## What I tried
I built an AI on-call agent with LangGraph. When an alert fires in a simulated system, it investigates with read-only tools and returns a typed diagnosis with a proposed fix. Every claim in the diagnosis cites a tool result, and the harness checks each citation before accepting it.

Week 1 is the framework, so the agent diagnoses and proposes but does not fix. Week 2 adds the approval gate and a verify loop, which reports success only after the alert actually clears. Week 3 adds evals.

## What worked, and how I checked it
- **A real model finds the right cause.** I used Gemini 3.8 Flash at reasoning effort `low` on `medium` difficulty, which has red herrings. Each run is scored against the scenario's built-in ground truth by a script, not by eye.
  - On held-out seeds, which were never used while writing the prompt: 9 of 9 (seeds 11–13 for each of the three faults).
  - On the seeds I tuned the prompt on: 8 of 8 with prompt v2, after 3 of 7 with v1 (see the warning below). Two more runs I started by hand were also right.
  - Every citation in every run was valid on the first try, and no trace contains a secret.
  - A run costs $0.010–0.038 and takes 13–33 s (one hand-started run took 61 s). All 26 runs together cost $0.49.
  - The full table is in [`RUNS.md`](RUNS.md).
- **`just ci` runs 617 tests offline, with no key and no network.** They cover:
  - lint and strict types;
  - unit and integration tests, and property tests (hypothesis) on the simulator;
  - security tests: the provider SDK boundary, no shell or `eval`, and no fake secret leaking into results or traces;
  - the Streamlit UI, driven headless with `AppTest`.
- **Deliberate bugs are caught.** I broke the code on purpose in 21 ways, such as rendering a log line as markdown, accepting an unresolved citation, or skipping a fault's index check. Each one made a test fail.
- **Real runs replay in the UI.** Open the [sample traces](sample-traces/) with `RESPONDER_TRACE_DIR=reports/week1/sample-traces just ui`.

## What I'd reuse
- **An incident simulator with ground truth** (`src/responder/sim/`). Seeded worlds with faults, red herrings and a correct answer built in, which makes them ready for evals.
- **A citation checker** (`src/responder/agent/evidence.py`). The model must cite a tool call id and a ref found in that call's result. Bad citations get one repair attempt, then the run escalates.
- **A scripted offline model** (`src/responder/agent/scripted.py`, `src/responder/llm/fake.py`). It answers only from tool output, so CI, demos and UI tests run without a key.
- **Traces with a replay viewer** (`src/responder/observability/trace.py`, `src/responder/ui/`). One JSONL event per step, model call and tool call. The same view model renders a live run and a replay.
- **A model-swap layer** (`src/responder/llm/`). One `LLMClient` interface over LiteLLM, with structured output validated and repaired locally. Moving from OpenAI to Gemini was a one-file config edit.

## What I'd warn others about
- **Define your output categories.** With prompt v1, Gemini's own summaries said "removed the btree index … sequential scans" and "introducing a memory leak", yet it labelled both `bad_config_deploy`, because a deploy triggered them. The categories had names but no meanings. Defining each one by what is broken fixed it.
- **`import litellm` fetches a price map from the internet** unless `LITELLM_LOCAL_MODEL_COST_MAP=True` is set before the import. That silently breaks offline CI.
- **Streamlit's defaults are wide open.** It listens on every network interface and sends usage statistics; `.streamlit/config.toml` turns both off. Links to Streamlit's bundled agent skill also appeared in `.claude/skills` and `.agents/skills`, pointing into `.venv`. Ignore them, or they ship broken.
- **LangGraph and mypy:** `add_node` expects a callable with a parameter named `state`, so a `Callable[[State], …]` fails type checking.
- **Gemini tool-call ids carry thought signatures.** Pass them back unchanged.
- **Don't let a simulator heal itself.** An automatic restart would clear the alert with no fix, so the verify loop would credit a wrong fix.
- **Token use grows without context management.** The memory-leak runs reach 46k of the 60k-token budget because raw tool results are resent every turn. A context manager is planned for week 2.

## Where is the documentation / repo
- **Repo:** _(org repo link from your POC)_
- **How to run and verify:** [`README.md`](../../README.md), section "Week 1 evidence".
- **Evidence:** this folder, which holds the write-up, [`RUNS.md`](RUNS.md) and the [sample traces](sample-traces/).

## What I'll demo
1. **The real graph:** `just graph`, then the README's diagram. It is the compiled LangGraph graph, not a slide.
2. **Live run:** `just ui`, then run `missing_index` seed 1 (about 15–20 s). The steps stream live: tool calls, model calls and the metric chart with the alert threshold.
3. **Evidence:** open the evidence items to show the exact slow-query log line and the metric window they cite. Then show the run's `traces/<run_id>.jsonl` next to it.
4. **Failure story:** replay the prompt-v1 trace, which labelled a dropped index as a bad config, and show what prompt v2 changed.
5. **Limits:** no fix is applied yet. Week 2 adds approval, apply and verify.
- **Fallback:** a 2-minute screen recording, plus `RESPONDER_TRACE_DIR=reports/week1/sample-traces just ui` (no network needed).

## Show & Tell draw entry
- **Framework used:** LangGraph, with LiteLLM behind my own `LLMClient`. The model is Gemini 3.8 Flash.
- **Use case and architecture:**
  - An on-call agent diagnoses a simulated outage (api, db, cache, queue; three fault types with red herrings). Every claim cites a tool result.
  - The flow is a LangGraph state machine: triage → investigate (5 read-only tools) → diagnose (typed, evidence-checked) → finalize or escalate. Every step goes to a JSONL trace, and a Streamlit UI shows runs live or replays them.
  - The README shows the graph as LangGraph draws it from the compiled code (`just graph`). A test fails if the README copy stops matching the code.
- **What's working, plus latency and guardrail lessons:**
  - 9 of 9 on held-out scenarios, every citation valid, 13–33 s and about $0.01–0.04 per run.
  - Latency is almost all model calls. The memory leak is the slowest case, because the agent must look about two hours back.
  - Guardrails are enforced in code, not left to the prompt: tool output is wrapped as untrusted data, citations are checked, fake secrets are withheld, and budgets stop runaway runs.
  - The lesson: an undefined output category cost more accuracy than anything else.
- **Where I need help / blockers:** nothing technical is blocking. Open questions:
  - where the repo should live;
  - for week 2, whether to build the approval gate on LangGraph's `interrupt()` or as my own gate.
