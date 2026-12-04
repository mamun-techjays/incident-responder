# Verify-First Incident Responder

An AI on-call agent for a **simulated** system. When an alert fires, it investigates with read-only tools, finds the root cause, and proposes a fix backed by cited evidence. From M2 on, a fix is applied only after a human approves it, and the agent reports success only after it **verifies that the alert actually cleared**.

Most "AI for ops" tools stop at a summary. This one has to prove its diagnosis: every claim cites a tool result, and the harness checks each citation.

It is built in three milestones: **framework → harness → evals**.

## Status

| Milestone | Theme | Status |
| --- | --- | --- |
| M1 | Framework: agent, simulator, CLI and local UI | Done |
| M2 | Harness: approval gate, sandbox, verify loop, guardrails | Not started |
| M3 | Evals: scenario suite, metrics, model swap, CI gate | Not started |

What works today:
- **Simulator:** a seeded world with four services (`api`, `db`, `cache`, `queue`) and three faults, at `easy` and `medium` difficulty, with red herrings at `medium`.
- **Agent:** investigates with five read-only tools and produces a typed diagnosis whose evidence is checked against the tool results.
- **Interfaces:** a CLI and a local Streamlit UI that run an incident live or replay a saved trace.
- **Offline mode:** a scripted stand-in model (`RESPONDER_LLM=fake`) runs everything offline, with no API key and no cost.

Not yet:
- **No fix is applied.** A run ends `ESCALATED` with the reason `unverified`: the diagnosis is ready, and a human must act on it. Applying fixes safely is M2.
- **Real-model results so far are a smoke test, not an evaluation.** With `gemini-3.8-flash` at `medium`, prompt v2 found the right cause in 8 of 8 runs on the seeds it was tuned on and 9 of 9 on held-out seeds, with every citation valid, for about $0.01–0.04 per run (table: [`reports/week1/RUNS.md`](reports/week1/RUNS.md)). Measuring accuracy properly is M3.

## Week 1 evidence

Verify it in three commands. You need no API key; run `just setup` first.

```bash
just ci                                                  # 617 offline tests: lint, strict types, unit, integration, property, security, UI
RESPONDER_LLM=fake uv run responder run --seed 1 --fault missing_index   # a full run with the scripted offline model
RESPONDER_TRACE_DIR=reports/week1/sample-traces just ui  # replay real Gemini runs ("Replay a trace" in the sidebar)
```

[`reports/week1/`](reports/week1/) holds the week's write-up, a table of every real-model run scored against ground truth ([`RUNS.md`](reports/week1/RUNS.md)), and sample traces of good and failed runs.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed) and [just](https://just.systems/).

```bash
just setup                      # install dependencies and pre-commit hooks
just ci                         # lint, typecheck and all tests, offline (no key, no network)
```

### Run offline (no API key)

```bash
export RESPONDER_LLM=fake       # use the scripted stand-in model

uv run responder sim list                                    # faults and difficulties
uv run responder sim show --seed 7 --fault missing_index     # the alert and the deploys so far
uv run responder run --seed 7 --fault missing_index          # investigate and diagnose
just ui                                                      # the same in a browser
```

### Run with a real model

```bash
cp .env.example .env            # then add GEMINI_API_KEY (the default models are Gemini)
uv run responder run --seed 7 --fault bad_config_deploy --model primary
```

A run makes 4–8 model calls and costs about $0.01–0.04 on the default model. Per-run budgets in `config/agent.yaml` stop runaway runs. Never commit `.env`.

## Using it

### CLI

```
responder [--env-file PATH] COMMAND
  sim list                          faults and difficulties the simulator knows
  sim show --seed N --fault F       the alert and deploys, as the agent starts (--truth adds the answer)
  run --seed N --fault F            run the agent, print the diagnosis, write a trace
      [--difficulty easy|medium] [--model ALIAS]
```

Example (offline, trimmed):

```
Diagnosis: missing_index in db (confidence 0.80)
  Deploy d-881c21 to db at minute 262 dropped the index on orders.customer_id; queries on it
  now scan the whole table and query_p95_ms rose above 1000.
Evidence:
  2. tc_4 get_deploy index.orders.customer_id: That deploy removed index.orders.customer_id (it was btree).
     shows: index.orders.customer_id: btree -> (unset)
  4. tc_5 search_logs L2257: WARN at minute 265: slow query: 1969 ms, plan: Seq Scan on orders ...
Proposed fix (not applied): create_index {"column": "customer_id", "table": "orders"}

Outcome: escalated (unverified). Diagnosis ready, fix not applied: a human must review it and act.
```

Each `shows:` line is what the harness found at that citation, so you can check the claim yourself.

Exit codes:
- `0`: the run finished. An escalation is a valid outcome.
- `2`: a usage, config, simulator or model-call error.
- `3`: the run stopped on a budget.

### UI

`just ui` starts a Streamlit app on `localhost` with usage statistics turned off.
- **Run an incident:** pick a fault, seed, difficulty and model, and watch the steps as they happen.
- **Read the result:** metric charts show the alert threshold. Open any evidence item to see the exact log line or metric window it cites.
- **Replay:** any saved trace from `traces/` renders the same view as a live run.
- **No actions:** M1 has no buttons that act on the system.

### Traces

Every run writes `traces/<run_id>.jsonl`: one event per line for the run start, each graph node, every model call (with tokens and cost), every tool call and result, budget checks and the result.
- **Secrets:** an event that contains a fake secret is written with its payload withheld.
- **Location:** set `RESPONDER_TRACE_DIR` to write traces somewhere else.

## How it works

The agent is a LangGraph state graph. LangGraph drew this diagram from the compiled graph (`just graph`), and a test fails if this copy stops matching the code.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	triage(triage)
	investigate(investigate)
	diagnose(diagnose)
	finalize(finalize)
	escalate(escalate)
	__end__([<p>__end__</p>]):::last
	__start__ --> triage;
	diagnose -.-> escalate;
	diagnose -.-> finalize;
	investigate -.-> diagnose;
	investigate -.-> escalate;
	triage --> investigate;
	escalate --> __end__;
	finalize --> __end__;
	investigate -.-> investigate;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

How to read it:
- **Solid edges are fixed. Dotted edges are routing decisions**, made by two plain functions in `agent/graph.py`: `route_after_investigate` and `route_after_diagnose`.
- **`investigate` loops on itself.** Each pass is one model call, and the read-only tools the model asks for run inside that node. The loop ends when the model asks for no more tools, or when only the model calls kept for the diagnosis are left.
- **`escalate` takes any run that has to stop:** a spent budget (`budget`), citations still bad after one repair (`guardrail`), or no confident cause (`unknown_cause`).
- **In M1 both ends report `ESCALATED`.** `finalize` hands a human the diagnosis and proposed fix, with reason `unverified`, because no fix is applied yet. M2 adds approve, apply and verify steps, and only verify can report `RESOLVED`.

- **Agent** (`agent/`): a LangGraph state machine. The nodes are plain functions, so they can be tested without LangGraph.
  - The model investigates with `search_logs`, `get_metrics`, `read_config`, `list_deploys` and `get_deploy`. It then returns a `Diagnosis`: category, culprit, summary, evidence, confidence and a proposed fix.
  - Every evidence item cites a tool call and a ref that must appear in its result: a log line id (`L123`), a metric window (`api.error_rate@410-425`), a config key or a deploy id.
  - Bad citations get one repair attempt. If they are still bad, the run escalates.
- **Simulator** (`sim/`): logs and metrics are computed lazily from the seed and the state at each minute.
  - The same seed always gives the same world, byte for byte.
  - The agent can't see the future, and anything it has read never changes.
  - Fixes take effect from the next minute. Wrong fixes do not clear the alert.
- **LLM layer** (`llm/`): one `LLMClient` interface behind LiteLLM, so swapping models is a config change.
  - Structured output is validated locally and repaired up to twice.
  - Cost is priced from our own table.
- **M2 adds:**
  - an approval gate and a credential broker;
  - a sandboxed executor;
  - a verify loop that waits, re-reads the alert metric and only then reports `RESOLVED`;
  - a context manager, runbooks, incident memory and injection defenses.

### Faults

| Fault | What goes wrong | Alert | Correct fix |
| --- | --- | --- | --- |
| `bad_config_deploy` | An api deploy cuts `db.pool.max_connections` from 100 to 5 | api `error_rate` > 5% | Roll back the deploy |
| `memory_leak` | A new api version leaks memory steadily | api `memory_pct` > 90% | Roll back the deploy (a restart only buys time) |
| `missing_index` | A db migration drops the index on `orders.customer_id` | db `query_p95_ms` > 1000 | `create_index(orders, customer_id)` |

Each fault has its own symptoms and trips only its own alert. At `medium`, red herrings such as disk warnings, cache retries, a high but flat cache memory and an old slow query compete for attention. Planned: `expired_cert`, `disk_full`, `downstream_timeout`, the `hard` difficulty, prompt-injection scenarios and unfixable incidents.

## Safety design

These rules are enforced in code and backed by tests, not left to prompts:
- **Synthetic data only.** There are no real systems, logs or credentials. Secrets in the simulator are fake `CANARY-` values. Tools never see them, and a backstop still checks for them: a tool result containing one is withheld before the model sees it, and so is a trace event's payload.
- **Read-only investigation.** Tools get a `WorldView` with no actions and no secret values. Nothing in agent-reachable code runs a shell command: `subprocess`, `os.system`, `eval` and `exec` are banned in `src/`.
- **Tool output is untrusted data.** Results reach the model wrapped and marked as data, and code never takes instructions from them. The CLI and UI print untrusted text as plain text, never as markdown or HTML.
- **Only the harness may change the world.** The model can only propose a fix. In M2 every change goes through the approval gate and the verify loop.
- **Provider SDKs live only in `llm/`**, and a test enforces that boundary.
- **Budgets:** tool calls, model calls, tokens and cost are capped per run (`config/agent.yaml`). Going over escalates the run instead of letting it continue.

## Configuration

| Where | What |
| --- | --- |
| `config/models.yaml` | Model aliases `primary`, `small` and `large`, currently Gemini 3.8 Flash, 3.5 Flash-Lite and 4 Carbon. Each sets its LiteLLM model id, reasoning effort and prices. Code refers to aliases only, so moving to another provider is an edit here. |
| `config/agent.yaml` | Per-run budgets, verify timing and context limits |
| `.env` (from `.env.example`) | `OPENAI_API_KEY`, `GEMINI_API_KEY`, `RESPONDER_LLM` (`fake` = offline), `RESPONDER_TRACE_DIR`, `MAX_EVAL_COST_USD` (M3), Langfuse keys (export not built yet) |

No temperature is sent to any model. Each alias sets a reasoning effort instead, which is recorded with every run.

## Development

| Command | What it does |
| --- | --- |
| `just setup` | Install dependencies and the pre-commit hooks |
| `just ci` | Ruff lint and format check, strict mypy and every offline test |
| `just test` | Fast offline tests only |
| `just ui` | The local Streamlit UI |
| `just graph` | Print the agent graph as LangGraph draws it (Mermaid), for the README |
| `just eval-smoke`, `just eval`, `just eval-gate` | Eval runs and the quality gate (M3; they need a key and cost money) |

About the tests:
- **Layout:** `tests/unit`, `integration`, `property` (hypothesis), `security` and `live`.
- **Offline:** CI needs no network and no API key. The UI is tested headless with Streamlit's `AppTest`.
- **Live tests:** they call real providers and run only on request: `uv run --env-file .env pytest -m live`.

Stack: Python 3.12, uv, Pydantic v2, LangGraph, LiteLLM, Typer, Streamlit, pytest with hypothesis, ruff and mypy.

### Layout

```
src/responder/
├── sim/            seeded world, faults, red herrings, scenario generator, read-only WorldView
├── tools/          read-only tools, registry and runner (every call recorded as tc_N)
├── agent/          LangGraph graph, nodes, prompts, evidence checks, scripted offline model
├── llm/            LLMClient interface, LiteLLM client, structured-output repair, pricing
├── harness/        budgets and guardrails (approval, sandbox and verify arrive in M2)
├── observability/  JSONL traces
├── ui/             Streamlit app and its pure view model
├── incident.py     the one traced run path, shared by the CLI and the UI
├── settings.py     environment switches shared by the CLI and the UI
└── cli.py          the `responder` command
config/             models.yaml, agent.yaml
tests/              unit, integration, property, security, live
```

## Working on it with Claude Code

This repo is built task by task with Claude Code. `CLAUDE.md` holds the hard rules and the work loop:
1. Plan.
2. Write tests first.
3. Implement.
4. Run `just ci`.
5. Update the progress log.
6. Commit.

The slash commands are `/next-task`, `/review` and `/run-evals`.

The design docs are kept locally in `docs/` and are not committed. That covers the plan, specification, engineering guidelines, eval design, decision records (ADRs) and progress log. What each week shipped, and the evidence for it, is in `reports/`.

## Ground rules

No real customer data, real logs, real infrastructure or real credentials, anywhere. Synthetic or public data only.
