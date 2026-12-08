# Decisions

Why this agent runs on LangGraph, what was compared, and what building on it taught. The detailed decision records (ADRs) are kept locally in `docs/decisions/`; this file is the public summary.

## 1. Agent framework: LangGraph (decided 2026-12-04, re-checked 2026-12-05)

### What the agent needs

- **A fixed order that code controls:** investigate, diagnose, and from M2 approve, fix and verify, with a safe "escalate" exit. The model picks which tools to call, never which step comes next, and log text never steers the flow.
- **A pause for human approval** before any fix is applied (M2).
- **Hard limits** on tool calls, model calls, tokens and cost per run.
- **Any model:** Gemini today, and a model swap in M3.
- **Offline tests and our own traces,** so evals can be repeated and every step checked afterwards.

### How the frameworks compare

Only LangGraph was built, along with a no-framework loop to compare against (below). The others were judged from their documentation and published comparisons.

| Framework | Fit | Why |
| --- | --- | --- |
| **LangGraph** | **Best** | An explicit graph in Python: code decides each step. A built-in pause for approval (`interrupt()`, planned for M2). Works with any model. |
| Pydantic AI | Good alternative | Python, type-safe and less code. But a fixed flow needs its separate graph add-on (`pydantic-graph`), which is less proven for a strict pipeline. |
| OpenAI Agents SDK | Okay | Quick to start and works with other providers. But its flow is looser (agents hand off to each other), and its built-in tracing goes to OpenAI's dashboard by default. |
| Google ADK | Okay | Python and Gemini-friendly. But the model routes between agents, and its tooling leans towards Google Cloud. |
| Mastra | Weak here | Good workflows with pause and resume, but TypeScript: the Python simulator would need a rewrite. |
| CrewAI | Weak | Built for teams of role-playing agents. This is one agent with a strict flow. |
| Claude Agent SDK | Weak | Built for coding agents on Claude models. It would break the Gemini setup and the M3 model swap. |

### Why LangGraph

- **The flow is the code.** The incident flow is a small state machine, and LangGraph writes it directly in Python. The README's diagram is drawn from it.
- **It stays out of the way.** It is imported in one file; every step is a plain function tested without it. The model layer, tools, tracing and evals are our own.
- **The cost is paid.** It takes more code to set up than the others (adapters for our typed state), but that is done, and M2 adds steps to the graph instead of a rewrite.

### Spikes

Both spikes run the same task: diagnose an incident in the seeded simulator, with the same five read-only tools, prompts and evidence check.

| | Spike 1: raw loop, no framework | Spike 2: minimal LangGraph agent |
| --- | --- | --- |
| Code | [`src/responder/agent/raw_loop.py`](src/responder/agent/raw_loop.py): one function of about 60 lines | [`src/responder/agent/graph.py`](src/responder/agent/graph.py) plus [`agent/nodes/`](src/responder/agent/nodes/): five nodes and two routing functions |
| Run it | `RESPONDER_LLM=fake uv run responder raw-loop --seed 2 --fault memory_leak` | `RESPONDER_LLM=fake uv run responder run --seed 2 --fault memory_leak` |
| Offline result (scripted model) | Diagnoses all ten incident types correctly (`tests/integration/test_raw_loop.py`) | Same, plus 20 of 20 golden cases (`responder golden`) |
| Real-model result | Not yet run on Gemini | Week 1: 9 of 9 on held-out seeds, 26 runs in all ([`reports/week1/RUNS.md`](reports/week1/RUNS.md)). Week 2, prompt v3 with seven new incident types: 16 of 17 on seeds 1 and 2 ([`reports/week2/RUNS.md`](reports/week2/RUNS.md)) |
| Has | Model call, tool calls, wrapped results, a step limit, structured diagnosis, evidence check | All of that, plus token and cost budgets, an evidence retry, escalation reports, a JSONL trace of every step, and a live UI |

**On timing:** LangGraph was chosen in ADR-0001 from the documentation, before either spike. Spike 2 was the first build of the agent (task T1.5) and tested that choice; it became the product. Spike 1 was written after the week 1 review, as a no-framework baseline. It checks the choice rather than having made it.

**Not done:** a spike of any other framework. It would add a dependency, and the decision did not depend on it. Pydantic AI is the first to try if LangGraph's approval pause disappoints in M2.

### What was tedious in the raw loop

The loop itself is short and easy to read, top to bottom. For a single "question, tools, answer" agent it would be enough. The tedium is everything around it, and it grows with the incident flow:

1. **Message bookkeeping.** Each tool result must go back with the provider's tool-call id unchanged (Gemini carries its thought signature on it), right after the assistant message that asked for it. Get the order or an id wrong and the provider can reject the request, or the model can lose track of which result answers which call. Nothing in the loop's structure prevents it.
2. **Every stop condition is another exit.** The step limit is a `for ... else`; "the model is done" is a `break`; a bad diagnosis and a broken reply are two more returns, each building its own result. Token and cost budgets, an evidence retry and an escalation report would each add more exits, so the spike leaves them out.
3. **Routing and work are tangled.** "Keep investigating, diagnose, or give up?" is an `if` buried inside the code that runs tools. In the graph, the same decision is one small pure function (`route_after_investigate`), tested on its own.
4. **No pause or resume.** Waiting for a human approval (M2) means saving the messages, the tool records and the step number, and re-entering the loop in the middle. That would be hand-written serialization of the loop's local variables.
5. **Tracing by hand.** Every exit needs its own logging. The spike writes no trace at all. The graph gets a `node_enter` and `node_exit` for every step from one wrapper.
6. **M2 makes it worse.** Approve, apply and verify, with up to two fix attempts, means a loop inside a loop with its own exits. The graph adds nodes and edges instead.

## 2. Reflection: what LangGraph made easy, and what got in the way (2026-12-04, end of week 1)

### Easy

- **The flow is the code.** `_wire()` in `agent/graph.py` reads like the design diagram, and the README's diagram is drawn from the compiled graph (`just graph`), with a test that fails if the two disagree.
- **Nodes stay plain.** Each node is a function `(state, deps) -> update`, so the node tests never start LangGraph. The framework is imported in one file only, and a test enforces that.
- **Decisions are tiny and separate.** Each of the two routing functions is a few lines. Every stop (budget, bad citations, unknown cause) sets `state.stop` and goes to one `escalate` node, so there is one report path instead of one per failure.
- **A backstop for free.** `recursion_limit` hard-stops any loop the budget somehow misses.

### In the way

- **Node signatures.** `add_node` inspects the callable and expects a parameter named `state`. Our nodes take `(state, deps)`, so each is bound by a closure into a `BoundNode` protocol written for strict mypy.
- **State shape.** LangGraph merges partial dict updates, while our state is a frozen Pydantic model. Nodes return an `AgentUpdate` TypedDict, and `invoke` hands back a dict that we validate into `AgentState` again.
- **`recursion_limit` counts steps, not loops.** It counts every node visit, so the limit is the model-call budget plus `_STEPS_BESIDES_INVESTIGATE`, a constant that has to be kept right by hand.
- **Strict typing.** The compiled graph's type needs four type parameters (`CompiledStateGraph[AgentState, None, AgentState, AgentState]`) to satisfy mypy.
- **Tracing.** LangGraph's own callbacks were not used. The trace comes from our `traced` wrapper around each node. That keeps the trace format ours, at the cost of writing it.

### Net

The framework's cost is adapter code (binding, state merging, types), kept to `graph.py` and `state.py`. In return, M2 adds nodes and edges instead of hand-writing a bigger state machine. The open question for M2 is whether `interrupt()` with a checkpointer fits a frozen Pydantic state cleanly, or whether the approval gate should stay a plain node that ends the run and a second run that resumes from the trace.

## 3. Week 2 check: seven new incident types (2026-12-05)

Week 2 added seven incident types, two answer categories and a new outcome: when the cause is outside the system, the run proposes no fix and escalates with `external_cause`, so a human contacts the provider. It was a fair test of the choice above.

- **The graph did not change.** `agent/graph.py` has no edits. The new outcome is one more stop reason set in the diagnose node, and it goes to the same `escalate` node as every other stop. The work landed in the simulator, the prompt and the diagnose node, not in the flow.
- **The raw loop did not change either,** and it still diagnoses all ten incident types offline. But it has no escalation path, so it reports an outside cause as a plain diagnosis. The graph turns the same answer into an escalation with its own reason and report.
- **The budget did its job on a real model.** In the one failed Gemini run (`disk_full`, seed 1), the model kept looking for a deploy to blame after it had the evidence. The token cap stopped the run, and it escalated instead of looping. The raw loop would have stopped only at its step limit.
- **The open question is unchanged:** how `interrupt()` fits a frozen Pydantic state when the approval gate arrives in M2.

## 4. Week 2: the harness on LangGraph (2026-12-09)

Week 2 added the approval gate, the token broker, the executor, the verify loop with retries, guardrails, a context manager, runbooks, incident memory and a pause in the UI for a person's answer. It was the real test of the choice above.

- **The open question from week 1 is answered: `interrupt()` fits a frozen Pydantic state.** In the UI, the approve node's binding calls `interrupt()` before the node runs, and an in-memory checkpointer holds the state until the person answers. Frozen models needed no change, because the checkpointer stores values and builds new objects when it reads them back. Two details needed care:
  - LangGraph runs an interrupted node again from the start on resume. So the interrupt sits outside the traced node; inside it, the trace would show the node twice and the gate could be asked twice.
  - The checkpointer's reader rebuilds any class a checkpoint names, today with only a warning that it "will be blocked in a future version". The serializer gets an allowlist built from the state's own field types.
- **What stayed out of LangGraph on purpose.** The approval object cannot be copied or pickled, by design, so it never enters the state: it waits in the run's dependencies between approve and apply. The gate, broker, executor and verifier are plain Python with their own tests. LangGraph routes the run; the harness decides what may happen.
- **The graph grew by four nodes and a loop** (propose → approve → apply → verify, and back to investigate when verify says the alert did not clear). Every route is still a plain function with unit tests, and the README diagram is still drawn from the compiled graph.
- **The raw loop has no harness.** It diagnoses and stops: no approval, no apply, no verify. Adding them by hand would mean writing the pause and resume, the saved state and the retry routing, which are the parts LangGraph supplied here.
- **Net: keep LangGraph.** Week 2 used two more of its features, conditional edges for the retry loop and `interrupt()` with a checkpointer for the pause, and nothing else. The one cost was learning how it resumes a node; a test now pins the behaviour (a paused and answered run ends exactly as the same run without a pause, on all ten incident types).
