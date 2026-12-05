# Decisions

Why this agent runs on LangGraph, what was compared, and what building on it taught. The detailed decision records (ADRs) are kept locally in `docs/decisions/`; this file is the public summary.

## 1. Agent framework: LangGraph (decided 2026-12-04)

### What the framework has to serve

An on-call incident agent has needs a chat agent does not:

- **A fixed order that code enforces.** Investigate, then diagnose. From M2: then approve, apply and verify. A fix must never come before a diagnosis, and "resolved" must never be reported before verification. The model may choose *which tools* to call, but never *which step comes next*.
- **A pause for a human.** From M2, a run stops before any change, waits minutes or hours for approval, and resumes where it left off.
- **Hard stops.** A loop at 3 a.m. burns money and time, so tool calls, model calls, tokens and cost are all capped per run, and going over escalates the run.
- **An audit trail.** Every step, tool call, result and decision is traced, so an on-call engineer can check the agent's reasoning after the fact.
- **Untrusted input.** Log lines and configs can contain text that looks like instructions. Routing decisions must come from code and state, never from tool output.
- **A swappable model.** M3 compares models, so a model change must be a config change.
- **Offline, deterministic tests.** CI runs every path with a scripted model and a seeded simulator, with no network and no key.

### Shortlist

LangGraph was spiked. Google ADK and Mastra were assessed from their documentation when the decision was made, not built.

| Need | LangGraph | Google ADK | Mastra |
| --- | --- | --- | --- |
| Language | Python, like the simulator, the Pydantic types and the eval stack | Python | **TypeScript**: the simulator and types would need a port, or the repo would need two languages |
| Fixed order enforced by code | Explicit state graph: nodes plus conditional edges, routed by plain functions | Workflow agents (sequential, loop, parallel) give fixed order; routing inside LLM agents is model-driven | Graph workflows with branching |
| Pause for human approval | `interrupt()` with a checkpointer (planned for M2, not yet used) | Documented, not tried | Suspend and resume in workflows |
| Model swap | Brings no model layer of its own; ours is LiteLLM behind an `LLMClient` interface | Gemini-first; other models through a LiteLLM wrapper | Many providers, through the Vercel AI SDK |
| Offline tests | Nodes are plain functions, testable without the framework | Runner and session services own the loop; a fake model must fit its model interface | A TypeScript test stack, separate from the Python simulator |
| Footprint | A small graph runtime, confined here to one file | Larger; its deployment and tooling lean towards Google Cloud | A full app framework |

**Why LangGraph:** the incident flow is a state machine with two decision points, and LangGraph writes that state machine directly as Python code. It leaves the model, the tools, the tracing and the tests to us.

**Why not the others:** Mastra's strengths (workflows, suspend and resume, evals) match well, but it is TypeScript, and porting the simulator would cost more than any gain. ADK's strengths (LLM-driven delegation between agents, Gemini integration, a dev UI) are not what this agent needs. It needs code-driven routing, and our own tracing and evals already exist.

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

**Not done:** a Google ADK spike. It would add a dependency, and the decision did not depend on it. It is the first thing to try if LangGraph's approval pause disappoints in M2.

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
