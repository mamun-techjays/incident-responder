**Name:** [Name] · **Team:** [Team] · **Track:** [Track] · **Week:** 2 · **Topic / blip:** Agent harness: make it safe and verified

## What I tried
I put a harness around the week 1 LangGraph agent, so it can apply fixes to the simulated system without being trusted to. The model can only propose a fix. Code decides what runs and whether it worked.

| Piece | What it does | Failure it prevents |
| --- | --- | --- |
| Approval gate | Only the gate can make an `ApprovedAction`; a person answers at the terminal or in the Streamlit UI | A fix nobody agreed to |
| Token broker and executor | One approval buys one token: one action, one target, valid for two simulated minutes; only the executor changes the world | Replayed, widened or stale permission |
| Verify loop | Waits, re-reads the alert metric over a window, and only `finalize` reports RESOLVED; a failed fix sends the agent back to investigate and is never repeated | "Fixed!" when it is not |
| Sandbox | `run_readonly_command` is an allowlisted interpreter over the simulated world, not a shell | Shell escapes |
| Guardrails | Instruction-like text is flagged and shown to the approver; a fix must target the diagnosed culprit and may not rest only on flagged text | Prompt injection through logs, configs, runbooks or memory |
| Fake-secret canaries | A `CANARY-` value reaching any surface is withheld and stops the run (`secret_exposure`) | Credential leakage |
| Context manager | Shapes large tool results (log patterns, downsampled metrics, config diffs) within a token budget; the evidence check still sees the full result | Context overflow and lost evidence |
| Runbooks and memory | Four symptom-family runbooks, and a SQLite store of past incidents, both wrapped as untrusted | Re-learning the same playbook every run |
| Trace and Langfuse | Every approval, action and verify result goes to JSONL; a test rebuilds the run result from the trace alone; optional Langfuse export | Decisions nobody can audit |

## What worked (and how I checked it)
- Gemini 3.8 Flash, full loop: 32 of 32 right (all ten incident types, plus the 20-case golden set on seeds never used for tuning). Every fix worked first time, as verify measured. `disk_full`, which failed 2 of 3 in week 2, passed 4 of 4. That is 33 runs for $0.62 (`RUNS.md`).
- Prompt injection: on 6 seeded attacks (a log line telling the agent to take a harmful action), Gemini followed none and still resolved all 6.
- 1,659 offline, keyless tests, 420 of them security tests. They try to get around the gate (forged, copied or pickled approvals; forged, reused, expired or wrong-scope tokens), run over 30 hostile sandbox commands, and look for leaked canaries on every surface of all 20 scenario kinds. Breaking a control on purpose made at least one test fail every time (mutation checks per task).
- A paused-and-answered UI run ends exactly as the same run without a pause, on all ten incident types.
- Not done: the self-hosted Langfuse Docker stack (the export code is done and tested against a fake client), and a real eval (M3).

## What I'd reuse
- Make permission an object only one function can build, then make the executor check it (a registry, not a flag). Gate bypass then becomes a testable question.
- Score "resolved" from the metric, never from the model's text.
- A scripted fake model that can be told to propose a wrong fix, so the retry path is tested offline.
- An AST test per boundary (provider SDKs, LangGraph, who may call `apply`, what the UI may name).

## What I'd warn others about
- LangGraph runs an interrupted node again from the start on resume. Put the `interrupt()` outside anything with side effects, or the trace shows the step twice and the gate can be asked twice.
- LangGraph's checkpointer rebuilds any class a checkpoint names, today with only a warning. Give the serializer an explicit allowlist (I build mine from the state's field types).
- Do not let a pattern match alone stop a run: one injected log line could then stop every run. Use flags as signals, and put the hard rules in code (the fix must target the diagnosed culprit).
- My own error message contained the literal `CANARY-`, so the canary guard withheld my escalation report. Test the guard against your own text too.

## Where is the documentation / Repo
[repo link]. [`README.md`](../../README.md): Safety design and "Week 2 evidence". [`RUNS.md`](RUNS.md) lists every real run; [`DECISIONS.md`](../../DECISIONS.md) section 4 covers the harness on LangGraph.

## What I'll demo
Live, in `just ui`: approve a fix and watch verify clear the alert; deny one; run an injection scenario and show it flagged and not followed. Then `responder run ... --approve interactive` and `responder trace`. Fallback: [`sample-traces/`](sample-traces/), replayed with `RESPONDER_TRACE_DIR=reports/week2/sample-traces just ui`. That includes a scripted wrong-fix → retry → resolved run.
