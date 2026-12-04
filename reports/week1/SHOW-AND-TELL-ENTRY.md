# Show & Tell draw entry: Week 1

Answers for the draw form. The write-up is [`WRITEUP.md`](WRITEUP.md).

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
