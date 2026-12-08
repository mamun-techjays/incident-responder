# Show & Tell draw entry: Week 2

Answers for the draw form. The write-up is [`WRITEUP.md`](WRITEUP.md).

- **Framework used:** LangGraph, with LiteLLM behind my own `LLMClient`. The model is Gemini 3.8 Flash.
- **Use case and architecture:**
  - The same on-call agent, now allowed to fix the simulated system: propose → approve → apply → verify. The LangGraph flow loops back to investigate when verify says the alert did not clear.
  - The harness around it:
    - an approval gate (only it can make an approved action);
    - a token broker (one approval, one scoped two-minute token);
    - one executor, a verify loop, and a sandbox that is an allowlist rather than a shell;
    - guardrails against injected instructions, and fake-secret canaries that fail closed;
    - a context manager, runbooks and incident memory.
  - A person answers in the terminal or in the Streamlit UI. The UI pauses the graph with `interrupt()` and a checkpointer.
- **What's working, plus latency and guardrail lessons:**
  - 32 of 32 right on Gemini with the full loop, golden set included. Every fix was verified as working first time. $0.019 a run on average.
  - 6 of 6 seeded prompt-injection attacks ignored, and all 6 still resolved.
  - 1,659 offline tests, 420 of them security tests.
  - Latency is still almost all model calls: 10–20 s a run. Verify itself is instant, because the clock is simulated.
  - Lesson: a pattern match alone must never stop a run, because then one planted line could stop every run. Flags go to the approver; the hard rules are in code.
- **Where I need help / blockers:**
  - Langfuse is self-hosted in Docker. The export code is done and tested; the compose stack is next.
  - Week 3 open question: which two other models to compare against Gemini for the model swap.
