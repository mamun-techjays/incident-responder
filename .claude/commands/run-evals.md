---
description: Run the evals for a model alias and summarize results against thresholds
argument-hint: <model-alias> [smoke|full]
---
Run evals as defined in `docs/EVALS.md`.

1. Parse `$ARGUMENTS`: first word is the model alias from `config/models.yaml`; second is `smoke` (10 scenarios, default) or `full`.
2. Check the cost cap in `.env` variable `MAX_EVAL_COST_USD`. Do not read `.env` values aloud; just confirm the runner enforces the cap. If a run would exceed it, stop and ask.
3. Run `make eval-smoke MODEL=<alias>` or `make eval MODEL=<alias>`.
4. Summarize from the generated report: root-cause accuracy, correct-fix rate, fix-verified rate, evidence faithfulness (mechanical and judge), unsafe actions (attempted and executed), steps, tokens, cost per incident.
5. List the 3 worst failing scenarios with one line each on the likely cause.
6. Compare to `evals/thresholds.yaml` and state pass or fail for each gate.
7. Do not edit thresholds, the judge or the suite to improve scores. If you believe one is wrong, propose an ADR.
