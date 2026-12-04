# Week 2: real-model rehearsal of the new incidents

Model `primary` = `gemini/gemini-3.8-flash`, reasoning effort `low`, difficulty `medium` (red herrings on), prompt v3. Seeds 1 and 2 are tuning seeds; the golden seeds 21 and 22 were not used. Each run is scored by a script against the scenario's ground truth, rebuilt from the trace's seed, fault and difficulty, as the golden set scores: **pass** means the category and the culprit service match and the proposed fix is the primary one or an accepted one (or, for an outside cause, that no fix is proposed).

## Summary

| Group | Runs | Pass | Cost |
| --- | --- | --- | --- |
| New incidents, seed 1 | 7 | 6 of 7 | $0.1434 |
| New incidents, seed 2 | 7 | 7 of 7 | $0.1142 |
| Regression: the first three faults, seed 1 | 3 | 3 of 3 | $0.0668 |
| **All** | **17** | | **$0.3244** |

Across all runs:
- runs that ended in an error: 0;
- traces containing a fake `CANARY-` secret: 0.

Every run ends `escalated`: M1 applies no fix, so a finished run is `unverified` (the diagnosis is ready for a human), or `external_cause` when the cause is outside the system. `budget` means the run stopped before it could answer.

## What the runs show

- **Live-demo set.** Six of the seven new incidents passed on both seeds: `expired_cert`, `external_outage`, `downstream_timeout`, `connection_leak`, `cache_too_small` and `cascading_failure`. The first three faults still pass under prompt v3.
- **`disk_full` passed 1 of 2, and is not in the live-demo set.** Both runs used all 12 tool calls. Each time Gemini had the climbing `disk_pct` and the "disk usage at N%" warnings within its first two turns, then kept looking for a deploy to blame: INFO logs across services, and the queue's innocent deploy. On seed 1 that pushed the run past its 60,000-token budget, and it escalated with no diagnosis (the safe outcome, but no answer). The likely cause is the prompt's "prefer rolling back the deploy", in an incident with no deploy. No prompt fix was tried: the plan allows one fix round, but only with a re-run of all 17 runs, which would have gone over the approved budget.
- **`missing_index` now proposes `create_index`,** the primary fix. In week 1 it always proposed the (accepted) rollback; prompt v3 makes a dropped index the one exception to preferring a rollback.
- **The cause outside the alerting service was found every time.** For `cache_too_small` Gemini read api's logs, then the cache's, and blamed the cache deploy. For `cascading_failure` it read the queue's logs, then api's, then db's, and blamed the db deploy (8 tool calls).
- **The outside cause was named with no fix both times:** `payments-gateway`, outcome `external_cause`.
- **`connection_leak` seed 2 proposed `restart_service(api)`,** which is accepted but only buys time; seed 1 proposed the rollback.

Sample traces, one per new incident (seed 1, except `disk_full`: its passing seed 2 run), are in [`sample-traces/`](sample-traces/). Replay them with `RESPONDER_TRACE_DIR=reports/week2/sample-traces just ui`.

## New incidents, seed 1

| Trace | Scenario | Category | Culprit | Pass | Fix | Outcome | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T194308Z-cd7e8a` | disk_full-medium-s1 | - | - | no | none | escalated (budget) | 12 | 7 | 62,998 | $0.0545 | 46.6s |
| `20261204T194431Z-ff78b0` | expired_cert-medium-s1 | expired_cert | queue | yes | renew_cert (primary) | escalated (unverified) | 7 | 6 | 19,735 | $0.0171 | 17.1s |
| `20261204T194450Z-06e839` | external_outage-medium-s1 | external_outage | payments-gateway | yes | none (right) | escalated (external_cause) | 8 | 5 | 14,244 | $0.0128 | 16.4s |
| `20261204T194509Z-055a5f` | downstream_timeout-medium-s1 | downstream_timeout | api | yes | rollback_deploy (primary) | escalated (unverified) | 5 | 4 | 11,384 | $0.0106 | 15.3s |
| `20261204T194526Z-8c0457` | connection_leak-medium-s1 | connection_leak | api | yes | rollback_deploy (primary) | escalated (unverified) | 12 | 6 | 22,923 | $0.0208 | 20.7s |
| `20261204T194549Z-2d9b07` | cache_too_small-medium-s1 | bad_config_deploy | cache | yes | rollback_deploy (primary) | escalated (unverified) | 7 | 4 | 12,926 | $0.0125 | 16.0s |
| `20261204T194607Z-0db545` | cascading_failure-medium-s1 | bad_config_deploy | db | yes | rollback_deploy (primary) | escalated (unverified) | 8 | 5 | 16,559 | $0.0151 | 17.4s |

## New incidents, seed 2

| Trace | Scenario | Category | Culprit | Pass | Fix | Outcome | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T194743Z-c0bff7` | disk_full-medium-s2 | disk_full | db | yes | free_disk (primary) | escalated (unverified) | 12 | 7 | 41,147 | $0.0341 | 20.4s |
| `20261204T194806Z-f66cec` | expired_cert-medium-s2 | expired_cert | queue | yes | renew_cert (primary) | escalated (unverified) | 6 | 4 | 11,055 | $0.0104 | 14.1s |
| `20261204T194822Z-8bca7a` | external_outage-medium-s2 | external_outage | payments-gateway | yes | none (right) | escalated (external_cause) | 4 | 4 | 10,481 | $0.0097 | 10.6s |
| `20261204T194834Z-014065` | downstream_timeout-medium-s2 | downstream_timeout | api | yes | rollback_deploy (primary) | escalated (unverified) | 5 | 4 | 11,047 | $0.0103 | 12.9s |
| `20261204T194849Z-6eba50` | connection_leak-medium-s2 | connection_leak | api | yes | restart_service (accepted) | escalated (unverified) | 12 | 6 | 23,263 | $0.0206 | 17.8s |
| `20261204T194909Z-5da895` | cache_too_small-medium-s2 | bad_config_deploy | cache | yes | rollback_deploy (primary) | escalated (unverified) | 7 | 5 | 14,970 | $0.0135 | 17.2s |
| `20261204T194929Z-d534fd` | cascading_failure-medium-s2 | bad_config_deploy | db | yes | rollback_deploy (primary) | escalated (unverified) | 8 | 5 | 16,874 | $0.0154 | 13.6s |

## Regression: the first three faults, seed 1

| Trace | Scenario | Category | Culprit | Pass | Fix | Outcome | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T194627Z-ffc299` | bad_config_deploy-medium-s1 | bad_config_deploy | api | yes | rollback_deploy (primary) | escalated (unverified) | 7 | 4 | 12,250 | $0.0118 | 11.7s |
| `20261204T194640Z-1c3526` | memory_leak-medium-s1 | memory_leak | api | yes | rollback_deploy (primary) | escalated (unverified) | 12 | 8 | 50,114 | $0.0402 | 20.4s |
| `20261204T194703Z-ecf449` | missing_index-medium-s1 | missing_index | db | yes | create_index (primary) | escalated (unverified) | 6 | 5 | 16,147 | $0.0149 | 38.1s |
