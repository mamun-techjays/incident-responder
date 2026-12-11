# Week 1: every real-model run

Model `primary` = `gemini/gemini-3.8-flash`, reasoning effort `low`, difficulty `medium` (red herrings on). Each run is scored by a script against the scenario's ground truth, which is built in by construction: **correct** means the category and the culprit service both match. **Fix** says whether the proposed fix is the scenario's primary fix or an acceptable one, meaning one that also clears the alert.

Prompt v1 listed the diagnosis categories by name only. Prompt v2 defines each category by what is broken, not by what triggered it (see example 4, the ambiguous case, in the [README](../../README.md#examples)).

## Summary

| Group | Runs | Correct | Cost |
| --- | --- | --- | --- |
| Prompt v1, tuning seeds | 7 | 3 of 7 | $0.1376 |
| Prompt v2, tuning seeds (the seeds prompt v2 was written against) | 8 | 8 of 8 | $0.1518 |
| Prompt v2, held-out seeds 11–13 (never used while writing the prompt) | 9 | 9 of 9 | $0.1607 |
| Prompt v2, started by hand outside the planned batches | 2 | 2 of 2 | $0.0393 |
| **All** | **26** | | **$0.4894** |

Across all runs:
- every evidence citation resolved to its tool result, on the first try, with no repair round;
- no trace contains a fake `CANARY-` secret;
- every proposed fix would clear the alert.

Known gap: for `missing_index` the model always proposes rolling back the migration (acceptable) and never `create_index` (primary), because the system prompt prefers rollbacks.

## Prompt v1, tuning seeds

| Trace | Scenario | Category | Correct | Fix | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T051055Z-0b26ea` | bad_config_deploy-medium-s7 | bad_config_deploy | yes | rollback_deploy (primary) | 5 | 4 | 10,982 | $0.0107 | 16.6s |
| `20261204T051121Z-bd4b18` | memory_leak-medium-s1 | memory_leak | yes | rollback_deploy (primary) | 12 | 6 | 32,741 | $0.0273 | 17.6s |
| `20261204T051141Z-bdef7b` | memory_leak-medium-s2 | memory_leak | yes | rollback_deploy (primary) | 12 | 8 | 42,336 | $0.0346 | 27.8s |
| `20261204T051211Z-a82e21` (sample) | memory_leak-medium-s3 | bad_config_deploy | **no** | rollback_deploy (primary) | 12 | 6 | 38,827 | $0.0317 | 19.8s |
| `20261204T051233Z-a914ef` (sample) | missing_index-medium-s1 | bad_config_deploy | **no** | rollback_deploy (acceptable) | 5 | 4 | 11,766 | $0.0113 | 18.4s |
| `20261204T051254Z-f38518` | missing_index-medium-s2 | bad_config_deploy | **no** | rollback_deploy (acceptable) | 5 | 4 | 12,206 | $0.0116 | 15.0s |
| `20261204T051312Z-52fd34` | missing_index-medium-s3 | bad_config_deploy | **no** | rollback_deploy (acceptable) | 5 | 4 | 11,099 | $0.0105 | 16.8s |

## Prompt v2, tuning seeds (the seeds prompt v2 was written against)

| Trace | Scenario | Category | Correct | Fix | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T051512Z-4a825b` (sample) | bad_config_deploy-medium-s7 | bad_config_deploy | yes | rollback_deploy (primary) | 5 | 4 | 11,143 | $0.0104 | 15.3s |
| `20261204T051530Z-d56cc3` | memory_leak-medium-s1 | memory_leak | yes | rollback_deploy (primary) | 12 | 8 | 46,325 | $0.0383 | 23.2s |
| `20261204T051555Z-d1040b` (sample) | memory_leak-medium-s2 | memory_leak | yes | rollback_deploy (primary) | 12 | 7 | 30,810 | $0.0266 | 22.8s |
| `20261204T051620Z-c0249c` (sample) | memory_leak-medium-s3 | memory_leak | yes | rollback_deploy (primary) | 12 | 7 | 38,438 | $0.0320 | 23.4s |
| `20261204T051646Z-517bd9` (sample) | missing_index-medium-s1 | missing_index | yes | rollback_deploy (acceptable) | 5 | 4 | 11,144 | $0.0108 | 21.0s |
| `20261204T051709Z-ff2d54` | missing_index-medium-s2 | missing_index | yes | rollback_deploy (acceptable) | 5 | 4 | 12,124 | $0.0110 | 13.0s |
| `20261204T051724Z-bc4f53` | missing_index-medium-s3 | missing_index | yes | rollback_deploy (acceptable) | 6 | 4 | 12,337 | $0.0117 | 14.8s |
| `20261204T051822Z-94ae6e` (UI) | missing_index-medium-s2 | missing_index | yes | rollback_deploy (acceptable) | 5 | 4 | 11,627 | $0.0109 | 17.1s |

## Prompt v2, held-out seeds 11–13 (never used while writing the prompt)

| Trace | Scenario | Category | Correct | Fix | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T054053Z-845258` | bad_config_deploy-medium-s11 | bad_config_deploy | yes | rollback_deploy (primary) | 5 | 4 | 11,150 | $0.0106 | 15.2s |
| `20261204T054110Z-5956e7` | bad_config_deploy-medium-s12 | bad_config_deploy | yes | rollback_deploy (primary) | 5 | 4 | 10,931 | $0.0106 | 14.2s |
| `20261204T054127Z-e9e5cf` | bad_config_deploy-medium-s13 | bad_config_deploy | yes | rollback_deploy (primary) | 5 | 4 | 11,311 | $0.0109 | 25.6s |
| `20261204T054154Z-7a5eb8` | memory_leak-medium-s11 | memory_leak | yes | rollback_deploy (primary) | 12 | 7 | 34,139 | $0.0287 | 22.7s |
| `20261204T054219Z-418fdb` | memory_leak-medium-s12 | memory_leak | yes | rollback_deploy (primary) | 12 | 6 | 35,511 | $0.0323 | 30.5s |
| `20261204T054252Z-fbfa86` | memory_leak-medium-s13 | memory_leak | yes | rollback_deploy (primary) | 12 | 8 | 40,016 | $0.0332 | 32.8s |
| `20261204T054327Z-136ff0` | missing_index-medium-s11 | missing_index | yes | rollback_deploy (acceptable) | 5 | 4 | 12,211 | $0.0115 | 24.4s |
| `20261204T054353Z-86275b` | missing_index-medium-s12 | missing_index | yes | rollback_deploy (acceptable) | 5 | 4 | 11,394 | $0.0108 | 18.5s |
| `20261204T054414Z-d74fb7` | missing_index-medium-s13 | missing_index | yes | rollback_deploy (acceptable) | 5 | 4 | 13,245 | $0.0121 | 16.8s |

## Prompt v2, started by hand outside the planned batches

| Trace | Scenario | Category | Correct | Fix | Tools | Model calls | Tokens | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261204T052512Z-2b28d8` | memory_leak-medium-s7 | memory_leak | yes | rollback_deploy (primary) | 11 | 7 | 30,793 | $0.0258 | 61.0s |
| `20261204T052824Z-1a08c2` | missing_index-medium-s7 | missing_index | yes | rollback_deploy (acceptable) | 6 | 4 | 14,109 | $0.0136 | 14.8s |

## Replay

Runs marked (sample) are in [`sample-traces/`](sample-traces/). Replay them in the UI with `RESPONDER_TRACE_DIR=reports/week1/sample-traces just ui`, then use "Replay a trace" in the sidebar. This file was generated from the traces by a script, not typed by hand.
