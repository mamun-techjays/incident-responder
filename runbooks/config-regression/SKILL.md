---
name: config-regression
description: An error rate, latency or saturation alert that starts suddenly, within minutes of a deploy or config change, on the alerting service or on a service it calls.
---
# Config regression

## Checklist
1. Read the alert metric from about 30 minutes before it fired. A step (a sudden jump) points to a change; a slow climb points to resource-exhaustion instead.
2. `list_deploys` for the alerting service, and for any service its errors name.
3. `get_deploy` on the newest deploy before the step, and read its `config_diff`.
4. `read_config`: check that `last_changed_by` is that deploy.
5. `search_logs` at WARN or above from just before the step. Do the errors match the changed setting (a limit, a size, a flag)?

## Telling causes apart
- A deploy changed config, and the step lines up with it: config regression.
- The deploy changed no config: suspect its code instead (see resource-exhaustion).
- The change shortened a timeout on calls to another service, and the errors are timeouts to that service: see dependency-and-tls.
- The errors come from a service the alerting one calls: follow them. The change may be in the called service, for example a cache or database setting.

## Signals that mislead
- Deploys long before the step.
- Warnings that were already there before the step.

## Fix and verify
- Prefer rolling back the deploy (`rollback_deploy` with its id) over editing values one by one.
- Exception: if the deploy dropped a database index, create the index again (see slow-database).
- After the fix, the harness waits and re-reads the alert metric. It must stay within the threshold for the whole window.

## Escalate when
- No change lines up with the step, or a rollback did not clear the alert.
