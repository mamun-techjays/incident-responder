---
name: resource-exhaustion
description: A resource runs out. Memory or disk usage climbs to its limit, connections in use sit at the maximum, or writes start failing. Often a slow climb rather than a step.
---
# Resource exhaustion

## Checklist
1. Read the resource metric over a long window (hours; raise `step_min`). Is it a steady climb or a step?
2. Look for a deploy at the start of the climb (`list_deploys`, `get_deploy`). A release that changed no config but starts the climb usually leaks.
3. `search_logs` at WARN or above: out-of-memory errors, long garbage-collection stalls, requests waiting for a connection, failed writes.
4. Check the host with `run_readonly_command`: `df SERVICE` for disk, `free SERVICE` for memory, `ps SERVICE` for processes.

## Telling causes apart
- Memory climbs steadily after a release that changed no config: a memory leak in that release. Roll it back. A restart frees memory only for a while, so it is a mitigation.
- Connections in use sit at the limit, but the limit did not change: a release that takes connections and never returns them. Roll it back. If a deploy lowered the limit instead, see config-regression.
- A disk at or near 100% with failed writes in the logs, and no related deploy: the disk filled on its own. Free space on that service (`free_disk`).

## Signals that mislead
- Latency and errors rising as a consequence of the exhaustion, not as its cause.
- A restart count of zero does not rule out a leak.

## Fix and verify
- Leak: `rollback_deploy` on the release that started the climb; `restart_service` only as a stopgap.
- Full disk: `free_disk` on the service whose disk is full.
- After the fix, the alert metric must stay within the threshold for the whole verify window.

## Escalate when
- The climb has no deploy or full disk to explain it, or the fix did not clear the alert.
