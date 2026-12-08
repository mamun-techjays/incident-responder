---
name: slow-database
description: Database query latency (p95) far above normal, often with slow requests in the services that call the database.
---
# Slow database

## Checklist
1. `get_metrics` for db `query_p95_ms` over the last few hours. Did latency step up at a moment, or drift?
2. `list_deploys` for db: look for a migration near the step. In its `config_diff`, look for an index key that was removed (its new value is absent).
3. `search_logs` for db at WARN or above: slow-query lines name the table and say whether it was scanned in full.
4. `read_config` for db to see which index settings exist now.

## Telling causes apart
- A migration removed an index and latency stepped up with it: queries now scan the whole table. Recreate that index with `create_index`.
- Slow queries on another table that were already slow before the step: background noise.
- The database refuses connections because a deploy lowered its connection limit: see config-regression.

## Fix and verify
- `create_index` with the table and column named in the removed key. This is better than rolling back the whole migration, which may carry other changes.
- After the fix, `query_p95_ms` must stay within the threshold for the whole verify window.

## Escalate when
- No change explains the step, or the new index did not bring latency down.
