"""`missing_index`: a db migration drops the index on `orders.customer_id` (SPEC §3.3).

Indexes are db config keys `index.<table>.<column>` (ADR-0004), so the migration's diff removes
`index.orders.customer_id`. While that key is absent, every order lookup by customer scans the
whole table: db query_p95_ms and cpu_pct jump, queries hold connections longer, api p95 latency
follows, and db logs slow queries with "Seq Scan on orders". api's error rate stays normal.

`create_index(orders, customer_id)` (primary fix) brings the index back, and so does rolling back
the migration (acceptable fix). Restarts and config changes do not.
"""

from collections.abc import Mapping
from typing import Final

from responder.errors import SimError
from responder.sim.effects import NO_EFFECTS, Effects, LogEvent, StateView
from responder.sim.faults.base import AlertRule, Fault
from responder.sim.rng import derive_rng
from responder.sim.scenario import Difficulty
from responder.sim.state import (
    INDEX_SERVICE,
    DeployRecord,
    ServiceState,
    bump_patch,
    index_key,
    make_deploy_id,
)
from responder.types import (
    ActionName,
    ConfigChange,
    Deploy,
    FaultName,
    FaultType,
    GroundTruth,
    ProposedAction,
    SimMinute,
)

SERVICE: Final = INDEX_SERVICE
TABLE: Final = "orders"
COLUMN: Final = "customer_id"
INDEX: Final = index_key(TABLE, COLUMN)
# The order lookup that loses its index. Simulated log text: nothing here is ever executed.
STATEMENT: Final = "SELECT id, status, total FROM orders WHERE customer_id = $1"
QUERY_P95_THRESHOLD: Final = 1000.0
ALERT_DELAY_MIN: Final = 3

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "migration: drop unused indexes on orders",
    "medium": "release",
    "hard": "release",
}


class MissingIndex(Fault):
    name = FaultName.MISSING_INDEX
    fault_type = FaultType.MISSING_INDEX

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        db = services.get(SERVICE)
        if db is None or INDEX not in db.config:
            raise SimError(f"{SERVICE} needs the index {INDEX} for this fault")
        rng = derive_rng(seed, "fault", self.fault_type, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 240 + rng.randint(0, 30)
        version = bump_patch(db.version)
        summary = _SUMMARIES[difficulty]
        self._record = DeployRecord(
            deploy=Deploy(
                id=make_deploy_id(seed, SERVICE, self._inject_at),
                ts=self._inject_at,
                service=SERVICE,
                version=version,
                summary=summary if difficulty == "easy" else f"{summary} {version}",
            ),
            previous_version=db.version,
            config_diff=[ConfigChange(key=INDEX, old=db.config[INDEX], new=None)],
            effective_from=self._inject_at,
        )

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=SERVICE,
            metric="query_p95_ms",
            comparator="above",
            threshold=QUERY_P95_THRESHOLD,
            fires_at=self._inject_at + ALERT_DELAY_MIN,
            title=f"{SERVICE} query_p95_ms above {QUERY_P95_THRESHOLD:g} ms",
            description=(
                f"{SERVICE} query_p95_ms has been above {QUERY_P95_THRESHOLD:g} ms "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return [self._record]

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        if INDEX in view.config_at(SERVICE, t):
            return NO_EFFECTS
        rng = derive_rng(self._seed, "fault", self.fault_type, t)
        metrics = {
            SERVICE: {
                "query_p95_ms": round(rng.uniform(1600.0, 2400.0), 2),
                "cpu_pct": round(rng.uniform(82.0, 94.0), 2),
                "connections_used": float(rng.randint(110, 150)),
            },
            "api": {"p95_latency_ms": round(rng.uniform(900.0, 1400.0), 2)},
        }
        logs = [
            LogEvent(
                service=SERVICE,
                level="WARN",
                message=(
                    f"slow query: {rng.randint(1500, 2600)} ms, plan: Seq Scan on {TABLE} "
                    f"(rows={rng.randint(1_100_000, 1_300_000)}), statement: {STATEMENT}"
                ),
            )
            for _ in range(rng.randint(2, 3))
        ]
        logs.append(
            LogEvent(
                service="api",
                level="WARN",
                message=(
                    f"slow response: GET /v1/orders?{COLUMN}={rng.randint(1000, 99999)} "
                    f"took {rng.randint(900, 1500)}ms"
                ),
            )
        )
        return Effects(metrics=metrics, logs=logs)

    def ground_truth(self) -> GroundTruth:
        deploy_id = self._record.deploy.id
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref=f"{TABLE}.{COLUMN}",
            primary_fix=ProposedAction(
                action=ActionName.CREATE_INDEX,
                params={"table": TABLE, "column": COLUMN},
                rationale=f"Recreate the index on {TABLE}.{COLUMN} that {deploy_id} dropped.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.ROLLBACK_DEPLOY,
                    params={"deploy_id": deploy_id},
                    rationale=f"Roll back {deploy_id}, which restores the dropped index.",
                )
            ],
        )
