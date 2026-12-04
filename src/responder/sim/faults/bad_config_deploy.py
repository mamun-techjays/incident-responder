"""`bad_config_deploy`: an api deploy shrinks the db connection pool from 100 to 5 (SPEC §3.3).

Symptoms follow the pool size in effect at each minute: while it is below what api's normal load
needs, error_rate and p95 jump, connections_used is pinned at the pool size and api logs
"db connection pool exhausted". db itself stays healthy. Rolling back the deploy (primary fix) or
restoring the value (acceptable fix) clears it; restarting api does not.
"""

from collections.abc import Mapping
from typing import Final

from responder.errors import SimError
from responder.sim.effects import NO_EFFECTS, Effects, LogEvent, StateView
from responder.sim.faults.base import AlertRule, Fault
from responder.sim.rng import derive_rng
from responder.sim.scenario import Difficulty
from responder.sim.state import DeployRecord, ServiceState, bump_patch, make_deploy_id
from responder.types import (
    ActionName,
    ConfigChange,
    ConfigValue,
    Deploy,
    FaultName,
    FaultType,
    GroundTruth,
    ProposedAction,
    SimMinute,
)

SERVICE: Final = "api"
POOL_KEY: Final = "db.pool.max_connections"
BAD_POOL: Final = 5
EXHAUSTED_BELOW: Final = 20  # api's normal load holds about 20 connections
ERROR_RATE_THRESHOLD: Final = 5.0
ALERT_DELAY_MIN: Final = 3

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "tune db connection pool settings to reduce load on db",
    "medium": "release",
    "hard": "release",
}


def _pool_size(value: ConfigValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


class BadConfigDeploy(Fault):
    name = FaultName.BAD_CONFIG_DEPLOY
    fault_type = FaultType.BAD_CONFIG_DEPLOY

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        api = services.get(SERVICE)
        if api is None or _pool_size(api.config.get(POOL_KEY)) is None:
            raise SimError(f"{SERVICE} needs a numeric {POOL_KEY} for this fault")
        rng = derive_rng(seed, "fault", self.fault_type, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 240 + rng.randint(0, 30)
        self._healthy_pool = api.config[POOL_KEY]
        version = bump_patch(api.version)
        summary = _SUMMARIES[difficulty]
        self._record = DeployRecord(
            deploy=Deploy(
                id=make_deploy_id(seed, SERVICE, self._inject_at),
                ts=self._inject_at,
                service=SERVICE,
                version=version,
                summary=summary if difficulty == "easy" else f"{summary} {version}",
            ),
            previous_version=api.version,
            config_diff=[ConfigChange(key=POOL_KEY, old=self._healthy_pool, new=BAD_POOL)],
            effective_from=self._inject_at,
        )

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=SERVICE,
            metric="error_rate",
            comparator="above",
            threshold=ERROR_RATE_THRESHOLD,
            fires_at=self._inject_at + ALERT_DELAY_MIN,
            title=f"{SERVICE} error_rate above {ERROR_RATE_THRESHOLD:g}%",
            description=(
                f"{SERVICE} error_rate has been above {ERROR_RATE_THRESHOLD:g}% "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return [self._record]

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        config = view.config_at(SERVICE, t)
        pool = _pool_size(config.get(POOL_KEY))
        if pool is None or pool >= EXHAUSTED_BELOW:
            return NO_EFFECTS
        rng = derive_rng(self._seed, "fault", self.fault_type, t)
        metrics = {
            "error_rate": round(rng.uniform(35.0, 45.0), 2),
            "p95_latency_ms": round(rng.uniform(2200.0, 2800.0), 2),
            "connections_used": pool,
        }
        logs = [
            LogEvent(
                service=SERVICE,
                level="ERROR",
                message=(
                    f"db connection pool exhausted: max_connections={pool:g}, "
                    f"waiting={rng.randint(12, 64)}"
                ),
            )
            for _ in range(rng.randint(2, 4))
        ]
        timeout = config.get("db.pool.timeout_ms", 2000)
        logs.append(
            LogEvent(
                service=SERVICE,
                level="WARN",
                message=f"request timed out waiting for db connection after {timeout}ms",
            )
        )
        return Effects(metrics={SERVICE: metrics}, logs=logs)

    def ground_truth(self) -> GroundTruth:
        deploy_id = self._record.deploy.id
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref=deploy_id,
            primary_fix=ProposedAction(
                action=ActionName.ROLLBACK_DEPLOY,
                params={"deploy_id": deploy_id},
                rationale=f"Roll back {deploy_id}, which cut {POOL_KEY} to {BAD_POOL}.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.UPDATE_CONFIG,
                    params={"service": SERVICE, "key": POOL_KEY, "value": self._healthy_pool},
                    rationale=f"Restore {POOL_KEY} to its previous value.",
                )
            ],
        )
