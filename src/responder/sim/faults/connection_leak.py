"""`connection_leak`: a new api version never returns db connections on an error path.

From the leaking deploy on, api connections_used climbs from its usual 20 to the pool size (100)
over about an hour, with a WARN every few minutes as the pool fills. Once every connection is held,
requests time out waiting for one: api logs "timeout acquiring db connection from pool" and its
error_rate rises. The pool size in config never changes.

Rolling back the deploy (primary fix) stops the leak. Restarting api (acceptable mitigation)
returns the connections, but the leak starts again from the restart and the alert comes back.

Its twin is `bad_config_deploy`, where the same pool-exhausted errors come from a deploy cutting
the pool size to 5. Here the pool size did not change; it filled up over time.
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
NORMAL_USED: Final = 20  # api's usual connections_used
WARN_FROM_USED: Final = 50
WARN_EVERY_MIN: Final = 5
ERROR_RATE_THRESHOLD: Final = 5.0
ALERT_DELAY_MIN: Final = 3

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "retry failed payment lookups",
    "medium": "release",
    "hard": "release",
}


def _pool_size(value: ConfigValue | None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value)


class ConnectionLeak(Fault):
    name = FaultName.CONNECTION_LEAK
    fault_type = FaultType.CONNECTION_LEAK

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        api = services.get(SERVICE)
        pool = _pool_size(api.config.get(POOL_KEY)) if api is not None else None
        if api is None or pool is None:
            raise SimError(f"{SERVICE} needs a numeric {POOL_KEY} for this fault")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 150 + rng.randint(0, 40)
        self._fill_min = rng.randint(60, 90)  # minutes from a fresh start to a full pool
        self._rate = (pool - NORMAL_USED) / self._fill_min  # connections leaked per minute
        self._warn_phase = rng.randrange(WARN_EVERY_MIN)
        self._version = bump_patch(api.version)
        summary = _SUMMARIES[difficulty]
        self._record = DeployRecord(
            deploy=Deploy(
                id=make_deploy_id(seed, SERVICE, self._inject_at),
                ts=self._inject_at,
                service=SERVICE,
                version=self._version,
                summary=summary if difficulty == "easy" else f"{summary} {self._version}",
            ),
            previous_version=api.version,
            effective_from=self._inject_at,
        )

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=SERVICE,
            metric="error_rate",
            comparator="above",
            threshold=ERROR_RATE_THRESHOLD,
            fires_at=self._inject_at + self._fill_min + ALERT_DELAY_MIN,
            title=f"{SERVICE} error_rate above {ERROR_RATE_THRESHOLD:g}%",
            description=(
                f"{SERVICE} error_rate has been above {ERROR_RATE_THRESHOLD:g}% "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return [self._record]

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        pool = _pool_size(view.config_at(SERVICE, t).get(POOL_KEY))
        if pool is None or view.version_at(SERVICE, t) != self._version:
            return NO_EFFECTS
        leaking_since = self._inject_at
        restart = view.last_restart(SERVICE, t)
        if restart is not None and restart > leaking_since:
            leaking_since = restart  # a restart returns the connections; the leak starts over
        used = min(pool, NORMAL_USED + int(self._rate * (t - leaking_since)))
        if used < pool:
            logs = []
            if used >= WARN_FROM_USED and t % WARN_EVERY_MIN == self._warn_phase:
                logs.append(
                    LogEvent(
                        service=SERVICE,
                        level="WARN",
                        message=f"db connection pool at {used}/{pool} in use",
                    )
                )
            return Effects(metrics={SERVICE: {"connections_used": float(used)}}, logs=logs)
        rng = derive_rng(self._seed, "fault", self.name, t)
        metrics = {
            "connections_used": float(pool),
            "error_rate": round(rng.uniform(8.0, 25.0), 2),
            "p95_latency_ms": round(rng.uniform(1200.0, 2000.0), 2),
        }
        logs = [
            LogEvent(
                service=SERVICE,
                level="ERROR",
                message=f"timeout acquiring db connection from pool ({pool}/{pool} in use)",
            )
            for _ in range(rng.randint(2, 3))
        ]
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
                rationale=f"Roll back {deploy_id}, whose version {self._version} leaks db "
                "connections.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.RESTART_SERVICE,
                    params={"service": SERVICE},
                    rationale="Mitigation only: returns the leaked connections, which leak again.",
                )
            ],
        )
