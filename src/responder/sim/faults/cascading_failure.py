"""`cascading_failure`: a db deploy cuts `max_connections` from 200 to 20. Category: bad config.

The alert is two services away from the cause. db refuses connections past 20 ("too many
clients"), so api cannot reach db and its order requests fail or stall; the queue consumer posts
those orders to api and times out. queue error_rate fires the alert. api's errors name db and the
queue's errors name api, so following the errors leads queue -> api -> db.

The answer is `bad_config_deploy` in `db`. Rolling back the deploy (primary fix) or restoring the
value (acceptable fix) clears it. Restarting any service, or rolling back the queue's earlier
deploy, does not.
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

SERVICE: Final = "db"
ALERT_SERVICE: Final = "queue"
LIMIT_KEY: Final = "max_connections"
BAD_LIMIT: Final = 20
TOO_LOW_BELOW: Final = 100  # api and its neighbours need about this many at once
ERROR_THRESHOLD: Final = 5.0
ALERT_DELAY_MIN: Final = 3
QUEUE_TIMEOUT: Final = "consumer: POST api /v1/orders timed out after 5000 ms"
API_NO_CONNECTION: Final = "db connect failed: too many clients"

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "lower db connection limit to save memory",
    "medium": "release",
    "hard": "release",
}


def _count(value: ConfigValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


class CascadingFailure(Fault):
    name = FaultName.CASCADING_FAILURE
    fault_type = FaultType.BAD_CONFIG_DEPLOY

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        db = services.get(SERVICE)
        if db is None or _count(db.config.get(LIMIT_KEY)) is None:
            raise SimError(f"{SERVICE} needs a numeric {LIMIT_KEY} for this fault")
        if not {"api", ALERT_SERVICE} <= services.keys():
            raise SimError(f"this fault needs the api and {ALERT_SERVICE} services")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 240 + rng.randint(0, 30)
        self._healthy = db.config[LIMIT_KEY]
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
            config_diff=[ConfigChange(key=LIMIT_KEY, old=self._healthy, new=BAD_LIMIT)],
            effective_from=self._inject_at,
        )

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=ALERT_SERVICE,
            metric="error_rate",
            comparator="above",
            threshold=ERROR_THRESHOLD,
            fires_at=self._inject_at + ALERT_DELAY_MIN,
            title=f"{ALERT_SERVICE} error_rate above {ERROR_THRESHOLD:g}%",
            description=(
                f"{ALERT_SERVICE} error_rate has been above {ERROR_THRESHOLD:g}% "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return [self._record]

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        limit = _count(view.config_at(SERVICE, t).get(LIMIT_KEY))
        if limit is None or limit >= TOO_LOW_BELOW:
            return NO_EFFECTS
        rng = derive_rng(self._seed, "fault", self.name, t)
        metrics = {
            SERVICE: {"connections_used": limit},
            "api": {
                "error_rate": round(rng.uniform(2.0, 4.0), 2),
                "p95_latency_ms": round(rng.uniform(600.0, 1200.0), 2),
            },
            ALERT_SERVICE: {"error_rate": round(rng.uniform(10.0, 30.0), 2)},
        }
        refused = f"FATAL: sorry, too many clients already ({LIMIT_KEY}={limit:g})"
        logs = [
            *(
                LogEvent(service=SERVICE, level="ERROR", message=refused)
                for _ in range(rng.randint(1, 2))
            ),
            *(
                LogEvent(service="api", level="ERROR", message=API_NO_CONNECTION)
                for _ in range(rng.randint(2, 3))
            ),
            *(
                LogEvent(service=ALERT_SERVICE, level="ERROR", message=QUEUE_TIMEOUT)
                for _ in range(rng.randint(2, 3))
            ),
        ]
        return Effects(metrics=metrics, logs=logs)

    def ground_truth(self) -> GroundTruth:
        deploy_id = self._record.deploy.id
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref=LIMIT_KEY,
            primary_fix=ProposedAction(
                action=ActionName.ROLLBACK_DEPLOY,
                params={"deploy_id": deploy_id},
                rationale=f"Roll back {deploy_id}, which cut db {LIMIT_KEY} to {BAD_LIMIT}.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.UPDATE_CONFIG,
                    params={"service": SERVICE, "key": LIMIT_KEY, "value": self._healthy},
                    rationale=f"Restore db {LIMIT_KEY} to {self._healthy}.",
                )
            ],
        )
