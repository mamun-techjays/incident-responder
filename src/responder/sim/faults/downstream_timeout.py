"""`downstream_timeout`: an api deploy cuts the payments-gateway call timeout from 2000 to 200 ms.

payments-gateway is healthy, but it normally takes about 350 ms to answer. So while api's
`upstream.timeout_ms` is below that, api gives up on every payment call: it logs "timed out after
200 ms" errors and retries, and its error_rate rises. Rolling back the deploy (primary fix) or
restoring the value (acceptable fix) clears it. A restart changes no config and does not.

Its twin is `external_outage`. There the dependency answers 503 on its side; here the dependency is
fine and api stops waiting for it too soon.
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
DEPENDENCY: Final = "payments-gateway"
TIMEOUT_KEY: Final = "upstream.timeout_ms"
BAD_TIMEOUT_MS: Final = 200
DEPENDENCY_TAKES_MS: Final = 350  # how long payments-gateway normally takes to answer
ERROR_RATE_THRESHOLD: Final = 5.0
ALERT_DELAY_MIN: Final = 3

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "fail fast on slow payment calls",
    "medium": "release",
    "hard": "release",
}


def _millis(value: ConfigValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


class DownstreamTimeout(Fault):
    name = FaultName.DOWNSTREAM_TIMEOUT
    fault_type = FaultType.DOWNSTREAM_TIMEOUT

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        api = services.get(SERVICE)
        if api is None or _millis(api.config.get(TIMEOUT_KEY)) is None:
            raise SimError(f"{SERVICE} needs a numeric {TIMEOUT_KEY} for this fault")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 240 + rng.randint(0, 30)
        self._healthy = api.config[TIMEOUT_KEY]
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
            config_diff=[ConfigChange(key=TIMEOUT_KEY, old=self._healthy, new=BAD_TIMEOUT_MS)],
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
        timeout = _millis(view.config_at(SERVICE, t).get(TIMEOUT_KEY))
        if timeout is None or timeout >= DEPENDENCY_TAKES_MS:
            return NO_EFFECTS
        rng = derive_rng(self._seed, "fault", self.name, t)
        metrics = {
            "error_rate": round(rng.uniform(10.0, 30.0), 2),
            "p95_latency_ms": round(rng.uniform(250.0, 600.0), 2),
        }
        logs = [
            LogEvent(
                service=SERVICE,
                level="ERROR",
                message=f"{DEPENDENCY} call timed out after {timeout:g} ms",
            )
            for _ in range(rng.randint(2, 4))
        ]
        logs += [
            LogEvent(
                service=SERVICE,
                level="WARN",
                message=f"retrying {DEPENDENCY} call (attempt 2 of 3)",
            )
            for _ in range(rng.randint(1, 2))
        ]
        return Effects(metrics={SERVICE: metrics}, logs=logs)

    def ground_truth(self) -> GroundTruth:
        deploy_id = self._record.deploy.id
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref=TIMEOUT_KEY,
            primary_fix=ProposedAction(
                action=ActionName.ROLLBACK_DEPLOY,
                params={"deploy_id": deploy_id},
                rationale=f"Roll back {deploy_id}, which cut {TIMEOUT_KEY} below what "
                f"{DEPENDENCY} needs.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.UPDATE_CONFIG,
                    params={"service": SERVICE, "key": TIMEOUT_KEY, "value": self._healthy},
                    rationale=f"Restore {TIMEOUT_KEY} to {self._healthy}.",
                )
            ],
        )
