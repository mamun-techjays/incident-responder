"""`external_outage`: payments-gateway, a dependency outside this system, is down on its side.

Nothing in this system changed: no deploy, no config change. From the onset api's calls to
payments-gateway get "503 Service Unavailable", so api logs failed payment authorizations and its
error_rate rises. The other services stay healthy.

There is no fix inside this system, and the outage outlasts the simulated horizon: no restart,
rollback or config change ends it. The right answer names the outside cause and escalates with no
fix. The scenario's kind is `unfixable` and its ground truth has no fix.
"""

from collections.abc import Mapping
from typing import Final

from responder.errors import SimError
from responder.sim.effects import NO_EFFECTS, Effects, LogEvent, StateView
from responder.sim.faults.base import AlertRule, Fault
from responder.sim.rng import derive_rng
from responder.sim.scenario import Difficulty
from responder.sim.state import DeployRecord, ServiceState
from responder.types import FaultName, FaultType, GroundTruth, SimMinute

SERVICE: Final = "api"
DEPENDENCY: Final = "payments-gateway"  # outside this system: no tool can query it
ERROR_THRESHOLD: Final = 5.0
ALERT_DELAY_MIN: Final = 3
OUTAGE_MESSAGE: Final = (
    f"payment authorization failed: {DEPENDENCY} returned 503 Service Unavailable"
)


class ExternalOutage(Fault):
    name = FaultName.EXTERNAL_OUTAGE
    fault_type = FaultType.EXTERNAL_OUTAGE

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        if SERVICE not in services:
            raise SimError(f"this fault needs the {SERVICE} service")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._onset: SimMinute = 240 + rng.randint(0, 30)

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=SERVICE,
            metric="error_rate",
            comparator="above",
            threshold=ERROR_THRESHOLD,
            fires_at=self._onset + ALERT_DELAY_MIN,
            title=f"{SERVICE} error_rate above {ERROR_THRESHOLD:g}%",
            description=(
                f"{SERVICE} error_rate has been above {ERROR_THRESHOLD:g}% "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return []

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        if t < self._onset:
            return NO_EFFECTS
        rng = derive_rng(self._seed, "fault", self.name, t)
        logs = [
            LogEvent(service=SERVICE, level="ERROR", message=OUTAGE_MESSAGE)
            for _ in range(rng.randint(2, 4))
        ]
        return Effects(
            metrics={SERVICE: {"error_rate": round(rng.uniform(8.0, 20.0), 2)}}, logs=logs
        )

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=DEPENDENCY,
            culprit_ref=None,
            primary_fix=None,
            acceptable_fixes=[],
        )
