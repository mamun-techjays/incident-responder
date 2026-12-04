"""`disk_full`: old files fill the db data disk until writes fail. No deploy is involved.

db disk_pct sits at its usual level, then climbs in a straight line to 100%. From 75% db logs a
WARN with the usage every few minutes; from 99% writes fail with "No space left on device" and api
starts to see errors on writes. The alert is "above 95% for 10 minutes", so by the time it fires
writes are already failing.

Freeing disk space on db (`free_disk`, the only fix) drops usage to 45%, and it then grows slowly
enough to stay well under the threshold. A restart, a rollback or a config change frees nothing.
The flat "disk usage at 70%" red herring is left out of this scenario: it would contradict the
real signal.
"""

import math
from collections.abc import Mapping
from typing import Final

from responder.errors import SimError
from responder.sim.effects import Effects, LogEvent, StateView
from responder.sim.faults.base import AlertRule, Fault
from responder.sim.rng import derive_rng
from responder.sim.scenario import Difficulty
from responder.sim.state import DeployRecord, ServiceState
from responder.types import (
    ActionName,
    FaultName,
    FaultType,
    GroundTruth,
    ProposedAction,
    SimMinute,
)

SERVICE: Final = "db"
MOUNT: Final = "/var/lib/postgresql"
DISK_THRESHOLD: Final = 95.0
ALERT_FOR_MIN: Final = 10
NORMAL_PCT: Final = 50.0  # db's usual disk_pct
NOISE_PCT: Final = 0.3
WARN_FROM_PCT: Final = 75.0
WARN_EVERY_MIN: Final = 5
FULL_FROM_PCT: Final = 99.0
FREED_PCT: Final = 45.0
GROWTH_AFTER_FREEING: Final = 0.02  # disk_pct per minute once the old files are gone
FULL_MESSAGE: Final = 'could not extend file "base/16384/2619": No space left on device'


class DiskFull(Fault):
    name = FaultName.DISK_FULL
    fault_type = FaultType.DISK_FULL

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        if SERVICE not in services:
            raise SimError(f"this fault needs the {SERVICE} service")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._rate = round(rng.uniform(0.50, 0.60), 4)  # disk_pct per minute while filling
        # The first minute even the lowest noisy value is above the threshold; it stays above.
        self._onset: SimMinute = 240 + rng.randint(0, 30)
        margin = DISK_THRESHOLD + NOISE_PCT + 0.2 - NORMAL_PCT
        self._fill_from: SimMinute = self._onset - math.ceil(margin / self._rate)
        self._warn_phase = rng.randrange(WARN_EVERY_MIN)

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=SERVICE,
            metric="disk_pct",
            comparator="above",
            threshold=DISK_THRESHOLD,
            fires_at=self._onset + ALERT_FOR_MIN,
            title=f"{SERVICE} disk_pct above {DISK_THRESHOLD:g}%",
            description=(
                f"{SERVICE} disk_pct has been above {DISK_THRESHOLD:g}% for {ALERT_FOR_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return []

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        rng = derive_rng(self._seed, "fault", self.name, t)
        noise = rng.uniform(-NOISE_PCT, NOISE_PCT)
        freed = view.last_applied(SERVICE, ActionName.FREE_DISK, t)
        if freed is not None:
            disk = FREED_PCT + GROWTH_AFTER_FREEING * (t - freed) + noise
        else:
            disk = min(100.0, NORMAL_PCT + self._rate * max(0, t - self._fill_from) + noise)
        disk = round(disk, 2)
        metrics: dict[str, dict[str, float]] = {SERVICE: {"disk_pct": disk}}
        logs = []
        if disk >= WARN_FROM_PCT and t % WARN_EVERY_MIN == self._warn_phase:
            logs.append(
                LogEvent(
                    service=SERVICE, level="WARN", message=f"disk usage at {disk:.0f}% on {MOUNT}"
                )
            )
        if disk >= FULL_FROM_PCT:
            metrics[SERVICE]["error_rate"] = round(rng.uniform(3.0, 8.0), 2)
            metrics["api"] = {"error_rate": round(rng.uniform(1.0, 3.0), 2)}
            logs += [
                LogEvent(service=SERVICE, level="ERROR", message=FULL_MESSAGE)
                for _ in range(rng.randint(2, 3))
            ]
            logs.append(
                LogEvent(
                    service="api",
                    level="ERROR",
                    message="POST /v1/orders failed: db returned an error writing the order",
                )
            )
        return Effects(metrics=metrics, logs=logs)

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref=MOUNT,
            primary_fix=ProposedAction(
                action=ActionName.FREE_DISK,
                params={"service": SERVICE},
                rationale=f"Free space on {MOUNT}: old files filled it and writes now fail.",
            ),
            acceptable_fixes=[],
        )
