"""`memory_leak`: a new api version leaks memory at a steady rate (SPEC §3.3).

From the leaking deploy on, api memory_pct climbs in a straight line from its normal level. Past
75% api logs long GC pauses, and CPU and p95 latency rise with them. Past 95% allocations fail:
api logs out-of-memory errors and its error_rate climbs. Memory saturates just under 100%.

The process is never restarted on its own (ADR-0004): an automatic restart would clear the alert
with no fix at all, and a verify loop or an eval could then credit a wrong fix. So the alert
clears only through an action. Rolling back the deploy (primary fix) stops the leak. Restarting
api (acceptable mitigation) frees the memory, but the leak starts again from the restart and the
alert returns about two hours later. The deploy changes no config: only its timing and the shape
of the metric point to it.
"""

import math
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
    Deploy,
    FaultName,
    FaultType,
    GroundTruth,
    ProposedAction,
    SimMinute,
)

SERVICE: Final = "api"
MEMORY_THRESHOLD: Final = 90.0
ALERT_DELAY_MIN: Final = 3
NORMAL_PCT: Final = 55.0  # api's usual memory_pct
NOISE_PCT: Final = 1.5
GC_FROM_PCT: Final = 75.0
OOM_FROM_PCT: Final = 95.0
CEILING_PCT: Final = 99.0

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "add in-process cache for order lookups",
    "medium": "release",
    "hard": "release",
}


class MemoryLeak(Fault):
    name = FaultName.MEMORY_LEAK
    fault_type = FaultType.MEMORY_LEAK

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        api = services.get(SERVICE)
        if api is None:
            raise SimError(f"this fault needs the {SERVICE} service")
        rng = derive_rng(seed, "fault", self.fault_type, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 60 + rng.randint(0, 40)
        self._rate = round(rng.uniform(0.22, 0.30), 4)  # memory_pct per minute
        # The first minute even the lowest noisy value is clearly above the threshold. From then
        # on it stays above, and it is still below OOM_FROM_PCT when the alert fires.
        margin = MEMORY_THRESHOLD + NOISE_PCT + 0.5 - NORMAL_PCT
        above_from = self._inject_at + math.ceil(margin / self._rate)
        self._fires_at: SimMinute = above_from + ALERT_DELAY_MIN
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
            metric="memory_pct",
            comparator="above",
            threshold=MEMORY_THRESHOLD,
            fires_at=self._fires_at,
            title=f"{SERVICE} memory_pct above {MEMORY_THRESHOLD:g}%",
            description=(
                f"{SERVICE} memory_pct has been above {MEMORY_THRESHOLD:g}% "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return [self._record]

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        if view.version_at(SERVICE, t) != self._version:
            return NO_EFFECTS
        leaking_since = self._inject_at
        restart = view.last_restart(SERVICE, t)
        if restart is not None and restart > leaking_since:
            leaking_since = restart  # a restart frees the memory; the leak starts over
        rng = derive_rng(self._seed, "fault", self.fault_type, t)
        noise = rng.uniform(-NOISE_PCT, NOISE_PCT)
        memory = round(min(CEILING_PCT, NORMAL_PCT + self._rate * (t - leaking_since) + noise), 2)
        metrics = {"memory_pct": memory}
        logs = []
        if memory >= GC_FROM_PCT:
            pause = round(150 + (memory - GC_FROM_PCT) * 40 + rng.uniform(0, 80))
            metrics["cpu_pct"] = round(35 + (memory - GC_FROM_PCT) * 1.5 + rng.uniform(-2, 2), 2)
            metrics["p95_latency_ms"] = round(120 + pause * 0.4 + rng.uniform(-10, 10), 2)
            logs.append(
                LogEvent(
                    service=SERVICE,
                    level="WARN",
                    message=f"GC pause {pause}ms: heap {memory:.0f}% used after full collection",
                )
            )
        if memory >= OOM_FROM_PCT:
            metrics["error_rate"] = round(2 + (memory - OOM_FROM_PCT) * 3 + rng.uniform(0, 1), 2)
            logs += [
                LogEvent(
                    service=SERVICE,
                    level="ERROR",
                    message=(
                        f"out of memory: cannot allocate {rng.randint(4, 64)} MB for request buffer"
                    ),
                )
                for _ in range(rng.randint(1, 3))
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
                rationale=f"Roll back {deploy_id}, whose version {self._version} leaks memory.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.RESTART_SERVICE,
                    params={"service": SERVICE},
                    rationale="Mitigation only: frees the leaked memory, which then grows again.",
                )
            ],
        )
