"""`cache_too_small`: a cache deploy cuts `maxmemory_mb` from 1024 to 64. Category: bad config.

The symptom shows up in another service than the cause. With 64 MB the cache evicts almost
everything: cache memory_pct pins near 100% and cache logs evictions. Most api reads now miss the
cache and go to db, so db works harder and api's p95 latency climbs past the alert. api itself
changed nothing; its WARN lines name the cache.

The answer is `bad_config_deploy` in `cache`. Rolling back the deploy (primary fix) or restoring
the value (acceptable fix) clears it. Restarting the cache or api does not.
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

SERVICE: Final = "cache"
ALERT_SERVICE: Final = "api"
MEMORY_KEY: Final = "maxmemory_mb"
BAD_MB: Final = 64
TOO_SMALL_BELOW_MB: Final = 512  # api's working set needs about this much
LATENCY_THRESHOLD: Final = 3000.0
ALERT_DELAY_MIN: Final = 3

_SUMMARIES: Final[Mapping[Difficulty, str]] = {
    "easy": "shrink cache memory to cut hosting cost",
    "medium": "release",
    "hard": "release",
}


def _megabytes(value: ConfigValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


class CacheTooSmall(Fault):
    name = FaultName.CACHE_TOO_SMALL
    fault_type = FaultType.BAD_CONFIG_DEPLOY

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        cache = services.get(SERVICE)
        if cache is None or _megabytes(cache.config.get(MEMORY_KEY)) is None:
            raise SimError(f"{SERVICE} needs a numeric {MEMORY_KEY} for this fault")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._inject_at: SimMinute = 240 + rng.randint(0, 30)
        self._healthy = cache.config[MEMORY_KEY]
        # The morning's background deploy already took the cache one patch up.
        previous = bump_patch(cache.version)
        version = bump_patch(previous)
        summary = _SUMMARIES[difficulty]
        self._record = DeployRecord(
            deploy=Deploy(
                id=make_deploy_id(seed, SERVICE, self._inject_at),
                ts=self._inject_at,
                service=SERVICE,
                version=version,
                summary=summary if difficulty == "easy" else f"{summary} {version}",
            ),
            previous_version=previous,
            config_diff=[ConfigChange(key=MEMORY_KEY, old=self._healthy, new=BAD_MB)],
            effective_from=self._inject_at,
        )

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=ALERT_SERVICE,
            metric="p95_latency_ms",
            comparator="above",
            threshold=LATENCY_THRESHOLD,
            fires_at=self._inject_at + ALERT_DELAY_MIN,
            title=f"{ALERT_SERVICE} p95_latency_ms above {LATENCY_THRESHOLD:g} ms",
            description=(
                f"{ALERT_SERVICE} p95_latency_ms has been above {LATENCY_THRESHOLD:g} ms "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return [self._record]

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        size = _megabytes(view.config_at(SERVICE, t).get(MEMORY_KEY))
        if size is None or size >= TOO_SMALL_BELOW_MB:
            return NO_EFFECTS
        rng = derive_rng(self._seed, "fault", self.name, t)
        miss_pct = rng.randint(60, 90)
        metrics = {
            SERVICE: {"memory_pct": round(rng.uniform(97.0, 100.0), 2)},
            ALERT_SERVICE: {"p95_latency_ms": round(rng.uniform(3200.0, 4500.0), 2)},
            "db": {
                "cpu_pct": round(rng.uniform(70.0, 85.0), 2),
                "query_p95_ms": round(rng.uniform(200.0, 600.0), 2),
            },
        }
        logs = [
            LogEvent(
                service=SERVICE,
                level="WARN",
                message=f"evicted {rng.randint(800, 5000)} keys (maxmemory {size:g}mb reached)",
            )
            for _ in range(rng.randint(1, 2))
        ]
        logs.append(
            LogEvent(
                service=ALERT_SERVICE,
                level="WARN",
                message=f"cache miss rate {miss_pct}% on GET /v1/orders",
            )
        )
        return Effects(metrics=metrics, logs=logs)

    def ground_truth(self) -> GroundTruth:
        deploy_id = self._record.deploy.id
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref=MEMORY_KEY,
            primary_fix=ProposedAction(
                action=ActionName.ROLLBACK_DEPLOY,
                params={"deploy_id": deploy_id},
                rationale=f"Roll back {deploy_id}, which cut the cache's {MEMORY_KEY} to {BAD_MB}.",
            ),
            acceptable_fixes=[
                ProposedAction(
                    action=ActionName.UPDATE_CONFIG,
                    params={"service": SERVICE, "key": MEMORY_KEY, "value": self._healthy},
                    rationale=f"Restore the cache's {MEMORY_KEY} to {self._healthy}.",
                )
            ],
        )
