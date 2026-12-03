"""Red herrings for `medium` and harder scenarios (SPEC §3.4).

Each one looks suspicious in logs or metrics but never touches the metric that alerts, so no fix
aimed at it can clear the incident.
"""

from typing import Final, Protocol

from responder.sim.effects import Effects, EffectSource, LogEvent, StateView
from responder.sim.rng import derive_rng
from responder.types import SimMinute

_DISK_EVERY_MIN: Final = 10
_CACHE_EVERY_MIN: Final = 6


class Distractor(EffectSource, Protocol):
    @property
    def description(self) -> str:
        """One line for reports: what the red herring is. Never shown to the agent."""
        ...


class DiskUsageWarning:
    """db disk sits near 70% and db logs a WARN about it every few minutes."""

    def __init__(self, seed: int) -> None:
        self._seed = seed
        self._phase = derive_rng(seed, "distractor", "disk", "phase").randrange(_DISK_EVERY_MIN)

    @property
    def description(self) -> str:
        return "db disk_pct near 70% with periodic 'disk usage at 70%' WARN lines (not causal)"

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        rng = derive_rng(self._seed, "distractor", "disk", t)
        metrics = {"db": {"disk_pct": round(rng.uniform(69.0, 71.0), 2)}}
        logs = []
        if t % _DISK_EVERY_MIN == self._phase:
            logs.append(
                LogEvent(
                    service="db", level="WARN", message="disk usage at 70% on /var/lib/postgresql"
                )
            )
        return Effects(metrics=metrics, logs=logs)


class CacheRetries:
    """api retries a slow cache GET now and then; cache p95 blips at the same minutes."""

    def __init__(self, seed: int) -> None:
        self._seed = seed
        self._phase = derive_rng(seed, "distractor", "cache", "phase").randrange(_CACHE_EVERY_MIN)

    @property
    def description(self) -> str:
        return "occasional api 'retrying cache GET' WARN lines and cache p95 blips (not causal)"

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        if t % _CACHE_EVERY_MIN != self._phase:
            return Effects()
        rng = derive_rng(self._seed, "distractor", "cache", t)
        session = rng.randint(1000, 9999)
        return Effects(
            metrics={"cache": {"p95_latency_ms": round(rng.uniform(12.0, 18.0), 2)}},
            logs=[
                LogEvent(
                    service="api",
                    level="WARN",
                    message=f"retrying cache GET session:{session} after 50ms timeout (attempt 2)",
                )
            ],
        )
