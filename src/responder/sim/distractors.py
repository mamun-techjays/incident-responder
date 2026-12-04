"""Red herrings for `medium` and harder scenarios (SPEC §3.4).

Each one looks suspicious in logs or metrics but never touches the metric that alerts, so no fix
aimed at it can clear the incident. `DiskUsageWarning` and `CacheRetries` appear in every
scenario; `CacheMemoryHigh` and `ReportsSlowQuery` each mimic one fault's symptoms.
"""

from typing import Final, Protocol

from responder.sim.effects import Effects, EffectSource, LogEvent, StateView
from responder.sim.rng import derive_rng
from responder.types import SimMinute

_DISK_EVERY_MIN: Final = 10
_CACHE_EVERY_MIN: Final = 6
_CACHE_MEMORY_EVERY_MIN: Final = 15
_REPORTS_EVERY_MIN: Final = 12
# A slow reports query. Simulated log text: nothing here is ever executed.
_REPORTS_STATEMENT: Final = "SELECT day, sum(total) FROM reports WHERE created_at > $1 GROUP BY day"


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


class CacheMemoryHigh:
    """cache memory sits near 86% all day, as a full cache does, with an eviction WARN now and then.

    The red herring for `memory_leak`: high memory on another service, but flat and below 90%.
    """

    def __init__(self, seed: int) -> None:
        self._seed = seed
        self._phase = derive_rng(seed, "distractor", "cache-memory", "phase").randrange(
            _CACHE_MEMORY_EVERY_MIN
        )

    @property
    def description(self) -> str:
        return "cache memory_pct steady near 86% with periodic eviction WARN lines (not causal)"

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        rng = derive_rng(self._seed, "distractor", "cache-memory", t)
        memory = round(rng.uniform(85.0, 87.5), 2)
        logs = []
        if t % _CACHE_MEMORY_EVERY_MIN == self._phase:
            limit = view.config_at("cache", t).get("maxmemory_mb")
            logs.append(
                LogEvent(
                    service="cache",
                    level="WARN",
                    message=(
                        f"used memory at {memory:.0f}% of maxmemory ({limit} MB); "
                        "evicting keys (allkeys-lru)"
                    ),
                )
            )
        return Effects(metrics={"cache": {"memory_pct": memory}}, logs=logs)


class ReportsSlowQuery:
    """A reports query is slow every few minutes, all day, before and during any incident.

    The red herring for `missing_index`: slow-query lines on db that are not new and that use an
    index. Too rare to move db's query p95.
    """

    def __init__(self, seed: int) -> None:
        self._seed = seed
        self._phase = derive_rng(seed, "distractor", "reports", "phase").randrange(
            _REPORTS_EVERY_MIN
        )

    @property
    def description(self) -> str:
        return "periodic db slow-query WARN lines on the reports table, from before the incident"

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        if t % _REPORTS_EVERY_MIN != self._phase:
            return Effects()
        rng = derive_rng(self._seed, "distractor", "reports", t)
        return Effects(
            logs=[
                LogEvent(
                    service="db",
                    level="WARN",
                    message=(
                        f"slow query: {rng.randint(1100, 1500)} ms, plan: Index Scan using "
                        f"reports_created_at_idx on reports (rows={rng.randint(40_000, 90_000)}), "
                        f"statement: {_REPORTS_STATEMENT}"
                    ),
                )
            ]
        )
