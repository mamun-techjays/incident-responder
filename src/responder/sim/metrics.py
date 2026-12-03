"""Services, metrics and their healthy baselines (SPEC §3.2)."""

from collections.abc import Mapping
from typing import Final, Literal, get_args

from responder.sim.rng import derive_rng
from responder.types import SimMinute

ServiceName = Literal["api", "db", "cache", "queue"]
MetricName = Literal[
    "error_rate",
    "p95_latency_ms",
    "cpu_pct",
    "memory_pct",
    "disk_pct",
    "connections_used",
    "restarts",
    "cert_days_left",
    "query_p95_ms",
]

SERVICES: Final[tuple[ServiceName, ...]] = get_args(ServiceName)

METRIC_UNITS: Final[Mapping[str, str]] = {
    "error_rate": "%",
    "p95_latency_ms": "ms",
    "cpu_pct": "%",
    "memory_pct": "%",
    "disk_pct": "%",
    "connections_used": "count",
    "restarts": "count",
    "cert_days_left": "days",
    "query_p95_ms": "ms",
}

_COMMON: Final = (
    "error_rate",
    "p95_latency_ms",
    "cpu_pct",
    "memory_pct",
    "disk_pct",
    "connections_used",
    "restarts",
    "cert_days_left",
)

SERVICE_METRICS: Final[Mapping[str, tuple[str, ...]]] = {
    "api": _COMMON,
    "db": (*_COMMON, "query_p95_ms"),
    "cache": _COMMON,
    "queue": _COMMON,
}

_BASELINES: Final[Mapping[str, Mapping[str, float]]] = {
    "api": {
        "error_rate": 0.3,
        "p95_latency_ms": 120,
        "cpu_pct": 35,
        "memory_pct": 55,
        "disk_pct": 40,
        "connections_used": 20,
        "restarts": 0,
        "cert_days_left": 200,
    },
    "db": {
        "error_rate": 0.1,
        "p95_latency_ms": 15,
        "cpu_pct": 30,
        "memory_pct": 60,
        "disk_pct": 50,
        "connections_used": 40,
        "restarts": 0,
        "cert_days_left": 200,
        "query_p95_ms": 40,
    },
    "cache": {
        "error_rate": 0.05,
        "p95_latency_ms": 2,
        "cpu_pct": 15,
        "memory_pct": 45,
        "disk_pct": 30,
        "connections_used": 30,
        "restarts": 0,
        "cert_days_left": 200,
    },
    "queue": {
        "error_rate": 0.1,
        "p95_latency_ms": 8,
        "cpu_pct": 20,
        "memory_pct": 40,
        "disk_pct": 35,
        "connections_used": 10,
        "restarts": 0,
        "cert_days_left": 200,
    },
}

_STEADY: Final = frozenset({"restarts", "cert_days_left"})
_COUNTS: Final = frozenset({"connections_used", "restarts"})


def baseline(seed: int, service: str, metric: str, t: SimMinute, jitter: float) -> float:
    """Healthy value of `metric` at minute `t`: the base value with seeded relative jitter."""
    base = _BASELINES[service][metric]
    if metric in _STEADY:
        return float(base)
    noise = derive_rng(seed, "metric", service, metric, t).uniform(-jitter, jitter)
    value = base * (1 + noise)
    if metric in _COUNTS:
        return float(round(value))
    return round(value, 2)
