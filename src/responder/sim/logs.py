"""Background log lines: the everyday noise every service writes (SPEC §3.2)."""

from collections.abc import Mapping
from typing import Final

from responder.sim.effects import LogEvent
from responder.sim.rng import derive_rng
from responder.types import LogLevel, SimMinute

LEVEL_RANK: Final[Mapping[LogLevel, int]] = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}

_TEMPLATES: Final[Mapping[str, tuple[tuple[LogLevel, str], ...]]] = {
    "api": (
        ("INFO", "GET /v1/orders 200 in {ms}ms"),
        ("INFO", "GET /v1/users/{id} 200 in {ms}ms"),
        ("INFO", "POST /v1/checkout 201 in {ms}ms"),
        ("DEBUG", "session cache hit ratio {pct}%"),
        ("INFO", "health check ok"),
    ),
    "db": (
        ("INFO", "checkpoint complete: wrote {n} buffers"),
        ("INFO", "automatic vacuum of table orders: removed {n} dead tuples"),
        ("DEBUG", "connection authorized: user=app database=shop"),
        ("INFO", "health check ok"),
    ),
    "cache": (
        ("INFO", "keyspace stats: hits={n} misses={m}"),
        ("DEBUG", "evicted {m} keys (allkeys-lru)"),
        ("INFO", "health check ok"),
    ),
    "queue": (
        ("INFO", "consumed {n} messages from orders.created"),
        ("INFO", "published {m} messages to emails.outbound"),
        ("DEBUG", "consumer heartbeat ok"),
    ),
}


def background_lines(seed: int, service: str, t: SimMinute) -> list[LogEvent]:
    """One to three ordinary lines for `service` at minute `t`."""
    rng = derive_rng(seed, "logs", service, t)
    lines = []
    for _ in range(rng.randint(1, 3)):
        level, template = rng.choice(_TEMPLATES[service])
        fields = {
            "ms": rng.randint(8, 95),
            "id": rng.randint(1000, 99999),
            "pct": rng.randint(85, 99),
            "n": rng.randint(20, 900),
            "m": rng.randint(0, 40),
        }
        lines.append(LogEvent(service=service, level=level, message=template.format(**fields)))
    return lines
