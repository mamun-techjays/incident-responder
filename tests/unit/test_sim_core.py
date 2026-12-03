"""Simulator building blocks and purity rules (T1.2)."""

import ast
from pathlib import Path
from typing import get_args

import pytest

from responder.errors import SimError
from responder.sim.clock import SimClock
from responder.sim.metrics import (
    METRIC_UNITS,
    SERVICE_METRICS,
    SERVICES,
    MetricName,
    ServiceName,
)
from responder.sim.rng import derive_rng

SIM_DIR = Path(__file__).resolve().parents[2] / "src" / "responder" / "sim"


def test_clock_advances_and_rejects_going_backwards() -> None:
    clock = SimClock(10)
    clock.advance(5)

    assert clock.now == 15
    with pytest.raises(SimError):
        clock.advance(-1)


def test_clock_rejects_negative_start() -> None:
    with pytest.raises(SimError):
        SimClock(-1)


def test_derived_rng_depends_only_on_seed_and_labels() -> None:
    a = [derive_rng(7, "metric", "api", 3).random() for _ in range(3)]
    b = [derive_rng(7, "metric", "api", 3).random() for _ in range(3)]

    assert a == b
    assert derive_rng(7, "metric", "api", 3).random() != derive_rng(8, "metric", "api", 3).random()
    assert derive_rng(7, "metric", "api", 3).random() != derive_rng(7, "metric", "api", 4).random()


def _sim_sources() -> list[Path]:
    files = sorted(SIM_DIR.rglob("*.py"))
    assert files
    return files


@pytest.mark.parametrize("path", _sim_sources(), ids=lambda p: p.name)
def test_sim_uses_no_wall_clock_or_global_random(path: Path) -> None:
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not {a.name for a in node.names} & {"time", "datetime"}, path
        if isinstance(node, ast.ImportFrom):
            assert node.module not in {"time", "datetime"}, path
            if node.module == "random":
                assert {a.name for a in node.names} <= {"Random"}, path
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "random"
        ):
            assert node.attr == "Random", f"{path}: global random.{node.attr}"


def test_service_and_metric_literals_match_the_tables() -> None:
    assert get_args(ServiceName) == SERVICES
    assert set(SERVICE_METRICS) == set(SERVICES)
    assert set(METRIC_UNITS) == set(get_args(MetricName))
    assert {m for metrics in SERVICE_METRICS.values() for m in metrics} == set(METRIC_UNITS)
