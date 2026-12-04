"""What you pick (`FaultName`) is split from what the agent must answer (`FaultType`).

Two incidents can share an answer category (`cache_too_small` and `cascading_failure` are both a
`bad_config_deploy`), so the simulator, the CLI, the UI and the golden set select by name, and the
ground truth keeps the category. Existing names, ids and worlds must not change.
"""

import hashlib
from pathlib import Path

import pytest

from responder.errors import SimError
from responder.observability.trace import read_trace
from responder.sim.generator import generate
from responder.sim.metrics import SERVICE_METRICS, SERVICES
from responder.sim.world import World
from responder.types import FaultName, FaultType
from responder.ui.view_model import build_view

SAMPLE_TRACES = Path("reports/week1/sample-traces")

# sha256 of each world and scenario at seed 21 medium, taken before the split (commit c18b2fe).
FINGERPRINTS = [
    (
        FaultName.BAD_CONFIG_DEPLOY,
        21,
        "57b03f5521b040847ebd242325e28c351b6a8a06ffe64055f20d6032d0f20cc3",
    ),
    (FaultName.MEMORY_LEAK, 21, "efccea87cbe7592eb996dceedd53fd412403d6e37af3bb4d43859d7f087adf4f"),
    (
        FaultName.MISSING_INDEX,
        21,
        "d10aae2cfc8b7bd34c71ed02b355f2c5dcd17a83706d78adbcffeb35a2ecb354",
    ),
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _dump(world: World, end: int) -> str:
    """Every log line and metric point up to `end` (the same dump as test_sim_faults.py)."""
    parts = []
    for service in SERVICES:
        parts.append(world.logs(service, 0, end, limit=1_000_000).model_dump_json())
        for metric in SERVICE_METRICS[service]:
            parts.append(world.metric(service, metric, 0, end).model_dump_json())
    return "\n".join(parts)


def test_every_category_except_unknown_has_a_same_named_fault() -> None:
    names = {name.value for name in FaultName}
    assert {c.value for c in FaultType if c is not FaultType.UNKNOWN} <= names


def test_there_are_ten_fault_names() -> None:
    assert [name.value for name in FaultName] == [
        "bad_config_deploy",
        "memory_leak",
        "missing_index",
        "expired_cert",
        "disk_full",
        "downstream_timeout",
        "external_outage",
        "connection_leak",
        "cache_too_small",
        "cascading_failure",
    ]


def test_generate_accepts_a_name_or_a_legacy_category() -> None:
    a = generate(7, FaultName.MISSING_INDEX, "medium")[1]
    b = generate(7, FaultType.MISSING_INDEX, "medium")[1]

    assert a.model_dump_json() == b.model_dump_json()
    assert a.fault is FaultName.MISSING_INDEX
    assert a.fault_type is FaultType.MISSING_INDEX
    assert a.id == "missing_index-medium-s7"


def test_generate_rejects_a_category_that_is_not_a_fault() -> None:
    with pytest.raises(SimError, match="names a category, not a fault"):
        generate(7, FaultType.UNKNOWN, "medium")


@pytest.mark.parametrize(("name", "seed", "digest"), FINGERPRINTS)
def test_existing_scenarios_are_unchanged(name: FaultName, seed: int, digest: str) -> None:
    world, scenario = generate(seed, name, "medium")

    assert _sha256(_dump(world, world.now) + scenario.model_dump_json(exclude={"fault"})) == digest


@pytest.mark.parametrize("path", sorted(SAMPLE_TRACES.glob("*.jsonl")), ids=lambda p: p.stem)
def test_old_sample_traces_still_replay(path: Path) -> None:
    view = build_view(read_trace(path))

    assert view.run is not None
    assert view.complete
    assert view.outcome is not None
