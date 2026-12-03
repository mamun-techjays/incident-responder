"""Property: scenario generation is deterministic and never touches wall-clock time or the
global random generator, for any seed (T1.2)."""

import random
import time
from contextlib import ExitStack
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

from responder.sim.generator import generate
from responder.sim.metrics import SERVICE_METRICS, SERVICES
from responder.sim.world import World
from responder.types import FaultType

_GLOBAL_RANDOM = [
    "random",
    "randint",
    "randrange",
    "choice",
    "choices",
    "uniform",
    "gauss",
    "shuffle",
    "seed",
]
_WALL_CLOCK = ["time", "time_ns", "monotonic", "perf_counter"]


def _dump(world: World) -> str:
    parts = []
    for service in SERVICES:
        parts.append(world.logs(service, 0, world.now, limit=1_000_000).model_dump_json())
        for metric in SERVICE_METRICS[service]:
            parts.append(world.metric(service, metric, 0, world.now).model_dump_json())
    return "\n".join(parts)


def _forbidden(name: str) -> mock.Mock:
    return mock.Mock(side_effect=AssertionError(f"simulator used {name}"))


@settings(max_examples=8, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=100_000), difficulty=st.sampled_from(["easy", "medium"])
)
def test_generation_is_deterministic_without_global_state(seed: int, difficulty: str) -> None:
    with ExitStack() as stack:
        for name in _GLOBAL_RANDOM:
            stack.enter_context(mock.patch.object(random, name, _forbidden(f"random.{name}")))
        for name in _WALL_CLOCK:
            stack.enter_context(mock.patch.object(time, name, _forbidden(f"time.{name}")))

        world_a, scenario_a = generate(seed, FaultType.BAD_CONFIG_DEPLOY, difficulty)
        world_b, scenario_b = generate(seed, FaultType.BAD_CONFIG_DEPLOY, difficulty)
        dump_a, dump_b = _dump(world_a), _dump(world_b)

    assert dump_a == dump_b
    assert scenario_a == scenario_b
