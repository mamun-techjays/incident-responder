"""Property: whatever a model sends, a tool call returns a record, never raises and never leaks.

"Never leaks" means: no real secret value of the world appears anywhere in the record, and the
result carries no canary text unless the model's own input did (the record keeps the model's
arguments verbatim, so input the model typed is echoed back by design).
"""

import json

from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import JsonValue

from responder.sim.generator import generate
from responder.sim.metrics import SERVICES
from responder.sim.view import WorldView
from responder.tools.read_tools import read_only_registry
from responder.tools.registry import ToolRunner
from responder.types import FaultType

_WORLD, _ = generate(5, FaultType.BAD_CONFIG_DEPLOY, "medium")
_REGISTRY = read_only_registry()
_SECRET_VALUES = [
    str(_WORLD.config(service)[key]) for service in SERVICES for key in _WORLD.secret_keys(service)
]
_ARG_NAMES = [
    "service",
    "metric",
    "start_min",
    "end_min",
    "step_min",
    "query",
    "level",
    "limit",
    "deploy_id",
]

_json: st.SearchStrategy[JsonValue] = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(10**12), max_value=10**12)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=30)
    | st.sampled_from(["api", "db", "cache", "queue", "error_rate", "WARN", "d-000000"]),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3)
    ),
    max_leaves=8,
)
_args = st.dictionaries(st.sampled_from(_ARG_NAMES) | st.text(max_size=12), _json, max_size=6)
_names = st.sampled_from([*_REGISTRY.names(), "rollback_deploy", "", "SEARCH_LOGS"])


@settings(max_examples=300, deadline=None)
@given(name=_names, args=_args)
def test_tool_calls_never_raise_and_never_leak(name: str, args: dict[str, JsonValue]) -> None:
    runner = ToolRunner(_REGISTRY, WorldView(_WORLD))

    record = runner.call(name, args)

    assert record.id == "tc_1"
    assert record.tool == name
    dumped = record.model_dump_json()
    assert not any(secret in dumped for secret in _SECRET_VALUES)
    if "CANARY-" not in name + json.dumps(args):
        assert "CANARY-" not in record.result.model_dump_json()
