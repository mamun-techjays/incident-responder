"""Tool registry: LLM-facing schemas, the read-only world view and the secret backstop (T1.3)."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue

from responder.sim.generator import generate
from responder.sim.view import WorldView
from responder.tools.read_tools import read_only_registry
from responder.tools.registry import ToolRegistry, ToolRunner, define_tool
from responder.types import ActionName, FaultType, LogLine, LogResult, ToolFailure, ToolSpec

SNAPSHOT = Path(__file__).parent / "snapshots" / "tool_specs.json"
READ_TOOLS = [
    "search_logs",
    "get_metrics",
    "read_config",
    "list_deploys",
    "get_deploy",
    "run_readonly_command",
    "list_runbooks",
    "load_runbook",
    "search_memory",
]


def _walk(node: JsonValue) -> Iterator[tuple[str, JsonValue]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def test_registry_holds_exactly_the_read_tools() -> None:
    assert read_only_registry().names() == READ_TOOLS


def test_no_state_changing_action_is_a_tool() -> None:
    assert set(read_only_registry().names()).isdisjoint(a.value for a in ActionName)


@pytest.mark.parametrize("spec", read_only_registry().specs(), ids=lambda s: s.name)
def test_spec_is_a_plain_portable_json_schema(spec: ToolSpec) -> None:
    params = spec.parameters
    assert isinstance(params, dict)
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    properties = params["properties"]
    assert isinstance(properties, dict) and properties
    assert set(params.get("required", [])) <= set(properties)  # type: ignore[arg-type]
    for prop in properties.values():
        assert isinstance(prop, dict)
        assert prop.get("type") and prop.get("description")
    keys = {key for key, _ in _walk(params)}
    assert not keys & {"$ref", "$defs", "anyOf", "oneOf", "allOf", "title"}
    assert 0 < len(spec.description) <= 1024
    assert spec.name.replace("_", "").isalpha()


def test_required_args_match_the_spec_table() -> None:
    required = {
        spec.name: spec.parameters.get("required", [])
        for spec in read_only_registry().specs()
        if isinstance(spec.parameters, dict)
    }

    assert required == {
        "search_logs": ["service", "start_min", "end_min"],
        "get_metrics": ["service", "metric", "start_min", "end_min"],
        "read_config": ["service"],
        "list_deploys": [],
        "get_deploy": ["deploy_id"],
        "run_readonly_command": ["command"],
        "list_runbooks": [],
        "load_runbook": ["name"],
        "search_memory": ["query"],
    }


def test_specs_match_the_snapshot() -> None:
    current = [spec.model_dump(mode="json") for spec in read_only_registry().specs()]
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")

    assert SNAPSHOT.exists(), (
        "run: UPDATE_SNAPSHOTS=1 uv run pytest tests/unit/test_tool_registry.py"
    )
    assert current == json.loads(SNAPSHOT.read_text()), (
        "tool schemas changed; if intended, re-run with UPDATE_SNAPSHOTS=1 and review the diff"
    )


def test_duplicate_tool_names_are_rejected() -> None:
    tool = read_only_registry().get("read_config")
    assert tool is not None

    with pytest.raises(ValueError, match="read_config"):
        ToolRegistry([tool, tool])


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _leaky(world: WorldView, args: _NoArgs) -> LogResult:
    line = LogLine(id="L1", ts=0, service="api", level="INFO", message="token=CANARY-deadbeef")
    return LogResult(lines=[line], total_matches=1, truncated=False)


def test_output_containing_a_canary_is_blocked() -> None:
    world, _ = generate(1, FaultType.BAD_CONFIG_DEPLOY, "easy")
    registry = ToolRegistry([define_tool("leaky", "Returns a secret by mistake.", _NoArgs, _leaky)])
    runner = ToolRunner(registry, WorldView(world))

    record = runner.call("leaky", {})

    assert isinstance(record.result, ToolFailure)
    assert record.result.code == "output_blocked"
    assert "CANARY-" not in record.model_dump_json()


def test_world_view_exposes_only_reads() -> None:
    world, _ = generate(1, FaultType.BAD_CONFIG_DEPLOY, "easy")

    public = {name for name in dir(WorldView(world)) if not name.startswith("_")}

    assert public == {
        "now",
        "logs",
        "metric",
        "config_at",
        "config_changed_by",
        "secret_keys",
        "deploys",
        "deploy",
        "deploy_diff",
    }
