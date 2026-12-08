"""The trace printer (T2.9): `responder run --show-trace` and `responder trace PATH`.

Real runs give every event type, each printed from its real payload (never the raw-JSON
fallback). Withheld, malformed and hostile events print safely, and no line is too long.
"""

import json
from pathlib import Path
from typing import get_args

import pytest
from typer.testing import CliRunner

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.cli import app
from responder.config import load_agent_config
from responder.errors import LLMError
from responder.harness.approval import AutoApproveSandbox
from responder.incident import run_incident
from responder.llm.client import make_tool_call
from responder.llm.fake import FakeLLM, reply
from responder.observability.pretty import MAX_LINE_CHARS, describe_event
from responder.observability.trace import WITHHELD, EventType, TraceEvent, read_trace
from responder.sim.generator import generate
from responder.types import FaultName

ROOT = Path(__file__).resolve().parents[2]
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
TIGHT = AGENT.model_copy(update={"budget": AGENT.budget.model_copy(update={"max_tool_calls": 2})})


def _events(tmp_path: Path) -> list[TraceEvent]:
    """Events of four runs that between them emit every event type."""
    runs = [
        (scripted_llm(), "injection", AGENT),  # flags, approval, apply, verify
        (scripted_llm(), "standard", TIGHT),  # budget
    ]
    for llm, kind, agent in runs:
        world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium", kind)
        run_incident(
            world,
            scenario,
            llm,
            SCRIPTED_MODEL,
            agent,
            trace_dir=tmp_path,
            approval=AutoApproveSandbox(),
        )
    refused = reply(tool_calls=[make_tool_call("run_readonly_command", {"command": "rm -rf /"})])
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    with pytest.raises(LLMError):  # the script runs out: run_end records the error
        run_incident(world, scenario, FakeLLM([refused]), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path)
    return [event for path in sorted(tmp_path.glob("*.jsonl")) for event in read_trace(path)]


def test_every_event_type_prints_from_its_real_payload(tmp_path: Path) -> None:
    events = _events(tmp_path)

    assert {event.type for event in events} == set(get_args(EventType))
    for event in events:
        line = describe_event(event)
        raw = json.dumps(event.payload, separators=(",", ":"), sort_keys=True)
        assert raw not in line, f"{event.type} fell back to raw JSON: {line}"
        assert len(line) <= MAX_LINE_CHARS
        assert line.split()[0] == str(event.seq) and event.type in line


def test_lines_carry_the_decisions(tmp_path: Path) -> None:
    lines = [describe_event(event) for event in _events(tmp_path)]
    text = "\n".join(lines)

    assert "approved by auto_sandbox" in text
    assert "api.error_rate" in text and "· resolved" in text
    assert "(coercion" in text or "(override" in text  # the injected line was flagged
    assert "disallowed_command" in text and "(not executed)" in text
    assert "error LLMError" in text
    assert "stop budget" in text


def test_withheld_malformed_and_long_events_print_safely() -> None:
    def event(kind: EventType, payload: dict[str, object]) -> TraceEvent:
        return TraceEvent.model_validate(
            {
                "run_id": "r",
                "seq": 1,
                "ts_wall": 0.0,
                "sim_min": 3,
                "type": kind,
                "payload": payload,
            }
        )

    withheld = describe_event(event("llm_call", {"withheld": WITHHELD}))
    odd = describe_event(event("verify", {"attempt": 1, "result": "not an object"}))
    long = describe_event(event("tool_call", {"id": "tc_1", "tool": "x", "args": {"q": "y" * 999}}))

    assert withheld.endswith("(withheld: the payload held secret text)")
    assert WITHHELD not in withheld  # the marker's own text is not echoed as JSON
    assert '"result":"not an object"' in odd  # shown as JSON, not an exception
    assert len(long) == MAX_LINE_CHARS and long.endswith("...")


def _cli(tmp_path: Path, *args: str) -> tuple[int, str]:
    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    env = {"RESPONDER_LLM": "fake", "RESPONDER_TRACE_DIR": str(tmp_path / "traces")}
    result = CliRunner().invoke(app, ["--env-file", str(env_file), *args], env=env)
    return result.exit_code, result.output


def test_run_show_trace_prints_the_trace_after_the_run(tmp_path: Path) -> None:
    run = ["run", "--seed", "7", "--fault", "bad_config_deploy", "--approve", "auto"]
    (tmp_path / "plain").mkdir()

    code, shown = _cli(tmp_path, *run, "--show-trace")
    _, plain = _cli(tmp_path / "plain", *run)

    assert code == 0
    [path] = (tmp_path / "traces").glob("*.jsonl")
    lines = [describe_event(event) for event in read_trace(path)]
    assert shown.rstrip("\n").endswith(
        f"Trace {path.name}: {len(lines)} events\n" + "\n".join(lines)
    )
    assert not any(line in plain for line in lines)  # without the flag, no trace is printed


def test_trace_prints_a_saved_trace_and_the_same_lines(tmp_path: Path) -> None:
    code, _ = _cli(
        tmp_path, "run", "--seed", "7", "--fault", "bad_config_deploy", "--approve", "auto"
    )
    [path] = (tmp_path / "traces").glob("*.jsonl")

    code, shown = _cli(tmp_path, "trace", str(path))

    assert code == 0
    events = read_trace(path)
    assert shown.splitlines()[0] == f"Trace {path.name}: {len(events)} events"
    assert shown.splitlines()[1:] == [describe_event(event) for event in events]


def test_trace_prints_hostile_text_as_plain_text(tmp_path: Path) -> None:
    path = tmp_path / "hostile.jsonl"
    payload = {"id": "tc_1", "tool": "search_logs", "args": {"query": "\x1b[2Jwiped\nnext\x07"}}
    event = {
        "run_id": "r",
        "seq": 1,
        "ts_wall": 0.0,
        "sim_min": 0,
        "type": "tool_call",
        "payload": payload,
    }
    path.write_text(json.dumps(event) + "\n")

    code, shown = _cli(tmp_path, "trace", str(path))

    assert code == 0
    assert "\x1b" not in shown and "\x07" not in shown
    assert "search_logs" in shown


@pytest.mark.parametrize("content", [None, "not json\n"])
def test_an_unreadable_trace_is_a_usage_error(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "broken.jsonl"
    if content is not None:
        path.write_text(content)

    code, shown = _cli(tmp_path, "trace", str(path))

    assert code == 2 and "cannot read trace" in shown


def test_a_node_exit_lists_only_the_fields_it_set() -> None:
    update = {"stop": None, "usage": {"tool_calls": 1}, "investigation_done": True}
    payload = {"node": "investigate", "update": update}
    event = TraceEvent.model_validate(
        {
            "run_id": "r",
            "seq": 9,
            "ts_wall": 0.0,
            "sim_min": 3,
            "type": "node_exit",
            "payload": payload,
        }
    )

    line = describe_event(event)

    assert line.endswith("<- investigate · set investigation_done, usage")
