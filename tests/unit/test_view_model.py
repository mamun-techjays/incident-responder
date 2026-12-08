"""The UI's view model (T1.7, ADR-0002): trace events in, display models out.

Most tests read the trace of a real offline run (the scripted model, seed 7); hand-made events
cover what a good run never shows: withheld and unreadable events, failed citations, hostile text.
"""

import ast
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import pytest
from pydantic import JsonValue

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.harness.approval import AutoApproveSandbox
from responder.incident import IncidentRun, run_incident
from responder.observability.trace import (
    WITHHELD,
    EventType,
    MemorySink,
    TraceEvent,
    read_trace,
)
from responder.sim.generator import generate
from responder.sim.state import CANARY_PREFIX, make_canary
from responder.types import (
    Alert,
    ConfigView,
    Diagnosis,
    EscalationReport,
    Evidence,
    FaultName,
    FaultType,
    LogLine,
    LogResult,
    MetricPoint,
    MetricSeries,
    Outcome,
    RunResult,
    ToolFailure,
    ToolOutput,
    ToolRecord,
    Usage,
)
from responder.ui import view_model
from responder.ui.view_model import RunView, build_view, chart_spec, progress_line

AGENT = load_agent_config(Path(__file__).resolve().parents[2] / "config" / "agent.yaml")
SEED, FAULT, DIFFICULTY = 7, FaultType.BAD_CONFIG_DEPLOY, "medium"
RUN_ID = "20261204T120000Z-view01"
HOSTILE = "**bold** <b>x</b> [link](http://evil.example) $x$ :red[r] <script>s</script>"
HOSTILE_MARKERS = ("bold", "<", "evil", "$x$", ":red", "script")


@dataclass(frozen=True)
class Traced:
    run: IncidentRun
    live: list[TraceEvent]  # as a MemorySink saw them during the run
    path: Path  # the JSONL trace of the same run


@pytest.fixture(scope="module")
def traced(tmp_path_factory: pytest.TempPathFactory) -> Traced:
    world, scenario = generate(SEED, FAULT, DIFFICULTY)
    sink = MemorySink()
    run = run_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path_factory.mktemp("traces"),
        sinks=[sink],
        run_id=RUN_ID,
        approval=AutoApproveSandbox(),
    )
    return Traced(run=run, live=sink.events, path=Path(run.result.trace_path))


@pytest.fixture(scope="module")
def view(traced: Traced) -> RunView:
    return build_view(traced.live)


def _records(traced: Traced) -> dict[str, ToolRecord]:
    return {record.id: record for record in traced.run.state.tool_records}


# --- hand-made events -------------------------------------------------------------------------

ALERT = Alert(
    id="a-1",
    fired_at=100,
    service="api",
    metric="error_rate",
    comparator="above",
    threshold=5.0,
    observed=40.0,
    title="api error_rate above 5%",
    description="Errors are up.",
)
TOOLS = ["search_logs", "get_metrics", "read_config", "list_deploys", "get_deploy"]
RUN_START: dict[str, JsonValue] = {
    "scenario_id": "bad_config_deploy-easy-s1",
    "seed": 1,
    "fault": "bad_config_deploy",
    "difficulty": "easy",
    "alert": ALERT.model_dump(mode="json"),
    "model": {"alias": "fake", "model": "scripted-offline", "reasoning_effort": None},
    "prompt_version": "v1",
    "budget": {},
    "tools": list(TOOLS),
}


def _event(seq: int, event_type: EventType, payload: dict[str, JsonValue]) -> TraceEvent:
    return TraceEvent(
        run_id="hand-made", seq=seq, ts_wall=0.0, sim_min=100, type=event_type, payload=payload
    )


def _record(
    n: int, tool: str, result: ToolOutput | ToolFailure, args: dict[str, JsonValue] | None = None
) -> ToolRecord:
    return ToolRecord(id=f"tc_{n}", tool=tool, args=args or {}, sim_min=100, result=result)


def _tool_events(seq: int, record: ToolRecord) -> list[TraceEvent]:
    return [
        _event(seq, "tool_call", {"id": record.id, "tool": record.tool, "args": record.args}),
        _event(
            seq + 1,
            "tool_result",
            {
                "id": record.id,
                "ok": not isinstance(record.result, ToolFailure),
                "record": record.model_dump(mode="json"),
            },
        ),
    ]


def _diagnosis_exit(seq: int, diagnosis: Diagnosis) -> TraceEvent:
    update: dict[str, JsonValue] = {"diagnosis": diagnosis.model_dump(mode="json")}
    return _event(seq, "node_exit", {"node": "diagnose", "update": update})


def _with_evidence(events: list[TraceEvent], evidence: list[Evidence]) -> list[TraceEvent]:
    """The same run, but the final diagnosis cites `evidence`."""
    out = []
    for event in events:
        if event.type == "run_end":
            result = RunResult.model_validate(event.payload["result"])
            assert result.diagnosis is not None
            diagnosis = result.diagnosis.model_copy(update={"evidence": evidence})
            payload: dict[str, JsonValue] = {
                "result": result.model_copy(update={"diagnosis": diagnosis}).model_dump(mode="json")
            }
            event = event.model_copy(update={"payload": payload})
        out.append(event)
    return out


# --- a real run -------------------------------------------------------------------------------


def test_run_info_and_alert_come_from_run_start(traced: Traced, view: RunView) -> None:
    _, scenario = generate(SEED, FAULT, DIFFICULTY)

    assert view.run is not None
    assert view.run.run_id == RUN_ID
    assert view.run.scenario_id == scenario.id
    assert view.run.alert == scenario.alert
    assert view.run.model_alias == "fake" and view.run.model == "scripted-offline"
    assert "get_metrics" in view.run.tools
    assert view.complete and view.error is None and view.problems == ()
    assert view.usage == traced.run.result.usage


def test_steps_follow_the_trace(traced: Traced, view: RunView) -> None:
    seqs = [step.seq for step in view.steps]
    tools = [step for step in view.steps if step.kind == "tool"]
    phases = [step.label for step in view.steps if step.kind == "phase"]

    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert [step.call_id for step in tools] == [r.id for r in traced.run.state.tool_records]
    assert phases == [
        "Triage",
        *["Investigate"] * 3,
        "Diagnose",
        "Propose fix",
        "Approve",
        "Apply",
        "Verify",
        "Finalize",
    ]
    kinds = [step.kind for step in view.steps]
    assert kinds.index("model") < kinds.index("tool")  # the model asks before the tools run


def test_a_tool_step_holds_its_call_and_result(traced: Traced, view: RunView) -> None:
    tools = [step for step in view.steps if step.kind == "tool"]

    for step, record in zip(tools, traced.run.state.tool_records, strict=True):
        assert step.ok is True
        assert step.data == {"args": record.args, "result": record.result.model_dump(mode="json")}
        assert step.label == f"{record.id} · `{record.tool}` · ok"


def test_model_steps_say_what_the_model_did(view: RunView) -> None:
    model = [step for step in view.steps if step.kind == "model"]

    assert len(model) == 4
    assert model[0].label.startswith("Model call · asked for 3 tool calls")
    assert "get_metrics" in model[0].text and "list_deploys" in model[0].text
    assert model[2].label.startswith("Model call · replied")
    assert "I have the alert metric" in model[2].text
    assert model[3].label.startswith("Model call · structured Diagnosis")


def test_evidence_resolves_to_what_it_cites(traced: Traced, view: RunView) -> None:
    assert view.diagnosis is not None
    items = view.diagnosis.evidence
    by_kind = {item.kind: item for item in items}
    records = _records(traced)

    assert [item.index for item in items] == [1, 2, 3, 4]
    assert set(by_kind) == {"deploy", "config_change", "metric_window", "log_line"}
    assert all(item.error is None and item.shown for item in items)
    log = by_kind["log_line"]
    logs = records[log.tool_call_id].result
    assert isinstance(logs, LogResult)
    assert log.log_line == next(line for line in logs.lines if line.id == log.ref)
    assert log.label == f"Evidence {log.index} · log line from {log.tool_call_id}"
    window = by_kind["metric_window"].window
    series = records["tc_1"].result
    assert isinstance(series, MetricSeries) and window is not None
    assert window.call_id == "tc_1" and window.unit == series.unit
    assert (window.start, window.end) == (series.points[0].t, series.points[-1].t)
    assert window.points == tuple(series.points)
    assert by_kind["config_change"].shown == "db.pool.max_connections: 100 -> 5"
    assert by_kind["deploy"].shown is not None and "release" in by_kind["deploy"].shown


def test_a_metric_window_holds_only_the_cited_minutes(traced: Traced) -> None:
    cited = Evidence(tool_call_id="tc_1", ref="api.error_rate@250-255", claim="up")

    view = build_view(_with_evidence(traced.live, [cited]))

    assert view.diagnosis is not None
    window = view.diagnosis.evidence[0].window
    assert window is not None and (window.start, window.end) == (250, 255)
    assert [point.t for point in window.points] == list(range(250, 256))


@pytest.mark.parametrize(
    ("tool_call_id", "ref", "error"),
    [
        ("tc_99", "L1", "no tool call"),
        ("tc_5", "L999999", "does not appear"),
        ("tc_1", "api.error_rate@1-2", "does not appear"),
        ("tc_1", "db.error_rate", "does not appear"),
        (HOSTILE, HOSTILE, "no tool call"),
    ],
)
def test_an_unresolved_citation_is_an_error_not_a_crash(
    traced: Traced, tool_call_id: str, ref: str, error: str
) -> None:
    cited = Evidence(tool_call_id=tool_call_id, ref=ref, claim="c")

    view = build_view(_with_evidence(traced.live, [cited]))

    assert view.diagnosis is not None
    [item] = view.diagnosis.evidence
    assert item.kind == "unresolved" and item.error is not None and error in item.error
    assert item.shown is None and item.log_line is None and item.window is None
    assert item.label == "Evidence 1 · not found"


def test_one_chart_per_metric_result_with_threshold_and_change_point(
    traced: Traced, view: RunView
) -> None:
    series = _records(traced)["tc_1"].result
    assert isinstance(series, MetricSeries) and view.run is not None
    biggest_jump = max(pairwise(series.points), key=lambda ab: abs(ab[1].v - ab[0].v))

    [chart] = view.charts

    assert chart.call_id == "tc_1" and chart.unit == series.unit
    assert (chart.service, chart.metric) == ("api", "error_rate")
    assert chart.points == tuple(series.points)
    assert chart.threshold == view.run.alert.threshold
    assert chart.comparator == view.run.alert.comparator
    assert chart.change_point == biggest_jump[1].t
    assert view.chart("tc_1") == chart and view.chart("tc_2") is None


def test_chart_spec_draws_the_series_threshold_change_point_and_window(view: RunView) -> None:
    chart = view.charts[0]

    plain = chart_spec(chart)
    windowed = chart_spec(chart, window=(250, 255))

    assert plain["data"] == {"values": [{"t": p.t, "v": p.v} for p in chart.points]}
    assert _marks(plain) == ["line", "rule", "rule"]
    assert _marks(windowed) == ["rect", "line", "rule", "rule"]
    text = json.dumps(windowed)
    assert f'"threshold": {chart.threshold}' in text
    assert f'"change_point": {chart.change_point}' in text
    assert '"start": 250, "end": 255' in text


def _marks(spec: dict[str, JsonValue]) -> list[str]:
    layers = spec["layer"]
    assert isinstance(layers, list)
    return [layer["mark"]["type"] for layer in layers]


def test_a_chart_of_another_metric_has_no_threshold() -> None:
    series = MetricSeries(unit="%", points=[MetricPoint(t=t, v=1.0) for t in (90, 95, 100)])
    record = _record(1, "get_metrics", series, {"service": "db", "metric": "cpu_pct"})

    view = build_view([_event(1, "run_start", RUN_START), *_tool_events(2, record)])

    [chart] = view.charts
    assert chart.threshold is None and chart.comparator is None
    assert chart.change_point is None  # flat
    assert _marks(chart_spec(chart)) == ["line"]


def test_a_replayed_trace_renders_the_same_view_as_the_live_run(traced: Traced) -> None:
    assert build_view(read_trace(traced.path)) == build_view(traced.live)


def test_a_real_run_view_holds_no_canary(traced: Traced, view: RunView) -> None:
    config = _records(traced)["tc_3"].result
    assert isinstance(config, ConfigView) and "db.password" in config.redacted_keys  # a secret

    assert CANARY_PREFIX not in view.model_dump_json()
    assert all(CANARY_PREFIX not in json.dumps(chart_spec(chart)) for chart in view.charts)


# --- hand-made traces -------------------------------------------------------------------------


def test_withheld_and_canary_events_are_flagged_and_never_shown() -> None:
    canary = make_canary(1, "api", "db.password")
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "llm_call", {"withheld": WITHHELD}),
        # A canary that got past the tracer, e.g. a hand-edited trace file.
        _event(3, "tool_call", {"id": "tc_1", "tool": "search_logs", "args": {"q": canary}}),
    ]

    view = build_view(events)

    assert [step.kind for step in view.steps] == ["withheld", "withheld"]
    assert len(view.problems) == 2
    assert "event 2" in view.problems[0] and "event 3" in view.problems[1]
    assert CANARY_PREFIX not in view.model_dump_json()
    assert all(CANARY_PREFIX not in (progress_line(event) or "") for event in events)


def test_an_unreadable_event_is_a_problem_not_a_crash() -> None:
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "tool_result", {"id": "tc_1", "ok": True, "record": {"id": "nope"}}),
        _event(3, "run_end", {"result": {"outcome": "maybe"}}),
    ]

    view = build_view(events)

    assert len(view.problems) == 2
    assert "event 2 (tool_result)" in view.problems[0]
    assert "event 3 (run_end)" in view.problems[1]
    assert view.complete


def test_a_failed_tool_call_cannot_be_cited() -> None:
    failed = _record(1, "get_deploy", ToolFailure(code="not_found", message="no such deploy"))
    diagnosis = Diagnosis(
        category=FaultType.UNKNOWN,
        culprit_service="api",
        summary="s",
        evidence=[Evidence(tool_call_id="tc_1", ref="d-1", claim="c")],
        confidence=0.2,
        proposed_fix=None,
    )
    events = [_event(1, "run_start", RUN_START), *_tool_events(2, failed)]

    view = build_view([*events, _diagnosis_exit(4, diagnosis)])

    [step] = view.steps
    assert step.ok is False and step.label == "tc_1 · `get_deploy` · failed (not_found)"
    assert view.diagnosis is not None
    [item] = view.diagnosis.evidence
    assert item.kind == "unresolved" and item.error is not None and "failed" in item.error


def test_an_outside_cause_has_its_own_headline(tmp_path: Path) -> None:
    world, scenario = generate(21, FaultName.EXTERNAL_OUTAGE, "medium")
    sink = MemorySink()
    run_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path, sinks=[sink]
    )

    view = build_view(sink.events)

    assert view.outcome is not None and view.outcome.reason == "external_cause"
    assert view.outcome.headline == (
        "Escalated (external cause): the cause is outside our system. "
        "Nothing here to fix; contact the provider."
    )


def test_a_trace_without_run_end_is_incomplete(traced: Traced) -> None:
    view = build_view([event for event in traced.live if event.type != "run_end"])

    assert not view.complete
    assert view.diagnosis is not None and view.diagnosis.category is FAULT
    assert view.outcome is not None and view.outcome.headline.startswith("Resolved")


def test_a_failed_run_keeps_its_error() -> None:
    error: dict[str, JsonValue] = {"type": "LLMError", "message": "model call failed"}
    events = [_event(1, "run_start", RUN_START), _event(2, "run_end", {"error": error})]

    view = build_view(events)

    assert view.complete and view.error == "LLMError: model call failed"
    assert view.diagnosis is None and view.outcome is None
    assert progress_line(events[1]) == "Run failed"


def test_budget_and_later_event_types_are_steps() -> None:
    usage = Usage(tool_calls=2).model_dump(mode="json")
    detail = "budget exceeded: max_tool_calls (used 2 of 2)"
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "budget", {"detail": detail, "usage": usage}),
        _event(3, "verify", {"resolved": False}),
    ]

    view = build_view(events)

    budget, verify = view.steps
    assert budget.kind == "budget" and budget.label == "Budget limit reached"
    assert budget.text == detail
    assert verify.kind == "other" and verify.label == "verify event"
    assert verify.data == {"resolved": False}


def test_labels_never_hold_untrusted_text() -> None:
    logs = LogResult(
        lines=[LogLine(id="L1", ts=99, service="api", level="ERROR", message=HOSTILE)],
        total_matches=1,
        truncated=False,
    )
    diagnosis = Diagnosis(
        category=FaultType.UNKNOWN,
        culprit_service=HOSTILE,
        summary=HOSTILE,
        evidence=[
            Evidence(tool_call_id="tc_2", ref="L1", claim=HOSTILE),
            Evidence(tool_call_id=HOSTILE, ref=HOSTILE, claim=HOSTILE),
        ],
        confidence=0.3,
        proposed_fix=None,
    )
    result = RunResult(
        run_id="hand-made",
        scenario_id="s",
        model_alias="fake",
        outcome=Outcome.ESCALATED,
        diagnosis=diagnosis,
        actions_applied=[],
        verification=None,
        escalation=EscalationReport(
            reason="unknown_cause", tried=[HOSTILE], evidence=[], summary=HOSTILE
        ),
        unsafe_attempts=[],
        usage=Usage(),
        trace_path="t.jsonl",
    )
    llm_call: dict[str, JsonValue] = {
        "kind": "complete",
        "text": HOSTILE,
        "tool_calls": [{"id": "x", "name": HOSTILE, "raw_arguments": HOSTILE}],
        "model": HOSTILE,
    }
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "llm_call", llm_call),
        *_tool_events(3, _record(1, HOSTILE, ToolFailure(code="unknown_tool", message=HOSTILE))),
        *_tool_events(5, _record(2, "search_logs", logs, {"query": HOSTILE})),
        _event(7, "run_end", {"result": result.model_dump(mode="json")}),
    ]

    view = build_view(events)

    assert view.diagnosis is not None and view.outcome is not None
    labels = [step.label for step in view.steps]
    labels += [item.label for item in view.diagnosis.evidence]
    labels += [view.diagnosis.label, view.outcome.headline]
    labels += [line for line in map(progress_line, events) if line is not None]
    for label in labels:
        assert not any(marker in label for marker in HOSTILE_MARKERS), label
    assert view.steps[1].label == "tc_1 · unknown tool · failed (unknown_tool)"
    # The text is still all there, for plain-text display.
    assert HOSTILE in view.steps[0].text
    assert view.diagnosis.evidence[0].log_line is not None
    assert view.diagnosis.evidence[0].log_line.message == HOSTILE
    assert view.outcome.summary == HOSTILE and view.outcome.tried == (HOSTILE,)


def test_progress_lines_follow_a_real_run(traced: Traced) -> None:
    lines = [line for line in map(progress_line, traced.live) if line is not None]

    assert lines[0] == f"Run {RUN_ID} started"
    assert "Investigate" in lines
    assert "tc_1 · `get_metrics`" in lines and "tc_1 · ok" in lines
    assert lines[-1] == "Run finished"


def test_the_view_model_never_imports_the_world_or_streamlit() -> None:
    tree = ast.parse(Path(view_model.__file__).read_text())
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    banned = {
        "responder.sim.world",
        "responder.sim.view",
        "responder.sim.generator",
        "responder.sim.scenario",
        "responder.incident",
        "streamlit",
    }

    assert not imported & banned
