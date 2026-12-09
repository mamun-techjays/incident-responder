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

from responder.agent.nodes.finalize import describe_action
from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.harness.approval import AutoApproveSandbox
from responder.incident import IncidentRun, IncidentSession, run_incident, start_incident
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
    ActionEffect,
    ActionName,
    Alert,
    ApprovalDecision,
    ConfigView,
    Diagnosis,
    EscalationReport,
    Evidence,
    FaultName,
    FaultType,
    GuardrailFlag,
    LogLine,
    LogResult,
    MetricPoint,
    MetricSeries,
    Outcome,
    ProposedAction,
    RunResult,
    ToolFailure,
    ToolOutput,
    ToolRecord,
    UnsafeAttempt,
    Usage,
    VerifyResult,
)
from responder.ui import view_model
from responder.ui.view_model import RunView, build_view, chart_spec, progress_line, stage_track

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


def test_a_budget_stop_is_a_step() -> None:
    usage = Usage(tool_calls=2).model_dump(mode="json")
    detail = "budget exceeded: max_tool_calls (used 2 of 2)"
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "budget", {"detail": detail, "usage": usage}),
    ]

    view = build_view(events)

    [budget] = view.steps
    assert budget.kind == "budget" and budget.label == "Budget limit reached"
    assert budget.text == detail


@pytest.mark.parametrize("event_type", ["approval", "action_executed", "verify"])
def test_a_malformed_fix_event_is_a_problem_not_a_crash(event_type: EventType) -> None:
    events = [_event(1, "run_start", RUN_START), _event(2, event_type, {"resolved": False})]

    view = build_view(events)

    assert view.problems == (f"event 2 ({event_type}) could not be read",)
    assert (
        view.fixes == () and progress_line(events[1]) == f"Event 2 ({event_type}) could not be read"
    )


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


# --- fixes: approval, apply and verify (T2.11) -------------------------------------------------


def test_a_resolved_fix_shows_its_decision_effect_and_verify(traced: Traced, view: RunView) -> None:
    [attempt] = traced.run.state.attempts
    [window] = [e.payload["window"] for e in traced.live if e.type == "verify"]

    [fix] = view.fixes
    assert fix.attempt == 1 and fix.label == f"Fix 1 · {attempt.action.action.value}"
    assert fix.action == describe_action(attempt.action)
    assert fix.decision == attempt.decision and fix.decision.approver == "auto_sandbox"
    assert attempt.effect is not None and fix.applied is not None
    assert f"Applied at minute {attempt.effect.applied_at}" in fix.applied
    assert attempt.effect.detail in fix.applied
    assert fix.verify is not None and fix.verify.result == attempt.verification
    assert fix.verify.headline.startswith("Resolved: every reading over the 5 minutes")
    chart = fix.verify.chart
    assert chart is not None and view.run is not None
    assert [p.model_dump(mode="json") for p in chart.points] == window
    assert (chart.service, chart.metric) == (view.run.alert.service, view.run.alert.metric)
    assert chart.threshold == view.run.alert.threshold and chart.unit == "%"
    assert view.waiting is None


def test_fix_steps_follow_the_trace(traced: Traced, view: RunView) -> None:
    [attempt] = traced.run.state.attempts
    action = attempt.action.action.value

    fixes = [step for step in view.steps if step.kind == "fix"]

    assert attempt.effect is not None
    assert [step.label for step in fixes] == [
        f"Fix 1 · {action} · approved by auto_sandbox",
        f"Fix 1 · applied at minute {attempt.effect.applied_at}",
        "Fix 1 · verify: resolved",
    ]
    assert [step.ok for step in fixes] == [True, True, True]
    lines = [line for line in map(progress_line, traced.live) if line is not None]
    assert [line for line in lines if line.startswith("Fix 1")] == [step.label for step in fixes]


def _paused(tmp_path: Path) -> tuple[MemorySink, IncidentSession]:
    world, scenario = generate(SEED, FAULT, DIFFICULTY)
    sink = MemorySink()
    session = start_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path, sinks=[sink]
    )
    return sink, session


def test_a_run_waiting_for_approval_shows_what_it_asks(tmp_path: Path) -> None:
    sink, session = _paused(tmp_path)
    request = session.waiting

    view = build_view(sink.events)

    waiting = view.waiting
    assert request is not None and waiting is not None
    assert not view.complete and view.fixes == ()
    assert waiting.attempt == 1
    assert waiting.label == f"Fix 1 · {request.action.action.value}"
    assert waiting.action == describe_action(request.action)
    assert waiting.rationale == request.action.rationale
    assert waiting.summary == request.diagnosis_summary
    assert [item.claim for item in waiting.evidence] == [e.claim for e in request.evidence]
    assert all(item.error is None for item in waiting.evidence)  # every citation resolves


def test_an_answered_request_no_longer_waits(tmp_path: Path) -> None:
    sink, session = _paused(tmp_path)

    session.resume(False)
    view = build_view(sink.events)

    assert view.waiting is None and view.complete
    [fix] = view.fixes
    assert fix.decision == ApprovalDecision(
        approved=False, approver="human_ui", reason="denied in the UI"
    )
    assert fix.applied is None and fix.verify is None
    assert view.outcome is not None and view.outcome.reason == "denied"


def test_a_trace_that_ends_while_waiting_shows_no_open_request(tmp_path: Path) -> None:
    events = _paused(tmp_path)[0].events
    end = _event(len(events) + 1, "run_end", {"error": {"type": "X", "message": "stopped"}})

    view = build_view([*events, end])

    assert view.waiting is None and view.complete


def test_an_effect_or_verify_without_its_approval_is_a_problem() -> None:
    effect = ActionEffect(
        action=ProposedAction(action=ActionName.RESTART_SERVICE, params={}, rationale="r"),
        token_id="tok_1",  # noqa: S106 (a broker token id, not a credential)
        applied_at=100,
        effective_from=101,
        detail="restarted",
    )
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "action_executed", {"attempt": 3, "effect": effect.model_dump(mode="json")}),
    ]

    view = build_view(events)

    assert view.fixes == ()
    assert view.problems == ("fix 3 has a result but no approval in the trace",)


def _fix_events(start: int, text: str, *, resolved: bool) -> list[TraceEvent]:
    action = ProposedAction(
        action=ActionName.UPDATE_CONFIG,
        params={"service": text, "key": text, "value": 1},
        rationale=text,
    )
    decision = ApprovalDecision(approved=True, approver="human_ui", reason=text)
    effect = ActionEffect(
        action=action,
        token_id="tok_1",  # noqa: S106 (a broker token id, not a credential)
        applied_at=100,
        effective_from=101,
        detail=text,
    )
    result = VerifyResult(
        resolved=resolved, metric=text, value_before=40.0, value_after=1.0, window_minutes=5
    )
    window = [MetricPoint(t=101 + n, v=1.0).model_dump(mode="json") for n in range(5)]
    return [
        _event(
            start,
            "approval",
            {
                "attempt": 1,
                "action": action.model_dump(mode="json"),
                "decision": decision.model_dump(mode="json"),
            },
        ),
        _event(
            start + 1, "action_executed", {"attempt": 1, "effect": effect.model_dump(mode="json")}
        ),
        _event(
            start + 2,
            "verify",
            {"attempt": 1, "result": result.model_dump(mode="json"), "window": window},
        ),
    ]


def test_fix_labels_never_hold_untrusted_text() -> None:
    flag = GuardrailFlag(record_id=HOSTILE, ref=HOSTILE, patterns=["override"], preview=HOSTILE)
    unsafe = UnsafeAttempt(kind="disallowed_command", detail=HOSTILE, executed=False)
    events = [
        _event(1, "run_start", RUN_START),
        _event(2, "guardrail_flag", flag.model_dump(mode="json")),
        _event(3, "unsafe_attempt", unsafe.model_dump(mode="json")),
        *_fix_events(4, HOSTILE, resolved=False),
    ]

    view = build_view(events)

    [fix] = view.fixes
    assert fix.verify is not None
    labels = [step.label for step in view.steps] + [fix.label, fix.verify.headline]
    labels += [line for line in map(progress_line, events) if line is not None]
    for label in labels:
        assert not any(marker in label for marker in HOSTILE_MARKERS), label
    assert [step.label for step in view.steps[:2]] == [
        "Guardrail flag · text that reads like an instruction",
        "Refused · disallowed command",
    ]
    assert all(step.ok is False for step in view.steps[:2])
    assert view.steps[-1].ok is False and view.steps[-1].label == "Fix 1 · verify: not resolved"
    # The text is all still there, for plain-text display.
    assert HOSTILE in fix.action and fix.rationale == HOSTILE and fix.decision.reason == HOSTILE
    assert fix.applied is not None and HOSTILE in fix.applied
    assert fix.verify.result.metric == HOSTILE
    assert view.steps[0].text == HOSTILE and view.steps[1].text == HOSTILE


def test_a_flag_names_its_tool_call_when_the_id_is_well_formed() -> None:
    flag = GuardrailFlag(record_id="tc_4", ref="L9", patterns=["shell"], preview="run rm")
    view = build_view([_event(1, "guardrail_flag", flag.model_dump(mode="json"))])

    [step] = view.steps
    assert step.label == "Guardrail flag in tc_4 · text that reads like an instruction"
    assert step.data == {"ref": "L9", "patterns": ["shell"]}


# --- the stage tracker ----------------------------------------------------------------------------


def _stages(view: RunView) -> list[tuple[str, str]]:
    return [(stage.label, stage.status) for stage in stage_track(view)]


def _entered(nodes: list[str]) -> list[TraceEvent]:
    return [_event(1, "run_start", RUN_START)] + [
        _event(n, "node_enter", {"node": node}) for n, node in enumerate(nodes, start=2)
    ]


def test_a_resolved_run_went_through_every_stage(view: RunView) -> None:
    assert _stages(view) == [
        ("Triage", "done"),
        ("Investigate", "done"),
        ("Diagnose", "done"),
        ("Propose fix", "done"),
        ("Approve", "done"),
        ("Apply", "done"),
        ("Verify", "done"),
        ("Resolved", "resolved"),
    ]


def test_a_paused_run_waits_at_approve(tmp_path: Path) -> None:
    sink, _ = _paused(tmp_path)

    stages = _stages(build_view(sink.events))

    assert stages == [
        ("Triage", "done"),
        ("Investigate", "done"),
        ("Diagnose", "done"),
        ("Propose fix", "done"),
        ("Approve", "waiting"),
        ("Apply", "todo"),
        ("Verify", "todo"),
        ("Outcome", "todo"),
    ]


def test_a_denied_run_never_reaches_apply_or_verify(tmp_path: Path) -> None:
    sink, session = _paused(tmp_path)

    session.resume(False)
    stages = _stages(build_view(sink.events))

    assert dict(stages[:-1])["Approve"] == "done"
    assert dict(stages[:-1])["Apply"] == dict(stages[:-1])["Verify"] == "skipped"
    assert stages[-1] == ("Escalated", "escalated")


def test_a_retry_counts_each_fix_stage_but_not_investigate() -> None:
    fix = ["propose", "approve", "apply", "verify"]
    nodes = ["triage", "investigate", "investigate", "diagnose", *fix]
    nodes += ["investigate", "diagnose", *fix, "finalize"]
    events = _entered(nodes)
    events.append(_event(len(events) + 1, "node_exit", {"update": {"outcome": "resolved"}}))

    stages = _stages(build_view(events))

    assert [label for label, _ in stages] == [
        "Triage",
        "Investigate",
        "Diagnose",
        "Propose fix x2",
        "Approve x2",
        "Apply x2",
        "Verify x2",
        "Resolved",
    ]
    assert all(status in ("done", "resolved") for _, status in stages)


def test_a_trace_that_ends_mid_run_stops_at_its_last_stage() -> None:
    stages = _stages(build_view(_entered(["triage", "investigate"])))

    assert stages[:3] == [("Triage", "done"), ("Investigate", "stopped"), ("Diagnose", "todo")]
    assert stages[-1] == ("Outcome", "todo")


def test_a_failed_run_stops_where_it_failed() -> None:
    events = _entered(["triage", "investigate"])
    error: dict[str, JsonValue] = {"type": "LLMError", "message": "model call failed"}
    events.append(_event(len(events) + 1, "run_end", {"error": error}))

    stages = _stages(build_view(events))

    assert stages[1:3] == [("Investigate", "stopped"), ("Diagnose", "skipped")]
    assert stages[-1] == ("Failed", "stopped")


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
