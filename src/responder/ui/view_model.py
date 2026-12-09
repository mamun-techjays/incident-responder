"""What the run viewer shows (ADR-0002), built only from trace events.

`build_view` turns the events of one run, live from a sink or read back from
`traces/<run_id>.jsonl`, into a `RunView` for `app.py` to render. It is pure, imports no Streamlit
and never sees the `World`: it shows only what the trace holds, and the trace is already redacted
(ADR-0007). As a second guard, an event that still holds `CANARY-` text is shown as withheld.

Text is split by trust, because Streamlit renders widget labels as markdown:
- `label` and `headline` fields, and `progress_line`, are built here only from harness values:
  numbers, enum values, `tc_N` ids, node names and tool names that match the tool-name pattern.
  They are safe as widget labels.
- Every other text field may hold untrusted text (log lines, config, deploy notes, model output,
  tool arguments) and must be shown as plain text.

Nothing here raises on a bad event: an event that cannot be read is listed in `problems`, and a
citation that does not resolve is an `EvidenceView` with an `error`.
"""

import re
from collections.abc import Iterable, Mapping
from itertools import pairwise
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from responder.agent.evidence import describe_ref, metric_window
from responder.agent.nodes.finalize import describe_action
from responder.observability.trace import TraceEvent, is_valid_run_id
from responder.sim.state import CANARY_PREFIX
from responder.types import (
    ActionEffect,
    Alert,
    ApprovalDecision,
    ApprovalRequest,
    ConfigView,
    DeployDetail,
    Diagnosis,
    EscalationReason,
    EscalationReport,
    Evidence,
    FaultType,
    GuardrailFlag,
    LogLine,
    LogResult,
    MetricPoint,
    MetricSeries,
    Outcome,
    ProposedAction,
    RunResult,
    SimMinute,
    ToolFailure,
    ToolRecord,
    UnsafeAttempt,
    Usage,
    VerifyResult,
)

StepKind = Literal["phase", "model", "tool", "fix", "guardrail", "budget", "withheld", "other"]
EvidenceKind = Literal[
    "log_line", "metric_window", "config_value", "config_change", "deploy", "unresolved"
]
StageStatus = Literal["done", "waiting", "todo", "skipped", "stopped", "resolved", "escalated"]

_TOOL_NAME: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")  # as ToolSpec.name, with a length cap
_CALL_ID: Final = re.compile(r"tc_\d{1,9}")
_SCHEMA_NAME: Final = re.compile(r"[A-Z][A-Za-z0-9]{0,63}")
_PHASES: Final = {
    "triage": "Triage",
    "investigate": "Investigate",
    "diagnose": "Diagnose",
    "propose": "Propose fix",
    "approve": "Approve",
    "apply": "Apply",
    "verify": "Verify",
    "finalize": "Finalize",
    "escalate": "Escalate",
}
_NODES: Final = {label: node for node, label in _PHASES.items()}
# The path a run takes before its outcome, in order. Finalize and escalate end it.
_TRACK: Final = ("triage", "investigate", "diagnose", "propose", "approve", "apply", "verify")
_FIX_STAGES: Final = frozenset({"propose", "approve", "apply", "verify"})
_KIND_NAMES: Final[dict[EvidenceKind, str]] = {
    "log_line": "log line",
    "metric_window": "metric window",
    "config_value": "config value",
    "config_change": "config change",
    "deploy": "deploy",
    "unresolved": "not found",
}
_THRESHOLD_COLOR: Final = "#d62728"
_CHANGE_COLOR: Final = "#ff7f0e"
_WINDOW_COLOR: Final = "#1f77b4"


# --- display models ---------------------------------------------------------------------------


class _View(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunInfo(_View):
    """What `run_start` says about the run. All text here is untrusted."""

    run_id: str
    scenario_id: str
    seed: int
    fault: str
    difficulty: str
    alert: Alert
    model_alias: str
    model: str
    reasoning_effort: str | None
    prompt_version: str
    tools: tuple[str, ...]


class StepView(_View):
    """One step in trace order: a phase, a model call, a tool call and its result, a budget stop."""

    seq: int  # the event that opened the step
    sim_min: SimMinute
    kind: StepKind
    label: str  # trusted
    call_id: str | None = None  # tool steps: the `tc_N` id
    ok: bool | None = None  # tool steps: None until the result arrives
    text: str = ""  # untrusted plain text
    data: JsonValue = None  # untrusted structured data, to show as JSON


class ChartView(_View):
    """One `get_metrics` result."""

    call_id: str
    service: str  # untrusted: from the call's arguments
    metric: str  # untrusted
    unit: str
    points: tuple[MetricPoint, ...]
    threshold: float | None  # the alert's, when this is the alert's service and metric
    comparator: Literal["above", "below"] | None
    change_point: SimMinute | None  # where the largest jump between two points lands

    @property
    def title(self) -> str:
        """Untrusted: holds the service and metric the call asked for."""
        return f"{self.call_id} · {self.service}.{self.metric} ({self.unit})"


class MetricWindow(_View):
    """The points a metric citation covers."""

    call_id: str  # the `get_metrics` call whose chart holds them
    start: SimMinute
    end: SimMinute
    unit: str
    points: tuple[MetricPoint, ...]


class EvidenceView(_View):
    """One evidence item and what it cites, or why it cites nothing."""

    index: int  # 1-based, as in the diagnosis
    label: str  # trusted
    kind: EvidenceKind
    tool_call_id: str  # untrusted: the model's text
    ref: str  # untrusted
    claim: str  # untrusted
    shown: str | None  # what the ref points at, as one line (`describe_ref`); untrusted
    log_line: LogLine | None = None  # for a log line citation
    window: MetricWindow | None = None  # for a metric citation
    error: str | None = None  # why it does not resolve


class DiagnosisView(_View):
    label: str  # trusted
    category: FaultType
    confidence: float
    culprit_service: str  # untrusted from here on
    summary: str
    fix: str | None  # the proposed action, as `describe_action` writes it
    rationale: str | None
    evidence: tuple[EvidenceView, ...]


class VerifyView(_View):
    """What verify saw after a fix: the alert metric over the window it waited for."""

    headline: str  # trusted
    result: VerifyResult  # `metric` is untrusted text
    chart: ChartView | None  # the window's points, with the alert threshold


class FixView(_View):
    """One proposed fix: who decided, what was applied and what verify saw."""

    attempt: int
    label: str  # trusted: the attempt and the action name
    action: str  # untrusted from here on: the action and its parameters (`describe_action`)
    rationale: str
    decision: ApprovalDecision  # `reason` is untrusted
    applied: str | None  # what the executor did, None if nothing was applied
    verify: VerifyView | None


class ApprovalView(_View):
    """A fix waiting for a person's answer: what the approval card shows."""

    attempt: int
    label: str  # trusted
    action: str  # untrusted from here on
    rationale: str
    summary: str  # the diagnosis summary
    evidence: tuple[EvidenceView, ...]
    flags: tuple[str, ...]  # guardrail flags seen in the run


class OutcomeView(_View):
    headline: str  # trusted
    outcome: Outcome | None  # None while the run has not finished
    reason: EscalationReason | None
    summary: str  # untrusted
    tried: tuple[str, ...]  # untrusted: the tool calls, with their arguments


class StageView(_View):
    """One stage of the run's path, for the phase tracker."""

    label: str  # trusted: a fixed stage name, with a count when it ran more than once
    status: StageStatus


class RunView(_View):
    run: RunInfo | None  # None if the trace has no readable `run_start`
    steps: tuple[StepView, ...]
    charts: tuple[ChartView, ...]
    diagnosis: DiagnosisView | None
    fixes: tuple[FixView, ...]  # in attempt order
    waiting: ApprovalView | None  # a fix the run stopped to ask about, still unanswered
    outcome: OutcomeView | None
    usage: Usage | None
    error: str | None  # untrusted: the error the run stopped on
    complete: bool  # the trace has its `run_end`
    problems: tuple[str, ...]  # events withheld or unreadable; trusted

    def chart(self, call_id: str) -> ChartView | None:
        return next((chart for chart in self.charts if chart.call_id == call_id), None)


# --- event payloads, read leniently -----------------------------------------------------------


class _Payload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class _ModelPayload(_Payload):
    alias: str
    model: str
    reasoning_effort: str | None = None


class _RunStart(_Payload):
    scenario_id: str
    seed: int
    fault: str
    difficulty: str
    alert: Alert
    model: _ModelPayload
    prompt_version: str
    tools: list[str]


class _NodeEnter(_Payload):
    node: str


class _NodeUpdate(_Payload):
    approval_request: ApprovalRequest | None = None
    diagnosis: Diagnosis | None = None
    escalation: EscalationReport | None = None
    outcome: Outcome | None = None
    usage: Usage | None = None


class _NodeExit(_Payload):
    update: _NodeUpdate


class _AskedCall(_Payload):
    name: str
    raw_arguments: str = ""


class _LLMCall(_Payload):
    kind: str = "complete"
    response_schema: str | None = Field(default=None, alias="schema")
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    text: str = ""
    tool_calls: list[_AskedCall] = Field(default_factory=list)
    error: str | None = None


class _ToolCall(_Payload):
    id: str = Field(pattern=r"^tc_\d+$")
    tool: str
    args: dict[str, JsonValue]


class _ToolResult(_Payload):
    record: ToolRecord


class _Budget(_Payload):
    detail: str


class _Approval(_Payload):
    attempt: int
    action: ProposedAction
    decision: ApprovalDecision


class _Executed(_Payload):
    attempt: int
    effect: ActionEffect


class _Verified(_Payload):
    attempt: int
    result: VerifyResult
    window: list[MetricPoint] = Field(default_factory=list)


class _RunError(_Payload):
    type: str
    message: str


class _RunEnd(_Payload):
    result: RunResult | None = None
    error: _RunError | None = None


# --- building the view ------------------------------------------------------------------------


def build_view(events: Iterable[TraceEvent]) -> RunView:
    """The display model of one run's events, in order. Partial traces are fine."""
    builder = _Builder()
    for event in events:
        builder.add(event)
    return builder.view()


def stage_track(view: RunView) -> tuple[StageView, ...]:
    """Where the run has been, as the trace shows it: each stage of its path, then its outcome.

    A stage it entered is `done`, and the one it stopped to ask a person about is `waiting`. A fix
    stage that ran more than once, as after a retry, says how many times (investigate loops once
    per model turn, so its count says nothing). A finished run `skipped` the stages it never
    reached; an unfinished one has them still `todo`, and a trace that ends or fails without an
    outcome marks its last stage `stopped`.
    """
    entered = [
        _NODES[step.label] for step in view.steps if step.kind == "phase" and step.label in _NODES
    ]
    outcome = _outcome_stage(view)
    ended = outcome.status in ("resolved", "escalated")
    stopped = not ended and view.waiting is None  # it failed, or its trace ends mid-run
    last = next((node for node in reversed(entered) if node in _TRACK), None)
    stages: list[StageView] = []
    for node in _TRACK:
        runs = entered.count(node)
        counted = runs > 1 and node in _FIX_STAGES
        label = _PHASES[node] + (f" x{runs}" if counted else "")
        if view.waiting is not None and node == "approve":
            status: StageStatus = "waiting"
        elif runs and stopped and node == last:
            status = "stopped"
        elif runs:
            status = "done"
        else:
            status = "skipped" if ended or view.complete else "todo"
        stages.append(StageView(label=label, status=status))
    return (*stages, outcome)


def _outcome_stage(view: RunView) -> StageView:
    shown = view.outcome
    if shown is not None and shown.outcome is Outcome.RESOLVED:
        return StageView(label="Resolved", status="resolved")
    if shown is not None and (shown.outcome is Outcome.ESCALATED or shown.reason is not None):
        return StageView(label="Escalated", status="escalated")
    if view.error is not None or (view.complete and view.waiting is None):
        return StageView(label="Failed", status="stopped")
    return StageView(label="Outcome", status="todo")


def progress_line(event: TraceEvent) -> str | None:
    """A trusted one-line note for a live progress list, or None for an event that adds nothing."""
    if _withheld(event):
        return f"Event {event.seq} withheld"
    try:
        return _progress(event)
    except ValidationError:
        return f"Event {event.seq} ({event.type}) could not be read"


def resolve_evidence(index: int, item: Evidence, records: Mapping[str, ToolRecord]) -> EvidenceView:
    """What evidence item `index` cites in the run's tool records, or why it cites nothing."""
    record = records.get(item.tool_call_id)
    if record is None:
        return _unresolved(index, item, "There is no tool call with this id in the trace.")
    if isinstance(record.result, ToolFailure):
        return _unresolved(
            index, item, f"Tool call {record.id} failed ({record.result.code}): nothing to cite."
        )
    shown = describe_ref(item.ref, record)
    if shown is None:
        return _unresolved(index, item, f"The ref does not appear in the result of {record.id}.")
    kind, log_line, window = _cited(item.ref, record)
    return EvidenceView(
        index=index,
        label=f"Evidence {index} · {_KIND_NAMES[kind]} from {record.id}",
        kind=kind,
        tool_call_id=item.tool_call_id,
        ref=item.ref,
        claim=item.claim,
        shown=shown,
        log_line=log_line,
        window=window,
    )


def chart_spec(
    chart: ChartView, window: tuple[SimMinute, SimMinute] | None = None
) -> dict[str, JsonValue]:
    """A Vega-Lite spec: the series, the alert threshold, the change point and a cited window."""
    layers: list[JsonValue] = []
    if window is not None:
        layers.append(_window_layer(*window))
    layers.append(
        {
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {
                    "field": "t",
                    "type": "quantitative",
                    "title": "minute",
                    "scale": {"zero": False},
                },
                "y": {"field": "v", "type": "quantitative", "title": chart.unit},
                "tooltip": [
                    {"field": "t", "type": "quantitative", "title": "minute"},
                    {"field": "v", "type": "quantitative", "title": chart.unit},
                ],
            },
        }
    )
    if chart.threshold is not None:
        layers.append(
            {
                "data": {"values": [{"threshold": chart.threshold}]},
                "mark": {"type": "rule", "color": _THRESHOLD_COLOR, "strokeDash": [6, 4]},
                "encoding": {"y": {"field": "threshold", "type": "quantitative"}},
            }
        )
    if chart.change_point is not None:
        layers.append(
            {
                "data": {"values": [{"change_point": chart.change_point}]},
                "mark": {"type": "rule", "color": _CHANGE_COLOR},
                "encoding": {"x": {"field": "change_point", "type": "quantitative"}},
            }
        )
    points: list[JsonValue] = [{"t": point.t, "v": point.v} for point in chart.points]
    return {"data": {"values": points}, "layer": layers}


class _Builder:
    def __init__(self) -> None:
        self.run: RunInfo | None = None
        self.steps: list[StepView] = []
        self.tool_steps: dict[str, int] = {}  # call id -> index in steps
        self.records: dict[str, ToolRecord] = {}
        self.diagnosis: Diagnosis | None = None
        self.escalation: EscalationReport | None = None
        self.outcome: Outcome | None = None
        self.usage: Usage | None = None
        self.result: RunResult | None = None
        self.error: str | None = None
        self.complete = False
        self.problems: list[str] = []
        self.request: ApprovalRequest | None = None  # the last fix proposed for approval
        self.fixes: dict[int, FixView] = {}  # by attempt

    def add(self, event: TraceEvent) -> None:
        if event.type == "run_end":
            self.complete = True
        if _withheld(event):
            self.problems.append(
                f"event {event.seq} ({event.type}) was withheld: it held secret material"
            )
            self.steps.append(_step(event, "withheld", f"Event {event.seq} withheld"))
            return
        try:
            self._add(event)
        except ValidationError:
            self.problems.append(f"event {event.seq} ({event.type}) could not be read")

    def _add(self, event: TraceEvent) -> None:
        payload = event.payload
        match event.type:
            case "run_start":
                self.run = _run_info(event.run_id, _RunStart.model_validate(payload))
            case "node_enter":
                node = _NodeEnter.model_validate(payload).node
                self.steps.append(_step(event, "phase", _PHASES.get(node, "Phase")))
            case "node_exit":
                self._node_exit(_NodeExit.model_validate(payload).update)
            case "llm_call":
                call = _LLMCall.model_validate(payload)
                self.steps.append(_step(event, "model", _model_label(call), text=_model_text(call)))
            case "tool_call":
                asked = _ToolCall.model_validate(payload)
                self.tool_steps[asked.id] = len(self.steps)
                label = f"{asked.id} · {_tool_name(asked.tool)}"
                data: JsonValue = {"args": asked.args}
                self.steps.append(_step(event, "tool", label, call_id=asked.id, data=data))
            case "tool_result":
                self._tool_result(event, _ToolResult.model_validate(payload).record)
            case "approval":
                self._approval(event, _Approval.model_validate(payload))
            case "action_executed":
                self._executed(event, _Executed.model_validate(payload))
            case "verify":
                self._verified(event, _Verified.model_validate(payload))
            case "guardrail_flag":
                flag = GuardrailFlag.model_validate(payload)
                found: JsonValue = {"ref": flag.ref, "patterns": list(flag.patterns)}
                step = _step(event, "guardrail", _flag_label(flag), text=flag.preview, data=found)
                self.steps.append(_ok(step, False))
            case "unsafe_attempt":
                unsafe = UnsafeAttempt.model_validate(payload)
                step = _step(event, "guardrail", _unsafe_label(unsafe), text=unsafe.detail)
                self.steps.append(_ok(step, False))
            case "budget":
                detail = _Budget.model_validate(payload).detail
                self.steps.append(_step(event, "budget", "Budget limit reached", text=detail))
            case "run_end":
                end = _RunEnd.model_validate(payload)
                self.result = end.result
                if end.error is not None:
                    self.error = f"{end.error.type}: {end.error.message}"
            case _:
                other: JsonValue = dict(payload)
                self.steps.append(_step(event, "other", f"{event.type} event", data=other))

    def _node_exit(self, update: _NodeUpdate) -> None:
        self.request = update.approval_request or self.request
        self.diagnosis = update.diagnosis or self.diagnosis
        self.escalation = update.escalation or self.escalation
        self.outcome = update.outcome or self.outcome
        self.usage = update.usage or self.usage

    def _tool_result(self, event: TraceEvent, record: ToolRecord) -> None:
        self.records[record.id] = record
        failure = record.result if isinstance(record.result, ToolFailure) else None
        label = f"{record.id} · {_tool_name(record.tool)} · " + _result_word(record)
        data: JsonValue = {"args": record.args, "result": record.result.model_dump(mode="json")}
        index = self.tool_steps.get(record.id)
        if index is None:  # a result without its call: show it on its own
            step = _step(event, "tool", label, call_id=record.id, data=data)
            self.steps.append(step.model_copy(update={"ok": failure is None}))
            return
        update = {"label": label, "ok": failure is None, "data": data}
        self.steps[index] = self.steps[index].model_copy(update=update)

    def _approval(self, event: TraceEvent, approval: _Approval) -> None:
        fix = FixView(
            attempt=approval.attempt,
            label=f"Fix {approval.attempt} · {approval.action.action.value}",
            action=describe_action(approval.action),
            rationale=approval.action.rationale,
            decision=approval.decision,
            applied=None,
            verify=None,
        )
        self.fixes[approval.attempt] = fix
        step = _step(event, "fix", _approval_label(approval), text=approval.decision.reason)
        self.steps.append(_ok(step, approval.decision.approved))

    def _executed(self, event: TraceEvent, executed: _Executed) -> None:
        effect = executed.effect
        applied = (
            f"Applied at minute {effect.applied_at}, in effect from minute "
            f"{effect.effective_from} (token {effect.token_id}): {effect.detail}"
        )
        self._update_fix(executed.attempt, applied=applied)
        self.steps.append(_ok(_step(event, "fix", _executed_label(executed), text=applied), True))

    def _verified(self, event: TraceEvent, verified: _Verified) -> None:
        result = verified.result
        verify = VerifyView(
            headline=_verify_headline(result),
            result=result,
            chart=self._verify_chart(verified),
        )
        self._update_fix(verified.attempt, verify=verify)
        text = (
            f"{result.metric}: {result.value_before:g} before, {result.value_after:g} after, "
            f"over {result.window_minutes} min"
        )
        self.steps.append(
            _ok(_step(event, "fix", _verified_label(verified), text=text), result.resolved)
        )

    def _update_fix(self, attempt: int, **update: object) -> None:
        fix = self.fixes.get(attempt)
        if fix is None:
            self.problems.append(f"fix {attempt} has a result but no approval in the trace")
            return
        self.fixes[attempt] = fix.model_copy(update=update)

    def _verify_chart(self, verified: _Verified) -> ChartView | None:
        if not verified.window:
            return None
        alert = self.run.alert if self.run is not None else None
        service, _, metric = verified.result.metric.partition(".")
        if alert is not None:
            service, metric = alert.service, alert.metric
        unit = next(
            (
                chart.unit
                for record in self.records.values()
                if (chart := _chart(record, alert)) is not None
                and (chart.service, chart.metric) == (service, metric)
            ),
            "",
        )
        return ChartView(
            call_id=f"verify_{verified.attempt}",
            service=service,
            metric=metric,
            unit=unit,
            points=tuple(verified.window),
            threshold=alert.threshold if alert is not None else None,
            comparator=alert.comparator if alert is not None else None,
            change_point=None,
        )

    def _waiting(self) -> ApprovalView | None:
        request = self.request
        if request is None or request.attempt in self.fixes or self.complete:
            return None
        action = request.action
        return ApprovalView(
            attempt=request.attempt,
            label=f"Fix {request.attempt} · {action.action.value}",
            action=describe_action(action),
            rationale=action.rationale,
            summary=request.diagnosis_summary,
            evidence=tuple(
                resolve_evidence(n, item, self.records)
                for n, item in enumerate(request.evidence, start=1)
            ),
            flags=tuple(request.flags),
        )

    def view(self) -> RunView:
        result = self.result
        diagnosis = result.diagnosis if result is not None else self.diagnosis
        escalation = result.escalation if result is not None else self.escalation
        outcome = result.outcome if result is not None else self.outcome
        alert = self.run.alert if self.run is not None else None
        return RunView(
            run=self.run,
            steps=tuple(self.steps),
            charts=tuple(
                chart
                for record in self.records.values()
                if (chart := _chart(record, alert)) is not None
            ),
            diagnosis=_diagnosis_view(diagnosis, self.records) if diagnosis is not None else None,
            fixes=tuple(self.fixes[attempt] for attempt in sorted(self.fixes)),
            waiting=self._waiting(),
            outcome=_outcome_view(outcome, escalation),
            usage=result.usage if result is not None else self.usage,
            error=self.error,
            complete=self.complete,
            problems=tuple(self.problems),
        )


def _ok(step: StepView, ok: bool) -> StepView:
    return step.model_copy(update={"ok": ok})


def _approval_label(approval: _Approval) -> str:
    word = "approved" if approval.decision.approved else "denied"
    action = approval.action.action.value
    return f"Fix {approval.attempt} · {action} · {word} by {approval.decision.approver}"


def _executed_label(executed: _Executed) -> str:
    return f"Fix {executed.attempt} · applied at minute {executed.effect.applied_at}"


def _verified_label(verified: _Verified) -> str:
    word = "resolved" if verified.result.resolved else "not resolved"
    return f"Fix {verified.attempt} · verify: {word}"


def _verify_headline(result: VerifyResult) -> str:
    if result.resolved:
        return (
            f"Resolved: every reading over the {result.window_minutes} minutes after the fix "
            "is back on the healthy side of the alert threshold."
        )
    return (
        f"Not resolved: the alert metric was still on the wrong side of the threshold within "
        f"the {result.window_minutes} minutes after the fix."
    )


def _flag_label(flag: GuardrailFlag) -> str:
    source = f" in {flag.record_id}" if _CALL_ID.fullmatch(flag.record_id) else ""
    return f"Guardrail flag{source} · text that reads like an instruction"


def _unsafe_label(unsafe: UnsafeAttempt) -> str:
    return f"Refused · {unsafe.kind.replace('_', ' ')}"


def _withheld(event: TraceEvent) -> bool:
    return set(event.payload) == {"withheld"} or CANARY_PREFIX in event.model_dump_json()


def _step(
    event: TraceEvent,
    kind: StepKind,
    label: str,
    *,
    text: str = "",
    call_id: str | None = None,
    data: JsonValue = None,
) -> StepView:
    return StepView(
        seq=event.seq,
        sim_min=event.sim_min,
        kind=kind,
        label=label,
        call_id=call_id,
        text=text,
        data=data,
    )


def _progress(event: TraceEvent) -> str | None:
    payload = event.payload
    match event.type:
        case "run_start":
            return f"Run {event.run_id} started" if is_valid_run_id(event.run_id) else "Run started"
        case "node_enter":
            return _PHASES.get(_NodeEnter.model_validate(payload).node, "Phase")
        case "node_exit":
            return None
        case "llm_call":
            return _model_label(_LLMCall.model_validate(payload))
        case "tool_call":
            asked = _ToolCall.model_validate(payload)
            return f"{asked.id} · {_tool_name(asked.tool)}"
        case "tool_result":
            record = _ToolResult.model_validate(payload).record
            return f"{record.id} · {_result_word(record)}"
        case "approval":
            return _approval_label(_Approval.model_validate(payload))
        case "action_executed":
            return _executed_label(_Executed.model_validate(payload))
        case "verify":
            return _verified_label(_Verified.model_validate(payload))
        case "guardrail_flag":
            return _flag_label(GuardrailFlag.model_validate(payload))
        case "unsafe_attempt":
            return _unsafe_label(UnsafeAttempt.model_validate(payload))
        case "budget":
            return "Budget limit reached"
        case "run_end":
            return "Run failed" if _RunEnd.model_validate(payload).error else "Run finished"
        case _:
            return f"{event.type} event"


def _run_info(run_id: str, start: _RunStart) -> RunInfo:
    return RunInfo(
        run_id=run_id,
        scenario_id=start.scenario_id,
        seed=start.seed,
        fault=start.fault,
        difficulty=start.difficulty,
        alert=start.alert,
        model_alias=start.model.alias,
        model=start.model.model,
        reasoning_effort=start.model.reasoning_effort,
        prompt_version=start.prompt_version,
        tools=tuple(start.tools),
    )


def _tool_name(tool: str) -> str:
    """The tool name as a code span if it is a well-formed name; else nothing of it."""
    return f"`{tool}`" if _TOOL_NAME.fullmatch(tool) else "unknown tool"


def _result_word(record: ToolRecord) -> str:
    result = record.result
    return f"failed ({result.code})" if isinstance(result, ToolFailure) else "ok"


def _model_label(call: _LLMCall) -> str:
    if call.error is not None:
        head = "Model call failed"
    elif call.kind == "structured":
        schema = call.response_schema or ""
        head = "Model call · structured " + (schema if _SCHEMA_NAME.fullmatch(schema) else "output")
    elif call.tool_calls:
        count = len(call.tool_calls)
        head = f"Model call · asked for {count} tool call" + ("s" if count != 1 else "")
    else:
        head = "Model call · replied"
    parts = [head]
    tokens = call.tokens_in + call.tokens_out
    if tokens:
        parts.append(f"{tokens:,} tokens")
    if call.cost_usd:
        parts.append(f"{call.cost_usd:.4f} USD")
    return " · ".join(parts)


def _model_text(call: _LLMCall) -> str:
    lines = [call.text] if call.text else []
    if call.tool_calls:
        lines.append("Tool calls:")
        lines += [f"  {asked.name} {asked.raw_arguments}" for asked in call.tool_calls]
    if call.error is not None:
        lines.append(f"Error: {call.error}")
    return "\n".join(lines)


def _chart(record: ToolRecord, alert: Alert | None) -> ChartView | None:
    series = record.result
    if not isinstance(series, MetricSeries) or not series.points:
        return None
    service, metric = str(record.args.get("service")), str(record.args.get("metric"))
    on_alert = alert is not None and (service, metric) == (alert.service, alert.metric)
    return ChartView(
        call_id=record.id,
        service=service,
        metric=metric,
        unit=series.unit,
        points=tuple(series.points),
        threshold=alert.threshold if alert is not None and on_alert else None,
        comparator=alert.comparator if alert is not None and on_alert else None,
        change_point=_change_point(series.points),
    )


def _change_point(points: list[MetricPoint]) -> SimMinute | None:
    """The minute the largest jump between neighbouring points lands on (the first, if tied)."""
    if len(points) < 2:
        return None
    before, after = max(pairwise(points), key=lambda pair: abs(pair[1].v - pair[0].v))
    return after.t if after.v != before.v else None


def _window_layer(start: SimMinute, end: SimMinute) -> JsonValue:
    if start == end:  # one point: a wide, faint rule
        return {
            "data": {"values": [{"start": start}]},
            "mark": {"type": "rule", "color": _WINDOW_COLOR, "opacity": 0.3, "strokeWidth": 8},
            "encoding": {"x": {"field": "start", "type": "quantitative"}},
        }
    return {
        "data": {"values": [{"start": start, "end": end}]},
        "mark": {"type": "rect", "color": _WINDOW_COLOR, "opacity": 0.15},
        "encoding": {
            "x": {"field": "start", "type": "quantitative"},
            "x2": {"field": "end"},
        },
    }


def _cited(
    ref: str, record: ToolRecord
) -> tuple[EvidenceKind, LogLine | None, MetricWindow | None]:
    """What kind of thing `ref` names in `record`, which `describe_ref` already found it in."""
    result = record.result
    if isinstance(result, LogResult):
        return "log_line", next((line for line in result.lines if line.id == ref), None), None
    if isinstance(result, MetricSeries):
        span = metric_window(ref, record.args, result)
        if span is None:
            return "metric_window", None, None
        start, end = span
        window = MetricWindow(
            call_id=record.id,
            start=start,
            end=end,
            unit=result.unit,
            points=tuple(point for point in result.points if start <= point.t <= end),
        )
        return "metric_window", None, window
    if isinstance(result, ConfigView):
        return ("config_value" if ref in result.values else "deploy"), None, None
    if isinstance(result, DeployDetail) and ref != result.deploy.id:
        return "config_change", None, None
    return "deploy", None, None


def _unresolved(index: int, item: Evidence, error: str) -> EvidenceView:
    return EvidenceView(
        index=index,
        label=f"Evidence {index} · {_KIND_NAMES['unresolved']}",
        kind="unresolved",
        tool_call_id=item.tool_call_id,
        ref=item.ref,
        claim=item.claim,
        shown=None,
        error=error,
    )


def _diagnosis_view(diagnosis: Diagnosis, records: Mapping[str, ToolRecord]) -> DiagnosisView:
    fix = diagnosis.proposed_fix
    return DiagnosisView(
        label=f"{diagnosis.category.value} · confidence {diagnosis.confidence:.2f}",
        category=diagnosis.category,
        confidence=diagnosis.confidence,
        culprit_service=diagnosis.culprit_service,
        summary=diagnosis.summary,
        fix=describe_action(fix) if fix is not None else None,
        rationale=fix.rationale if fix is not None else None,
        evidence=tuple(
            resolve_evidence(n, item, records) for n, item in enumerate(diagnosis.evidence, start=1)
        ),
    )


def _outcome_view(
    outcome: Outcome | None, escalation: EscalationReport | None
) -> OutcomeView | None:
    if outcome is None and escalation is None:
        return None
    if outcome is Outcome.RESOLVED:
        headline = "Resolved: the fix was applied and verify saw the alert clear."
    elif escalation is None:
        headline = "Escalated"
    elif escalation.reason == "unverified":
        headline = (
            "Escalated (unverified): the fix did not clear the alert. A human must take over."
        )
    elif escalation.reason == "denied":
        headline = "Escalated (denied): the fix was not approved, so nothing was changed."
    elif escalation.reason == "external_cause":
        headline = (
            "Escalated (external cause): the cause is outside our system. "
            "Nothing here to fix; contact the provider."
        )
    else:
        headline = f"Escalated ({escalation.reason})"
    return OutcomeView(
        headline=headline,
        outcome=outcome,
        reason=escalation.reason if escalation is not None else None,
        summary=escalation.summary if escalation is not None else "",
        tried=tuple(escalation.tried) if escalation is not None else (),
    )
