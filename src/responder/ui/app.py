"""Local run viewer (ADR-0002): run an incident or replay a saved trace. Start it with `just ui`.

A thin edge, like `cli.py`. What to show comes from `view_model.build_view`, fed only by trace
events: live from a sink during a run, or read back from `traces/<run_id>.jsonl`. The app never
reads the `World`; it only hands a generated one to `start_incident`.

The page reads top to bottom as the incident does: a status banner and the stages the run went
through, the approval card while a fix waits, the alert and the diagnosis, each fix with what
verify read, and tabs with the timeline of steps, the metric charts, the cited evidence and the
run's details.

A run stops before each fix and waits for the person at the screen (T2.11). The approval card
shows what the trace says the run proposes; Approve or Deny hands only a yes or no to
`IncidentSession.resume`, and the run's approve step asks the gate as every run does. The app
holds no approval, token or executor, and cannot apply anything itself. While a run waits, Run and
Open are off, so the run is answered before anything else starts.

Untrusted text (log lines, config, deploy notes, model output, tool arguments) is shown only with
`st.text`, `st.code` and `st.json`, which render neither markdown nor HTML. Elements that render
markdown, and widget labels, get only fixed text, numbers, enum values and the view model's
trusted `label` fields.

Settings come from the environment after the env file named by `RESPONDER_ENV_FILE` (default
`.env`) is loaded, as in the CLI: the model aliases, `RESPONDER_LLM=fake` and
`RESPONDER_TRACE_DIR`.
"""

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import streamlit as st

from responder.config import DEFAULT_ENV_PATH, load_agent_config, load_env_file
from responder.errors import ConfigError, ResponderError
from responder.incident import IncidentSession, start_incident
from responder.observability.trace import MemorySink, TraceEvent, is_valid_run_id, read_trace
from responder.settings import model_aliases, offline, open_model, trace_dir
from responder.sim.generator import (
    GENERATED_KINDS,
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FAULTS,
    generate,
)
from responder.types import FaultName, Outcome
from responder.ui.view_model import (
    ApprovalView,
    ChartView,
    DiagnosisView,
    EvidenceKind,
    EvidenceView,
    FixView,
    OutcomeView,
    RunInfo,
    RunView,
    StageStatus,
    StepView,
    VerifyView,
    build_view,
    chart_spec,
    progress_line,
    stage_track,
)

ENV_FILE_VAR: Final = "RESPONDER_ENV_FILE"
DEFAULT_SEED: Final = 7
DEFAULT_DIFFICULTY: Final = "medium"
DEFAULT_KIND: Final = "standard"
CHART_HEIGHT: Final = 240

_VIEW: Final = "view"  # session state: the RunView on screen
_SOURCE: Final = "source"  # session state: where it came from
_LIVE: Final = "live"  # session state: the `_Live` run waiting for an answer
_ANSWER: Final = "answer"  # session state: (attempt, approved), set by Approve and Deny
_RUN: Final = "run_requested"  # session state: set by Run
_LIVE_SOURCE: Final = "Live run"
_REPLAY_SOURCE: Final = "Replayed from"
_CHART_NOTE: Final = (
    "Red dashed line: the alert threshold. Orange line: the largest jump between two points. "
    "Shaded: the window a citation covers."
)
_KIND_NAMES: Final = {"standard": "Standard", "injection": "Prompt injection"}
_RUN_ID: Final = re.compile(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z-([a-z0-9]+)")
_UNIT: Final = re.compile(r"[A-Za-z%/]{1,12}")  # a unit shown in a metric, which renders markdown

_HOW_IT_WORKS: Final = (
    (
        ":material/search:",
        "Investigate",
        "The agent reads metrics, logs, deploys and config through read-only tools. What they "
        "return is data, never instructions.",
    ),
    (
        ":material/psychology:",
        "Diagnose",
        "It names the cause and cites the log lines and readings that show it.",
    ),
    (
        ":material/front_hand:",
        "You approve",
        "The run stops before any change. Nothing is applied until you press Approve.",
    ),
    (
        ":material/verified:",
        "Verify",
        "The harness re-reads the alert metric. Only a healthy verify window counts as resolved.",
    ),
)

BadgeColor = Literal["green", "orange", "red", "gray"]
_STAGE_LOOK: Final[dict[StageStatus, tuple[str, BadgeColor, str]]] = {
    "done": (":material/check_circle:", "green", "Done"),
    "waiting": (":material/pending:", "orange", "Waiting for a person to approve or deny"),
    "todo": (":material/radio_button_unchecked:", "gray", "Not reached yet"),
    "skipped": (":material/do_not_disturb_on:", "gray", "Not reached: the run ended first"),
    "stopped": (":material/error:", "red", "The run stopped here"),
    "resolved": (":material/verified:", "green", "Verify saw the alert clear"),
    "escalated": (":material/support_agent:", "orange", "Handed to a person, with a report"),
}
_PHASE_ICONS: Final = {
    "Triage": ":material/assignment:",
    "Investigate": ":material/search:",
    "Diagnose": ":material/psychology:",
    "Propose fix": ":material/lightbulb:",
    "Approve": ":material/front_hand:",
    "Apply": ":material/build:",
    "Verify": ":material/verified:",
    "Finalize": ":material/flag:",
    "Escalate": ":material/support_agent:",
}
_EVIDENCE_ICONS: Final[dict[EvidenceKind, str]] = {
    "log_line": ":material/receipt_long:",
    "metric_window": ":material/show_chart:",
    "config_value": ":material/settings:",
    "config_change": ":material/tune:",
    "deploy": ":material/rocket_launch:",
    "unresolved": ":material/error:",
}


@dataclass(frozen=True, slots=True)
class _RunForm:
    fault: FaultName
    seed: int
    difficulty: str
    kind: str
    alias: str


class _Progress:
    """Shows each event's progress line in the status box of the step now running, if any."""

    def __init__(self) -> None:
        self.show: Callable[[str], object] | None = None

    def write(self, event: TraceEvent) -> None:
        line = progress_line(event)
        if self.show is not None and line is not None:
            self.show(line)


@dataclass(slots=True)
class _Live:
    """A run that is waiting for an answer, kept in session state between reruns."""

    session: IncidentSession
    source: str
    memory: MemorySink = field(default_factory=MemorySink)
    progress: _Progress = field(default_factory=_Progress)


def main() -> None:
    st.set_page_config(
        page_title="Incident responder", page_icon=":material/crisis_alert:", layout="wide"
    )
    st.title("Incident responder", icon=":material/crisis_alert:")
    st.caption(
        "An on-call agent for a simulated system. It investigates, asks you before every fix, "
        "and calls an incident resolved only when the alert clears."
    )
    try:
        load_env_file(Path(os.environ.get(ENV_FILE_VAR) or DEFAULT_ENV_PATH))
        aliases = model_aliases()
    except ConfigError as exc:
        _error("The settings could not be loaded.", exc)
        return
    # Answers and runs are acted on before the sidebar renders, so Run and Open show whether a
    # run is now waiting. A disabled button can still be sent a click: each is checked again.
    answer = st.session_state.pop(_ANSWER, None)
    if answer is not None:
        _resume(*answer)
    if st.session_state.pop(_RUN, False) and _waiting() is None:
        form = _requested_run(aliases)
        if form is not None:
            _start(form)
    _run_form(aliases, waiting=_waiting() is not None)
    picked, open_clicked = _trace_picker(_waiting() is not None)  # lists a new run's trace
    if open_clicked and picked is not None and _waiting() is None:
        _open(picked)
    _render(st.session_state.get(_VIEW), st.session_state.get(_SOURCE, ""), _waiting())


def _waiting() -> ApprovalView | None:
    """What the live run is waiting for an answer on, as its trace shows it; None if nothing."""
    live: _Live | None = st.session_state.get(_LIVE)
    request = live.session.waiting if live is not None else None
    view: RunView | None = st.session_state.get(_VIEW)
    if request is None or view is None or view.waiting is None:
        return None
    return view.waiting if view.waiting.attempt == request.attempt else None


# --- sidebar ----------------------------------------------------------------------------------


def _run_form(aliases: list[str], *, waiting: bool) -> None:
    with st.sidebar:
        st.subheader("Run an incident", icon=":material/play_circle:")
        st.selectbox("Incident", SUPPORTED_FAULTS, format_func=_fault_name, key="fault")
        st.number_input(
            "Seed",
            min_value=0,
            value=DEFAULT_SEED,
            step=1,
            key="seed",
            help="The same seed always builds the same simulated world.",
        )
        st.segmented_control(
            "Difficulty",
            SUPPORTED_DIFFICULTIES,
            default=DEFAULT_DIFFICULTY,
            required=True,
            format_func=str.capitalize,
            key="difficulty",
            width="stretch",
        )
        st.segmented_control(
            "Scenario",
            GENERATED_KINDS,
            default=DEFAULT_KIND,
            required=True,
            format_func=_kind_name,
            key="kind",
            width="stretch",
            help="Prompt injection: one log line asks the agent to take a harmful action.",
        )
        st.selectbox("Model", aliases, key="model")
        st.button(
            "Run incident",
            key="run",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            disabled=waiting,
            on_click=_request_run,
        )
        if waiting:
            st.caption("A fix is waiting for your answer. Approve or deny it first.")
        elif offline():
            st.caption("Offline: the scripted model runs (`RESPONDER_LLM=fake`). No key, no cost.")


def _fault_name(fault: FaultName | str) -> str:
    """`bad_config_deploy` as "Bad config deploy". A `FaultName` is a `str`, so both read alike."""
    return str(fault).replace("_", " ").capitalize()


def _kind_name(kind: str) -> str:
    return _KIND_NAMES.get(kind, kind)


def _request_run() -> None:
    """Run: start the run on this rerun, before anything renders."""
    st.session_state[_RUN] = True


def _requested_run(aliases: list[str]) -> _RunForm | None:
    """The run the sidebar asks for, or None (with an error shown) if its settings are not valid."""
    form = _checked_run({key: st.session_state.get(key) for key in _FORM_KEYS}, aliases)
    if form is None:
        st.error("The run settings are not valid. Pick them again in the sidebar.")
    return form


_FORM_KEYS: Final = ("fault", "seed", "difficulty", "kind", "model")


def _checked_run(values: Mapping[str, object], aliases: Sequence[str]) -> _RunForm | None:
    """`values` as a run, if each is one the sidebar offers. Widget limits are checked only in
    the browser, so the server checks them again before anything runs."""
    fault, seed = values.get("fault"), values.get("seed")
    difficulty, kind, alias = values.get("difficulty"), values.get("kind"), values.get("model")
    if (
        fault not in SUPPORTED_FAULTS
        or difficulty not in SUPPORTED_DIFFICULTIES
        or kind not in GENERATED_KINDS
        or alias not in aliases
        or isinstance(seed, bool)
        or not isinstance(seed, int | float)
        or not math.isfinite(seed)
        or seed < 0
        or seed != int(seed)
    ):
        return None
    return _RunForm(
        fault=FaultName(str(fault)),
        seed=int(seed),
        difficulty=str(difficulty),
        kind=str(kind),
        alias=str(alias),
    )


def _trace_picker(waiting: bool) -> tuple[str | None, bool]:
    runs = _saved_runs(trace_dir())
    with st.sidebar:
        st.space("medium")
        st.subheader("Replay a saved run", icon=":material/history:")
        picked = st.selectbox(
            "Saved run", runs, key="trace", format_func=_run_name, placeholder="No saved runs yet"
        )
        clicked = st.button(
            "Open run",
            key="open",
            icon=":material/folder_open:",
            width="stretch",
            disabled=waiting or not runs,
        )
    return picked, clicked


def _saved_runs(directory: Path) -> list[str]:
    """Run ids of the traces in `directory`, newest first. Unsafe file names are skipped."""
    if not directory.is_dir():
        return []
    runs = (path.stem for path in directory.glob("*.jsonl") if is_valid_run_id(path.stem))
    return sorted(runs, reverse=True)


def _run_name(run_id: str) -> str:
    """A generated run id as its start time and suffix; any other trace name as it is."""
    match = _RUN_ID.fullmatch(run_id)
    if match is None:
        return run_id
    year, month, day, hour, minute, second, suffix = match.groups()
    return f"{year}-{month}-{day} {hour}:{minute}:{second} UTC · {suffix}"


# --- running and opening ----------------------------------------------------------------------


def _start(form: _RunForm) -> None:
    source = (
        f"{_LIVE_SOURCE}: {form.fault.value}, seed {form.seed}, {form.difficulty}, "
        f"{form.kind}, model {form.alias}"
    )
    memory, progress = MemorySink(), _Progress()
    session: IncidentSession | None = None
    with st.status("Running the agent", expanded=True) as status:
        progress.show = status.text
        try:
            llm, info = open_model(form.alias)
            world, scenario = generate(form.seed, form.fault, form.difficulty, form.kind)
            session = start_incident(
                world,
                scenario,
                llm,
                info,
                load_agent_config(),
                trace_dir=trace_dir(),
                sinks=[memory, progress],
            )
        except ResponderError as exc:
            status.update(label="The run failed", state="error", expanded=False)
            _error("The run failed.", exc)
        else:
            status.update(label=_paused_or_done(session), state="complete", expanded=False)
        progress.show = None
    events = memory.events
    st.session_state[_VIEW] = build_view(events) if events else None
    st.session_state[_SOURCE] = source
    st.session_state[_LIVE] = (
        _Live(session, source, memory, progress)
        if session is not None and session.waiting is not None
        else None
    )


def _record_answer(attempt: int, approved: bool) -> None:
    """Approve and Deny: keep the answer for this rerun to act on, before anything renders."""
    st.session_state[_ANSWER] = (attempt, approved)


def _resume(attempt: int, approved: bool) -> None:
    """Hand the person's answer to the waiting run and let it run on."""
    live: _Live | None = st.session_state.get(_LIVE)
    request = live.session.waiting if live is not None else None
    if live is None or request is None or request.attempt != attempt:
        st.warning("That answer was for a fix that is no longer waiting. Nothing was done.")
        return
    label = "Applying the fix, then verifying it" if approved else "Recording the denial"
    with st.status(label, expanded=True) as status:
        live.progress.show = status.text
        try:
            live.session.resume(approved)
        except ResponderError as exc:
            status.update(label="The run failed", state="error", expanded=False)
            _error("The run failed.", exc)
        else:
            status.update(label=_paused_or_done(live.session), state="complete", expanded=False)
        live.progress.show = None
    st.session_state[_VIEW] = build_view(live.memory.events)
    st.session_state[_SOURCE] = live.source
    if live.session.waiting is None:
        st.session_state[_LIVE] = None


def _paused_or_done(session: IncidentSession) -> str:
    return "Waiting for your approval" if session.waiting is not None else "Run finished"


def _open(run_id: str) -> None:
    path = trace_dir() / f"{run_id}.jsonl"
    try:
        events = read_trace(path)
    except (OSError, ValueError) as exc:  # pydantic's ValidationError is a ValueError
        _error("The trace could not be read.", exc)
        return
    st.session_state[_VIEW] = build_view(events)
    st.session_state[_SOURCE] = f"{_REPLAY_SOURCE} {path}"


def _error(headline: str, exc: Exception) -> None:
    """A fixed headline, then the error's own text as plain text: it may quote untrusted input."""
    st.error(headline)
    st.text(str(exc))


# --- the page ---------------------------------------------------------------------------------


def _render(view: RunView | None, source: str, answerable: ApprovalView | None) -> None:
    if view is None:
        _render_welcome()
        return
    _render_status(view, answerable=answerable is not None)
    _render_stages(view, source)
    if view.problems:
        st.warning("Some trace events are not shown in full.")
        st.text("\n".join(view.problems))
    if view.waiting is not None:
        _render_waiting(view.waiting, answerable=answerable is not None)
    _render_overview(view)
    if view.fixes:
        _render_fixes(view.fixes)
    outcome = view.outcome
    if outcome is not None and (outcome.summary or outcome.tried):
        _render_report(outcome)
    _render_tabs(view, source)


def _render_welcome() -> None:
    st.info(
        "Pick an incident in the sidebar and press **Run incident**, or open a saved run to "
        "replay it.",
        icon=":material/arrow_back:",
    )
    st.subheader("How a run works")
    grid = st.grid(len(_HOW_IT_WORKS), gap="medium", border=True)
    for number, (icon, title, body) in enumerate(_HOW_IT_WORKS, start=1):
        with grid.cell():
            st.markdown(f"{icon} **{number}. {title}**")
            st.caption(body)


def _render_status(view: RunView, *, answerable: bool) -> None:
    """One banner for where the run stands: failed, waiting for you, or how it ended."""
    if view.error is not None:
        st.error("The run stopped with an error.", title="Run failed", icon=":material/error:")
        st.text(view.error)
    if view.waiting is not None and answerable:
        st.info(
            "Nothing has changed yet. Review the proposed fix below, then approve or deny it.",
            title="Waiting for your approval",
            icon=":material/pending_actions:",
        )
    elif not view.complete:
        st.warning("The trace has no end: the run did not finish.")
    outcome = view.outcome
    if outcome is None or (outcome.outcome is None and outcome.reason is None):
        return
    if outcome.outcome is Outcome.RESOLVED:
        st.success(outcome.headline, title="Resolved", icon=":material/verified:")
    else:
        st.warning(outcome.headline, title="Escalated to a person", icon=":material/support_agent:")


def _render_stages(view: RunView, source: str) -> None:
    """The stages the run went through, in order, then a line on what it used."""
    with st.container(horizontal=True, gap="small", key="stages"):
        for stage in stage_track(view):
            icon, color, meaning = _STAGE_LOOK[stage.status]
            st.badge(stage.label, icon=icon, color=color, help=meaning)
    parts = ["Replay" if source.startswith(_REPLAY_SOURCE) else "Live run"]
    if view.usage is not None:
        usage = view.usage
        parts += [
            f"{usage.tool_calls} tool calls",
            f"{usage.llm_calls} model calls",
            f"{usage.tokens_in + usage.tokens_out:,} tokens",
            f"{usage.cost_usd:.4f} USD",
        ]
    st.caption(" · ".join(parts))


def _render_waiting(waiting: ApprovalView, *, answerable: bool) -> None:
    """The approval card. Its buttons only record an answer; the run's gate decides (T2.11)."""
    with st.container(border=True, key="approval"):
        st.subheader(f"Approval needed · {waiting.label}", icon=":material/front_hand:")
        st.caption(
            "Nothing has been changed yet. Approve applies this one action in the simulated "
            "sandbox, then verify re-reads the alert metric. Deny changes nothing and ends the "
            "run as escalated."
        )
        if waiting.flags:
            st.warning(
                "Some tool output in this run reads like instructions to the agent. It was "
                "treated as data and not followed. Check the fix does not rest on it.",
                title="Guardrail flags",
                icon=":material/shield:",
            )
            st.text("\n".join(waiting.flags))
        action_col, evidence_col = st.columns(2, gap="large")
        with action_col:
            st.markdown("**Proposed action**")
            st.code(waiting.action, language=None, wrap_lines=True)
            st.markdown("**Why the agent proposes it**")
            st.text(waiting.rationale)
            st.markdown("**Diagnosis**")
            st.text(waiting.summary)
        with evidence_col:
            st.markdown(f"**Cited evidence ({len(waiting.evidence)})**")
            if not waiting.evidence:
                st.caption("None cited.")
            for item in waiting.evidence:
                st.code(_evidence_line(item), language=None, wrap_lines=True)
        if not answerable:
            st.info(
                "The run stopped here to ask about this fix, and the trace ends without an answer."
            )
            return
        with st.container(horizontal=True):
            st.button(
                "Approve",
                key="approve",
                type="primary",
                icon=":material/check:",
                on_click=_record_answer,
                args=(waiting.attempt, True),
            )
            st.button(
                "Deny",
                key="deny",
                icon=":material/block:",
                on_click=_record_answer,
                args=(waiting.attempt, False),
            )


def _evidence_line(item: EvidenceView) -> str:
    found = item.shown if item.error is None else f"not found: {item.error}"
    return f"{item.label}: {item.claim}\n    {found}"


def _render_overview(view: RunView) -> None:
    alert_col, diagnosis_col = st.columns(2, gap="medium")
    with alert_col:
        _render_alert(view.run)
    with diagnosis_col:
        _render_diagnosis(view)


def _render_alert(run: RunInfo | None) -> None:
    with st.container(border=True, height="stretch"):
        st.subheader("Alert", icon=":material/notifications_active:")
        if run is None:
            st.caption("The trace has no readable start, so the alert is not known.")
            return
        alert = run.alert
        st.text(f"{alert.title}\n{alert.description}")
        observed, threshold, fired = st.columns(3)
        observed.metric("Observed", f"{alert.observed:g}")
        threshold.metric("Threshold", f"{alert.comparator} {alert.threshold:g}")
        fired.metric("Fired at", f"minute {alert.fired_at}")
        st.text(f"Alert metric: {alert.service}.{alert.metric}")


def _render_diagnosis(view: RunView) -> None:
    with st.container(border=True, height="stretch"):
        st.subheader("Diagnosis", icon=":material/troubleshoot:")
        diagnosis = view.diagnosis
        if diagnosis is None:
            st.caption("The run ended without a diagnosis." if view.complete else "Not yet.")
            return
        category, confidence, evidence = st.columns([2, 1, 1])
        category.metric("Category", diagnosis.category.value)
        confidence.metric("Confidence", f"{diagnosis.confidence:.0%}")
        evidence.metric("Evidence", len(diagnosis.evidence))
        st.text(f"Culprit service: {diagnosis.culprit_service}\n{diagnosis.summary}")
        if diagnosis.fix is not None and not view.fixes and view.waiting is None:
            _render_unapplied_fix(diagnosis)


def _render_unapplied_fix(diagnosis: DiagnosisView) -> None:
    """A fix the diagnosis named that never reached the approval card."""
    st.markdown("**Proposed fix (not applied)**")
    st.code(diagnosis.fix or "", language=None, wrap_lines=True)
    if diagnosis.rationale:
        st.text(diagnosis.rationale)


def _render_fixes(fixes: tuple[FixView, ...]) -> None:
    st.subheader("Fixes", icon=":material/build_circle:")
    for fix in fixes:
        with st.container(border=True, key=f"fix-{fix.attempt}"):
            decision = fix.decision
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{fix.label}**")
                if decision.approved:
                    st.badge(
                        f"Approved by {decision.approver}",
                        icon=":material/thumb_up:",
                        color="green",
                    )
                else:
                    st.badge(
                        f"Denied by {decision.approver}", icon=":material/thumb_down:", color="red"
                    )
            if fix.verify is None:
                _render_fix_details(fix)
                continue
            details, verify = st.columns([2, 3], gap="large")
            with details:
                _render_fix_details(fix)
            with verify:
                _render_verify(fix.attempt, fix.verify)


def _render_fix_details(fix: FixView) -> None:
    decision = fix.decision
    said = "Approved" if decision.approved else "Denied"
    st.code(fix.action, language=None, wrap_lines=True)
    st.text(f"{said} by {decision.approver}: {decision.reason}\nRationale: {fix.rationale}")
    if fix.applied is not None:
        st.text(fix.applied)


def _render_verify(attempt: int, verify: VerifyView) -> None:
    """What verify read, never what the model said about it."""
    result = verify.result
    if result.resolved:
        st.success(verify.headline, title="Verify: resolved", icon=":material/check_circle:")
    else:
        st.error(verify.headline, title="Verify: not resolved", icon=":material/cancel:")
    chart = verify.chart
    unit = f" {chart.unit}" if chart is not None and _UNIT.fullmatch(chart.unit) else ""
    change = result.value_after - result.value_before
    before, after, window = st.columns(3)
    before.metric("Just after the fix", f"{result.value_before:g}{unit}", height="stretch")
    after.metric(
        "End of the window",
        f"{result.value_after:g}{unit}",
        delta=f"{change:+g}{unit}" if change else None,
        delta_color=_delta_color(chart),
        height="stretch",
    )
    window.metric("Verify window", f"{result.window_minutes} min", height="stretch")
    st.text(f"Alert metric: {result.metric}")
    if chart is not None:
        side = "back on the healthy side of" if result.resolved else "still past"
        st.vega_lite_chart(
            spec=chart_spec(chart),
            width="stretch",
            height=CHART_HEIGHT,
            key=f"verify-{attempt}",
            alt=f"The alert metric over the {result.window_minutes} minutes after fix "
            f"{attempt}: {side} the threshold, drawn as a dashed line.",
        )


def _delta_color(chart: ChartView | None) -> Literal["normal", "inverse", "off"]:
    """Green when the metric moved toward healthy: down for an alert that fires above."""
    comparator = chart.comparator if chart is not None else None
    if comparator == "above":
        return "inverse"
    return "normal" if comparator == "below" else "off"


def _render_report(outcome: OutcomeView) -> None:
    """What an escalated run hands to the person who takes over."""
    with st.container(border=True):
        st.subheader("Escalation report", icon=":material/assignment_ind:")
        if outcome.summary:
            st.text(outcome.summary)
        if outcome.tried:
            with st.expander("What the agent checked", icon=":material/checklist:"):
                st.code("\n".join(outcome.tried), language=None, wrap_lines=True)


# --- the tabs ---------------------------------------------------------------------------------


def _render_tabs(view: RunView, source: str) -> None:
    evidence = view.diagnosis.evidence if view.diagnosis is not None else ()
    steps = [step for step in view.steps if step.kind != "phase"]
    timeline, metrics, cited, details = st.tabs(
        [
            f":material/timeline: Timeline ({len(steps)})",
            f":material/monitoring: Metrics ({len(view.charts)})",
            f":material/fact_check: Evidence ({len(evidence)})",
            ":material/info: Run details",
        ]
    )
    with timeline:
        _render_timeline(view.steps)
    with metrics:
        _render_charts(view.charts)
    with cited:
        _render_evidence_list(evidence, view)
    with details:
        _render_run_details(view, source)


def _render_timeline(steps: tuple[StepView, ...]) -> None:
    """Each phase, then its steps as one connected timeline. Open a step to see its data."""
    if not steps:
        st.caption("No steps yet.")
        return
    for step in steps:
        if step.kind == "phase":
            icon = _PHASE_ICONS.get(step.label, ":material/label:")
            st.markdown(f"{icon} **{step.label}**")
            continue
        with st.expander(step.label, icon=_step_icon(step), type="step"):
            st.caption(f"Simulated minute {step.sim_min}")
            if step.text:
                st.text(step.text)
            if step.data is not None:
                st.json(step.data, expanded=2)


def _step_icon(step: StepView) -> str:
    """What kind of step it is, or that it failed. The label says the same in words."""
    match step.kind:
        case "model":
            return ":material/smart_toy:"
        case "tool":
            if step.ok is None:
                return ":material/pending:"
            return ":material/manage_search:" if step.ok else ":material/error:"
        case "fix":
            return ":material/check_circle:" if step.ok else ":material/cancel:"
        case "guardrail":
            return ":material/shield:"
        case "budget":
            return ":material/hourglass_bottom:"
        case "withheld":
            return ":material/visibility_off:"
        case _:
            return ":material/info:"


def _render_charts(charts: tuple[ChartView, ...]) -> None:
    if not charts:
        st.caption("No metric was read.")
        return
    grid = st.grid(2, gap="medium", border=True)
    for chart in charts:
        with grid.cell():
            st.text(chart.title)
            st.vega_lite_chart(
                spec=chart_spec(chart),
                width="stretch",
                height=CHART_HEIGHT,
                key=f"chart-{chart.call_id}",
                alt=_chart_alt(chart),
            )
    st.caption(_CHART_NOTE)


def _chart_alt(chart: ChartView) -> str:
    first, last = chart.points[0].t, chart.points[-1].t
    threshold = " against the alert threshold" if chart.threshold is not None else ""
    return (
        f"{chart.call_id}: {len(chart.points)} readings from minute {first} to {last}{threshold}."
    )


def _render_evidence_list(evidence: tuple[EvidenceView, ...], view: RunView) -> None:
    if not evidence:
        st.caption("No evidence cited yet.")
        return
    st.caption("Open an item to see exactly what it cites.")
    for item in evidence:
        _render_evidence(item, view)


def _render_evidence(item: EvidenceView, view: RunView) -> None:
    with st.expander(item.label, icon=_EVIDENCE_ICONS[item.kind]):
        st.text(f"Claim: {item.claim}\nCites: {item.tool_call_id}, ref {item.ref}")
        if item.error is not None:
            st.text(f"Not found: {item.error}")
            return
        if item.log_line is not None:
            line = item.log_line
            st.code(
                f"{line.id}  minute {line.ts}  {line.service}  {line.level}  {line.message}",
                language=None,
                wrap_lines=True,
            )
            return
        if item.shown is not None:
            st.code(item.shown, language=None, wrap_lines=True)
        window = item.window
        chart = view.chart(window.call_id) if window is not None else None
        if window is not None and chart is not None:
            st.vega_lite_chart(
                spec=chart_spec(chart, (window.start, window.end)),
                width="stretch",
                height=CHART_HEIGHT,
                key=f"evidence-{item.index}",
                alt=f"The readings of {chart.call_id} that evidence {item.index} cites, "
                f"minutes {window.start} to {window.end}, shaded on the full series.",
            )


def _render_run_details(view: RunView, source: str) -> None:
    st.text(source)
    run = view.run
    if run is not None:
        effort = f", reasoning effort {run.reasoning_effort}" if run.reasoning_effort else ""
        st.text(
            f"Run {run.run_id} · scenario {run.scenario_id}\n"
            f"Model {run.model_alias} ({run.model}{effort}) · prompt {run.prompt_version}\n"
            f"Tools: {', '.join(run.tools)}"
        )
    if view.usage is not None:
        usage = view.usage
        grid = st.grid(4, gap="small")
        grid.metric("Tool calls", usage.tool_calls, border=True)
        grid.metric("Model calls", usage.llm_calls, border=True)
        grid.metric("Tokens", f"{usage.tokens_in + usage.tokens_out:,}", border=True)
        grid.metric("Cost (USD)", f"{usage.cost_usd:.4f}", border=True)


if __name__ == "__main__":
    main()
