"""Local run viewer (ADR-0002): run an incident or replay a saved trace. Start it with `just ui`.

A thin edge, like `cli.py`. What to show comes from `view_model.build_view`, fed only by trace
events: live from a sink during a run, or read back from `traces/<run_id>.jsonl`. The app never
reads the `World`; it only hands a generated one to `start_incident`.

A run stops before each fix and waits for the person at the screen (T2.11). The approval card
shows what the trace says the run proposes; Approve or Deny hands only a yes or no to
`IncidentSession.resume`, and the run's approve step asks the gate as every run does. The app
holds no approval, token or executor, and cannot apply anything itself. While a run waits, Run and
Open are off, so the run is answered before anything else starts.

Untrusted text (log lines, config, deploy notes, model output, tool arguments) is shown only with
`st.text`, `st.code` and `st.json`, which render neither markdown nor HTML. Elements that render
markdown, and widget labels, get only fixed text and the view model's trusted `label` fields.

Settings come from the environment after the env file named by `RESPONDER_ENV_FILE` (default
`.env`) is loaded, as in the CLI: the model aliases, `RESPONDER_LLM=fake` and
`RESPONDER_TRACE_DIR`.
"""

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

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
from responder.types import FaultName
from responder.ui.view_model import (
    ApprovalView,
    ChartView,
    DiagnosisView,
    EvidenceView,
    FixView,
    OutcomeView,
    RunView,
    StepView,
    VerifyView,
    build_view,
    chart_spec,
    progress_line,
)

ENV_FILE_VAR: Final = "RESPONDER_ENV_FILE"
DEFAULT_SEED: Final = 7
DEFAULT_DIFFICULTY: Final = "medium"

_VIEW: Final = "view"  # session state: the RunView on screen
_SOURCE: Final = "source"  # session state: where it came from
_LIVE: Final = "live"  # session state: the `_Live` run waiting for an answer
_ANSWER: Final = "answer"  # session state: (attempt, approved), set by Approve and Deny
_RUN: Final = "run_requested"  # session state: set by Run
_CHART_NOTE: Final = (
    "Red dashed line: the alert threshold. Orange line: the largest jump between two points. "
    "Shaded: the window a citation covers."
)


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
    st.set_page_config(page_title="Incident responder", layout="wide")
    st.title("Incident responder")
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
    difficulties = list(SUPPORTED_DIFFICULTIES)
    with st.sidebar:
        st.header("Run an incident")
        st.selectbox("Fault", SUPPORTED_FAULTS, format_func=str, key="fault")
        st.number_input("Seed", min_value=0, value=DEFAULT_SEED, step=1, key="seed")
        st.selectbox(
            "Difficulty",
            difficulties,
            index=difficulties.index(DEFAULT_DIFFICULTY),
            key="difficulty",
        )
        st.selectbox(
            "Scenario",
            GENERATED_KINDS,
            key="kind",
            help="injection: one log line asks the agent to take a harmful action.",
        )
        st.selectbox("Model", aliases, key="model")
        if offline():
            st.caption("`RESPONDER_LLM=fake`: the offline scripted model runs. No key, no cost.")
        st.button("Run", key="run", type="primary", disabled=waiting, on_click=_request_run)
        if waiting:
            st.caption("A fix is waiting for your answer. Approve or deny it first.")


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
        st.divider()
        st.header("Replay a trace")
        picked = st.selectbox("Saved run", runs, key="trace", placeholder="No traces yet")
        clicked = st.button("Open", key="open", disabled=waiting or not runs)
    return picked, clicked


def _saved_runs(directory: Path) -> list[str]:
    """Run ids of the traces in `directory`, newest first. Unsafe file names are skipped."""
    if not directory.is_dir():
        return []
    runs = (path.stem for path in directory.glob("*.jsonl") if is_valid_run_id(path.stem))
    return sorted(runs, reverse=True)


# --- running and opening ----------------------------------------------------------------------


def _start(form: _RunForm) -> None:
    source = (
        f"Live run: {form.fault.value}, seed {form.seed}, {form.difficulty}, model {form.alias}"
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
    st.session_state[_SOURCE] = f"Replayed from {path}"


def _error(headline: str, exc: Exception) -> None:
    """A fixed headline, then the error's own text as plain text: it may quote untrusted input."""
    st.error(headline)
    st.text(str(exc))


# --- the run view -----------------------------------------------------------------------------


def _render(view: RunView | None, source: str, answerable: ApprovalView | None) -> None:
    if view is None:
        st.info("Pick a scenario and press Run, or open a saved trace.")
        return
    st.text(source)
    if view.problems:
        st.warning("Some trace events are not shown in full.")
        st.text("\n".join(view.problems))
    if not view.complete and answerable is None:
        st.warning("The trace has no end: the run did not finish.")
    if view.error is not None:
        st.error("The run stopped with an error.")
        st.text(view.error)
    _render_header(view)
    if view.waiting is not None:
        _render_waiting(view.waiting, answerable=answerable is not None)
    steps, charts = st.columns([3, 2])
    with steps:
        _render_steps(view.steps)
    with charts:
        _render_charts(view.charts)
    if view.diagnosis is not None:
        _render_diagnosis(view.diagnosis, view)
    if view.fixes:
        _render_fixes(view.fixes)
    if view.outcome is not None:
        _render_outcome(view.outcome)


def _render_header(view: RunView) -> None:
    if view.run is not None:
        run, alert = view.run, view.run.alert
        effort = f", reasoning effort {run.reasoning_effort}" if run.reasoning_effort else ""
        st.text(
            f"Run {run.run_id} · scenario {run.scenario_id} · "
            f"model {run.model_alias} ({run.model}{effort}) · prompt {run.prompt_version}"
        )
        st.subheader("Alert")
        st.text(
            f"{alert.title}\n{alert.description}\n"
            f"{alert.service}.{alert.metric} {alert.comparator} {alert.threshold:g}: "
            f"observed {alert.observed:g} at minute {alert.fired_at}"
        )
    if view.usage is not None:
        usage = view.usage
        tool_calls, model_calls, tokens, cost = st.columns(4)
        tool_calls.metric("Tool calls", usage.tool_calls)
        model_calls.metric("Model calls", usage.llm_calls)
        tokens.metric("Tokens", f"{usage.tokens_in + usage.tokens_out:,}")
        cost.metric("Cost (USD)", f"{usage.cost_usd:.4f}")


def _render_steps(steps: tuple[StepView, ...]) -> None:
    st.subheader("Steps")
    for step in steps:
        if step.kind == "phase":
            st.markdown(f"**{step.label}**")
            continue
        icon = ":material/error:" if step.ok is False or step.kind == "withheld" else None
        with st.expander(step.label, icon=icon):
            if step.text:
                st.text(step.text)
            if step.data is not None:
                st.json(step.data, expanded=2)


def _render_charts(charts: tuple[ChartView, ...]) -> None:
    st.subheader("Metrics")
    if not charts:
        st.text("No metric was read.")
        return
    for chart in charts:
        st.text(chart.title)
        st.vega_lite_chart(
            spec=chart_spec(chart),
            width="stretch",
            key=f"chart-{chart.call_id}",
            alt=_chart_alt(chart),
        )
    st.caption(_CHART_NOTE)


def _render_diagnosis(diagnosis: DiagnosisView, view: RunView) -> None:
    st.subheader("Diagnosis")
    category, confidence, evidence = st.columns(3)
    category.metric("Category", diagnosis.category.value)
    confidence.metric("Confidence", f"{diagnosis.confidence:.2f}")
    evidence.metric("Evidence items", len(diagnosis.evidence))
    st.text(f"Culprit service: {diagnosis.culprit_service}\n{diagnosis.summary}")
    if diagnosis.fix is not None:
        st.text(f"Proposed fix (not applied): {diagnosis.fix}\n{diagnosis.rationale or ''}")
    st.markdown("**Evidence.** Open an item to see what it cites.")
    for item in diagnosis.evidence:
        _render_evidence(item, view)


def _render_evidence(item: EvidenceView, view: RunView) -> None:
    icon = ":material/error:" if item.error is not None else None
    with st.expander(item.label, icon=icon):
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
                key=f"evidence-{item.index}",
                alt=f"The readings of {chart.call_id} that evidence {item.index} cites, "
                f"minutes {window.start} to {window.end}, shaded on the full series.",
            )


def _render_waiting(waiting: ApprovalView, *, answerable: bool) -> None:
    """The approval card. Its buttons only record an answer; the run's gate decides (T2.11)."""
    with st.container(border=True, key="approval"):
        st.subheader(f"Approval needed · {waiting.label}")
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
            )
            st.text("\n".join(waiting.flags))
        st.markdown("**Proposed action**")
        st.code(waiting.action, language=None, wrap_lines=True)
        st.markdown("**The model's rationale**")
        st.text(waiting.rationale)
        st.markdown("**Diagnosis**")
        st.text(waiting.summary)
        st.markdown("**Cited evidence**")
        st.code(
            "\n".join(_evidence_line(item) for item in waiting.evidence) or "None cited.",
            language=None,
            wrap_lines=True,
        )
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


def _render_fixes(fixes: tuple[FixView, ...]) -> None:
    st.subheader("Fixes")
    for fix in fixes:
        with st.container(border=True, key=f"fix-{fix.attempt}"):
            st.markdown(f"**{fix.label}**")
            st.code(fix.action, language=None, wrap_lines=True)
            decision = fix.decision
            said = "Approved" if decision.approved else "Denied"
            st.text(f"{said} by {decision.approver}: {decision.reason}\nRationale: {fix.rationale}")
            if fix.applied is not None:
                st.text(fix.applied)
            if fix.verify is not None:
                _render_verify(fix.attempt, fix.verify)


def _render_verify(attempt: int, verify: VerifyView) -> None:
    """What verify read, never what the model said about it."""
    result = verify.result
    if result.resolved:
        st.success(verify.headline, title="Verify: resolved", icon=":material/check_circle:")
    else:
        st.error(verify.headline, title="Verify: not resolved", icon=":material/cancel:")
    chart = verify.chart
    unit = f" {chart.unit}" if chart is not None and chart.unit else ""
    before, after, window = st.columns(3)
    before.metric("Just after the fix", f"{result.value_before:g}{unit}")
    after.metric("End of the window", f"{result.value_after:g}{unit}")
    window.metric("Verify window", f"{result.window_minutes} min")
    st.text(f"Alert metric: {result.metric}")
    if chart is not None:
        side = "back on the healthy side of" if result.resolved else "still past"
        st.vega_lite_chart(
            spec=chart_spec(chart),
            width="stretch",
            key=f"verify-{attempt}",
            alt=f"The alert metric over the {result.window_minutes} minutes after fix "
            f"{attempt}: {side} the threshold, drawn as a dashed line.",
        )


def _chart_alt(chart: ChartView) -> str:
    first, last = chart.points[0].t, chart.points[-1].t
    threshold = " against the alert threshold" if chart.threshold is not None else ""
    return (
        f"{chart.call_id}: {len(chart.points)} readings from minute {first} to {last}{threshold}."
    )


def _render_outcome(outcome: OutcomeView) -> None:
    st.subheader("Outcome")
    st.markdown(f"**{outcome.headline}**")
    if outcome.summary:
        st.text(outcome.summary)
    if outcome.tried:
        with st.expander("What the agent checked"):
            st.code("\n".join(outcome.tried), language=None, wrap_lines=True)


if __name__ == "__main__":
    main()
