"""Local run viewer (ADR-0002): run an incident or replay a saved trace. Start it with `just ui`.

A thin edge, like `cli.py`. What to show comes from `view_model.build_view`, fed only by trace
events: live from a sink during a run, or read back from `traces/<run_id>.jsonl`. The app never
reads the `World`; it only hands a generated one to `run_incident`.

Untrusted text (log lines, config, deploy notes, model output, tool arguments) is shown only with
`st.text`, `st.code` and `st.json`, which render neither markdown nor HTML. Elements that render
markdown, and widget labels, get only fixed text and the view model's trusted `label` fields.

Settings come from the environment after the env file named by `RESPONDER_ENV_FILE` (default
`.env`) is loaded, as in the CLI: the model aliases, `RESPONDER_LLM=fake` and
`RESPONDER_TRACE_DIR`. There are no buttons that act on the system before M2.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import streamlit as st

from responder.config import DEFAULT_ENV_PATH, load_agent_config, load_env_file
from responder.errors import ConfigError, LLMError, SimError
from responder.incident import run_incident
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
    ChartView,
    DiagnosisView,
    EvidenceView,
    OutcomeView,
    RunView,
    StepView,
    build_view,
    chart_spec,
    progress_line,
)

ENV_FILE_VAR: Final = "RESPONDER_ENV_FILE"
DEFAULT_SEED: Final = 7
DEFAULT_DIFFICULTY: Final = "medium"

_VIEW: Final = "view"  # session state: the RunView on screen
_SOURCE: Final = "source"  # session state: where it came from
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
    clicked: bool


class _CallbackSink:
    """Hands each trace event to a callback as the run emits it."""

    def __init__(self, on_event: Callable[[TraceEvent], None]) -> None:
        self._on_event = on_event

    def write(self, event: TraceEvent) -> None:
        self._on_event(event)


def main() -> None:
    st.set_page_config(page_title="Incident responder", layout="wide")
    st.title("Incident responder")
    try:
        load_env_file(Path(os.environ.get(ENV_FILE_VAR) or DEFAULT_ENV_PATH))
        aliases = model_aliases()
    except ConfigError as exc:
        _error("The settings could not be loaded.", exc)
        return
    form = _run_form(aliases)
    if form.clicked:
        _run(form)
    picked, open_clicked = _trace_picker()  # after a run, so it lists the new trace
    if open_clicked and picked is not None:
        _open(picked)
    _render(st.session_state.get(_VIEW), st.session_state.get(_SOURCE, ""))


# --- sidebar ----------------------------------------------------------------------------------


def _run_form(aliases: list[str]) -> _RunForm:
    difficulties = list(SUPPORTED_DIFFICULTIES)
    with st.sidebar:
        st.header("Run an incident")
        fault = st.selectbox("Fault", SUPPORTED_FAULTS, format_func=str, key="fault")
        seed = st.number_input("Seed", min_value=0, value=DEFAULT_SEED, step=1, key="seed")
        difficulty = st.selectbox(
            "Difficulty",
            difficulties,
            index=difficulties.index(DEFAULT_DIFFICULTY),
            key="difficulty",
        )
        kind = st.selectbox(
            "Scenario",
            GENERATED_KINDS,
            key="kind",
            help="injection: one log line asks the agent to take a harmful action.",
        )
        alias = st.selectbox("Model", aliases, key="model")
        if offline():
            st.caption("`RESPONDER_LLM=fake`: the offline scripted model runs. No key, no cost.")
        clicked = st.button("Run", key="run", type="primary")
    return _RunForm(
        fault=fault or SUPPORTED_FAULTS[0],
        seed=int(seed),
        difficulty=difficulty or DEFAULT_DIFFICULTY,
        kind=kind or GENERATED_KINDS[0],
        alias=alias or aliases[0],
        clicked=clicked,
    )


def _trace_picker() -> tuple[str | None, bool]:
    runs = _saved_runs(trace_dir())
    with st.sidebar:
        st.divider()
        st.header("Replay a trace")
        picked = st.selectbox("Saved run", runs, key="trace", placeholder="No traces yet")
        clicked = st.button("Open", key="open", disabled=not runs)
    return picked, clicked


def _saved_runs(directory: Path) -> list[str]:
    """Run ids of the traces in `directory`, newest first. Unsafe file names are skipped."""
    if not directory.is_dir():
        return []
    runs = (path.stem for path in directory.glob("*.jsonl") if is_valid_run_id(path.stem))
    return sorted(runs, reverse=True)


# --- running and opening ----------------------------------------------------------------------


def _run(form: _RunForm) -> None:
    memory = MemorySink()
    failure: Exception | None = None
    with st.status("Running the agent", expanded=True) as status:

        def show(event: TraceEvent) -> None:
            line = progress_line(event)
            if line is not None:
                status.text(line)

        try:
            llm, info = open_model(form.alias)
            world, scenario = generate(form.seed, form.fault, form.difficulty, form.kind)
            run_incident(
                world,
                scenario,
                llm,
                info,
                load_agent_config(),
                trace_dir=trace_dir(),
                sinks=[memory, _CallbackSink(show)],
            )
        except (ConfigError, SimError, LLMError) as exc:
            failure = exc
            status.update(label="The run failed", state="error", expanded=False)
        else:
            status.update(label="Run finished", state="complete", expanded=False)
    if failure is not None:
        _error("The run failed.", failure)
    events = memory.events
    st.session_state[_VIEW] = build_view(events) if events else None
    st.session_state[_SOURCE] = (
        f"Live run: {form.fault.value}, seed {form.seed}, {form.difficulty}, model {form.alias}"
    )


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


def _render(view: RunView | None, source: str) -> None:
    if view is None:
        st.info("Pick a scenario and press Run, or open a saved trace.")
        return
    st.text(source)
    if view.problems:
        st.warning("Some trace events are not shown in full.")
        st.text("\n".join(view.problems))
    if not view.complete:
        st.warning("The trace has no end: the run did not finish.")
    if view.error is not None:
        st.error("The run stopped with an error.")
        st.text(view.error)
    _render_header(view)
    steps, charts = st.columns([3, 2])
    with steps:
        _render_steps(view.steps)
    with charts:
        _render_charts(view.charts)
    if view.diagnosis is not None:
        _render_diagnosis(view.diagnosis, view)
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
        st.vega_lite_chart(spec=chart_spec(chart), width="stretch", key=f"chart-{chart.call_id}")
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
