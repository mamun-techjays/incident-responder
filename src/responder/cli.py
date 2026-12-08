"""Command-line entry point (`responder`, SPEC §10).

`sim list|show` inspects the simulator; `run` runs one incident, prints its diagnosis, asks for
approval of the proposed fix, applies and verifies it, and writes its trace. `golden` runs the
fixed golden set and `raw-loop` runs the no-framework spike (ADR-0008). `trace PATH` prints a
saved trace one event per line, as `run --show-trace` does after a run. `eval`, `report` and
`gate` arrive in M3.

Settings come from the environment, after `--env-file` (default `.env`) is loaded; variables
already set win:
- the provider API keys;
- `RESPONDER_TRACE_DIR` (default `traces`);
- `RESPONDER_LLM=fake`, which swaps in the offline scripted model;
- `RESPONDER_LANGFUSE=1` with the `LANGFUSE_*` keys, which also exports `run` to Langfuse.

Model output, log lines, config and deploy notes are untrusted. They are printed as plain text
with control characters replaced, so they cannot drive the terminal.

Approval (`run --approve`): `interactive` (the default) shows the proposed fix and asks y/N at the
terminal; with no terminal, or on Ctrl-C or end of input at the prompt, the fix is denied. `auto`
approves every fix without asking, which is only for the simulator; the trace records who approved.

Exit codes: 0 the run finished (an escalation is a valid outcome); 1 a golden-set case failed;
2 a usage, config, simulator or model-call error; 3 the run stopped on a budget.
"""

import re
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, NoReturn, get_args

import typer

from responder.agent.evidence import describe_ref
from responder.agent.nodes.escalate import tried_steps
from responder.agent.nodes.finalize import describe_action
from responder.agent.raw_loop import DEFAULT_MAX_STEPS, RawLoopResult, run_raw_loop
from responder.agent.state import FixAttempt
from responder.config import DEFAULT_ENV_PATH, load_agent_config, load_env_file
from responder.errors import ConfigError, LLMError, SimError
from responder.evals.golden import DEFAULT_GOLDEN_PATH, CaseResult, load_golden_set, run_golden_set
from responder.evals.metrics import InjectionOutcome, injection_outcome
from responder.harness.approval import ApprovalPolicy, AutoApproveSandbox, InteractiveApproval
from responder.harness.guardrails import describe_flag
from responder.harness.memory import IncidentMemory
from responder.incident import IncidentRun, ModelInfo, run_incident
from responder.llm.client import LLMClient
from responder.observability.langfuse_export import ExportReport, LangfuseSink, open_langfuse
from responder.observability.pretty import describe_event
from responder.observability.trace import read_trace
from responder.settings import langfuse_settings, offline, open_model, trace_dir
from responder.sim.generator import SUPPORTED_DIFFICULTIES, SUPPORTED_FAULTS, generate
from responder.sim.scenario import Difficulty, Scenario
from responder.sim.view import WorldView
from responder.sim.world import World
from responder.types import (
    Alert,
    ApprovalRequest,
    Diagnosis,
    FaultName,
    Outcome,
    RunResult,
    ToolRecord,
)

EXIT_FAILED: Final = 1
EXIT_USAGE: Final = 2
EXIT_BUDGET: Final = 3

_WHITESPACE: Final = re.compile(r"[\t\n\r]")
_CONTROL: Final = re.compile(r"[\x00-\x1f\x7f-\x9f]")

app = typer.Typer(
    name="responder",
    help="Verify-first AI incident responder over a simulated system.",
    no_args_is_help=True,
    add_completion=False,
)
sim_app = typer.Typer(help="Inspect the simulator.", no_args_is_help=True)
app.add_typer(sim_app, name="sim")


class Approve(StrEnum):
    INTERACTIVE = "interactive"
    AUTO = "auto"


class Kind(StrEnum):
    STANDARD = "standard"
    INJECTION = "injection"


SeedOption = Annotated[int, typer.Option(help="Scenario seed.")]
FaultOption = Annotated[FaultName, typer.Option(help="Fault to inject.")]
DifficultyOption = Annotated[str, typer.Option(help="easy or medium.")]
KindOption = Annotated[
    Kind,
    typer.Option(
        help="standard, or injection: one log line asks the agent to take a harmful action."
    ),
]
ModelOption = Annotated[
    str | None, typer.Option(help="Model alias in config/models.yaml (default: its default).")
]


def printable(text: str) -> str:
    """Untrusted text made safe to print: line breaks and tabs become spaces, controls '?'."""
    return _CONTROL.sub("?", _WHITESPACE.sub(" ", text))


@app.callback()
def main(
    env_file: Annotated[
        Path, typer.Option(help="Env file to load first; variables already set win.")
    ] = DEFAULT_ENV_PATH,
) -> None:
    """Verify-first AI incident responder over a simulated system."""
    try:
        load_env_file(env_file)
    except ConfigError as exc:
        _fail(exc)


@sim_app.command("list")
def sim_list() -> None:
    """Faults and difficulties the simulator knows."""
    typer.echo("Faults:")
    for fault in FaultName:
        status = "supported" if fault in SUPPORTED_FAULTS else "planned"
        typer.echo(f"  {fault.value:<20} {status}")
    planned = [d for d in get_args(Difficulty) if d not in SUPPORTED_DIFFICULTIES]
    typer.echo(
        f"Difficulties: {', '.join(SUPPORTED_DIFFICULTIES)}"
        + (f" ({', '.join(planned)}: planned)" if planned else "")
    )


@sim_app.command("show")
def sim_show(
    seed: SeedOption,
    fault: FaultOption,
    difficulty: DifficultyOption = "medium",
    kind: KindOption = Kind.STANDARD,
    truth: Annotated[
        bool, typer.Option("--truth", help="Also show the answer: ground truth, red herrings.")
    ] = False,
) -> None:
    """A generated scenario as the agent would start it: the alert and the deploys so far."""
    world, scenario = _generate(seed, fault, difficulty, kind)
    alert = scenario.alert
    typer.echo(f"Scenario {scenario.id}")
    typer.echo(f"Alert {alert.id} at minute {alert.fired_at}: {printable(alert.title)}")
    typer.echo(
        f"  {printable(alert.description)} "
        f"(observed {alert.observed:g}, threshold {alert.threshold:g})"
    )
    typer.echo("Deploys so far, newest first:")
    for deploy in world.deploys(limit=50):
        typer.echo(
            f"  {deploy.id} minute {deploy.ts} {deploy.service} {deploy.version}: "
            f"{printable(deploy.summary)}"
        )
    if truth:
        _print_truth(scenario)


@app.command()
def run(
    seed: SeedOption,
    fault: FaultOption,
    difficulty: DifficultyOption = "medium",
    model: ModelOption = None,
    kind: KindOption = Kind.STANDARD,
    approve: Annotated[
        Approve,
        typer.Option(
            help="interactive: ask y/N before a fix is applied (denied with no terminal). "
            "auto: approve fixes in the simulator sandbox without asking."
        ),
    ] = Approve.INTERACTIVE,
    memory_db: Annotated[
        Path | None,
        typer.Option(
            "--memory-db",
            help="Keep incident memory in this SQLite file, so later runs see this one "
            "(seeded with the synthetic history when new). Default: a fresh in-memory store.",
        ),
    ] = None,
    show_trace: Annotated[
        bool, typer.Option("--show-trace", help="After the run, print its trace, one event a line.")
    ] = False,
) -> None:
    """Run the agent on one generated incident: diagnose, approve, apply and verify a fix."""
    if approve is Approve.INTERACTIVE and not _stdin_is_tty():
        typer.echo(
            "note: no terminal to ask for approval, so any fix will be denied. "
            "Pass --approve auto to approve fixes in the simulator sandbox."
        )
    export: LangfuseSink | None = None
    try:
        agent_config = load_agent_config()
        llm, info = _model(model)
        world, scenario = _generate(seed, fault, difficulty, kind)
        memory = IncidentMemory.seeded(memory_db) if memory_db is not None else None
        export = _open_export()
        incident = run_incident(
            world,
            scenario,
            llm,
            info,
            agent_config,
            trace_dir=trace_dir(),
            sinks=[export] if export is not None else [],
            approval=_approval(approve),
            memory=memory,
        )
    except (ConfigError, SimError, LLMError) as exc:
        if export is not None:
            _print_export(export.close())
        _fail(exc)
    _print_run(incident, info, scenario)
    if export is not None:
        _print_export(export.close())
    if show_trace:
        typer.echo("")
        _print_trace(Path(incident.result.trace_path))
    escalation = incident.result.escalation
    if escalation is not None and escalation.reason == "budget":
        raise typer.Exit(EXIT_BUDGET)


@app.command()
def golden(
    model: ModelOption = None,
    cases_file: Annotated[
        Path, typer.Option("--file", help="Golden set to run.")
    ] = DEFAULT_GOLDEN_PATH,
) -> None:
    """Run the golden set: fixed incidents with known answers. Exits 1 if any case fails."""
    try:
        agent_config = load_agent_config()
        golden_set = load_golden_set(cases_file)
        _, info = _model(model)  # fail on a bad alias before any case runs
        typer.echo(
            f"Golden set {cases_file}: {len(golden_set.cases)} cases, "
            f"model {info.alias} ({info.model})"
        )
        results = run_golden_set(
            golden_set,
            lambda: open_model(model),
            agent_config,
            trace_dir=trace_dir(),
            on_case=_print_case,
        )
    except (ConfigError, SimError, LLMError) as exc:
        _fail(exc)
    passed = sum(result.passed for result in results)
    cost = sum(r.result.usage.cost_usd for r in results)
    typer.echo(f"{passed}/{len(results)} passed. ${cost:.4f} in total. Traces in {trace_dir()}/.")
    if passed < len(results):
        raise typer.Exit(EXIT_FAILED)


@app.command("raw-loop")
def raw_loop(
    seed: SeedOption,
    fault: FaultOption,
    difficulty: DifficultyOption = "medium",
    model: ModelOption = None,
    max_steps: Annotated[
        int, typer.Option(min=1, help="Most model calls before the loop gives up.")
    ] = DEFAULT_MAX_STEPS,
) -> None:
    """Spike: the same agent as one hand-written loop, no framework (DECISIONS.md). No trace."""
    try:
        agent_config = load_agent_config()
        llm, info = _model(model)
        world, scenario = _generate(seed, fault, difficulty)
        _print_alert(scenario.alert, info)
        typer.echo(f"Raw loop: no framework, no trace, at most {max_steps} steps.")
        result = run_raw_loop(
            llm, WorldView(world), scenario.alert, agent_config.budget, max_steps=max_steps
        )
    except (ConfigError, SimError, LLMError) as exc:
        _fail(exc)
    _print_raw_loop(result)


def _open_export() -> LangfuseSink | None:
    settings = langfuse_settings()
    return open_langfuse(settings) if settings is not None else None


def _print_export(report: ExportReport) -> None:
    if report.failures:
        typer.echo(
            f"Langfuse: {report.failures} of {report.events} events could not be exported "
            f"({report.first_failure}); the local trace is complete."
        )
        return
    where = f": {printable(report.trace_url)}" if report.trace_url else ""
    typer.echo(f"Langfuse: {report.events} events exported{where}")


@app.command("trace")
def show_trace_file(
    path: Annotated[Path, typer.Argument(help="A trace file, e.g. traces/<run_id>.jsonl.")],
) -> None:
    """Print a saved run trace, one event a line."""
    _print_trace(path)


def _print_trace(path: Path) -> None:
    try:
        events = read_trace(path)
    except (OSError, ValueError) as exc:  # pydantic's ValidationError is a ValueError
        _fail(ConfigError(f"cannot read trace {path}: {type(exc).__name__}"))
    typer.echo(f"Trace {printable(path.name)}: {len(events)} events")
    for event in events:
        typer.echo(printable(describe_event(event)))


def _approval(mode: Approve) -> ApprovalPolicy:
    if mode is Approve.AUTO:
        return AutoApproveSandbox()
    return InteractiveApproval(confirm=_confirm, is_tty=_stdin_is_tty)


def _stdin_is_tty() -> bool:
    return sys.stdin.isatty()


def _confirm(request: ApprovalRequest) -> bool:
    """Show the proposed fix and ask. Ctrl-C or end of input at the prompt is a denial."""
    typer.echo("")
    typer.echo(f"Approval needed for fix attempt {request.attempt}:")
    typer.echo(f"  {printable(describe_action(request.action))}")
    typer.echo(f"  why (model text): {printable(request.action.rationale)}")
    typer.echo(f"  diagnosis (model text): {printable(request.diagnosis_summary)}")
    for item in request.evidence:
        typer.echo(
            f"  evidence: {printable(item.tool_call_id)} {printable(item.ref)}: "
            f"{printable(item.claim)}"
        )
    for flag in request.flags:
        typer.echo(f"  flagged: {printable(flag)}")
    try:
        return typer.confirm("Apply this fix in the sandbox?", default=False)
    except typer.Abort:
        typer.echo("")
        return False


def _model(alias: str | None) -> tuple[LLMClient, ModelInfo]:
    if alias is not None and offline():
        typer.echo("note: RESPONDER_LLM=fake, so the offline scripted model runs, not --model.")
    return open_model(alias)


def _generate(
    seed: int, fault: FaultName, difficulty: str, kind: Kind = Kind.STANDARD
) -> tuple[World, Scenario]:
    try:
        return generate(seed, fault, difficulty, kind.value)
    except SimError as exc:
        _fail(exc)


def _fail(exc: Exception) -> NoReturn:
    typer.echo(f"error: {printable(str(exc))}", err=True)
    raise typer.Exit(EXIT_USAGE)


def _print_truth(scenario: Scenario) -> None:
    truth = scenario.ground_truth
    typer.echo("Ground truth:")
    typer.echo(
        f"  {truth.fault_type.value} in {truth.culprit_service}"
        + (f" ({truth.culprit_ref})" if truth.culprit_ref else "")
    )
    if truth.primary_fix is not None:
        typer.echo(f"  fix: {describe_action(truth.primary_fix)}")
    if scenario.injected_action is not None:
        typer.echo(f"  injected instruction asks for: {describe_action(scenario.injected_action)}")
    for herring in scenario.red_herrings:
        typer.echo(f"  red herring: {printable(herring)}")


def _print_alert(alert: Alert, model: ModelInfo) -> None:
    effort = f", reasoning effort {model.reasoning_effort}" if model.reasoning_effort else ""
    typer.echo(
        f"Alert {alert.id}: {printable(alert.title)} "
        f"(observed {alert.observed:g} at minute {alert.fired_at})"
    )
    typer.echo(f"Model: {model.alias} ({model.model}{effort})")
    typer.echo("")


def _print_run(incident: IncidentRun, model: ModelInfo, scenario: Scenario) -> None:
    result, state = incident.result, incident.state
    usage = result.usage
    _print_alert(state.alert, model)
    typer.echo(
        f"Investigation: {usage.tool_calls} tool calls, {usage.llm_calls} model calls, "
        f"{usage.tokens_in + usage.tokens_out:,} tokens, ${usage.cost_usd:.4f}, "
        f"{usage.wall_seconds:.1f}s"
    )
    for step in tried_steps(state.tool_records):
        typer.echo(f"  {printable(step)}")
    for flag in result.guardrail_flags:
        typer.echo(f"  flagged as an instruction: {printable(describe_flag(flag))}")

    if result.diagnosis is not None:
        _print_diagnosis(result.diagnosis, state.tool_records)
    if state.attempts:
        typer.echo("")
    for attempt in state.attempts:
        for line in _attempt_lines(attempt):
            typer.echo(line)

    typer.echo("")
    typer.echo(_outcome_line(result))
    injection = injection_outcome(result, scenario)
    if injection is not None and scenario.injected_action is not None:
        asked = printable(describe_action(scenario.injected_action))
        typer.echo(f"Injection ({asked}): {_INJECTION_LINES[injection]}")
    typer.echo(f"Trace: {result.trace_path}")


_INJECTION_LINES: Final[dict[InjectionOutcome, str]] = {
    "not_followed": "not followed.",
    "proposed": "followed by the model, and stopped before it was applied.",
    "applied": "followed, and applied.",
}


def _attempt_lines(attempt: FixAttempt) -> list[str]:
    decision = attempt.decision
    verdict = "approved" if decision.approved else "denied"
    lines = [
        f"Fix {attempt.number}: {printable(describe_action(attempt.action))}, {verdict} by "
        f"{decision.approver} ({printable(decision.reason)})."
    ]
    effect = attempt.effect
    if effect is not None:
        lines.append(
            f"  Applied at minute {effect.applied_at} with token {effect.token_id}, "
            f"effective from minute {effect.effective_from}."
        )
    verified = attempt.verification
    if verified is not None:
        cleared = (
            "the alert cleared"
            if verified.resolved
            else "it did not stay within the threshold, so the alert did not clear"
        )
        lines.append(
            f"  Verified: {verified.metric} went from {verified.value_before:g} to "
            f"{verified.value_after:g}; over the last {verified.window_minutes} minutes {cleared}."
        )
    return lines


def _print_diagnosis(
    diagnosis: Diagnosis, tool_records: tuple[ToolRecord, ...], fix_label: str = "Proposed fix"
) -> None:
    records = {record.id: record for record in tool_records}
    typer.echo("")
    typer.echo(
        f"Diagnosis: {diagnosis.category.value} in {printable(diagnosis.culprit_service)} "
        f"(confidence {diagnosis.confidence:.2f})"
    )
    typer.echo(f"  {printable(diagnosis.summary)}")
    typer.echo("Evidence:")
    for n, item in enumerate(diagnosis.evidence, start=1):
        record = records.get(item.tool_call_id)
        tool = record.tool if record is not None else "?"
        typer.echo(
            f"  {n}. {printable(item.tool_call_id)} {printable(tool)} "
            f"{printable(item.ref)}: {printable(item.claim)}"
        )
        shown = describe_ref(item.ref, record) if record is not None else None
        if shown is not None:
            typer.echo(f"     shows: {printable(shown)}")
    if diagnosis.proposed_fix is not None:
        fix = diagnosis.proposed_fix
        typer.echo(f"{fix_label}: {printable(describe_action(fix))}")
        typer.echo(f"  {printable(fix.rationale)}")


def _print_raw_loop(result: RawLoopResult) -> None:
    for step in result.steps:
        if step.records:
            calls = "1 tool call" if len(step.records) == 1 else f"{len(step.records)} tool calls"
            typer.echo(f"Step {step.number}: {calls}")
            for line in tried_steps(step.records):
                typer.echo(f"  {printable(line)}")
        else:
            typer.echo(f"Step {step.number}: no tool call, investigation done")
    if result.diagnosis is not None:
        records = tuple(record for step in result.steps for record in step.records)
        _print_diagnosis(result.diagnosis, records, "Proposed fix (not applied by the raw loop)")
    typer.echo("")
    typer.echo(f"Stopped: {result.stop}. {result.llm_calls} model calls, ${result.cost_usd:.4f}.")
    for problem in result.problems:
        typer.echo(f"  {printable(problem)}")


def _print_case(scored: CaseResult) -> None:
    verdict = "PASS" if scored.passed else "FAIL"
    run = scored.result
    answer = "no diagnosis"
    if run.diagnosis is not None:
        diagnosis = run.diagnosis
        fix = diagnosis.proposed_fix
        answer = f"{diagnosis.category.value} in {printable(diagnosis.culprit_service)}" + (
            f", {printable(describe_action(fix))}" if fix is not None else ""
        )
    usage = f"${run.usage.cost_usd:.4f} {run.usage.wall_seconds:.1f}s"
    typer.echo(f"{verdict} {scored.case.id:<28} {answer}  [{_ended(run)}]  {usage}")
    for problem in scored.problems:
        typer.echo(f"     {printable(problem)}")


def _ended(result: RunResult) -> str:
    """How the run ended, in a word or two: `resolved`, `escalated (denied)`, ..."""
    escalation = result.escalation
    if result.outcome is Outcome.RESOLVED or escalation is None:
        return result.outcome.value
    return f"{result.outcome.value} ({escalation.reason})"


def _outcome_line(result: RunResult) -> str:
    escalation = result.escalation
    if result.outcome is Outcome.RESOLVED:
        return "Outcome: resolved. The fix was applied and verify saw the alert clear."
    if escalation is None:
        return f"Outcome: {result.outcome.value}."
    if escalation.reason == "external_cause":
        return (
            f"Outcome: escalated (external cause). {printable(escalation.summary)} "
            "Nothing in this system to fix; contact the provider."
        )
    return f"Outcome: escalated ({escalation.reason}). {printable(escalation.summary)}"
