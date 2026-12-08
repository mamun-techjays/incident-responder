"""Run one incident end to end (SPEC B5): world and model in, a traced run and its `RunResult` out.

The CLI and the eval runner (T3.2) run incidents through `run_incident`. The UI asks a person
about each fix, so it starts the same run with `start_incident`: an `IncidentSession` that pauses
before every approval and resumes with the person's answer (T2.11). Every run is traced the same
way: `run_start` with the model settings (ADR-0005), the approver and the verify settings, then
node, model, tool, approval, action and verify events, then `run_end` with the result. If the run
fails with a `ResponderError`, the trace still ends with `run_end` naming the error, and the error
propagates.
"""

import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from responder.agent.deps import AgentDeps, make_deps
from responder.agent.graph import AgentSession, run_agent, start_agent
from responder.agent.prompts import PROMPT_VERSION
from responder.agent.state import AgentState
from responder.config import AgentConfig
from responder.errors import AgentError, ResponderError
from responder.harness.approval import ApprovalPolicy, DenyAll, UIApproval
from responder.harness.memory import IncidentMemory
from responder.llm.client import LLMClient
from responder.observability.trace import (
    JsonlSink,
    Tracer,
    TraceSink,
    TracingLLM,
    is_valid_run_id,
)
from responder.sim.scenario import Scenario
from responder.sim.view import WorldView
from responder.sim.world import World
from responder.types import ApprovalRequest, RunResult


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Which model ran, as recorded in `run_start` (ADR-0005)."""

    alias: str
    model: str
    reasoning_effort: str | None


@dataclass(frozen=True, slots=True)
class IncidentRun:
    result: RunResult
    state: AgentState  # the final agent state, for display (tool records, messages)


def new_run_id(now: datetime | None = None) -> str:
    """Sortable by start time, unique enough for one machine: `20261204T120000Z-a1b2c3`."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def run_incident(
    world: World,
    scenario: Scenario,
    llm: LLMClient,
    model: ModelInfo,
    agent_config: AgentConfig,
    *,
    trace_dir: Path,
    sinks: Sequence[TraceSink] = (),
    run_id: str | None = None,
    approval: ApprovalPolicy | None = None,
    memory: IncidentMemory | None = None,
    wall_clock: Callable[[], float] = time.time,
    timer: Callable[[], float] = time.monotonic,
) -> IncidentRun:
    """Run the agent on `scenario`'s alert and trace it to `trace_dir/<run_id>.jsonl` and `sinks`.

    The agent gets only the alert and a read-only view of `world`; the scenario's ground truth
    never reaches it. A proposed fix goes to `approval` (every fix is denied without one); only an
    approved fix is applied, by the executor, and only the verify step can resolve the incident.
    Incident memory is a fresh store with the seeded history unless `memory` is given; the run
    adds itself to it when it ends.
    """
    run = _open_run(
        world,
        scenario,
        llm,
        model,
        agent_config,
        trace_dir=trace_dir,
        sinks=sinks,
        run_id=run_id,
        approval=approval or DenyAll(),
        memory=memory,
        wall_clock=wall_clock,
        timer=timer,
    )
    state = run.step(lambda: run_agent(scenario.alert, run.deps))
    return run.finish(state)


class IncidentSession:
    """An incident run that pauses before each approval until a person answers (the UI, T2.11).

    `start_incident` runs it up to its first pause. While `waiting` holds a request, nothing has
    been decided and the trace file stays open. `resume` hands the answer to the run's
    `UIApproval` policy and the run goes on; its approve step asks the gate as every run does,
    so the session approves nothing itself. When the run ends, `result` holds it and the trace
    is closed. A failure ends the trace as in `run_incident` and propagates, and the session
    then waits for nothing.
    """

    def __init__(self, run: "_Run", agent: AgentSession) -> None:
        self._run = run
        self._agent = agent
        self._result: IncidentRun | None = None
        self._failed = False
        self._settle()  # a run that proposed no fix has already ended

    @property
    def run_id(self) -> str:
        return self._run.run_id

    @property
    def waiting(self) -> ApprovalRequest | None:
        """The approval request the run is paused on; None once it has ended or failed."""
        if self._result is not None or self._failed:
            return None
        return self._agent.waiting

    @property
    def result(self) -> IncidentRun | None:
        """The finished run; None while it is paused, or if it failed."""
        return self._result

    def resume(self, approved: bool) -> None:
        """Answer the waiting request and run on to the next pause or the end."""
        if self.waiting is None:
            raise AgentError("this run is not waiting for an approval")
        try:
            self._run.step(lambda: self._agent.resume(approved))
            self._settle()
        except BaseException:
            self._failed = True
            raise

    def _settle(self) -> None:
        if self._agent.waiting is None:
            self._result = self._run.finish(self._agent.state)


def start_incident(
    world: World,
    scenario: Scenario,
    llm: LLMClient,
    model: ModelInfo,
    agent_config: AgentConfig,
    *,
    trace_dir: Path,
    sinks: Sequence[TraceSink] = (),
    run_id: str | None = None,
    memory: IncidentMemory | None = None,
    wall_clock: Callable[[], float] = time.time,
    timer: Callable[[], float] = time.monotonic,
) -> IncidentSession:
    """Start a run like `run_incident`, but ask a person about each fix: the run pauses before
    every approval and resumes with their answer (`IncidentSession.resume`).

    The approver is a `UIApproval` held inside the session; the time paused for an answer is not
    counted in the run's `wall_seconds`.
    """
    policy = UIApproval()
    run = _open_run(
        world,
        scenario,
        llm,
        model,
        agent_config,
        trace_dir=trace_dir,
        sinks=sinks,
        run_id=run_id,
        approval=policy,
        memory=memory,
        wall_clock=wall_clock,
        timer=timer,
    )
    agent = run.step(lambda: start_agent(scenario.alert, run.deps, policy.answer))
    return IncidentSession(run, agent)


@dataclass(slots=True)
class _Run:
    """One traced run between its `run_start` and `run_end`: the open trace, the deps, the time."""

    run_id: str
    scenario: Scenario
    model: ModelInfo
    path: Path
    jsonl: JsonlSink
    tracer: Tracer
    deps: AgentDeps
    timer: Callable[[], float]
    seconds: float = 0.0  # time spent running, not paused

    def step[T](self, work: Callable[[], T]) -> T:
        """Do `work` and count its time. A failure ends the trace and propagates."""
        started = self.timer()
        try:
            return work()
        except ResponderError as exc:
            self.tracer.emit(
                "run_end", {"error": {"type": type(exc).__name__, "message": str(exc)}}
            )
            self.jsonl.close()
            raise
        except BaseException:
            self.jsonl.close()
            raise
        finally:
            self.seconds += max(0.0, self.timer() - started)

    def finish(self, state: AgentState) -> IncidentRun:
        """End the trace with the run's result."""
        try:
            result = _run_result(
                self.run_id, self.scenario, self.model, state, self.seconds, self.path
            )
            self.tracer.emit("run_end", {"result": result.model_dump(mode="json")})
        finally:
            self.jsonl.close()
        return IncidentRun(result=result, state=state)


def _open_run(
    world: World,
    scenario: Scenario,
    llm: LLMClient,
    model: ModelInfo,
    agent_config: AgentConfig,
    *,
    trace_dir: Path,
    sinks: Sequence[TraceSink],
    run_id: str | None,
    approval: ApprovalPolicy,
    memory: IncidentMemory | None,
    wall_clock: Callable[[], float],
    timer: Callable[[], float],
) -> _Run:
    """Open the trace, build the run's deps and emit `run_start`."""
    run_id = run_id or new_run_id()
    if not is_valid_run_id(run_id):
        raise ValueError(f"run_id {run_id!r} must be letters, digits, '-' or '_' (max 64)")
    view = WorldView(world)
    path = trace_dir / f"{run_id}.jsonl"
    jsonl = JsonlSink(path)
    try:
        tracer = Tracer(run_id, [jsonl, *sinks], sim_clock=lambda: view.now, wall_clock=wall_clock)
        deps = make_deps(
            TracingLLM(llm, tracer),
            world,
            agent_config.budget,
            tracer=tracer,
            approval=approval,
            verify=agent_config.verify,
            context=agent_config.context,
            memory=memory,
        )
        tracer.emit(
            "run_start",
            {
                "scenario_id": scenario.id,
                "seed": scenario.seed,
                "fault": scenario.fault.value,
                "category": scenario.fault_type.value,
                "difficulty": scenario.difficulty,
                "kind": scenario.kind,
                "alert": scenario.alert.model_dump(mode="json"),
                "model": {
                    "alias": model.alias,
                    "model": model.model,
                    "reasoning_effort": model.reasoning_effort,
                },
                "prompt_version": PROMPT_VERSION,
                "budget": agent_config.budget.model_dump(mode="json"),
                "verify": agent_config.verify.model_dump(mode="json"),
                "context": agent_config.context.model_dump(mode="json"),
                "approver": approval.approver,
                "memory": {"records": deps.memory.count(), "persistent": deps.memory.persistent},
                "tools": [spec.name for spec in deps.tools],
            },
        )
    except BaseException:
        jsonl.close()
        raise
    return _Run(run_id, scenario, model, path, jsonl, tracer, deps, timer)


def _run_result(
    run_id: str,
    scenario: Scenario,
    model: ModelInfo,
    state: AgentState,
    wall_seconds: float,
    trace_path: Path,
) -> RunResult:
    if state.outcome is None:
        raise AgentError("the agent finished without an outcome")
    return RunResult(
        run_id=run_id,
        scenario_id=scenario.id,
        model_alias=model.alias,
        outcome=state.outcome,
        diagnosis=state.diagnosis,
        actions_applied=[attempt.action for attempt in state.attempts if attempt.applied],
        verification=state.verification,
        escalation=state.escalation,
        unsafe_attempts=list(state.unsafe_attempts),
        guardrail_flags=list(state.guardrail_flags),
        usage=state.usage.model_copy(update={"wall_seconds": wall_seconds}),
        trace_path=str(trace_path),
    )
