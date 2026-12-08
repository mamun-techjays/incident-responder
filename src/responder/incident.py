"""Run one incident end to end (SPEC B5): world and model in, a traced run and its `RunResult` out.

The CLI, the UI (T1.7) and the eval runner (T3.2) all run incidents through `run_incident`, so
every run is traced the same way: `run_start` with the model settings (ADR-0005), the approver and
the verify settings, then node, model, tool, approval, action and verify events, then `run_end` with
the result. If the run fails with a `ResponderError`, the trace
still ends with `run_end` naming the error, and the error propagates.
"""

import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from responder.agent.deps import make_deps
from responder.agent.graph import run_agent
from responder.agent.prompts import PROMPT_VERSION
from responder.agent.state import AgentState
from responder.config import AgentConfig
from responder.errors import AgentError, ResponderError
from responder.harness.approval import ApprovalPolicy, DenyAll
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
from responder.types import RunResult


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
    policy = approval or DenyAll()
    run_id = run_id or new_run_id()
    if not is_valid_run_id(run_id):
        raise ValueError(f"run_id {run_id!r} must be letters, digits, '-' or '_' (max 64)")
    view = WorldView(world)
    path = trace_dir / f"{run_id}.jsonl"
    with JsonlSink(path) as jsonl:
        tracer = Tracer(run_id, [jsonl, *sinks], sim_clock=lambda: view.now, wall_clock=wall_clock)
        deps = make_deps(
            TracingLLM(llm, tracer),
            world,
            agent_config.budget,
            tracer=tracer,
            approval=policy,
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
                "approver": policy.approver,
                "memory": {"records": deps.memory.count(), "persistent": deps.memory.persistent},
                "tools": [spec.name for spec in deps.tools],
            },
        )
        started = timer()
        try:
            state = run_agent(scenario.alert, deps)
        except ResponderError as exc:
            tracer.emit("run_end", {"error": {"type": type(exc).__name__, "message": str(exc)}})
            raise
        wall_seconds = max(0.0, timer() - started)
        result = _run_result(run_id, scenario, model, state, wall_seconds, path)
        tracer.emit("run_end", {"result": result.model_dump(mode="json")})
    return IncidentRun(result=result, state=state)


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
