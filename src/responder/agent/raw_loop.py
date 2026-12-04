"""Spike: the incident agent as one hand-written loop, with no agent framework (DECISIONS.md).

This is the baseline the LangGraph build was compared against. It reuses the same prompts, tools,
untrusted-data wrapping and evidence check, so only the control flow differs:

1. call the model with the conversation and the tool specs;
2. run every tool call it asks for (read-only, against a `WorldView`);
3. send each result back wrapped as untrusted data;
4. repeat until the model answers without a tool call, or `max_steps` model calls have been made;
5. ask for a structured `Diagnosis` and check its evidence against the tool records.

It is deliberately small, and it leaves out what the graph agent adds: token and cost budgets,
the evidence retry, escalation reports, tracing and the UI hooks. `responder raw-loop` runs it.
It never applies a fix.
"""

from dataclasses import dataclass
from typing import Final, Literal

from responder.agent.evidence import evidence_problems
from responder.agent.nodes.investigate import NOT_A_JSON_OBJECT
from responder.agent.prompts import DIAGNOSE_PROMPT, alert_message, system_prompt
from responder.config import BudgetConfig
from responder.errors import StructuredOutputError
from responder.harness.guardrails import wrap_tool_result
from responder.llm.client import LLMClient, LLMResponse, Message
from responder.sim.view import WorldView
from responder.tools.read_tools import read_only_registry
from responder.tools.registry import ToolRunner
from responder.types import Alert, Diagnosis, ToolRecord

DEFAULT_MAX_STEPS: Final = 8

type RawStop = Literal["diagnosed", "max_steps", "invalid_evidence", "no_diagnosis"]


@dataclass(frozen=True, slots=True)
class RawStep:
    """One model call in the investigation and the tool calls it asked for (none on the last)."""

    number: int
    text: str
    records: tuple[ToolRecord, ...]


@dataclass(frozen=True, slots=True)
class RawLoopResult:
    stop: RawStop
    steps: tuple[RawStep, ...]
    diagnosis: Diagnosis | None  # kept only when its evidence checks out
    problems: tuple[str, ...]  # why there is no diagnosis, if there is none
    llm_calls: int
    cost_usd: float


def run_raw_loop(
    llm: LLMClient,
    world: WorldView,
    alert: Alert,
    budget: BudgetConfig,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> RawLoopResult:
    """Investigate `alert` and diagnose it. `budget` only fills in the shared system prompt."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")
    registry = read_only_registry()
    runner = ToolRunner(registry, world)
    tools = registry.specs()
    messages = [
        Message(role="system", content=system_prompt(budget)),
        Message(role="user", content=alert_message(alert, now=world.now)),
    ]
    steps: list[RawStep] = []
    spent: list[LLMResponse] = []

    for number in range(1, max_steps + 1):
        response = llm.complete(messages, tools)  # 1. model call
        spent.append(response)
        messages.append(
            Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
        )
        first_new = len(runner.records)
        for call in response.tool_calls:  # 2. tool calls
            if call.arguments is None:
                record = runner.reject(call.name, NOT_A_JSON_OBJECT)
            else:
                record = runner.call(call.name, call.arguments)
            messages.append(  # 3. the result, as untrusted data
                Message(
                    role="tool",
                    tool_call_id=call.id,
                    name=call.name,
                    content=wrap_tool_result(record),
                )
            )
        steps.append(RawStep(number, response.text, runner.records[first_new:]))
        if not response.tool_calls:
            break  # the model has finished investigating
    else:  # 4. still calling tools after max_steps: stop without a diagnosis
        return _result(
            "max_steps",
            steps,
            spent,
            problems=(f"still calling tools at the step limit ({max_steps})",),
        )

    try:  # 5. structured diagnosis, with the evidence checked against what the tools returned
        diagnosis, response = llm.complete_structured(
            [*messages, Message(role="user", content=DIAGNOSE_PROMPT)], Diagnosis
        )
    except StructuredOutputError as exc:
        spent.append(exc.response)
        return _result("no_diagnosis", steps, spent, problems=(str(exc),))
    spent.append(response)
    problems = evidence_problems(diagnosis, runner.records)
    if problems:
        return _result("invalid_evidence", steps, spent, problems=tuple(problems))
    return _result("diagnosed", steps, spent, diagnosis=diagnosis)


def _result(
    stop: RawStop,
    steps: list[RawStep],
    spent: list[LLMResponse],
    *,
    diagnosis: Diagnosis | None = None,
    problems: tuple[str, ...] = (),
) -> RawLoopResult:
    return RawLoopResult(
        stop=stop,
        steps=tuple(steps),
        diagnosis=diagnosis,
        problems=problems,
        llm_calls=sum(response.calls for response in spent),
        cost_usd=sum(response.cost_usd for response in spent),
    )
