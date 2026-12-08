"""diagnose (SPEC B4): a structured `Diagnosis` whose evidence must be real.

The evidence is checked mechanically against the run's tool records (`agent/evidence.py`), and the
proposed fix against the world (`tools/actions.py`: the target exists, the params fit). If either
check fails, the model gets the problems and one retry. A second failure stops the run
with reason "guardrail", and no diagnosis is kept. A reply that never matches the schema stops it
with "unknown_cause", and so does a valid diagnosis whose category is "unknown". A valid diagnosis
whose cause is outside this system ("external_outage") stops it with "external_cause": there is
nothing here to fix, so a human must contact whoever runs that dependency. Both keep the diagnosis.
"""

from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.evidence import evidence_problems
from responder.agent.prompts import DIAGNOSE_PROMPT, evidence_repair_prompt
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import BudgetExceeded, StructuredOutputError
from responder.harness.context import model_view
from responder.llm.client import Message
from responder.tools.actions import validate_action
from responder.types import Diagnosis, FaultType

EVIDENCE_RETRIES: Final = 1


def diagnose(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    history = [*state.messages, Message(role="user", content=DIAGNOSE_PROMPT)]
    problems: list[str] = []
    for attempt in range(1 + EVIDENCE_RETRIES):
        if attempt > 0:
            history.append(Message(role="user", content=evidence_repair_prompt(problems)))
        answer = _ask(model_view(history, state.scratchpad, deps.context.max_history_tokens), deps)
        if isinstance(answer, Stop):
            return _update(history, deps, stop=answer)
        history.append(Message(role="assistant", content=answer.model_dump_json()))
        problems = [*evidence_problems(answer, state.tool_records), *_fix_problems(answer, deps)]
        if not problems:
            return _update(history, deps, stop=_stop_for(answer), diagnosis=answer)
    detail = "the diagnosis still failed its checks after a retry: " + "; ".join(problems)
    return _update(history, deps, stop=Stop(reason="guardrail", detail=detail))


def _fix_problems(answer: Diagnosis, deps: AgentDeps) -> list[str]:
    fix = answer.proposed_fix
    if fix is None:
        return []
    return [f"proposed_fix: {problem}" for problem in validate_action(deps.world, fix)]


def _stop_for(answer: Diagnosis) -> Stop | None:
    """Why a checked diagnosis ends the run before a fix, or None when a fix comes next."""
    if answer.category is FaultType.UNKNOWN:
        return Stop(reason="unknown_cause", detail=answer.summary)
    if answer.category is FaultType.EXTERNAL_OUTAGE:
        return Stop(reason="external_cause", detail=answer.summary)
    return None


def _ask(history: list[Message], deps: AgentDeps) -> Diagnosis | Stop:
    try:
        deps.budget.check_llm_headroom()
        try:
            diagnosis, response = deps.llm.complete_structured(history, Diagnosis)
        except StructuredOutputError as exc:
            deps.budget.charge_llm(exc.response)  # the failed attempts were still paid for
            return Stop(reason="unknown_cause", detail=f"no valid diagnosis: {exc}")
        deps.budget.charge_llm(response)
    except BudgetExceeded as exc:
        return Stop(reason="budget", detail=str(exc))
    return diagnosis


def _update(
    history: list[Message],
    deps: AgentDeps,
    *,
    stop: Stop | None,
    diagnosis: Diagnosis | None = None,
) -> AgentUpdate:
    return {
        "messages": tuple(history),
        "diagnosis": diagnosis,
        "stop": stop,
        "usage": deps.budget.usage,
    }
