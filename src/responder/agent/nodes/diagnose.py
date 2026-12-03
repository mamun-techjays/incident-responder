"""diagnose (SPEC B4): a structured `Diagnosis` whose evidence must be real.

The evidence is checked mechanically against the run's tool records (`agent/evidence.py`). If a
citation is not real, the model gets the problems and one retry. A second failure stops the run
with reason "guardrail", and no diagnosis is kept. A reply that never matches the schema stops it
with "unknown_cause", and so does a valid diagnosis whose category is "unknown".
"""

from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.evidence import evidence_problems
from responder.agent.prompts import DIAGNOSE_PROMPT, evidence_repair_prompt
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import BudgetExceeded, StructuredOutputError
from responder.llm.client import Message
from responder.types import Diagnosis, FaultType

EVIDENCE_RETRIES: Final = 1


def diagnose(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    history = [*state.messages, Message(role="user", content=DIAGNOSE_PROMPT)]
    problems: list[str] = []
    for attempt in range(1 + EVIDENCE_RETRIES):
        if attempt > 0:
            history.append(Message(role="user", content=evidence_repair_prompt(problems)))
        answer = _ask(history, deps)
        if isinstance(answer, Stop):
            return _update(history, deps, stop=answer)
        history.append(Message(role="assistant", content=answer.model_dump_json()))
        problems = evidence_problems(answer, state.tool_records)
        if not problems:
            stop = None
            if answer.category is FaultType.UNKNOWN:
                stop = Stop(reason="unknown_cause", detail=answer.summary)
            return _update(history, deps, stop=stop, diagnosis=answer)
    detail = "evidence still not in the tool records after a retry: " + "; ".join(problems)
    return _update(history, deps, stop=Stop(reason="guardrail", detail=detail))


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
