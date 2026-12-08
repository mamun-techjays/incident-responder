"""verify (SPEC B4, §5.7): did the alert clear? Only the world's numbers answer.

The verifier lets simulated time pass and re-reads the alert metric over a window. Resolved goes to
finalize, the only node that sets RESOLVED. Not resolved, with fix attempts left, goes back to
investigate with a harness-written message saying what was applied and what the metric did. With
none left, the run ends as "unverified". What the model said about the fix is never consulted.
"""

from responder.agent.deps import AgentDeps
from responder.agent.nodes.finalize import describe_action
from responder.agent.prompts import retry_message
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import AgentError
from responder.llm.client import Message
from responder.sim.metrics import SERVICES
from responder.types import VerifyResult


def verify(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    current = state.attempts[-1] if state.attempts else None
    if current is None or current.effect is None:
        raise AgentError("verify needs an applied fix attempt")
    result, window = deps.verifier.check(state.alert)
    checked = current.model_copy(update={"verification": result, "window": window})
    update: AgentUpdate = {
        "attempts": (*state.attempts[:-1], checked),
        "verification": result,
        "usage": deps.budget.usage,
    }
    if result.resolved:
        return update
    action = describe_action(current.action)
    if deps.budget.fix_attempts_left == 0:
        detail = (
            f"{action} was applied at minute {current.effect.applied_at}, but {result.metric} went "
            f"from {result.value_before:g} to {result.value_after:g} and did not stay within the "
            f"threshold over {result.window_minutes} minutes. No fix attempts are left."
        )
        return {**update, "stop": Stop(reason="unverified", detail=detail)}
    note = retry_message(
        current.number, action, current.effect.applied_at, result, now=deps.world.now
    )
    return {
        **update,
        "messages": (*state.messages, Message(role="user", content=note)),
        "investigation_done": False,
        "scratchpad": (*state.scratchpad, _rejected(state, action, result)),
    }


def _rejected(state: AgentState, action: str, result: VerifyResult) -> str:
    """A scratchpad note built from harness values only: the category (an enum), the culprit if
    it names one of the system's services, the action as the harness describes it, the numbers."""
    diagnosis = state.diagnosis
    cause = ""
    if diagnosis is not None:
        culprit = diagnosis.culprit_service
        where = culprit if culprit in SERVICES else "a service outside the system"
        cause = f" for {diagnosis.category.value} in {where}"
    return (
        f"Rejected: {action}{cause} did not clear the alert "
        f"({result.metric} {result.value_before:g} -> {result.value_after:g})."
    )
