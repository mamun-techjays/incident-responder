"""apply (SPEC B4, §5.1): apply the approved fix through the broker and the executor.

The fix attempt is charged first (the budget's `max_fix_attempts` is a backstop: the verify step
already stops retrying when none are left). The broker issues a token for exactly this action and
target, and the executor redeems it and changes the world. Nothing else in the agent can.
"""

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import AgentError, BudgetExceeded


def apply(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    if not state.attempts or not state.attempts[-1].decision.approved:
        raise AgentError("apply needs an approved fix attempt")
    approved = deps.pending.take()
    current = state.attempts[-1]
    if approved.action != current.action:
        raise AgentError("the approved action is not the one this attempt records")
    try:
        deps.budget.charge_fix_attempt()
    except BudgetExceeded as exc:
        return {"stop": Stop(reason="budget", detail=str(exc)), "usage": deps.budget.usage}
    token = deps.broker.issue(approved)
    effect = deps.executor.run(approved, token)
    applied = current.model_copy(update={"effect": effect})
    return {"attempts": (*state.attempts[:-1], applied), "usage": deps.budget.usage}
