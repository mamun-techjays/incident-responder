"""approve (SPEC B4, §5.1): ask the approval gate about the proposed fix.

The gate asks its policy (a person at the terminal or in the UI, the simulator's auto-approver, or
deny-all) and records who decided. A denial ends the run as "denied". An approval is held for the
apply step; the state only records the decision, never the approval object itself.
"""

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate, FixAttempt, Stop
from responder.errors import AgentError


def approve(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    request = state.approval_request
    if request is None:
        raise AgentError("approve needs an approval request from propose")
    decision, approved = deps.gate.request(request)
    attempt = FixAttempt(number=request.attempt, action=request.action, decision=decision)
    update: AgentUpdate = {"attempts": (*state.attempts, attempt), "approval_request": None}
    if approved is None:
        detail = f"{decision.approver}: {decision.reason}"
        return {**update, "stop": Stop(reason="denied", detail=detail)}
    deps.pending.hold(approved)
    return update
