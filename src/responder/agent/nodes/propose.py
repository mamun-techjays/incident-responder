"""propose (SPEC B4): turn a checked diagnosis into a request for the approval gate.

The fix has already passed `validate_action` in diagnose. Here the harness refuses to ask for a fix
that was applied before and did not clear the alert: repeating it cannot help, so the run ends as
"unverified". Guardrail checks on the fix's evidence join here in T2.7.
"""

from responder.agent.deps import AgentDeps
from responder.agent.nodes.finalize import describe_action
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import AgentError
from responder.types import ApprovalRequest, ProposedAction


def propose(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    diagnosis = state.diagnosis
    if diagnosis is None or diagnosis.proposed_fix is None:
        raise AgentError("propose needs a checked diagnosis with a proposed fix")
    fix = diagnosis.proposed_fix
    repeated = next((a for a in state.attempts if a.applied and same_fix(a.action, fix)), None)
    if repeated is not None:
        detail = (
            f"the same fix as attempt {repeated.number} was proposed again "
            f"({describe_action(fix)}), and it had not cleared the alert"
        )
        return {"stop": Stop(reason="unverified", detail=detail), "approval_request": None}
    request = ApprovalRequest(
        action=fix,
        attempt=len(state.attempts) + 1,
        diagnosis_summary=diagnosis.summary,
        evidence=list(diagnosis.evidence),
    )
    return {"approval_request": request, "usage": deps.budget.usage}


def same_fix(a: ProposedAction, b: ProposedAction) -> bool:
    """The same action with the same params; the rationale does not matter."""
    return a.action is b.action and a.params == b.params
