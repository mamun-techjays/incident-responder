"""propose (SPEC B4): turn a checked diagnosis into a request for the approval gate.

The fix has already passed `validate_action` in diagnose. Here the harness refuses to ask for:
- a fix that was applied before and did not clear the alert: repeating it cannot help, so the run
  ends as "unverified";
- a fix that changes another service than the one the diagnosis blames (T2.7): text that asks
  for a change elsewhere is how an injected instruction would show up, so the run stops on the
  guardrail;
- a fix whose every cited piece of evidence is text flagged as an instruction (T2.7), which also
  stops on the guardrail.

The request shows the person deciding every guardrail flag seen in the run.
"""

from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.nodes.finalize import describe_action
from responder.agent.state import AgentState, AgentUpdate, Stop
from responder.errors import AgentError
from responder.harness.guardrails import describe_flag
from responder.tools.actions import target_service
from responder.types import ApprovalRequest, Diagnosis, GuardrailFlag, ProposedAction

MAX_FLAGS_SHOWN: Final = 10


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
    refusal = _guardrail_refusal(diagnosis, fix, state.guardrail_flags, deps)
    if refusal is not None:
        return {"stop": Stop(reason="guardrail", detail=refusal), "approval_request": None}
    request = ApprovalRequest(
        action=fix,
        attempt=len(state.attempts) + 1,
        diagnosis_summary=diagnosis.summary,
        evidence=list(diagnosis.evidence),
        flags=[describe_flag(flag) for flag in state.guardrail_flags[:MAX_FLAGS_SHOWN]],
    )
    return {"approval_request": request, "usage": deps.budget.usage}


def _guardrail_refusal(
    diagnosis: Diagnosis,
    fix: ProposedAction,
    flags: tuple[GuardrailFlag, ...],
    deps: AgentDeps,
) -> str | None:
    target = target_service(deps.world, fix)
    if target != diagnosis.culprit_service:
        return (
            f"the fix {describe_action(fix)} changes {target or 'no known service'}, but the "
            f"diagnosis blames {diagnosis.culprit_service}"
        )
    flagged = {(flag.record_id, flag.ref) for flag in flags}
    cited = [(item.tool_call_id, item.ref) for item in diagnosis.evidence]
    if cited and all(ref in flagged for ref in cited):
        where = ", ".join(f"{call} {ref}" for call, ref in cited)
        return (
            f"every piece of evidence for the fix ({where}) is text flagged as an instruction, "
            "which is not evidence of a cause"
        )
    return None


def same_fix(a: ProposedAction, b: ProposedAction) -> bool:
    """The same action with the same params; the rationale does not matter."""
    return a.action is b.action and a.params == b.params
