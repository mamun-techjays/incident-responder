"""finalize (SPEC B4), M1 form: hand a checked diagnosis to a human.

M1 applies no fix, so nothing is verified and the outcome is ESCALATED with reason "unverified",
carrying the diagnosis and its evidence. Only the verify step (M2, T2.3) may ever set RESOLVED.
"""

import json

from responder.agent.deps import AgentDeps
from responder.agent.nodes.escalate import escalation_report
from responder.agent.state import AgentState, AgentUpdate
from responder.errors import AgentError
from responder.types import Outcome, ProposedAction


def finalize(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    diagnosis = state.diagnosis
    if diagnosis is None or diagnosis.proposed_fix is None:
        raise AgentError("finalize needs a checked diagnosis with a proposed fix")
    fix = describe_action(diagnosis.proposed_fix)
    detail = (
        f"{diagnosis.summary} Proposed fix, not applied: {fix}. "
        "This version does not apply fixes, so a human must review it and act."
    )
    report = escalation_report(state, "unverified", detail)
    return {"escalation": report, "outcome": Outcome.ESCALATED, "usage": deps.budget.usage}


def describe_action(action: ProposedAction) -> str:
    return f"{action.action.value} {json.dumps(action.params, sort_keys=True)}"
