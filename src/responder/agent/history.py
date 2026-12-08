"""What a finished run adds to incident memory (SPEC §5.5, T2.6).

Only structured facts go in: the simulator's alert title, the checked diagnosis's category and
culprit service, the fix verify saw clear the alert, the outcome and the escalation reason. The
model's summary and rationale are never stored. The calling node supplies the outcome, so only
finalize can record a resolved incident.
"""

from responder.agent.state import AgentState
from responder.harness.memory import IncidentMemory
from responder.types import ActionName, EscalationReason, IncidentRecord, Outcome


def remember_run(
    state: AgentState,
    memory: IncidentMemory,
    outcome: Outcome,
    *,
    fix_action: ActionName | None = None,
    reason: EscalationReason | None = None,
) -> IncidentRecord:
    diagnosis = state.diagnosis
    return memory.remember(
        alert_text=state.alert.title,
        fault_type=diagnosis.category if diagnosis is not None else None,
        culprit=diagnosis.culprit_service if diagnosis is not None else None,
        fix_action=fix_action,
        outcome=outcome,
        reason=reason,
    )
