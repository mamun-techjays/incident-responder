"""escalate (SPEC B4): hand the incident to a human with what was tried and why the run stopped.

Escalation is a valid, scored outcome, not a crash. Evidence is included only from a diagnosis
that passed the evidence check. The escalated incident is added to memory (T2.6).
"""

import json
from collections.abc import Sequence
from typing import Final

from responder.agent.deps import AgentDeps
from responder.agent.history import remember_run
from responder.agent.nodes.finalize import describe_action
from responder.agent.state import AgentState, AgentUpdate, FixAttempt
from responder.errors import AgentError
from responder.types import EscalationReason, EscalationReport, Outcome, ToolFailure, ToolRecord

_MAX_STEP_CHARS: Final = 200
_HEADLINES: Final[dict[EscalationReason, str]] = {
    "budget": "The run stopped at a budget limit:",
    "denied": "The proposed fix was denied:",
    "unverified": "The fix did not clear the alert:",
    "unknown_cause": "No cause could be established:",
    "guardrail": "A safety check stopped the run:",
    "external_cause": "The cause is outside our system:",
}


def escalate(state: AgentState, deps: AgentDeps) -> AgentUpdate:
    if state.stop is None:
        raise AgentError("escalate was reached without a reason to stop")
    report = escalation_report(state, state.stop.reason, state.stop.detail)
    remember_run(state, deps.memory, Outcome.ESCALATED, reason=state.stop.reason)
    return {"escalation": report, "outcome": Outcome.ESCALATED, "usage": deps.budget.usage}


def escalation_report(state: AgentState, reason: EscalationReason, detail: str) -> EscalationReport:
    return EscalationReport(
        reason=reason,
        tried=[*tried_steps(state.tool_records), *attempt_steps(state.attempts)],
        evidence=list(state.diagnosis.evidence) if state.diagnosis is not None else [],
        summary=f"{_HEADLINES[reason]} {detail}",
    )


def tried_steps(records: Sequence[ToolRecord]) -> list[str]:
    """One line per tool call: `tc_3 get_deploy {"deploy_id":"d-1a2b3c"}`, plus any failure."""
    steps = []
    for record in records:
        step = f"{record.id} {record.tool} {json.dumps(record.args, separators=(',', ':'))}"
        if isinstance(record.result, ToolFailure):
            step += f" -> failed ({record.result.code})"
        steps.append(step[:_MAX_STEP_CHARS])
    return steps


def attempt_steps(attempts: Sequence[FixAttempt]) -> list[str]:
    """One line per fix attempt: what was proposed, who decided, and what verify saw."""
    steps = []
    for attempt in attempts:
        step = f"fix {attempt.number} {describe_action(attempt.action)} -> "
        verification = attempt.verification
        if not attempt.decision.approved:
            step += f"denied by {attempt.decision.approver}"
        elif verification is not None:
            verdict = "cleared" if verification.resolved else "did not clear"
            step += (
                f"applied, alert {verdict} ({verification.metric} "
                f"{verification.value_before:g} -> {verification.value_after:g})"
            )
        elif attempt.applied:
            step += "applied, not verified"
        else:
            step += f"approved by {attempt.decision.approver}, not applied"
        steps.append(step[:_MAX_STEP_CHARS])
    return steps
