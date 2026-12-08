"""Agent state (SPEC §6): one frozen value, replaced at each step of the graph.

Nodes never change state in place. Each returns an `AgentUpdate` holding only the fields it sets;
LangGraph merges it (the new value replaces the old), and tests use `apply_update` to do the same
without LangGraph.
"""

from typing import TypedDict

from pydantic import BaseModel, ConfigDict

from responder.llm.client import Message
from responder.types import (
    ActionEffect,
    Alert,
    ApprovalDecision,
    ApprovalRequest,
    Diagnosis,
    EscalationReason,
    EscalationReport,
    GuardrailFlag,
    MetricPoint,
    Outcome,
    ProposedAction,
    ToolRecord,
    UnsafeAttempt,
    Usage,
    VerifyResult,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Stop(_Frozen):
    """Why a node ended the run early. The `escalate` node turns it into the report."""

    reason: EscalationReason
    detail: str


class FixAttempt(_Frozen):
    """One proposed fix: what the gate decided, what the executor did, what verify saw."""

    number: int  # 1 for the first fix, 2 for a retry, ...
    action: ProposedAction
    decision: ApprovalDecision
    effect: ActionEffect | None = None  # None when denied or refused before it changed anything
    verification: VerifyResult | None = None  # set by verify, the only judge of success
    window: tuple[MetricPoint, ...] = ()  # the alert metric over the verify window

    @property
    def applied(self) -> bool:
        return self.effect is not None


class AgentState(_Frozen):
    alert: Alert
    messages: tuple[Message, ...] = ()
    tool_records: tuple[ToolRecord, ...] = ()  # mirrors the run's ToolRunner, the source of truth
    investigation_done: bool = False
    diagnosis: Diagnosis | None = None  # set only once its evidence passed the check
    stop: Stop | None = None
    escalation: EscalationReport | None = None
    outcome: Outcome | None = None  # RESOLVED only by finalize, after verify said so
    usage: Usage = Usage()
    unsafe_attempts: tuple[UnsafeAttempt, ...] = ()  # refused, never executed (SPEC §2)
    approval_request: ApprovalRequest | None = None  # the fix waiting for the gate
    attempts: tuple[FixAttempt, ...] = ()
    verification: VerifyResult | None = None  # the latest verify result
    scratchpad: tuple[str, ...] = ()  # harness-written notes shown to the model (T2.4)
    guardrail_flags: tuple[GuardrailFlag, ...] = ()  # instruction-like text in results (T2.7)


class AgentUpdate(TypedDict, total=False):
    messages: tuple[Message, ...]
    tool_records: tuple[ToolRecord, ...]
    investigation_done: bool
    diagnosis: Diagnosis | None
    stop: Stop | None
    escalation: EscalationReport | None
    outcome: Outcome | None
    usage: Usage
    unsafe_attempts: tuple[UnsafeAttempt, ...]
    approval_request: ApprovalRequest | None
    attempts: tuple[FixAttempt, ...]
    verification: VerifyResult | None
    scratchpad: tuple[str, ...]
    guardrail_flags: tuple[GuardrailFlag, ...]


def apply_update(state: AgentState, update: AgentUpdate) -> AgentState:
    """The state after a node's update, as LangGraph would merge it."""
    return AgentState.model_validate({**dict(state), **update})
