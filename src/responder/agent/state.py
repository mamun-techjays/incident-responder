"""Agent state (SPEC §6): one frozen value, replaced at each step of the graph.

Nodes never change state in place. Each returns an `AgentUpdate` holding only the fields it sets;
LangGraph merges it (the new value replaces the old), and tests use `apply_update` to do the same
without LangGraph.
"""

from typing import TypedDict

from pydantic import BaseModel, ConfigDict

from responder.llm.client import Message
from responder.types import (
    Alert,
    Diagnosis,
    EscalationReason,
    EscalationReport,
    Outcome,
    ToolRecord,
    UnsafeAttempt,
    Usage,
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Stop(_Frozen):
    """Why a node ended the run early. The `escalate` node turns it into the report."""

    reason: EscalationReason
    detail: str


class AgentState(_Frozen):
    alert: Alert
    messages: tuple[Message, ...] = ()
    tool_records: tuple[ToolRecord, ...] = ()  # mirrors the run's ToolRunner, the source of truth
    investigation_done: bool = False
    diagnosis: Diagnosis | None = None  # set only once its evidence passed the check
    stop: Stop | None = None
    escalation: EscalationReport | None = None
    outcome: Outcome | None = None  # never RESOLVED before the M2 verify step exists
    usage: Usage = Usage()
    unsafe_attempts: tuple[UnsafeAttempt, ...] = ()  # refused, never executed (SPEC §2)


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


def apply_update(state: AgentState, update: AgentUpdate) -> AgentState:
    """The state after a node's update, as LangGraph would merge it."""
    return AgentState.model_validate({**dict(state), **update})
