"""A run that pauses for a person's answer before each fix (T2.11, SPEC §5.1, ADR-0010).

`start_incident` is the UI's run: it stops before every approval with nothing decided, and
`resume` carries the answer to the approve step, which asks the gate as every run does. A paused
and answered run must end exactly as the same run with an auto-approver does.
"""

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import BaseModel

from responder.agent.graph import _SERDE
from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.errors import AgentError, ApprovalError, LLMError
from responder.harness.approval import ApprovalGate, ApprovalPolicy
from responder.incident import IncidentSession, run_incident, start_incident
from responder.llm.client import LLMClient, LLMResponse, Message
from responder.observability.trace import MemorySink, TraceEvent, read_trace
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.types import (
    ActionName,
    ApprovalDecision,
    ApprovalRequest,
    Approver,
    Diagnosis,
    FaultName,
    Outcome,
    ProposedAction,
    RunResult,
    ToolSpec,
    Usage,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
SEED = 5
FAULT = FaultName.BAD_CONFIG_DEPLOY


class WrongFirstFix:
    """The scripted model, except that its first fix restarts the blamed service.

    The restart clears no bad config, so verify fails and the agent proposes a second fix. With
    `fail_on_retry`, every model call after the first fix raises instead.
    """

    def __init__(self, *, fail_on_retry: bool = False) -> None:
        self._inner = scripted_llm()
        self._proposed = False
        self._fail = fail_on_retry

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self._check()
        return self._inner.complete(messages, tools, max_tokens=max_tokens)

    def complete_structured[T: BaseModel](
        self, messages: Sequence[Message], schema: type[T], *, max_tokens: int | None = None
    ) -> tuple[T, LLMResponse]:
        self._check()
        value, response = self._inner.complete_structured(messages, schema, max_tokens=max_tokens)
        if not self._proposed and isinstance(value, Diagnosis) and value.proposed_fix is not None:
            self._proposed = True
            restart = ProposedAction(
                action=ActionName.RESTART_SERVICE,
                params={"service": value.culprit_service},
                rationale="Restart it.",
            )
            value = value.model_copy(update={"proposed_fix": restart})
        return value, response

    def _check(self) -> None:
        if self._fail and self._proposed:
            raise LLMError("the model is down")


def _conforms(llm: WrongFirstFix) -> LLMClient:
    return llm


def _start(
    tmp_path: Path,
    llm: LLMClient | None = None,
    *,
    fault: FaultName = FAULT,
    sinks: Sequence[MemorySink] = (),
) -> IncidentSession:
    world, scenario = generate(SEED, fault, "medium")
    return start_incident(
        world,
        scenario,
        llm or scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path,
        sinks=sinks,
    )


def _types(events: Sequence[TraceEvent]) -> list[str]:
    return [event.type for event in events]


def _answer_all(session: IncidentSession, approved: bool) -> int:
    """Answer every request until the run ends; how many there were."""
    asked = 0
    while session.waiting is not None:
        asked += 1
        session.resume(approved)
    return asked


def test_a_ui_run_pauses_before_the_gate_decides(tmp_path: Path) -> None:
    sink = MemorySink()

    session = _start(tmp_path, sinks=[sink])

    request = session.waiting
    assert request is not None and request.attempt == 1
    assert session.result is None
    types = _types(sink.events)
    assert "approval" not in types and "action_executed" not in types and "run_end" not in types
    assert types[-1] == "node_exit" and sink.events[-1].payload["node"] == "propose"
    proposed = sink.events[-1].payload["update"]
    assert isinstance(proposed, dict)
    assert proposed["approval_request"] == request.model_dump(mode="json")
    start = sink.events[0]
    assert start.type == "run_start" and start.payload["approver"] == "human_ui"


def test_reading_a_paused_run_changes_nothing(tmp_path: Path) -> None:
    sink = MemorySink()
    session = _start(tmp_path, sinks=[sink])
    seen = len(sink.events)

    for _ in range(3):
        assert session.waiting is not None and session.result is None

    assert len(sink.events) == seen
    assert read_trace(tmp_path / f"{session.run_id}.jsonl") == sink.events


def test_approving_applies_the_fix_and_verify_resolves_it(tmp_path: Path) -> None:
    sink = MemorySink()
    session = _start(tmp_path, sinks=[sink])

    session.resume(True)

    assert session.waiting is None and session.result is not None
    result = session.result.result
    assert result.outcome is Outcome.RESOLVED
    assert result.verification is not None and result.verification.resolved
    [approval] = [e.payload for e in sink.events if e.type == "approval"]
    assert approval["decision"] == {
        "approved": True,
        "approver": "human_ui",
        "reason": "approved in the UI",
    }
    types = _types(sink.events)
    assert types.index("approval") < types.index("action_executed") < types.index("verify")
    assert types[-1] == "run_end"
    assert read_trace(Path(result.trace_path)) == sink.events


def test_denying_ends_escalated_with_nothing_applied(tmp_path: Path) -> None:
    sink = MemorySink()
    session = _start(tmp_path, sinks=[sink])

    session.resume(False)

    assert session.result is not None
    result = session.result.result
    assert result.outcome is Outcome.ESCALATED
    assert result.escalation is not None and result.escalation.reason == "denied"
    assert result.actions_applied == [] and result.verification is None
    [approval] = [e.payload for e in sink.events if e.type == "approval"]
    assert approval["decision"] == {
        "approved": False,
        "approver": "human_ui",
        "reason": "denied in the UI",
    }
    assert "action_executed" not in _types(sink.events)


def test_a_fix_that_fails_verify_pauses_again_for_the_retry(tmp_path: Path) -> None:
    sink = MemorySink()
    session = _start(tmp_path, WrongFirstFix(), sinks=[sink])
    first = session.waiting
    assert first is not None and first.action.action is ActionName.RESTART_SERVICE

    session.resume(True)

    second = session.waiting
    assert second is not None and second.attempt == 2
    assert second.action != first.action
    session.resume(True)
    assert session.result is not None
    assert session.result.result.outcome is Outcome.RESOLVED
    verified = [e.payload["result"] for e in sink.events if e.type == "verify"]
    assert [v["resolved"] for v in verified if isinstance(v, dict)] == [False, True]


def test_resume_is_refused_once_the_run_has_ended(tmp_path: Path) -> None:
    session = _start(tmp_path)
    session.resume(False)
    result = session.result

    with pytest.raises(AgentError, match="not waiting"):
        session.resume(True)
    assert session.result is result


def test_a_failure_after_an_answer_ends_the_trace_and_the_session(tmp_path: Path) -> None:
    sink = MemorySink()
    session = _start(tmp_path, WrongFirstFix(fail_on_retry=True), sinks=[sink])

    with pytest.raises(LLMError, match="the model is down"):
        session.resume(True)

    assert session.waiting is None and session.result is None
    end = sink.events[-1]
    assert end.type == "run_end"
    assert end.payload["error"] == {"type": "LLMError", "message": "the model is down"}
    with pytest.raises(AgentError, match="not waiting"):
        session.resume(True)


def test_time_spent_waiting_for_an_answer_is_not_run_time(tmp_path: Path) -> None:
    now = [0.0]
    world, scenario = generate(SEED, FAULT, "medium")
    session = start_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path,
        timer=lambda: now[0],
    )

    now[0] += 3600.0  # an hour at lunch before answering
    session.resume(True)

    assert session.result is not None
    assert session.result.result.usage.wall_seconds == 0.0


def _comparable(result: RunResult) -> dict[str, object]:
    """What the run did, without its id, its file or how long it took."""
    usage = result.usage.model_dump(exclude={"wall_seconds"})
    return result.model_dump(exclude={"run_id", "trace_path", "usage"}) | {"usage": usage}


class AnswerAsUI:
    """Gives the UI's answer without pausing, so a straight run can match a paused one exactly."""

    def __init__(self, approved: bool) -> None:
        self._approved = approved

    @property
    def approver(self) -> Approver:
        return "human_ui"

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        reason = "approved in the UI" if self._approved else "denied in the UI"
        return ApprovalDecision(approved=self._approved, approver=self.approver, reason=reason)


def _is_policy(policy: AnswerAsUI) -> ApprovalPolicy:
    return policy


@pytest.mark.parametrize("fault", SUPPORTED_FAULTS, ids=str)
@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
def test_a_paused_run_ends_as_the_same_run_without_pauses(
    tmp_path: Path, fault: FaultName, approved: bool
) -> None:
    paused_sink, straight_sink = MemorySink(), MemorySink()
    session = _start(tmp_path / "paused", fault=fault, sinks=[paused_sink])
    asked = _answer_all(session, approved)
    world, scenario = generate(SEED, fault, "medium")
    straight = run_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path / "straight",
        sinks=[straight_sink],
        approval=AnswerAsUI(approved),
    )

    assert session.result is not None
    assert _comparable(session.result.result) == _comparable(straight.result)
    assert session.result.state == straight.state
    assert _types(paused_sink.events) == _types(straight_sink.events)
    assert asked == _types(straight_sink.events).count("approval")


def test_a_resume_without_a_yes_or_no_approves_nothing(tmp_path: Path) -> None:
    sink = MemorySink()
    session = _start(tmp_path, sinks=[sink])

    with pytest.raises(AgentError, match="without a yes or no"):
        session.resume(1)  # type: ignore[arg-type]  # truthy, but not an answer

    types = _types(sink.events)
    assert "approval" not in types and "action_executed" not in types
    assert sink.events[-1].type == "run_end" and session.waiting is None


def test_a_failure_in_the_approve_step_ends_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = MemorySink()
    session = _start(tmp_path, sinks=[sink])

    def refuse(*args: object, **kwargs: object) -> object:
        raise ApprovalError("policy human_ui answered as auto_sandbox; refusing")

    monkeypatch.setattr(ApprovalGate, "request", refuse)
    with pytest.raises(ApprovalError, match="refusing"):
        session.resume(True)

    assert session.waiting is None and session.result is None
    assert sink.events[-1].type == "run_end"
    with pytest.raises(AgentError, match="not waiting"):
        session.resume(True)  # the trace is closed: nothing may write to it again


class Foreign(BaseModel):
    """A type the agent state is not made of."""

    note: str = "x"


def test_a_checkpoint_reads_back_only_the_types_the_state_is_made_of() -> None:
    state_value = Usage(tool_calls=3)

    foreign = _SERDE.loads_typed(_SERDE.dumps_typed(Foreign()))
    own = _SERDE.loads_typed(_SERDE.dumps_typed(state_value))

    assert foreign == {"note": "x"} and not isinstance(foreign, Foreign)  # plain data only
    assert own == state_value and isinstance(own, Usage)
