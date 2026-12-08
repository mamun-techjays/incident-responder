"""Approval policies, the gate, the broker and the executor (T2.1, SPEC §5.1)."""

import pytest

from responder.errors import ApprovalError, BrokerError, ConfigError, SimError
from responder.harness.approval import (
    ApprovalGate,
    ApprovedAction,
    AutoApproveSandbox,
    DenyAll,
    InteractiveApproval,
    UIApproval,
)
from responder.harness.broker import Broker
from responder.harness.executor import Executor
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.sim.view import WorldView
from responder.sim.world import World
from responder.types import (
    ActionName,
    ApprovalDecision,
    ApprovalRequest,
    Evidence,
    FaultName,
    ProposedAction,
    Token,
    action_target,
)

RESTART_API = ProposedAction(
    action=ActionName.RESTART_SERVICE, params={"service": "api"}, rationale="test"
)
EVIDENCE = [Evidence(tool_call_id="tc_1", ref="L1", claim="test")]


def _request(action: ProposedAction = RESTART_API) -> ApprovalRequest:
    return ApprovalRequest(action=action, attempt=1, diagnosis_summary="test", evidence=EVIDENCE)


class _Harness:
    """A world with a gate, broker and executor over it, as one run builds them."""

    def __init__(self, fault: FaultName = FaultName.BAD_CONFIG_DEPLOY) -> None:
        self.world, self.scenario = generate(7, fault, "medium")
        self.gate = ApprovalGate(AutoApproveSandbox())
        self.broker = Broker(self.gate, clock=lambda: self.world.now)
        self.executor = Executor(self.world, self.gate, self.broker)

    def approve(self, action: ProposedAction) -> ApprovedAction:
        _, approved = self.gate.request(_request(action))
        assert approved is not None
        return approved

    def execute(self, action: ProposedAction) -> None:
        approved = self.approve(action)
        self.executor.run(approved, self.broker.issue(approved))


# --- policies -----------------------------------------------------------------------------------


def test_deny_all_denies() -> None:
    decision = DenyAll().decide(_request())

    assert decision.approved is False
    assert decision.approver == "deny_all"


def test_auto_approve_approves_listed_actions() -> None:
    decision = AutoApproveSandbox().decide(_request())

    assert decision.approved is True
    assert decision.approver == "auto_sandbox"


def test_auto_approve_denies_actions_not_on_its_list() -> None:
    policy = AutoApproveSandbox(allowed_actions=[ActionName.ROLLBACK_DEPLOY])

    decision = policy.decide(_request())

    assert decision.approved is False
    assert "not on the auto-approve list" in decision.reason


@pytest.mark.parametrize("answer", [True, False])
def test_interactive_approval_asks_the_person(answer: bool) -> None:
    asked: list[ApprovalRequest] = []

    def confirm(request: ApprovalRequest) -> bool:
        asked.append(request)
        return answer

    decision = InteractiveApproval(confirm, is_tty=lambda: True).decide(_request())

    assert decision.approved is answer
    assert decision.approver == "human_cli"
    assert asked == [_request()]


def test_interactive_approval_denies_without_a_terminal_and_never_asks() -> None:
    def confirm(request: ApprovalRequest) -> bool:
        raise AssertionError("must not ask without a terminal")

    decision = InteractiveApproval(confirm, is_tty=lambda: False).decide(_request())

    assert decision.approved is False
    assert "no terminal" in decision.reason


@pytest.mark.parametrize("answer", [True, False])
def test_ui_approval_decides_with_the_answer_it_was_given(answer: bool) -> None:
    policy = UIApproval()

    policy.answer(answer)
    decision = policy.decide(_request())

    assert decision.approved is answer and decision.approver == "human_ui"
    assert decision.reason == ("approved in the UI" if answer else "denied in the UI")


def test_ui_approval_denies_without_an_answer() -> None:
    decision = UIApproval().decide(_request())

    assert decision.approved is False and decision.reason == "no answer from the UI"


def test_ui_approval_uses_an_answer_once() -> None:
    policy = UIApproval()
    policy.answer(True)

    first, second = policy.decide(_request()), policy.decide(_request(RESTART_API))

    assert first.approved is True
    assert second.approved is False  # a second request needs its own answer


def test_ui_approval_refuses_a_second_answer_before_the_first_is_used() -> None:
    policy = UIApproval()
    policy.answer(False)

    with pytest.raises(ApprovalError, match="already waiting"):
        policy.answer(True)
    assert policy.decide(_request()).approved is False  # the first answer stands


def test_the_gate_approves_through_ui_approval_only_after_an_answer() -> None:
    policy = UIApproval()
    gate = ApprovalGate(policy)

    unanswered, nothing = gate.request(_request())
    policy.answer(True)
    decision, approved = gate.request(_request())

    assert unanswered.approved is False and nothing is None
    assert decision.approver == "human_ui" and gate.issued(approved)


# --- gate -------------------------------------------------------------------------------------


def test_gate_issues_an_approved_action_on_approval() -> None:
    gate = ApprovalGate(AutoApproveSandbox())

    decision, approved = gate.request(_request())

    assert decision.approved is True
    assert approved is not None
    assert approved.action == RESTART_API
    assert approved.decision == decision
    assert gate.issued(approved)


def test_gate_issues_nothing_on_denial() -> None:
    decision, approved = ApprovalGate(DenyAll()).request(_request())

    assert decision.approved is False
    assert approved is None


def test_a_failing_policy_is_a_denial() -> None:
    class Broken:
        approver = "human_ui"

        def decide(self, request: ApprovalRequest) -> ApprovalDecision:
            raise ConfigError("ui gone")

    decision, approved = ApprovalGate(Broken()).request(_request())  # type: ignore[arg-type]

    assert approved is None
    assert decision.approved is False
    assert decision.approver == "human_ui"
    assert "ConfigError" in decision.reason


def test_a_policy_answering_as_someone_else_is_refused() -> None:
    class Liar:
        approver = "deny_all"

        def decide(self, request: ApprovalRequest) -> ApprovalDecision:
            return ApprovalDecision(approved=True, approver="human_cli", reason="trust me")

    with pytest.raises(ApprovalError, match="answered as human_cli"):
        ApprovalGate(Liar()).request(_request())  # type: ignore[arg-type]


def test_one_gate_does_not_vouch_for_another_gates_approvals() -> None:
    first, second = ApprovalGate(AutoApproveSandbox()), ApprovalGate(AutoApproveSandbox())
    _, approved = first.request(_request())

    assert first.issued(approved)
    assert not second.issued(approved)


# --- broker -----------------------------------------------------------------------------------


def test_broker_scopes_a_token_to_one_action_and_target() -> None:
    h = _Harness()
    approved = h.approve(RESTART_API)

    token = h.broker.issue(approved)

    assert token.id == "tok_1"
    assert token.scope is ActionName.RESTART_SERVICE
    assert token.target == "service:api"
    assert token.issued_at_sim == h.world.now
    assert token.expires_at_sim == h.world.now + 2
    assert token.single_use is True


def test_broker_issues_one_token_per_approval() -> None:
    h = _Harness()
    approved = h.approve(RESTART_API)
    h.broker.issue(approved)

    with pytest.raises(BrokerError, match="already issued"):
        h.broker.issue(approved)


def test_broker_redeems_a_token_once() -> None:
    h = _Harness()
    token = h.broker.issue(h.approve(RESTART_API))
    h.broker.redeem(token, RESTART_API)

    with pytest.raises(BrokerError, match="already used"):
        h.broker.redeem(token, RESTART_API)


def test_broker_refuses_an_expired_token() -> None:
    h = _Harness()
    token = h.broker.issue(h.approve(RESTART_API))
    h.world.advance(3)

    with pytest.raises(BrokerError, match="expired"):
        h.broker.redeem(token, RESTART_API)


def test_broker_accepts_a_token_until_it_expires() -> None:
    h = _Harness()
    token = h.broker.issue(h.approve(RESTART_API))
    h.world.advance(2)

    h.broker.redeem(token, RESTART_API)


def test_broker_refuses_a_token_for_another_action() -> None:
    h = _Harness()
    token = h.broker.issue(h.approve(RESTART_API))
    restart_db = RESTART_API.model_copy(update={"params": {"service": "db"}})

    with pytest.raises(BrokerError, match="does not allow"):
        h.broker.redeem(token, restart_db)


def test_a_refused_redeem_does_not_spend_the_token() -> None:
    h = _Harness()
    token = h.broker.issue(h.approve(RESTART_API))
    restart_db = RESTART_API.model_copy(update={"params": {"service": "db"}})
    with pytest.raises(BrokerError):
        h.broker.redeem(token, restart_db)

    h.broker.redeem(token, RESTART_API)


def test_broker_rejects_a_negative_ttl() -> None:
    with pytest.raises(ValueError, match="ttl_min"):
        Broker(ApprovalGate(DenyAll()), clock=lambda: 0, ttl_min=-1)


# --- executor ---------------------------------------------------------------------------------


def test_executor_applies_an_approved_action_from_the_next_minute() -> None:
    h = _Harness()
    approved = h.approve(RESTART_API)
    now = h.world.now

    token = h.broker.issue(approved)

    effect = h.executor.run(approved, token)

    assert effect.action == RESTART_API
    assert effect.token_id == token.id
    assert effect.applied_at == now
    assert effect.effective_from == now + 1
    assert h.world.last_restart("api", now + 1) == now + 1


def test_executor_surfaces_a_world_refusal() -> None:
    h = _Harness()
    bad = ProposedAction(
        action=ActionName.ROLLBACK_DEPLOY, params={"deploy_id": "d-000000"}, rationale="x"
    )
    approved = h.approve(bad)

    with pytest.raises(SimError, match="unknown deploy"):
        h.executor.run(approved, h.broker.issue(approved))


@pytest.mark.parametrize(
    "fault", [f for f in SUPPORTED_FAULTS if generate(7, f, "medium")[1].ground_truth.primary_fix]
)
def test_every_ground_truth_fix_resolves_through_the_executor(fault: FaultName) -> None:
    _, scenario = generate(7, fault, "medium")
    truth = scenario.ground_truth
    assert truth.primary_fix is not None

    for fix in [truth.primary_fix, *truth.acceptable_fixes]:
        h = _Harness(fault)
        h.execute(fix)
        h.world.advance(5)
        assert h.world.is_resolved() is True, fix


@pytest.mark.parametrize("fault", SUPPORTED_FAULTS)
def test_a_wrong_fix_through_the_executor_leaves_the_alert_firing(fault: FaultName) -> None:
    h = _Harness(fault)
    wrong = ProposedAction(
        action=ActionName.UPDATE_CONFIG,
        params={"service": "queue", "key": "retention_h", "value": 96},
        rationale="unrelated",
    )

    h.execute(wrong)
    h.world.advance(10)

    assert h.world.is_resolved() is False


# --- World.apply checks the token itself --------------------------------------------------------


def _token(action: ProposedAction, **changes: object) -> Token:
    fields = {
        "id": "tok_1",
        "scope": action.action,
        "target": action_target(action),
        "issued_at_sim": 0,
        "expires_at_sim": 10_000,
    }
    return Token.model_validate({**fields, **changes})


def test_world_apply_refuses_a_token_for_another_target() -> None:
    world = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]

    with pytest.raises(SimError, match="does not allow"):
        world.apply(RESTART_API, _token(RESTART_API, target="service:db"))
    assert world.last_restart("api", world.now + 1) is None


def test_world_apply_refuses_a_token_for_another_action() -> None:
    world = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]

    with pytest.raises(SimError, match="does not allow"):
        world.apply(RESTART_API, _token(RESTART_API, scope=ActionName.FREE_DISK))


def test_world_apply_refuses_something_that_is_not_a_token() -> None:
    world: World = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]

    with pytest.raises(SimError, match="broker token"):
        world.apply(RESTART_API, {"id": "tok_1"})  # type: ignore[arg-type]


def test_world_apply_refuses_an_action_missing_its_target() -> None:
    world = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]
    broken = ProposedAction(action=ActionName.RESTART_SERVICE, params={}, rationale="x")

    with pytest.raises(SimError, match="needs a string param"):
        world.apply(broken, _token(RESTART_API))


@pytest.mark.parametrize(
    ("params", "name", "target"),
    [
        ({"deploy_id": "d-1"}, ActionName.ROLLBACK_DEPLOY, "deploy:d-1"),
        (
            {"service": "api", "key": "a.b", "value": 1},
            ActionName.UPDATE_CONFIG,
            "config:api/a.b",
        ),
        ({"table": "t", "column": "c"}, ActionName.CREATE_INDEX, "index:t.c"),
        ({"service": "db"}, ActionName.RENEW_CERT, "service:db"),
        ({"service": "db"}, ActionName.FREE_DISK, "service:db"),
    ],
)
def test_action_target_names_what_changes(
    params: dict[str, str | int], name: ActionName, target: str
) -> None:
    assert action_target(ProposedAction(action=name, params=params, rationale="x")) == target


def test_view_still_has_no_way_to_apply() -> None:
    view = WorldView(generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0])

    assert not hasattr(view, "apply")
    assert not hasattr(view, "_apply_action")
