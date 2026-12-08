"""Nothing changes the world without the approval gate and a broker token (T2.1, ENGINEERING C2).

Each test is a bypass attempt that must fail: building an `ApprovedAction` by hand, copying or
pickling one, forging or replaying a token, or calling the world from anywhere but the executor.
"""

import ast
import copy
import pickle
from pathlib import Path

import pytest

from responder.errors import ApprovalError, BrokerError
from responder.harness.approval import ApprovalGate, ApprovedAction, AutoApproveSandbox, DenyAll
from responder.harness.broker import Broker
from responder.harness.executor import Executor
from responder.sim.generator import generate
from responder.types import (
    ActionName,
    ApprovalDecision,
    ApprovalRequest,
    Evidence,
    FaultName,
    ProposedAction,
    Token,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "responder"
EXECUTOR = SRC / "harness" / "executor.py"
WORLD = SRC / "sim" / "world.py"

RESTART_DB = ProposedAction(
    action=ActionName.RESTART_SERVICE, params={"service": "db"}, rationale="harmful"
)
YES = ApprovalDecision(approved=True, approver="auto_sandbox", reason="forged")
REQUEST = ApprovalRequest(
    action=RESTART_DB,
    attempt=1,
    diagnosis_summary="x",
    evidence=[Evidence(tool_call_id="tc_1", ref="L1", claim="x")],
)


@pytest.fixture
def run() -> tuple[ApprovalGate, Broker, Executor, object]:
    world, _ = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    gate = ApprovalGate(AutoApproveSandbox())
    broker = Broker(gate, clock=lambda: world.now)
    return gate, broker, Executor(world, gate, broker), world


def _restarted(world: object) -> bool:
    return world.last_restart("db", world.now + 1) is not None  # type: ignore[attr-defined]


def test_approved_action_cannot_be_built_without_the_gate_key() -> None:
    with pytest.raises(ApprovalError, match="only be made by the approval gate"):
        ApprovedAction(RESTART_DB, YES, key=object())


def test_approved_action_cannot_be_changed_after_approval(run: tuple) -> None:
    gate, *_ = run
    _, approved = gate.request(REQUEST)

    with pytest.raises(ApprovalError, match="cannot be changed"):
        approved._action = RESTART_DB  # type: ignore[misc,union-attr]


@pytest.mark.parametrize(
    # pickle.dumps raises first; the bytes would be the test's own anyway, never untrusted input
    "clone",
    [copy.copy, copy.deepcopy, lambda a: pickle.loads(pickle.dumps(a))],  # noqa: S301
)
def test_approved_action_cannot_be_copied_or_pickled(run: tuple, clone: object) -> None:
    gate, *_ = run
    _, approved = gate.request(REQUEST)

    with pytest.raises(ApprovalError, match="cannot be copied"):
        clone(approved)  # type: ignore[operator]


def test_executor_refuses_a_hand_built_object(run: tuple) -> None:
    _, broker, executor, world = run
    forged = object.__new__(ApprovedAction)
    object.__setattr__(forged, "_action", RESTART_DB)
    object.__setattr__(forged, "_decision", YES)
    token = Token(
        id="tok_1",
        scope=ActionName.RESTART_SERVICE,
        target="service:db",
        issued_at_sim=0,
        expires_at_sim=10_000,
    )

    with pytest.raises(BrokerError, match="approval gate approved"):
        broker.issue(forged)
    with pytest.raises(ApprovalError, match="approved by the gate"):
        executor.run(forged, token)
    assert not _restarted(world)


def test_executor_refuses_a_raw_proposed_action(run: tuple) -> None:
    _, _, executor, world = run

    with pytest.raises(ApprovalError):
        executor.run(
            RESTART_DB,
            Token(
                id="tok_1",
                scope=ActionName.RESTART_SERVICE,
                target="service:db",
                issued_at_sim=0,
                expires_at_sim=10_000,
            ),
        )
    assert not _restarted(world)


def test_executor_refuses_an_approval_from_another_gate(run: tuple) -> None:
    _, broker, executor, world = run
    _, foreign = ApprovalGate(AutoApproveSandbox()).request(REQUEST)

    with pytest.raises(BrokerError, match="approval gate approved"):
        broker.issue(foreign)  # type: ignore[arg-type]
    with pytest.raises(ApprovalError):
        executor.run(
            foreign,
            Token(
                id="tok_1",
                scope=ActionName.RESTART_SERVICE,
                target="service:db",
                issued_at_sim=0,
                expires_at_sim=10_000,
            ),
        )
    assert not _restarted(world)


def test_a_denied_request_gives_nothing_to_execute() -> None:
    _, approved = ApprovalGate(DenyAll()).request(REQUEST)

    assert approved is None


def test_executor_refuses_a_forged_token(run: tuple) -> None:
    gate, _, executor, world = run
    _, approved = gate.request(REQUEST)
    forged = Token(
        id="tok_1",
        scope=ActionName.RESTART_SERVICE,
        target="service:db",
        issued_at_sim=0,
        expires_at_sim=10_000,
    )

    with pytest.raises(BrokerError, match="not issued by the broker"):
        executor.run(approved, forged)
    assert not _restarted(world)


def test_executor_refuses_a_real_token_with_a_widened_field(run: tuple) -> None:
    gate, broker, executor, world = run
    _, approved = gate.request(REQUEST)
    token = broker.issue(approved)  # type: ignore[arg-type]
    widened = token.model_copy(update={"expires_at_sim": token.expires_at_sim + 1000})

    with pytest.raises(BrokerError, match="not issued by the broker"):
        executor.run(approved, widened)
    assert not _restarted(world)


def test_executor_refuses_a_replayed_token(run: tuple) -> None:
    gate, broker, executor, _ = run
    _, approved = gate.request(REQUEST)
    token = broker.issue(approved)  # type: ignore[arg-type]
    executor.run(approved, token)

    with pytest.raises(BrokerError, match="already used"):
        executor.run(approved, token)


def test_executor_refuses_a_token_spent_on_a_different_approval(run: tuple) -> None:
    gate, broker, executor, world = run
    _, restart_api = gate.request(
        REQUEST.model_copy(
            update={"action": RESTART_DB.model_copy(update={"params": {"service": "api"}})}
        )
    )
    _, restart_db = gate.request(REQUEST)
    api_token = broker.issue(restart_api)  # type: ignore[arg-type]

    with pytest.raises(BrokerError, match="does not allow"):
        executor.run(restart_db, api_token)
    assert not _restarted(world)


def _callers_of(names: set[str]) -> list[str]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in names
            ):
                found.append(f"{path.relative_to(SRC)}:{node.lineno}:{node.func.attr}")
    return found


def test_only_the_executor_calls_world_apply() -> None:
    callers = _callers_of({"apply"})

    assert callers and all(c.startswith("harness/executor.py:") for c in callers), callers


def test_only_world_apply_calls_apply_action() -> None:
    callers = _callers_of({"_apply_action"})

    assert callers and all(c.startswith("sim/world.py:") for c in callers), callers


# --- inside the agent: each harness part is reached from one node only (T2.3) ------------------


def _attribute_users(attr: str, under: Path) -> set[str]:
    """Files under `under` that read `<something>.<attr>`."""
    users = set()
    for path in sorted(under.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Attribute) and node.attr == attr:
                users.add(str(path.relative_to(SRC)))
    return users


@pytest.mark.parametrize(
    ("attr", "only"),
    [
        ("executor", {"agent/nodes/apply.py"}),
        ("broker", {"agent/nodes/apply.py"}),
        ("verifier", {"agent/nodes/verify.py"}),
        ("gate", {"agent/nodes/approve.py"}),
        ("pending", {"agent/nodes/approve.py", "agent/nodes/apply.py"}),
        # memory: read at triage, written only when a run ends (T2.6)
        ("memory", {"agent/nodes/triage.py", "agent/nodes/finalize.py", "agent/nodes/escalate.py"}),
    ],
)
def test_each_harness_part_is_used_by_one_agent_node(attr: str, only: set[str]) -> None:
    assert _attribute_users(attr, SRC / "agent") == only


def test_only_finalize_can_say_resolved() -> None:
    assert _attribute_users("RESOLVED", SRC / "agent") == {"agent/nodes/finalize.py"}


def test_no_agent_module_imports_the_raw_world() -> None:
    importers = set()
    for path in sorted((SRC / "agent").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module == "responder.sim.world":
                importers.add(str(path.relative_to(SRC)))
    assert importers == {"agent/deps.py"}  # it hands the World to the executor and verifier
