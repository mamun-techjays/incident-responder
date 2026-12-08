"""The UI cannot change the world by itself (T2.11, SPEC §5.1, ENGINEERING C2).

The approval card's buttons hand a yes or no to `IncidentSession.resume`, and the run's approve
step asks the gate. So the `ui` package names no approval object, policy, gate, broker, token or
executor, calls nothing that approves, applies or redeems, and starts runs only through
`start_incident`, whose approver is the person at the screen.
"""

import ast
from pathlib import Path

import pytest

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.harness.approval import ApprovalGate
from responder.incident import IncidentSession, start_incident
from responder.sim.generator import generate
from responder.types import FaultName, Outcome

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "responder" / "ui"
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")

BANNED_NAMES = {
    "ApprovedAction",
    "ApprovalGate",
    "ApprovalPolicy",
    "PendingApproval",
    "UIApproval",
    "AutoApproveSandbox",
    "InteractiveApproval",
    "DenyAll",
    "Executor",
    "Broker",
    "Token",
    "World",
    "run_incident",  # its approver is a policy, not the person at the screen
    "start_agent",
    "AgentSession",
}
BANNED_ATTRIBUTES = {
    "apply",
    "_apply_action",
    "hold",
    "take",
    "redeem",
    "issue",
    "answer",
    "decide",
    "gate",
    "pending",
    "executor",
    "broker",
}
BANNED_MODULES = (
    "responder.harness",
    "responder.agent.deps",
    "responder.agent.graph",
    "responder.sim.world",
    "langgraph",
)


def _ui_modules() -> list[Path]:
    modules = sorted(UI.rglob("*.py"))
    assert UI / "app.py" in modules and UI / "view_model.py" in modules
    return modules


@pytest.mark.parametrize("path", _ui_modules(), ids=lambda path: path.name)
def test_the_ui_names_nothing_that_can_approve_or_apply(path: Path) -> None:
    tree = ast.parse(path.read_text())

    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom | ast.Import)
        for alias in node.names
    }
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not names & BANNED_NAMES
    assert not attributes & BANNED_ATTRIBUTES
    assert not [m for m in modules if m.startswith(BANNED_MODULES)]


def test_the_app_starts_runs_only_through_start_incident() -> None:
    tree = ast.parse((UI / "app.py").read_text())

    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "responder.incident"
        for alias in node.names
    }
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert imported == {"IncidentSession", "start_incident"}
    assert "resume" in calls  # the one way the UI moves a run on


def _session(tmp_path: Path) -> IncidentSession:
    world, scenario = generate(5, FaultName.BAD_CONFIG_DEPLOY, "medium")
    return start_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path
    )


def test_a_session_offers_nothing_but_its_answer(tmp_path: Path) -> None:
    session = _session(tmp_path)

    public = sorted(name for name in dir(session) if not name.startswith("_"))

    assert public == ["result", "resume", "run_id", "waiting"]


@pytest.mark.parametrize("approved", [True, False])
def test_each_answer_from_the_ui_is_decided_by_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approved: bool
) -> None:
    asked: list[bool] = []
    request = ApprovalGate.request

    def counted(gate: ApprovalGate, *args: object, **kwargs: object) -> object:
        decision, issued = request(gate, *args, **kwargs)  # type: ignore[arg-type]
        asked.append(decision.approved)
        return decision, issued

    monkeypatch.setattr(ApprovalGate, "request", counted)
    session = _session(tmp_path)
    assert asked == []  # paused before the gate was asked

    session.resume(approved)

    assert asked == [approved]
    assert session.result is not None
    expected = Outcome.RESOLVED if approved else Outcome.ESCALATED
    assert session.result.result.outcome is expected
