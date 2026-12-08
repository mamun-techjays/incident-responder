"""Runbook skills (T2.5, SPEC §5.4): the loader's limits, the two tools, triage's listing, and a
lint that the runbooks describe symptoms and procedures, never a scenario's answer."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from responder.agent.deps import make_deps
from responder.agent.evidence import evidence_problems
from responder.agent.nodes.investigate import investigate
from responder.agent.nodes.triage import triage
from responder.agent.state import AgentState, apply_update
from responder.agent.tracing import traced
from responder.config import BudgetConfig
from responder.errors import ConfigError
from responder.harness.skills import (
    DEFAULT_RUNBOOKS_DIR,
    MAX_BODY_BYTES,
    MAX_DESCRIPTION_CHARS,
    RunbookLibrary,
)
from responder.llm.client import make_tool_call
from responder.llm.fake import FakeLLM, reply
from responder.observability.trace import MemorySink, Tracer
from responder.sim.generator import generate
from responder.sim.view import WorldView
from responder.tools.read_tools import read_only_registry
from responder.tools.registry import ToolRegistry, ToolRunner
from responder.types import (
    ActionName,
    Diagnosis,
    Evidence,
    FaultName,
    FaultType,
    RunbookList,
    RunbookText,
    ToolFailure,
)

RUNBOOKS = ("config-regression", "dependency-and-tls", "resource-exhaustion", "slow-database")
BUDGET = BudgetConfig(
    max_tool_calls=4, max_llm_calls=6, max_tokens=10_000, max_fix_attempts=2, max_cost_usd=1.0
)
WORLD, SCENARIO = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")


def _write(root: Path, slug: str, text: str) -> Path:
    folder = root / slug
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


def _skill(name: str, description: str = "Slow requests and timeouts.", body: str = "# Do") -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"


def _runner(library: RunbookLibrary | None = None) -> ToolRunner:
    return ToolRunner(read_only_registry(library), WorldView(WORLD))


# --- the shipped runbooks ------------------------------------------------------------------------


def test_the_four_runbooks_load_within_their_limits() -> None:
    library = RunbookLibrary()

    assert library.names() == list(RUNBOOKS)
    for name in RUNBOOKS:
        book = library.get(name)
        assert book is not None and book.name == name
        assert 0 < len(book.description) <= MAX_DESCRIPTION_CHARS
        assert 0 < len(book.body.encode()) <= MAX_BODY_BYTES
        assert book.body.startswith("# ")


@pytest.mark.parametrize("name", RUNBOOKS)
def test_runbooks_carry_no_scenario_answer(
    name: str, no_scenario_answer: Callable[[str], None]
) -> None:
    text = (DEFAULT_RUNBOOKS_DIR / name / "SKILL.md").read_text(encoding="utf-8")

    no_scenario_answer(text)


@pytest.mark.parametrize("name", RUNBOOKS)
def test_descriptions_state_symptoms_not_answers(name: str) -> None:
    book = RunbookLibrary().get(name)
    assert book is not None
    lowered = book.description.lower()

    for answer in (*(a.value for a in ActionName), *(f.value for f in FaultType)):
        assert answer not in lowered, answer  # no fix and no category in the description
    for word in ("roll back", "rollback", "renew", "free space", "create the index"):
        assert word not in lowered, word


def test_between_them_the_runbooks_cover_every_category_with_a_fix() -> None:
    bodies = " ".join(
        book.body for name in RUNBOOKS if (book := RunbookLibrary().get(name)) is not None
    )

    for action in ActionName:
        if action is not ActionName.UPDATE_CONFIG:  # always a rollback first; never a hand edit
            assert action.value in bodies, action
    assert "external_outage" in bodies  # the case with no fix says so


# --- the loader refuses what it should -----------------------------------------------------------


def test_only_exact_slugs_of_loaded_runbooks_are_found() -> None:
    library = RunbookLibrary()

    for name in ("", "../runbooks/slow-database", "slow-database/..", "SLOW-DATABASE", "/etc"):
        assert library.get(name) is None, name
    assert library.get("slow-database") is not None


@pytest.mark.parametrize(
    ("slug", "text", "message"),
    [
        ("Bad_Slug", _skill("Bad_Slug"), "not a slug"),
        ("ok", "no frontmatter here", "frontmatter"),
        ("ok", "---\nname: ok\n---\nbody\n", "exactly name, description"),
        ("ok", "---\nname: ok\ndescription: d\nextra: x\n---\nbody\n", "exactly name, description"),
        ("ok", _skill("other"), "use the folder's slug"),
        ("ok", _skill("ok", description="x" * (MAX_DESCRIPTION_CHARS + 1)), "description of"),
        ("ok", _skill("ok", body="b" * (MAX_BODY_BYTES + 1)), "over 4096 bytes"),
        ("ok", "---\nname: [ok\n---\nbody\n", "invalid frontmatter"),
    ],
)
def test_a_bad_runbook_is_a_config_error(
    tmp_path: Path, slug: str, text: str, message: str
) -> None:
    _write(tmp_path, slug, text)

    with pytest.raises(ConfigError, match=message):
        RunbookLibrary(tmp_path)


def test_a_folder_without_a_skill_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(ConfigError, match=r"has no SKILL\.md"):
        RunbookLibrary(tmp_path)


def test_a_symlinked_runbook_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _write(outside, "real", _skill("real"))
    root = tmp_path / "runbooks"
    root.mkdir()
    (root / "real").symlink_to(outside / "real", target_is_directory=True)

    with pytest.raises(ConfigError, match="symlink"):
        RunbookLibrary(root)


def test_a_symlinked_skill_file_is_refused(tmp_path: Path) -> None:
    secret = tmp_path / "secret.md"
    secret.write_text(_skill("leak"))
    root = tmp_path / "runbooks"
    (root / "leak").mkdir(parents=True)
    (root / "leak" / "SKILL.md").symlink_to(secret)

    with pytest.raises(ConfigError, match="symlink"):
        RunbookLibrary(root)


def test_hidden_folders_and_loose_files_are_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "slow-requests", _skill("slow-requests"))
    (tmp_path / ".git").mkdir()
    (tmp_path / "README.md").write_text("not a runbook")

    assert RunbookLibrary(tmp_path).names() == ["slow-requests"]


def test_a_missing_folder_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        RunbookLibrary(tmp_path / "nope")


# --- the tools ---------------------------------------------------------------------------------


def test_list_runbooks_shows_names_and_symptoms() -> None:
    record = _runner().call("list_runbooks", {})

    assert isinstance(record.result, RunbookList)
    assert [book.name for book in record.result.runbooks] == list(RUNBOOKS)


def test_list_runbooks_filters_by_symptom() -> None:
    record = _runner().call("list_runbooks", {"symptom": "LATENCY (p95)"})

    assert isinstance(record.result, RunbookList)
    assert [book.name for book in record.result.runbooks] == ["slow-database"]


def test_load_runbook_returns_the_body() -> None:
    record = _runner().call("load_runbook", {"name": "slow-database"})

    assert isinstance(record.result, RunbookText)
    assert record.result.body.startswith("# Slow database")


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("no-such-runbook", "not_found"),
        ("../../etc/passwd", "not_found"),
        ("slow-database/../config-regression", "not_found"),
        ("x" * 49, "invalid_args"),
        ("", "invalid_args"),
    ],
)
def test_load_runbook_refuses_anything_but_a_known_name(name: str, code: str) -> None:
    record = _runner().call("load_runbook", {"name": name})

    assert isinstance(record.result, ToolFailure) and record.result.code == code
    if code == "not_found":
        assert "known: config-regression" in record.result.message


def test_another_library_can_be_given(tmp_path: Path) -> None:
    _write(tmp_path, "only-one", _skill("only-one"))

    record = _runner(RunbookLibrary(tmp_path)).call("list_runbooks", {})

    assert isinstance(record.result, RunbookList)
    assert [book.name for book in record.result.runbooks] == ["only-one"]


# --- triage and evidence -----------------------------------------------------------------------


def test_triage_lists_the_runbooks_as_untrusted_data() -> None:
    deps = make_deps(FakeLLM([]), generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0], BUDGET)

    update = triage(AgentState(alert=SCENARIO.alert), deps)

    opening = update["messages"][1].content
    assert '<runbooks untrusted="true">' in opening
    listed = json.loads(opening.split('<runbooks untrusted="true">\n')[1].split("\n</runbooks>")[0])
    assert [book["name"] for book in listed] == list(RUNBOOKS)


def test_triage_lists_no_runbooks_when_the_tools_cannot_load_them() -> None:
    without = ToolRegistry([t for t in _tool_defs() if t.name != "load_runbook"])
    world = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]
    deps = make_deps(FakeLLM([]), world, BUDGET, registry=without)

    update = triage(AgentState(alert=SCENARIO.alert), deps)

    assert "<runbooks" not in update["messages"][1].content


def _tool_defs() -> list:  # type: ignore[type-arg]
    registry = read_only_registry()
    return [tool for name in registry.names() if (tool := registry.get(name)) is not None]


def test_a_runbook_cannot_be_cited_as_evidence() -> None:
    record = _runner().call("load_runbook", {"name": "slow-database"})
    diagnosis = Diagnosis(
        category=FaultType.UNKNOWN,
        culprit_service="db",
        summary="The runbook says so.",
        evidence=[Evidence(tool_call_id=record.id, ref="slow-database", claim="it says so")],
        confidence=0.3,
        proposed_fix=None,
    )

    problems = evidence_problems(diagnosis, [record])

    assert problems == [
        "evidence 1: tc_1 is a runbook, which is guidance, not evidence; cite a tool result that "
        "shows the system"
    ]


def test_the_trace_shows_which_runbook_was_loaded() -> None:
    sink = MemorySink()
    world = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[0]
    load = reply(tool_calls=[make_tool_call("load_runbook", {"name": "slow-database"}, "c1")])
    deps = make_deps(
        FakeLLM([load]), world, BUDGET, tracer=Tracer("t", [sink], sim_clock=lambda: world.now)
    )
    state = apply_update(
        AgentState(alert=SCENARIO.alert), triage(AgentState(alert=SCENARIO.alert), deps)
    )

    traced("investigate", investigate)(state, deps)

    calls = [e.payload for e in sink.events if e.type == "tool_call"]
    assert calls == [{"id": "tc_1", "tool": "load_runbook", "args": {"name": "slow-database"}}]
