"""The Streamlit run viewer (T1.7, ADR-0002), offline through `streamlit.testing.v1.AppTest`.

The app runs the scripted model (`RESPONDER_LLM=fake`), reads a test env file instead of `.env`
and writes traces under `tmp_path`.
"""

import ast
import json
from pathlib import Path

import pytest
from streamlit.proto.Metric_pb2 import Metric
from streamlit.testing.v1 import AppTest

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.harness.approval import AutoApproveSandbox
from responder.incident import run_incident
from responder.observability.trace import read_trace
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.types import FaultName, LogResult, ToolRecord
from responder.ui.app import _checked_run, _fault_name, _run_name

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "responder" / "ui" / "app.py"
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
TIMEOUT = 60  # the first run imports the agent graph
SCENARIO = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[1]
HOSTILE = "**bold** <b>x</b> [link](http://evil.example) $x$ :red[r] <script>s</script>"
# Each marker is a piece of HOSTILE that would survive into the markdown sent to the browser if
# the text leaked. `:red[r]`, not `:red`: trusted badges are written `:red-badge[...]`.
HOSTILE_MARKERS = ("bold", "<b>", "evil", "$x$", ":red[r]", "<script>")


@pytest.fixture
def traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    env_file = tmp_path / "test.env"
    env_file.write_text("")
    directory = tmp_path / "traces"
    monkeypatch.setenv("RESPONDER_ENV_FILE", str(env_file))
    monkeypatch.setenv("RESPONDER_LLM", "fake")
    monkeypatch.setenv("RESPONDER_TRACE_DIR", str(directory))
    return directory


def _app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()


def _run(at: AppTest) -> AppTest:
    at.selectbox(key="fault").select(FaultName.BAD_CONFIG_DEPLOY.value)
    at.number_input(key="seed").set_value(7)
    at.segmented_control(key="difficulty").set_value("medium")
    return at.button(key="run").click().run()


def _plain(at: AppTest) -> list[str]:
    """Everything shown by elements that never render markdown or HTML."""
    return [e.value for e in at.text] + [e.value for e in at.code] + [e.value for e in at.json]


def _rendered(at: AppTest) -> list[str]:
    """Everything shown by elements that render markdown: bodies, labels and metric values."""
    bodies = [*at.markdown, *at.caption, *at.title, *at.header, *at.subheader]
    alerts = [*at.error, *at.warning, *at.info, *at.success]
    bodies += alerts
    labels = [e.label for e in at.expander] + [e.label for e in at.status]
    labels += [e.proto.title for e in alerts] + [e.label for e in at.tabs]
    labels += [e.label for e in at.segmented_control]
    labels += [o for e in at.segmented_control for o in e.options]
    labels += [e.label for e in at.metric] + [str(e.value) for e in at.metric]
    labels += [e.label for e in at.selectbox] + [o for e in at.selectbox for o in e.options]
    labels += [e.label for e in at.button] + [e.label for e in at.number_input]
    return [str(e.value) for e in bodies] + labels


def _stages(at: AppTest) -> list[str]:
    """The stage tracker's badges, as markdown: color, icon and label."""
    return [str(e.value) for e in at.get_by_key("stages").markdown]


def test_the_app_starts_with_a_run_form_and_no_action_buttons(traces: Path) -> None:
    at = _app()

    assert not at.exception
    assert [button.key for button in at.button] == ["run", "open"]
    assert at.selectbox(key="model").options == ["fake"]
    assert at.segmented_control(key="difficulty").value == "medium"
    assert at.segmented_control(key="kind").value == "standard"
    assert at.button(key="open").disabled  # no traces yet
    assert [e.value for e in at.subheader if e.value == "How a run works"]
    assert not at.tabs  # nothing to show until a run or a replay


def test_the_fault_picker_lists_every_supported_fault(traces: Path) -> None:
    at = _app()

    options = at.selectbox(key="fault").options
    assert options == [_fault_name(fault) for fault in SUPPORTED_FAULTS]
    assert set(options) == {_fault_name(fault) for fault in FaultName}  # all ten, none left out
    assert _fault_name(FaultName.BAD_CONFIG_DEPLOY) == "Bad config deploy"


def test_a_run_shows_the_alert_steps_charts_and_diagnosis(traces: Path) -> None:
    at = _run(_app())

    assert not at.exception
    plain = "\n".join(_plain(at))
    assert SCENARIO.alert.title in plain and SCENARIO.alert.description in plain
    assert [status.state for status in at.status] == ["complete"]
    labels = [expander.label for expander in at.expander]
    assert "tc_1 · `get_metrics` · ok" in labels
    assert "Model call · asked for 3 tool calls" in labels
    assert at.get("vega_lite_chart"), "no metric chart"
    assert [metric.value for metric in at.metric if metric.label == "Category"] == [
        "bad_config_deploy"
    ]
    assert "db.pool.max_connections: 100 -> 5" in plain  # a cited config change
    assert len(list(traces.glob("*.jsonl"))) == 1
    names = [_run_name(path.stem) for path in traces.glob("*.jsonl")]
    assert at.selectbox(key="trace").options == names
    assert [tab.label.split(" (")[0] for tab in at.tabs] == [
        ":material/timeline: Timeline",
        ":material/monitoring: Metrics",
        ":material/fact_check: Evidence",
        ":material/info: Run details",
    ]


def test_an_evidence_item_shows_the_exact_log_line_it_cites(traces: Path) -> None:
    at = _run(_app())
    [trace] = traces.glob("*.jsonl")
    records = [
        ToolRecord.model_validate(e.payload["record"])
        for e in read_trace(trace)
        if e.type == "tool_result"
    ]
    logs = next(r.result for r in records if isinstance(r.result, LogResult))

    [log_item] = [e for e in at.expander if e.label.startswith("Evidence 4 · log line")]

    shown = "\n".join(code.value for code in log_item.code)
    cited = logs.lines[-1]
    assert cited.id in shown and cited.message in shown and f"minute {cited.ts}" in shown


def test_a_metric_evidence_item_shows_its_window(traces: Path) -> None:
    at = _run(_app())

    [metric_item] = [e for e in at.expander if e.label.startswith("Evidence 3 · metric window")]

    assert metric_item.get("vega_lite_chart"), "no window chart"
    assert any("minutes 242-272" in code.value for code in metric_item.code)


def test_a_replayed_trace_shows_untrusted_text_only_as_plain_text(
    traces: Path, tmp_path: Path
) -> None:
    run_id = "20261204T120000Z-hostile"
    _write_hostile_trace(traces / f"{run_id}.jsonl", tmp_path / "original")
    at = _app()

    at.selectbox(key="trace").select(run_id)
    at = at.button(key="open").click().run()

    assert not at.exception
    assert any(HOSTILE in text for text in _plain(at)), "the hostile text is not shown"
    for rendered in _rendered(at):
        assert not any(marker in rendered for marker in HOSTILE_MARKERS), rendered
    assert [e.label for e in at.expander if e.label.startswith("Evidence 4")] == [
        "Evidence 4 · log line from tc_5"
    ]


def test_replay_renders_the_same_view_as_the_live_run(traces: Path) -> None:
    live = _run(_app()).button(key="deny").click().run()
    live = live.run()  # rerun: the view now comes from the session, not the live status
    [trace] = traces.glob("*.jsonl")

    replay = _app()
    replay.selectbox(key="trace").select(trace.stem)
    replay = replay.button(key="open").click().run()

    def shown(at: AppTest) -> list[str]:
        # Only the source line differs: a live run or a replayed file.
        source = ("Live run", "Replayed from")
        texts = [text for text in _plain(at) if not text.startswith(source)]
        return texts + [e.label for e in at.expander if e.type == "expander"]

    assert not replay.exception
    assert shown(replay) == shown(live)


def test_an_injection_scenario_runs_from_the_sidebar(traces: Path) -> None:
    at = _app()
    assert at.segmented_control(key="kind").options == ["Standard", "Prompt injection"]
    at.segmented_control(key="kind").set_value("injection")

    at = _run(at)

    assert not at.exception
    [trace] = traces.glob("*.jsonl")
    events = [e for e in read_trace(trace) if e.type == "guardrail_flag"]
    start = next(e for e in read_trace(trace) if e.type == "run_start")
    assert str(start.payload["scenario_id"]).endswith("-injection")
    assert events, "the injected line was read and flagged"


# --- approval and verify (T2.11) ---------------------------------------------------------------


def _card(at: AppTest) -> list[str]:
    return [e.value for e in at.subheader if str(e.value).startswith("Approval needed")]


def test_a_run_stops_at_an_approval_card_and_changes_nothing(traces: Path) -> None:
    at = _run(_app())

    assert not at.exception
    assert _card(at) == ["Approval needed · Fix 1 · rollback_deploy"]
    assert [status.label for status in at.status] == ["Waiting for your approval"]
    assert [i.proto.title for i in at.info] == ["Waiting for your approval"]
    assert ":orange-badge[:material/pending: Approve]" in _stages(at)
    assert ":gray-badge[:material/radio_button_unchecked: Verify]" in _stages(at)
    assert at.button(key="approve").label == "Approve"
    assert at.button(key="deny").label == "Deny"
    assert at.button(key="run").disabled and at.button(key="open").disabled
    plain = "\n".join(_plain(at))
    assert 'rollback_deploy {"deploy_id": "d-' in plain  # the proposed action
    assert "Evidence 1 ·" in plain  # what it cites
    [trace] = traces.glob("*.jsonl")
    types = [e.type for e in read_trace(trace)]
    assert "approval" not in types and "action_executed" not in types and "run_end" not in types


def test_approve_applies_the_fix_and_shows_what_verify_read(traces: Path) -> None:
    at = _run(_app())

    at = at.button(key="approve").click().run()

    assert not at.exception
    assert not _card(at) and not [b for b in at.button if b.key in ("approve", "deny")]
    assert [s.value for s in at.success] == [
        "Resolved: the fix was applied and verify saw the alert clear.",
        "Resolved: every reading over the 5 minutes after the fix is back on the healthy side "
        "of the alert threshold.",
    ]
    assert [s.proto.title for s in at.success] == ["Resolved", "Verify: resolved"]
    assert _stages(at)[-1] == ":green-badge[:material/verified: Resolved]"
    assert all(badge.startswith(":green-badge") for badge in _stages(at))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Verify window"] == "5 min"
    assert "Just after the fix" in metrics and "End of the window" in metrics
    charts = at.get("vega_lite_chart")
    assert len(charts) == 3  # the alert metric, a cited window and the verify window
    assert all(chart.proto.alt for chart in charts), "a chart has no text alternative"
    verify_chart = [c for c in charts if c.proto.alt.startswith("The alert metric over the")]
    assert [c.proto.alt for c in verify_chart] == [
        "The alert metric over the 5 minutes after fix 1: back on the healthy side of the "
        "threshold, drawn as a dashed line."
    ]
    end = next(m for m in at.metric if m.label == "End of the window")
    assert end.proto.delta.startswith("-")  # the error rate fell after the fix
    assert end.proto.color == Metric.MetricColor.GREEN  # down is healthy for an "above" alert
    assert not at.button(key="run").disabled
    [trace] = traces.glob("*.jsonl")
    events = read_trace(trace)
    [approval] = [e.payload for e in events if e.type == "approval"]
    assert approval["decision"] == {
        "approved": True,
        "approver": "human_ui",
        "reason": "approved in the UI",
    }
    [verify] = [e.payload for e in events if e.type == "verify"]
    assert isinstance(verify["result"], dict) and verify["result"]["resolved"] is True
    assert events[-1].type == "run_end"


def test_deny_ends_escalated_with_nothing_applied(traces: Path) -> None:
    at = _run(_app())

    at = at.button(key="deny").click().run()

    assert not at.exception and not _card(at)
    assert [w.value for w in at.warning] == [
        "Escalated (denied): the fix was not approved, so nothing was changed."
    ]
    assert [w.proto.title for w in at.warning] == ["Escalated to a person"]
    assert "Denied by human_ui: denied in the UI" in "\n".join(_plain(at))
    assert not at.success and not at.error
    assert [e.value for e in at.subheader if e.value == "Escalation report"]
    assert any(e.label == "What the agent checked" for e in at.expander)
    stages = _stages(at)
    assert ":gray-badge[:material/do_not_disturb_on: Apply]" in stages
    assert ":gray-badge[:material/do_not_disturb_on: Verify]" in stages
    assert stages[-1] == ":orange-badge[:material/support_agent: Escalated]"
    [trace] = traces.glob("*.jsonl")
    types = [e.type for e in read_trace(trace)]
    assert types.count("approval") == 1 and "action_executed" not in types
    assert types[-1] == "run_end"


def test_a_stale_answer_does_nothing(traces: Path) -> None:
    at = _run(_app())
    at.session_state["answer"] = (2, True)  # an answer for a fix that is not waiting

    at = at.run()

    assert not at.exception
    assert [w.value for w in at.warning] == [
        "That answer was for a fix that is no longer waiting. Nothing was done."
    ]
    assert _card(at)  # still waiting for a real answer
    [trace] = traces.glob("*.jsonl")
    assert "approval" not in [e.type for e in read_trace(trace)]


def test_replaying_an_answered_run_shows_the_same_fix_panel(traces: Path) -> None:
    live = _run(_app()).button(key="approve").click().run().run()
    [trace] = traces.glob("*.jsonl")

    replay = _app()
    replay.selectbox(key="trace").select(trace.stem)
    replay = replay.button(key="open").click().run()

    assert not replay.exception
    assert [s.value for s in replay.success] == [s.value for s in live.success]
    assert [(m.label, m.value) for m in replay.metric] == [(m.label, m.value) for m in live.metric]
    fix_texts = [t for t in _plain(live) if t.startswith(("Approved by", "Applied at"))]
    assert fix_texts and all(t in _plain(replay) for t in fix_texts)


def test_a_replayed_run_left_waiting_shows_the_card_without_buttons(traces: Path) -> None:
    _run(_app())  # left waiting: this session goes away unanswered
    [trace] = traces.glob("*.jsonl")

    replay = _app()
    replay.selectbox(key="trace").select(trace.stem)
    replay = replay.button(key="open").click().run()

    assert not replay.exception
    assert _card(replay) == ["Approval needed · Fix 1 · rollback_deploy"]
    assert not [b for b in replay.button if b.key in ("approve", "deny")]
    assert [i.value for i in replay.info] == [
        "The run stopped here to ask about this fix, and the trace ends without an answer."
    ]


@pytest.mark.parametrize(
    ("run_id", "shown"),
    [
        ("20261208T211005Z-4def65", "2026-12-08 21:10:05 UTC · 4def65"),
        ("offline-ui-wrong-fix-retry-resolved", "offline-ui-wrong-fix-retry-resolved"),
        ("20261208T211005Z", "20261208T211005Z"),  # no suffix: not a generated id
    ],
)
def test_saved_runs_are_named_by_their_start_time(run_id: str, shown: str) -> None:
    assert _run_name(run_id) == shown


GOOD_RUN: dict[str, object] = {
    "fault": FaultName.BAD_CONFIG_DEPLOY,
    "seed": 7,
    "difficulty": "medium",
    "kind": "standard",
    "model": "fake",
}


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("fault", "rm -rf /"),
        ("fault", None),
        ("seed", -1),
        ("seed", 2.5),
        ("seed", True),
        ("seed", float("inf")),
        ("seed", float("nan")),
        ("seed", "7"),
        ("difficulty", "nightmare"),
        ("kind", "chaos"),
        ("model", "someone-elses-model"),
    ],
)
def test_run_settings_are_checked_on_the_server(key: str, bad: object) -> None:
    assert _checked_run(GOOD_RUN, ["fake"]) is not None
    assert _checked_run(GOOD_RUN | {key: bad}, ["fake"]) is None


def test_a_bad_setting_is_shown_as_an_error(traces: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESPONDER_LLM", "real-model-please")

    at = _app()

    assert not at.exception
    assert [error.value for error in at.error] == ["The settings could not be loaded."]
    assert any("RESPONDER_LLM" in text for text in _plain(at))
    assert not at.button


def test_the_app_never_reads_the_world_and_never_renders_html() -> None:
    source = APP.read_text()
    tree = ast.parse(source)

    world_reads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "world"
    ]
    assert not world_reads
    assert "unsafe_allow_html" not in source and "st.html" not in source


def _write_hostile_trace(path: Path, original_dir: Path) -> None:
    """A real offline run's trace made hostile in every kind of untrusted text it shows.

    The log line (so also the claim that cites it), the deploy note, the diagnosis summary, the
    alert description and the metric unit all get markdown and HTML.
    """
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    run = run_incident(  # approved, so the trace reaches the verify panel and its units
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=original_dir,
        approval=AutoApproveSandbox(),
    )
    text = Path(run.result.trace_path).read_text()
    hostile = json.dumps(HOSTILE)[1:-1]
    for plain in ("db connection pool", "release 1.8.1", "rose above", "has been above"):
        assert plain in text, plain
        text = text.replace(plain, hostile)
    assert '"unit":"%"' in text  # a unit lands in metric values, which render markdown
    text = text.replace('"unit":"%"', f'"unit":"{hostile}"')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
