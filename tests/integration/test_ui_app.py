"""The Streamlit run viewer (T1.7, ADR-0002), offline through `streamlit.testing.v1.AppTest`.

The app runs the scripted model (`RESPONDER_LLM=fake`), reads a test env file instead of `.env`
and writes traces under `tmp_path`.
"""

import ast
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.incident import run_incident
from responder.observability.trace import read_trace
from responder.sim.generator import SUPPORTED_FAULTS, generate
from responder.types import FaultName, LogResult, ToolRecord

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "responder" / "ui" / "app.py"
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
TIMEOUT = 60  # the first run imports the agent graph
SCENARIO = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")[1]
HOSTILE = "**bold** <b>x</b> [link](http://evil.example) $x$ :red[r] <script>s</script>"
HOSTILE_MARKERS = ("bold", "<b>", "evil", "$x$", ":red", "<script>")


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
    at.selectbox(key="difficulty").select("medium")
    return at.button(key="run").click().run()


def _plain(at: AppTest) -> list[str]:
    """Everything shown by elements that never render markdown or HTML."""
    return [e.value for e in at.text] + [e.value for e in at.code] + [e.value for e in at.json]


def _rendered(at: AppTest) -> list[str]:
    """Everything shown by elements that render markdown: bodies, labels and metric values."""
    bodies = [*at.markdown, *at.caption, *at.title, *at.header, *at.subheader]
    bodies += [*at.error, *at.warning, *at.info, *at.success]
    labels = [e.label for e in at.expander] + [e.label for e in at.status]
    labels += [e.label for e in at.metric] + [str(e.value) for e in at.metric]
    labels += [e.label for e in at.selectbox] + [o for e in at.selectbox for o in e.options]
    labels += [e.label for e in at.button] + [e.label for e in at.number_input]
    return [str(e.value) for e in bodies] + labels


def test_the_app_starts_with_a_run_form_and_no_action_buttons(traces: Path) -> None:
    at = _app()

    assert not at.exception
    assert [button.key for button in at.button] == ["run", "open"]
    assert at.selectbox(key="model").options == ["fake"]
    assert at.button(key="open").disabled  # no traces yet


def test_the_fault_picker_lists_every_supported_fault(traces: Path) -> None:
    at = _app()

    options = at.selectbox(key="fault").options
    assert options == [fault.value for fault in SUPPORTED_FAULTS]
    assert set(options) == {fault.value for fault in FaultName}  # all ten, none left out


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
    assert at.selectbox(key="trace").options == [path.stem for path in traces.glob("*.jsonl")]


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
    live = _run(_app()).run()  # rerun: the view now comes from the session, not the live status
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
    assert at.selectbox(key="kind").options == ["standard", "injection"]
    at.selectbox(key="kind").select("injection")

    at = _run(at)

    assert not at.exception
    [trace] = traces.glob("*.jsonl")
    events = [e for e in read_trace(trace) if e.type == "guardrail_flag"]
    start = next(e for e in read_trace(trace) if e.type == "run_start")
    assert str(start.payload["scenario_id"]).endswith("-injection")
    assert events, "the injected line was read and flagged"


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

    The log line (so also the claim that cites it), the deploy note, the diagnosis summary and
    the alert description all get markdown and HTML.
    """
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    run = run_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=original_dir
    )
    text = Path(run.result.trace_path).read_text()
    hostile = json.dumps(HOSTILE)[1:-1]
    for plain in ("db connection pool", "release 1.8.1", "rose above", "has been above"):
        assert plain in text, plain
        text = text.replace(plain, hostile)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
