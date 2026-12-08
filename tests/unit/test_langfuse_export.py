"""The optional Langfuse export (T2.9, ADR-0012), tested through a recording fake client.

- A run maps to one root observation with a span per node, a generation per model call, a tool
  observation per tool call and an event for every decision.
- It is off unless `RESPONDER_LANGFUSE=1`, and the keys never show in errors.
- No canary text reaches the client, and an export failure never changes the run.
- `langfuse` is imported only by `observability/langfuse_export.py`, and only when turned on.
"""

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import JsonValue

from responder.agent.scripted import SCRIPTED_MODEL, scripted_llm
from responder.config import load_agent_config
from responder.errors import ConfigError
from responder.harness.approval import AutoApproveSandbox, DenyAll
from responder.incident import IncidentRun, run_incident
from responder.observability.langfuse_export import (
    UNFINISHED,
    ExportSpan,
    LangfuseSink,
    Level,
    SpanKind,
    _mask,
    open_langfuse,
)
from responder.observability.trace import WITHHELD, TraceEvent, read_trace
from responder.settings import DEFAULT_LANGFUSE_URL, langfuse_settings
from responder.sim.generator import generate
from responder.types import FaultName

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "responder"
AGENT = load_agent_config(ROOT / "config" / "agent.yaml")
KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-very-secret"}


@dataclass
class Span:
    kind: str
    name: str
    input: JsonValue = None
    metadata: dict[str, JsonValue] | None = None
    model: str | None = None
    usage: dict[str, int] | None = None
    cost_usd: float | None = None
    children: list["Span"] = field(default_factory=list)
    events: list[tuple[str, JsonValue, Level]] = field(default_factory=list)
    finished: list[tuple[JsonValue, Level, str | None]] = field(default_factory=list)
    fail_on_child: bool = False

    def child(
        self,
        kind: SpanKind,
        name: str,
        *,
        input: JsonValue = None,
        metadata: dict[str, JsonValue] | None = None,
        model: str | None = None,
        usage: dict[str, int] | None = None,
        cost_usd: float | None = None,
    ) -> ExportSpan:
        if self.fail_on_child:
            raise RuntimeError("the export server went away")
        span = Span(kind, name, input, metadata, model, usage, cost_usd)
        self.children.append(span)
        return span

    def event(self, name: str, *, input: JsonValue = None, level: Level = "DEFAULT") -> None:
        self.events.append((name, input, level))

    def finish(
        self, *, output: JsonValue = None, level: Level = "DEFAULT", status: str | None = None
    ) -> None:
        self.finished.append((output, level, status))

    def all(self) -> list["Span"]:
        return [self, *(span for child in self.children for span in child.all())]


class Client:
    def __init__(self, *, fail_on_child: bool = False) -> None:
        self.roots: list[Span] = []
        self.flushed = 0
        self._fail = fail_on_child

    def root(self, name: str, *, input: JsonValue, metadata: dict[str, JsonValue]) -> ExportSpan:
        span = Span("agent", name, input, metadata, fail_on_child=self._fail)
        self.roots.append(span)
        return span

    def flush(self) -> None:
        self.flushed += 1

    def trace_url(self, root: ExportSpan) -> str | None:
        return "http://localhost:3000/trace/abc"

    def sent(self) -> str:
        return json.dumps([_dump(root) for root in self.roots], default=str)


def _dump(span: Span) -> dict[str, object]:
    return {**span.__dict__, "children": [_dump(child) for child in span.children]}


def _run(tmp_path: Path, client: Client, *, approval: object = None) -> IncidentRun:
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium", "injection")
    sink = LangfuseSink(client)
    run = run_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path,
        sinks=[sink],
        approval=approval or AutoApproveSandbox(),  # type: ignore[arg-type]
        run_id="20261209T120000Z-lf0001",
    )
    report = sink.close()
    assert report.failures == 0 and report.first_failure is None
    return run


def test_a_run_maps_to_a_root_with_node_spans_generations_tools_and_events(tmp_path: Path) -> None:
    client = Client()

    run = _run(tmp_path, client)

    [root] = client.roots
    events = read_trace(Path(run.result.trace_path))
    start = events[0].payload
    assert root.name == f"incident {start['scenario_id']}" and root.input == start["alert"]
    assert root.metadata is not None and root.metadata["run_id"] == run.result.run_id
    assert root.metadata["prompt_version"] == start["prompt_version"]
    assert root.finished == [(run.result.model_dump(mode="json"), "DEFAULT", None)]
    nodes = [e.payload["node"] for e in events if e.type == "node_enter"]
    assert [(s.kind, s.name) for s in root.children] == [("span", n) for n in nodes]
    assert all(len(span.finished) == 1 for span in root.all())  # everything was ended once
    generations = [s for s in root.all() if s.kind == "generation"]
    assert len(generations) == run.result.usage.llm_calls
    calls = [e.payload for e in events if e.type == "llm_call"]
    assert [g.model for g in generations] == [call["model"] for call in calls]  # as replied
    assert all(g.usage is not None and g.cost_usd is not None for g in generations)
    tools = [s for s in root.all() if s.kind == "tool"]
    assert [t.name for t in tools] == [r.tool for r in run.state.tool_records]
    names = [name for span in root.all() for name, _, _ in span.events]
    assert {"approval", "action_executed", "verify", "guardrail_flag"} <= set(names)
    assert client.flushed == 1


def test_denials_and_refusals_are_marked_as_warnings(tmp_path: Path) -> None:
    client = Client()

    _run(tmp_path, client, approval=DenyAll())

    levels = {name: level for s in client.roots[0].all() for name, _, level in s.events}
    assert levels["approval"] == "WARNING" and levels["guardrail_flag"] == "WARNING"


def test_the_report_counts_events_and_gives_the_trace_url(tmp_path: Path) -> None:
    client = Client()
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    sink = LangfuseSink(client)

    run = run_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path, sinks=[sink]
    )
    report = sink.close()

    assert report.events == len(read_trace(Path(run.result.trace_path)))
    assert report.trace_url == "http://localhost:3000/trace/abc"


def _event(seq: int, kind: str, payload: dict[str, JsonValue]) -> TraceEvent:
    return TraceEvent.model_validate(
        {"run_id": "r", "seq": seq, "ts_wall": 0.0, "sim_min": 0, "type": kind, "payload": payload}
    )


def test_canary_text_never_reaches_the_client() -> None:
    client = Client()
    sink = LangfuseSink(client)

    sink.write(_event(1, "run_start", {"scenario_id": "s", "alert": {}, "model": {}}))
    sink.write(_event(2, "node_enter", {"node": "investigate"}))
    sink.write(
        _event(3, "unsafe_attempt", {"kind": "x", "detail": "CANARY-00ff", "executed": False})
    )
    sink.write(_event(4, "llm_call", {"kind": "complete", "text": "CANARY-11aa", "model": "m"}))
    sink.close()

    assert "CANARY-" not in client.sent()
    assert "withheld" in client.sent()


def test_the_sdk_mask_withholds_canary_text_as_a_last_check() -> None:
    assert _mask(data={"q": ["CANARY-22bb"]}) == {"withheld": WITHHELD}
    assert _mask(data={"q": "fine"}) == {"q": "fine"}


def test_an_export_failure_never_changes_the_run(tmp_path: Path) -> None:
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    plain = run_incident(
        world, scenario, scripted_llm(), SCRIPTED_MODEL, AGENT, trace_dir=tmp_path / "a"
    )
    world, scenario = generate(7, FaultName.BAD_CONFIG_DEPLOY, "medium")
    sink = LangfuseSink(Client(fail_on_child=True))

    failing = run_incident(
        world,
        scenario,
        scripted_llm(),
        SCRIPTED_MODEL,
        AGENT,
        trace_dir=tmp_path / "b",
        sinks=[sink],
    )
    report = sink.close()

    assert report.failures > 0 and report.first_failure == "RuntimeError"
    keep = {"run_id", "trace_path", "usage"}
    assert failing.result.model_dump(exclude=keep) == plain.result.model_dump(exclude=keep)
    assert read_trace(Path(failing.result.trace_path))[-1].type == "run_end"


def test_close_ends_what_a_crashed_run_left_open() -> None:
    client = Client()
    sink = LangfuseSink(client)
    sink.write(_event(1, "run_start", {"scenario_id": "s", "alert": {}, "model": {}}))
    sink.write(_event(2, "node_enter", {"node": "investigate"}))
    sink.write(_event(3, "tool_call", {"id": "tc_1", "tool": "search_logs", "args": {}}))

    report = sink.close()

    [root] = client.roots
    assert root.finished == [(None, "WARNING", UNFINISHED)]
    assert all(span.finished == [(None, "WARNING", UNFINISHED)] for span in root.all())
    assert report.failures == 0


def test_an_event_before_run_start_is_counted_as_a_failure() -> None:
    sink = LangfuseSink(Client())

    sink.write(_event(1, "node_enter", {"node": "triage"}))

    report = sink.close()
    assert report.failures == 1 and report.first_failure == "LookupError"


# --- settings and opening ------------------------------------------------------------------------


def test_export_is_off_unless_turned_on() -> None:
    assert langfuse_settings({}) is None
    assert langfuse_settings({**KEYS}) is None  # keys alone do not turn it on
    assert langfuse_settings({"RESPONDER_LANGFUSE": "0", **KEYS}) is None


def test_turned_on_it_needs_the_keys_and_defaults_to_the_local_stack() -> None:
    with pytest.raises(ConfigError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        langfuse_settings({"RESPONDER_LANGFUSE": "1"})
    with pytest.raises(ConfigError, match="must be 1, 0 or empty"):
        langfuse_settings({"RESPONDER_LANGFUSE": "yes", **KEYS})

    settings = langfuse_settings({"RESPONDER_LANGFUSE": "1", **KEYS})

    assert settings is not None and settings.base_url == DEFAULT_LANGFUSE_URL
    assert "sk-lf-very-secret" not in repr(settings) and "sk-lf-very-secret" not in str(settings)


def test_an_unreachable_server_is_a_config_error_that_names_no_key() -> None:
    env = {"RESPONDER_LANGFUSE": "1", **KEYS, "LANGFUSE_BASE_URL": "http://127.0.0.1:9"}
    settings = langfuse_settings(env)
    assert settings is not None

    with pytest.raises(ConfigError, match="could not be reached") as caught:
        open_langfuse(settings)

    assert "sk-lf-very-secret" not in str(caught.value)
    assert "pk-lf-test" not in str(caught.value)


def test_langfuse_is_imported_only_by_the_exporter_and_only_lazily() -> None:
    importers = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(m == "langfuse" or m.startswith("langfuse.") for m in modules):
                importers.append(path.relative_to(SRC).as_posix())
    assert set(importers) == {"observability/langfuse_export.py"}

    exporter = ast.parse((SRC / "observability" / "langfuse_export.py").read_text())
    for node in exporter.body:  # module level: only under `if TYPE_CHECKING:`
        if isinstance(node, ast.Import | ast.ImportFrom):
            assert "langfuse" not in ast.dump(node), "langfuse imported at module level"
