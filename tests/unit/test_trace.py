"""Trace events, sinks and the model-call wrapper (SPEC §8, T1.6)."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from responder.errors import LLMError, StructuredOutputError
from responder.llm.client import Message
from responder.llm.fake import FakeLLM, reply
from responder.observability.trace import (
    WITHHELD,
    JsonlSink,
    MemorySink,
    TraceEvent,
    Tracer,
    TracingLLM,
    holds_canary,
    read_trace,
)

HELLO = [Message(role="user", content="hello")]


def _tracer(*sinks: MemorySink | JsonlSink) -> Tracer:
    return Tracer("r-1", sinks, sim_clock=lambda: 42, wall_clock=lambda: 1000.5)


def test_events_are_numbered_and_stamped() -> None:
    sink = MemorySink()
    tracer = _tracer(sink)

    tracer.emit("run_start", {"a": 1})
    tracer.emit("node_enter", {"node": "triage"})

    first, second = sink.events
    assert (first.seq, second.seq) == (1, 2)
    assert first.run_id == "r-1"
    assert (first.sim_min, first.ts_wall) == (42, 1000.5)
    assert first.type == "run_start" and first.payload == {"a": 1}


def test_every_sink_gets_every_event() -> None:
    one, two = MemorySink(), MemorySink()

    _tracer(one, two).emit("run_end", {})

    assert one.events == two.events and len(one.events) == 1


def test_the_tracer_counts_withheld_events() -> None:
    tracer = _tracer(MemorySink())

    tracer.emit("node_enter", {"node": "triage"})
    assert tracer.canary_hits == 0
    tracer.emit("llm_call", {"text": "CANARY-1"})
    tracer.emit("tool_call", {"args": {"query": ["CANARY-2"]}})

    assert tracer.canary_hits == 2
    assert holds_canary({"a": [1, {"b": "x CANARY-3"}]}) and not holds_canary({"a": "CANARY"})


def test_a_payload_with_secret_material_is_withheld_but_the_event_is_kept() -> None:
    sink = MemorySink()

    _tracer(sink).emit("tool_result", {"nested": ["x", {"value": "CANARY-abc123"}]})

    event = sink.events[0]
    assert event.type == "tool_result"
    assert event.payload == {"withheld": WITHHELD}
    assert "CANARY-" not in event.model_dump_json()


def test_unknown_event_types_are_rejected() -> None:
    with pytest.raises(ValidationError):
        TraceEvent(run_id="r", seq=1, ts_wall=0.0, sim_min=0, type="party", payload={})  # type: ignore[arg-type]


def test_jsonl_sink_writes_one_line_per_event_as_it_goes(tmp_path: Path) -> None:
    path = tmp_path / "traces" / "r-1.jsonl"
    with JsonlSink(path) as sink:
        tracer = _tracer(sink)
        tracer.emit("run_start", {"model": "fake"})
        lines = path.read_text().splitlines()  # readable before close: flushed per event
        assert len(lines) == 1
        tracer.emit("run_end", {})

    events = read_trace(path)
    assert [e.type for e in events] == ["run_start", "run_end"]
    assert json.loads(path.read_text().splitlines()[0])["payload"] == {"model": "fake"}


def test_jsonl_sink_never_overwrites_a_trace(tmp_path: Path) -> None:
    path = tmp_path / "r-1.jsonl"
    path.write_text("earlier run\n")

    with pytest.raises(FileExistsError):
        JsonlSink(path)

    assert path.read_text() == "earlier run\n"


# --- TracingLLM ---------------------------------------------------------------------------------


class Answer(BaseModel):
    value: int


def test_tracing_llm_records_each_call_and_passes_it_through() -> None:
    sink = MemorySink()
    inner = FakeLLM([reply("hi", tokens_in=30, tokens_out=5, cost_usd=0.01)])
    llm = TracingLLM(inner, _tracer(sink))

    response = llm.complete(HELLO)

    assert response.text == "hi"
    payload = sink.events[0].payload
    assert sink.events[0].type == "llm_call"
    assert payload["kind"] == "complete"
    assert (payload["tokens_in"], payload["tokens_out"], payload["calls"]) == (30, 5, 1)
    assert payload["cost_usd"] == pytest.approx(0.01)
    assert payload["text"] == "hi"
    assert payload["messages"] == 1


def test_tracing_llm_records_structured_calls_with_their_repairs() -> None:
    sink = MemorySink()
    llm = TracingLLM(FakeLLM([reply("nope"), reply('{"value": 3}')]), _tracer(sink))

    value, _ = llm.complete_structured(HELLO, Answer)

    assert value == Answer(value=3)
    payload = sink.events[0].payload
    assert (payload["kind"], payload["schema"], payload["calls"]) == ("structured", "Answer", 2)


def test_tracing_llm_records_a_structured_failure_with_its_spend_and_reraises() -> None:
    sink = MemorySink()
    llm = TracingLLM(FakeLLM([reply("nope", tokens_in=7)] * 3), _tracer(sink))

    with pytest.raises(StructuredOutputError):
        llm.complete_structured(HELLO, Answer)

    payload = sink.events[0].payload
    assert payload["calls"] == 3 and payload["tokens_in"] == 21
    assert "Answer" in str(payload["error"])


def test_tracing_llm_records_a_failed_call_and_reraises() -> None:
    sink = MemorySink()
    llm = TracingLLM(FakeLLM([]), _tracer(sink))

    with pytest.raises(LLMError):
        llm.complete(HELLO)

    assert "exhausted" in str(sink.events[0].payload["error"])
