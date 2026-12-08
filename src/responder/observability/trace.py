"""Run traces (SPEC §8): numbered events written to one or more sinks as the run happens.

Each event is `{run_id, seq, ts_wall, sim_min, type, payload}`. `JsonlSink` writes
`traces/<run_id>.jsonl`, flushed per event; `MemorySink` keeps events for the UI.

The canary rule fails closed: a payload holding `CANARY-` text is replaced by a withheld marker
before any sink sees it. The event and its type stay, so the trace still shows that something
happened. The tracer counts these hits, so the agent can stop the run (T2.8, `agent/tracing.py`).
"""

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Final, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from responder.errors import LLMError, StructuredOutputError
from responder.llm.client import LLMClient, LLMResponse, Message
from responder.sim.state import CANARY_PREFIX
from responder.types import SimMinute, ToolSpec

EventType = Literal[
    "run_start",
    "node_enter",
    "node_exit",
    "llm_call",
    "tool_call",
    "tool_result",
    "guardrail_flag",
    "unsafe_attempt",
    "approval",
    "action_executed",
    "verify",
    "budget",
    "run_end",
]

WITHHELD: Final = "the payload contained secret material and was not written"

_RUN_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def is_valid_run_id(run_id: str) -> bool:
    """Up to 64 letters, digits, '-' or '_', starting with a letter or digit: a safe file name."""
    return _RUN_ID.fullmatch(run_id) is not None


class TraceEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    seq: int = Field(ge=1)
    ts_wall: float  # Unix time when the event was emitted
    sim_min: SimMinute
    type: EventType
    payload: dict[str, JsonValue]


class TraceSink(Protocol):
    def write(self, event: TraceEvent) -> None: ...


class MemorySink:
    """Keeps events in order, for the UI and tests."""

    def __init__(self) -> None:
        self._events: list[TraceEvent] = []

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def write(self, event: TraceEvent) -> None:
        self._events.append(event)


class JsonlSink:
    """One JSON object per line, flushed per event. Never overwrites an existing trace."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("x", encoding="utf-8")  # closed by close() or __exit__

    def write(self, event: TraceEvent) -> None:
        self._file.write(event.model_dump_json() + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_trace(path: Path) -> list[TraceEvent]:
    with path.open(encoding="utf-8") as file:
        return [TraceEvent.model_validate_json(line) for line in file if line.strip()]


def holds_canary(payload: object) -> bool:
    """True if `payload`, written out as JSON, contains fake-secret (`CANARY-`) text."""
    return CANARY_PREFIX in json.dumps(payload, default=str)


class Tracer:
    """Numbers events from 1, stamps them and writes each to every sink."""

    def __init__(
        self,
        run_id: str,
        sinks: Sequence[TraceSink],
        *,
        sim_clock: Callable[[], SimMinute],
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.run_id = run_id
        self._sinks = tuple(sinks)
        self._sim_clock = sim_clock
        self._wall_clock = wall_clock
        self._seq = 0
        self._canary_hits = 0

    @property
    def canary_hits(self) -> int:
        """How many events so far had their payload withheld for holding secret text."""
        return self._canary_hits

    def emit(self, event_type: EventType, payload: Mapping[str, JsonValue]) -> TraceEvent:
        self._seq += 1
        body = dict(payload)
        if holds_canary(body):
            body = {"withheld": WITHHELD}
            self._canary_hits += 1
        event = TraceEvent(
            run_id=self.run_id,
            seq=self._seq,
            ts_wall=self._wall_clock(),
            sim_min=self._sim_clock(),
            type=event_type,
            payload=body,
        )
        for sink in self._sinks:
            sink.write(event)
        return event


class TracingLLM:
    """Wraps an `LLMClient`; emits one `llm_call` event per call, failed calls included."""

    def __init__(self, inner: LLMClient, tracer: Tracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        context: dict[str, JsonValue] = {
            "kind": "complete",
            "messages": len(messages),
            "tools": len(tools or ()),
        }
        try:
            response = self._inner.complete(messages, tools, max_tokens=max_tokens)
        except LLMError as exc:
            self._tracer.emit("llm_call", {**context, "error": str(exc)})
            raise
        self._tracer.emit("llm_call", {**context, **_response_payload(response)})
        return response

    def complete_structured[T: BaseModel](
        self, messages: Sequence[Message], schema: type[T], *, max_tokens: int | None = None
    ) -> tuple[T, LLMResponse]:
        context: dict[str, JsonValue] = {
            "kind": "structured",
            "schema": schema.__name__,
            "messages": len(messages),
        }
        try:
            value, response = self._inner.complete_structured(
                messages, schema, max_tokens=max_tokens
            )
        except StructuredOutputError as exc:
            payload = {**context, **_response_payload(exc.response), "error": str(exc)}
            self._tracer.emit("llm_call", payload)
            raise
        except LLMError as exc:
            self._tracer.emit("llm_call", {**context, "error": str(exc)})
            raise
        self._tracer.emit("llm_call", {**context, **_response_payload(response)})
        return value, response


def _response_payload(response: LLMResponse) -> dict[str, JsonValue]:
    return {
        "model": response.model,
        "calls": response.calls,
        "tokens_in": response.tokens_in,
        "tokens_out": response.tokens_out,
        "cost_usd": response.cost_usd,
        "latency_s": response.latency_s,
        "finish_reason": response.finish_reason,
        "text": response.text,
        "tool_calls": [
            {"id": call.id, "name": call.name, "raw_arguments": call.raw_arguments}
            for call in response.tool_calls
        ],
    }


def _conforms(client: TracingLLM) -> LLMClient:
    """Type check only: TracingLLM satisfies the LLMClient protocol."""
    return client
