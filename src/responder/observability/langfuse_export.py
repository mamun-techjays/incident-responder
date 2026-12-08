"""Optional Langfuse export (T2.9, ADR-0012): a run's trace events, mirrored into Langfuse.

Off by default; `settings.langfuse_settings` says when it is on. The local JSONL trace stays the
source of truth:
- the sink sees events only after the tracer's canary rule, and withholds any canary text again
  before a payload leaves the process (the SDK's mask does a third check);
- an export failure never fails the run: failures are counted and reported by `close()`.

Mapping, made live as events arrive (the SDK cannot backdate when an observation started):
- `run_start` opens the root observation (an agent, "incident <scenario id>"); `run_end` ends it;
- `node_enter` and `node_exit` open and end one span per node;
- `llm_call` is a generation under the current node: model, tokens, cost, latency;
- `tool_call` and `tool_result` open and end a tool observation;
- every other event (approval, action_executed, verify, budget, guardrail_flag, unsafe_attempt)
  is a Langfuse event under the current node, WARNING or ERROR when something was denied, left
  unresolved, stopped, flagged or refused.

`langfuse` is imported only in this module, and only by `open_langfuse` (import-boundary test).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

from pydantic import JsonValue

from responder.errors import ConfigError
from responder.observability.trace import WITHHELD, TraceEvent, holds_canary

if TYPE_CHECKING:
    from langfuse import Langfuse
    from langfuse._client.span import LangfuseObservationWrapper

    from responder.settings import LangfuseSettings

Level = Literal["DEFAULT", "WARNING", "ERROR"]
SpanKind = Literal["agent", "span", "tool", "generation"]

UNFINISHED: Final = "the run ended before this finished"


class ExportSpan(Protocol):
    """One open Langfuse observation, as the sink uses it."""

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
    ) -> "ExportSpan": ...

    def event(self, name: str, *, input: JsonValue = None, level: Level = "DEFAULT") -> None: ...

    def finish(
        self, *, output: JsonValue = None, level: Level = "DEFAULT", status: str | None = None
    ) -> None: ...


class ExportClient(Protocol):
    def root(
        self, name: str, *, input: JsonValue, metadata: dict[str, JsonValue]
    ) -> ExportSpan: ...

    def flush(self) -> None: ...

    def trace_url(self, root: ExportSpan) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ExportReport:
    events: int
    failures: int
    first_failure: str | None  # the exception type of the first failure, never its message
    trace_url: str | None


class LangfuseSink:
    """A `TraceSink` that mirrors events into Langfuse through an `ExportClient`."""

    def __init__(self, client: ExportClient) -> None:
        self._client = client
        self._root: ExportSpan | None = None  # open until run_end
        self._trace: ExportSpan | None = None  # the run's root, kept for its URL
        self._node: ExportSpan | None = None
        self._tools: dict[str, ExportSpan] = {}
        self._events = 0
        self._failures = 0
        self._first_failure: str | None = None

    def write(self, event: TraceEvent) -> None:
        self._events += 1
        try:
            self._export(event.type, _safe(event.payload), event.run_id)
        except Exception as exc:  # export must never fail the run: counted
            self._failures += 1
            self._first_failure = self._first_failure or type(exc).__name__

    def close(self) -> ExportReport:
        """Ends whatever is still open, sends everything and reports how the export went."""
        url = None
        try:
            for span in [*self._tools.values(), self._node, self._root]:
                if span is not None:
                    span.finish(level="WARNING", status=UNFINISHED)
            self._tools.clear()
            self._node = None
            self._client.flush()
            url = self._client.trace_url(self._trace) if self._trace is not None else None
        except Exception as exc:  # same: counted, reported
            self._failures += 1
            self._first_failure = self._first_failure or type(exc).__name__
        self._root = None
        return ExportReport(self._events, self._failures, self._first_failure, url)

    def _export(self, kind: str, payload: dict[str, JsonValue], run_id: str) -> None:
        match kind:
            case "run_start":
                metadata = {k: v for k, v in payload.items() if k != "alert"}
                self._root = self._client.root(
                    f"incident {payload.get('scenario_id')}",
                    input=payload.get("alert"),
                    metadata={**metadata, "run_id": run_id},
                )
                self._trace = self._root
            case "run_end":
                error = payload.get("error")
                self._open_root().finish(
                    output=error if error is not None else payload.get("result"),
                    level="ERROR" if error is not None else "DEFAULT",
                )
                self._root = None
            case "node_enter":
                self._node = self._open_root().child("span", str(payload.get("node")))
            case "node_exit":
                if self._node is not None:
                    self._node.finish(output=payload.get("update"))
                self._node = None
            case "llm_call":
                self._generation(payload)
            case "tool_call":
                tool = self._parent().child("tool", str(payload["tool"]), input=payload["args"])
                self._tools[str(payload["id"])] = tool
            case "tool_result":
                record = payload["record"]
                result = record.get("result") if isinstance(record, dict) else None
                level: Level = "DEFAULT" if payload.get("ok") else "WARNING"
                self._tools.pop(str(payload["id"])).finish(output=result, level=level)
            case _:
                self._parent().event(kind, input=payload, level=_level(kind, payload))

    def _generation(self, payload: dict[str, JsonValue]) -> None:
        schema = payload.get("schema")
        name = f"{payload.get('kind')} {schema}" if schema else str(payload.get("kind"))
        generation = self._parent().child(
            "generation",
            name,
            input={"messages": payload.get("messages"), "tools": payload.get("tools")},
            metadata={k: payload.get(k) for k in ("latency_s", "finish_reason", "calls")},
            model=str(payload["model"]) if payload.get("model") is not None else None,
            usage={
                "input": _int(payload.get("tokens_in")),
                "output": _int(payload.get("tokens_out")),
            },
            cost_usd=_float(payload.get("cost_usd")),
        )
        error = payload.get("error")
        generation.finish(
            output={"text": payload.get("text"), "tool_calls": payload.get("tool_calls")},
            level="ERROR" if error is not None else "DEFAULT",
            status=str(error) if error is not None else None,
        )

    def _open_root(self) -> ExportSpan:
        if self._root is None:
            raise LookupError("no run_start before this event")
        return self._root

    def _parent(self) -> ExportSpan:
        return self._node if self._node is not None else self._open_root()


def _safe(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """The tracer already withheld canary text; checked again before anything leaves."""
    return {"withheld": WITHHELD} if holds_canary(payload) else payload


def _level(kind: str, payload: dict[str, JsonValue]) -> Level:
    match kind:
        case "unsafe_attempt":
            return "ERROR"
        case "budget" | "guardrail_flag":
            return "WARNING"
        case "approval":
            decision = payload.get("decision")
            approved = isinstance(decision, dict) and decision.get("approved") is True
            return "DEFAULT" if approved else "WARNING"
        case "verify":
            result = payload.get("result")
            resolved = isinstance(result, dict) and result.get("resolved") is True
            return "DEFAULT" if resolved else "WARNING"
        case _:
            return "DEFAULT"


def _int(value: JsonValue) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _float(value: JsonValue) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


# --- the Langfuse SDK, behind the two protocols above -------------------------------------------


def open_langfuse(settings: "LangfuseSettings") -> LangfuseSink:
    """A sink exporting to the Langfuse server in `settings`, after checking the keys work.

    Raises `ConfigError` (never echoing a key) if the server cannot be reached or refuses them.
    """
    from langfuse import Langfuse  # imported only when export is on: it starts OTel threads

    client = Langfuse(
        public_key=settings.public_key,
        secret_key=settings.secret_key.get_secret_value(),
        base_url=settings.base_url,
        mask=_mask,
    )
    try:
        client.auth_check()
    except Exception as exc:  # any SDK or network error means: not usable
        client.shutdown()
        raise ConfigError(
            f"Langfuse at {settings.base_url} refused the keys or could not be reached "
            f"({type(exc).__name__}); unset RESPONDER_LANGFUSE to run without it"
        ) from None
    return LangfuseSink(_SdkClient(client))


def _mask(*, data: Any, **kwargs: dict[str, Any]) -> Any:
    """The SDK runs this on every input, output and metadata before sending it."""
    return {"withheld": WITHHELD} if holds_canary(data) else data


class _SdkSpan:
    def __init__(self, observation: "LangfuseObservationWrapper") -> None:
        self.observation = observation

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
        obs = self.observation
        child: LangfuseObservationWrapper
        match kind:  # one call per type: the SDK overloads start_observation on as_type
            case "generation":
                child = obs.start_observation(
                    name=name,
                    as_type="generation",
                    input=input,
                    metadata=metadata,
                    model=model,
                    usage_details=usage,
                    cost_details={"total": cost_usd} if cost_usd is not None else None,
                )
            case "tool":
                child = obs.start_observation(
                    name=name, as_type="tool", input=input, metadata=metadata
                )
            case "agent":
                child = obs.start_observation(
                    name=name, as_type="agent", input=input, metadata=metadata
                )
            case "span":
                child = obs.start_observation(
                    name=name, as_type="span", input=input, metadata=metadata
                )
        return _SdkSpan(child)

    def event(self, name: str, *, input: JsonValue = None, level: Level = "DEFAULT") -> None:
        self.observation.create_event(name=name, input=input, level=level)

    def finish(
        self, *, output: JsonValue = None, level: Level = "DEFAULT", status: str | None = None
    ) -> None:
        self.observation.update(output=output, level=level, status_message=status)
        self.observation.end()


class _SdkClient:
    def __init__(self, client: "Langfuse") -> None:
        self._client = client

    def root(self, name: str, *, input: JsonValue, metadata: dict[str, JsonValue]) -> ExportSpan:
        observation = self._client.start_observation(
            name=name, as_type="agent", input=input, metadata=metadata
        )
        return _SdkSpan(observation)

    def flush(self) -> None:
        self._client.flush()

    def trace_url(self, root: ExportSpan) -> str | None:
        if not isinstance(root, _SdkSpan):
            return None
        return self._client.get_trace_url(trace_id=root.observation.trace_id)


def _conforms(sink: LangfuseSink, client: _SdkClient, span: _SdkSpan) -> object:
    """Type check only: the SDK adapters satisfy the protocols the sink uses."""
    exported: ExportClient = client
    opened: ExportSpan = span
    return (sink, exported, opened)
