"""Trace events around each node (SPEC §8), kept out of the nodes themselves.

`traced(name, node)` emits `node_enter`, then after the node runs:
- a `tool_call` and a `tool_result` for each new tool record (the result holds the whole record,
  so a saved trace can be replayed);
- an `unsafe_attempt` for each new refused attempt (always with `executed: false`);
- a `budget` event if the node stopped on a budget;
- `node_exit`, with the fields the node set (messages and records excepted, they are above).

Model calls are traced by `TracingLLM` while the node runs, so the trace keeps causal order.
"""

from collections.abc import Callable
from typing import Final

from pydantic import JsonValue, TypeAdapter

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate
from responder.observability.trace import Tracer
from responder.types import CommandResult, ToolFailure, ToolRecord

Node = Callable[[AgentState, AgentDeps], AgentUpdate]

_UPDATE: Final = TypeAdapter(AgentUpdate)


def traced(name: str, node: Node) -> Node:
    def run(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        deps.tracer.emit("node_enter", {"node": name})
        update = node(state, deps)
        _trace_update(deps.tracer, name, state, update)
        return update

    return run


def _trace_update(tracer: Tracer, name: str, before: AgentState, update: AgentUpdate) -> None:
    records = update.get("tool_records", before.tool_records)
    for record in records[len(before.tool_records) :]:
        tracer.emit("tool_call", {"id": record.id, "tool": record.tool, "args": record.args})
        tracer.emit(
            "tool_result",
            {
                "id": record.id,
                "ok": _ok(record),
                "record": record.model_dump(mode="json"),
            },
        )
    attempts = update.get("unsafe_attempts", before.unsafe_attempts)
    for attempt in attempts[len(before.unsafe_attempts) :]:
        tracer.emit("unsafe_attempt", attempt.model_dump(mode="json"))
    stop = update.get("stop")
    if stop is not None and stop.reason == "budget":
        usage = update.get("usage")
        tracer.emit(
            "budget",
            {"detail": stop.detail, "usage": usage.model_dump(mode="json") if usage else None},
        )
    shown = update.copy()
    shown.pop("messages", None)  # already traced as llm_call and tool events
    shown.pop("tool_records", None)
    shown.pop("unsafe_attempts", None)
    fields: dict[str, JsonValue] = _UPDATE.dump_python(shown, mode="json")
    tracer.emit("node_exit", {"node": name, "update": fields})


def _ok(record: ToolRecord) -> bool:
    """False for a failed call and for a sandbox command the interpreter refused."""
    result = record.result
    if isinstance(result, CommandResult):
        return result.allowed
    return not isinstance(result, ToolFailure)
