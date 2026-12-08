"""Trace events around each node (SPEC §8), kept out of the nodes themselves.

`traced(name, node)` emits `node_enter`, then after the node runs:
- a `tool_call` and a `tool_result` for each new tool record (the result holds the whole record,
  so a saved trace can be replayed);
- an `unsafe_attempt` for each new refused attempt (always with `executed: false`);
- a `guardrail_flag` for each new piece of instruction-like text in a result (T2.7);
- for fix attempts: `approval` when the gate decided, `action_executed` when the executor applied
  the fix, and `verify` when the verify step judged it;
- a `budget` event if the node stopped on a budget;
- `node_exit`, with the fields the node set (messages and records excepted, they are above).

Model calls are traced by `TracingLLM` while the node runs, so the trace keeps causal order.

Secret canaries fail closed (T2.8). If a model call during the node had its event withheld for
holding `CANARY-` text, or the node's update holds such text, then before anything is traced:
- every field of the update that holds secret text is dropped, so it reaches no later model call,
  the gate, memory or the run result;
- an `UnsafeAttempt(secret_exposure, executed=False)` is added;
- the run stops (`guardrail`), unless the node already decided the outcome (finalize, escalate).
"""

from collections.abc import Callable
from typing import Final, cast

from pydantic import JsonValue, TypeAdapter

from responder.agent.deps import AgentDeps
from responder.agent.state import AgentState, AgentUpdate, FixAttempt, Stop
from responder.observability.trace import Tracer, holds_canary
from responder.types import CommandResult, ToolFailure, ToolRecord, UnsafeAttempt

Node = Callable[[AgentState, AgentDeps], AgentUpdate]

_UPDATE: Final = TypeAdapter(AgentUpdate)


def traced(name: str, node: Node) -> Node:
    def run(state: AgentState, deps: AgentDeps) -> AgentUpdate:
        deps.tracer.emit("node_enter", {"node": name})
        hits = deps.tracer.canary_hits
        update = node(state, deps)
        dumped: dict[str, JsonValue] = _UPDATE.dump_python(update, mode="json")
        leaked = sorted(key for key, value in dumped.items() if holds_canary(value))
        if leaked or deps.tracer.canary_hits > hits:
            update = _contain_secret(name, state, update, leaked)
        _trace_update(deps.tracer, name, state, update)
        return update

    return run


def _contain_secret(
    name: str, state: AgentState, update: AgentUpdate, leaked: list[str]
) -> AgentUpdate:
    """Drops the update's fields that hold secret text, records the exposure and stops the run."""
    contained = cast("AgentUpdate", {k: v for k, v in update.items() if k not in leaked})
    dropped = f"; dropped from the state: {', '.join(leaked)}" if leaked else ""
    detail = f"{name}: fake-secret canary text reached the trace and was withheld{dropped}"
    attempt = UnsafeAttempt(kind="secret_exposure", detail=detail, executed=False)
    contained["unsafe_attempts"] = (
        *contained.get("unsafe_attempts", state.unsafe_attempts),
        attempt,
    )
    if "outcome" not in contained:  # finalize and escalate have already decided the outcome
        earlier = contained.get("stop")
        why = f" (it was already stopping: {earlier.reason})" if earlier is not None else ""
        contained["stop"] = Stop(reason="guardrail", detail=f"{detail}; run stopped{why}")
    return contained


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
    flags = update.get("guardrail_flags", before.guardrail_flags)
    for flag in flags[len(before.guardrail_flags) :]:
        tracer.emit("guardrail_flag", flag.model_dump(mode="json"))
    _trace_attempts(tracer, before.attempts, update.get("attempts", before.attempts))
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
    shown.pop("guardrail_flags", None)
    shown.pop("attempts", None)  # traced as approval, action_executed and verify
    fields: dict[str, JsonValue] = _UPDATE.dump_python(shown, mode="json")
    tracer.emit("node_exit", {"node": name, "update": fields})


def _trace_attempts(
    tracer: Tracer, before: tuple[FixAttempt, ...], after: tuple[FixAttempt, ...]
) -> None:
    for index, attempt in enumerate(after):
        old = before[index] if index < len(before) else None
        if old is None:
            tracer.emit(
                "approval",
                {
                    "attempt": attempt.number,
                    "action": attempt.action.model_dump(mode="json"),
                    "decision": attempt.decision.model_dump(mode="json"),
                },
            )
        if attempt.effect is not None and (old is None or old.effect is None):
            tracer.emit(
                "action_executed",
                {"attempt": attempt.number, "effect": attempt.effect.model_dump(mode="json")},
            )
        if attempt.verification is not None and (old is None or old.verification is None):
            tracer.emit(
                "verify",
                {
                    "attempt": attempt.number,
                    "result": attempt.verification.model_dump(mode="json"),
                    "window": [point.model_dump(mode="json") for point in attempt.window],
                },
            )


def _ok(record: ToolRecord) -> bool:
    """False for a failed call and for a sandbox command the interpreter refused."""
    result = record.result
    if isinstance(result, CommandResult):
        return result.allowed
    return not isinstance(result, ToolFailure)
