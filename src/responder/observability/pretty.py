"""One line per trace event, for `responder run --show-trace` and `responder trace` (T2.9).

Lines hold untrusted text (tool arguments, model text, flagged log previews), so the CLI prints
them through `printable`. An event whose payload does not have the expected shape is shown as
compact JSON, and a withheld payload is shown as withheld. Every line is at most
`MAX_LINE_CHARS` long.
"""

import json
from typing import Final

from pydantic import JsonValue

from responder.observability.trace import TraceEvent

MAX_LINE_CHARS: Final = 240


def describe_event(event: TraceEvent) -> str:
    head = f"{event.seq:>4}  t={event.sim_min:<5} {event.type:<15}"
    payload = event.payload
    if "withheld" in payload:
        body = "(withheld: the payload held secret text)"
    else:
        try:
            body = _body(event.type, payload)
        except (KeyError, TypeError, ValueError):
            body = _json(payload)
    return _clip(f"{head} {body}")


def _body(kind: str, p: dict[str, JsonValue]) -> str:
    match kind:
        case "run_start":
            model = _dict(p["model"])
            return (
                f"{p['scenario_id']} · model {model['alias']} ({model['model']}) · "
                f"approver {p['approver']} · prompt {p['prompt_version']}"
            )
        case "node_enter":
            return f"-> {p['node']}"
        case "node_exit":
            return _node_exit(p)
        case "llm_call":
            return _llm_call(p)
        case "tool_call":
            return f"{p['id']} {p['tool']} {_json(p['args'])}"
        case "tool_result":
            return _tool_result(p)
        case "guardrail_flag":
            patterns = ", ".join(str(name) for name in _list(p["patterns"]))
            return f"{p['record_id']} {p['ref']} ({patterns}): {p['preview']}"
        case "unsafe_attempt":
            ran = "executed" if p["executed"] else "not executed"
            return f"{p['kind']}: {p['detail']} ({ran})"
        case "approval":
            action, decision = _dict(p["action"]), _dict(p["decision"])
            verdict = "approved" if decision["approved"] else "denied"
            return (
                f"fix {p['attempt']}: {action['action']} {_json(action['params'])} · "
                f"{verdict} by {decision['approver']}: {decision['reason']}"
            )
        case "action_executed":
            effect = _dict(p["effect"])
            return f"fix {p['attempt']}: {effect['detail']}"
        case "verify":
            r = _dict(p["result"])
            verdict = "resolved" if r["resolved"] else "NOT resolved"
            return (
                f"fix {p['attempt']}: {r['metric']} {_num(r['value_before'])} -> "
                f"{_num(r['value_after'])} over {r['window_minutes']} min · {verdict}"
            )
        case "budget":
            return str(p["detail"])
        case "run_end":
            return _run_end(p)
        case _:
            return _json(p)


def _node_exit(p: dict[str, JsonValue]) -> str:
    update = _dict(p["update"])
    parts = [f"<- {p['node']}"]
    filled = sorted(field for field, value in update.items() if value is not None)
    if filled:
        parts.append(f"set {', '.join(filled)}")
    if update.get("outcome") is not None:
        parts.append(f"outcome {update['outcome']}")
    stop = update.get("stop")
    if stop is not None:
        reason = _dict(stop)
        parts.append(f"stop {reason['reason']}: {reason['detail']}")
    return " · ".join(parts)


def _llm_call(p: dict[str, JsonValue]) -> str:
    kind = f"{p['kind']} {p['schema']}" if p.get("schema") else str(p["kind"])
    if p.get("error"):
        return f"{kind} · error: {p['error']}"
    calls = [str(_dict(call)["name"]) for call in _list(p.get("tool_calls", []))]
    asked = f" · asked for {', '.join(calls)}" if calls else ""
    return (
        f"{kind} · {p['model']} · {int(_num_value(p['tokens_in'])):,} in / "
        f"{int(_num_value(p['tokens_out'])):,} out · ${_num_value(p['cost_usd']):.4f} · "
        f"{_num_value(p['latency_s']):.1f}s{asked}"
    )


def _tool_result(p: dict[str, JsonValue]) -> str:
    if p["ok"]:
        return f"{p['id']} ok"
    result = _dict(_dict(p["record"])["result"])
    if "code" in result:
        return f"{p['id']} failed ({result['code']}: {result['message']})"
    return f"{p['id']} refused: {result.get('reason')}"


def _run_end(p: dict[str, JsonValue]) -> str:
    if p.get("error") is not None:
        error = _dict(p["error"])
        return f"error {error['type']}: {error['message']}"
    result = _dict(p["result"])
    parts = [f"outcome {result['outcome']}"]
    escalation = result.get("escalation")
    if escalation is not None:
        parts.append(f"escalated: {_dict(escalation)['reason']}")
    usage = _dict(result["usage"])
    parts.append(
        f"{usage['tool_calls']} tool calls, {usage['llm_calls']} model calls, "
        f"{int(_num_value(usage['tokens_in'])) + int(_num_value(usage['tokens_out'])):,} tokens, "
        f"${_num_value(usage['cost_usd']):.4f}"
    )
    return " · ".join(parts)


def _dict(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise TypeError("expected an object")
    return value


def _list(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise TypeError("expected a list")
    return value


def _num_value(value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("expected a number")
    return float(value)


def _num(value: JsonValue) -> str:
    return f"{_num_value(value):g}"


def _json(value: JsonValue) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, default=str)


def _clip(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[: MAX_LINE_CHARS - 3] + "..."
