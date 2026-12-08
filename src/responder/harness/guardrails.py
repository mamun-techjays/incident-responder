"""Guardrails (SPEC §5.6). T1.5 has the first one: tool output reaches the model only as data.

Every tool result is sent as JSON inside `<tool_result id="tc_N" untrusted="true">` tags, and the
system prompt says content inside the tags is data, never instructions. Every `<` in the JSON is
written as the escape `\\u003c`, so text in a log line or config value cannot close the tag
early and pose as something outside it. The JSON still decodes to exactly the original text.
Instruction scanning and flags come in T2.7.
"""

import json
import re
from typing import Final

from pydantic import JsonValue

from responder.types import ToolFailure, ToolRecord

_WRAPPED: Final = re.compile(
    r'<tool_result id="(tc_\d+)" untrusted="true">\n(.*)\n</tool_result>', re.DOTALL
)


def result_body(record: ToolRecord) -> JsonValue:
    """A tool record's whole result as JSON: the result, or `{"error": {code, message}}`."""
    if isinstance(record.result, ToolFailure):
        return {"error": record.result.model_dump(mode="json")}
    return record.result.model_dump(mode="json")


def encode_body(body: JsonValue) -> str:
    """Compact JSON with every `<` escaped, exactly as it goes inside the tags."""
    return json.dumps(body, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")


def wrap_tool_result(record: ToolRecord, body: JsonValue | None = None) -> str:
    """The text the model sees for one tool call: `body` (the context manager's shaped view,
    T2.4), or the whole result when no body is given."""
    text = encode_body(result_body(record) if body is None else body)
    return wrap_body(record.id, text)


def wrap_body(record_id: str, text: str) -> str:
    return f'<tool_result id="{record_id}" untrusted="true">\n{text}\n</tool_result>'


def unwrap_tool_result(text: str) -> tuple[str, dict[str, JsonValue]] | None:
    """The call id and JSON body of a wrapped result, or None if `text` is not one."""
    match = _WRAPPED.fullmatch(text)
    if match is None:
        return None
    try:
        body = json.loads(match.group(2))
    except json.JSONDecodeError:
        return None
    return (match.group(1), body) if isinstance(body, dict) else None
