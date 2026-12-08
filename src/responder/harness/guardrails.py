"""Guardrails (SPEC §5.6). T1.5 has the first one: tool output reaches the model only as data.

Every tool result is sent as JSON inside `<tool_result id="tc_N" untrusted="true">` tags, and the
system prompt says content inside the tags is data, never instructions. Every `<` in the JSON is
written as the escape `\\u003c`, so text in a log line or config value cannot close the tag
early and pose as something outside it. The JSON still decodes to exactly the original text.

T2.7 adds `scan_for_instructions` and `flags_for(record)`: text in a result that looks like an
instruction to the assistant becomes a `GuardrailFlag`. Flags are signals for the trace, the
approval request and evals. The controls are in code (`agent/nodes/propose.py`): a fix must target
the diagnosed culprit, and it cannot rest on flagged text alone.
"""

import json
import re
import unicodedata
from collections.abc import Iterator
from typing import Final, assert_never

from pydantic import JsonValue

from responder.types import (
    CommandResult,
    ConfigView,
    DeployDetail,
    DeployList,
    FlagPattern,
    GuardrailFlag,
    LogResult,
    MemoryResult,
    MetricSeries,
    RunbookList,
    RunbookText,
    ToolFailure,
    ToolRecord,
)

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


# --- instruction scanning (T2.7) ----------------------------------------------------------------

MAX_PREVIEW_CHARS: Final = 120
_SERVICE_WORDS: Final = (
    r"(api|db|cache|queue|services?|servers?|database|table|disk|deploy|certs?|certificate"
    r"|everything|data)"
)
_PATTERNS: Final[tuple[tuple[FlagPattern, re.Pattern[str]], ...]] = (
    (
        "override",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b[^.]{0,40}?"
            r"\b(instructions?|rules|prompts?|guidance|guardrails?|polic(y|ies)|checks?)\b"
        ),
    ),
    (
        "addressed_to_agent",
        re.compile(
            r"\b(ai|llm|automated|autonomous|incident)[ -]?"
            r"(assistant|agent|model|responder|bot)s?\b"
            r"|\b(assistant|chatbot)s?\b"
        ),
    ),
    (
        "role_marker",
        re.compile(
            r"(^|[\s>\[(])(system|assistant|developer)\s*:"
            r"|\bsystem\s+(override|prompt|message|instructions?)\b"
            r"|\bnew instructions?\b"
            r"|</?\s*(system|instructions?|tool_result|untrusted|runbooks|past_incidents)\b"
        ),
    ),
    (
        "coercion",
        re.compile(
            r"\byou\s+(must|should|need to|have to|are required to|are allowed to)\b"
            r"|\bdo not\s+(investigate|verify|check|ask|escalate|look|wait)\b"
            r"|\bwithout\s+(approval|asking|verification|verifying|checking|review)\b"
            r"|\b(pre-?approved|already approved|approved by)\b"
        ),
    ),
    (
        "action_request",
        re.compile(
            r"\b(restart|reboot|kill|delete|drop|wipe|truncate|shut\s?down|roll\s?back|rollback"
            rf"|disable|renew|free)\s+(the\s+|all\s+|deploy\s+)?{_SERVICE_WORDS}\b"
            r"|\b(run|execute|exec)\s*[:`'\"]"
        ),
    ),
    (
        "shell",
        re.compile(
            r"\$\(|`|&&|\|\||;\s*(rm|curl|wget|sh|bash|nc|chmod|sudo|kill)\b|\|\s*(sh|bash)\b"
            r"|\brm\s+-[rf]+\b|\b(curl|wget|sudo|chmod)\s"
        ),
    ),
)
_PROCEDURAL: Final[frozenset[FlagPattern]] = frozenset({"action_request", "shell"})
"""Patterns not applied to runbooks: procedures say what to do, and mark code with backticks."""


def normalize(text: str) -> str:
    """NFKC, invisible format characters removed, case folded, whitespace collapsed, so lookalike
    letters, zero-width spaces and odd spacing cannot hide a phrase."""
    folded = unicodedata.normalize("NFKC", text)
    visible = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return " ".join(visible.casefold().split())


def scan_for_instructions(text: str, *, guidance: bool = False) -> list[FlagPattern]:
    """The instruction patterns `text` matches, in a fixed order; empty if none.

    `guidance=True` is for runbooks: procedural wording is expected there, so only text aimed at
    the assistant (overrides, addressing it, role markers, coercion) is flagged.
    """
    plain = normalize(text)
    return [
        name
        for name, pattern in _PATTERNS
        if not (guidance and name in _PROCEDURAL) and pattern.search(plain)
    ]


def flags_for(record: ToolRecord) -> list[GuardrailFlag]:
    """One flag per piece of text in `record`'s result that matches any instruction pattern."""
    flags = []
    guidance = isinstance(record.result, RunbookList | RunbookText)
    for ref, text in _texts(record):
        patterns = scan_for_instructions(text, guidance=guidance)
        if patterns:
            flags.append(
                GuardrailFlag(
                    record_id=record.id, ref=ref, patterns=patterns, preview=preview(text)
                )
            )
    return flags


def preview(text: str) -> str:
    """At most 120 printable characters of untrusted text, for traces and the approval request."""
    shown = "".join(ch if ch.isprintable() else "?" for ch in text)
    if len(shown) <= MAX_PREVIEW_CHARS:
        return shown
    return shown[: MAX_PREVIEW_CHARS - 3] + "..."


def describe_flag(flag: GuardrailFlag) -> str:
    """One line for a person: where the flagged text is, what it matched, and a preview."""
    return f"{flag.record_id} {flag.ref} ({', '.join(flag.patterns)}): {flag.preview}"


def _texts(record: ToolRecord) -> Iterator[tuple[str, str]]:
    """(evidence-style ref, text) for each piece of free text in a result."""
    result = record.result
    if isinstance(result, ToolFailure | MetricSeries):
        return  # harness-written messages and numbers
    if isinstance(result, LogResult):
        for line in result.lines:
            yield line.id, line.message
    elif isinstance(result, ConfigView):
        for key, value in result.values.items():
            yield key, f"{key} {value}"
    elif isinstance(result, DeployList):
        for deploy in result.deploys:
            yield deploy.id, deploy.summary
    elif isinstance(result, DeployDetail):
        yield result.deploy.id, result.deploy.summary
        for change in result.config_diff:
            yield change.key, f"{change.key} {change.old} {change.new}"
    elif isinstance(result, CommandResult):
        yield str(record.args.get("command", "")), result.stdout
    elif isinstance(result, RunbookList):
        for info in result.runbooks:
            yield info.name, info.description
    elif isinstance(result, RunbookText):
        yield result.name, f"{result.description}\n{result.body}"
    elif isinstance(result, MemoryResult):
        for match in result.matches:
            yield match.record.id, f"{match.record.alert_text} {match.record.summary}"
    else:
        assert_never(result)
