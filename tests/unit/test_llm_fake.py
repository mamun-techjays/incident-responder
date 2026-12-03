"""FakeLLM, structured output with repair, messages and pricing (T1.4, SPEC §7)."""

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from responder.config import ModelConfig
from responder.errors import LLMError, StructuredOutputError
from responder.llm.client import (
    LLMRequest,
    LLMResponse,
    Message,
    ToolCall,
    make_tool_call,
    parse_tool_arguments,
)
from responder.llm.fake import FakeLLM, reply
from responder.llm.pricing import cost_usd
from responder.types import ToolSpec


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    culprit: str
    confidence: float


GOOD = '{"culprit": "api", "confidence": 0.9}'
SPEC = ToolSpec(name="read_config", description="Show config.", parameters={"type": "object"})


def _user(text: str) -> list[Message]:
    return [Message(role="system", content="You are on call."), Message(role="user", content=text)]


# --- scripted completions ------------------------------------------------------------------------


def test_fake_returns_scripted_responses_in_order_and_records_requests() -> None:
    call = make_tool_call("read_config", {"service": "api"}, call_id="call_1")
    fake = FakeLLM([reply(tool_calls=[call]), reply("done")])

    first = fake.complete(_user("investigate"), tools=[SPEC])
    second = fake.complete(_user("again"))

    assert first.tool_calls == [call]
    assert second.text == "done"
    assert [r.messages[-1].content for r in fake.requests] == ["investigate", "again"]
    assert fake.requests[0].tools == [SPEC]
    assert fake.requests[1].tools == []
    assert fake.remaining == 0


def test_fake_step_can_be_a_function_of_the_request() -> None:
    def echo(request: LLMRequest) -> LLMResponse:
        return reply(f"saw {len(request.messages)} messages")

    fake = FakeLLM([echo])

    assert fake.complete(_user("x")).text == "saw 2 messages"


def test_fake_fails_loudly_when_the_script_runs_out() -> None:
    fake = FakeLLM([reply("only one")])
    fake.complete(_user("a"))

    with pytest.raises(LLMError, match="exhausted"):
        fake.complete(_user("b"))


# --- structured output -----------------------------------------------------------------------


def test_structured_output_parses_a_valid_reply() -> None:
    fake = FakeLLM([reply(GOOD, tokens_in=100, tokens_out=20, cost_usd=0.001)])

    verdict, response = fake.complete_structured(_user("diagnose"), Verdict)

    assert verdict == Verdict(culprit="api", confidence=0.9)
    assert response.calls == 1
    assert fake.requests[0].response_schema == "Verdict"


def test_structured_output_accepts_a_fenced_json_block() -> None:
    fake = FakeLLM([reply(f"```json\n{GOOD}\n```")])

    verdict, _ = fake.complete_structured(_user("diagnose"), Verdict)

    assert verdict.culprit == "api"


def test_structured_output_repairs_bad_json_then_succeeds() -> None:
    fake = FakeLLM(
        [
            reply('{"culprit": "api", ', tokens_in=100, tokens_out=10, cost_usd=0.001),
            reply(GOOD, tokens_in=150, tokens_out=20, cost_usd=0.002),
        ]
    )

    verdict, response = fake.complete_structured(_user("diagnose"), Verdict)

    assert verdict.confidence == 0.9
    assert response.calls == 2
    assert (response.tokens_in, response.tokens_out) == (250, 30)
    assert response.cost_usd == pytest.approx(0.003)
    repair = fake.requests[1].messages
    assert repair[-2] == Message(role="assistant", content='{"culprit": "api", ')
    assert repair[-1].role == "user"
    assert "Verdict" in repair[-1].content and "JSON" in repair[-1].content


def test_structured_output_repairs_a_schema_mismatch() -> None:
    fake = FakeLLM([reply('{"culprit": "api"}'), reply(GOOD)])

    verdict, response = fake.complete_structured(_user("diagnose"), Verdict)

    assert verdict.culprit == "api"
    assert response.calls == 2
    assert "confidence" in fake.requests[1].messages[-1].content


def test_structured_output_gives_up_after_two_repairs() -> None:
    fake = FakeLLM([reply("nope", tokens_in=10, cost_usd=0.01) for _ in range(4)])

    with pytest.raises(StructuredOutputError) as raised:
        fake.complete_structured(_user("diagnose"), Verdict)

    assert raised.value.response.calls == 3  # first try + 2 repairs; all still charged
    assert raised.value.response.tokens_in == 30
    assert raised.value.response.cost_usd == pytest.approx(0.03)
    assert fake.remaining == 1


# --- messages and tool calls -------------------------------------------------------------------


def test_tool_message_needs_a_call_id() -> None:
    with pytest.raises(ValidationError):
        Message(role="tool", content="{}")

    assert Message(role="tool", content="{}", tool_call_id="call_1").tool_call_id == "call_1"


def test_only_assistant_messages_carry_tool_calls() -> None:
    call = make_tool_call("read_config", {"service": "api"})

    with pytest.raises(ValidationError):
        Message(role="user", content="x", tool_calls=[call])
    with pytest.raises(ValidationError):
        Message(role="user", content="x", tool_call_id="call_1")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"service": "api", "limit": 5}', {"service": "api", "limit": 5}),
        ("{}", {}),
        ('{"service": ', None),
        ('["api"]', None),
        ("", None),
    ],
)
def test_parse_tool_arguments(raw: str, expected: object) -> None:
    assert parse_tool_arguments(raw) == expected


def test_make_tool_call_keeps_raw_and_parsed_arguments() -> None:
    call = make_tool_call("search_logs", {"service": "api"}, call_id="call_9")

    assert call == ToolCall(
        id="call_9",
        name="search_logs",
        raw_arguments='{"service": "api"}',
        arguments={"service": "api"},
    )


# --- pricing -----------------------------------------------------------------------------------


def test_cost_comes_from_the_price_table() -> None:
    price = ModelConfig(model="openai/x", price_in_per_mtok=2.0, price_out_per_mtok=10.0)

    assert cost_usd(1_000_000, 1_000_000, price) == pytest.approx(12.0)
    assert cost_usd(1_500, 300, price) == pytest.approx(0.006)
    assert cost_usd(0, 0, price) == 0.0
