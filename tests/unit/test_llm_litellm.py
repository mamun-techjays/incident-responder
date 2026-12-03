"""LiteLLMClient against LiteLLM's own offline mocks: no network, no keys (T1.4, SPEC §7)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import litellm
import pytest
from pydantic import BaseModel, ConfigDict

from responder.config import load_models_config
from responder.errors import ConfigError, LLMError
from responder.llm.client import Message
from responder.llm.litellm_client import LiteLLMClient
from responder.llm.pricing import cost_usd
from responder.types import ToolSpec

MODELS = load_models_config(Path(__file__).resolve().parents[2] / "config" / "models.yaml")
SPEC = ToolSpec(
    name="read_config",
    description="Show config.",
    parameters={"type": "object", "properties": {"service": {"type": "string"}}},
)
MESSAGES = [Message(role="system", content="You are on call."), Message(role="user", content="go")]


class Recorder:
    """Stands in for `litellm.completion`: records kwargs, answers with LiteLLM's mock response."""

    def __init__(self, **mock: Any) -> None:
        self.mock = mock
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return litellm.completion(**kwargs, **self.mock)


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    culprit: str


def _ticks(*values: float) -> Callable[[], float]:
    it = iter(values)
    return lambda: next(it)


@pytest.mark.parametrize("alias", ["primary", "small", "large"])
def test_alias_picks_the_model_with_no_code_change(alias: str) -> None:
    recorder = Recorder(mock_response="ok")
    client = LiteLLMClient(alias, MODELS, completion=recorder)

    response = client.complete(MESSAGES)

    sent = recorder.calls[0]
    assert sent["model"] == MODELS.models[alias].model
    assert sent["reasoning_effort"] == "low"
    assert "temperature" not in sent  # ADR-0005
    assert response.model == MODELS.models[alias].model
    assert client.alias == alias


def test_default_alias_is_used_when_none_is_given() -> None:
    assert LiteLLMClient(None, MODELS, completion=Recorder()).alias == "primary"


def test_unknown_alias_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        LiteLLMClient("huge", MODELS, completion=Recorder())


def test_response_text_usage_cost_and_latency() -> None:
    client = LiteLLMClient(
        "small", MODELS, completion=Recorder(mock_response="hello"), clock=_ticks(10.0, 10.25)
    )

    response = client.complete(MESSAGES)

    assert response.text == "hello"
    assert response.tool_calls == []
    assert response.finish_reason == "stop"
    assert response.tokens_in > 0 and response.tokens_out > 0
    expected = cost_usd(response.tokens_in, response.tokens_out, MODELS.models["small"])
    assert response.cost_usd == pytest.approx(expected)  # from our table, not LiteLLM's
    assert response.latency_s == pytest.approx(0.25)
    assert response.calls == 1


def test_tools_and_tool_call_round_trip() -> None:
    signed_id = "call_1__thought__c2lnbmF0dXJl"  # how LiteLLM carries Gemini thought signatures
    mocked = [
        {
            "id": signed_id,
            "type": "function",
            "function": {"name": "read_config", "arguments": '{"service": "api"}'},
        }
    ]
    recorder = Recorder(mock_tool_calls=mocked)
    client = LiteLLMClient("large", MODELS, completion=recorder)

    first = client.complete(MESSAGES, tools=[SPEC])

    assert recorder.calls[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_config",
                "description": "Show config.",
                "parameters": SPEC.parameters,
            },
        }
    ]
    call = first.tool_calls[0]
    assert (call.id, call.name, call.arguments) == (signed_id, "read_config", {"service": "api"})

    history = [
        *MESSAGES,
        Message(role="assistant", content="", tool_calls=[call]),
        Message(role="tool", content='{"values": {}}', tool_call_id=call.id, name=call.name),
    ]
    recorder.mock = {"mock_response": "done"}
    client.complete(history, tools=[SPEC])

    sent = recorder.calls[1]["messages"]
    assert sent[2]["tool_calls"] == [
        {
            "id": signed_id,
            "type": "function",
            "function": {"name": "read_config", "arguments": '{"service": "api"}'},
        }
    ]
    assert sent[3] == {
        "role": "tool",
        "tool_call_id": signed_id,
        "name": "read_config",
        "content": '{"values": {}}',
    }


def test_unparseable_tool_arguments_are_kept_raw() -> None:
    mocked = [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{oops"}}]
    client = LiteLLMClient("small", MODELS, completion=Recorder(mock_tool_calls=mocked))

    call = client.complete(MESSAGES).tool_calls[0]

    assert call.raw_arguments == "{oops"
    assert call.arguments is None


def test_structured_output_uses_json_schema_mode() -> None:
    recorder = Recorder(mock_response='{"culprit": "api"}')
    client = LiteLLMClient("primary", MODELS, completion=recorder)

    verdict, response = client.complete_structured(MESSAGES, Verdict)

    assert verdict == Verdict(culprit="api")
    fmt = recorder.calls[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "Verdict"
    assert fmt["json_schema"]["strict"] is False
    assert fmt["json_schema"]["schema"] == Verdict.model_json_schema()
    assert recorder.calls[0]["messages"] == [m.model_dump(exclude_defaults=True) for m in MESSAGES]
    assert response.calls == 1


def test_structured_output_in_json_object_mode_adds_the_schema_to_the_prompt() -> None:
    config = MODELS.model_copy(
        update={
            "models": {
                **MODELS.models,
                "small": MODELS.models["small"].model_copy(
                    update={"structured_output": "json_object"}
                ),
            }
        }
    )
    recorder = Recorder(mock_response='{"culprit": "db"}')
    client = LiteLLMClient("small", config, completion=recorder)

    verdict, _ = client.complete_structured(MESSAGES, Verdict)

    assert verdict.culprit == "db"
    assert recorder.calls[0]["response_format"] == {"type": "json_object"}
    instruction = recorder.calls[0]["messages"][-1]
    assert instruction["role"] == "user"
    assert "JSON" in instruction["content"] and '"culprit"' in instruction["content"]


def test_structured_repair_goes_through_litellm_too() -> None:
    replies = iter(['{"wrong": 1}', '{"culprit": "api"}'])
    recorder = Recorder()

    def completion(**kwargs: Any) -> Any:
        recorder.mock = {"mock_response": next(replies)}
        return recorder(**kwargs)

    client = LiteLLMClient("primary", MODELS, completion=completion)

    verdict, response = client.complete_structured(MESSAGES, Verdict)

    assert verdict.culprit == "api"
    assert response.calls == 2
    assert recorder.calls[1]["messages"][-1]["role"] == "user"


def test_provider_errors_are_wrapped_without_their_message() -> None:
    def failing(**kwargs: Any) -> Any:
        raise litellm.exceptions.AuthenticationError(
            message="Incorrect API key provided: sk-proj-abc123***",
            llm_provider="openai",
            model="x",
        )

    client = LiteLLMClient("primary", MODELS, completion=failing)

    with pytest.raises(LLMError) as raised:
        client.complete(MESSAGES)

    assert "AuthenticationError" in str(raised.value)
    assert "primary" in str(raised.value)
    assert "sk-" not in str(raised.value)


def test_max_tokens_is_passed_when_given() -> None:
    recorder = Recorder(mock_response="ok")
    client = LiteLLMClient("small", MODELS, completion=recorder)

    client.complete(MESSAGES)
    client.complete(MESSAGES, max_tokens=300)

    assert "max_tokens" not in recorder.calls[0]
    assert recorder.calls[1]["max_tokens"] == 300
