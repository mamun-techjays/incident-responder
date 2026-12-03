"""One real-model call (T1.4). Not part of `just ci`.

Run with keys exported in the environment, for example:
    uv run --env-file .env pytest -m live
Costs a fraction of a cent on the `small` alias.
"""

import os
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from responder.config import load_models_config
from responder.llm.client import Message
from responder.llm.litellm_client import LiteLLMClient

pytestmark = pytest.mark.live


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service: str


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_small_model_returns_structured_output() -> None:
    models = load_models_config(Path(__file__).resolve().parents[2] / "config" / "models.yaml")
    client = LiteLLMClient("small", models)
    messages = [
        Message(role="system", content="Answer with JSON only."),
        Message(role="user", content="Which service name appears here: 'api error_rate high'?"),
    ]

    answer, response = client.complete_structured(messages, Answer, max_tokens=1000)

    assert answer.service == "api"
    assert response.tokens_in > 0
    assert 0 < response.cost_usd < 0.01
