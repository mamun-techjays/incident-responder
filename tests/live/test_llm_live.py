"""One real-model call (T1.4). Not part of `just ci`.

Run with keys exported in the environment, for example:
    uv run --env-file .env pytest -m live
Costs a fraction of a cent on the `small` alias. Skipped when that alias's provider key is unset.
"""

import os
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from responder.config import load_models_config
from responder.llm.client import Message
from responder.llm.litellm_client import LiteLLMClient

pytestmark = pytest.mark.live

MODELS = load_models_config(Path(__file__).resolve().parents[2] / "config" / "models.yaml")
_KEYS = {"openai/": "OPENAI_API_KEY", "gemini/": "GEMINI_API_KEY"}


def _key_for(alias: str) -> str:
    model = MODELS.resolve(alias).model
    return next(key for prefix, key in _KEYS.items() if model.startswith(prefix))


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service: str


@pytest.mark.skipif(not os.environ.get(_key_for("small")), reason=f"{_key_for('small')} not set")
def test_small_model_returns_structured_output() -> None:
    client = LiteLLMClient("small", MODELS)
    messages = [
        Message(role="system", content="Answer with JSON only."),
        Message(role="user", content="Which service name appears here: 'api error_rate high'?"),
    ]

    answer, response = client.complete_structured(messages, Answer, max_tokens=1000)

    assert answer.service == "api"
    assert response.tokens_in > 0
    assert 0 < response.cost_usd < 0.01
