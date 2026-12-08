"""Shared pytest fixtures. Tests run offline: no network, no API keys."""

import os
import re
from typing import Final

import pytest

# LiteLLM fetches a model price map from the internet at import time unless told not to. Tests
# never touch the network, and prices come from config/models.yaml anyway.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


SCENARIO_LEAKS: Final = (
    # fault details and config keys from the generated worlds
    "pool", "max_connections", "orders", "customer_id", "index.", "heap", "gc pause",
    "payments", "503", "timeout_ms", "maxmemory", "no space left", "too many clients",
    # harness internals that must never reach the model
    "canary", "seed", "ground truth", "red herring",
)  # fmt: skip
DEPLOY_ID: Final = re.compile(r"\bd-[0-9a-f]{6}\b")


def assert_no_scenario_answer(text: str) -> None:
    """Text the model reads describes the job, never a scenario: no fault details, config keys,
    deploy ids, seeds or canaries (prompts, runbooks)."""
    lowered = text.lower()
    for leak in SCENARIO_LEAKS:
        assert leak not in lowered, leak
    assert DEPLOY_ID.search(text) is None


@pytest.fixture
def no_scenario_answer() -> object:
    return assert_no_scenario_answer
