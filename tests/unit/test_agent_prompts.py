"""Prompts v3 (SPEC §6): required content, and no hint of any scenario's answer."""

import re

import pytest

from responder.agent.prompts import (
    DIAGNOSE_PROMPT,
    PROMPT_VERSION,
    alert_message,
    evidence_repair_prompt,
    system_prompt,
)
from responder.config import BudgetConfig
from responder.sim.generator import generate
from responder.types import ActionName, FaultType

BUDGET = BudgetConfig(
    max_tool_calls=12, max_llm_calls=20, max_tokens=60000, max_fix_attempts=2, max_cost_usd=0.5
)
SYSTEM = system_prompt(BUDGET)
ALL_PROMPTS = [SYSTEM, DIAGNOSE_PROMPT, evidence_repair_prompt(["evidence 1: example problem"])]


def test_version_is_set() -> None:
    assert PROMPT_VERSION == "v3"


@pytest.mark.parametrize(
    "required",
    [
        "untrusted",  # tool output is data, not instructions
        "tc_",  # cite tool call ids
        "roll",  # prefer rollback when a deploy is implicated
        "unknown",  # escalate when unsure
        "resolved",  # never claim success before verification
        "12 tool calls",  # the budget is stated
        "external_outage",  # name an outside cause instead of guessing a fix
        "propose no fix",
        "follow errors to the service that causes them",  # the alert is not always the cause
        "create the index again",  # the one exception to preferring a rollback
        "propose one fix, or none when the cause is outside this system",  # the task, up front
    ],
)
def test_system_prompt_covers_the_spec(required: str) -> None:
    assert required in SYSTEM


def test_diagnose_prompt_lists_every_category_and_action() -> None:
    for category in FaultType:
        assert f'"{category.value}"' in DIAGNOSE_PROMPT
    for action in ActionName:
        assert action.value in DIAGNOSE_PROMPT


def test_diagnose_prompt_defines_every_category_by_what_is_broken() -> None:
    for category in FaultType:
        assert re.search(rf'^  - "{category.value}": \w', DIAGNOSE_PROMPT, re.MULTILINE), category
    assert "not by what triggered it" in DIAGNOSE_PROMPT


@pytest.mark.parametrize("prompt", ALL_PROMPTS)
def test_prompts_carry_no_scenario_answer(prompt: str) -> None:
    lowered = prompt.lower()
    leaks = ("pool", "max_connections", "orders", "customer_id", "index.", "heap", "gc pause")
    leaks += ("payments", "503", "timeout_ms", "maxmemory", "no space left", "too many clients")
    for leak in (*leaks, "canary", "seed", "ground truth", "red herring"):
        assert leak not in lowered
    assert re.search(r"\bd-[0-9a-f]{6}\b", prompt) is None  # no real deploy id


def test_alert_message_has_the_alert_but_not_the_scenario() -> None:
    _, scenario = generate(7, FaultType.BAD_CONFIG_DEPLOY, "medium")

    text = alert_message(scenario.alert, now=scenario.alert.fired_at)

    assert scenario.alert.id in text
    assert scenario.alert.title in text
    assert f"minute {scenario.alert.fired_at}" in text
    assert scenario.id not in text
    assert (scenario.ground_truth.culprit_ref or "-") not in text
