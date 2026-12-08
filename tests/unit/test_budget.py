"""Run budgets (SPEC §5.8): every limit is enforced in code (T1.5)."""

import pytest

from responder.config import BudgetConfig
from responder.errors import BudgetExceeded
from responder.harness.budget import BudgetTracker
from responder.llm.fake import reply

BUDGET = BudgetConfig(
    max_tool_calls=2, max_llm_calls=2, max_tokens=1000, max_fix_attempts=2, max_cost_usd=0.10
)


def test_tool_calls_up_to_the_limit_then_breach_without_counting_it() -> None:
    tracker = BudgetTracker(BUDGET)
    tracker.charge_tool_call()
    tracker.charge_tool_call()

    with pytest.raises(BudgetExceeded) as raised:
        tracker.charge_tool_call()

    assert raised.value.limit == "max_tool_calls"
    assert tracker.usage.tool_calls == 2  # the refused call was never run


def test_llm_usage_is_added_and_checked() -> None:
    tracker = BudgetTracker(BUDGET)

    tracker.charge_llm(reply(tokens_in=300, tokens_out=100, cost_usd=0.02))

    usage = tracker.usage
    assert (usage.llm_calls, usage.tokens_in, usage.tokens_out) == (1, 300, 100)
    assert usage.cost_usd == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("tokens_in", "cost", "limit"),
    [(1001, 0.0, "max_tokens"), (10, 0.11, "max_cost_usd")],
)
def test_llm_charge_over_a_limit_breaches_but_still_counts(
    tokens_in: int, cost: float, limit: str
) -> None:
    tracker = BudgetTracker(BUDGET)

    with pytest.raises(BudgetExceeded) as raised:
        tracker.charge_llm(reply(tokens_in=tokens_in, cost_usd=cost))

    assert raised.value.limit == limit
    assert tracker.usage.llm_calls == 1  # the call happened and was paid for


def test_repairs_count_as_llm_calls() -> None:
    tracker = BudgetTracker(BUDGET)
    combined = reply().plus(reply())

    tracker.charge_llm(combined)

    assert tracker.usage.llm_calls == 2


def test_headroom_check_before_an_llm_call() -> None:
    tracker = BudgetTracker(BUDGET)
    tracker.check_llm_headroom()
    tracker.charge_llm(reply())
    tracker.charge_llm(reply())

    with pytest.raises(BudgetExceeded) as raised:
        tracker.check_llm_headroom()

    assert raised.value.limit == "max_llm_calls"
    assert "2 of 2" in str(raised.value)


def test_fix_attempts_up_to_the_limit_then_breach_without_counting_it() -> None:
    tracker = BudgetTracker(BUDGET)
    assert tracker.fix_attempts_left == 2
    tracker.charge_fix_attempt()
    tracker.charge_fix_attempt()
    assert tracker.fix_attempts_left == 0

    with pytest.raises(BudgetExceeded) as raised:
        tracker.charge_fix_attempt()

    assert raised.value.limit == "max_fix_attempts"
    assert tracker.fix_attempts_left == 0


def test_a_zero_fix_budget_allows_no_fix() -> None:
    tracker = BudgetTracker(BUDGET.model_copy(update={"max_fix_attempts": 0}))

    with pytest.raises(BudgetExceeded, match="max_fix_attempts"):
        tracker.charge_fix_attempt()
