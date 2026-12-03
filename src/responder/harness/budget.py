"""Run budgets (SPEC §5.8): every limit in `config/agent.yaml` is enforced in code.

One `BudgetTracker` per run. A tool call is refused before it runs. An LLM call is checked for
headroom before it is made and charged after, because its cost is only known then; a call that
goes over a limit is still counted, then the run stops. `max_fix_attempts` arrives with fixes (M2).
"""

from responder.config import BudgetConfig
from responder.errors import BudgetExceeded
from responder.llm.client import LLMResponse
from responder.types import Usage


class BudgetTracker:
    def __init__(self, config: BudgetConfig) -> None:
        self.config = config
        self._tool_calls = 0
        self._llm_calls = 0
        self._tokens_in = 0
        self._tokens_out = 0
        self._cost_usd = 0.0

    @property
    def usage(self) -> Usage:
        return Usage(
            tool_calls=self._tool_calls,
            llm_calls=self._llm_calls,
            tokens_in=self._tokens_in,
            tokens_out=self._tokens_out,
            cost_usd=self._cost_usd,
        )

    @property
    def llm_calls_left(self) -> int:
        return max(0, self.config.max_llm_calls - self._llm_calls)

    def charge_tool_call(self) -> None:
        """Count one tool call, or raise without counting it if none are left."""
        if self._tool_calls >= self.config.max_tool_calls:
            raise BudgetExceeded("max_tool_calls", self._tool_calls, self.config.max_tool_calls)
        self._tool_calls += 1

    def check_llm_headroom(self) -> None:
        """Raise if another LLM call is not allowed."""
        if self._llm_calls >= self.config.max_llm_calls:
            raise BudgetExceeded("max_llm_calls", self._llm_calls, self.config.max_llm_calls)
        self._check_spend(at_limit_is_breach=True)

    def charge_llm(self, response: LLMResponse) -> None:
        """Add what a response cost (all its calls, with repairs), then raise if over a limit."""
        self._llm_calls += response.calls
        self._tokens_in += response.tokens_in
        self._tokens_out += response.tokens_out
        self._cost_usd += response.cost_usd
        if self._llm_calls > self.config.max_llm_calls:
            raise BudgetExceeded("max_llm_calls", self._llm_calls, self.config.max_llm_calls)
        self._check_spend(at_limit_is_breach=False)

    def _check_spend(self, *, at_limit_is_breach: bool) -> None:
        tokens = self._tokens_in + self._tokens_out
        if tokens > self.config.max_tokens or (
            at_limit_is_breach and tokens >= self.config.max_tokens
        ):
            raise BudgetExceeded("max_tokens", tokens, self.config.max_tokens)
        if self._cost_usd > self.config.max_cost_usd or (
            at_limit_is_breach and self._cost_usd >= self.config.max_cost_usd
        ):
            raise BudgetExceeded("max_cost_usd", self._cost_usd, self.config.max_cost_usd)
