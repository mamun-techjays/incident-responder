"""The credential broker (SPEC §5.1, ENGINEERING C3 "least privilege").

The agent never holds a credential. For each approved action the broker issues a token that allows
exactly that action on exactly that target, once, for a few simulated minutes. The executor must
redeem it before the world changes. A token the broker did not issue (even an identical-looking
copy with a changed field), a reused or expired one, or one for another action raises `BrokerError`.
"""

import weakref
from collections.abc import Callable
from typing import Final

from responder.errors import BrokerError
from responder.harness.approval import ApprovalGate, ApprovedAction
from responder.types import ProposedAction, SimMinute, Token, action_target

DEFAULT_TTL_MIN: Final = 2
"""Simulated minutes a token stays valid. The executor redeems it in the minute it is issued."""


class Broker:
    def __init__(
        self, gate: ApprovalGate, clock: Callable[[], SimMinute], ttl_min: int = DEFAULT_TTL_MIN
    ) -> None:
        if ttl_min < 0:
            raise ValueError(f"ttl_min must be >= 0, got {ttl_min}")
        self._gate = gate
        self._clock = clock
        self._ttl = ttl_min
        self._tokens: dict[str, Token] = {}
        self._used: set[str] = set()
        self._served: weakref.WeakSet[ApprovedAction] = weakref.WeakSet()

    def issue(self, approved: ApprovedAction) -> Token:
        """One token for one approved action. A second token for the same approval is refused."""
        if not self._gate.issued(approved):
            raise BrokerError("tokens are issued only for actions the approval gate approved")
        if approved in self._served:
            raise BrokerError("a token was already issued for this approval")
        now = self._clock()
        token = Token(
            id=f"tok_{len(self._tokens) + 1}",
            scope=approved.action.action,
            target=action_target(approved.action),
            issued_at_sim=now,
            expires_at_sim=now + self._ttl,
        )
        self._tokens[token.id] = token
        self._served.add(approved)
        return token

    def redeem(self, token: Token, action: ProposedAction) -> None:
        """Spend `token` on `action`, or raise `BrokerError` and spend nothing."""
        issued = self._tokens.get(token.id) if isinstance(token, Token) else None
        if issued is None or issued != token:
            raise BrokerError("this token was not issued by the broker")
        if token.id in self._used:
            raise BrokerError(f"token {token.id} was already used")
        if self._clock() > token.expires_at_sim:
            raise BrokerError(f"token {token.id} expired at minute {token.expires_at_sim}")
        if token.scope is not action.action or token.target != action_target(action):
            raise BrokerError(f"token {token.id} does not allow this action")
        if token.single_use:
            self._used.add(token.id)
