"""The sandbox executor: the only code that changes the simulated world (SPEC §5.1, ENGINEERING C1).

`run` accepts an `ApprovedAction` the gate issued and a broker token for it, and nothing else. It
redeems the token, then calls `World.apply`, which checks the token again. A test checks that no
other module in `src/` calls `World.apply` or `World._apply_action`.
"""

from responder.errors import ApprovalError
from responder.harness.approval import ApprovalGate
from responder.harness.broker import Broker
from responder.sim.world import World
from responder.types import ActionEffect, Token


class Executor:
    __slots__ = ("_broker", "_gate", "_world")

    def __init__(self, world: World, gate: ApprovalGate, broker: Broker) -> None:
        """`broker` must be built on the same `gate`."""
        self._world = world
        self._gate = gate
        self._broker = broker

    def run(self, approved: object, token: Token) -> ActionEffect:
        """Apply `approved` with `token`. Raises `ApprovalError`, `BrokerError` or `SimError`."""
        if not self._gate.issued(approved):
            raise ApprovalError("only an action approved by the gate can be executed")
        action = approved.action
        self._broker.redeem(token, action)
        return self._world.apply(action, token)
