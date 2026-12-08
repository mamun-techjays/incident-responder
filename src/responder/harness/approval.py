"""The approval gate (SPEC §5.1, ENGINEERING C3).

Every state-changing action needs an `ApprovedAction`, and only `ApprovalGate.request` can make
one: the constructor demands a key private to this module, and the gate remembers every approval
it issued, so the executor can refuse a copy or an object built some other way.

Policies decide; the gate enforces. A policy that raises a `ResponderError` counts as a denial
(fail closed). The decision records who made it, so the trace shows a human, the eval
auto-approver or a test policy.
"""

import weakref
from collections.abc import Callable, Iterable
from typing import Final, Protocol, TypeGuard

from responder.errors import ApprovalError, ResponderError
from responder.types import ActionName, ApprovalDecision, ApprovalRequest, Approver, ProposedAction

_GATE_KEY: Final = object()


class ApprovedAction:
    """An action a policy approved. Only the gate can build one; it cannot be changed."""

    __slots__ = ("__weakref__", "_action", "_decision")

    _action: ProposedAction
    _decision: ApprovalDecision

    def __init__(self, action: ProposedAction, decision: ApprovalDecision, *, key: object) -> None:
        if key is not _GATE_KEY:
            raise ApprovalError("an ApprovedAction can only be made by the approval gate")
        if not decision.approved:
            raise ApprovalError("a denied action cannot be approved")
        object.__setattr__(self, "_action", action)
        object.__setattr__(self, "_decision", decision)

    def __setattr__(self, name: str, value: object) -> None:
        raise ApprovalError("an ApprovedAction cannot be changed")

    def __reduce__(self) -> str | tuple[object, ...]:
        raise ApprovalError("an ApprovedAction cannot be copied or pickled")

    @property
    def action(self) -> ProposedAction:
        return self._action

    @property
    def decision(self) -> ApprovalDecision:
        return self._decision

    def __repr__(self) -> str:
        return f"ApprovedAction({self._action.action.value}, by {self._decision.approver})"


class ApprovalPolicy(Protocol):
    """Decides on one approval request. Implementations: see below."""

    @property
    def approver(self) -> Approver: ...

    def decide(self, request: ApprovalRequest) -> ApprovalDecision: ...


class DenyAll:
    """Denies everything. For tests, and the safe default when no one can be asked."""

    @property
    def approver(self) -> Approver:
        return "deny_all"

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(
            approved=False, approver=self.approver, reason="every action is denied (DenyAll)"
        )


class AutoApproveSandbox:
    """Approves the listed actions without asking. Only for runs against the simulator (evals,
    offline demos); the trace records `auto_sandbox` as the approver."""

    @property
    def approver(self) -> Approver:
        return "auto_sandbox"

    def __init__(self, allowed_actions: Iterable[ActionName] = tuple(ActionName)) -> None:
        self._allowed = frozenset(allowed_actions)

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        if request.action.action not in self._allowed:
            return ApprovalDecision(
                approved=False,
                approver=self.approver,
                reason=f"{request.action.action.value} is not on the auto-approve list",
            )
        return ApprovalDecision(
            approved=True, approver=self.approver, reason="auto-approved in the simulator sandbox"
        )


class InteractiveApproval:
    """Asks a person at the terminal. Denies when there is no terminal to ask."""

    @property
    def approver(self) -> Approver:
        return "human_cli"

    def __init__(
        self, confirm: Callable[[ApprovalRequest], bool], is_tty: Callable[[], bool]
    ) -> None:
        self._confirm = confirm
        self._is_tty = is_tty

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        if not self._is_tty():
            return ApprovalDecision(
                approved=False, approver=self.approver, reason="no terminal to ask for approval"
            )
        approved = self._confirm(request)
        return ApprovalDecision(
            approved=approved,
            approver=self.approver,
            reason="approved at the terminal" if approved else "denied at the terminal",
        )


class UIApproval:
    """Asks a person in the UI (T2.11).

    A UI run pauses before the approve step (`AgentSession`) and resumes with the person's answer,
    which is recorded here with `answer`, then read once by `decide` when the approve step asks the
    gate. With no answer recorded it denies, so a run that is not paused can never be approved.
    """

    __slots__ = ("_answer",)

    def __init__(self) -> None:
        self._answer: bool | None = None

    @property
    def approver(self) -> Approver:
        return "human_ui"

    def answer(self, approved: bool) -> None:
        """Record the person's answer to the request the run is paused on."""
        if self._answer is not None:
            raise ApprovalError("an answer is already waiting for the approve step")
        self._answer = approved

    def decide(self, request: ApprovalRequest) -> ApprovalDecision:
        answer, self._answer = self._answer, None
        if answer is None:
            return ApprovalDecision(
                approved=False, approver=self.approver, reason="no answer from the UI"
            )
        return ApprovalDecision(
            approved=answer,
            approver=self.approver,
            reason="approved in the UI" if answer else "denied in the UI",
        )


class PendingApproval:
    """Holds one approved action between the approve and apply steps of a run.

    Agent state is plain data (the UI pauses and resumes it, T2.11), and an `ApprovedAction` can be
    neither copied nor pickled, so the approval waits here, in the run's deps. Holding one does not
    let anything run: the executor still checks it with the gate and redeems a broker token.
    """

    __slots__ = ("_held",)

    def __init__(self) -> None:
        self._held: ApprovedAction | None = None

    @property
    def waiting(self) -> bool:
        return self._held is not None

    def hold(self, approved: ApprovedAction) -> None:
        if self._held is not None:
            raise ApprovalError("an approved action is already waiting to be applied")
        self._held = approved

    def take(self) -> ApprovedAction:
        """The waiting approval, which then stops waiting. Raises if none is waiting."""
        approved = self._held
        if approved is None:
            raise ApprovalError("no approved action is waiting to be applied")
        self._held = None
        return approved


class ApprovalGate:
    """Asks the policy and, on approval, issues the only kind of object the executor accepts."""

    def __init__(self, policy: ApprovalPolicy) -> None:
        self._policy = policy
        self._issued: weakref.WeakSet[ApprovedAction] = weakref.WeakSet()

    @property
    def approver(self) -> Approver:
        return self._policy.approver

    def request(self, request: ApprovalRequest) -> tuple[ApprovalDecision, ApprovedAction | None]:
        """The decision, plus the approved action when it was approved."""
        try:
            decision = self._policy.decide(request)
        except ResponderError as err:
            decision = ApprovalDecision(
                approved=False,
                approver=self._policy.approver,
                reason=f"the approval policy failed, so the action is denied: {type(err).__name__}",
            )
        if decision.approver != self._policy.approver:
            raise ApprovalError(
                f"policy {self._policy.approver} answered as {decision.approver}; refusing"
            )
        if not decision.approved:
            return decision, None
        approved = ApprovedAction(request.action, decision, key=_GATE_KEY)
        self._issued.add(approved)
        return decision, approved

    def issued(self, approved: object) -> TypeGuard[ApprovedAction]:
        """True only for an `ApprovedAction` this gate issued (not a copy, not a forgery)."""
        return isinstance(approved, ApprovedAction) and approved in self._issued
