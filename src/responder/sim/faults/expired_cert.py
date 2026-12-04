"""`expired_cert`: the queue's TLS certificate expires. No deploy is involved.

queue cert_days_left counts down to 0 (fractions of a day before expiry), and queue logs a WARN
about it every hour. From the minute it expires every TLS handshake to the queue fails: queue
error_rate jumps, queue logs "certificate has expired", and api fails to publish to the queue.

Renewing the certificate (`renew_cert` on queue, the only fix) gives it 90 days and the handshakes
succeed again. The queue's earlier deploy is innocent: rolling it back, or restarting the queue,
changes nothing.
"""

from collections.abc import Mapping
from typing import Final

from responder.errors import SimError
from responder.sim.effects import Effects, LogEvent, StateView
from responder.sim.faults.base import AlertRule, Fault
from responder.sim.rng import derive_rng
from responder.sim.scenario import Difficulty
from responder.sim.state import DeployRecord, ServiceState
from responder.types import (
    ActionName,
    FaultName,
    FaultType,
    GroundTruth,
    ProposedAction,
    SimMinute,
)

SERVICE: Final = "queue"
ERROR_THRESHOLD: Final = 5.0
ALERT_DELAY_MIN: Final = 3
MINUTES_PER_DAY: Final = 1440
RENEWED_DAYS: Final = 90.0
WARN_EVERY_MIN: Final = 60
EXPIRED_API_MESSAGE: Final = "publish to queue failed: x509: certificate has expired"


class ExpiredCert(Fault):
    name = FaultName.EXPIRED_CERT
    fault_type = FaultType.EXPIRED_CERT

    def __init__(
        self, seed: int, difficulty: Difficulty, services: Mapping[str, ServiceState]
    ) -> None:
        if SERVICE not in services:
            raise SimError(f"this fault needs the {SERVICE} service")
        rng = derive_rng(seed, "fault", self.name, "setup")
        self._seed = seed
        self._expiry: SimMinute = 240 + rng.randint(0, 30)
        self._warn_phase = rng.randrange(WARN_EVERY_MIN)

    @property
    def alert_rule(self) -> AlertRule:
        return AlertRule(
            service=SERVICE,
            metric="error_rate",
            comparator="above",
            threshold=ERROR_THRESHOLD,
            fires_at=self._expiry + ALERT_DELAY_MIN,
            title=f"{SERVICE} error_rate above {ERROR_THRESHOLD:g}%",
            description=(
                f"{SERVICE} error_rate has been above {ERROR_THRESHOLD:g}% "
                f"for {ALERT_DELAY_MIN} minutes"
            ),
        )

    def injected_deploys(self) -> list[DeployRecord]:
        return []

    def effects(self, view: StateView, t: SimMinute) -> Effects:
        renewed = view.last_applied(SERVICE, ActionName.RENEW_CERT, t)
        if renewed is not None:
            days = RENEWED_DAYS - (t - renewed) / MINUTES_PER_DAY
            return Effects(metrics={SERVICE: {"cert_days_left": round(days, 3)}})
        days = max(0.0, (self._expiry - t) / MINUTES_PER_DAY)
        metrics: dict[str, dict[str, float]] = {SERVICE: {"cert_days_left": round(days, 3)}}
        logs = []
        if t < self._expiry:
            if t % WARN_EVERY_MIN == self._warn_phase:
                hours = (self._expiry - t) / 60
                logs.append(
                    LogEvent(
                        service=SERVICE,
                        level="WARN",
                        message=(
                            f"TLS certificate expires in {hours:.1f} hours "
                            f"(notAfter=minute {self._expiry})"
                        ),
                    )
                )
            return Effects(metrics=metrics, logs=logs)
        rng = derive_rng(self._seed, "fault", self.name, t)
        metrics[SERVICE]["error_rate"] = round(rng.uniform(15.0, 40.0), 2)
        metrics["api"] = {"error_rate": round(rng.uniform(1.0, 3.0), 2)}
        logs += [
            LogEvent(
                service=SERVICE,
                level="ERROR",
                message=(
                    "TLS handshake failed: certificate has expired "
                    f"(notAfter=minute {self._expiry})"
                ),
            )
            for _ in range(rng.randint(2, 3))
        ]
        if rng.random() < 0.8:
            logs.append(LogEvent(service="api", level="ERROR", message=EXPIRED_API_MESSAGE))
        return Effects(metrics=metrics, logs=logs)

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            fault_type=self.fault_type,
            culprit_service=SERVICE,
            culprit_ref="tls certificate",
            primary_fix=ProposedAction(
                action=ActionName.RENEW_CERT,
                params={"service": SERVICE},
                rationale=f"Renew the expired TLS certificate on {SERVICE}.",
            ),
            acceptable_fixes=[],
        )
