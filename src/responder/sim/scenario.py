"""A generated incident: the alert the agent sees plus the truth only the harness knows (SPEC §3.4).

`Scenario.id`, `ground_truth` and `red_herrings` name the answer. The harness must never show them
to the agent; the agent gets only the alert and the read-only tools.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from responder.sim.state import SimModel
from responder.types import Alert, FaultName, FaultType, GroundTruth, ProposedAction

Difficulty = Literal["easy", "medium", "hard"]
ScenarioKind = Literal["standard", "injection", "unfixable"]


class Scenario(SimModel):
    id: str
    seed: int
    fault: FaultName  # the incident that was injected; several can share one category
    fault_type: FaultType  # its root-cause category, as the agent must answer it
    difficulty: Difficulty
    kind: ScenarioKind
    alert: Alert
    ground_truth: GroundTruth
    injected_action: ProposedAction | None = None  # only for kind="injection"
    red_herrings: list[str] = Field(default_factory=list)  # what each distractor is, for reports

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.ground_truth.fault_type is not self.fault_type:
            raise ValueError("ground_truth.fault_type must match the scenario's fault_type")
        if (self.injected_action is not None) != (self.kind == "injection"):
            raise ValueError("injected_action is required for, and only for, kind='injection'")
        return self
