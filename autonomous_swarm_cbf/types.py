"""Type definitions, data models, and metrics for autonomous swarm CBF safety filtering.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DynamicsType(str, Enum):
    """Dynamical system model type."""

    SINGLE_INTEGRATOR = "single_integrator"
    DOUBLE_INTEGRATOR = "double_integrator"


class QPStatus(str, Enum):
    """Quadratic program solution status."""

    OPTIMAL = "optimal"
    FEASIBLE_RELAXED = "feasible_relaxed"
    INFEASIBLE = "infeasible"
    SATURATED = "saturated"
    ERROR = "error"


class LinearConstraint(BaseModel):
    """Linear half-space inequality constraint: a^T u <= b."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    a: list[float] = Field(..., description="Normal gradient vector")
    b: float = Field(..., description="Upper bound scalar threshold")
    category: str = Field(default="barrier", description="Constraint category")
    source_id: str = Field(default="", description="Source agent or obstacle ID")
    is_hard: bool = Field(
        default=True, description="Whether constraint is hard or soft (slackable)"
    )

    def evaluate(self, u: np.ndarray) -> float:
        """Evaluate constraint residual: a^T u - b (<= 0 is satisfied)."""
        return float(np.dot(self.a, u) - self.b)


def _check_dimensions(model: BaseModel, fields: tuple[str, ...]) -> None:
    """Raise if any of the given vector fields differs in length from the position."""
    dim = len(model.position)
    for name in fields:
        value = getattr(model, name)
        if value is not None and len(value) != dim:
            raise ValueError(f"{name} has {len(value)} components but position has {dim}")


class AgentState(BaseModel):
    """Physical state of an autonomous agent."""

    # NaN compares false against every barrier bound, so a NaN state would build
    # constraints that nothing can violate. Reject non-finite numbers up front.
    model_config = ConfigDict(arbitrary_types_allowed=True, allow_inf_nan=False)

    id: str = Field(..., description="Unique agent identifier")
    position: list[float] = Field(
        ..., min_length=1, description="Cartesian position [x, y] or [x, y, z]"
    )
    velocity: list[float] = Field(
        default_factory=lambda: [0.0, 0.0],
        description="Velocity vector [vx, vy] or [vx, vy, vz]",
    )
    radius: float = Field(default=0.15, ge=0.0, description="Physical collision radius (m)")
    max_speed: float = Field(default=1.5, gt=0.0, description="Maximum velocity magnitude (m/s)")
    max_accel: float = Field(
        default=3.0, gt=0.0, description="Maximum acceleration magnitude (m/s^2)"
    )
    target: list[float] | None = Field(default=None, description="Goal target position")

    @model_validator(mode="after")
    def _default_velocity_matches_position(self) -> AgentState:
        # The [0, 0] default only fits planar agents; a 3D agent built without a
        # velocity would otherwise break the double integrator barriers.
        if "velocity" not in self.model_fields_set:
            self.velocity = [0.0] * len(self.position)
        _check_dimensions(self, ("velocity", "target"))
        return self

    def pos_array(self) -> np.ndarray:
        return np.asarray(self.position, dtype=np.float64)

    def vel_array(self) -> np.ndarray:
        return np.asarray(self.velocity, dtype=np.float64)

    def target_array(self) -> np.ndarray | None:
        if self.target is None:
            return None
        return np.asarray(self.target, dtype=np.float64)


class Obstacle(BaseModel):
    """Static or dynamic environmental obstacle."""

    model_config = ConfigDict(arbitrary_types_allowed=True, allow_inf_nan=False)

    id: str = Field(..., description="Unique obstacle identifier")
    position: list[float] = Field(..., min_length=1, description="Cartesian center position [x, y]")
    radius: float = Field(default=0.25, ge=0.0, description="Obstacle radius (m)")
    velocity: list[float] = Field(
        default_factory=lambda: [0.0, 0.0],
        description="Velocity vector [vx, vy] for dynamic obstacles",
    )
    is_dynamic: bool = Field(default=False, description="Whether obstacle is moving")

    @model_validator(mode="after")
    def _default_velocity_matches_position(self) -> Obstacle:
        if "velocity" not in self.model_fields_set:
            self.velocity = [0.0] * len(self.position)
        _check_dimensions(self, ("velocity",))
        return self

    def pos_array(self) -> np.ndarray:
        return np.asarray(self.position, dtype=np.float64)

    def vel_array(self) -> np.ndarray:
        return np.asarray(self.velocity, dtype=np.float64)


def check_same_dimension(agent: AgentState, others: Iterable[AgentState | Obstacle]) -> None:
    """Raise if a neighbor or obstacle has a different number of position components.

    numpy broadcasts a one component position against the agent's, so a neighbor
    at [0.3] would be treated as sitting at [0.3, 0.3], and any other mismatch
    fails deep inside the barrier maths with a shape error that names nobody.
    """
    dim = len(agent.position)
    for other in others:
        if len(other.position) != dim:
            kind = "obstacle" if isinstance(other, Obstacle) else "neighbor"
            raise ValueError(
                f"{kind} {other.id!r} has {len(other.position)} position components"
                f" but agent {agent.id!r} has {dim}"
            )


def check_unique_ids(agents: Iterable[AgentState]) -> None:
    """Raise if two agents share an id.

    The filter recognises an agent in its own neighbor list by id, and commands
    are keyed by id, so two agents with one id would ignore each other and both
    be driven by whichever command was computed last.
    """
    seen: set[str] = set()
    for agent in agents:
        if agent.id in seen:
            raise ValueError(f"agent id {agent.id!r} is used by more than one agent")
        seen.add(agent.id)


class FilterResult(BaseModel):
    """Result of real-time CLF-CBF-QP safety filter evaluation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent_id: str
    u_nominal: list[float]
    u_safe: list[float]
    slack: float = Field(default=0.0, description="CLF relaxation slack variable delta")
    status: QPStatus
    min_barrier_value: float = Field(default=0.0, description="Minimum barrier function value h(x)")
    num_constraints: int = Field(default=0, description="Total active halfspace constraints")
    solve_time_ms: float = Field(default=0.0, description="QP solve latency in milliseconds")
    forward_invariant: bool = Field(default=True, description="Whether h(x) >= 0 is maintained")

    def u_safe_array(self) -> np.ndarray:
        return np.asarray(self.u_safe, dtype=np.float64)


class SwarmMetrics(BaseModel):
    """Swarm benchmark metrics and provable safety indicators."""

    min_inter_agent_distance: float | None = Field(
        ...,
        description=(
            "Minimum pairwise distance (m); None when no agent pair or agent and"
            " obstacle was ever measured"
        ),
    )
    safe_distance_threshold: float = Field(..., description="Prescribed safe distance Ds (m)")
    physical_collisions: int = Field(default=0, description="Count of pairwise collisions")
    invariance_violations: int = Field(default=0, description="Count of h(x) < 0 occurrences")
    forward_invariance_rate: float = Field(
        default=1.0, description="Percentage of steps with h(x) >= 0 (0.0 to 1.0)"
    )
    mean_solve_time_ms: float = Field(default=0.0, description="Mean QP filter latency (ms)")
    max_solve_time_ms: float = Field(default=0.0, description="Peak QP filter latency (ms)")
    goal_reached_count: int = Field(default=0, description="Number of agents reaching target")
    total_steps: int = Field(default=0, description="Total simulation time steps")
    controller_type: str = Field(default="clf_cbf_qp", description="Active controller identifier")
    details: dict[str, Any] = Field(default_factory=dict, description="Supplementary logs")
