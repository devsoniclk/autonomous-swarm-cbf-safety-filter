"""Autonomous Swarm Control Barrier Functions (CBF) & Safety Verification.

Provable safety certificates, decentralized reciprocal Control Barrier Functions (rCBF),
High-Order CBF (HOCBF) for double integrators, and CLF-CBF-QP safety filters
under actuator saturation for autonomous cyber-physical robotic swarms.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from autonomous_swarm_cbf.barriers import (
    ControlLyapunovFunction,
    ObstacleCBF,
    ReciprocalCBF,
)
from autonomous_swarm_cbf.qp_solver import QPSolver
from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
from autonomous_swarm_cbf.simulator import SwarmSimulator
from autonomous_swarm_cbf.types import (
    AgentState,
    DynamicsType,
    FilterResult,
    LinearConstraint,
    Obstacle,
    QPStatus,
    SwarmMetrics,
)

__version__ = "0.1.0"
__author__ = "Lakshitha Dananjaya"

__all__ = [
    "AgentState",
    "ControlLyapunovFunction",
    "DynamicsType",
    "FilterResult",
    "LinearConstraint",
    "Obstacle",
    "ObstacleCBF",
    "QPSolver",
    "QPStatus",
    "ReciprocalCBF",
    "SwarmMetrics",
    "SwarmSafetyFilter",
    "SwarmSimulator",
]
