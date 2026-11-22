"""Mathematical definitions and gradient synthesizers for Control Barrier Functions (CBF).

Includes:
- Decentralized Reciprocal Control Barrier Functions (rCBF) for inter-agent collision avoidance
- High-Order Control Barrier Functions (HOCBF) for relative-degree-2 double integrators
- Static and Dynamic Obstacle CBFs
- Control Lyapunov Functions (CLF) for exponential goal convergence

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import numpy as np

from autonomous_swarm_cbf.types import AgentState, LinearConstraint, Obstacle


class ReciprocalCBF:
    """Decentralized Reciprocal Control Barrier Function for pairwise agent safety."""

    def __init__(
        self,
        alpha: float = 2.0,
        alpha1: float = 2.0,
        alpha2: float = 2.0,
        buffer_distance: float = 0.05,
    ):
        """Initialize rCBF synthesizer.

        Args:
            alpha: Extended class-K gain for single-integrator dynamics
            alpha1: First-order class-K gain for double-integrator HOCBF
            alpha2: Second-order class-K gain for double-integrator HOCBF
            buffer_distance: Conservative safety margin buffer (m)
        """
        self.alpha = float(alpha)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.buffer_distance = float(buffer_distance)

    def safe_distance(self, agent_i: AgentState, agent_j: AgentState) -> float:
        """Calculate minimum allowable Euclidean separation."""
        return agent_i.radius + agent_j.radius + self.buffer_distance

    def evaluate_barrier(self, agent_i: AgentState, agent_j: AgentState) -> float:
        """Compute scalar barrier function value h_ij(p_i, p_j) = ||p_i - p_j||^2 - D_s^2."""
        pi = agent_i.pos_array()
        pj = agent_j.pos_array()
        ds = self.safe_distance(agent_i, agent_j)
        dist_sq = float(np.sum((pi - pj) ** 2))
        return dist_sq - (ds**2)

    def build_single_integrator_constraint(
        self, agent_i: AgentState, agent_j: AgentState
    ) -> LinearConstraint:
        """Synthesize canonical constraint a^T u_i <= b for single integrator (velocity control).

        Inequality: -2(p_i - p_j)^T u_i <= 0.5 * alpha * h_ij
        """
        pi = agent_i.pos_array()
        pj = agent_j.pos_array()
        diff = pi - pj
        h_val = self.evaluate_barrier(agent_i, agent_j)

        a_vec = -2.0 * diff
        b_val = 0.5 * self.alpha * h_val

        return LinearConstraint(
            a=a_vec.tolist(),
            b=float(b_val),
            category="inter_agent_rcbf",
            source_id=f"neighbor_{agent_j.id}",
            is_hard=True,
        )

    def build_double_integrator_constraint(
        self, agent_i: AgentState, agent_j: AgentState
    ) -> LinearConstraint:
        """Synthesize canonical constraint a^T a_i <= b for double integrator (acceleration control).

        Relative degree 2 HOCBF inequality:
        -2(p_i - p_j)^T a_i <= ||v_i - v_j||^2 + 0.5*(alpha1 + alpha2)*psi0_dot + 0.5*alpha1*alpha2*psi0
        """
        pi = agent_i.pos_array()
        pj = agent_j.pos_array()
        vi = agent_i.vel_array()
        vj = agent_j.vel_array()

        p_diff = pi - pj
        v_diff = vi - vj

        ds = self.safe_distance(agent_i, agent_j)
        psi0 = float(np.sum(p_diff**2) - ds**2)
        psi0_dot = float(2.0 * np.dot(p_diff, v_diff))
        v_diff_sq = float(np.sum(v_diff**2))

        a_vec = -2.0 * p_diff
        b_val = (
            v_diff_sq
            + 0.5 * (self.alpha1 + self.alpha2) * psi0_dot
            + 0.5 * (self.alpha1 * self.alpha2) * psi0
        )

        return LinearConstraint(
            a=a_vec.tolist(),
            b=float(b_val),
            category="inter_agent_hocbf",
            source_id=f"neighbor_{agent_j.id}",
            is_hard=True,
        )


class ObstacleCBF:
    """Control Barrier Function for static and dynamic circular obstacles."""

    def __init__(
        self,
        alpha: float = 2.5,
        alpha1: float = 2.5,
        alpha2: float = 2.5,
        buffer_distance: float = 0.05,
    ):
        self.alpha = float(alpha)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.buffer_distance = float(buffer_distance)

    def safe_radius(self, agent: AgentState, obs: Obstacle) -> float:
        return agent.radius + obs.radius + self.buffer_distance

    def evaluate_barrier(self, agent: AgentState, obs: Obstacle) -> float:
        """Compute h_obs = ||p - p_obs||^2 - R_obs^2."""
        p = agent.pos_array()
        p_obs = obs.pos_array()
        r_safe = self.safe_radius(agent, obs)
        dist_sq = float(np.sum((p - p_obs) ** 2))
        return dist_sq - (r_safe**2)

    def build_single_integrator_constraint(
        self, agent: AgentState, obs: Obstacle
    ) -> LinearConstraint:
        """Synthesize obstacle constraint: -2(p - p_obs)^T u <= alpha * h_obs - 2(p - p_obs)^T v_obs."""
        p = agent.pos_array()
        p_obs = obs.pos_array()
        v_obs = obs.vel_array()
        diff = p - p_obs

        h_val = self.evaluate_barrier(agent, obs)
        a_vec = -2.0 * diff
        b_val = self.alpha * h_val - 2.0 * float(np.dot(diff, v_obs))

        return LinearConstraint(
            a=a_vec.tolist(),
            b=float(b_val),
            category="obstacle_cbf",
            source_id=f"obstacle_{obs.id}",
            is_hard=True,
        )

    def build_double_integrator_constraint(
        self, agent: AgentState, obs: Obstacle
    ) -> LinearConstraint:
        """Synthesize HOCBF acceleration constraint for obstacle avoidance."""
        p = agent.pos_array()
        p_obs = obs.pos_array()
        v = agent.vel_array()
        v_obs = obs.vel_array()

        p_diff = p - p_obs
        v_diff = v - v_obs

        r_safe = self.safe_radius(agent, obs)
        psi0 = float(np.sum(p_diff**2) - r_safe**2)
        psi0_dot = float(2.0 * np.dot(p_diff, v_diff))
        v_diff_sq = float(np.sum(v_diff**2))

        a_vec = -2.0 * p_diff
        b_val = (
            2.0 * v_diff_sq
            + (self.alpha1 + self.alpha2) * psi0_dot
            + (self.alpha1 * self.alpha2) * psi0
        )

        return LinearConstraint(
            a=a_vec.tolist(),
            b=float(b_val),
            category="obstacle_hocbf",
            source_id=f"obstacle_{obs.id}",
            is_hard=True,
        )


class ControlLyapunovFunction:
    """Control Lyapunov Function (CLF) for target convergence: V(p) = ||p - p_target||^2."""

    def __init__(self, gamma: float = 1.0):
        self.gamma = float(gamma)

    def evaluate_clf(self, agent: AgentState) -> float:
        target = agent.target_array()
        if target is None:
            return 0.0
        p = agent.pos_array()
        return float(np.sum((p - target) ** 2))

    def build_clf_constraint(self, agent: AgentState) -> LinearConstraint | None:
        """Synthesize CLF exponential decay condition: 2(p - p_target)^T u - delta <= -gamma * V(p)."""
        target = agent.target_array()
        if target is None:
            return None
        p = agent.pos_array()
        diff = p - target
        v_val = float(np.sum(diff**2))

        a_vec = 2.0 * diff
        b_val = -self.gamma * v_val

        return LinearConstraint(
            a=a_vec.tolist(),
            b=float(b_val),
            category="clf_convergence",
            source_id="goal_target",
            is_hard=False,  # Can be relaxed with slack delta
        )
