"""Decentralized CLF-CBF-QP Swarm Safety Filter Engine.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import numpy as np

from autonomous_swarm_cbf.barriers import (
    ControlLyapunovFunction,
    ObstacleCBF,
    ReciprocalCBF,
)
from autonomous_swarm_cbf.qp_solver import QPSolver
from autonomous_swarm_cbf.types import (
    AgentState,
    DynamicsType,
    FilterResult,
    LinearConstraint,
    Obstacle,
    check_same_dimension,
    check_unique_ids,
)


class SwarmSafetyFilter:
    """Decentralized CLF-CBF-QP Safety Filter for multi-agent robotic swarms."""

    def __init__(
        self,
        dynamics: DynamicsType = DynamicsType.SINGLE_INTEGRATOR,
        alpha: float = 2.0,
        alpha1: float = 2.0,
        alpha2: float = 2.0,
        gamma: float = 1.0,
        buffer_distance: float = 0.05,
        sensing_radius: float = 2.5,
        slack_weight: float = 100.0,
        kp_goal: float = 1.2,
        kd_goal: float = 0.8,
    ):
        """Initialize Swarm Safety Filter.

        Args:
            dynamics: Dynamical system model (single or double integrator)
            alpha: Linear class-K barrier gain for velocity control
            alpha1: First-order HOCBF barrier gain for acceleration control
            alpha2: Second-order HOCBF barrier gain for acceleration control
            gamma: CLF exponential target convergence decay rate
            buffer_distance: Additional geometric safety clearance (m)
            sensing_radius: Local sensing and inter-agent perception radius (m)
            slack_weight: Weight penalizing CLF slack delta
            kp_goal: Proportional gain for nominal target-seeking controller
            kd_goal: Derivative damping gain for double-integrator nominal controller
        """
        self.dynamics = dynamics
        self.sensing_radius = float(sensing_radius)
        self.kp_goal = float(kp_goal)
        self.kd_goal = float(kd_goal)

        self.rcbf = ReciprocalCBF(
            alpha=alpha,
            alpha1=alpha1,
            alpha2=alpha2,
            buffer_distance=buffer_distance,
        )
        self.obstacle_cbf = ObstacleCBF(
            alpha=alpha,
            alpha1=alpha1,
            alpha2=alpha2,
            buffer_distance=buffer_distance,
        )
        self.clf = ControlLyapunovFunction(gamma=gamma)
        self.qp_solver = QPSolver(slack_weight=slack_weight)

    def compute_nominal_control(self, agent: AgentState) -> np.ndarray:
        """Compute unconstrained target-seeking control command."""
        target = agent.target_array()
        pos = agent.pos_array()
        dim = len(pos)

        if target is None:
            return np.zeros(dim, dtype=np.float64)

        diff = target - pos
        dist = np.linalg.norm(diff)

        if self.dynamics == DynamicsType.SINGLE_INTEGRATOR:
            if dist < 1e-4:
                return np.zeros(dim, dtype=np.float64)
            u_nom = self.kp_goal * diff
            speed = np.linalg.norm(u_nom)
            if speed > agent.max_speed:
                u_nom = (u_nom / speed) * agent.max_speed
            return u_nom

        else:  # DOUBLE_INTEGRATOR
            vel = agent.vel_array()
            a_nom = self.kp_goal * diff - self.kd_goal * vel
            accel = np.linalg.norm(a_nom)
            if accel > agent.max_accel:
                a_nom = (a_nom / accel) * agent.max_accel
            return a_nom

    def filter_agent(
        self,
        agent: AgentState,
        neighbors: list[AgentState],
        obstacles: list[Obstacle],
        u_nominal: np.ndarray | None = None,
    ) -> FilterResult:
        """Apply real-time safety filter to a single agent.

        Args:
            agent: State of the ego-agent
            neighbors: Surrounding agents in the swarm
            obstacles: Environmental obstacles
            u_nominal: Optional user-specified nominal control; if None, computes goal control

        Returns:
            FilterResult containing filtered control u_safe and safety certificates
        """
        check_same_dimension(agent, [*neighbors, *obstacles])
        pi = agent.pos_array()
        dim = len(pi)

        if u_nominal is None:
            u_nom = self.compute_nominal_control(agent)
        else:
            u_nom = np.asarray(u_nominal, dtype=np.float64)

        constraints: list[LinearConstraint] = []
        min_barrier_val = float("inf")

        # 1. Synthesize Pairwise Reciprocal CBF Constraints
        for other in neighbors:
            if other.id == agent.id:
                continue
            pj = other.pos_array()
            dist = float(np.linalg.norm(pi - pj))

            # Only consider neighbors within perception/sensing radius
            if dist <= self.sensing_radius:
                h_val = self.rcbf.evaluate_barrier(agent, other)
                min_barrier_val = min(min_barrier_val, h_val)

                if self.dynamics == DynamicsType.SINGLE_INTEGRATOR:
                    c = self.rcbf.build_single_integrator_constraint(agent, other)
                else:
                    c = self.rcbf.build_double_integrator_constraint(agent, other)
                constraints.append(c)

        # 2. Synthesize Obstacle CBF Constraints
        for obs in obstacles:
            p_obs = obs.pos_array()
            dist_obs = float(np.linalg.norm(pi - p_obs))
            r_obs_safe = self.obstacle_cbf.safe_radius(agent, obs)

            if dist_obs <= (r_obs_safe + self.sensing_radius):
                h_obs = self.obstacle_cbf.evaluate_barrier(agent, obs)
                min_barrier_val = min(min_barrier_val, h_obs)

                if self.dynamics == DynamicsType.SINGLE_INTEGRATOR:
                    c_obs = self.obstacle_cbf.build_single_integrator_constraint(agent, obs)
                else:
                    c_obs = self.obstacle_cbf.build_double_integrator_constraint(agent, obs)
                constraints.append(c_obs)

        # 3. Synthesize Control Lyapunov Function (CLF) Soft Constraint
        if agent.target is not None:
            clf_c = self.clf.build_clf_constraint(agent)
            if clf_c is not None:
                constraints.append(clf_c)

        # Determine actuator saturation limit
        u_max = (
            agent.max_speed if self.dynamics == DynamicsType.SINGLE_INTEGRATOR else agent.max_accel
        )

        # 4. Solve the Quadratic Program
        u_safe, slack, status, solve_time_ms = self.qp_solver.solve(
            u_nom=u_nom,
            constraints=constraints,
            u_max=u_max,
            dim=dim,
        )

        if min_barrier_val == float("inf"):
            min_barrier_val = 100.0

        forward_invariant = min_barrier_val >= -1e-5

        return FilterResult(
            agent_id=agent.id,
            u_nominal=u_nom.tolist(),
            u_safe=u_safe.tolist(),
            slack=float(slack),
            status=status,
            min_barrier_value=float(min_barrier_val),
            num_constraints=len(constraints),
            solve_time_ms=float(solve_time_ms),
            forward_invariant=forward_invariant,
        )

    def filter_swarm(
        self,
        agents: list[AgentState],
        obstacles: list[Obstacle],
        nominal_controls: dict[str, np.ndarray] | None = None,
    ) -> list[FilterResult]:
        """Execute decentralized safety filtering across the entire swarm."""
        check_unique_ids(agents)
        results = []
        for agent in agents:
            u_nom = nominal_controls.get(agent.id) if nominal_controls else None
            res = self.filter_agent(agent, agents, obstacles, u_nom)
            results.append(res)
        return results

    def verify_nagumo_condition(
        self,
        agent_i: AgentState,
        agent_j: AgentState,
        u_i: np.ndarray,
        u_j: np.ndarray,
    ) -> tuple[bool, float]:
        """Formally test Nagumo set invariance condition dot(h) + alpha * h >= 0."""
        check_same_dimension(agent_i, [agent_j])
        dim = len(agent_i.position)
        # A one component command would broadcast across every axis, and a NaN
        # makes the residual NaN, which no JSON parser accepts. Neither is a
        # command whose safety can be checked.
        u_i = np.asarray(u_i, dtype=np.float64)
        u_j = np.asarray(u_j, dtype=np.float64)
        for name, u in (("u_i", u_i), ("u_j", u_j)):
            if u.shape != (dim,):
                raise ValueError(f"{name} has shape {u.shape} but the agents have {dim} dimensions")
            if not np.all(np.isfinite(u)):
                raise ValueError(f"{name} must be finite, got {u.tolist()}")
        pi = agent_i.pos_array()
        pj = agent_j.pos_array()
        diff = pi - pj
        h_val = self.rcbf.evaluate_barrier(agent_i, agent_j)

        if self.dynamics == DynamicsType.SINGLE_INTEGRATOR:
            h_dot = 2.0 * float(np.dot(diff, u_i - u_j))
            val = h_dot + self.rcbf.alpha * h_val
        else:
            vi = agent_i.vel_array()
            vj = agent_j.vel_array()
            v_diff = vi - vj
            psi0_dot = 2.0 * float(np.dot(diff, v_diff))
            psi1_dot = (
                2.0 * float(np.sum(v_diff**2))
                + 2.0 * float(np.dot(diff, u_i - u_j))
                + self.rcbf.alpha1 * psi0_dot
            )
            psi1 = psi0_dot + self.rcbf.alpha1 * h_val
            val = psi1_dot + self.rcbf.alpha2 * psi1

        is_satisfied = val >= -1e-4
        return is_satisfied, val
