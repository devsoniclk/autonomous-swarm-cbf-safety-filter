"""High-fidelity multi-agent swarm simulator with benchmarking suites.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import copy
import time

import numpy as np

from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
from autonomous_swarm_cbf.types import (
    AgentState,
    DynamicsType,
    Obstacle,
    SwarmMetrics,
    check_same_dimension,
    check_unique_ids,
)


class SwarmSimulator:
    """Multi-agent cyber-physical swarm simulation engine."""

    def __init__(
        self,
        agents: list[AgentState],
        obstacles: list[Obstacle] | None = None,
        dt: float = 0.05,
        dynamics: DynamicsType = DynamicsType.SINGLE_INTEGRATOR,
        filter_engine: SwarmSafetyFilter | None = None,
    ):
        """Initialize swarm simulator.

        Args:
            agents: Swarm agents with initial states and targets
            obstacles: Environmental obstacles
            dt: Simulation integration time step (s)
            dynamics: Dynamical system model
            filter_engine: Configured SwarmSafetyFilter instance
        """
        check_unique_ids(agents)
        if agents:
            check_same_dimension(agents[0], [*agents[1:], *(obstacles or [])])
        self.initial_agents = [copy.deepcopy(a) for a in agents]
        self.agents = [copy.deepcopy(a) for a in agents]
        self.initial_obstacles = [copy.deepcopy(o) for o in (obstacles or [])]
        self.obstacles = [copy.deepcopy(o) for o in self.initial_obstacles]
        self.dt = float(dt)
        self.dynamics = dynamics
        self.filter_engine = filter_engine or SwarmSafetyFilter(dynamics=dynamics)
        self.time = 0.0

    def reset(self) -> None:
        """Reset simulation state to initial configuration."""
        self.agents = [copy.deepcopy(a) for a in self.initial_agents]
        # Dynamic obstacles move during a run, so they have to be put back too, or
        # every later run (each controller in a comparative benchmark) starts from
        # wherever the previous run left them.
        self.obstacles = [copy.deepcopy(o) for o in self.initial_obstacles]
        self.time = 0.0

    @classmethod
    def create_antipodal_circle_scenario(
        cls,
        n_agents: int = 16,
        radius: float = 4.0,
        agent_radius: float = 0.15,
        max_speed: float = 1.5,
        max_accel: float = 3.0,
        n_obstacles: int = 4,
        obs_radius: float = 0.25,
        obs_dist: float = 1.2,
        dynamics: DynamicsType = DynamicsType.SINGLE_INTEGRATOR,
    ) -> SwarmSimulator:
        """Generate canonical antipodal circular swap benchmark scenario."""
        agents = []
        angles = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)

        for i, theta in enumerate(angles):
            pos = [float(radius * np.cos(theta)), float(radius * np.sin(theta))]
            target = [-pos[0], -pos[1]]  # Directly opposite point on circle
            agents.append(
                AgentState(
                    id=f"agent_{i:02d}",
                    position=pos,
                    velocity=[0.0, 0.0],
                    radius=agent_radius,
                    max_speed=max_speed,
                    max_accel=max_accel,
                    target=target,
                )
            )

        obstacles = []
        if n_obstacles > 0:
            obs_angles = np.linspace(np.pi / 4, 2 * np.pi + np.pi / 4, n_obstacles, endpoint=False)
            for j, phi in enumerate(obs_angles):
                obs_pos = [float(obs_dist * np.cos(phi)), float(obs_dist * np.sin(phi))]
                obstacles.append(
                    Obstacle(
                        id=f"obs_{j:02d}",
                        position=obs_pos,
                        radius=obs_radius,
                        velocity=[0.0, 0.0],
                        is_dynamic=False,
                    )
                )

        return cls(agents=agents, obstacles=obstacles, dynamics=dynamics)

    def step(self, controller: str = "clf_cbf_qp") -> list[float]:
        """Advance simulation by one time step dt.

        Args:
            controller: Active control policy ('clf_cbf_qp', 'unfiltered', 'apf')

        Returns:
            List of solve times in ms for each agent
        """
        solve_times = []
        controls: dict[str, np.ndarray] = {}

        if controller == "clf_cbf_qp":
            filter_results = self.filter_engine.filter_swarm(self.agents, self.obstacles)
            for res in filter_results:
                controls[res.agent_id] = res.u_safe_array()
                solve_times.append(res.solve_time_ms)

        elif controller == "unfiltered":
            for agent in self.agents:
                t0 = time.perf_counter()
                u_nom = self.filter_engine.compute_nominal_control(agent)
                controls[agent.id] = u_nom
                solve_times.append((time.perf_counter() - t0) * 1000.0)

        elif controller == "apf":
            # Artificial Potential Field baseline
            k_att = 1.0
            k_rep_agent = 1.5
            k_rep_obs = 2.0
            d_rep = 1.5

            for agent in self.agents:
                t0 = time.perf_counter()
                pi = agent.pos_array()
                target = agent.target_array()
                f_total = np.zeros(len(pi), dtype=np.float64)

                # Attractive force
                if target is not None:
                    diff_t = target - pi
                    dist_t = np.linalg.norm(diff_t)
                    if dist_t > 1e-4:
                        f_total += k_att * (diff_t / dist_t)

                # Repulsive force from other agents
                for other in self.agents:
                    if other.id == agent.id:
                        continue
                    pj = other.pos_array()
                    diff_ij = pi - pj
                    dist_ij = float(np.linalg.norm(diff_ij))
                    if 0.0 < dist_ij < d_rep:
                        f_total += (
                            k_rep_agent
                            * (1.0 / dist_ij - 1.0 / d_rep)
                            * (1.0 / (dist_ij**2))
                            * (diff_ij / dist_ij)
                        )

                # Repulsive force from obstacles
                for obs in self.obstacles:
                    p_obs = obs.pos_array()
                    diff_obs = pi - p_obs
                    dist_obs = float(np.linalg.norm(diff_obs))
                    if 0.0 < dist_obs < (obs.radius + d_rep):
                        f_total += (
                            k_rep_obs
                            * (1.0 / dist_obs - 1.0 / (obs.radius + d_rep))
                            * (1.0 / (dist_obs**2))
                            * (diff_obs / dist_obs)
                        )

                # Saturate control command
                speed = np.linalg.norm(f_total)
                u_max = (
                    agent.max_speed
                    if self.dynamics == DynamicsType.SINGLE_INTEGRATOR
                    else agent.max_accel
                )
                if speed > u_max and speed > 1e-6:
                    f_total = (f_total / speed) * u_max

                controls[agent.id] = f_total
                solve_times.append((time.perf_counter() - t0) * 1000.0)

        # Numerical integration (Euler / RK4 integration)
        for agent in self.agents:
            u = controls[agent.id]
            p = agent.pos_array()
            v = agent.vel_array()

            if self.dynamics == DynamicsType.SINGLE_INTEGRATOR:
                agent.position = (p + u * self.dt).tolist()
                agent.velocity = u.tolist()
            else:  # DOUBLE_INTEGRATOR
                agent.position = (p + v * self.dt + 0.5 * u * (self.dt**2)).tolist()
                agent.velocity = (v + u * self.dt).tolist()

        # Update dynamic obstacles if present
        for obs in self.obstacles:
            if obs.is_dynamic:
                obs.position = (obs.pos_array() + obs.vel_array() * self.dt).tolist()

        self.time += self.dt
        return solve_times

    def run_simulation(
        self,
        controller: str = "clf_cbf_qp",
        t_max: float = 12.0,
    ) -> SwarmMetrics:
        """Run complete scenario and compute formal verification metrics."""
        self.reset()
        # t_max / dt is often a hair under a whole number (0.3 / 0.05 is
        # 5.999...), and int() would then drop the last step of the horizon.
        steps = max(0, int(np.floor(t_max / self.dt + 1e-9)))
        all_solve_times: list[float] = []

        min_inter_dist = float("inf")
        physical_collisions = 0
        invariance_violations = 0
        total_evaluations = 0
        satisfied_evaluations = 0

        # Safety threshold: Ds = 2 * r_agent + buffer
        sample_r = self.agents[0].radius if self.agents else 0.15
        ds_threshold = 2.0 * sample_r + self.filter_engine.rcbf.buffer_distance

        for _ in range(steps):
            st = self.step(controller=controller)
            all_solve_times.extend(st)

            # Check pairwise agent distances. Thresholds come from each pair's own
            # radii, the same ones the filter's barriers use, so a swarm with mixed
            # agent sizes is scored against the clearances it was asked to keep.
            n = len(self.agents)
            for i in range(n):
                agent_i = self.agents[i]
                pi = agent_i.pos_array()
                for j in range(i + 1, n):
                    agent_j = self.agents[j]
                    pj = agent_j.pos_array()
                    dist = float(np.linalg.norm(pi - pj))
                    min_inter_dist = min(min_inter_dist, dist)

                    total_evaluations += 1
                    if dist < agent_i.radius + agent_j.radius:
                        physical_collisions += 1
                    if dist < self.filter_engine.rcbf.safe_distance(agent_i, agent_j):
                        invariance_violations += 1
                    else:
                        satisfied_evaluations += 1

                # Check obstacle distances
                for obs in self.obstacles:
                    p_obs = obs.pos_array()
                    dist_obs = float(np.linalg.norm(pi - p_obs))
                    min_inter_dist = min(min_inter_dist, dist_obs - obs.radius + agent_i.radius)
                    r_obs_safe = self.filter_engine.obstacle_cbf.safe_radius(agent_i, obs)

                    total_evaluations += 1
                    if dist_obs < (agent_i.radius + obs.radius):
                        physical_collisions += 1
                    if dist_obs < r_obs_safe:
                        invariance_violations += 1
                    else:
                        satisfied_evaluations += 1

        # Check goal convergence
        reached = 0
        for agent in self.agents:
            target = agent.target_array()
            if target is not None and np.linalg.norm(agent.pos_array() - target) < 0.35:
                reached += 1

        fwd_invariance_rate = (
            float(satisfied_evaluations / total_evaluations) if total_evaluations > 0 else 1.0
        )

        # A lone agent with no obstacles, or a horizon shorter than one step,
        # measures no distance at all. Report that as None: infinity is not a
        # distance, and json.dumps would write it as Infinity, which strict JSON
        # parsers (and so most MCP clients) reject.
        return SwarmMetrics(
            min_inter_agent_distance=round(float(min_inter_dist), 4)
            if np.isfinite(min_inter_dist)
            else None,
            safe_distance_threshold=round(float(ds_threshold), 4),
            physical_collisions=physical_collisions,
            invariance_violations=invariance_violations,
            forward_invariance_rate=round(float(fwd_invariance_rate), 4),
            mean_solve_time_ms=round(float(np.mean(all_solve_times)), 4)
            if all_solve_times
            else 0.0,
            max_solve_time_ms=round(float(np.max(all_solve_times)), 4) if all_solve_times else 0.0,
            goal_reached_count=reached,
            total_steps=steps,
            controller_type=controller,
        )

    def run_comparative_benchmark(
        self,
        t_max: float = 10.0,
    ) -> dict[str, SwarmMetrics]:
        """Execute full comparative benchmark across Unfiltered, APF, and CLF-CBF-QP."""
        results = {}
        for ctrl in ["clf_cbf_qp", "unfiltered", "apf"]:
            results[ctrl] = self.run_simulation(controller=ctrl, t_max=t_max)
        return results
