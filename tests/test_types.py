"""Tests for autonomous swarm data types and metrics.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import numpy as np
import pytest

from autonomous_swarm_cbf.types import (
    AgentState,
    FilterResult,
    LinearConstraint,
    Obstacle,
    QPStatus,
    SwarmMetrics,
)


def test_agent_state_initialization():
    agent = AgentState(
        id="robot_0",
        position=[1.5, -2.5],
        velocity=[0.1, -0.2],
        radius=0.2,
        max_speed=2.0,
        max_accel=4.0,
        target=[0.0, 0.0],
    )
    assert agent.id == "robot_0"
    assert np.allclose(agent.pos_array(), [1.5, -2.5])
    assert np.allclose(agent.vel_array(), [0.1, -0.2])
    assert np.allclose(agent.target_array(), [0.0, 0.0])


def test_agent_state_no_target():
    agent = AgentState(id="r1", position=[0.0, 1.0])
    assert agent.target_array() is None


def test_obstacle_initialization():
    obs = Obstacle(
        id="obs_1",
        position=[0.5, 0.5],
        radius=0.4,
        velocity=[0.1, 0.0],
        is_dynamic=True,
    )
    assert obs.is_dynamic is True
    assert np.allclose(obs.pos_array(), [0.5, 0.5])
    assert np.allclose(obs.vel_array(), [0.1, 0.0])


def test_linear_constraint_evaluation():
    c = LinearConstraint(a=[1.0, 2.0], b=5.0, category="barrier")
    u_pass = np.array([1.0, 1.0])
    u_fail = np.array([2.0, 2.0])

    # a^T u - b: 1*1 + 2*1 - 5 = -2 <= 0 (satisfied)
    assert c.evaluate(u_pass) == pytest.approx(-2.0)
    # 1*2 + 2*2 - 5 = 1 > 0 (violated)
    assert c.evaluate(u_fail) == pytest.approx(1.0)


def test_filter_result_and_metrics():
    res = FilterResult(
        agent_id="a1",
        u_nominal=[1.0, 0.0],
        u_safe=[0.8, 0.2],
        slack=0.01,
        status=QPStatus.OPTIMAL,
        min_barrier_value=0.12,
        num_constraints=4,
        solve_time_ms=0.45,
        forward_invariant=True,
    )
    assert np.allclose(res.u_safe_array(), [0.8, 0.2])
    assert res.forward_invariant is True

    metrics = SwarmMetrics(
        min_inter_agent_distance=0.55,
        safe_distance_threshold=0.35,
        physical_collisions=0,
        invariance_violations=0,
        forward_invariance_rate=1.0,
        mean_solve_time_ms=0.12,
        max_solve_time_ms=0.85,
        goal_reached_count=16,
        total_steps=200,
        controller_type="clf_cbf_qp",
    )
    assert metrics.physical_collisions == 0
    assert metrics.forward_invariance_rate == 1.0


def test_default_velocity_matches_position_dimension():
    agent_3d = AgentState(id="a3", position=[0.0, 0.0, 1.0])
    assert agent_3d.velocity == [0.0, 0.0, 0.0]
    obs_3d = Obstacle(id="o3", position=[1.0, 0.0, 1.0])
    assert obs_3d.velocity == [0.0, 0.0, 0.0]
    # An explicit velocity is kept as given.
    assert AgentState(id="a2", position=[0.0, 0.0], velocity=[1.0, 2.0]).velocity == [1.0, 2.0]


def test_double_integrator_filters_3d_agents_without_velocity():
    from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
    from autonomous_swarm_cbf.types import DynamicsType

    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.DOUBLE_INTEGRATOR)
    ego = AgentState(id="ego", position=[0.0, 0.0, 0.0], target=[1.0, 1.0, 1.0])
    nbr = AgentState(id="nbr", position=[0.5, 0.0, 0.0])
    obs = Obstacle(id="obs", position=[0.0, 0.6, 0.0])

    res = safety_filter.filter_agent(ego, [nbr], [obs])
    assert len(res.u_safe) == 3


def test_server_filters_3d_double_integrator_without_velocities():
    from autonomous_swarm_cbf.server import SwarmCBFMCPServer

    res = SwarmCBFMCPServer().filter_control_command(
        agent_id="ego",
        position=[0.0, 0.0, 0.0],
        target=[1.0, 1.0, 1.0],
        neighbors=[{"id": "nbr", "position": [0.5, 0.0, 0.0]}],
        obstacles=[{"id": "obs", "position": [0.0, 0.6, 0.0]}],
        dynamics="double_integrator",
    )
    assert len(res["u_safe"]) == 3


@pytest.mark.parametrize(
    "fields",
    [
        {"position": [float("nan"), 0.0]},
        {"position": [0.0, 0.0], "velocity": [float("inf"), 0.0]},
        {"position": [0.0, 0.0], "target": [float("nan"), 1.0]},
        {"position": [0.0, 0.0], "radius": float("nan")},
        {"position": [0.0, 0.0], "max_speed": float("inf")},
    ],
)
def test_agent_state_rejects_non_finite_values(fields):
    with pytest.raises(ValueError, match="finite"):
        AgentState(id="a", **fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"position": [0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        {"position": [0.0, 0.0], "target": [1.0, 0.0, 0.0]},
        {"position": []},
    ],
)
def test_agent_state_rejects_mismatched_dimensions(fields):
    with pytest.raises(ValueError):
        AgentState(id="a", **fields)


@pytest.mark.parametrize(
    "fields",
    [{"radius": -0.1}, {"max_speed": 0.0}, {"max_speed": -1.0}, {"max_accel": 0.0}],
)
def test_agent_state_rejects_impossible_limits(fields):
    with pytest.raises(ValueError):
        AgentState(id="a", position=[0.0, 0.0], **fields)


def test_obstacle_rejects_non_finite_and_mismatched_values():
    with pytest.raises(ValueError, match="finite"):
        Obstacle(id="o", position=[0.0, float("nan")])
    with pytest.raises(ValueError):
        Obstacle(id="o", position=[0.0, 0.0], velocity=[1.0])
    with pytest.raises(ValueError):
        Obstacle(id="o", position=[0.0, 0.0], radius=-0.25)


def test_valid_states_still_build():
    agent = AgentState(id="a", position=[0.0, 0.0, 1.0], target=[1.0, 2.0, 3.0], radius=0.0)
    obs = Obstacle(id="o", position=[1.0, 1.0, 1.0], velocity=[0.0, 0.0, -1.0])
    assert agent.vel_array().shape == (3,)
    assert obs.vel_array().shape == (3,)
