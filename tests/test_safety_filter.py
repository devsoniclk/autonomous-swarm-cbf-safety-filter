"""Tests for decentralized CLF-CBF-QP Swarm Safety Filter Engine.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import numpy as np
import pytest

from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
from autonomous_swarm_cbf.types import AgentState, DynamicsType, Obstacle, QPStatus


def test_filter_agent_single_integrator_head_on(agent_pair):
    a1, a2 = agent_pair
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.SINGLE_INTEGRATOR, buffer_distance=0.05)

    # Both agents are moving directly towards each other
    res1 = safety_filter.filter_agent(a1, [a2], [])
    res2 = safety_filter.filter_agent(a2, [a1], [])

    # The filter must redirect velocities to prevent collision
    u1 = res1.u_safe_array()
    u2 = res2.u_safe_array()

    # Relative velocity dot (p1 - p2) must satisfy barrier condition
    nagumo_satisfied, residual = safety_filter.verify_nagumo_condition(a1, a2, u1, u2)
    assert nagumo_satisfied is True
    assert residual >= -1e-4


def test_filter_agent_obstacle_avoidance():
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.SINGLE_INTEGRATOR, buffer_distance=0.05)
    agent = AgentState(
        id="a1",
        position=[-0.5, 0.0],
        target=[1.0, 0.0],
        max_speed=1.5,
    )
    obs = Obstacle(
        id="obs_block",
        position=[0.0, 0.0],
        radius=0.25,
        is_dynamic=False,
    )

    res = safety_filter.filter_agent(agent, [], [obs])
    u_safe = res.u_safe_array()

    # The agent should be diverted around the obstacle (non-zero lateral velocity)
    assert u_safe[0] < 1.0 or abs(u_safe[1]) > 0.05
    assert np.linalg.norm(u_safe) <= agent.max_speed + 1e-4


def test_filter_agent_double_integrator():
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.DOUBLE_INTEGRATOR, buffer_distance=0.05)
    a1 = AgentState(
        id="a1",
        position=[-0.5, 0.0],
        velocity=[1.0, 0.0],
        target=[1.0, 0.0],
        max_accel=3.0,
    )
    a2 = AgentState(
        id="a2",
        position=[0.5, 0.0],
        velocity=[-1.0, 0.0],
        target=[-1.0, 0.0],
        max_accel=3.0,
    )

    res = safety_filter.filter_agent(a1, [a2], [])
    a_safe = res.u_safe_array()
    assert np.linalg.norm(a_safe) <= a1.max_accel + 1e-4
    assert res.num_constraints >= 1


def test_filter_swarm_batch():
    safety_filter = SwarmSafetyFilter()
    agents = [
        AgentState(id="a1", position=[0.0, 0.0], target=[2.0, 0.0]),
        AgentState(id="a2", position=[2.0, 0.0], target=[0.0, 0.0]),
        AgentState(id="a3", position=[1.0, 1.0], target=[1.0, -1.0]),
    ]
    results = safety_filter.filter_swarm(agents, [])
    assert len(results) == 3
    for r in results:
        assert r.status in [QPStatus.OPTIMAL, QPStatus.FEASIBLE_RELAXED]


@pytest.mark.parametrize(
    "target",
    [[10.0, 10.0 / 3.0], [40.0, 0.0], [-120.0, 75.0], [3000.0, -1000.0]],
)
def test_distant_goal_does_not_freeze_free_agent(target):
    # With nothing nearby the safe command is the nominal one. A distant goal
    # needs a large CLF slack; the filter must not turn that into a stop.
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.SINGLE_INTEGRATOR)
    agent = AgentState(id="far", position=[0.0, 0.0], target=target, max_speed=1.5)

    res = safety_filter.filter_agent(agent, [], [])

    assert np.allclose(res.u_safe_array(), res.u_nominal, atol=1e-4)
    assert np.linalg.norm(res.u_safe_array()) == pytest.approx(1.5, abs=1e-4)
    clf = safety_filter.clf.build_clf_constraint(agent)
    assert res.slack == pytest.approx(clf.evaluate(res.u_safe_array()), rel=1e-6)


def test_distant_goal_with_obstacle_keeps_moving_safely():
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.SINGLE_INTEGRATOR)
    agent = AgentState(id="far", position=[0.0, 0.0], target=[60.0, 20.0], max_speed=1.5)
    obs = Obstacle(id="side", position=[0.0, 0.8], radius=0.3)

    res = safety_filter.filter_agent(agent, [], [obs])
    u = res.u_safe_array()

    assert np.linalg.norm(u) > 1.0
    assert (
        safety_filter.obstacle_cbf.build_single_integrator_constraint(agent, obs).evaluate(u)
        <= 1e-6
    )


@pytest.mark.parametrize(
    ("neighbors", "obstacles", "culprit"),
    [
        # A one component neighbor used to broadcast onto the diagonal, [0.3, 0.3].
        ([AgentState(id="flat", position=[0.3])], [], "neighbor 'flat'"),
        ([AgentState(id="up", position=[1.0, 0.0, 0.0])], [], "neighbor 'up'"),
        ([], [Obstacle(id="rock", position=[0.5])], "obstacle 'rock'"),
    ],
)
def test_filter_rejects_states_of_another_dimension(neighbors, obstacles, culprit):
    safety_filter = SwarmSafetyFilter()
    agent = AgentState(id="ego", position=[0.0, 0.0])

    with pytest.raises(ValueError, match=culprit):
        safety_filter.filter_agent(agent, neighbors, obstacles, u_nominal=np.array([1.0, 0.0]))


def test_nagumo_check_rejects_agents_of_different_dimensions():
    safety_filter = SwarmSafetyFilter()
    a = AgentState(id="a", position=[0.0, 0.0])
    b = AgentState(id="b", position=[1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="neighbor 'b' has 3 position components"):
        safety_filter.verify_nagumo_condition(a, b, np.zeros(2), np.zeros(3))


@pytest.mark.parametrize(
    ("u_i", "u_j", "message"),
    [
        # A one component u_j used to be subtracted from both axes of u_i.
        ([0.0, 0.0], [0.5], r"u_j has shape \(1,\)"),
        ([1.0, 0.0, 0.0], [0.0, 0.0], r"u_i has shape \(3,\)"),
        ([[1.0, 0.0]], [0.0, 0.0], r"u_i has shape \(1, 2\)"),
        ([float("nan"), 0.0], [0.0, 0.0], "u_i must be finite"),
        ([0.0, 0.0], [0.0, float("inf")], "u_j must be finite"),
    ],
)
def test_nagumo_check_rejects_commands_it_cannot_check(u_i, u_j, message):
    safety_filter = SwarmSafetyFilter()
    a = AgentState(id="a", position=[0.0, 0.0])
    b = AgentState(id="b", position=[1.0, 0.0])

    with pytest.raises(ValueError, match=message):
        safety_filter.verify_nagumo_condition(a, b, np.asarray(u_i), np.asarray(u_j))


def test_filter_swarm_rejects_duplicate_agent_ids():
    agents = [
        AgentState(id="x", position=[-0.3, 0.0], target=[1.0, 0.0]),
        AgentState(id="x", position=[0.3, 0.0], target=[-1.0, 0.0]),
    ]

    with pytest.raises(ValueError, match="agent id 'x'"):
        SwarmSafetyFilter().filter_swarm(agents, [])
