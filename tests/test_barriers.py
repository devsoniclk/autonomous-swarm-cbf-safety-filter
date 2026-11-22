"""Tests for Reciprocal CBF, Obstacle CBF, and Control Lyapunov Functions.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import numpy as np
import pytest

from autonomous_swarm_cbf.barriers import (
    ControlLyapunovFunction,
    ObstacleCBF,
    ReciprocalCBF,
)
from autonomous_swarm_cbf.types import AgentState, Obstacle


def test_rcbf_safe_distance():
    rcbf = ReciprocalCBF(buffer_distance=0.05)
    a1 = AgentState(id="1", position=[0.0, 0.0], radius=0.15)
    a2 = AgentState(id="2", position=[1.0, 0.0], radius=0.20)

    # Ds = 0.15 + 0.20 + 0.05 = 0.40
    assert rcbf.safe_distance(a1, a2) == pytest.approx(0.40)


def test_rcbf_evaluate_barrier():
    rcbf = ReciprocalCBF(buffer_distance=0.05)
    a1 = AgentState(id="1", position=[0.0, 0.0], radius=0.15)
    a2 = AgentState(id="2", position=[1.0, 0.0], radius=0.15)

    # dist = 1.0, Ds = 0.35. h = 1.0^2 - 0.35^2 = 1.0 - 0.1225 = 0.8775 > 0
    h_val = rcbf.evaluate_barrier(a1, a2)
    assert h_val == pytest.approx(0.8775)

    # Collision configuration: dist = 0.2 < 0.35
    a3 = AgentState(id="3", position=[0.2, 0.0], radius=0.15)
    h_viol = rcbf.evaluate_barrier(a1, a3)
    assert h_viol < 0.0


def test_rcbf_single_integrator_constraint():
    rcbf = ReciprocalCBF(alpha=2.0, buffer_distance=0.05)
    a1 = AgentState(id="1", position=[0.0, 0.0], radius=0.15)
    a2 = AgentState(id="2", position=[1.0, 0.0], radius=0.15)

    c = rcbf.build_single_integrator_constraint(a1, a2)
    # p1 - p2 = [-1.0, 0.0]
    # a_vec = -2 * (p1 - p2) = [2.0, 0.0]
    # b_val = 0.5 * alpha * h = 0.5 * 2.0 * 0.8775 = 0.8775
    assert np.allclose(c.a, [2.0, 0.0])
    assert c.b == pytest.approx(0.8775)
    assert c.is_hard is True


def test_rcbf_double_integrator_constraint():
    rcbf = ReciprocalCBF(alpha1=2.0, alpha2=3.0, buffer_distance=0.05)
    a1 = AgentState(id="1", position=[0.0, 0.0], velocity=[0.5, 0.0], radius=0.15)
    a2 = AgentState(id="2", position=[1.0, 0.0], velocity=[-0.5, 0.0], radius=0.15)

    c = rcbf.build_double_integrator_constraint(a1, a2)
    assert np.allclose(c.a, [2.0, 0.0])
    assert c.category == "inter_agent_hocbf"


def test_obstacle_cbf_static():
    obs_cbf = ObstacleCBF(alpha=2.0, buffer_distance=0.05)
    agent = AgentState(id="1", position=[0.0, 0.0], radius=0.15)
    obs = Obstacle(id="obs1", position=[1.0, 0.0], radius=0.25)

    # R_safe = 0.15 + 0.25 + 0.05 = 0.45
    assert obs_cbf.safe_radius(agent, obs) == pytest.approx(0.45)

    # h_obs = 1.0^2 - 0.45^2 = 1.0 - 0.2025 = 0.7975
    h_obs = obs_cbf.evaluate_barrier(agent, obs)
    assert h_obs == pytest.approx(0.7975)

    c = obs_cbf.build_single_integrator_constraint(agent, obs)
    # p - p_obs = [-1.0, 0.0], a = [2.0, 0.0], b = alpha * h = 2.0 * 0.7975 = 1.595
    assert np.allclose(c.a, [2.0, 0.0])
    assert c.b == pytest.approx(1.595)


def test_obstacle_cbf_dynamic():
    obs_cbf = ObstacleCBF(alpha=2.0, buffer_distance=0.05)
    agent = AgentState(id="1", position=[0.0, 0.0], radius=0.15)
    obs = Obstacle(
        id="obs_dyn", position=[1.0, 0.0], radius=0.25, velocity=[-0.2, 0.0], is_dynamic=True
    )

    c = obs_cbf.build_single_integrator_constraint(agent, obs)
    # diff = [-1.0, 0.0], v_obs = [-0.2, 0.0], dot(diff, v_obs) = 0.2
    # b = alpha * h - 2 * dot(diff, v_obs) = 1.595 - 0.4 = 1.195
    assert c.b == pytest.approx(1.195)


def test_control_lyapunov_function():
    clf = ControlLyapunovFunction(gamma=1.5)
    agent = AgentState(id="1", position=[2.0, 0.0], target=[0.0, 0.0])

    # V = ||p - target||^2 = 4.0
    v_val = clf.evaluate_clf(agent)
    assert v_val == pytest.approx(4.0)

    c = clf.build_clf_constraint(agent)
    assert c is not None
    # a = 2 * (p - target) = [4.0, 0.0]
    # b = -gamma * V = -1.5 * 4.0 = -6.0
    assert np.allclose(c.a, [4.0, 0.0])
    assert c.b == pytest.approx(-6.0)
    assert c.is_hard is False
