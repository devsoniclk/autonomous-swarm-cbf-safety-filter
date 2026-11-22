"""Pytest fixtures for autonomous swarm CBF tests.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import pytest

from autonomous_swarm_cbf.types import AgentState, Obstacle


@pytest.fixture
def agent_pair():
    """Two head-on approaching agents."""
    a1 = AgentState(
        id="agent_01",
        position=[-1.0, 0.0],
        velocity=[1.0, 0.0],
        radius=0.15,
        max_speed=1.5,
        target=[1.0, 0.0],
    )
    a2 = AgentState(
        id="agent_02",
        position=[1.0, 0.0],
        velocity=[-1.0, 0.0],
        radius=0.15,
        max_speed=1.5,
        target=[-1.0, 0.0],
    )
    return a1, a2


@pytest.fixture
def obstacle_static():
    """Static circular obstacle centered at origin."""
    return Obstacle(
        id="obs_center",
        position=[0.0, 0.0],
        radius=0.3,
        velocity=[0.0, 0.0],
        is_dynamic=False,
    )


@pytest.fixture
def obstacle_dynamic():
    """Dynamic moving obstacle."""
    return Obstacle(
        id="obs_moving",
        position=[0.0, 1.0],
        radius=0.2,
        velocity=[0.0, -0.5],
        is_dynamic=True,
    )
