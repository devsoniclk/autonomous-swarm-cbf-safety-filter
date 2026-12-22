"""Tests for multi-agent swarm simulator and comparative benchmarks.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import json

import numpy as np
import pytest

from autonomous_swarm_cbf.simulator import SwarmSimulator
from autonomous_swarm_cbf.types import AgentState, Obstacle


def test_create_antipodal_circle_scenario():
    sim = SwarmSimulator.create_antipodal_circle_scenario(
        n_agents=8,
        radius=3.0,
        n_obstacles=2,
    )
    assert len(sim.agents) == 8
    assert len(sim.obstacles) == 2

    # Verify antipodal property: target == -position
    for a in sim.agents:
        p = a.pos_array()
        t = a.target_array()
        assert np.allclose(p, -t)
        assert np.linalg.norm(p) == pytest.approx(3.0)


def test_simulation_step():
    sim = SwarmSimulator.create_antipodal_circle_scenario(n_agents=4, radius=2.0, n_obstacles=0)
    solve_times = sim.step(controller="clf_cbf_qp")
    assert len(solve_times) == 4
    assert sim.time == pytest.approx(sim.dt)


def test_comparative_benchmark_execution():
    # Run short benchmark with 6 agents for fast, thorough validation
    sim = SwarmSimulator.create_antipodal_circle_scenario(
        n_agents=6,
        radius=2.5,
        n_obstacles=1,
    )
    benchmarks = sim.run_comparative_benchmark(t_max=3.0)

    assert "clf_cbf_qp" in benchmarks
    assert "unfiltered" in benchmarks
    assert "apf" in benchmarks

    cbf_metrics = benchmarks["clf_cbf_qp"]
    # Decentralized CLF-CBF-QP must achieve 0 physical collisions and high forward invariance rate
    assert cbf_metrics.physical_collisions == 0
    assert cbf_metrics.forward_invariance_rate >= 0.99
    assert cbf_metrics.min_inter_agent_distance >= cbf_metrics.safe_distance_threshold - 0.05


def test_metrics_use_each_pairs_own_radii():
    from autonomous_swarm_cbf.types import AgentState

    # A large agent listed first, far away, must not set the collision distance
    # for two small agents resting at a clearance that is safe for their size.
    big = AgentState(id="big", position=[10.0, 10.0], radius=0.5)
    small_a = AgentState(id="small_a", position=[0.0, 0.0], radius=0.1)
    small_b = AgentState(id="small_b", position=[0.3, 0.0], radius=0.1)
    sim = SwarmSimulator(agents=[big, small_a, small_b])

    metrics = sim.run_simulation(controller="unfiltered", t_max=0.5)
    assert metrics.physical_collisions == 0
    assert metrics.invariance_violations == 0

    # Two large agents overlapping must count as a collision even when a small
    # agent happens to be listed first.
    tiny = AgentState(id="tiny", position=[10.0, 10.0], radius=0.05)
    big_a = AgentState(id="big_a", position=[0.0, 0.0], radius=0.5)
    big_b = AgentState(id="big_b", position=[0.6, 0.0], radius=0.5)
    sim = SwarmSimulator(agents=[tiny, big_a, big_b])

    metrics = sim.run_simulation(controller="unfiltered", t_max=0.5)
    assert metrics.physical_collisions == metrics.total_steps
    assert metrics.invariance_violations == metrics.total_steps


def test_obstacle_metrics_use_each_agents_radius():
    from autonomous_swarm_cbf.types import AgentState, Obstacle

    small = AgentState(id="small", position=[10.0, 10.0], radius=0.05)
    big = AgentState(id="big", position=[0.0, 0.0], radius=0.5)
    obs = Obstacle(id="o", position=[0.6, 0.0], radius=0.2)
    sim = SwarmSimulator(agents=[small, big], obstacles=[obs])

    metrics = sim.run_simulation(controller="unfiltered", t_max=0.5)
    assert metrics.physical_collisions == metrics.total_steps


def test_reset_restores_dynamic_obstacles():
    """Each run must start from the same scene, moving obstacles included."""
    agents = [AgentState(id="a", position=[-2.0, 0.0], target=[2.0, 0.0])]
    obstacles = [
        Obstacle(id="o", position=[0.0, 1.0], radius=0.2, velocity=[0.0, -0.5], is_dynamic=True)
    ]
    sim = SwarmSimulator(agents, obstacles)

    first = sim.run_simulation(t_max=2.0)
    second = sim.run_simulation(t_max=2.0)

    assert second.model_dump(
        exclude={"mean_solve_time_ms", "max_solve_time_ms"}
    ) == first.model_dump(exclude={"mean_solve_time_ms", "max_solve_time_ms"})
    sim.reset()
    assert sim.obstacles[0].position == [0.0, 1.0]
    assert obstacles[0].position == [0.0, 1.0]


def test_comparative_benchmark_starts_every_controller_from_the_same_scene():
    agents = [AgentState(id="a", position=[-2.0, 0.0], target=[2.0, 0.0])]
    obstacles = [
        Obstacle(id="o", position=[0.0, 1.0], radius=0.2, velocity=[0.0, -0.5], is_dynamic=True)
    ]
    sim = SwarmSimulator(agents, obstacles)

    bench = sim.run_comparative_benchmark(t_max=2.0)
    alone = SwarmSimulator(agents, obstacles).run_simulation(controller="unfiltered", t_max=2.0)

    assert bench["unfiltered"].min_inter_agent_distance == alone.min_inter_agent_distance


@pytest.mark.parametrize("t_max,expected", [(0.15, 3), (0.3, 6), (0.7, 14), (10.0, 200), (0.12, 2)])
def test_run_simulation_covers_the_whole_horizon(t_max, expected):
    """t_max / dt lands just under a whole number for many horizons; that must not drop a step."""
    sim = SwarmSimulator([AgentState(id="a", position=[0.0, 0.0], target=[1.0, 0.0])])

    metrics = sim.run_simulation(controller="unfiltered", t_max=t_max)

    assert metrics.total_steps == expected
    assert sim.time == pytest.approx(expected * sim.dt)


@pytest.mark.parametrize(
    "agents,t_max",
    [
        ([AgentState(id="a", position=[0.0, 0.0], target=[1.0, 0.0])], 1.0),
        (
            [
                AgentState(id="a", position=[0.0, 0.0], target=[1.0, 0.0]),
                AgentState(id="b", position=[2.0, 0.0], target=[1.0, 1.0]),
            ],
            0.01,
        ),
    ],
)
def test_min_distance_is_none_when_nothing_was_measured(agents, t_max):
    """A lone agent, or a horizon under one step, measures no distance; that is not infinity."""
    metrics = SwarmSimulator(agents).run_simulation(controller="unfiltered", t_max=t_max)

    assert metrics.min_inter_agent_distance is None
    json.dumps(metrics.model_dump(), allow_nan=False)


def test_simulator_rejects_states_of_another_dimension():
    agents = [
        AgentState(id="a", position=[0.0, 0.0], target=[1.0, 0.0]),
        AgentState(id="b", position=[2.0], target=[0.0]),
    ]

    with pytest.raises(ValueError, match="neighbor 'b' has 1 position components"):
        SwarmSimulator(agents)
    with pytest.raises(ValueError, match="obstacle 'o'"):
        SwarmSimulator(agents[:1], [Obstacle(id="o", position=[1.0, 0.0, 0.0])])


def test_simulator_rejects_duplicate_agent_ids():
    # Two agents both called "x" never saw each other and were both driven by
    # the second one's command, so the swap drifted left in lockstep.
    agents = [
        AgentState(id="x", position=[-1.0, 0.0], target=[1.0, 0.0]),
        AgentState(id="x", position=[1.0, 0.0], target=[-1.0, 0.0]),
    ]

    with pytest.raises(ValueError, match="agent id 'x' is used by more than one agent"):
        SwarmSimulator(agents)
