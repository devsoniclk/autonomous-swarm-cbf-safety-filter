"""Tests for multi-agent swarm simulator and comparative benchmarks.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import numpy as np
import pytest

from autonomous_swarm_cbf.simulator import SwarmSimulator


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
