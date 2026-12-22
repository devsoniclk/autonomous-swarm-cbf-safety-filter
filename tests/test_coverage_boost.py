"""Supplemental test suite for high coverage verification (>= 92%).

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import io
import json

import numpy as np

from autonomous_swarm_cbf.barriers import ControlLyapunovFunction, ObstacleCBF
from autonomous_swarm_cbf.qp_solver import QPSolver
from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
from autonomous_swarm_cbf.server import SwarmCBFMCPServer, run_stdio_server
from autonomous_swarm_cbf.types import AgentState, DynamicsType, LinearConstraint, Obstacle


def test_obstacle_double_integrator_constraint():
    obs_cbf = ObstacleCBF()
    agent = AgentState(id="a0", position=[0.0, 0.0], velocity=[1.0, 0.0], max_accel=3.0)
    obs = Obstacle(id="o0", position=[1.0, 0.0], velocity=[0.0, 0.0])

    c = obs_cbf.build_double_integrator_constraint(agent, obs)
    assert c.category == "obstacle_hocbf"
    assert np.allclose(c.a, [2.0, 0.0])


def test_clf_no_target():
    clf = ControlLyapunovFunction()
    agent = AgentState(id="a_no_tgt", position=[1.0, 1.0], target=None)
    assert clf.evaluate_clf(agent) == 0.0
    assert clf.build_clf_constraint(agent) is None


def test_qp_solver_emergency_fallback():
    solver = QPSolver()
    # Infeasible hard constraints: u_x <= -1.0, but zero_u might also be tested
    u_nom = np.array([2.0, 0.0])
    hard_c = [
        LinearConstraint(a=[1.0, 0.0], b=-0.5, is_hard=True),
    ]
    u_fb, slack_fb, _status_fb = solver._solve_emergency_fallback(u_nom, hard_c, u_max=1.5, dim=2)
    assert u_fb[0] <= -0.5 + 1e-3
    assert slack_fb == 0.0


def test_safety_filter_double_integrator_nagumo():
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.DOUBLE_INTEGRATOR)
    a1 = AgentState(id="a1", position=[-1.0, 0.0], velocity=[0.2, 0.0], target=[1.0, 0.0])
    a2 = AgentState(id="a2", position=[1.0, 0.0], velocity=[-0.2, 0.0], target=[-1.0, 0.0])

    u1 = np.array([0.5, 0.0])
    u2 = np.array([-0.5, 0.0])
    _satisfied, residual = safety_filter.verify_nagumo_condition(a1, a2, u1, u2)
    assert residual is not None


def test_safety_filter_with_obstacles():
    safety_filter = SwarmSafetyFilter(dynamics=DynamicsType.DOUBLE_INTEGRATOR)
    agent = AgentState(id="a1", position=[0.0, 0.0], velocity=[0.5, 0.0], target=[2.0, 0.0])
    obs = Obstacle(id="o1", position=[0.5, 0.0], radius=0.2)
    res = safety_filter.filter_agent(agent, [], [obs])
    assert res.agent_id == "a1"
    assert res.num_constraints >= 1


def test_server_filter_double_integrator_mcp():
    server = SwarmCBFMCPServer()
    res = server.filter_control_command(
        agent_id="agent_di",
        position=[0.0, 0.0],
        velocity=[0.1, 0.0],
        target=[1.0, 0.0],
        dynamics="double_integrator",
    )
    assert res["agent_id"] == "agent_di"


def test_server_stdio_server_loop(monkeypatch):
    req = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}) + "\n"
    fake_stdin = io.StringIO(req)
    fake_stdout = io.StringIO()

    monkeypatch.setattr("sys.stdin", fake_stdin)
    monkeypatch.setattr("sys.stdout", fake_stdout)

    run_stdio_server()
    output = fake_stdout.getvalue()
    parsed = json.loads(output.strip())
    assert parsed["id"] == 10
    assert "tools" in parsed["result"]


def test_server_stdio_errors_carry_request_id(monkeypatch):
    lines = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 41,
                "method": "filter_control_command",
                "params": {"unexpected": 1},
            }
        ),
        "{not json",
        json.dumps({"jsonrpc": "2.0", "id": 42, "method": "tools/list"}),
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(lines) + "\n"))
    fake_stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", fake_stdout)

    run_stdio_server()
    responses = [json.loads(x) for x in fake_stdout.getvalue().splitlines()]

    assert responses[0]["id"] == 41
    assert responses[0]["error"]["code"] == -32602
    assert "id" in responses[1] and responses[1]["id"] is None
    assert responses[1]["error"]["code"] == -32700
    assert responses[2]["id"] == 42
    assert "tools" in responses[2]["result"]
