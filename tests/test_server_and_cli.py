"""Tests for FastMCP JSON-RPC stdio server and CLI.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import json

import pytest
from rich.console import Console

from autonomous_swarm_cbf.server import SwarmCBFMCPServer


def test_mcp_tools_list():
    server = SwarmCBFMCPServer()
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    resp = server.handle_request(req)
    assert resp["id"] == 1
    assert "tools" in resp["result"]
    tool_names = [t["name"] for t in resp["result"]["tools"]]
    assert "filter_control_command" in tool_names
    assert "evaluate_barrier_functions" in tool_names
    assert "simulate_antipodal_swap" in tool_names
    assert "verify_forward_invariance" in tool_names
    assert "audit_codebase" in tool_names


def test_mcp_filter_control_command():
    server = SwarmCBFMCPServer()
    req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "filter_control_command",
        "params": {
            "agent_id": "a0",
            "position": [-1.0, 0.0],
            "velocity": [1.0, 0.0],
            "target": [1.0, 0.0],
            "neighbors": [{"id": "a1", "position": [1.0, 0.0], "velocity": [-1.0, 0.0]}],
            "obstacles": [],
        },
    }
    resp = server.handle_request(req)
    assert resp["id"] == 2
    res = resp["result"]
    assert "u_safe" in res
    assert res["status"] in ["optimal", "feasible_relaxed"]


def test_mcp_evaluate_barrier_functions():
    server = SwarmCBFMCPServer()
    req = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "evaluate_barrier_functions",
        "params": {
            "agent": {"id": "a0", "position": [0.0, 0.0]},
            "neighbors": [{"id": "a1", "position": [1.0, 0.0]}],
            "obstacles": [{"id": "o1", "position": [0.0, 1.0]}],
        },
    }
    resp = server.handle_request(req)
    res = resp["result"]
    assert res["agent_id"] == "a0"
    assert res["forward_invariant"] is True
    assert len(res["inter_agent_barriers"]) == 1
    assert len(res["obstacle_barriers"]) == 1


def test_mcp_verify_forward_invariance():
    server = SwarmCBFMCPServer()
    req = {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "verify_forward_invariance",
        "params": {
            "agent_i": {"id": "a0", "position": [-0.5, 0.0]},
            "agent_j": {"id": "a1", "position": [0.5, 0.0]},
            "u_i": [-0.2, 0.5],
            "u_j": [0.2, -0.5],
        },
    }
    resp = server.handle_request(req)
    res = resp["result"]
    assert "nagumo_satisfied" in res
    assert "h_ij" in res


def test_mcp_invalid_method():
    server = SwarmCBFMCPServer()
    req = {"jsonrpc": "2.0", "id": 99, "method": "unknown_tool"}
    resp = server.handle_request(req)
    assert "error" in resp
    assert resp["error"]["code"] == -32601


def test_cli_run_benchmark(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "swarm-cbf",
            "run-benchmark",
            "--agents",
            "4",
            "--radius",
            "2.0",
            "--obstacles",
            "1",
            "--t-max",
            "1.0",
        ],
    )
    main()
    captured = capsys.readouterr()
    assert "Autonomous Swarm Benchmark" in captured.out or "Autonomous Swarm Benchmark" in str(
        captured
    )


def test_cli_run_benchmark_json(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "swarm-cbf",
            "run-benchmark",
            "--agents",
            "4",
            "--radius",
            "2.0",
            "--obstacles",
            "0",
            "--t-max",
            "1.0",
            "--json",
        ],
    )
    main()
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "clf_cbf_qp" in data


def test_cli_audit(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr("sys.argv", ["swarm-cbf", "audit", "--path", "autonomous_swarm_cbf"])
    try:
        main()
    except SystemExit as e:
        assert e.code == 0
    captured = capsys.readouterr()
    assert "Section 10 Codebase Security" in captured.out or "VERIFIED" in str(captured)


def test_cli_audit_json(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr(
        "sys.argv", ["swarm-cbf", "audit", "--path", "autonomous_swarm_cbf", "--json"]
    )
    try:
        main()
    except SystemExit as e:
        assert e.code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["release_veto"] is False


def test_cli_benchmark_does_not_claim_zero_when_filter_collides(monkeypatch, capsys):
    from autonomous_swarm_cbf import cli

    def fake_results(self, **kwargs):
        metrics = {
            "min_inter_agent_distance": 0.1,
            "physical_collisions": 7,
            "invariance_violations": 9,
            "forward_invariance_rate": 0.5,
            "mean_solve_time_ms": 0.1,
            "goal_reached_count": 0,
        }
        return {"unfiltered": metrics, "apf": metrics, "clf_cbf_qp": metrics}

    monkeypatch.setattr(cli.SwarmCBFMCPServer, "simulate_antipodal_swap", fake_results)
    monkeypatch.setattr(cli, "console", Console(width=200))
    monkeypatch.setattr("sys.argv", ["swarm-cbf", "run-benchmark", "--agents", "4"])
    cli.main()
    out = capsys.readouterr().out
    assert "Zero Collisions" not in out
    assert "Zero Violations" not in out


def test_cli_benchmark_labels_zero_counts(monkeypatch, capsys):
    from autonomous_swarm_cbf import cli

    def fake_results(self, **kwargs):
        metrics = {"physical_collisions": 0, "invariance_violations": 0}
        return {"unfiltered": metrics, "apf": metrics, "clf_cbf_qp": metrics}

    monkeypatch.setattr(cli.SwarmCBFMCPServer, "simulate_antipodal_swap", fake_results)
    monkeypatch.setattr(cli, "console", Console(width=200))
    monkeypatch.setattr("sys.argv", ["swarm-cbf", "run-benchmark", "--agents", "4"])
    cli.main()
    out = capsys.readouterr().out
    assert "Zero Collisions" in out
    assert "Zero Violations" in out


@pytest.mark.parametrize(
    "method,params",
    [
        (
            "filter_control_command",
            {"agent_id": "a0", "position": [0.0, 0.0], "u_nominal": [1.0, 0.0]},
        ),
        ("simulate_antipodal_swap", {"n_agents": 2, "n_obstacles": 0, "t_max": 0.1}),
        (
            "verify_forward_invariance",
            {
                "agent_i": {"id": "a", "position": [0.0, 0.0]},
                "agent_j": {"id": "b", "position": [1.0, 0.0]},
                "u_i": [0.0, 0.0],
                "u_j": [0.0, 0.0],
            },
        ),
    ],
)
def test_server_rejects_unknown_dynamics(method, params):
    """A misspelt dynamics name must not silently fall back to single integrator."""
    server = SwarmCBFMCPServer()
    with pytest.raises(ValueError, match="double_integrator"):
        getattr(server, method)(dynamics="double-integrator", **params)


def test_server_accepts_known_dynamics_names():
    server = SwarmCBFMCPServer()
    res = server.verify_forward_invariance(
        agent_i={"id": "a", "position": [0.0, 0.0]},
        agent_j={"id": "b", "position": [1.0, 0.0]},
        u_i=[0.0, 0.0],
        u_j=[0.0, 0.0],
        dynamics="double_integrator",
    )
    assert res["dynamics"] == "double_integrator"
