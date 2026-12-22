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


@pytest.mark.parametrize(
    ("states", "message"),
    [
        ({"neighbors": [{"id": "b"}]}, "neighbor 'b' has no position"),
        ({"obstacles": [{"id": "o", "radius": 0.3}]}, "obstacle 'o' has no position"),
        ({"neighbors": [{"velocity": [0.0, 0.0]}]}, "every neighbor needs a position"),
    ],
)
def test_filter_control_command_requires_positions(states, message):
    # Without a position the state used to be placed at the origin, 0.6 m from
    # this agent, and the filter slowed it down for a neighbor that was not there.
    server = SwarmCBFMCPServer()

    with pytest.raises(ValueError, match=message):
        server.filter_control_command("a", [0.6, 0.0], u_nominal=[-1.0, 0.0], **states)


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


def test_evaluate_barrier_functions_rejects_states_of_another_dimension():
    server = SwarmCBFMCPServer()
    agent = {"id": "a0", "position": [0.0, 0.0]}

    # A one component neighbor used to be scored as if it sat at [0.2, 0.2].
    with pytest.raises(ValueError, match="neighbor 'a1' has 1 position components"):
        server.evaluate_barrier_functions(agent, [{"id": "a1", "position": [0.2]}])
    with pytest.raises(ValueError, match="obstacle 'o1' has 3 position components"):
        server.evaluate_barrier_functions(agent, [], [{"id": "o1", "position": [1.0, 0.0, 0.0]}])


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


def test_verify_forward_invariance_reports_mismatched_commands_plainly():
    server = SwarmCBFMCPServer()
    arguments = {
        "agent_i": {"id": "a0", "position": [-0.5, 0.0]},
        "agent_j": {"id": "a1", "position": [0.5, 0.0]},
        "u_i": [-0.2, 0.5],
        "u_j": [0.2, -0.5, 0.0],
    }

    resp = server.call_tool(9, {"name": "verify_forward_invariance", "arguments": arguments})

    assert resp["result"]["isError"] is True
    assert resp["result"]["content"][0]["text"] == (
        "u_j has shape (3,) but the agents have 2 dimensions"
    )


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


def _run_session(monkeypatch, requests):
    import io

    from autonomous_swarm_cbf.server import run_stdio_server

    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    run_stdio_server()
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def test_mcp_client_session(monkeypatch):
    """The handshake and tool calls an MCP client sends, in the order it sends them."""
    responses = _run_session(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "filter_control_command",
                    "arguments": {
                        "agent_id": "a0",
                        "position": [0.0, 0.0],
                        "target": [1.0, 0.0],
                    },
                },
            },
            {"jsonrpc": "2.0", "id": 4, "method": "ping"},
        ],
    )

    # The notification gets no reply, so four requests give four responses.
    assert [r["id"] for r in responses] == [1, 2, 3, 4]

    init = responses[0]["result"]
    assert init["protocolVersion"] == "2025-06-18"
    assert "tools" in init["capabilities"]
    assert init["serverInfo"]["name"]

    tools = {t["name"]: t for t in responses[1]["result"]["tools"]}
    assert len(tools) == 5
    schema = tools["filter_control_command"]["inputSchema"]
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"agent_id", "position"}
    assert schema["properties"]["position"]["type"] == "array"
    assert tools["audit_codebase"]["inputSchema"]["required"] == []

    call = responses[2]["result"]
    assert call["isError"] is False
    payload = json.loads(call["content"][0]["text"])
    assert payload["agent_id"] == "a0"
    assert len(payload["u_safe"]) == 2

    assert responses[3]["result"] == {}


def test_mcp_tools_call_errors(monkeypatch):
    responses = _run_session(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "filter_control_command", "arguments": {"bogus": 1}},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "filter_control_command",
                    "arguments": {
                        "agent_id": "a0",
                        "position": [0.0, 0.0],
                        "dynamics": "double-integrator",
                    },
                },
            },
            {"jsonrpc": "2.0", "id": 4, "method": "initialize", "params": {}},
        ],
    )

    assert responses[0]["error"]["code"] == -32602
    assert responses[1]["error"]["code"] == -32602
    # A tool that runs and fails reports it in the result, as MCP specifies.
    assert responses[2]["result"]["isError"] is True
    assert "Unknown dynamics" in responses[2]["result"]["content"][0]["text"]
    assert responses[3]["result"]["protocolVersion"]


def test_direct_method_with_bad_arguments_is_invalid_params(monkeypatch):
    """A tool called directly as a method reports wrong arguments as -32602, like tools/call."""
    responses = _run_session(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "filter_control_command", "params": {"bogus": 1}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "verify_forward_invariance",
                "params": {"agent_i": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "filter_control_command",
                "params": {"agent_id": "a0", "position": [0.0, 0.0], "dynamics": "warp"},
            },
        ],
    )

    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[0]["error"]["code"] == -32602
    assert "Invalid arguments for filter_control_command" in responses[0]["error"]["message"]
    assert responses[1]["error"]["code"] == -32602
    assert "agent_j" in responses[1]["error"]["message"]
    # Arguments that fit the signature reach the tool, and its own failure stays an
    # internal error rather than being blamed on the request's shape.
    assert responses[2]["error"]["code"] == -32603
    assert "Unknown dynamics" in responses[2]["error"]["message"]


def test_notifications_get_no_reply(monkeypatch):
    responses = _run_session(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9}},
            {"jsonrpc": "2.0", "method": "no_such_method"},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/list"},
        ],
    )

    assert [r["id"] for r in responses] == [5]


def test_cli_benchmark_passes_dynamics_through(monkeypatch, capsys):
    from autonomous_swarm_cbf import cli

    seen = {}

    def fake_simulate(self, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(cli.SwarmCBFMCPServer, "simulate_antipodal_swap", fake_simulate)
    monkeypatch.setattr(
        "sys.argv",
        ["swarm-cbf", "run-benchmark", "--dynamics", "double_integrator", "--json"],
    )
    cli.main()

    assert seen["dynamics"] == "double_integrator"


def test_cli_benchmark_defaults_to_single_integrator(monkeypatch):
    from autonomous_swarm_cbf import cli

    seen = {}

    def fake_simulate(self, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(cli.SwarmCBFMCPServer, "simulate_antipodal_swap", fake_simulate)
    monkeypatch.setattr("sys.argv", ["swarm-cbf", "run-benchmark", "--json"])
    cli.main()

    assert seen["dynamics"] == "single_integrator"


def test_cli_benchmark_rejects_unknown_dynamics(monkeypatch, capsys):
    from autonomous_swarm_cbf import cli

    monkeypatch.setattr("sys.argv", ["swarm-cbf", "run-benchmark", "--dynamics", "unicycle"])
    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--agents", "-1"),
        ("--agents", "0"),
        ("--obstacles", "-2"),
        ("--t-max", "0"),
        ("--t-max", "-1"),
        ("--t-max", "inf"),
    ],
)
def test_cli_benchmark_rejects_impossible_sizes(monkeypatch, capsys, flag, value):
    from autonomous_swarm_cbf import cli

    monkeypatch.setattr("sys.argv", ["swarm-cbf", "run-benchmark", flag, value])
    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_cli_benchmark_of_a_lone_agent_prints_strict_json(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr(
        "sys.argv",
        ["swarm-cbf", "run-benchmark", "-n", "1", "-o", "0", "-t", "0.2", "--json"],
    )
    main()

    def reject(constant):
        raise ValueError(f"non strict JSON constant {constant}")

    data = json.loads(capsys.readouterr().out, parse_constant=reject)
    assert all(m["min_inter_agent_distance"] is None for m in data.values())


def test_cli_benchmark_table_of_a_lone_agent_says_n_a(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr(
        "sys.argv", ["swarm-cbf", "run-benchmark", "-n", "1", "-o", "0", "-t", "0.2"]
    )
    main()

    out = capsys.readouterr().out
    assert "n/a" in out
    assert "inf m" not in out


@pytest.mark.parametrize(
    "arguments,name",
    [
        ({"n_agents": 0}, "n_agents"),
        ({"n_agents": -3}, "n_agents"),
        ({"n_agents": 2.5}, "n_agents"),
        ({"n_obstacles": -2}, "n_obstacles"),
        ({"t_max": 0}, "t_max"),
        ({"t_max": -1.0}, "t_max"),
        ({"t_max": 0.01}, "t_max"),
        ({"t_max": 1e400}, "t_max"),
    ],
)
def test_simulate_antipodal_swap_rejects_impossible_sizes(monkeypatch, arguments, name):
    """A run that simulates nothing must not come back as zero collisions and full invariance."""
    responses = _run_session(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "simulate_antipodal_swap",
                    "arguments": {"compare_all": False, "t_max": 0.2, **arguments},
                },
            }
        ],
    )

    result = responses[0]["result"]
    assert result["isError"] is True
    assert result["content"][0]["text"].startswith(name)


def test_simulate_antipodal_swap_accepts_a_single_step():
    res = SwarmCBFMCPServer().simulate_antipodal_swap(
        n_agents=2, n_obstacles=0, t_max=0.05, compare_all=False
    )

    assert res["clf_cbf_qp"]["total_steps"] == 1


def test_cli_benchmark_rejects_a_horizon_under_one_step(monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    monkeypatch.setattr("sys.argv", ["swarm-cbf", "run-benchmark", "--t-max", "0.01"])
    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 2
    assert "at least one 0.05 s step" in capsys.readouterr().err
