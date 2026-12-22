#!/usr/bin/env python3
"""JSON-RPC 2.0 stdio FastMCP Server for Swarm Control Barrier Functions.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import inspect
import json
import math
import numbers
import sys
from typing import Any, get_type_hints

import numpy as np
from pydantic import TypeAdapter

from autonomous_swarm_cbf import __version__
from autonomous_swarm_cbf.audit import SovereigntyAndSecretAuditor
from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
from autonomous_swarm_cbf.simulator import SwarmSimulator
from autonomous_swarm_cbf.types import (
    AgentState,
    DynamicsType,
    Obstacle,
    check_same_dimension,
)


def _parse_dynamics(dynamics: str | DynamicsType) -> DynamicsType:
    """Map a dynamics name to its model, refusing names that are not one.

    Falling back to single integrator on a typo would read an acceleration
    command as a velocity, so an unknown name is an error.
    """
    try:
        return DynamicsType(dynamics)
    except ValueError:
        valid = ", ".join(d.value for d in DynamicsType)
        raise ValueError(f"Unknown dynamics {dynamics!r}; expected one of: {valid}") from None


def _check_swap_sizes(n_agents: int, n_obstacles: int, t_max: float) -> None:
    """Refuse benchmark sizes that cannot describe a real run.

    Without this a negative obstacle count ran with no obstacles, and no agents
    or a zero horizon ran nothing and still reported zero collisions and a
    forward invariance rate of 1.0, which reads as a verified result.
    """
    if isinstance(n_agents, bool) or not isinstance(n_agents, numbers.Integral) or n_agents < 1:
        raise ValueError(f"n_agents must be a whole number of at least 1, got {n_agents!r}")
    if (
        isinstance(n_obstacles, bool)
        or not isinstance(n_obstacles, numbers.Integral)
        or n_obstacles < 0
    ):
        raise ValueError(f"n_obstacles must be a whole number of at least 0, got {n_obstacles!r}")
    if not (isinstance(t_max, numbers.Real) and math.isfinite(t_max) and t_max > 0.0):
        raise ValueError(f"t_max must be a finite number of seconds above 0, got {t_max!r}")


def _required_position(state: dict[str, Any], kind: str) -> Any:
    """Return a neighbor or obstacle's position, refusing one that has none."""
    if "position" not in state:
        if "id" in state:
            raise ValueError(f"{kind} {state['id']!r} has no position")
        raise ValueError(f"every {kind} needs a position")
    return state["position"]


# Model Context Protocol revisions whose handshake and tool calls this server
# follows. A client asking for one of them gets it back; otherwise the latest.
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[-1]

TOOLS = {
    "filter_control_command": (
        "Filter single or multi-agent control through decentralized CLF-CBF-QP"
    ),
    "evaluate_barrier_functions": (
        "Compute pairwise rCBF and obstacle barrier metrics and clearances"
    ),
    "simulate_antipodal_swap": (
        "Run 16-agent antipodal circular swap benchmark with formal metrics"
    ),
    "verify_forward_invariance": (
        "Verify Nagumo theorem forward invariance condition dot(h) + alpha * h >= 0"
    ),
    "audit_codebase": (
        "Audit source tree for Section 10 security, secrets, and sovereign provenance"
    ),
}


def _result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _check_arguments(
    req_id: Any, name: str, tool: Any, arguments: dict[str, Any]
) -> dict[str, Any] | None:
    """Return an invalid params error if the arguments do not fit the tool's signature.

    Without this a missing or unknown argument surfaced as the TypeError of the
    call itself and was reported as an internal error, blaming the server for
    the client's request.
    """
    try:
        inspect.signature(tool).bind(**arguments)
    except TypeError as e:
        return _error(req_id, -32602, f"Invalid arguments for {name}: {e}")
    return None


def _input_schema(fn: Any) -> dict[str, Any]:
    """Build a tool's JSON Schema from its signature and type hints."""
    hints = get_type_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        schema = TypeAdapter(hints[name]).json_schema()
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            schema["default"] = param.default
        properties[name] = schema
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


class SwarmCBFMCPServer:
    """FastMCP Server providing formal swarm safety filter tools to autonomous agents."""

    def __init__(self):
        self.single_filter = SwarmSafetyFilter(dynamics=DynamicsType.SINGLE_INTEGRATOR)
        self.double_filter = SwarmSafetyFilter(dynamics=DynamicsType.DOUBLE_INTEGRATOR)
        self.auditor = SovereigntyAndSecretAuditor()

    def _engine(self, dynamics: DynamicsType) -> SwarmSafetyFilter:
        if dynamics == DynamicsType.DOUBLE_INTEGRATOR:
            return self.double_filter
        return self.single_filter

    def filter_control_command(
        self,
        agent_id: str,
        position: list[float],
        velocity: list[float] | None = None,
        u_nominal: list[float] | None = None,
        target: list[float] | None = None,
        neighbors: list[dict[str, Any]] | None = None,
        obstacles: list[dict[str, Any]] | None = None,
        dynamics: str = "single_integrator",
        max_speed: float = 1.5,
        max_accel: float = 3.0,
        radius: float = 0.15,
    ) -> dict[str, Any]:
        """Filter a control command through decentralized reciprocal Control Barrier Functions."""
        dyn_type = _parse_dynamics(dynamics)
        vel = velocity or [0.0] * len(position)
        ego = AgentState(
            id=agent_id,
            position=position,
            velocity=vel,
            radius=radius,
            max_speed=max_speed,
            max_accel=max_accel,
            target=target,
        )

        # A neighbor or obstacle sent without a position used to be placed at the
        # origin, so the filter steered around something that was never there.
        nbr_objs = []
        for n in neighbors or []:
            nbr_pos = _required_position(n, "neighbor")
            nbr_objs.append(
                AgentState(
                    id=n.get("id", "nbr"),
                    position=nbr_pos,
                    velocity=n.get("velocity", [0.0] * len(nbr_pos)),
                    radius=n.get("radius", radius),
                    max_speed=n.get("max_speed", max_speed),
                    max_accel=n.get("max_accel", max_accel),
                )
            )

        obs_objs = []
        for o in obstacles or []:
            obs_pos = _required_position(o, "obstacle")
            obs_objs.append(
                Obstacle(
                    id=o.get("id", "obs"),
                    position=obs_pos,
                    radius=o.get("radius", 0.25),
                    velocity=o.get("velocity", [0.0] * len(obs_pos)),
                    is_dynamic=o.get("is_dynamic", False),
                )
            )

        engine = self._engine(dyn_type)
        u_nom_arr = np.asarray(u_nominal, dtype=np.float64) if u_nominal is not None else None

        res = engine.filter_agent(ego, nbr_objs, obs_objs, u_nominal=u_nom_arr)
        return res.model_dump()

    def evaluate_barrier_functions(
        self,
        agent: dict[str, Any],
        neighbors: list[dict[str, Any]],
        obstacles: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compute scalar barrier values h(x) and clearances across neighbors and obstacles."""
        ego = AgentState(**agent)
        nbr_objs = [AgentState(**n) for n in neighbors]
        obs_objs = [Obstacle(**o) for o in (obstacles or [])]
        check_same_dimension(ego, [*nbr_objs, *obs_objs])

        rcbf = self.single_filter.rcbf
        obs_cbf = self.single_filter.obstacle_cbf

        inter_barriers = []
        min_barrier = float("inf")

        for nbr in nbr_objs:
            h_val = rcbf.evaluate_barrier(ego, nbr)
            dist = float(np.linalg.norm(ego.pos_array() - nbr.pos_array()))
            ds = rcbf.safe_distance(ego, nbr)
            inter_barriers.append(
                {
                    "neighbor_id": nbr.id,
                    "barrier_value": round(h_val, 6),
                    "distance": round(dist, 4),
                    "safe_distance": round(ds, 4),
                    "is_safe": h_val >= 0.0,
                }
            )
            min_barrier = min(min_barrier, h_val)

        obs_barriers = []
        for obs in obs_objs:
            h_obs = obs_cbf.evaluate_barrier(ego, obs)
            dist_obs = float(np.linalg.norm(ego.pos_array() - obs.pos_array()))
            r_safe = obs_cbf.safe_radius(ego, obs)
            obs_barriers.append(
                {
                    "obstacle_id": obs.id,
                    "barrier_value": round(h_obs, 6),
                    "distance": round(dist_obs, 4),
                    "safe_distance": round(r_safe, 4),
                    "is_safe": h_obs >= 0.0,
                }
            )
            min_barrier = min(min_barrier, h_obs)

        return {
            "agent_id": ego.id,
            "min_barrier_value": round(min_barrier, 6) if min_barrier != float("inf") else 100.0,
            "forward_invariant": min_barrier >= 0.0,
            "inter_agent_barriers": inter_barriers,
            "obstacle_barriers": obs_barriers,
        }

    def simulate_antipodal_swap(
        self,
        n_agents: int = 16,
        radius: float = 4.0,
        n_obstacles: int = 4,
        t_max: float = 10.0,
        dynamics: str = "single_integrator",
        compare_all: bool = True,
    ) -> dict[str, Any]:
        """Run benchmark simulation of antipodal circular swap with formal verification."""
        dyn_type = _parse_dynamics(dynamics)
        _check_swap_sizes(n_agents, n_obstacles, t_max)
        sim = SwarmSimulator.create_antipodal_circle_scenario(
            n_agents=n_agents,
            radius=radius,
            n_obstacles=n_obstacles,
            dynamics=dyn_type,
        )
        if t_max / sim.dt + 1e-9 < 1.0:
            raise ValueError(f"t_max must cover at least one {sim.dt} s step, got {t_max!r}")

        if compare_all:
            bench_results = sim.run_comparative_benchmark(t_max=t_max)
            return {k: v.model_dump() for k, v in bench_results.items()}
        else:
            metrics = sim.run_simulation(controller="clf_cbf_qp", t_max=t_max)
            return {"clf_cbf_qp": metrics.model_dump()}

    def verify_forward_invariance(
        self,
        agent_i: dict[str, Any],
        agent_j: dict[str, Any],
        u_i: list[float],
        u_j: list[float],
        dynamics: str = "single_integrator",
    ) -> dict[str, Any]:
        """Formally test Nagumo forward invariance condition dot(h) + alpha * h >= 0."""
        engine = self._engine(_parse_dynamics(dynamics))
        ego = AgentState(**agent_i)
        other = AgentState(**agent_j)

        satisfied, residual = engine.verify_nagumo_condition(
            ego, other, np.asarray(u_i), np.asarray(u_j)
        )
        return {
            "nagumo_satisfied": satisfied,
            "nagumo_residual": round(float(residual), 6),
            "h_ij": round(float(engine.rcbf.evaluate_barrier(ego, other)), 6),
            "dynamics": dynamics,
        }

    def audit_codebase(self, target_path: str = ".") -> dict[str, Any]:
        """Audit source tree for secrets, copyleft licenses, and sovereign author attribution."""
        return self.auditor.audit_file_or_directory(target_path)

    def tools_list(self) -> dict[str, Any]:
        """Describe every tool with the JSON schema of its arguments, as MCP clients expect."""
        return {
            "tools": [
                {
                    "name": name,
                    "description": description,
                    "inputSchema": _input_schema(getattr(self, name)),
                }
                for name, description in TOOLS.items()
            ]
        }

    def call_tool(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Run an MCP tools/call request."""
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in TOOLS:
            return _error(req_id, -32602, f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            return _error(req_id, -32602, "Tool arguments must be an object")
        tool = getattr(self, name)
        bad_args = _check_arguments(req_id, name, tool, arguments)
        if bad_args is not None:
            return bad_args

        # A tool that runs and fails is reported in the result with isError, so
        # the calling model can see the message; protocol errors are kept for
        # requests that never reached the tool.
        try:
            res = tool(**arguments)
        except Exception as e:  # noqa: BLE001
            return _result(req_id, {"content": [{"type": "text", "text": str(e)}], "isError": True})
        text = json.dumps(res, default=str)
        return _result(req_id, {"content": [{"type": "text", "text": text}], "isError": False})

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return _error(req_id, -32602, "params must be an object")

        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else PROTOCOL_VERSION
            return _result(
                req_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "autonomous-swarm-cbf", "version": __version__},
                },
            )
        if method == "ping":
            return _result(req_id, {})
        if method == "tools/list":
            return _result(req_id, self.tools_list())
        if method == "tools/call":
            return self.call_tool(req_id, params)
        # The tools can also be called directly by name with their arguments as params.
        if method in TOOLS:
            tool = getattr(self, method)
            bad_args = _check_arguments(req_id, method, tool, params)
            if bad_args is not None:
                return bad_args
            return _result(req_id, tool(**params))
        return _error(req_id, -32601, f"Method {method} not found")


def run_stdio_server():
    """Stdio JSON-RPC loop handling tool execution."""
    server = SwarmCBFMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        # JSON-RPC 2.0 requires every response, errors included, to carry the
        # request id (null when it could not be read) so the client can match it.
        req_id = None
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {e}"},
            }
        else:
            if not isinstance(req, dict):
                resp = _error(None, -32600, "Invalid Request: expected a JSON object")
            else:
                req_id = req.get("id")
                try:
                    resp = server.handle_request(req)
                except Exception as e:  # noqa: BLE001
                    resp = _error(req_id, -32603, str(e))
                # A request without an id is a notification (such as MCP's
                # notifications/initialized), and JSON-RPC forbids replying to it.
                if "id" not in req:
                    continue
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
