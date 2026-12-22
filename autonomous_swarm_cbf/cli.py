#!/usr/bin/env python3
"""Command-line interface for Autonomous Swarm Control Barrier Functions.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from rich.console import Console
from rich.table import Table

from autonomous_swarm_cbf.audit import SovereigntyAndSecretAuditor
from autonomous_swarm_cbf.server import SwarmCBFMCPServer, run_stdio_server
from autonomous_swarm_cbf.types import DynamicsType

console = Console()


def _zero_count_cell(count: int, zero_label: str) -> str:
    """Render a CLF-CBF-QP count, claiming the zero label only when it is zero."""
    if count == 0:
        return f"[bold green]0 ({zero_label})[/bold green]"
    return f"[bold red]{count}[/bold red]"


def _distance_cell(distance: float | None) -> str:
    """Render a minimum distance, which is None when nothing was measured."""
    if distance is None:
        return "n/a"
    return f"{distance:.4f} m"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not (value > 0.0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError(f"must be a finite number above 0, got {text}")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Swarm Control Barrier Functions (CBF) & Safety Verification"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Benchmark command
    bench_parser = subparsers.add_parser(
        "run-benchmark", help="Execute 16-agent antipodal swap benchmark"
    )
    bench_parser.add_argument(
        "--agents", "-n", type=_positive_int, default=16, help="Number of swarm agents"
    )
    bench_parser.add_argument(
        "--radius", "-r", type=float, default=4.0, help="Circle radius in meters"
    )
    bench_parser.add_argument(
        "--obstacles", "-o", type=_non_negative_int, default=4, help="Number of static obstacles"
    )
    bench_parser.add_argument(
        "--t-max", "-t", type=_positive_float, default=10.0, help="Simulation time in seconds"
    )
    bench_parser.add_argument(
        "--dynamics",
        "-d",
        choices=[d.value for d in DynamicsType],
        default=DynamicsType.SINGLE_INTEGRATOR.value,
        help="Agent dynamics: velocity control (default) or acceleration control",
    )
    bench_parser.add_argument("--json", action="store_true", help="Output results in JSON format")

    # Audit command
    audit_parser = subparsers.add_parser(
        "audit", help="Audit codebase for secrets and sovereign provenance"
    )
    audit_parser.add_argument(
        "--path", "-p", type=str, default=".", help="File or directory path to audit"
    )
    audit_parser.add_argument("--json", action="store_true", help="Output in JSON format")

    # Serve command
    subparsers.add_parser("serve", help="Run FastMCP JSON-RPC stdio server")

    # Legacy flags for direct script execution
    parser.add_argument("--audit-file", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.command == "serve":
        run_stdio_server()
        return

    # Handle audit
    target_path = getattr(args, "path", None) or getattr(args, "audit_file", None)
    if args.command == "audit" or getattr(args, "audit_file", None):
        target = target_path or "."
        auditor = SovereigntyAndSecretAuditor()
        res = auditor.audit_file_or_directory(target)

        if args.json:
            print(json.dumps(res, indent=2))
        else:
            table = Table(title="Section 10 Codebase Security & Provenance Audit")
            table.add_column("Property", style="bold cyan")
            table.add_column("Value")
            table.add_row("Target Path", res.get("target", ""))
            table.add_row("Files Scanned", str(res.get("files_scanned", 0)))
            table.add_row(
                "Release Veto",
                "[red]YES (BLOCKED)[/red]"
                if res.get("release_veto")
                else "[green]NO (CLEARED)[/green]",
            )
            table.add_row("Secrets Found", str(len(res.get("secret_findings", []))))
            table.add_row(
                "Provenance Status",
                "[green]VERIFIED (devsoniclk)[/green]"
                if len(res.get("provenance_violations", [])) == 0
                else f"[red]FAIL ({len(res['provenance_violations'])} files)[/red]",
            )
            console.print(table)
            if res.get("veto_reasons"):
                for r in res["veto_reasons"]:
                    console.print(f"[bold red]VETO REASON:[/bold red] {r}")

        sys.exit(1 if res.get("release_veto") else 0)

    if args.command == "run-benchmark" or args.command is None:
        n_agents = getattr(args, "agents", 16)
        radius = getattr(args, "radius", 4.0)
        n_obs = getattr(args, "obstacles", 4)
        t_max = getattr(args, "t_max", 10.0)
        dynamics = getattr(args, "dynamics", DynamicsType.SINGLE_INTEGRATOR.value)

        server = SwarmCBFMCPServer()
        try:
            results = server.simulate_antipodal_swap(
                n_agents=n_agents,
                radius=radius,
                n_obstacles=n_obs,
                t_max=t_max,
                dynamics=dynamics,
                compare_all=True,
            )
        except ValueError as e:
            bench_parser.error(str(e))

        if getattr(args, "json", False):
            print(json.dumps(results, indent=2))
        else:
            table = Table(
                title=(
                    f"Autonomous Swarm Benchmark ({n_agents} Agents, {n_obs} Obstacles, "
                    f"Radius={radius}m, {dynamics})"
                )
            )
            table.add_column("Benchmark Metric", style="bold cyan")
            table.add_column("Nominal (Unfiltered)", style="red")
            table.add_column("Potential Field (APF)", style="yellow")
            table.add_column("Decentralized CLF-CBF-QP", style="bold green")

            unf = results.get("unfiltered", {})
            apf = results.get("apf", {})
            cbf = results.get("clf_cbf_qp", {})

            table.add_row(
                "Min Inter-Agent Distance (m)",
                _distance_cell(unf.get("min_inter_agent_distance")),
                _distance_cell(apf.get("min_inter_agent_distance")),
                f"[bold]{_distance_cell(cbf.get('min_inter_agent_distance'))}[/bold]",
            )
            table.add_row(
                "Physical Collisions",
                str(unf.get("physical_collisions", 0)),
                str(apf.get("physical_collisions", 0)),
                _zero_count_cell(cbf.get("physical_collisions", 0), "Zero Collisions"),
            )
            table.add_row(
                "Invariance Violations (h < 0)",
                str(unf.get("invariance_violations", 0)),
                str(apf.get("invariance_violations", 0)),
                _zero_count_cell(cbf.get("invariance_violations", 0), "Zero Violations"),
            )
            table.add_row(
                "Forward Invariance Rate",
                f"{unf.get('forward_invariance_rate', 0.0) * 100:.1f}%",
                f"{apf.get('forward_invariance_rate', 0.0) * 100:.1f}%",
                f"[bold green]{cbf.get('forward_invariance_rate', 0.0) * 100:.1f}%[/bold green]",
            )
            table.add_row(
                "Mean Solve Latency (ms)",
                f"{unf.get('mean_solve_time_ms', 0.0):.3f} ms",
                f"{apf.get('mean_solve_time_ms', 0.0):.3f} ms",
                f"{cbf.get('mean_solve_time_ms', 0.0):.3f} ms (Real-Time)",
            )
            table.add_row(
                "Goals Reached",
                f"{unf.get('goal_reached_count', 0)} / {n_agents}",
                f"{apf.get('goal_reached_count', 0)} / {n_agents}",
                f"{cbf.get('goal_reached_count', 0)} / {n_agents}",
            )
            console.print(table)
        return


if __name__ == "__main__":
    main()
