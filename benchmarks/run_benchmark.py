#!/usr/bin/env python3
"""Autonomous Swarm Benchmark Runner.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from rich.console import Console
from rich.table import Table

from autonomous_swarm_cbf.simulator import SwarmSimulator

console = Console()


def _zero_count_cell(count: int) -> str:
    if count == 0:
        return "[green]0 (Zero)[/green]"
    return f"[red]{count}[/red]"


def main():
    sim = SwarmSimulator.create_antipodal_circle_scenario(
        n_agents=16,
        radius=4.0,
        n_obstacles=4,
    )
    benchmarks = sim.run_comparative_benchmark(t_max=10.0)

    table = Table(title="Autonomous Swarm Safety Filter: Benchmark Results")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Nominal (Unfiltered)", style="red")
    table.add_column("Artificial Potential Field (APF)", style="yellow")
    table.add_column("Decentralized CLF-CBF-QP", style="bold green")

    unf = benchmarks["unfiltered"]
    apf = benchmarks["apf"]
    cbf = benchmarks["clf_cbf_qp"]

    table.add_row(
        "Min Distance (m)",
        f"{unf.min_inter_agent_distance:.4f} m",
        f"{apf.min_inter_agent_distance:.4f} m",
        f"{cbf.min_inter_agent_distance:.4f} m",
    )
    table.add_row(
        "Collisions",
        str(unf.physical_collisions),
        str(apf.physical_collisions),
        _zero_count_cell(cbf.physical_collisions),
    )
    table.add_row(
        "Invariance Violations",
        str(unf.invariance_violations),
        str(apf.invariance_violations),
        _zero_count_cell(cbf.invariance_violations),
    )
    table.add_row(
        "Forward Invariance Rate",
        f"{unf.forward_invariance_rate * 100:.1f}%",
        f"{apf.forward_invariance_rate * 100:.1f}%",
        f"[green]{cbf.forward_invariance_rate * 100:.1f}%[/green]",
    )
    table.add_row(
        "Mean Solve Latency",
        f"{unf.mean_solve_time_ms:.3f} ms",
        f"{apf.mean_solve_time_ms:.3f} ms",
        f"{cbf.mean_solve_time_ms:.3f} ms",
    )
    console.print(table)


if __name__ == "__main__":
    main()
