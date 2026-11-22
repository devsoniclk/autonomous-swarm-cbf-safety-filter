#!/usr/bin/env python3
"""Autonomous Swarm Simulation Demo using Decentralized CLF-CBF-QP Filter.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from rich.console import Console

from autonomous_swarm_cbf.simulator import SwarmSimulator
from autonomous_swarm_cbf.types import DynamicsType

console = Console()


def main():
    console.print("[bold cyan]Initializing 16-Agent Antipodal Circle Scenario...[/bold cyan]")
    sim = SwarmSimulator.create_antipodal_circle_scenario(
        n_agents=16,
        radius=4.0,
        n_obstacles=4,
        dynamics=DynamicsType.SINGLE_INTEGRATOR,
    )

    console.print("[bold green]Executing Simulation for 10.0 seconds...[/bold green]")
    metrics = sim.run_simulation(controller="clf_cbf_qp", t_max=10.0)

    console.print(
        f"[bold yellow]Minimum Inter-Agent Distance:[/bold yellow] {metrics.min_inter_agent_distance:.4f} m"
    )
    console.print(f"[bold green]Physical Collisions:[/bold green] {metrics.physical_collisions}")
    console.print(
        f"[bold green]Invariance Violations (h < 0):[/bold green] {metrics.invariance_violations}"
    )
    console.print(
        f"[bold cyan]Forward Set Invariance Rate:[/bold cyan] {metrics.forward_invariance_rate * 100:.1f}%"
    )
    console.print(f"[bold white]Mean QP Latency:[/bold white] {metrics.mean_solve_time_ms:.3f} ms")


if __name__ == "__main__":
    main()
