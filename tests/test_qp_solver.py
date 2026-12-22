"""Tests for Quadratic Program (QP) solver under CLF-CBF constraints.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import numpy as np
import pytest

import autonomous_swarm_cbf.qp_solver as qp_solver_module
from autonomous_swarm_cbf.qp_solver import QPSolver
from autonomous_swarm_cbf.types import LinearConstraint, QPStatus


def test_qp_solver_unconstrained_feasible():
    solver = QPSolver()
    u_nom = np.array([0.5, 0.5])
    # Trivial loose constraint: u_x <= 10.0
    constraints = [LinearConstraint(a=[1.0, 0.0], b=10.0, is_hard=True)]

    u_opt, slack, status, t_ms = solver.solve(u_nom, constraints, u_max=1.5)
    assert np.allclose(u_opt, u_nom, atol=1e-3)
    assert slack == pytest.approx(0.0)
    assert status == QPStatus.OPTIMAL
    assert t_ms >= 0.0


def test_qp_solver_constrained_projection():
    solver = QPSolver()
    # Nominal pushes strongly in +x direction: [2.0, 0.0]
    u_nom = np.array([2.0, 0.0])
    # Hard barrier constraint: u_x <= 0.5
    constraints = [LinearConstraint(a=[1.0, 0.0], b=0.5, is_hard=True)]

    u_opt, _slack, _status, _ = solver.solve(u_nom, constraints, u_max=1.5)
    # Filter must clip u_x to <= 0.5
    assert u_opt[0] <= 0.5 + 1e-4
    assert np.linalg.norm(u_opt) <= 1.5 + 1e-4


def test_qp_solver_slack_relaxation():
    solver = QPSolver(slack_weight=50.0)
    u_nom = np.array([1.0, 0.0])
    # Conflicting constraints:
    # Hard barrier requires u_x <= 0.0
    # Soft CLF requires u_x >= 1.0 (i.e. -u_x <= -1.0)
    constraints = [
        LinearConstraint(a=[1.0, 0.0], b=0.0, is_hard=True),
        LinearConstraint(a=[-1.0, 0.0], b=-1.0, is_hard=False),
    ]

    u_opt, slack, status, _ = solver.solve(u_nom, constraints, u_max=1.5)
    # Hard barrier must be strictly respected: u_x <= 0
    assert u_opt[0] <= 1e-4
    # Soft CLF must be relaxed with positive slack delta
    assert slack >= 0.5
    assert status == QPStatus.FEASIBLE_RELAXED


def test_qp_solver_pure_python_fallback():
    solver = QPSolver()
    u_nom = np.array([1.2, 0.8])
    constraints = [
        LinearConstraint(a=[1.0, 1.0], b=1.0, is_hard=True),
    ]
    u_pg, _slack_pg, status_pg = solver._solve_projected_gradient(
        u_nom, constraints, u_max=1.5, dim=2
    )
    assert status_pg in [QPStatus.OPTIMAL, QPStatus.FEASIBLE_RELAXED]
    assert np.dot([1.0, 1.0], u_pg) <= 1.0 + 1e-3
    assert np.linalg.norm(u_pg) <= 1.5 + 1e-3


def test_qp_solver_projected_gradient_slack_relaxation():
    """The numpy-only solver must relax the soft CLF, not drop it.

    With scipy absent, solve() takes the projected-gradient path. That path used to
    stop sweeping before the dual had converged, report INFEASIBLE, and fall back to
    a solution with zero slack, so a filter installed without scipy silently stopped
    tracking the reference instead of trading it against the barrier.
    """
    solver = QPSolver(slack_weight=50.0)
    u_nom = np.array([1.0, 0.0])
    constraints = [
        LinearConstraint(a=[1.0, 0.0], b=0.0, is_hard=True),
        LinearConstraint(a=[-1.0, 0.0], b=-1.0, is_hard=False),
    ]

    u_pg, slack_pg, status_pg = solver._solve_projected_gradient(
        u_nom, constraints, u_max=1.5, dim=2
    )

    assert u_pg[0] <= 1e-3
    assert slack_pg == pytest.approx(1.0, abs=1e-2)
    assert status_pg == QPStatus.FEASIBLE_RELAXED


def test_solve_without_scipy_keeps_slack(monkeypatch):
    """solve() without scipy must return the same relaxed solution as with it."""
    monkeypatch.setattr(qp_solver_module, "HAS_SCIPY", False)
    solver = QPSolver(slack_weight=50.0)
    constraints = [
        LinearConstraint(a=[1.0, 0.0], b=0.0, is_hard=True),
        LinearConstraint(a=[-1.0, 0.0], b=-1.0, is_hard=False),
    ]

    u_opt, slack, status, _ = solver.solve(np.array([1.0, 0.0]), constraints, u_max=1.5)

    assert u_opt[0] <= 1e-3
    assert slack >= 0.5
    assert status == QPStatus.FEASIBLE_RELAXED


def test_emergency_fallback_reports_infeasible_when_barriers_conflict():
    """Two hard barriers that no command can satisfy must not be reported as solved."""
    solver = QPSolver()
    # Neighbours pinching the agent from both sides: u_x <= -0.2 and u_x >= 0.2.
    constraints = [
        LinearConstraint(a=[1.0, 0.0], b=-0.2, is_hard=True),
        LinearConstraint(a=[-1.0, 0.0], b=-0.2, is_hard=True),
    ]

    u_opt, _slack, status, _ = solver.solve(np.array([0.0, 1.0]), constraints, u_max=1.5)

    assert status == QPStatus.INFEASIBLE
    assert any(c.evaluate(u_opt) > 1e-6 for c in constraints)


def test_emergency_fallback_reports_infeasible_for_coincident_neighbour():
    """A neighbour at the same position gives a zero normal and an unsatisfiable barrier."""
    from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
    from autonomous_swarm_cbf.types import AgentState

    safety_filter = SwarmSafetyFilter()
    ego = AgentState(id="ego", position=[0.0, 0.0], target=[1.0, 0.0])
    twin = AgentState(id="twin", position=[0.0, 0.0])

    res = safety_filter.filter_agent(ego, [twin], [])

    assert res.status == QPStatus.INFEASIBLE
    assert res.forward_invariant is False


def test_emergency_stop_reports_clf_slack():
    """Stopping leaves the CLF unmet; the reported slack must say by how much."""
    solver = QPSolver()
    constraints = [
        LinearConstraint(a=[0.0, 1.0], b=0.0, is_hard=True),
        LinearConstraint(a=[0.0, -1.0], b=-2.0, is_hard=False),
    ]

    u_fb, slack_fb, status_fb = solver._solve_emergency_fallback(
        np.array([0.0, 1.0]), constraints, u_max=1.5, dim=2
    )

    assert np.allclose(u_fb, 0.0)
    assert slack_fb == pytest.approx(2.0)
    assert status_fb == QPStatus.FEASIBLE_RELAXED


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_nominal_is_never_returned_as_safe(bad):
    """A NaN or inf from an upstream controller must not come back as an optimal command."""
    solver = QPSolver()
    constraints = [LinearConstraint(a=[-1.0, 0.0], b=-0.5, is_hard=True)]

    u_opt, slack, status, _ = solver.solve(np.array([bad, 0.0]), constraints, u_max=1.5)

    assert np.all(np.isfinite(u_opt))
    assert np.isfinite(slack)
    assert status != QPStatus.OPTIMAL
    assert all(c.evaluate(u_opt) <= 1e-6 for c in constraints)
    assert np.linalg.norm(u_opt) <= 1.5 + 1e-6


def test_non_finite_constraint_is_reported_infeasible():
    """A barrier computed from a NaN state cannot be checked, so nothing satisfies it."""
    solver = QPSolver()
    constraints = [LinearConstraint(a=[np.nan, 0.0], b=0.0, is_hard=True)]

    u_opt, _slack, status, _ = solver.solve(np.array([0.5, 0.0]), constraints, u_max=1.5)

    assert np.all(np.isfinite(u_opt))
    assert status == QPStatus.INFEASIBLE


def test_filter_agent_stops_on_non_finite_nominal():
    from autonomous_swarm_cbf.safety_filter import SwarmSafetyFilter
    from autonomous_swarm_cbf.types import AgentState

    safety_filter = SwarmSafetyFilter()
    ego = AgentState(id="ego", position=[0.0, 0.0], target=[1.0, 0.0])
    nbr = AgentState(id="nbr", position=[0.5, 0.0])

    res = safety_filter.filter_agent(ego, [nbr], [], u_nominal=np.array([np.inf, 0.0]))

    assert np.all(np.isfinite(res.u_safe_array()))
    assert res.status != QPStatus.OPTIMAL


def test_three_dimensional_command_needs_no_dim_argument():
    """dim follows u_nom, so a 3D command is solved in 3D rather than crashing."""
    solver = QPSolver()
    constraints = [LinearConstraint(a=[1.0, 0.0, 0.0], b=0.2, is_hard=True)]

    u_opt, _slack, status, _ = solver.solve(np.array([1.0, 0.5, 0.3]), constraints, u_max=1.5)

    assert u_opt.shape == (3,)
    assert status == QPStatus.OPTIMAL
    assert u_opt == pytest.approx([0.2, 0.5, 0.3], abs=1e-4)


def test_non_finite_three_dimensional_command_brakes_in_three_dimensions():
    solver = QPSolver()

    u_opt, _slack, _status, _ = solver.solve(np.array([np.nan, 0.0, 0.0]), [], u_max=1.5)

    assert u_opt.shape == (3,)
    assert np.allclose(u_opt, 0.0)


def test_dim_that_disagrees_with_the_command_is_rejected():
    solver = QPSolver()

    with pytest.raises(ValueError, match="3 components but dim is 2"):
        solver.solve(np.array([1.0, 0.0, 0.0]), [], u_max=1.5, dim=2)
