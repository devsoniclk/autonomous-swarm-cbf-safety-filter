"""Real-time Quadratic Program (QP) solver for CLF-CBF-QP safety filters.

Solves the constrained convex optimization problem:
    min_{u, delta >= 0} 0.5 * ||u - u_nom||^2 + 0.5 * p_slack * delta^2
    subject to:
        a_i^T u <= b_i                     (Hard CBF safety barriers)
        a_clf^T u - delta <= b_clf          (Soft CLF convergence)
        -u_max <= u_k <= u_max              (Actuator box limits)
        ||u||_2 <= u_max                    (Actuator L2 saturation)
        delta >= 0                          (Slack non-negativity)

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import time

import numpy as np

from autonomous_swarm_cbf.types import LinearConstraint, QPStatus

try:
    from scipy.optimize import minimize

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


class QPSolver:
    """Real-time Quadratic Program Solver tailored for CLF-CBF-QP filters."""

    def __init__(
        self,
        slack_weight: float = 100.0,
        max_iter: int = 150,
        tol: float = 1e-6,
    ):
        """Initialize QP solver.

        Args:
            slack_weight: Weight p_slack penalizing CLF relaxation delta
            max_iter: Maximum optimization iterations
            tol: Convergence tolerance
        """
        self.slack_weight = float(slack_weight)
        self.relaxation = 1.8
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def solve(
        self,
        u_nom: np.ndarray,
        constraints: list[LinearConstraint],
        u_max: float,
        dim: int | None = None,
    ) -> tuple[np.ndarray, float, QPStatus, float]:
        """Solve the CLF-CBF-QP.

        Args:
            u_nom: Desired nominal control vector (d-dim)
            constraints: List of synthesized linear halfspace constraints
            u_max: Maximum actuator command norm
            dim: Control vector dimensionality; defaults to the length of u_nom

        Returns:
            Tuple of (u_safe, slack_delta, status, solve_time_ms)
        """
        start_time = time.perf_counter()
        u_nom = np.asarray(u_nom, dtype=np.float64)
        if u_nom.ndim != 1:
            raise ValueError(f"u_nom must be a vector, got shape {u_nom.shape}")
        if dim is None:
            dim = u_nom.shape[0]
        elif u_nom.shape[0] != dim:
            raise ValueError(f"u_nom has {u_nom.shape[0]} components but dim is {dim}")

        # A NaN or inf from the upstream controller is not a command anyone asked
        # for, and NaN compares false against every bound, so it would otherwise
        # pass the feasibility check below and be returned as optimal. Brake instead.
        if not np.all(np.isfinite(u_nom)):
            u_opt, slack_opt, status = self._solve_emergency_fallback(
                np.zeros(dim, dtype=np.float64), constraints, u_max, dim
            )
            solve_time_ms = (time.perf_counter() - start_time) * 1000.0
            return u_opt, slack_opt, status, solve_time_ms

        # First, check if unconstrained u_nom satisfies all constraints and saturation
        if self._is_feasible(u_nom, 0.0, constraints, u_max):
            solve_time_ms = (time.perf_counter() - start_time) * 1000.0
            return u_nom.copy(), 0.0, QPStatus.OPTIMAL, solve_time_ms

        # Try SciPy optimizer if available
        if HAS_SCIPY:
            u_opt, slack_opt, status = self._solve_scipy(u_nom, constraints, u_max, dim)
        else:
            u_opt, slack_opt, status = self._solve_projected_gradient(
                u_nom, constraints, u_max, dim
            )

        # Fallback if solver reports infeasibility: relax CLF completely and project on hard barriers
        if status == QPStatus.INFEASIBLE:
            u_opt, slack_opt, status = self._solve_emergency_fallback(
                u_nom, constraints, u_max, dim
            )

        solve_time_ms = (time.perf_counter() - start_time) * 1000.0
        return u_opt, slack_opt, status, solve_time_ms

    def _is_feasible(
        self,
        u: np.ndarray,
        delta: float,
        constraints: list[LinearConstraint],
        u_max: float,
    ) -> bool:
        """Check if (u, delta) satisfies all constraints within tolerance.

        Every test is written so that a NaN anywhere (in u, delta or a constraint
        built from a NaN state) fails it, since NaN compares false both ways.
        """
        if not np.all(np.isfinite(u)) or not np.isfinite(delta):
            return False
        if not np.linalg.norm(u) <= u_max + 1e-5:
            return False
        if delta < -1e-5:
            return False

        for c in constraints:
            a = np.asarray(c.a, dtype=np.float64)
            lhs = float(np.dot(a, u))
            if not c.is_hard:
                lhs -= delta
            if not lhs <= c.b + 1e-5:
                return False
        return True

    @staticmethod
    def _required_slack(u: np.ndarray, constraints: list[LinearConstraint]) -> float:
        """Smallest delta >= 0 that satisfies every soft constraint at u."""
        slack = 0.0
        for c in constraints:
            if not c.is_hard:
                slack = max(slack, float(np.dot(c.a, u) - c.b))
        return slack

    def _solve_scipy(
        self,
        u_nom: np.ndarray,
        constraints: list[LinearConstraint],
        u_max: float,
        dim: int,
    ) -> tuple[np.ndarray, float, QPStatus]:
        """Solve using SLSQP via SciPy."""
        # Decision variable: z = [u_0, ..., u_{dim-1}, w] with delta = w * scale.
        #
        # The slack a far goal needs grows with the squared distance (the CLF bound
        # is -gamma * ||p - p_target||^2), so delta can be thousands of times larger
        # than u. Left unscaled, SLSQP stalls on that ill conditioning and reports a
        # line search failure, and the agent is stopped by the emergency fallback.
        # Scale the slack and the objective so every variable is order one.
        x0 = np.zeros(dim + 1, dtype=np.float64)
        x0[:dim] = np.clip(u_nom, -u_max, u_max)
        norm_u = np.linalg.norm(x0[:dim])
        if norm_u > u_max and norm_u > 1e-9:
            x0[:dim] = (x0[:dim] / norm_u) * u_max
        delta0 = self._required_slack(x0[:dim], constraints)
        scale = max(1.0, delta0)
        x0[dim] = delta0 / scale
        f_scale = scale**2

        def objective(z: np.ndarray) -> float:
            u = z[:dim]
            delta = z[dim] * scale
            cost = 0.5 * np.sum((u - u_nom) ** 2) + 0.5 * self.slack_weight * (delta**2)
            return float(cost / f_scale)

        def grad_obj(z: np.ndarray) -> np.ndarray:
            g = np.zeros(dim + 1, dtype=np.float64)
            g[:dim] = z[:dim] - u_nom
            g[dim] = self.slack_weight * z[dim] * scale**2
            return g / f_scale

        scipy_constraints = []

        # L2 norm actuator saturation: u_max^2 - ||u||^2 >= 0
        def norm_ineq(z: np.ndarray) -> float:
            return float(u_max**2 - np.sum(z[:dim] ** 2))

        scipy_constraints.append({"type": "ineq", "fun": norm_ineq})

        # Linear barrier & CLF constraints: b - a^T u ( + delta if soft ) >= 0
        for c in constraints:
            a = np.asarray(c.a, dtype=np.float64)
            b = float(c.b)
            is_hard = c.is_hard

            def ineq_fn(z: np.ndarray, a_vec=a, b_val=b, hard=is_hard) -> float:
                u = z[:dim]
                lhs = np.dot(a_vec, u)
                if not hard:
                    lhs -= z[dim] * scale
                return float(b_val - lhs)

            scipy_constraints.append({"type": "ineq", "fun": ineq_fn})

        # Bounds: u in [-u_max, u_max], delta >= 0
        bounds = [(-u_max, u_max)] * dim + [(0.0, None)]

        try:
            res = minimize(
                objective,
                x0,
                method="SLSQP",
                jac=grad_obj,
                bounds=bounds,
                constraints=scipy_constraints,
                options={"maxiter": self.max_iter, "ftol": self.tol, "disp": False},
            )

            # SLSQP often stops one line search short of its tolerance and reports
            # failure at a point that already satisfies every hard constraint. That
            # point is still a safe command and is far closer to the optimum than
            # what the fallback solver produces, so keep it. Pull it back onto the
            # actuator limit if it overshoots by rounding, and use the slack that
            # command actually needs.
            u_res = np.array(res.x[:dim], dtype=np.float64)
            norm_res = float(np.linalg.norm(u_res))
            if norm_res > u_max:
                u_res *= u_max / norm_res
            delta_res = self._required_slack(u_res, constraints)
            if res.success or self._is_feasible(u_res, delta_res, constraints, u_max):
                status = QPStatus.FEASIBLE_RELAXED if delta_res > 1e-4 else QPStatus.OPTIMAL
                return u_res, delta_res, status
            return self._solve_projected_gradient(u_nom, constraints, u_max, dim)
        except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError):
            return self._solve_projected_gradient(u_nom, constraints, u_max, dim)

    def _solve_projected_gradient(
        self,
        u_nom: np.ndarray,
        constraints: list[LinearConstraint],
        u_max: float,
        dim: int,
    ) -> tuple[np.ndarray, float, QPStatus]:
        """Pure-Python Hildreth dual coordinate descent solver for convex quadratic programming."""
        m = len(constraints)
        if m == 0:
            norm_u = float(np.linalg.norm(u_nom))
            if norm_u > u_max and norm_u > 1e-9:
                return (u_nom / norm_u) * u_max, 0.0, QPStatus.OPTIMAL
            return u_nom.copy(), 0.0, QPStatus.OPTIMAL

        lambdas = np.zeros(m, dtype=np.float64)
        u = u_nom.copy()
        delta = 0.0

        a_mats = [np.asarray(c.a, dtype=np.float64) for c in constraints]
        b_vals = [float(c.b) for c in constraints]
        s_vals = [0.0 if c.is_hard else 1.0 for c in constraints]

        denoms = np.zeros(m, dtype=np.float64)
        for i in range(m):
            a_sq = float(np.sum(a_mats[i] ** 2))
            denoms[i] = a_sq + (s_vals[i] / max(1e-4, self.slack_weight)) + 1e-9

        # Coordinate descent on the dual converges geometrically, at a rate set by
        # how nearly parallel the constraint normals are. An opposing hard/soft pair
        # (a CLF asking for exactly the motion a barrier forbids) is the slowest
        # case and needs several hundred sweeps before the slack reaches its
        # optimum, far more than the SLSQP iteration budget. Sweep until the step is
        # below tol, with a hard cap so a pathological problem still returns.
        max_sweeps = max(600, self.max_iter * 4)
        # Over-relaxation on the dual step. Plain coordinate descent crawls when two
        # normals nearly oppose each other, which is exactly the CLF-against-barrier
        # case; 1.8 converges on it in tens of sweeps instead of hundreds while
        # staying inside the range where Gauss-Seidel is stable.
        omega = self.relaxation
        for _ in range(max_sweeps):
            max_d_lambda = 0.0
            for i in range(m):
                viol = float(np.dot(a_mats[i], u) - s_vals[i] * delta - b_vals[i])
                d_lam = omega * viol / denoms[i]
                new_lam = max(0.0, float(lambdas[i] + d_lam))
                actual_d_lam = new_lam - lambdas[i]
                if abs(actual_d_lam) > 1e-9:
                    u -= actual_d_lam * a_mats[i]
                    delta += (s_vals[i] / self.slack_weight) * actual_d_lam
                    lambdas[i] = new_lam
                    max_d_lambda = max(max_d_lambda, abs(actual_d_lam))

            if max_d_lambda < self.tol:
                break

        # Apply actuator saturation
        norm_u = float(np.linalg.norm(u))
        if norm_u > u_max and norm_u > 1e-9:
            u = (u / norm_u) * u_max

        delta = max(0.0, float(delta))

        # Check feasibility
        if self._is_feasible(u, delta, constraints, u_max):
            status = QPStatus.FEASIBLE_RELAXED if delta > 1e-4 else QPStatus.OPTIMAL
            return u, delta, status

        return u, delta, QPStatus.INFEASIBLE

    def _solve_emergency_fallback(
        self,
        u_nom: np.ndarray,
        constraints: list[LinearConstraint],
        u_max: float,
        dim: int,
    ) -> tuple[np.ndarray, float, QPStatus]:
        """Emergency braking & minimum norm solver preserving hard barrier safety.

        Returns INFEASIBLE when no command inside the actuator limit satisfies every
        hard barrier (for example two neighbours pinching the agent from opposite
        sides, or a neighbour at the same position), so callers can tell a safe
        stop from a command that still violates a barrier.
        """
        # Only keep hard barriers
        hard_constraints = [c for c in constraints if c.is_hard]

        # Try zero control (full stop)
        u = np.zeros(dim, dtype=np.float64)
        if not self._is_feasible(u, 0.0, hard_constraints, u_max):
            # Gradient projection strictly against hard barrier normals
            for _ in range(50):
                pushed = False
                for c in hard_constraints:
                    a = np.asarray(c.a, dtype=np.float64)
                    viol = float(np.dot(a, u) - c.b)
                    if viol > 0.0:
                        a_norm_sq = float(np.sum(a**2)) + 1e-9
                        u -= (viol / a_norm_sq) * a
                        pushed = True
                norm_u = np.linalg.norm(u)
                if norm_u > u_max and norm_u > 1e-9:
                    u = (u / norm_u) * u_max
                if not pushed:
                    break

        # Report the slack the soft CLF constraints actually need at the returned
        # command instead of claiming the reference was tracked.
        slack = 0.0
        for c in constraints:
            if c.is_hard:
                continue
            a = np.asarray(c.a, dtype=np.float64)
            slack = max(slack, float(np.dot(a, u) - c.b))
        slack = max(0.0, slack)

        if not self._is_feasible(u, 0.0, hard_constraints, u_max):
            return u, slack, QPStatus.INFEASIBLE
        return u, slack, QPStatus.FEASIBLE_RELAXED
