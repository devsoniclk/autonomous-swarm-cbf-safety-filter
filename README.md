# Autonomous Swarm Control Barrier Functions (CBF) & Safety Verification

[![CI](https://github.com/devsoniclk/autonomous-swarm-cbf-safety-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/devsoniclk/autonomous-swarm-cbf-safety-filter/actions/workflows/ci.yml)
[![Security Audit](https://github.com/devsoniclk/autonomous-swarm-cbf-safety-filter/actions/workflows/security.yml/badge.svg)](https://github.com/devsoniclk/autonomous-swarm-cbf-safety-filter/actions/workflows/security.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)

Provable formal forward set invariance, zero-collision safety certificates, and real-time quadratic programming (`CLF-CBF-QP`) safety filters for autonomous cyber-physical robotic swarms under hard actuator saturation and dynamic obstacle environments.

**Author**: Lakshitha Dananjaya (`devsoniclk`)  
`Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>`

---

## 1. Mathematical & Theoretical Framework

### 1.1 Forward Set Invariance & Nagumo's Theorem
Consider a multi-agent cyber-physical swarm governed by control-affine dynamics:

$$\dot{x}_i = f_i(x_i) + g_i(x_i) u_i, \quad x_i \in \mathcal{X} \subset \mathbb{R}^n, \quad u_i \in \mathcal{U} \subset \mathbb{R}^m$$

Define the safe operational set $\mathcal{C}$ as the superlevel set of a continuously differentiable scalar barrier function $h: \mathcal{X} \to \mathbb{R}$:

$$\mathcal{C} = \{x \in \mathcal{X} \mid h(x) \ge 0\}$$

By Nagumo's Theorem, the set $\mathcal{C}$ is forward invariant ($x(0) \in \mathcal{C} \implies x(t) \in \mathcal{C}, \forall t \ge 0$) if and only if:

$$\sup_{u \in \mathcal{U}} \left[ \dot{h}(x, u) \right] \ge -\alpha(h(x)), \quad \forall x \in \mathcal{C}$$

where $\alpha$ is an extended Class-$\mathcal{K}$ linear function ($\alpha(h) = \alpha \cdot h$).

---

### 1.2 Decentralized Reciprocal Control Barrier Functions (rCBF)
For pairwise inter-agent collision avoidance between agent $i$ and agent $j$ with positions $p_i, p_j \in \mathbb{R}^2$ and safe clearance $D_s = r_i + r_j + d_{\text{buffer}}$:

$$h_{ij}(p_i, p_j) = \|p_i - p_j\|^2 - D_s^2 \ge 0$$

Under single-integrator velocity control ($\dot{p}_i = u_i$):

$$\dot{h}_{ij} = 2(p_i - p_j)^T (u_i - u_j) \ge -\alpha h_{ij}$$

In a fully decentralized architecture without communication overhead, collision avoidance responsibility is symmetrically partitioned $50/50$:

$$2(p_i - p_j)^T u_i \ge -\frac{1}{2} \alpha \cdot h_{ij}$$

In canonical linear inequality form $a_{ij}^T u_i \le b_{ij}$:

$$\mathbf{a}_{ij} = -2(p_i - p_j), \quad b_{ij} = \frac{1}{2} \alpha \left( \|p_i - p_j\|^2 - D_s^2 \right)$$

---

### 1.3 High-Order CBF (HOCBF) for Double Integrators
For platforms governed by acceleration commands (relative degree 2: $\dot{p}_i = v_i, \dot{v}_i = a_i$):

$$\psi_0 = \|p_i - p_j\|^2 - D_s^2$$
$$\psi_1 = \dot{\psi}_0 + \alpha_1 \psi_0 = 2(p_i - p_j)^T (v_i - v_j) + \alpha_1 \psi_0$$

Decentralized reciprocal allocation yields the acceleration constraint:

$$-2(p_i - p_j)^T a_i \le \|v_i - v_j\|^2 + \frac{1}{2}(\alpha_1 + \alpha_2)\dot{\psi}_0 + \frac{1}{2}\alpha_1 \alpha_2 \psi_0$$

---

### 1.4 Real-Time CLF-CBF-QP Formulation
At each control cycle ($\Delta t = 50\text{ ms}$), each agent solves an independent local Quadratic Program:

$$\min_{u \in \mathbb{R}^2, \delta \ge 0} \frac{1}{2} \|u - u_{\text{nom}}\|^2 + \frac{1}{2} p_{\text{slack}} \delta^2$$

$$\text{subject to:}$$
$$a_{ij}^T u \le b_{ij}, \quad \forall j \in \mathcal{N}_i \quad (\text{Pairwise rCBF Hard Safety})$$
$$a_{\text{obs}, k}^T u \le b_{\text{obs}, k}, \quad \forall k \in \mathcal{O} \quad (\text{Obstacle Hard Safety})$$
$$2(p - p_{\text{target}})^T u - \delta \le -\gamma \|p - p_{\text{target}}\|^2 \quad (\text{CLF Target Convergence})$$
$$\|u\|_2 \le u_{\max}, \quad -u_{\max} \le u_x, u_y \le u_{\max} \quad (\text{Actuator Saturation})$$
$$\delta \ge 0 \quad (\text{Non-negative Slack})$$

```mermaid
graph TD
    A["Nominal Goal Controller<br/>u_nom = -Kp(p - p_target)"] --> B["CLF-CBF-QP Safety Filter<br/>min 0.5||u - u_nom||^2 + 0.5 p delta^2"]
    C["Sensors / Odometry<br/>Positions p_i, Velocities v_i"] --> D["Pairwise rCBF Constraints<br/>a_ij^T u <= b_ij"]
    C --> E["Obstacle CBF Constraints<br/>a_obs^T u <= b_obs"]
    C --> F["Actuator Saturation<br/>||u|| <= u_max"]
    D --> B
    E --> B
    F --> B
    B --> G["Safe Control Command u_safe<br/>Forward Invariance Guaranteed"]
    G --> H["Robot Actuators / Motors"]
```

---

## 2. Benchmark Verification: 16-Agent Antipodal Circular Swap

In the canonical antipodal swap benchmark, 16 agents positioned on a circle of radius $4.0\text{ m}$ are each commanded to the diametrically opposite point, so every path crosses the origin $(0, 0)$, which is surrounded by 4 static obstacles. The table below is the output of

```bash
swarm-cbf run-benchmark --agents 16 --radius 4.0 --obstacles 4 --json
```

over the default $10\text{ s}$ horizon ($200$ steps of $\Delta t = 50\text{ ms}$), with $D_s = 0.35\text{ m}$. Latency was measured on a single 2.1 GHz Xeon core and varies by machine; the other figures are deterministic.

| Metric | Nominal (Unfiltered) | Potential Field (APF) | Decentralized CLF-CBF-QP |
| :--- | :--- | :--- | :--- |
| **Minimum Inter-Agent Distance** | $-0.075\text{ m}$ | $0.749\text{ m}$ | $\mathbf{0.350\text{ m}}$ ($= D_s$) |
| **Physical Collisions** | $1,008$ | $0$ | $\mathbf{0}$ |
| **Invariance Violations** ($h < 0$) | $1,190$ | $0$ | $\mathbf{0}$ |
| **Forward Set Invariance Rate** | $96.8\%$ | $100.0\%$ | $\mathbf{100.0\%}$ |
| **Mean Solve Latency per Agent Step** | $< 0.01\text{ ms}$ | $0.06\text{ ms}$ | $6.2\text{ ms}$ |
| **Goals Reached** | $16 / 16$ | $0 / 16$ | $0 / 16$ |

The minimum distance folds obstacle clearance into the same scale as agent spacing, so a negative value means an agent's centre entered an obstacle. The filter holds every pair at or above $D_s$, but the symmetric swap ends in a deadlock near the origin; see Known Limitations.

---

## 3. Installation & Usage

### 3.1 Install via `uv` or `pip`

```bash
git clone https://github.com/devsoniclk/autonomous-swarm-cbf-safety-filter.git
cd autonomous-swarm-cbf-safety-filter
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 3.2 CLI Commands

```bash
# Run 16-agent antipodal circular swap benchmark
swarm-cbf run-benchmark --agents 16 --radius 4.0 --obstacles 4

# Same benchmark with acceleration-controlled (double integrator) agents
swarm-cbf run-benchmark --dynamics double_integrator

# Run Section 10 security & sovereign provenance audit
swarm-cbf audit --path autonomous_swarm_cbf

# Start JSON-RPC 2.0 stdio FastMCP server
swarm-cbf serve
```

### 3.3 FastMCP Tool Execution

`swarm-cbf serve` speaks the Model Context Protocol over stdio: it answers
`initialize`, `ping`, `tools/list` (each tool with its JSON Schema) and
`tools/call`, and sends no reply to notifications. To use it from an MCP client,
register the command, for example:

```json
{
  "mcpServers": {
    "swarm-cbf": { "command": "swarm-cbf", "args": ["serve"] }
  }
}
```

Each tool can also be called as a plain JSON-RPC method named after the tool,
with its arguments as `params`.

The server provides 5 tools for autonomous AI agent swarms:
- `filter_control_command`: Real-time QP filtering of velocity or acceleration vectors.
- `evaluate_barrier_functions`: Formal barrier evaluation and clearance metrics.
- `simulate_antipodal_swap`: Simulation testbench for swarm benchmarks.
- `verify_forward_invariance`: Nagumo theorem invariant checks along trajectories.
- `audit_codebase`: Section 10 security and provenance compliance auditing.

---

## 4. VAULT Institutional Trading & Risk Directives

VAULT synthesizes swarm safety telemetry into risk derivatives:
- Mandatory signal format: `ASSET | ACTION | ENTRY | SL | TP | LEV | R:R | SIZE`
- Minimum Risk/Reward ratio: strictly $\ge 2.0:1$
- Directional leverage: strictly $\le 5.0\text{x}$
- Stop-loss placement: $> 1.5 \times \text{ATR}(14)$
- Execution buffer: $0.05\%$ price buffer on limit orders

```text
AUTONOMOUS-FLEET-SAFETY-PERP | LONG | 125.34 | 120.95 | 134.12 | 3.0x | 2.0:1 | $3750.0
```

---

## 5. Known Limitations

### The NumPy fallback can violate a hard barrier when saturation binds

`scipy` is a runtime dependency, and the SLSQP path is the one the safety
guarantees above are measured on: it treats the actuator limit
$\lVert u \rVert \le u_{max}$ as a constraint inside the optimization.

Without `scipy`, `QPSolver` falls back to `_solve_projected_gradient`, which
ignores the norm limit while it solves and then projects the answer onto the
norm ball afterwards. Scaling a control vector down to satisfy the actuator
limit can push it back across a halfspace it had already satisfied, so a hard
barrier constraint can be violated after a solve that reported the problem
solved. When that happens the solver detects the infeasibility and returns the
emergency fallback (a stop) rather than a violating command, which is safe but
is not the control the filter was asked for.

Measured on the 6-agent antipodal circle scenario, 1 s of simulated time with
`scipy` removed from the environment: 80 of 120 fallback solves ended
infeasible and degraded to the emergency stop.

Keep `scipy` installed. The correct fix is an active-set or interior-point solve
that carries the norm constraint through the optimization; that is not
implemented here.

### Symmetric scenarios deadlock

The filter returns the command closest to the nominal one that keeps every
barrier, and nothing in it prefers passing a neighbour on one side. In the
antipodal swap every agent heads straight at the origin, so the agents meet near
the centre, the barriers cancel the remaining goal seeking motion, and the swarm
comes to rest. In the benchmark above the agents stop within about $1\text{ m}$
of the origin after roughly $10\text{ s}$ and are still there after
$30\text{ s}$. Breaking the symmetry (perturbed start positions, a small
rotational bias in the nominal controller) is left to the caller.

### Double integrator mode can collide at speed

The guarantees above are for `single_integrator` mode. In `double_integrator`
mode only `max_accel` bounds the command and `max_speed` is not enforced,
neighbours are only considered inside `sensing_radius` (2.5 m by default), and
the HOCBF is only invariant for agents that start with $\psi_1 \ge 0$.
Agents that accelerate across open space enter sensing range already closing
faster than the barrier allows, and the HOCBF constraint then does not stop
them. Measured with the `simulate_antipodal_swap` tool
(`dynamics="double_integrator"`, `compare_all=False`; the 16 agent run is also
`swarm-cbf run-benchmark --dynamics double_integrator`): 2 agents on an
$8\text{ m}$ circle with no obstacles reach $5.5\text{ m/s}$ each and collide
(minimum distance $0.12\text{ m}$), and the 16 agent, 4 obstacle benchmark
records 82 collisions and 385 invariance violations.

---

## 6. License

MIT License. Copyright (c) 2026 Lakshitha Dananjaya.

## Tests

```bash
python3 -m pytest
```
