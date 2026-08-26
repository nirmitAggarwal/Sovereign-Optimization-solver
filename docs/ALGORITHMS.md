# Sovereign — Algorithm Documentation

> Detailed description of all optimization algorithms implemented in Sovereign.

## Table of Contents

1. [Two-Phase Revised Simplex Method](#two-phase-revised-simplex-method)
2. [Dual Simplex Method](#dual-simplex-method)
3. [Interior Point Method (Mehrotra)](#interior-point-method-mehrotra)
4. [Branch-and-Cut for MILP](#branch-and-cut-for-milp)
5. [Cutting Planes](#cutting-planes)
6. [Primal Heuristics](#primal-heuristics)
7. [Convex QP via IPM](#convex-qp-via-ipm)
8. [Presolve Techniques](#presolve-techniques)
9. [Numerical Stability Techniques](#numerical-stability-techniques)
10. [Sparse Linear Algebra](#sparse-linear-algebra)
11. [Forest-Tomlin Basis Updates](#forest-tomlin-basis-updates)
12. [Warm Start Strategy](#warm-start-strategy)
13. [Callback Architecture](#callback-architecture)
14. [Sensitivity Analysis](#sensitivity-analysis)
15. [NLP/MINLP via SQP](#nlpminlp-via-sqp)
16. [Automatic Differentiation](#automatic-differentiation)
17. [Benchmark Problem Generation](#benchmark-problem-generation)

---

## Two-Phase Revised Simplex Method

The simplex method walks along vertices of the feasible polyhedron to find the optimal solution. The **revised simplex** method maintains only the basis inverse (via LU factorization) rather than the full tableau.

### Standard Form

```
minimize    c^T x
subject to  A x = b,  l ≤ x ≤ u
```

### Phase I: Finding a Feasible Basis

Phase I converts the problem into a standard equality form and finds an initial basic feasible solution (BFS).

**Step 1: Standard Form Conversion**

For each constraint:
- `≤` constraint: add slack variable `s ≥ 0`
- `≥` constraint: add surplus variable `s ≤ 0` and artificial variable `a ≥ 0`
- `=` constraint: add artificial variable `a ≥ 0`

**Step 2: Handling Infeasible Starting Bases**

When variable bounds make the initial slack solution infeasible (negative slacks), artificial variables are added for ALL affected rows. This ensures Phase I always has a valid starting basis.

**Step 3: Minimize Artificial Variables**

Phase I solves:
```
minimize    Σ a_i
subject to  A x + s + I a = b,  x ≥ l,  s ≥ 0,  a ≥ 0
```

The simplex method drives artificial variables out of the basis. If the minimum is 0, the problem is feasible.

**Step 4: Artificial Variable Elimination**

After Phase I, any remaining artificial variables are pivoted out of the basis using non-artificial columns.

### Phase II: Optimality

Phase II solves the original objective on the feasible basis obtained from Phase I.

**Core Loop:**

1. **Primal Step:** Compute `x_B = B^{-1} (b - N x_N)`
2. **Dual Step:** Compute `y = c_B^T B^{-1}`
3. **Reduced Costs:** `c̄_j = c_j - y^T a_j`
4. **Pricing:** Select entering variable with most negative reduced cost
5. **Direction:** Compute simplex direction `d = B^{-1} a_q`
6. **Ratio Test:** Find maximum step before a bound is violated
7. **Pivot:** Update basis, refactorize LU

### Pricing Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **Dantzig** | Largest magnitude reduced cost | Default, fast for well-conditioned problems |
| **Steepest Edge** | Reduced cost squared / direction norm² | Better iteration counts, more work per iteration |
| **Bland** | Smallest index with violating reduced cost | Anti-cycling guarantee |

### Bounded Variables

Variables with upper bounds are handled explicitly:
- Nonbasic variables can be at lower OR upper bound
- Entering variable moves UP from lower bound or DOWN from upper bound
- The ratio test considers both basic variable bounds and entering variable bounds
- **Bound flips:** When a nonbasic variable reaches its opposite bound without changing the basis, it "flips" to the other bound

---

## Dual Simplex Method

The dual simplex maintains **dual feasibility** (reduced costs satisfy optimality) while iteratively resolving **primal infeasibilities** (basic variables outside their bounds).

### When to Use

- **Warm-starting** after adding cutting planes
- **MIP node LP** re-solves where the basis from the parent is dual feasible
- Problems where the initial basis is dual feasible but primal infeasible

### Algorithm

1. **Find leaving variable:** Basic variable with largest bound violation
2. **Compute dual row:** `v = e_p^T B^{-1}`
3. **Dual ratio test:** Find entering variable that minimizes the ratio of reduced cost to direction element
4. **Pivot:** Swap leaving and entering variables, refactorize

---

## Interior Point Method (Mehrotra)

The primal-dual path-following method with **Mehrotra's predictor-corrector** is the industry-standard IPM algorithm.

### KKT Conditions

For the standard form `min c^T x, s.t. A x = b, x ≥ 0`:

```
A x = b              (primal feasibility)
A^T y + s = c        (dual feasibility)
X S e = μ e          (complementarity)
```

where `X = diag(x)`, `S = diag(s)`, and `μ > 0` is the centering parameter.

### Mehrotra's Predictor-Corrector

**Step 1: Predictor (Affine Direction)**

Solve the KKT system with `μ = 0` to get affine directions `(dx_aff, dy_aff, ds_aff)`.

**Step 2: Compute Centering Parameter**

```
σ = (μ_aff / μ)^α
```

where `μ_aff` is the complementarity gap after the affine step and `α` is the centering power (typically 3).

**Step 3: Corrector Step**

Solve the KKT system with the modified right-hand side that includes both the centering term `σμ` and the affine correction `dx_aff * ds_aff`.

**Step 4: Step Length**

```
α_p = min(1, τ * min_{i: dx_i < 0} (-x_i / dx_i))
α_d = min(1, τ * min_{i: ds_i < 0} (-s_i / ds_i))
```

where `τ = 0.9995` is the fraction-to-boundary parameter.

### Schur Complement System

The IPM reduces the KKT system to a Schur complement:

```
M = A Θ^{-1} A^T
```

where `Θ_j = x_j / s_j`. This symmetric positive definite system is solved via **Cholesky factorization**.

---

## Branch-and-Cut for MILP

The Branch-and-Cut (B&C) algorithm combines Branch-and-Bound with Cutting Planes for solving Mixed-Integer Linear Programs.

### Branch-and-Bound Framework

```
                    Root LP relaxation
                   /                   \
              Node A                   Node B
             /      \                 /      \
           A1       A2              B1       B2
           ↑                        ↑
         Thread 1                 Thread 2
```

1. **Root Solve:** Solve LP relaxation, generate cuts
2. **Node Selection:** Best-first (lowest LP objective for minimization)
3. **Branching:** Select most fractional integer variable
4. **Bounding:** Prune nodes where LP objective ≥ incumbent
5. **Pruning:** Infeasible nodes, integrality satisfied, bound exceeded

### Parallel B&B

When `parallel: true` is set in `MilpConfig`, the B&B tree is explored using rayon work-stealing:

- **Atomic upper bound**: Thread-safe upper bound using `AtomicUsize` with `compare_exchange_weak`
- **Batch processing**: Nodes are collected in batches of 64 and processed in parallel
- **Best-first within batches**: Each batch is sorted by LP objective for optimal pruning
- **Early termination**: All threads check the global upper bound and stop flag

---

## Cutting Planes

Cutting planes tighten the LP relaxation without removing any integer-feasible solutions.

### Gomory Fractional Cuts

Generated from the simplex tableau when an integer variable has a fractional value:

```
Σ f_j x_j ≥ f_0
```

where `f_j` and `f_0` are fractional parts of the tableau coefficients and RHS.

### MIR (Mixed Integer Rounding) Cuts

Generalize Gomory cuts for mixed-integer rows with both integer and continuous variables. The cut coefficients are scaled by the fractional part of the RHS:

- Integer variables: standard Gomory coefficient `f_j`
- Continuous variables: scaled coefficient `f_j / f_0`

### Knapsack Cover Cuts

For knapsack constraints `Σ a_i x_i ≤ b` with binary variables:

1. Find a minimal cover: subset where `Σ a_i > b`
2. Generate cut: `Σ_{i ∈ cover} x_i ≤ |cover| - 1`

### Cut Pool Management

- Cuts are stored in a pool with effectiveness scores
- Maximum pool size with eviction of least effective cuts
- `cut_separates()` checks if a cut excludes the current solution

---

## Primal Heuristics

Heuristics find feasible integer solutions early in the B&B tree to establish incumbents and improve pruning.

### Simple Rounding

Round all fractional integer variables to nearest integer, then check feasibility against all constraints and bounds.

### Feasibility Pump

Iteratively alternate between:
1. Round integer variables to nearest integer
2. Solve LP minimizing distance to rounded point (using a perturbation of the original objective)

Converges when the rounded point is feasible. Maximum iterations: configurable (default 10).

### RINS (Relaxation Induced Neighborhood Search)

1. Compare LP relaxation solution with incumbent
2. Fix variables where LP and incumbent agree (within tolerance)
3. Solve sub-MIP on remaining variables

### RLBFS (Relaxed Linear Best-First Search)

Sequential variable fixing heuristic:
1. Solve LP relaxation
2. Find most fractional integer variable
3. Fix it at its rounded value
4. Re-solve and repeat

Returns the first feasible solution found, or `None` if no solution is found within the variable limit.

---

## Convex QP via IPM

Convex Quadratic Programming extends the IPM to handle quadratic objectives:

```
minimize    ½ x^T Q x + c^T x
subject to  A x = b,  l ≤ x ≤ u
```

where Q is symmetric positive semi-definite.

### KKT Modification

The Hessian of the Lagrangian becomes:

```
H = Q + Θ^{-1}
```

instead of just `Θ^{-1}` for LP. The Cholesky factorization of `H` replaces the diagonal scaling used in LP.

The Schur complement system becomes:

```
M = A H^{-1} A^T
```

where `H^{-1}` is computed via Cholesky solve.

---

## Presolve Techniques

Presolve reduces problem dimension before solving, improving efficiency and numerical stability.

### Techniques Implemented

| Technique | Description | Impact |
|-----------|-------------|--------|
| **Fixed Variable** | Variables with lb = ub are substituted out | Reduces variables |
| **Row Singleton** | Constraints with one variable: implied bounds | Tightens bounds |
| **Redundant Constraint** | Constraints always satisfied by bounds | Reduces constraints |
| **Bound Tightening** | Row activity analysis narrows variable ranges | Tightens bounds |
| **Coefficient Strengthening** | Tightens coefficients for integer variables | Strengthens LP relaxation |

### Postsolve

After solving the reduced model, the postsolve procedure reconstructs the full solution for the original model by:
1. Mapping reduced solution values back to original indices
2. Setting fixed variable values
3. Reconstructing eliminated column singleton variables

---

## Numerical Stability Techniques

### Threshold Pivoting

Instead of exact partial pivoting (largest element), use the first element above a threshold:

```
|a_{ik}| ≥ τ · max_{j≥k} |a_{jk}|
```

where `τ ∈ (0, 1]` (default 0.1). This reduces growth factors while maintaining stability.

### Growth Factor Monitoring

Track the ratio of the largest element during elimination to the original matrix norm. If the growth factor exceeds a threshold, numerical instability is likely.

### Infinity-Norm Scaling

Normalize rows and columns of the constraint matrix to unit infinity norm:

```
A_scaled[i,j] = row_scale[i] · A[i,j] · col_scale[j]
```

Iterated until convergence (typically 5-10 iterations). Critical for ill-conditioned industrial problems.

### Iterative Refinement

After solving `A x = b` via LU:

1. Compute residual: `r = b - A x`
2. Solve correction: `A δx = r`
3. Update: `x ← x + δx`
4. Repeat until `||r||_∞ < ε`

Reduces the residual by orders of magnitude with minimal additional cost (one extra triangular solve per iteration).

### Cholesky Regularization

For the IPM normal equations, diagonal regularization (Tikhonov) ensures positive definiteness:

```
A + δI = L L^T
```

where `δ > 0` is a small regularization parameter (default 1e-12, fallback 1e-6).

---

## Sparse Linear Algebra

### CSC Matrix Format

The primary storage format for LP solver internals:

```
col_ptrs:     [0, 2, 3, 3, 4, 5, 6]
row_indices:  [0, 3, 1, 0, 2, 1]
values:       [1, 4, 2, 3, 5, 1]
```

Efficient column-wise operations (pricing, column slicing, dot products).

### AMD Ordering

Approximate Minimum Degree reordering minimizes fill-in during LU factorization:

```
Before:          After AMD + LU:
[1  0  1]       [1  0  1]
[0  1  1]  →    [0  1  1]
[1  1  1]       [0  0  1]  (less fill-in)
```

### Sparse LU with Threshold Pivoting

Left-looking Gaussian elimination on the CSC matrix with:
- AMD column permutation for fill reduction
- Row permutation from threshold partial pivoting
- Dense workspace for reliable pivot selection
- Forward/backward substitution via CSC column access

---

## Forest-Tomlin Basis Updates

Instead of full LU refactorization after each simplex pivot, the Forest-Tomlin method updates the basis factorization using sparse eta vectors (rank-1 updates).

### Eta Vector

After a pivot on row `p` with direction `d`, the eta vector is:

```
eta[i] = -d[i] / d[p]  for i ≠ p
eta[p] = 1.0 (implicit)
```

The eta matrix `E` is unit lower triangular with the eta entries below the diagonal.

### Forest-Tomlin Manager

Stores a sequence of eta vectors and provides efficient solve operations:

- `solve_with_etas(B_0^{-1}, b)`: Apply etas in reverse order, then base inverse
- `solve_transpose_with_etas(B_0^{-1}, c)`: Apply etas in forward order, then base inverse transpose
- `needs_refactor()`: Returns true when eta count exceeds `max_etas` (triggers refactorization)

### Usage

The module is implemented and tested but not yet wired into the main simplex loop. When integrated, it will avoid the O(m³) cost of full refactorization when the eta vector is sparse (which it typically is in practice).

---

## Warm Start Strategy

The warm start API allows reusing a basis from a previous solve to speed up re-solving after model changes.

### WarmStart Structure

```rust
pub struct WarmStart {
    pub basis: Vec<usize>,        // Column indices (length = m)
    pub variable_values: Vec<f64>, // Variable values (length = n)
}
```

### Validation

Before applying a warm start, the solver validates:

1. **Basis size**: Must match the number of constraints
2. **Column indices**: All must be valid (0..n)
3. **Distinct columns**: No duplicate basis columns
4. **Non-singularity**: LU factorization of the basis matrix must succeed

If any check fails, the solver falls back to the Phase I basis.

### API

```rust
// Extract warm start from a previous solution
let ws = SimplexSolver::extract_warm_start(&model, &solution);

// Solve with warm start
let sol = SimplexSolver::solve_with_warm_start(&model, config, &ws)?;
```

---

## Callback Architecture

The callback system allows user code to monitor and control the MILP solve process.

### CallbackEvent

```rust
pub enum CallbackEvent {
    IncumbentFound { objective: f64, solution: Vec<f64> },
    NodeExplored { node_count: usize, lower_bound: f64, upper_bound: f64 },
    CutsGenerated { num_cuts: usize },
    SolveComplete { status: SolutionStatus, objective: f64 },
}
```

### Usage

```rust
let callback = Arc::new(|event: &CallbackEvent| -> bool {
    match event {
        CallbackEvent::IncumbentFound { objective, .. } => {
            println!("New incumbent: {}", objective);
            true // continue solving
        }
        CallbackEvent::NodeExplored { node_count, .. } => {
            node_count % 100 == 0 // log every 100 nodes
        }
        _ => true,
    }
});

let sol = MilpSolver::with_callback(model, config, callback).solve()?;
```

Return `false` from the callback to abort the solve.

---

## Sensitivity Analysis

Sensitivity analysis provides information about how the optimal solution changes when problem parameters vary.

### Shadow Prices (Dual Values)

For each constraint, the shadow price indicates the rate of change in the objective per unit increase in the RHS:

```
∂z*/∂b_i = y_i
```

A constraint is "active" (binding) if its shadow price is non-zero.

### Objective Coefficient Ranging

For each variable, compute the range of objective coefficients where the current basis remains optimal:

```
c_j ∈ [c_j - δ_j, c_j + δ_j]
```

The range is estimated using the dual values and constraint coefficients.

### RHS Ranging

For each constraint, compute the range of RHS values where the current basis remains feasible:

```
b_i ∈ [b_i - Δ_i, b_i + Δ_i]
```

### Basis Stability

Estimates the condition number of the basis matrix from dual value magnitudes:

- **Good**: condition number < 1e3
- **Fair**: condition number < 1e6
- **Poor**: condition number ≥ 1e6

---

## NLP/MINLP via SQP

### Sequential Quadratic Programming (SQP)

SQP solves continuous NLP problems by iteratively solving quadratic subproblems:

```
minimize    ∇f(x_k)^T d + ½ d^T H_k d
subject to  g(x_k) + J_g(x_k) d = 0
            h(x_k) + J_h(x_k) d ≤ 0
```

where `H_k` is the Hessian of the Lagrangian and `J` is the Jacobian.

**Implementation:**
- Gradient computation via finite differences (or user-provided)
- Jacobian computation via finite differences
- Step direction: gradient descent with constraint projection
- Convergence check: gradient norm + constraint violation

### Branch-and-Define (MINLP)

For mixed-integer nonlinear programs, the branch-and-define architecture:

1. Solve continuous NLP relaxation at each node
2. Branch on fractional integer variables
3. Use outer approximations for nonlinear constraints
4. B&B tree with best-first node selection

---

## Automatic Differentiation

Forward-mode automatic differentiation using dual numbers:

```rust
struct Dual {
    real: f64,  // Function value
    dual: f64,  // Derivative value
}
```

### Operations

| Operation | Value | Derivative |
|-----------|-------|------------|
| `a + b` | `a.real + b.real` | `a.dual + b.dual` |
| `a * b` | `a.real * b.real` | `a.dual * b.real + a.real * b.dual` |
| `a^2` | `a.real²` | `2 * a.real * a.dual` |

### Example

```rust
let x = Dual::new(3.0, 1.0); // x = 3, dx/dx = 1
let y = x * x + Dual::new(2.0, 0.0) * x;
// y = 9 + 6 = 15
// dy/dx = 2*3 + 2 = 8
assert_eq!(y.real, 15.0);
assert_eq!(y.dual, 8.0);
```

---

## Benchmark Problem Generation

The benchmark module provides reproducible random problem generation for performance testing.

### Random LP Generator

Creates `min c^T x, A x ≤ b, x ≥ 0` with:
- Configurable dimensions (vars, constraints)
- Configurable density (fraction of non-zeros)
- Reproducible via seed (SplitMix64 LCG)

### Knapsack Generator

Creates binary knapsack problems with:
- Random weights (uniform [1, 20])
- Random values (uniform [1, 50])
- Configurable capacity ratio

### Assignment Generator

Creates n×n assignment problems with:
- Random costs (uniform [1, 100])
- n worker constraints (exactly one job each)
- n job constraints (exactly one worker each)

---

## References

1. **Bertsimas, D. & Tsitsiklis, J.N.** (1997). *Introduction to Linear Optimization.* Athena Scientific.
2. **Nocedal, J. & Wright, S.J.** (2006). *Numerical Optimization.* Springer.
3. **Lustig, I.J., Marsten, R.E., & Shanno, D.F.** (1994). "Interior Point Methods for Linear Programming." *ORCS 94-03.*
4. **Anderson, E. et al.** (1999). *LAPACK Users' Guide.* SIAM.
5. **Davis, T.A.** (2006). *Direct Methods for Sparse Linear Systems.* SIAM.
6. **Gomory, R.E.** (1958). "Outline of an Algorithm for Integer Solutions to Linear Programs." *Bulletin of the AMS.*
7. **Forest, J.J.H. & Tomlin, J.A.** (1972). "Updated Triangle Factors of the Basis Inverse." *Mathematical Programming.*
8. **Mehrotra, S.** (1992). "On the Implementation of a Primal-Dual Interior Point Method." *SIAM J. Optim.*
