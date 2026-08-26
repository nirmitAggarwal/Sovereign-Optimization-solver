# Sovereign — Architecture & Design Decisions

## Overview

Sovereign is designed as a modular workspace of Rust crates, each responsible for a specific layer of the optimization stack. The architecture follows the principle of **separation of concerns** with **trait-based abstraction** for extensibility.

## Design Principles

1. **From Scratch**: Every algorithm is implemented from mathematical first principles — no wrapping existing solver libraries
2. **Minimal Dependencies**: Only `num-traits`, `rayon`, `clap`, `log`, `actix-web` — everything else is built in
3. **Modularity**: Each crate is independent; swap algorithms without touching the rest
4. **Numerical Robustness**: Threshold pivoting, iterative refinement, infinity-norm scaling
5. **Memory Safety**: Rust's ownership model prevents segfaults in critical optimization code

## Crate Dependency Graph

```
sovereign-core          (model, status, validation, sensitivity)
    ↓
sovereign-sparse        (CSC, CSR, Triplet matrix formats)
    ↓
sovereign-linalg        (dense LU, sparse LU, Cholesky, scaling, refinement, Forest-Tomlin)
    ↓
sovereign-simplex       (Phase I/II, dual simplex, pricing, warm start)
sovereign-ipm           (interior point method)
sovereign-milp          (branch-and-cut, parallel B&B, cuts, heuristics, callbacks)
sovereign-qp            (quadratic programming via IPM)
sovereign-nlp           (NLP/MINLP: SQP, branch-and-define, auto-diff)
sovereign-gpu           (CUDA kernels + CPU fallback)
    ↓
sovereign-presolve      (model reduction, postsolve)
sovereign-io            (MPS and LP format parsers)
    ↓
sovereign-cli           (command-line interface + benchmark suite)
sovereign-dashboard     (web dashboard with full API)
```

## Data Flow

```
MPS/LP File or JSON Input
    ↓
[IO Parser / Dashboard API] → Model (variables, constraints, objective)
    ↓
[Presolve] → Reduced Model
    ↓
[Solver Selection]
    ├── Simplex (small-medium LP)
    ├── IPM (large-scale LP/QP)
    ├── B&B + Cuts (MILP)
    │   └── Parallel B&B (optional, rayon)
    ├── QP Solver (quadratic objectives)
    └── NLP/MINLP (nonlinear)
    ↓
Solution (x*, objective, duals, statistics)
    ↓
[Solution Validation]
    ↓
[Sensitivity Analysis] (optional)
    ↓
[Dashboard Display / CLI Output]
```

## Key Design Decisions

### 1. CSC as Primary Matrix Format

CSC (Compressed Sparse Column) is the primary format because:
- Column-wise access aligns with revised simplex pricing
- Column slicing is O(nnz per column)
- Most LP solvers use CSC internally

CSR is available for row operations (constraint evaluation).

### 2. Two-Phase Simplex with Artificial Variables

Phase I uses artificial variables for ALL rows when the initial basis is infeasible due to variable bounds. This is more robust than the common approach of only adding artificials for >= and = constraints.

Key implementation detail: basic variables in Phase I are NOT bound-enforced in the ratio test — they take whatever value the basis equations determine.

### 3. Dual Simplex for Warm Starts

Dual simplex maintains dual feasibility while resolving primal infeasibilities. This is essential for:
- MIP node LP re-solves (basis from parent is often dual feasible)
- Adding cutting planes (new rows don't affect dual feasibility)

### 4. Warm Start API

The warm start implementation validates:
- Basis size matches constraint count
- All column indices are in range
- No duplicate basis columns
- LU factorization is non-singular

If validation fails, the solver falls back to the Phase I basis.

### 5. Mehrotra's Predictor-Corrector for IPM

Mehrotra's method is the industry standard because it achieves superlinear convergence with only one extra linear system solve per iteration (the corrector step).

### 6. Rayon for Parallel B&B

Rayon provides work-stealing parallelism with minimal code changes. The parallel B&B uses:
- Atomic upper bound tracking for thread safety
- Batch processing of nodes (64 per batch) for load balancing
- Best-first node selection for optimal pruning

### 7. Callback Architecture

The callback system uses `Arc<dyn Fn>` for thread-safe, zero-overhead callbacks when not in use. Events include:
- `IncumbentFound`: New integer feasible solution discovered
- `NodeExplored`: Node processed (for logging/monitoring)
- `CutsGenerated`: New cuts added to the LP
- `SolveComplete`: Solve terminated

### 8. MPS Parser with Full Bound Support

The MPS parser supports all standard bound types:
- UP, LO, FX, FR, MI, PL, BV (standard)
- UI, LI (integer bounds — sets variable kind to Integer)
- Graceful handling of unknown bound types

### 9. Web Dashboard Architecture

The dashboard uses actix-web with:
- 16 REST API endpoints
- JSON-based problem definition
- In-memory solve history (last 500 entries)
- In-memory problem library
- CORS enabled for development
- Static file serving for frontend

### 10. Benchmark Suite

The benchmark module provides reproducible random problem generation:
- Linear Congruential Generator (LCG) with SplitMix64 for reproducibility
- Configurable dimensions, density, and seed
- Multiple problem types: random LP, knapsack, assignment
- Automated timing and summary statistics

## Performance Considerations

### Memory Layout
- Dense matrices: Column-major (LAPACK convention, aligns with CSC column access)
- Sparse matrices: CSC for column operations, CSR for row operations
- Objective coefficients: Vec<f64> for cache-friendly access

### Numerical Stability
- Threshold pivoting: τ = 0.1 (balances stability vs. fill-in)
- Iterative refinement: 3-5 iterations typically sufficient
- Infinity-norm scaling: 5-10 iterations for convergence

### Parallel Efficiency
- Best-first B&B: Good load balancing with work stealing
- Batch processing: 64 nodes per batch for amortized overhead
- Atomic operations: Lock-free upper bound updates

## Testing Strategy

1. **Unit tests**: Per-crate tests for individual algorithms (76 tests)
2. **Integration tests**: End-to-end solve tests for common problem types (33 tests)
3. **Comprehensive tests**: Cross-crate tests covering all P1-P4 features (23 tests)
4. **End-to-end tests**: Exhaustive tests covering every component (69 tests)
5. **Edge cases**: Infeasible, unbounded, ill-conditioned, degenerate problems

### Test Coverage Summary

| Category | Tests | Coverage |
|----------|-------|----------|
| Core (Model, Variables) | 5 | Model creation, validation, variable types, nonzeros |
| Simplex (Phase I/II) | 10 | 2-var LP, GE constraints, equality, maximize, infeasible, 3-var, upper bounds, dual values, warm start |
| IPM | 4 | Basic LP, GE constraints, equality, maximize |
| MILP | 7 | Knapsack, production, binary, continuous fallback, callback, parallel B&B |
| QP | 1 | Convex QP with equality constraint |
| Presolve | 7 | Fixed vars, redundancy, infeasibility, postsolve |
| I/O (MPS/LP) | 8 | MPS parse+solve, LP parse+solve, binary vars, integer vars |
| Linalg | 5 | Dense LU, transpose solve, iterative refinement, scaling, sparse LU |
| Forest-Tomlin | 4 | Eta creation, solve, transpose, manager |
| Sensitivity | 2 | Shadow prices, display |
| Validation | 4 | Optimal solution, violations, objective, display |
| Cuts | 5 | Gomory, MIR, knapsack cover, cut separates, cut pool |
| Heuristics | 4 | Rounding, feasibility pump, RINS, RLBFS |
| NLP | 3 | Config, SQP, autodiff |
| Benchmark | 4 | Random LP, knapsack, assignment, suite |

## Future Extensions

- **Wire Forest-Tomlin into simplex**: Avoid full LU refactorization each pivot
- **Sparse KKT for IPM**: Replace dense Cholesky with sparse LDL for large problems
- **GPU acceleration**: CUDA/OpenCL sparse triangular solve for large-scale IPM
- **Multi-threaded simplex**: Parallel pricing and steepest edge updates
- **Advanced presolve**: Dual reduction, implication reasoning
- **Callback API v2**: Lazy constraints, user cuts, custom branching
- **Persistent storage**: Save library and history to JSON files
- **WebSocket support**: Real-time solve progress streaming
