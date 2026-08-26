# Changelog

All notable changes to the Sovereign optimization solver will be documented in this file.

## [1.0.0] — 2026-08-26

First stable release of the Sovereign mathematical optimization solver.

### Core Algorithms
- **Two-Phase Revised Simplex**: Phase I with artificial variables for infeasible bases; Phase II with bounded variables, Dantzig/Bland/SteepestEdge pricing
- **Interior Point Method**: Mehrotra predictor-corrector with Cholesky-based KKT, fraction-to-boundary steps
- **Branch-and-Cut**: Gomory, MIR, knapsack cover cutting planes with cut pool management
- **Dual Simplex**: Warm-start capable dual ratio test for MIP node re-solves
- **Convex QP**: IPM with Cholesky factorization for Hessian matrix

### MIP Features
- **Parallel B&B**: Rayon work-stealing with atomic upper bound tracking
- **Heuristics**: Simple rounding, feasibility pump, RINS, RLBFS
- **Callback API**: IncumbentFound, NodeExplored, CutsGenerated, SolveComplete events
- **Cut Generation**: Gomory fractional, MIR, knapsack cover with effectiveness-based pruning

### Numerical Stability
- **Threshold Pivoting**: Configurable τ (default 0.1) for stability vs. fill-in tradeoff
- **Iterative Refinement**: Post-factorization residual correction
- **Infinity-Norm Scaling**: Row/column normalization for ill-conditioned problems
- **Sparse LU + AMD**: Left-looking elimination with approximate minimum degree ordering
- **Forest-Tomlin**: Eta vector basis updates (implemented, tested, ready for simplex integration)

### Presolve
- Fixed variable detection and elimination
- Row/column singleton elimination with implied bound computation
- Redundant constraint detection via row activity analysis
- Bound tightening and coefficient strengthening for integer variables
- Postsolve reconstruction

### I/O
- **MPS Parser**: Fixed-format MPS with all bound types (UP, LO, FX, FR, MI, PL, BV, UI, LI)
- **LP Parser**: Full Gurobi/CPLEX .lp format with minimize/maximize, bounds, binaries, generals

### Sensitivity Analysis
- Shadow prices (dual values) for all constraints
- Objective coefficient ranging
- RHS ranging
- Basis stability assessment with condition number estimation

### NLP/MINLP
- **SQP**: Sequential Quadratic Programming for continuous NLP
- **Branch-and-Define**: MINLP architecture with B&B tree
- **Automatic Differentiation**: Forward-mode AD with dual numbers

### GPU Acceleration
- CUDA kernel source code for sparse SpMV, triangular solve, Cholesky
- CPU fallback for systems without GPU
- Device detection and management

### Web Dashboard (16 API endpoints)
- **Backend**: Actix-web with CORS, logging, JSON APIs
- **Frontend**: Single-page app with 10 pages, dark/light mode
- **Pages**: Dashboard, Solver, Model Builder, Compare, Library, History, Upload, Demos, Algorithms, About
- **APIs**: solve, compare, upload, history, library, demos, health, stats, model stats

### CLI
- `sovereign solve` — Solve MPS/LP files with method selection
- `sovereign validate` — Validate problem files
- `sovereign stats` — Display problem statistics
- `sovereign benchmark` — Run benchmark suite (small/medium/large)
- `sovereign dashboard` — Launch web dashboard

### Testing
- 203 tests across all crates (0 failures, 0 ignored, 0 warnings)
- Unit tests for all algorithms
- Integration tests for solve pipeline
- End-to-end tests covering every component
- Edge case coverage: infeasible, unbounded, degenerate, ill-conditioned

### Documentation
- README.md with full feature list and usage examples
- docs/STATUS.md with detailed test results
- docs/ALGORITHMS.md with 17 algorithm sections
- docs/ARCHITECTURE.md with design decisions and data flow
- docs/BENCHMARKS.md with methodology and results
- docs/CHANGELOG.md with version history
