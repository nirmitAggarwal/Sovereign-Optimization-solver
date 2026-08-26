# 🇮🇳 Sovereign — A Mathematical Optimization Solver Built from Scratch in Rust

> *A sovereign optimization engine for India's critical industries, built from mathematical first principles.*

---

## What Is This Project?

**Sovereign** is a mathematical optimization solver built entirely from scratch in Rust. It solves **Linear Programming (LP)**, **Mixed-Integer Linear Programming (MILP)**, **Quadratic Programming (QP)**, and **Nonlinear Programming (NLP)** problems.

Unlike wrapping existing solvers, every algorithm in Sovereign is implemented from mathematical first principles:
- Revised Simplex Method with Phase I/II
- Interior Point Method with Mehrotra predictor-corrector
- Branch-and-Cut with Gomory, MIR, and knapsack cover cuts
- Forest-Tomlin basis updates
- Parallel branch-and-bound with rayon work-stealing
- Sensitivity analysis and warm-start support
- Web dashboard with visual model builder

---

## Features

### P1 — Core Engine ✅

| Feature | Description |
|---------|-------------|
| **Two-Phase Simplex** | Phase I with artificials for infeasible bases, Phase II revised simplex with Dantzig/Bland/SteepestEdge pricing |
| **Sparse LU + AMD** | Left-looking sparse LU with approximate minimum degree ordering |
| **Numerical Stability** | Threshold pivoting, iterative refinement, infinity-norm scaling |
| **Dual Simplex** | For warm-starts and MIP node LP re-solves |
| **Interior Point Method** | Mehrotra predictor-corrector with Cholesky-based KKT |
| **Presolve** | Singleton elimination, bound tightening, dual reduction, coefficient strengthening |

### P2 — MIP & Performance ✅

| Feature | Description |
|---------|-------------|
| **Branch-and-Cut** | Gomory, MIR, knapsack cover cuts with cut pool management |
| **MIP Heuristics** | Rounding, feasibility pump, RINS, RLBFS |
| **QP Solver** | Convex QP via IPM with Cholesky for Hessian |
| **LP/MPS Parsers** | Full Gurobi/CPLEX .lp and standard MPS format with all bound types |
| **Parallel B&B** | Rayon-based parallel node exploration with work stealing |
| **Solution Validation** | Feasibility checker, objective verification, violation reports |

### P3 — Advanced Features ✅

| Feature | Description |
|---------|-------------|
| **Forest-Tomlin Updates** | Row/eta pricing to avoid full refactorization per iteration |
| **Warm Start API** | Accept initial basis/solution for re-solving (with validation) |
| **Callback API** | User callbacks during solve for custom cuts and lazy constraints |
| **Benchmark Suite** | Built-in random LP/MILP generators with automated timing |

### P4 — Advanced Extensions ✅

| Feature | Description |
|---------|-------------|
| **Sensitivity Analysis** | Shadow prices, objective/RHS ranging, basis stability |
| **NLP/MINLP** | SQP for continuous NLP, branch-and-define for MINLP |
| **Automatic Differentiation** | Forward-mode AD with dual numbers for gradients |
| **GPU Acceleration** | CUDA kernel source code + CPU fallback |
| **Web Dashboard** | Production-grade UI with 10 pages, 16 API endpoints |

---

## Quick Start

> **New here?** See the [Quick Start Guide](QUICKSTART.md) for a step-by-step walkthrough.

### Prerequisites

- **Rust** 1.75+ (install from [rustup.rs](https://rustup.rs))

### Build & Test

```bash
git clone https://github.com/your-org/sovereign.git
cd sovereign
cargo build --release
cargo test    # 203 tests, 0 failures
```

### Solve a Problem

```bash
# Solve an MPS file
cargo run --release -p sovereign-cli -- solve problem.mps

# Solve with specific method
cargo run --release -p sovereign-cli -- solve problem.mps --method simplex
cargo run --release -p sovereign-cli -- solve problem.mps --method ipm
cargo run --release -p sovereign-cli -- solve problem.mps --method bb

# Run benchmark suite
cargo run --release -p sovereign-cli -- benchmark --size small

# Launch web dashboard
cargo run --release -p sovereign-cli -- dashboard
```

---

## Rust API

```rust
use sovereign_core::{Model, Variable, Constraint, OptimizationSense};
use sovereign_simplex::SimplexSolver;
use sovereign_ipm::{IpmSolver, IpmConfig};
use sovereign_milp::{MilpSolver, MilpConfig};

// Create a model
let mut model = Model::new(OptimizationSense::Minimize);
model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
model.set_objective_coeff(0, -1.0);
model.set_objective_coeff(1, -2.0);
model.add_constraint(Constraint::less_equal("c1", 4.0));
model.set_coefficient(0, 0, 1.0);
model.set_coefficient(0, 1, 1.0);

// Solve with Simplex
let sol = SimplexSolver::solve(&model).unwrap();

// Or solve with IPM
let sol = IpmSolver::new(model.clone(), IpmConfig::default()).solve().unwrap();

// Or solve MIP with parallel B&B
let sol = MilpSolver::new(model, MilpConfig { parallel: true, ..Default::default() }).solve().unwrap();
```

---

## Project Structure

```
sovereign/
├── Cargo.toml              # Workspace root
├── README.md               # This file
├── docs/
│   ├── STATUS.md           # Detailed project status
│   ├── ALGORITHMS.md       # Algorithm documentation
│   ├── ARCHITECTURE.md     # Architecture and design decisions
│   ├── BENCHMARKS.md       # Benchmark results and methodology
│   └── CHANGELOG.md        # Version history
├── crates/
│   ├── core/               # Model, Variables, Constraints, Status, Validation, Sensitivity
│   ├── sparse/             # CSC/CSR/Triplet matrix formats
│   ├── linalg/             # Dense/Sparse LU, Cholesky, Scaling, Refinement, Forest-Tomlin
│   ├── simplex/            # Phase I/II Simplex, Dual Simplex, Pricing, Warm Start
│   ├── ipm/                # Interior Point Method (Mehrotra)
│   ├── milp/               # Branch-and-Cut, Parallel B&B, Cuts, Heuristics, Callbacks
│   ├── qp/                 # Quadratic Programming via IPM
│   ├── nlp/                # NLP/MINLP: SQP, Branch-and-Define, AutoDiff
│   ├── gpu/                # GPU acceleration (CUDA kernels + CPU fallback)
│   ├── presolve/           # Model reduction and postsolve
│   ├── io/                 # MPS and LP format parsers
│   ├── dashboard/          # Web dashboard with full API (16 endpoints)
│   └── cli/                # Command-line interface + benchmark suite
```

---

## Test Results

```
cargo test  →  203 passed, 0 failed, 0 ignored, 0 warnings
```

| Category | Tests |
|----------|-------|
| Unit tests (all crates) | 76 |
| Integration tests | 33 |
| Comprehensive tests | 23 |
| End-to-end tests | 69 |
| Doc tests | 1 |
| **Total** | **203** |

---

## Dashboard

The web dashboard provides a full visual interface:

- **Dashboard**: Stats overview, recent solves, quick actions
- **Solver**: JSON input with method selection, full solution output
- **Model Builder**: Visual point-and-click model construction
- **Compare**: Multiple problems across solver methods
- **Library**: Save/load/manage problems
- **History**: Full solve history with filtering
- **Upload**: MPS/LP file upload and parsing
- **Demos**: 5 built-in demo problems
- **Algorithms**: Documentation of all implemented algorithms
- **About**: Project overview and API reference

Launch with: `cargo run --release -p sovereign-cli -- dashboard`

---

## Documentation

| Document | Description |
|----------|-------------|
| [STATUS.md](docs/STATUS.md) | Current project status and test results |
| [ALGORITHMS.md](docs/ALGORITHMS.md) | Detailed algorithm documentation |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Architecture and design decisions |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | Benchmark methodology and results |
| [CHANGELOG.md](docs/CHANGELOG.md) | Version history |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with ❤️ for India's sovereign technology future.*
