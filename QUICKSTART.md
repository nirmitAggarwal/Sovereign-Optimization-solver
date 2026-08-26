# 🇮🇳 Sovereign — Quick Start Guide

> Get up and running with the Sovereign optimization solver in under 5 minutes.

---

## 1. Install Rust

```bash
# Install Rust (if not already installed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# Verify installation
rustc --version
cargo --version
```

## 2. Build Sovereign

```bash
git clone https://github.com/your-org/sovereign.git
cd sovereign
cargo build --release
```

Build time: ~30 seconds on modern hardware.

## 3. Run Your First Solve

### Option A: Use the CLI

```bash
# Create a simple MPS file
cat > example.mps << 'EOF'
NAME          EXAMPLE
ROWS
 N  OBJ
 L  C1
 L  C2
COLUMNS
    X1        OBJ            -1.0
    X1        C1             1.0
    X1        C2             2.0
    X2        OBJ            -2.0
    X2        C1             1.0
    X2        C2             1.0
RHS
    RHS       C1             4.0
    RHS       C2             6.0
BOUNDS
 UP BND       X1             1.0E+20
 UP BND       X2             1.0E+20
ENDATA
EOF

# Solve it
cargo run --release -p sovereign-cli -- solve example.mps --print-solution
```

Expected output:
```
═══════════════════════════════════════════════════════
  Sovereign Solver — Solution Report
═══════════════════════════════════════════════════════
  Status:            Optimal
  Objective:         -8.000000
  Iterations:        3
  B&B Nodes:         0
  Wall Time:         0.002s
═══════════════════════════════════════════════════════

  Variable Values:
  ─────────────────────────────────────
  x[   0] x1                   = 0.000000
  x[   1] x2                   = 4.000000
```

### Option B: Use the Web Dashboard

```bash
# Launch the dashboard
cargo run --release -p sovereign-cli -- dashboard

# Open http://localhost:8080 in your browser
```

The dashboard provides:
- 📊 **Dashboard** — Stats overview
- ⚡ **Solver** — JSON input with method selection
- 🔧 **Model Builder** — Visual point-and-click model construction
- ⚖️ **Compare** — Multiple problems across solver methods
- 📁 **Library** — Save/load problems
- 📜 **History** — Full solve history
- 📤 **Upload** — MPS/LP file upload

### Option C: Use the Rust API

```rust
use sovereign_core::{Model, Variable, Constraint, OptimizationSense};
use sovereign_simplex::SimplexSolver;

fn main() {
    // Create a model: min -x1 - 2x2
    let mut model = Model::new(OptimizationSense::Minimize);

    // Add variables with bounds
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));

    // Set objective coefficients
    model.set_objective_coeff(0, -1.0);
    model.set_objective_coeff(1, -2.0);

    // Add constraints: x1 + x2 <= 4
    model.add_constraint(Constraint::less_equal("c1", 4.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);

    // Solve
    let solution = SimplexSolver::solve(&model).unwrap();

    println!("Status: {:?}", solution.status);
    println!("Objective: {}", solution.objective_value);
    println!("x1 = {}", solution.variable_values[0]);
    println!("x2 = {}", solution.variable_values[1]);
}
```

Add to `Cargo.toml`:
```toml
[dependencies]
sovereign-core = "1.0.0"
sovereign-simplex = "1.0.0"
```

---

## 4. Choose Your Solver Method

```bash
# Automatic selection (recommended)
cargo run --release -p sovereign-cli -- solve problem.mps

# Force Simplex (good for small-medium LP)
cargo run --release -p sovereign-cli -- solve problem.mps --method simplex

# Force Interior Point (good for large-scale LP)
cargo run --release -p sovereign-cli -- solve problem.mps --method ipm

# Force Branch & Bound (for MIP problems)
cargo run --release -p sovereign-cli -- solve problem.mps --method bb
```

| Method | Best For | Speed |
|--------|----------|-------|
| **Auto** | Unknown problem types | adaptive |
| **Simplex** | Small-medium LP, warm starts | fast |
| **IPM** | Large-scale LP, QP | very fast |
| **B&B** | Mixed-integer programs | depends on structure |

---

## 5. Common Problem Types

### Linear Programming (LP)

```bash
cat > lp_example.mps << 'EOF'
NAME          LP_EXAMPLE
ROWS
 N  OBJ
 L  BUDGET
 L  TIME
COLUMNS
    PROD_A     OBJ            -30.0
    PROD_A     BUDGET         3.0
    PROD_A     TIME           2.0
    PROD_B     OBJ            -20.0
    PROD_B     BUDGET         2.0
    PROD_B     TIME           4.0
RHS
    RHS        BUDGET         120.0
    RHS        TIME           100.0
BOUNDS
 UP BND        PROD_A         1.0E+20
 UP BND        PROD_B         1.0E+20
ENDATA
EOF

cargo run --release -p sovereign-cli -- solve lp_example.mps --print-solution
```

### Mixed-Integer Linear Programming (MILP)

```bash
cat > milp_example.mps << 'EOF'
NAME          KNAPSACK
ROWS
 N  OBJ
 L  WEIGHT
COLUMNS
    ITEM1      OBJ            -10.0
    ITEM1      WEIGHT         5.0
    ITEM2      OBJ            -20.0
    ITEM2      WEIGHT         10.0
    ITEM3      OBJ            -15.0
    ITEM3      WEIGHT         8.0
    ITEM4      OBJ            -25.0
    ITEM4      WEIGHT         15.0
    ITEM5      OBJ            -30.0
    ITEM5      WEIGHT         20.0
RHS
    RHS        WEIGHT         50.0
BOUNDS
 BV BND        ITEM1
 BV BND        ITEM2
 BV BND        ITEM3
 BV BND        ITEM4
 BV BND        ITEM5
ENDATA
EOF

cargo run --release -p sovereign-cli -- solve milp_example.mps --print-solution
```

### Quadratic Programming (QP)

```rust
use sovereign_core::{Model, Variable, Constraint, OptimizationSense};
use sovereign_qp::{QpSolver, QpConfig, QuadraticObjective};

fn main() {
    // min 0.5*x1^2 + 0.5*x2^2
    // s.t. x1 + x2 = 1, x1,x2 >= 0
    let mut model = Model::new(OptimizationSense::Minimize);
    model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
    model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
    model.add_constraint(Constraint::equal("budget", 1.0));
    model.set_coefficient(0, 0, 1.0);
    model.set_coefficient(0, 1, 1.0);

    let quadratic = QuadraticObjective {
        q_triplets: vec![(0, 0, 1.0), (1, 1, 1.0)],
    };

    let sol = QpSolver::new(model, quadratic, QpConfig::default()).solve().unwrap();
    println!("x1={}, x2={}", sol.variable_values[0], sol.variable_values[1]);
}
```

---

## 6. Run Benchmarks

```bash
# Small benchmark (5 problems, 10-50 variables)
cargo run --release -p sovereign-cli -- benchmark --size small

# Medium benchmark (6 problems, 50-200 variables)
cargo run --release -p sovereign-cli -- benchmark --size medium

# Large benchmark (7 problems, 200-500 variables)
cargo run --release -p sovereign-cli -- benchmark --size large

# Custom seed for reproducibility
cargo run --release -p sovereign-cli -- benchmark --size small --seed 123
```

---

## 7. Use the Dashboard

```bash
# Launch on default port (8080)
cargo run --release -p sovereign-cli -- dashboard

# Launch on custom port
cargo run --release -p sovereign-cli -- dashboard --port 3000

# Or run the dashboard binary directly
cargo run --release -p sovereign-dashboard
```

Open `http://localhost:8080` in your browser.

### Dashboard Features

| Page | What It Does |
|------|--------------|
| **📊 Dashboard** | Stats overview, recent solves, quick actions |
| **⚡ Solver** | Enter JSON problem, select method, solve |
| **🔧 Model Builder** | Visual point-and-click model construction |
| **⚖️ Compare** | Test multiple problems across Simplex/IPM |
| **📁 Library** | Save, load, delete problems |
| **📜 History** | View all past solves with timing |
| **📤 Upload** | Paste MPS/LP file content |
| **📦 Demos** | 5 built-in demo problems |
| **🧮 Algorithms** | Documentation of all algorithms |
| **ℹ️ About** | Project info and API reference |

### Dashboard API

```bash
# Health check
curl http://localhost:8080/api/health

# Solve a problem
curl -X POST http://localhost:8080/api/solve \
  -H "Content-Type: application/json" \
  -d '{
    "problem": {
      "sense": "minimize",
      "variables": [
        {"name": "x1", "lower": 0, "upper": 1e20, "kind": "continuous"},
        {"name": "x2", "lower": 0, "upper": 1e20, "kind": "continuous"}
      ],
      "objective": [-1, -2],
      "constraints": [
        {"name": "c1", "sense": "<=", "rhs": 4, "coefficients": [[0, 1], [1, 1]]}
      ]
    },
    "method": "simplex"
  }'
```

---

## 8. Run Tests

```bash
# Run all 203 tests
cargo test

# Run specific test suite
cargo test --test e2e_comprehensive    # 69 end-to-end tests
cargo test --test comprehensive_tests  # 23 comprehensive tests
cargo test --test solve_integration    # 33 integration tests

# Run with output
cargo test -- --nocapture
```

---

## 9. File Formats

### MPS Format (Recommended)

```
NAME          PROBLEM
ROWS
 N  OBJ        (objective row)
 L  C1         (less-than-or-equal constraint)
 G  C2         (greater-than-or-equal constraint)
 E  C3         (equality constraint)
COLUMNS
    X1        OBJ            -1.0
    X1        C1             1.0
    X2        OBJ            -2.0
    X2        C1             1.0
RHS
    RHS       C1             4.0
BOUNDS
 UP BND       X1             10.0    (upper bound)
 LO BND       X2             0.0     (lower bound)
 BV BND       X3                     (binary variable)
 UI BND       X4             100     (integer upper bound)
ENDATA
```

### LP Format (Gurobi/CPLEX)

```
minimize
  -1 x1 - 2 x2
subject to
  c1: x1 + x2 <= 4
  c2: x1 >= 1
bounds
  0 <= x1 <= 10
  0 <= x2 <= 10
end
```

### JSON (Dashboard)

```json
{
  "sense": "minimize",
  "variables": [
    {"name": "x1", "lower": 0, "upper": 1e20, "kind": "continuous"},
    {"name": "x2", "lower": 0, "upper": 1e20, "kind": "integer"}
  ],
  "objective": [-1, -2],
  "constraints": [
    {"name": "c1", "sense": "<=", "rhs": 4, "coefficients": [[0, 1], [1, 1]]}
  ]
}
```

---

## 10. Troubleshooting

### "Infeasible" solution

The problem has no feasible solution. Check:
- Constraint RHS values are reasonable
- Variable bounds are consistent
- No contradictory constraints (e.g., `x >= 5` AND `x <= 3`)

### "NumericalInstability" error

The problem matrix is ill-conditioned. Try:
- Scaling your coefficients (avoid very large/small values)
- Using `--method ipm` instead of simplex
- Adding bounds to variables

### Build fails

```bash
# Clean and rebuild
cargo clean
cargo build --release

# Check Rust version (need 1.75+)
rustc --version
```

### Dashboard won't start

```bash
# Check if port is in use
lsof -i :8080

# Use a different port
cargo run --release -p sovereign-cli -- dashboard --port 3000
```

---

## 11. Next Steps

- Read the [ALGORITHMS.md](docs/ALGORITHMS.md) for algorithm details
- Check [ARCHITECTURE.md](docs/ARCHITECTURE.md) for design decisions
- See [BENCHMARKS.md](docs/BENCHMARKS.md) for performance results
- Browse [STATUS.md](docs/STATUS.md) for feature status

---

## 12. Get Help

```bash
# CLI help
cargo run --release -p sovereign-cli -- --help
cargo run --release -p sovereign-cli -- solve --help
cargo run --release -p sovereign-cli -- benchmark --help

# Dashboard API docs (at http://localhost:8080)
# See the About page for full API reference
```

---

**Sovereign v1.0.0** — Built with ❤️ for India's sovereign technology future.
