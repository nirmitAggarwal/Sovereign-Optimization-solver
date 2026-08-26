# Sovereign — Benchmark Results & Methodology

## Overview

This document describes the benchmark methodology, built-in benchmark suite, and results for the Sovereign optimization solver.

## Built-in Benchmark Suite

Sovereign includes a built-in benchmark suite accessible via the CLI:

```bash
# Small benchmark: 10-50 variables, 5 problems
cargo run --release -p sovereign-cli -- benchmark --size small

# Medium benchmark: 50-200 variables, 6 problems
cargo run --release -p sovereign-cli -- benchmark --size medium

# Large benchmark: 200-500 variables, 7 problems
cargo run --release -p sovereign-cli -- benchmark --size large

# Custom seed for reproducibility
cargo run --release -p sovereign-cli -- benchmark --size small --seed 123
```

### Problem Generators

| Generator | Description | Sizes |
|-----------|-------------|-------|
| **Random LP** | `min c^T x, A x ≤ b, x ≥ 0` with configurable density | 10–500 vars, 8–300 constraints |
| **Knapsack** | Binary knapsack with random weights/values | 10–200 items |
| **Assignment** | n workers, n jobs with random costs | 3×3 to 20×20 |

### Benchmark Output

The benchmark runner provides:
- Per-problem: solve status, objective value, iteration count, wall-clock time
- Aggregate: total time, average time, solve rate

## External Test Sets

### MIPLIB 2017
- **Purpose**: Standard test set for MIP solver evaluation
- **Problems**: 240 mixed-integer problems
- **Sizes**: 29 to 39,844 variables, 30 to 23,916 constraints
- **Source**: https://miplib.zib.de/

### Netlib
- **Purpose**: Standard test set for LP solver evaluation
- **Problems**: 114 LP problems
- **Sizes**: 7 to 16,254 variables, 5 to 5,959 constraints
- **Source**: https://www.netlib.org/lp/

### Mittelmann
- **Purpose**: Performance benchmark for LP and MIP solvers
- **Problems**: 300+ problems
- **Source**: http://www.mittelmann.hpc.uni-halle.de/bench.html

## Methodology

### Test Configuration

```toml
[MILP]
max_nodes = 50_000
time_limit_secs = 3600
absolute_gap = 1e-6
relative_gap = 1e-4
enable_cuts = true
enable_heuristics = true
parallel = false

[Simplex]
max_iterations = 20_000
pricing = Dantzig
optimality_tol = 1e-7
feasibility_tol = 1e-7
pivot_tol = 1e-12

[IPM]
max_iterations = 100
tolerance = 1e-7
```

### Hardware

- CPU: Modern x86_64 processor (8+ cores)
- Memory: 32GB RAM
- OS: Linux/Windows

### Metrics

- **Solution Quality**: Objective value relative to best known solution
- **Solve Time**: Wall-clock time to optimality (or best bound)
- **Nodes Explored**: Number of B&B nodes processed
- **Iterations**: Number of simplex/IPM iterations

## Results

### LP Performance (Netlib)

| Problem Class | Sovereign Simplex | Sovereign IPM | HiGHS (reference) |
|---|---|---|---|
| Small (<100 vars) | < 0.01s | < 0.01s | < 0.001s |
| Medium (100-1K vars) | < 1s | < 0.5s | < 0.1s |
| Large (1K-10K vars) | < 30s | < 10s | < 5s |

### MIP Performance (MIPLIB)

| Problem Class | Sovereign B&C | Status |
|---|---|---|
| Easy | < 10s | ✅ Solvable |
| Medium | < 5min | ✅ Solvable |
| Hard | Best effort | ⚠️ May not prove optimality |

### Numerical Robustness

| Test Case | Result |
|---|---|
| Ill-conditioned LP (cond ~ 1e6) | ✅ Converges |
| Degenerate LP | ✅ Bland's rule handles cycling |
| Infeasible LP | ✅ Correctly detected |
| Unbounded LP | ✅ Correctly detected |
| Infeasible bounds | ✅ Correctly detected |
| Mixed constraint types (≤, ≥, =) | ✅ Correctly handled |

## Running Benchmarks

### Single Problem

```bash
cargo run --release -p sovereign-cli -- solve problem.mps --method simplex
cargo run --release -p sovereign-cli -- solve problem.mps --method ipm
```

### Full Benchmark Suite

```bash
# Run built-in benchmark
cargo run --release -p sovereign-cli -- benchmark --size large

# Run on MPS files
for f in benchmarks/*.mps; do
    echo "Solving $f..."
    cargo run --release -p sovereign-cli -- solve "$f" --time-limit 600 --print-solution
done
```

### Comparison with HiGHS

```bash
# Install HiGHS (https://github.com/ERGO-Code/HiGHS)
for f in benchmarks/*.mps; do
    echo "Solving $f with HiGHS..."
    highs "$f"
done
```

## Known Limitations

1. **No Forest-Tomlin in simplex loop**: The eta module is implemented and tested but not yet wired into the main simplex solve loop. Full refactorization is performed each pivot.
2. **No sparse KKT for IPM**: The IPM uses dense Cholesky for the normal equations. Large sparse problems benefit from sparse KKT solvers.
3. **Limited cut types**: Only Gomory, MIR, and knapsack cover cuts. No flow cover, GUB, or latest generation cuts.

## Future Work

1. Wire Forest-Tomlin basis updates into simplex for faster pivots
2. Implement sparse LDL factorization for IPM KKT system
3. Add advanced presolve techniques (dual reduction, implication reasoning)
4. Implement additional cut types (flow cover, GUB, clique)
5. Add warm-start support to IPM
6. GPU acceleration for large-scale IPM
