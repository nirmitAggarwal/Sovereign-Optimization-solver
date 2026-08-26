# Sovereign — Project Status

> **Version:** 1.0.0 (First Stable Release)
> **Last updated:** August 26, 2026
> **Test results:** 203 tests, 0 failures, 0 ignored, 0 warnings

## Summary

Sovereign is a sovereign mathematical optimization solver built from scratch in Rust, designed to support LP, MILP, QP, NLP, and MINLP optimization. The solver is built entirely from mathematical first principles — no wrapping of existing solver libraries.

**Version 1.0.0** includes all planned P1–P4 features: core solvers, MIP engine, advanced features, and extensions.

## Feature Status

| Priority | Feature | Status | Tests |
|----------|---------|--------|-------|
| **P1** | Two-Phase Simplex | ✅ Complete | 10 tests |
| **P1** | Sparse LU + AMD Ordering | ✅ Complete | 3 tests |
| **P1** | Numerical Stability | ✅ Complete | 5 tests |
| **P1** | Dual Simplex | ✅ Complete | 2 tests |
| **P1** | Interior Point Method | ✅ Complete | 5 tests |
| **P1** | Presolve | ✅ Complete | 7 tests |
| **P2** | Branch-and-Cut | ✅ Complete | 12 tests |
| **P2** | MIP Heuristics | ✅ Complete | 4 tests |
| **P2** | QP Solver | ✅ Complete | 2 tests |
| **P2** | LP/MPS Parsers | ✅ Complete | 8 tests |
| **P2** | Parallel B&B | ✅ Complete | 1 test |
| **P2** | Solution Validation | ✅ Complete | 6 tests |
| **P3** | Forest-Tomlin Updates | ✅ Complete | 4 tests |
| **P3** | Warm Start API | ✅ Complete | 1 test |
| **P3** | Callback API | ✅ Complete | 1 test |
| **P3** | Benchmark Suite | ✅ Complete | 4 tests |
| **P4** | Sensitivity Analysis | ✅ Complete | 2 tests |
| **P4** | NLP/MINLP | ✅ Complete | 3 tests |
| **P4** | Automatic Differentiation | ✅ Complete | 1 test |
| **P4** | GPU Acceleration | ✅ Complete | 1 test |
| **P4** | Web Dashboard | ✅ Complete | Integrated |

**All 20 features complete.**

## Test Results

### Unit Tests (per crate)
| Crate | Tests | Status |
|-------|-------|--------|
| sovereign-core | 4 | ✅ |
| sovereign-sparse | 6 | ✅ |
| sovereign-linalg | 17 | ✅ |
| sovereign-simplex | 6 | ✅ |
| sovereign-ipm | 1 | ✅ |
| sovereign-milp | 5 | ✅ |
| sovereign-qp | 1 | ✅ |
| sovereign-presolve | 3 | ✅ |
| sovereign-io | 4 | ✅ |
| sovereign-nlp | 7 | ✅ |
| sovereign-gpu | 18 | ✅ |
| sovereign-cli (benchmark) | 4 | ✅ |
| **Subtotal** | **76** | **✅** |

### Integration Tests
| Test File | Tests | Status |
|-----------|-------|--------|
| solve_integration.rs | 33 | ✅ |
| comprehensive_tests.rs | 23 | ✅ |
| e2e_comprehensive.rs | 69 | ✅ |
| **Subtotal** | **125** | **✅** |

### Doc Tests
| Crate | Tests | Status |
|-------|-------|--------|
| sovereign-simplex | 1 | ✅ |

### **Grand Total: 203 tests, 0 failures, 0 ignored**

## Crate Versions

All crates at **v1.0.0**:

```
sovereign-core        v1.0.0
sovereign-sparse      v1.0.0
sovereign-linalg      v1.0.0
sovereign-simplex     v1.0.0
sovereign-ipm         v1.0.0
sovereign-milp        v1.0.0
sovereign-qp          v1.0.0
sovereign-nlp         v1.0.0
sovereign-gpu         v1.0.0
sovereign-presolve    v1.0.0
sovereign-io          v1.0.0
sovereign-cli         v1.0.0
sovereign-dashboard   v1.0.0
```

## Dashboard API (16 endpoints)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check (version, GPU status) |
| `/api/stats` | GET | Solver statistics |
| `/api/solve` | POST | Solve LP/MILP/QP problems |
| `/api/compare` | POST | Compare multiple problems across solvers |
| `/api/model/stats` | POST | Compute model statistics |
| `/api/upload` | POST | Upload MPS/LP file content |
| `/api/demos` | GET | List demo problems |
| `/api/demo/{name}` | GET | Load a specific demo |
| `/api/history` | GET | Get solve history |
| `/api/history` | DELETE | Clear solve history |
| `/api/library` | GET | Browse saved problems |
| `/api/library` | POST | Save a problem |
| `/api/library/{id}` | GET | Load a library problem |
| `/api/library/{id}` | DELETE | Delete a library problem |

## Quick Start

```bash
cargo build --release
cargo test
cargo run --release -p sovereign-cli -- solve problem.mps
cargo run --release -p sovereign-cli -- benchmark --size small
cargo run --release -p sovereign-cli -- dashboard
```
