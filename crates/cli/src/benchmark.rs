//! Benchmark suite for the sovereign optimization solver.
//!
//! Provides standardized benchmarking against common problem types:
//! - Random LP/MILP generation
//! - Netlib-style LP problems
//! - Knapsack and combinatorial problems
//! - Performance comparison reporting

use sovereign_core::{Constraint, Model, OptimizationSense, Variable};
use sovereign_simplex::SimplexSolver;
use std::time::{Duration, Instant};

#[allow(dead_code)]
/// A benchmark problem with metadata.
#[derive(Debug, Clone)]
pub struct BenchmarkProblem {
    /// Problem name.
    pub name: String,
    /// Problem category.
    pub category: BenchmarkCategory,
    /// Number of variables.
    pub num_vars: usize,
    /// Number of constraints.
    pub num_constraints: usize,
    /// Number of nonzeros in constraint matrix.
    pub num_nonzeros: usize,
    /// Number of integer variables.
    pub num_integer: usize,
    /// Known optimal objective (if available).
    pub known_optimal: Option<f64>,
}

#[allow(dead_code)]
/// Problem category for benchmark classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkCategory {
    /// Random LP from uniform distribution.
    RandomLP,
    /// Network flow LP.
    NetworkFlow,
    /// Knapsack problem.
    Knapsack,
    /// Set cover / packing.
    SetCover,
    /// Facility location.
    FacilityLocation,
    /// Assignment problem.
    Assignment,
}

#[allow(dead_code)]
/// Benchmark result for a single problem.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    /// Problem metadata.
    pub problem: BenchmarkProblem,
    /// Solve status.
    pub status: String,
    /// Objective value found.
    pub objective: f64,
    /// Number of simplex iterations.
    pub simplex_iterations: usize,
    /// Wall-clock solve time.
    pub solve_time: Duration,
    /// Gap to known optimal (if available).
    pub gap: Option<f64>,
}

/// Benchmark runner that generates and solves problems.
pub struct BenchmarkRunner;

impl BenchmarkRunner {
    /// Generate a random LP with the given dimensions.
    ///
    /// Creates a problem: min c^T x s.t. A x <= b, x >= 0
    /// where A has the specified density and entries are uniform in [-1, 1].
    pub fn generate_random_lp(
        num_vars: usize,
        num_constraints: usize,
        density: f64,
        seed: u64,
    ) -> (Model, BenchmarkProblem) {
        let mut model = Model::new(OptimizationSense::Minimize);

        // Variables
        for j in 0..num_vars {
            model.add_variable(Variable::continuous(&format!("x_{}", j)).with_bounds(0.0, f64::INFINITY));
        }

        // Objective: random costs
        let mut rng = LcgRng::new(seed);
        for j in 0..num_vars {
            model.set_objective_coeff(j, rng.next_f64_range(-10.0, 10.0));
        }

        // Constraints
        let mut nonzeros = 0usize;
        for i in 0..num_constraints {
            model.add_constraint(Constraint::less_equal(&format!("c_{}", i), rng.next_f64_range(0.0, 100.0)));
            for j in 0..num_vars {
                if rng.next_f64() < density {
                    let coeff = rng.next_f64_range(-10.0, 10.0);
                    if coeff.abs() > 1e-10 {
                        model.set_coefficient(i, j, coeff);
                        nonzeros += 1;
                    }
                }
            }
        }

        let problem = BenchmarkProblem {
            name: format!("RandomLP_{}x{}", num_vars, num_constraints),
            category: BenchmarkCategory::RandomLP,
            num_vars,
            num_constraints,
            num_nonzeros: nonzeros,
            num_integer: 0,
            known_optimal: None,
        };

        (model, problem)
    }

    /// Generate a knapsack problem.
    pub fn generate_knapsack(
        num_items: usize,
        capacity_ratio: f64,
        seed: u64,
    ) -> (Model, BenchmarkProblem) {
        let mut model = Model::new(OptimizationSense::Maximize);
        let mut rng = LcgRng::new(seed);

        let mut weights = Vec::with_capacity(num_items);
        let mut values = Vec::with_capacity(num_items);
        let mut total_weight = 0.0f64;

        for j in 0..num_items {
            model.add_variable(Variable::binary(&format!("y_{}", j)));
            let weight = rng.next_f64_range(1.0, 20.0);
            let value = rng.next_f64_range(1.0, 50.0);
            weights.push(weight);
            values.push(value);
            total_weight += weight;
            model.set_objective_coeff(j, value);
        }

        let capacity = total_weight * capacity_ratio;

        model.add_constraint(Constraint::less_equal("knapsack", capacity));
        for j in 0..num_items {
            model.set_coefficient(0, j, weights[j]);
        }

        let problem = BenchmarkProblem {
            name: format!("Knapsack_{}", num_items),
            category: BenchmarkCategory::Knapsack,
            num_vars: num_items,
            num_constraints: 1,
            num_nonzeros: num_items,
            num_integer: num_items,
            known_optimal: None,
        };

        (model, problem)
    }

    /// Generate an assignment problem (n workers, n jobs).
    pub fn generate_assignment(n: usize, seed: u64) -> (Model, BenchmarkProblem) {
        let mut model = Model::new(OptimizationSense::Minimize);
        let mut rng = LcgRng::new(seed);

        // n^2 binary variables: x[i][j] = 1 if worker i is assigned to job j
        for i in 0..n {
            for j in 0..n {
                model.add_variable(Variable::binary(&format!("x_{}_{}", i, j)));
                let cost = rng.next_f64_range(1.0, 100.0);
                model.set_objective_coeff(i * n + j, cost);
            }
        }

        // Each worker assigned to exactly one job
        for i in 0..n {
            model.add_constraint(Constraint::equal(&format!("worker_{}", i), 1.0));
            for j in 0..n {
                model.set_coefficient(i, i * n + j, 1.0);
            }
        }

        // Each job assigned exactly one worker
        for j in 0..n {
            model.add_constraint(Constraint::equal(&format!("job_{}", j), 1.0));
            for i in 0..n {
                model.set_coefficient(n + j, i * n + j, 1.0);
            }
        }

        let problem = BenchmarkProblem {
            name: format!("Assignment_{}", n),
            category: BenchmarkCategory::Assignment,
            num_vars: n * n,
            num_constraints: 2 * n,
            num_nonzeros: 2 * n * n,
            num_integer: n * n,
            known_optimal: None,
        };

        (model, problem)
    }

    /// Solve a model and return the benchmark result.
    pub fn solve_and_time(model: &Model, problem: &BenchmarkProblem) -> BenchmarkResult {
        let start = Instant::now();
        let result = SimplexSolver::solve(model);
        let elapsed = start.elapsed();

        match result {
            Ok(sol) => {
                let gap = if let Some(known) = problem.known_optimal {
                    if known.abs() > 1e-10 {
                        Some(((sol.objective_value - known).abs() / known.abs()) * 100.0)
                    } else {
                        None
                    }
                } else {
                    None
                };

                BenchmarkResult {
                    problem: problem.clone(),
                    status: format!("{:?}", sol.status),
                    objective: sol.objective_value,
                    simplex_iterations: sol.stats.simplex_iterations,
                    solve_time: elapsed,
                    gap,
                }
            }
            Err(e) => BenchmarkResult {
                problem: problem.clone(),
                status: format!("Error: {}", e),
                objective: f64::NAN,
                simplex_iterations: 0,
                solve_time: elapsed,
                gap: None,
            },
        }
    }

    /// Run a benchmark suite and print results.
    pub fn run_suite(problems: &[(Model, BenchmarkProblem)]) -> Vec<BenchmarkResult> {
        let mut results = Vec::new();

        println!("╔══════════════════════════════════════════════════════════════════════╗");
        println!("║                   Sovereign Benchmark Suite                        ║");
        println!("╚══════════════════════════════════════════════════════════════════════╝");
        println!();

        for (model, problem) in problems {
            print!("  Solving {:<30} ", problem.name);
            let result = Self::solve_and_time(model, problem);
            println!(
                "{:>8} {:>12.6}s {:>8} iter  obj={:>14.6}",
                result.status,
                result.solve_time.as_secs_f64(),
                result.simplex_iterations,
                result.objective,
            );
            results.push(result);
        }

        println!();
        println!("═══════════════════════════════════════════════════════════════════════");

        // Summary statistics
        let total: Duration = results.iter().map(|r| r.solve_time).sum();
        let solved = results.iter().filter(|r| r.status.contains("Optimal")).count();
        let total_iter: usize = results.iter().map(|r| r.simplex_iterations).sum();

        println!("  Summary: {}/{} solved optimally", solved, results.len());
        println!("  Total time:   {:.3}s", total.as_secs_f64());
        println!("  Total iters:  {}", total_iter);
        println!("  Avg time:     {:.3}s", total.as_secs_f64() / results.len() as f64);
        println!("═══════════════════════════════════════════════════════════════════════");

        results
    }
}

/// Simple linear congruential generator for reproducible random number generation.
struct LcgRng {
    state: u64,
}

impl LcgRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(1),
        }
    }

    fn next_u64(&mut self) -> u64 {
        // SplitMix64
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn next_f64_range(&mut self, min: f64, max: f64) -> f64 {
        min + self.next_f64() * (max - min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_random_lp() {
        let (model, problem) = BenchmarkRunner::generate_random_lp(50, 30, 0.3, 42);
        assert_eq!(problem.num_vars, 50);
        assert_eq!(problem.num_constraints, 30);
        assert!(problem.num_nonzeros > 0);

        let result = BenchmarkRunner::solve_and_time(&model, &problem);
        println!("Random LP: status={}, obj={:.4}, time={:.4}s, iters={}",
            result.status, result.objective, result.solve_time.as_secs_f64(), result.simplex_iterations);
        assert!(result.solve_time.as_secs_f64() < 10.0);
    }

    #[test]
    fn test_benchmark_knapsack() {
        let (model, problem) = BenchmarkRunner::generate_knapsack(20, 0.5, 123);
        assert_eq!(problem.num_vars, 20);
        assert_eq!(problem.num_integer, 20);

        // Knapsack needs MILP solver, but we can test LP relaxation
        let result = BenchmarkRunner::solve_and_time(&model, &problem);
        println!("Knapsack LP relaxation: status={}, obj={:.4}, time={:.4}s",
            result.status, result.objective, result.solve_time.as_secs_f64());
        assert!(result.solve_time.as_secs_f64() < 10.0);
    }

    #[test]
    fn test_benchmark_suite() {
        let problems = vec![
            BenchmarkRunner::generate_random_lp(20, 10, 0.5, 1),
            BenchmarkRunner::generate_random_lp(50, 30, 0.3, 2),
            BenchmarkRunner::generate_random_lp(100, 60, 0.1, 3),
        ];

        let results = BenchmarkRunner::run_suite(&problems);
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn test_benchmark_assignment() {
        let (_model, problem) = BenchmarkRunner::generate_assignment(5, 42);
        assert_eq!(problem.num_vars, 25);
        assert_eq!(problem.num_constraints, 10);
        assert_eq!(problem.num_integer, 25);
        println!("Assignment 5x5: vars={}, cons={}, nonzeros={}", problem.num_vars, problem.num_constraints, problem.num_nonzeros);
    }
}
