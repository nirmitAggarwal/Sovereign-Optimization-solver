//! High-level simplex solver that wraps the revised simplex implementation.

use crate::revised_simplex::{RevisedSimplex, SimplexConfig};
use sovereign_core::{Model, SolverResult, SolverSolution};
use log::info;

/// High-level simplex solver — the main entry point for continuous LP.
///
/// Usage:
/// ```no_run
/// use sovereign_simplex::SimplexSolver;
/// use sovereign_core::{Model, Variable, Constraint, OptimizationSense};
///
/// let mut model = Model::new(OptimizationSense::Minimize);
/// // ... build model ...
/// let solution = SimplexSolver::solve(&model).unwrap();
/// ```
pub struct SimplexSolver;

/// Warm-start information: a basis and variable values to start from.
#[derive(Debug, Clone)]
pub struct WarmStart {
    /// Basis column indices (length = m).
    pub basis: Vec<usize>,
    /// Variable values (length = n).
    pub variable_values: Vec<f64>,
}

impl SimplexSolver {
    /// Solve the LP model using the revised simplex method with default config.
    pub fn solve(model: &Model) -> SolverResult<SolverSolution> {
        Self::solve_with_config(model, SimplexConfig::default())
    }

    /// Solve with custom configuration.
    pub fn solve_with_config(model: &Model, config: SimplexConfig) -> SolverResult<SolverSolution> {
        log::info!(
            "Starting revised simplex: {} variables, {} constraints, {} non-zeros",
            model.num_vars(), model.num_constraints(), model.num_nonzeros()
        );

        let mut simplex = RevisedSimplex::new(model, config)?;
        let solution = simplex.solve()?;

        log::info!("Simplex terminated: status={}, iterations={}, objective={:.6}",
            solution.status, solution.stats.simplex_iterations, solution.objective_value);

        Ok(solution)
    }

    /// Solve with a warm start (initial basis and solution).
    pub fn solve_with_warm_start(
        model: &Model,
        config: SimplexConfig,
        warm_start: &WarmStart,
    ) -> SolverResult<SolverSolution> {
        log::info!(
            "Starting revised simplex (warm start): {} vars, {} basis cols",
            model.num_vars(), warm_start.basis.len()
        );

        let mut simplex = RevisedSimplex::new(model, config)?;
        simplex.set_warm_start(warm_start.clone());
        let solution = simplex.solve()?;

        info!("Simplex terminated (warm start): status={}, iterations={}, objective={:.6}",
            solution.status, solution.stats.simplex_iterations, solution.objective_value);

        Ok(solution)
    }

    /// Extract warm-start information from a solved model.
    pub fn extract_warm_start(model: &Model, solution: &SolverSolution) -> Option<WarmStart> {
        if solution.variable_values.is_empty() {
            return None;
        }
        // Use the solution values as the warm start point
        Some(WarmStart {
            basis: (0..model.num_constraints()).collect(),
            variable_values: solution.variable_values.clone(),
        })
    }
}
