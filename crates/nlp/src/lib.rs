//! # Sovereign NLP
//!
//! Nonlinear Programming (NLP) and Mixed-Integer Nonlinear Programming (MINLP)
//! scaffolding for the sovereign optimization solver.
//!
//! Implements:
//! - Sequential Quadratic Programming (SQP) for continuous NLP
//! - Branch-and-Define architecture for MINLP
//! - Automatic differentiation for gradient/Jacobian computation
//!
//! ## Problem Forms
//!
//! ### NLP
//! ```text
//! minimize    f(x)
//! subject to  g_i(x) = 0,  i = 1..m_eq
//!             h_j(x) ≤ 0,  j = 1..m_ineq
//!             l ≤ x ≤ u
//! ```
//!
//! ### MINLP
//! ```text
//! minimize    f(x, y)
//! subject to  g(x, y) = 0
//!             h(x, y) ≤ 0
//!             x ∈ ℝ^n,  y ∈ ℤ^p



// Re-export submodules
pub mod sqp;
pub mod branch_and_define;
pub mod autodiff;

pub use sqp::{NlpSolver, NlpProblem, NlpSolution};
pub use branch_and_define::MinlpSolver;

/// Configuration for NLP solvers.
#[derive(Debug, Clone)]
pub struct NlpConfig {
    /// Maximum number of SQP iterations.
    pub max_iterations: usize,
    /// Convergence tolerance for primal/dual feasibility.
    pub tolerance: f64,
    /// Maximum number of function evaluations.
    pub max_function_evals: usize,
    /// Enable finite-difference gradients (vs. user-provided).
    pub use_finite_differences: bool,
    /// Finite difference step size.
    pub finite_diff_step: f64,
}

impl Default for NlpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            tolerance: 1e-6,
            max_function_evals: 10000,
            use_finite_differences: true,
            finite_diff_step: 1e-7,
        }
    }
}

/// Configuration for MINLP solvers.
#[derive(Debug, Clone)]
pub struct MinlpConfig {
    /// NLP subproblem configuration.
    pub nlp_config: NlpConfig,
    /// Maximum number of branch-and-define nodes.
    pub max_nodes: usize,
    /// Time limit in seconds.
    pub time_limit_secs: u64,
    /// Absolute gap tolerance.
    pub absolute_gap: f64,
}

impl Default for MinlpConfig {
    fn default() -> Self {
        Self {
            nlp_config: NlpConfig::default(),
            max_nodes: 10_000,
            time_limit_secs: 3600,
            absolute_gap: 1e-4,
        }
    }
}

/// A general nonlinear function (for objective or constraints).
pub type NlpFunction = dyn Fn(&[f64]) -> f64;

/// A Jacobian function: computes the Jacobian matrix J[i][j] = ∂g_i/∂x_j.
pub type NlpJacobian = dyn Fn(&[f64]) -> Vec<Vec<f64>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nlp_config_defaults() {
        let config = NlpConfig::default();
        assert_eq!(config.max_iterations, 100);
        assert!((config.tolerance - 1e-6).abs() < 1e-12);
    }
}
