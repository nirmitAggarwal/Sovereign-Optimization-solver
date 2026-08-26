//! Solution status and result types.

use std::time::Duration;

/// Optimization sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptimizationSense {
    Minimize,
    Maximize,
}

/// Status of the solver after termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolutionStatus {
    /// Found a provably optimal solution.
    Optimal,
    /// Found a feasible solution, but optimality not proven (time/iteration limit).
    Feasible,
    /// Problem is infeasible — no solution exists.
    Infeasible,
    /// Problem is unbounded — objective can be driven to -∞ (minimization).
    Unbounded,
    /// Solver was interrupted before completing.
    Interrupted,
    /// Unknown status — solver encountered an unexpected condition.
    Unknown,
}

impl std::fmt::Display for SolutionStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SolutionStatus::Optimal => write!(f, "Optimal"),
            SolutionStatus::Feasible => write!(f, "Feasible"),
            SolutionStatus::Infeasible => write!(f, "Infeasible"),
            SolutionStatus::Unbounded => write!(f, "Unbounded"),
            SolutionStatus::Interrupted => write!(f, "Interrupted"),
            SolutionStatus::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Complete solution returned by the solver.
#[derive(Debug, Clone)]
pub struct SolverSolution {
    /// Termination status.
    pub status: SolutionStatus,
    /// Objective value at the solution (NaN if infeasible/unbounded).
    pub objective_value: f64,
    /// Variable values: `x[i]` is the value of variable `i`.
    pub variable_values: Vec<f64>,
    /// Shadow prices / dual values for constraints (if available).
    pub dual_values: Option<Vec<f64>>,
    /// Solver statistics.
    pub stats: SolverStats,
}

/// Runtime statistics collected during the solve.
#[derive(Debug, Clone, Default)]
pub struct SolverStats {
    /// Total wall-clock time.
    pub wall_time: Duration,
    /// Number of simplex iterations (if applicable).
    pub simplex_iterations: usize,
    /// Number of IPM iterations (if applicable).
    pub ipm_iterations: usize,
    /// Number of B&B nodes explored (if applicable).
    pub bb_nodes_explored: usize,
    /// Number of cuts generated (if applicable).
    pub cuts_generated: usize,
    /// Peak memory usage in bytes.
    pub peak_memory_bytes: usize,
}

impl SolverSolution {
    /// Create a solution indicating the problem is infeasible.
    pub fn infeasible(stats: SolverStats) -> Self {
        Self {
            status: SolutionStatus::Infeasible,
            objective_value: f64::NAN,
            variable_values: Vec::new(),
            dual_values: None,
            stats,
        }
    }

    /// Create a solution indicating the problem is unbounded.
    pub fn unbounded(stats: SolverStats) -> Self {
        Self {
            status: SolutionStatus::Unbounded,
            objective_value: f64::NEG_INFINITY,
            variable_values: Vec::new(),
            dual_values: None,
            stats,
        }
    }
}
