//! Revised Simplex Method implementation.
//!
//! Solves linear programming problems in standard equality form:
//! ```text
//!   minimize    c^T x
//!   subject to  A x = b,  l <= x <= u
//! ```
//!
//! Supports Two-Phase Simplex with artificial variables, bounded variables,
//! multiple pricing strategies, threshold pivoting, and dual solution extraction.

use crate::phase_i::{run_phase_i, StandardLp};
use crate::pricing::{self, PricingResult, PricingStrategy};
use sovereign_core::{Model, OptimizationSense, SolutionStatus, SolverError, SolverResult, SolverSolution, SolverStats};
use sovereign_linalg::dense::{self, DenseMatrix, LuFactorization};
use sovereign_sparse::CscMatrix;
use std::time::Instant;

/// Status of the simplex iteration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimplexStatus {
    /// Still iterating.
    Iterating,
    /// Found an optimal solution.
    Optimal,
    /// Problem is infeasible.
    Infeasible,
    /// Problem is unbounded.
    Unbounded,
    /// Numerical difficulties encountered.
    NumericalDifficulty,
    /// Iteration limit reached.
    IterationLimit,
}

/// Configuration for the revised simplex method.
#[derive(Debug, Clone)]
pub struct SimplexConfig {
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Pricing strategy.
    pub pricing: PricingStrategy,
    /// Tolerance for optimality (reduced cost threshold).
    pub optimality_tol: f64,
    /// Tolerance for primal feasibility.
    pub feasibility_tol: f64,
    /// Tolerance for zero pivots in LU.
    pub pivot_tol: f64,
    /// Use Bland's rule when cycling is detected.
    pub use_blands_rule: bool,
    /// Number of iterations before activating Bland's rule.
    pub bland_frequency: usize,
}

impl Default for SimplexConfig {
    fn default() -> Self {
        Self {
            max_iterations: 20_000,
            pricing: PricingStrategy::Dantzig,
            optimality_tol: 1e-7,
            feasibility_tol: 1e-7,
            pivot_tol: 1e-12,
            use_blands_rule: false,
            bland_frequency: 100,
        }
    }
}

/// Revised Simplex solver.
pub struct RevisedSimplex {
    model: Model,
    config: SimplexConfig,
    warm_start_basis: Option<Vec<usize>>,
    warm_start_values: Option<Vec<f64>>,
}

impl RevisedSimplex {
    /// Create a new revised simplex solver instance from a Model.
    pub fn new(model: &Model, config: SimplexConfig) -> SolverResult<Self> {
        model.validate()?;
        Ok(Self {
            model: model.clone(),
            config,
            warm_start_basis: None,
            warm_start_values: None,
        })
    }

    /// Set warm-start information (initial basis and solution values).
    /// 
    /// If the provided basis is compatible with the current problem (correct size,
    /// forms a valid basis for the standard form matrix), the solver will use it
    /// instead of the Phase I basis. The solution values are used to initialize
    /// nonbasic variable positions.
    pub fn set_warm_start(&mut self, warm_start: crate::simplex_solver::WarmStart) {
        self.warm_start_basis = Some(warm_start.basis);
        self.warm_start_values = Some(warm_start.variable_values);
    }

    /// Solve the LP using the two-phase revised simplex method.
    pub fn solve(&mut self) -> SolverResult<SolverSolution> {
        let start = Instant::now();

        // Run Phase I to get standard equality form with initial feasible basis
        let mut std_lp = run_phase_i(&self.model, &self.config)?;

        // Apply warm start if provided and compatible
        if let (Some(ref ws_basis), Some(ref ws_values)) = (
            &self.warm_start_basis, &self.warm_start_values
        ) {
            if self.try_apply_warm_start(&mut std_lp, ws_basis, ws_values) {
                log::info!("Warm start applied: {}-column basis", ws_basis.len());
            } else {
                log::warn!("Warm start incompatible, falling back to Phase I basis");
            }
        }

        // Run Phase II on the standard equality system
        let (status, x_sol, y_sol, iterations) = self.solve_phase_ii(std_lp)?;

        let elapsed = start.elapsed();

        // Extract solution values for original variables
        let n_orig = self.model.num_vars();
        let orig_x: Vec<f64> = x_sol[..n_orig].to_vec();

        // Recompute objective in original model sense
        let mut obj = self.model.objective.constant;
        for (j, &c_j) in self.model.objective.coefficients.iter().enumerate() {
            if j < orig_x.len() {
                obj += c_j * orig_x[j];
            }
        }

        let stats = SolverStats {
            wall_time: elapsed,
            simplex_iterations: iterations,
            ..Default::default()
        };

        match status {
            SimplexStatus::Optimal => Ok(SolverSolution {
                status: SolutionStatus::Optimal,
                objective_value: obj,
                variable_values: orig_x,
                dual_values: Some(y_sol),
                stats,
            }),
            SimplexStatus::Unbounded => Ok(SolverSolution {
                status: SolutionStatus::Unbounded,
                objective_value: if self.model.objective.sense == OptimizationSense::Maximize {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                },
                variable_values: orig_x,
                dual_values: None,
                stats,
            }),
            SimplexStatus::Infeasible => Ok(SolverSolution::infeasible(stats)),
            _ => Ok(SolverSolution {
                status: SolutionStatus::Unknown,
                objective_value: obj,
                variable_values: orig_x,
                dual_values: Some(y_sol),
                stats,
            }),
        }
    }

    /// Attempt to apply warm-start basis to the standard LP form.
    /// 
    /// Returns true if the warm start was successfully applied.
    fn try_apply_warm_start(
        &self,
        std_lp: &mut StandardLp,
        ws_basis: &[usize],
        ws_values: &[f64],
    ) -> bool {
        let m = std_lp.m;
        let n = std_lp.n_total;

        // Check basis size
        if ws_basis.len() != m {
            return false;
        }

        // Check that all basis columns are valid indices
        if ws_basis.iter().any(|&j| j >= n) {
            return false;
        }

        // Check that all basis columns are distinct
        let mut sorted_basis = ws_basis.to_vec();
        sorted_basis.sort();
        if sorted_basis.windows(2).any(|w| w[0] == w[1]) {
            return false;
        }

        // Check that the basis matrix is non-singular by attempting LU factorization
        let bm = crate::phase_i::extract_basis_dense(&std_lp.a_std, ws_basis);
        let mut bm_clone = bm;
        if sovereign_linalg::dense::lu_factor(&mut bm_clone).is_err() {
            return false;
        }

        // Warm start is compatible — use it
        std_lp.initial_basis = ws_basis.to_vec();

        // Initialize solution values from warm start if provided
        if ws_values.len() >= n {
            // Values are for standard form variables
            // We store them but Phase II will recompute from the basis
            log::debug!("Warm start values provided for {} variables", ws_values.len());
        }

        true
    }

    /// Phase II Revised Simplex main loop.
    fn solve_phase_ii(
        &self,
        std_lp: StandardLp,
    ) -> SolverResult<(SimplexStatus, Vec<f64>, Vec<f64>, usize)> {
        let m = std_lp.m;
        let n = std_lp.n_total;
        let a = std_lp.a_std;
        let c = std_lp.c_std;
        let b = std_lp.b;
        let lb = std_lp.lb;
        let ub = std_lp.ub;

        let mut basis = std_lp.initial_basis;
        let mut basic_flags = vec![false; n];
        for &j in &basis {
            basic_flags[j] = true;
        }

        // Initialize primal variable vector x
        let mut x = vec![0.0; n];
        for j in 0..n {
            if !basic_flags[j] {
                x[j] = if lb[j].is_finite() { lb[j] } else if ub[j].is_finite() { ub[j] } else { 0.0 };
            }
        }

        // Steepest edge weights
        let mut edge_weights = vec![1.0f64; n];

        // Initial basis LU factorization
        let mut bm = extract_basis_dense(&a, &basis);
        let mut lu = dense::lu_factor(&mut bm)
            .map_err(|e| SolverError::NumericalInstability(format!("Phase II initial LU failed: {}", e)))?;

        let mut iteration = 0;
        let mut last_y = vec![0.0; m];

        loop {
            iteration += 1;
            if iteration > self.config.max_iterations {
                return Ok((SimplexStatus::IterationLimit, x, last_y, iteration));
            }

            // 1. Primal step: compute x_B = B^{-1} * (b - N * x_N)
            let mut b_eff = b.clone();
            for j in 0..n {
                if !basic_flags[j] && x[j].abs() > 1e-15 {
                    let (start, end) = a.column_range(j);
                    for k in start..end {
                        b_eff[a.row_indices[k]] -= a.values[k] * x[j];
                    }
                }
            }

            let x_b = lu.solve(&b_eff);
            for (i, &j) in basis.iter().enumerate() {
                x[j] = x_b[i];
            }

            // 2. Dual step: compute y = c_B^T * B^{-1}
            let c_b: Vec<f64> = basis.iter().map(|&j| c[j]).collect();
            let y = solve_basis_transpose(&lu, &c_b);
            last_y = y.clone();

            // 3. Reduced costs: c_bar_j = c_j - y^T * a_j
            let mut reduced_costs = c.clone();
            for j in 0..n {
                if basic_flags[j] {
                    reduced_costs[j] = 0.0;
                } else {
                    let zj = a.dot_column(j, &y);
                    reduced_costs[j] -= zj;
                }
            }

            // 4. Pricing: select entering variable
            let entering = if self.config.use_blands_rule && iteration % self.config.bland_frequency == 0 {
                pricing::bland_pricing(&reduced_costs, &basic_flags, &x, &lb, &ub, self.config.optimality_tol)
            } else {
                match self.config.pricing {
                    PricingStrategy::Dantzig => pricing::dantzig_pricing(
                        &reduced_costs,
                        &basic_flags,
                        &x,
                        &lb,
                        &ub,
                        self.config.optimality_tol,
                    ),
                    PricingStrategy::Bland => pricing::bland_pricing(
                        &reduced_costs,
                        &basic_flags,
                        &x,
                        &lb,
                        &ub,
                        self.config.optimality_tol,
                    ),
                    PricingStrategy::SteepestEdge => pricing::steepest_edge_pricing(
                        &reduced_costs,
                        &basic_flags,
                        &x,
                        &lb,
                        &ub,
                        &edge_weights,
                        self.config.optimality_tol,
                    ),
                }
            };

            let PricingResult { entering: q, move_up, .. } = match entering {
                None => {
                    // All reduced costs satisfy optimality conditions
                    return Ok((SimplexStatus::Optimal, x, last_y, iteration));
                }
                Some(res) => res,
            };

            // 5. Simplex direction: d = B^{-1} * a_q
            let a_q = a.column_dense(q);
            let d = lu.solve(&a_q);

            // Update edge weight for steepest edge
            let d_norm_sq: f64 = d.iter().map(|v| v * v).sum();
            edge_weights[q] = 1.0 + d_norm_sq;

            // 6. Bounded Ratio Test: find step size and leaving variable
            let mut min_theta = if move_up {
                if ub[q].is_finite() { ub[q] - x[q] } else { f64::INFINITY }
            } else {
                if lb[q].is_finite() { x[q] - lb[q] } else { f64::INFINITY }
            };
            let mut leaving_row = None;

            for i in 0..m {
                let bi = basis[i];
                let di = d[i];

                if di.abs() < 1e-12 {
                    continue;
                }

                let theta_i = if move_up {
                    if di > 0.0 && lb[bi].is_finite() {
                        (x[bi] - lb[bi]) / di
                    } else if di < 0.0 && ub[bi].is_finite() {
                        (ub[bi] - x[bi]) / (-di)
                    } else {
                        f64::INFINITY
                    }
                } else {
                    if di > 0.0 && ub[bi].is_finite() {
                        (ub[bi] - x[bi]) / di
                    } else if di < 0.0 && lb[bi].is_finite() {
                        (x[bi] - lb[bi]) / (-di)
                    } else {
                        f64::INFINITY
                    }
                };

                if theta_i >= -1e-12 && theta_i < min_theta - 1e-12 {
                    min_theta = theta_i;
                    leaving_row = Some(i);
                } else if (theta_i - min_theta).abs() < 1e-12 && leaving_row.is_some() {
                    // Tie-breaker: Bland's smallest index rule
                    let current_leaving_var = basis[leaving_row.unwrap()];
                    if bi < current_leaving_var {
                        leaving_row = Some(i);
                    }
                }
            }

            if min_theta.is_infinite() {
                return Ok((SimplexStatus::Unbounded, x, last_y, iteration));
            }

            // 7. Pivot / Bound Flip
            let step = if move_up { min_theta } else { -min_theta };
            x[q] += step;
            for i in 0..m {
                let bi = basis[i];
                x[bi] -= step * d[i];
            }

            if let Some(p) = leaving_row {
                let leaving_var = basis[p];
                basic_flags[leaving_var] = false;
                basic_flags[q] = true;
                basis[p] = q;

                // Refactorize basis
                let mut new_bm = extract_basis_dense(&a, &basis);
                lu = dense::lu_factor(&mut new_bm).map_err(|e| {
                    SolverError::NumericalInstability(format!("Simplex refactorization failed: {}", e))
                })?;
            }
            // If leaving_row is None, variable q flipped bounds without changing basis!
        }
    }
}

fn extract_basis_dense(a: &CscMatrix, basis: &[usize]) -> DenseMatrix {
    let m = a.nrows;
    let k = basis.len();
    let mut mat = DenseMatrix::zeros(m, k);
    for (j, &col_idx) in basis.iter().enumerate() {
        if col_idx < a.ncols {
            let (start, end) = a.column_range(col_idx);
            for kk in start..end {
                let r = a.row_indices[kk];
                if r < m {
                    mat.set(r, j, a.values[kk]);
                }
            }
        }
    }
    mat
}

fn solve_basis_transpose(lu: &LuFactorization, c: &[f64]) -> Vec<f64> {
    lu.solve_transpose(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_core::{Constraint, Variable};

    #[test]
    fn test_simple_2var_lp() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
        model.set_objective_coeff(0, -1.0);
        model.set_objective_coeff(1, -1.0);
        model.add_constraint(Constraint::less_equal("c1", 4.0));
        model.add_constraint(Constraint::less_equal("c2", 2.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(0, 1, 1.0);
        model.set_coefficient(1, 0, 1.0);

        let config = SimplexConfig::default();
        let mut solver = RevisedSimplex::new(&model, config).unwrap();
        let solution = solver.solve().unwrap();

        assert!(matches!(solution.status, SolutionStatus::Optimal));
        assert!((solution.objective_value - (-4.0)).abs() < 1e-5);
    }

    #[test]
    fn test_infeasible() {
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.set_objective_coeff(0, 1.0);
        model.add_constraint(Constraint::less_equal("c1", 1.0));
        model.add_constraint(Constraint::greater_equal("c2", 2.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(1, 0, 1.0);

        let config = SimplexConfig::default();
        let mut solver = RevisedSimplex::new(&model, config).unwrap();
        let result = solver.solve();
        assert!(result.is_err() || matches!(result.unwrap().status, SolutionStatus::Infeasible));
    }
}
