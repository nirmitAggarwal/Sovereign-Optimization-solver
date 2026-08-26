//! # Sovereign IPM
//!
//! Primal-Dual Interior-Point Method for continuous Linear Programming.
//!
//! Implements Mehrotra's predictor-corrector primal-dual path-following
//! algorithm for solving:
//! ```text
//!   minimize    c^T x
//!   subject to  A x = b,  l <= x <= u
//! ```

use sovereign_core::{ConstraintSense, Model, SolutionStatus, SolverError, SolverResult, SolverSolution, SolverStats};
use sovereign_linalg::cholesky::cholesky_factor;
use sovereign_linalg::dense::DenseMatrix;
use sovereign_sparse::{CscMatrix, TripletMatrix};
use std::time::Instant;

/// Configuration for the interior-point method.
#[derive(Debug, Clone)]
pub struct IpmConfig {
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Convergence tolerance for primal/dual residuals and duality gap.
    pub tolerance: f64,
    /// Centering parameter exponent (typically 3 for Mehrotra).
    pub centering_power: i32,
    /// Step fraction to boundary (e.g. 0.9995).
    pub step_fraction: f64,
    /// Diagonal regularization for Cholesky.
    pub regularization: f64,
}

impl Default for IpmConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            tolerance: 1e-7,
            centering_power: 3,
            step_fraction: 0.9995,
            regularization: 1e-12,
        }
    }
}

/// Interior-point solver for LP.
pub struct IpmSolver {
    model: Model,
    config: IpmConfig,
}

impl IpmSolver {
    /// Create a new IPM solver.
    pub fn new(model: Model, config: IpmConfig) -> Self {
        Self { model, config }
    }

    /// Solve the LP using the primal-dual interior-point method.
    pub fn solve(&self) -> SolverResult<SolverSolution> {
        let start = Instant::now();
        self.model.validate()?;

        let m = self.model.num_constraints();
        let n_orig = self.model.num_vars();

        if m == 0 {
            return Err(SolverError::EmptyModel);
        }

        // 1. Convert to standard equality form with slacks: A x = b, x >= 0 (and x <= ub if present)
        let (a, b, c, lb, ub, n_total) = self.build_standard_form()?;

        // Shift variables so that lower bounds are at 0: x_tilde = x - lb >= 0
        // A (x_tilde + lb) = b  =>  A x_tilde = b - A * lb = b_shift
        let mut b_shift = b.clone();
        for j in 0..n_total {
            if lb[j].is_finite() && lb[j].abs() > 1e-15 {
                let (start, end) = a.column_range(j);
                for k in start..end {
                    b_shift[a.row_indices[k]] -= a.values[k] * lb[j];
                }
            }
        }

        let mut u_shift = vec![f64::INFINITY; n_total];
        for j in 0..n_total {
            if ub[j].is_finite() && lb[j].is_finite() {
                u_shift[j] = ub[j] - lb[j];
            } else if ub[j].is_finite() {
                u_shift[j] = ub[j];
            }
        }

        // 2. Initial strictly positive interior point
        let mut x = vec![1.0f64; n_total];
        let mut z = vec![1.0f64; n_total];
        let mut y = vec![0.0f64; m];

        for j in 0..n_total {
            if u_shift[j].is_finite() {
                x[j] = (u_shift[j] / 2.0).max(0.1);
            } else {
                x[j] = 1.0;
            }
            z[j] = (c[j].abs()).max(1.0);
        }

        let mut iteration = 0;
        let mut status = SolutionStatus::Unknown;

        for iter in 0..self.config.max_iterations {
            iteration = iter + 1;

            // Compute complementarity gap mu = (x^T z) / n
            let mut gap = 0.0f64;
            for j in 0..n_total {
                gap += x[j] * z[j];
            }
            let mu = gap / n_total as f64;

            // Residuals
            // r_p = A * x - b_shift
            let ax = a.matvec(&x);
            let mut r_p = vec![0.0f64; m];
            for i in 0..m {
                r_p[i] = ax[i] - b_shift[i];
            }

            // r_d = A^T y + z - c
            let aty = a.transpose_matvec(&y);
            let mut r_d = vec![0.0f64; n_total];
            for j in 0..n_total {
                r_d[j] = aty[j] + z[j] - c[j];
            }

            let norm_rp = r_p.iter().fold(0.0f64, |acc, &val| acc.max(val.abs()));
            let norm_rd = r_d.iter().fold(0.0f64, |acc, &val| acc.max(val.abs()));
            let b_norm = b_shift.iter().fold(1.0f64, |acc, &val| acc.max(val.abs()));
            let c_norm = c.iter().fold(1.0f64, |acc, &val| acc.max(val.abs()));

            let rel_rp = norm_rp / b_norm;
            let rel_rd = norm_rd / c_norm;

            if rel_rp < self.config.tolerance && rel_rd < self.config.tolerance && mu < self.config.tolerance {
                status = SolutionStatus::Optimal;
                break;
            }

            // Diagonal scaling: Theta_j = x_j / z_j
            let mut theta = vec![0.0f64; n_total];
            for j in 0..n_total {
                theta[j] = (x[j] / z[j]).max(1e-15);
            }

            // Form normal equations matrix: M = A * Theta * A^T
            let mut m_mat = DenseMatrix::zeros(m, m);
            for j in 0..n_total {
                let (start, end) = a.column_range(j);
                let th = theta[j];
                for k1 in start..end {
                    let r1 = a.row_indices[k1];
                    let v1 = a.values[k1];
                    for k2 in start..end {
                        let r2 = a.row_indices[k2];
                        let v2 = a.values[k2];
                        *m_mat.get_mut(r1, r2) += v1 * th * v2;
                    }
                }
            }

            let chol = match cholesky_factor(&m_mat, self.config.regularization) {
                Ok(fact) => fact,
                Err(_) => match cholesky_factor(&m_mat, 1e-6) {
                    Ok(fact) => fact,
                    Err(e) => return Err(SolverError::NumericalInstability(format!("IPM Cholesky failed: {}", e))),
                },
            };

            // --- 1. Affine Predictor Step ---
            // v_aff = A^T y - c
            let mut v_aff = vec![0.0f64; n_total];
            for j in 0..n_total {
                v_aff[j] = aty[j] - c[j];
            }

            // rhs_y_aff = -r_p - A * Theta * v_aff = (b_shift - A*x) - A * Theta * v_aff
            let mut rhs_dy_aff = vec![0.0f64; m];
            for i in 0..m {
                rhs_dy_aff[i] = -r_p[i];
            }
            for j in 0..n_total {
                let (start, end) = a.column_range(j);
                let th_v = theta[j] * v_aff[j];
                for k in start..end {
                    rhs_dy_aff[a.row_indices[k]] -= a.values[k] * th_v;
                }
            }

            let dy_aff = chol.solve(&rhs_dy_aff);
            let at_dy_aff = a.transpose_matvec(&dy_aff);

            let mut dx_aff = vec![0.0f64; n_total];
            let mut dz_aff = vec![0.0f64; n_total];

            for j in 0..n_total {
                dx_aff[j] = theta[j] * (at_dy_aff[j] + v_aff[j]);
                dz_aff[j] = -z[j] - (z[j] / x[j]) * dx_aff[j];
            }

            // Affine step length
            let mut alpha_p_aff = 1.0f64;
            let mut alpha_d_aff = 1.0f64;

            for j in 0..n_total {
                if dx_aff[j] < 0.0 {
                    alpha_p_aff = alpha_p_aff.min(-x[j] / dx_aff[j]);
                }
                if dz_aff[j] < 0.0 {
                    alpha_d_aff = alpha_d_aff.min(-z[j] / dz_aff[j]);
                }
            }

            // Centering parameter sigma
            let mut gap_aff = 0.0f64;
            for j in 0..n_total {
                let x_new = x[j] + alpha_p_aff * dx_aff[j];
                let z_new = z[j] + alpha_d_aff * dz_aff[j];
                gap_aff += x_new * z_new;
            }
            let mu_aff = gap_aff / n_total as f64;
            let sigma = ((mu_aff / mu).clamp(0.0, 1.0)).powi(self.config.centering_power);

            // --- 2. Combined Predictor-Corrector Step ---
            // v_cor = A^T y - c + (sigma * mu - dx_aff * dz_aff) / x
            let mut v_cor = vec![0.0f64; n_total];
            for j in 0..n_total {
                v_cor[j] = aty[j] - c[j] + (sigma * mu - dx_aff[j] * dz_aff[j]) / x[j];
            }

            let mut rhs_dy_cor = vec![0.0f64; m];
            for i in 0..m {
                rhs_dy_cor[i] = -r_p[i];
            }
            for j in 0..n_total {
                let (start, end) = a.column_range(j);
                let th_v = theta[j] * v_cor[j];
                for k in start..end {
                    rhs_dy_cor[a.row_indices[k]] -= a.values[k] * th_v;
                }
            }

            let dy = chol.solve(&rhs_dy_cor);
            let at_dy = a.transpose_matvec(&dy);

            let mut dx = vec![0.0f64; n_total];
            let mut dz = vec![0.0f64; n_total];

            for j in 0..n_total {
                dx[j] = theta[j] * (at_dy[j] + v_cor[j]);
                dz[j] = -z[j] - (z[j] / x[j]) * dx[j] + (sigma * mu - dx_aff[j] * dz_aff[j]) / x[j];
            }

            // Fraction-to-boundary step lengths
            let tau = self.config.step_fraction;
            let mut alpha_p = 1.0f64;
            let mut alpha_d = 1.0f64;

            for j in 0..n_total {
                if dx[j] < 0.0 {
                    alpha_p = alpha_p.min(-tau * x[j] / dx[j]);
                }
                if dz[j] < 0.0 {
                    alpha_d = alpha_d.min(-tau * z[j] / dz[j]);
                }
            }

            // Update iterates
            for j in 0..n_total {
                x[j] += alpha_p * dx[j];
                z[j] += alpha_d * dz[j];
            }
            for i in 0..m {
                y[i] += alpha_d * dy[i];
            }
        }

        let elapsed = start.elapsed();
        if status == SolutionStatus::Unknown {
            status = if iteration >= self.config.max_iterations {
                SolutionStatus::Feasible
            } else {
                SolutionStatus::Optimal
            };
        }

        // Shift x back to original variable space
        let mut full_x = vec![0.0f64; n_total];
        for j in 0..n_total {
            let base = if lb[j].is_finite() { lb[j] } else { 0.0 };
            full_x[j] = x[j] + base;
        }

        let orig_x: Vec<f64> = full_x[..n_orig].iter().zip(self.model.variables.iter())
            .map(|(&val, var)| val.clamp(var.lower, var.upper))
            .collect();

        let mut obj = self.model.objective.constant;
        for (j, &c_j) in self.model.objective.coefficients.iter().enumerate() {
            if j < orig_x.len() {
                obj += c_j * orig_x[j];
            }
        }

        Ok(SolverSolution {
            status,
            objective_value: obj,
            variable_values: orig_x,
            dual_values: Some(y),
            stats: SolverStats {
                wall_time: elapsed,
                ipm_iterations: iteration,
                ..Default::default()
            },
        })
    }

    /// Build standard equality form A x = b with slacks.
    fn build_standard_form(&self) -> SolverResult<(CscMatrix, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, usize)> {
        let m = self.model.num_constraints();
        let n_orig = self.model.num_vars();

        let mut slack_cols = Vec::new();
        let mut b = Vec::with_capacity(m);

        for (i, con) in self.model.constraints.iter().enumerate() {
            let rhs = con.rhs;
            b.push(rhs);
            match con.sense {
                ConstraintSense::LessEqual => {
                    slack_cols.push((i, 1.0)); // +1 slack
                }
                ConstraintSense::GreaterEqual => {
                    slack_cols.push((i, -1.0)); // -1 surplus
                }
                ConstraintSense::Equal => {}
            }
        }

        let n_total = n_orig + slack_cols.len();
        let mut triplets = TripletMatrix::new(m, n_total);

        // Copy structural matrix entries
        for &(r, c, val) in &self.model.triplets {
            if r < m && c < n_orig && val.abs() > 1e-15 {
                triplets.push(r, c, val);
            }
        }

        // Copy slack/surplus columns
        for (offset, &(r, sign)) in slack_cols.iter().enumerate() {
            triplets.push(r, n_orig + offset, sign);
        }

        let a = triplets.to_csc(1e-15);

        // Costs (minimization)
        let eff_costs = self.model.objective.effective_costs();
        let mut c = vec![0.0f64; n_total];
        for j in 0..n_orig {
            c[j] = eff_costs[j];
        }

        // Bounds
        let mut lb = vec![0.0f64; n_total];
        let mut ub = vec![f64::INFINITY; n_total];
        for j in 0..n_orig {
            lb[j] = self.model.variables[j].lower;
            ub[j] = self.model.variables[j].upper;
        }
        for j in n_orig..n_total {
            lb[j] = 0.0;
            ub[j] = f64::INFINITY;
        }

        Ok((a, b, c, lb, ub, n_total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_core::{Constraint, OptimizationSense, Variable};

    #[test]
    fn test_ipm_basic() {
        // min -x1 - 2 x2
        // s.t. x1 + x2 <= 4
        //      2 x1 + x2 <= 6
        //      x1, x2 >= 0
        // Optimal: x1 = 0, x2 = 4, obj = -8.
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
        model.set_objective_coeff(0, -1.0);
        model.set_objective_coeff(1, -2.0);
        model.add_constraint(Constraint::less_equal("c1", 4.0));
        model.add_constraint(Constraint::less_equal("c2", 6.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(0, 1, 1.0);
        model.set_coefficient(1, 0, 2.0);
        model.set_coefficient(1, 1, 1.0);

        let config = IpmConfig::default();
        let solver = IpmSolver::new(model, config);
        let result = solver.solve().unwrap();

        assert!(matches!(result.status, SolutionStatus::Optimal));
        assert!((result.objective_value - (-8.0)).abs() < 1e-3);
        assert!((result.variable_values[0] - 0.0).abs() < 1e-3);
        assert!((result.variable_values[1] - 4.0).abs() < 1e-3);
    }
}
