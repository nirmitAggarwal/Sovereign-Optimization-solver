//! # Sovereign QP
//!
//! Convex Quadratic Programming solver using Primal-Dual Interior-Point Method.
//!
//! Solves problems of the form:
//! ```text
//!   minimize    ½ x^T Q x + c^T x
//!   subject to  A x = b,  l <= x <= u
//! ```
//!
//! where Q is a symmetric positive semi-definite matrix.
//! Solves the KKT / Schur complement system via Cholesky factorizations.

use sovereign_core::{ConstraintSense, Model, SolutionStatus, SolverError, SolverResult, SolverSolution, SolverStats};
use sovereign_linalg::cholesky::cholesky_factor;
use sovereign_linalg::dense::DenseMatrix;
use sovereign_sparse::{CscMatrix, TripletMatrix};
use std::time::Instant;

/// Configuration for the QP solver.
#[derive(Debug, Clone)]
pub struct QpConfig {
    /// Maximum number of IPM iterations.
    pub max_iterations: usize,
    /// Convergence tolerance.
    pub tolerance: f64,
    /// Centering power (Mehrotra predictor-corrector).
    pub centering_power: i32,
    /// Fraction-to-boundary step scale.
    pub step_fraction: f64,
    /// Cholesky diagonal regularization.
    pub regularization: f64,
}

impl Default for QpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 150,
            tolerance: 1e-7,
            centering_power: 3,
            step_fraction: 0.9995,
            regularization: 1e-12,
        }
    }
}

/// Quadratic objective data.
#[derive(Debug, Clone, Default)]
pub struct QuadraticObjective {
    /// Q matrix in triplet form (row, col, value).
    pub q_triplets: Vec<(usize, usize, f64)>,
}

/// Quadratic programming solver.
pub struct QpSolver {
    model: Model,
    quadratic: QuadraticObjective,
    config: QpConfig,
}

impl QpSolver {
    /// Create a new QP solver.
    pub fn new(model: Model, quadratic: QuadraticObjective, config: QpConfig) -> Self {
        Self { model, quadratic, config }
    }

    /// Solve the QP using the primal-dual interior-point method.
    pub fn solve(&self) -> SolverResult<SolverSolution> {
        let start = Instant::now();
        self.model.validate()?;

        let m = self.model.num_constraints();
        let n_orig = self.model.num_vars();

        if m == 0 && n_orig == 0 {
            return Err(SolverError::EmptyModel);
        }

        // Build standard form A x = b with slacks
        let (a, b, c, lb, _ub, n_total) = self.build_standard_form()?;

        // Build full Q matrix (n_total x n_total)
        let mut q_mat = DenseMatrix::zeros(n_total, n_total);
        // From model.quadratic_triplets and self.quadratic.q_triplets
        for &(r, col, val) in self.model.quadratic_triplets.iter().chain(self.quadratic.q_triplets.iter()) {
            if r < n_orig && col < n_orig {
                *q_mat.get_mut(r, col) += val;
                if r != col {
                    *q_mat.get_mut(col, r) += val; // Symmetric positive semi-definite
                }
            }
        }

        // Shift lower bounds to 0
        let mut b_shift = b.clone();
        for j in 0..n_total {
            if lb[j].is_finite() && lb[j].abs() > 1e-15 {
                let (st, en) = a.column_range(j);
                for k in st..en {
                    b_shift[a.row_indices[k]] -= a.values[k] * lb[j];
                }
            }
        }

        // Initial interior point
        let mut x = vec![1.0f64; n_total];
        let mut z = vec![1.0f64; n_total];
        let mut y = vec![0.0f64; m];

        for j in 0..n_total {
            z[j] = (c[j].abs()).max(1.0);
        }

        let mut iteration = 0;
        let mut status = SolutionStatus::Unknown;

        for iter in 0..self.config.max_iterations {
            iteration = iter + 1;

            let gap: f64 = x.iter().zip(z.iter()).map(|(xj, zj)| xj * zj).sum();
            let mu = gap / n_total as f64;

            // Residuals
            // r_p = A x - b_shift
            let ax = a.matvec(&x);
            let mut r_p = vec![0.0f64; m];
            for i in 0..m {
                r_p[i] = ax[i] - b_shift[i];
            }

            // r_d = Q x + c - A^T y - z
            let qx = q_mat.matvec(&x);
            let aty = a.transpose_matvec(&y);
            let mut r_d = vec![0.0f64; n_total];
            for j in 0..n_total {
                r_d[j] = qx[j] + c[j] - aty[j] - z[j];
            }

            let norm_rp = r_p.iter().fold(0.0f64, |acc, &val| acc.max(val.abs()));
            let norm_rd = r_d.iter().fold(0.0f64, |acc, &val| acc.max(val.abs()));
            let b_norm = b_shift.iter().fold(1.0f64, |acc, &val| acc.max(val.abs()));
            let c_norm = c.iter().fold(1.0f64, |acc, &val| acc.max(val.abs()));

            if (norm_rp / b_norm) < self.config.tolerance && (norm_rd / c_norm) < self.config.tolerance && mu < self.config.tolerance {
                status = SolutionStatus::Optimal;
                break;
            }

            // Form H = Q + diag(z_j / x_j)
            let mut h_mat = q_mat.clone();
            for j in 0..n_total {
                let diag_add = (z[j] / x[j]).max(1e-12);
                *h_mat.get_mut(j, j) += diag_add;
            }

            let chol_h = match cholesky_factor(&h_mat, self.config.regularization) {
                Ok(fact) => fact,
                Err(_) => match cholesky_factor(&h_mat, 1e-6) {
                    Ok(fact) => fact,
                    Err(e) => return Err(SolverError::NumericalInstability(format!("QP Cholesky H failed: {}", e))),
                },
            };

            // Form Schur complement M = A * H^{-1} * A^T
            // Compute H_inv_AT by solving H * col = A_row^T for each row of A
            let mut h_inv_at = DenseMatrix::zeros(n_total, m);
            for i in 0..m {
                let mut a_row = vec![0.0f64; n_total];
                for j in 0..n_total {
                    let (st, en) = a.column_range(j);
                    for k in st..en {
                        if a.row_indices[k] == i {
                            a_row[j] = a.values[k];
                        }
                    }
                }
                let sol = chol_h.solve(&a_row);
                for j in 0..n_total {
                    h_inv_at.set(j, i, sol[j]);
                }
            }

            // M = A * (H^{-1} A^T)
            let mut m_mat = DenseMatrix::zeros(m, m);
            for i in 0..m {
                for k in 0..m {
                    let mut sum = 0.0f64;
                    for j in 0..n_total {
                        let (st, en) = a.column_range(j);
                        for kk in st..en {
                            if a.row_indices[kk] == i {
                                sum += a.values[kk] * h_inv_at.get(j, k);
                            }
                        }
                    }
                    m_mat.set(i, k, sum);
                }
            }

            let chol_m = match cholesky_factor(&m_mat, self.config.regularization) {
                Ok(fact) => fact,
                Err(_) => match cholesky_factor(&m_mat, 1e-6) {
                    Ok(fact) => fact,
                    Err(e) => return Err(SolverError::NumericalInstability(format!("QP Cholesky M failed: {}", e))),
                },
            };

            // --- 1. Affine Predictor Step ---
            let mut rhs_x_aff = vec![0.0f64; n_total];
            for j in 0..n_total {
                rhs_x_aff[j] = -r_d[j] - z[j];
            }

            let h_inv_rhs_aff = chol_h.solve(&rhs_x_aff);
            let ah_inv_aff = a.matvec(&h_inv_rhs_aff);

            let mut rhs_y_aff = vec![0.0f64; m];
            for i in 0..m {
                rhs_y_aff[i] = -r_p[i] - ah_inv_aff[i];
            }

            let dy_aff = chol_m.solve(&rhs_y_aff);
            let at_dy_aff = a.transpose_matvec(&dy_aff);

            let mut rhs_x_full_aff = vec![0.0f64; n_total];
            for j in 0..n_total {
                rhs_x_full_aff[j] = rhs_x_aff[j] + at_dy_aff[j];
            }

            let dx_aff = chol_h.solve(&rhs_x_full_aff);
            let mut dz_aff = vec![0.0f64; n_total];
            for j in 0..n_total {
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
            let mut rhs_x_cor = vec![0.0f64; n_total];
            for j in 0..n_total {
                rhs_x_cor[j] = -r_d[j] - z[j] + (sigma * mu - dx_aff[j] * dz_aff[j]) / x[j];
            }

            let h_inv_rhs_cor = chol_h.solve(&rhs_x_cor);
            let ah_inv_cor = a.matvec(&h_inv_rhs_cor);

            let mut rhs_y_cor = vec![0.0f64; m];
            for i in 0..m {
                rhs_y_cor[i] = -r_p[i] - ah_inv_cor[i];
            }

            let dy = chol_m.solve(&rhs_y_cor);
            let at_dy = a.transpose_matvec(&dy);

            let mut rhs_x_full_cor = vec![0.0f64; n_total];
            for j in 0..n_total {
                rhs_x_full_cor[j] = rhs_x_cor[j] + at_dy[j];
            }

            let dx = chol_h.solve(&rhs_x_full_cor);
            let mut dz = vec![0.0f64; n_total];
            for j in 0..n_total {
                dz[j] = -z[j] - (z[j] / x[j]) * dx[j] + (sigma * mu - dx_aff[j] * dz_aff[j]) / x[j];
            }

            // Fraction to boundary step length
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

        // Shift variables back
        let mut full_x = vec![0.0f64; n_total];
        for j in 0..n_total {
            let base = if lb[j].is_finite() { lb[j] } else { 0.0 };
            full_x[j] = x[j] + base;
        }

        let orig_x: Vec<f64> = full_x[..n_orig].iter().zip(self.model.variables.iter())
            .map(|(&val, var)| val.clamp(var.lower, var.upper))
            .collect();

        // Calculate quadratic objective 1/2 x^T Q x + c^T x + constant
        let mut obj = self.model.objective.constant;
        for (j, &c_j) in self.model.objective.coefficients.iter().enumerate() {
            if j < orig_x.len() {
                obj += c_j * orig_x[j];
            }
        }

        for &(r, col, val) in self.model.quadratic_triplets.iter().chain(self.quadratic.q_triplets.iter()) {
            if r < orig_x.len() && col < orig_x.len() {
                if r == col {
                    obj += 0.5 * val * orig_x[r] * orig_x[r];
                } else {
                    obj += val * orig_x[r] * orig_x[col];
                }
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

        // Costs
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
    fn test_convex_qp_basic() {
        // min 1/2 (x1^2 + x2^2)
        // s.t. x1 + x2 >= 2
        //      x1, x2 >= 0
        // Optimal: x1 = 1, x2 = 1, obj = 1/2(1 + 1) = 1.0.
        let mut model = Model::new(OptimizationSense::Minimize);
        model.add_variable(Variable::continuous("x1").with_bounds(0.0, f64::INFINITY));
        model.add_variable(Variable::continuous("x2").with_bounds(0.0, f64::INFINITY));
        model.add_constraint(Constraint::greater_equal("c1", 2.0));
        model.set_coefficient(0, 0, 1.0);
        model.set_coefficient(0, 1, 1.0);

        let qp = QuadraticObjective {
            q_triplets: vec![(0, 0, 1.0), (1, 1, 1.0)],
        };

        let config = QpConfig::default();
        let solver = QpSolver::new(model, qp, config);
        let sol = solver.solve().unwrap();

        assert!(matches!(sol.status, SolutionStatus::Optimal));
        assert!((sol.objective_value - 1.0).abs() < 1e-3);
        assert!((sol.variable_values[0] - 1.0).abs() < 1e-3);
        assert!((sol.variable_values[1] - 1.0).abs() < 1e-3);
    }
}
