//! Dual Simplex Method.
//!
//! Maintains dual feasibility while iteratively resolving primal infeasibilities.
//! Used for warm-starts after branching in Branch-and-Bound and after adding cutting planes.

use sovereign_core::{SolutionStatus, SolverError, SolverResult, SolverSolution, SolverStats};
use sovereign_linalg::dense::{self, DenseMatrix, LuFactorization};
use sovereign_sparse::CscMatrix;
use std::time::Instant;

/// Configuration for the dual simplex method.
#[derive(Debug, Clone)]
pub struct DualSimplexConfig {
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Primal feasibility tolerance.
    pub feasibility_tol: f64,
    /// Dual feasibility tolerance.
    pub optimality_tol: f64,
    /// Pivot tolerance.
    pub pivot_tol: f64,
}

impl Default for DualSimplexConfig {
    fn default() -> Self {
        Self {
            max_iterations: 20_000,
            feasibility_tol: 1e-7,
            optimality_tol: 1e-7,
            pivot_tol: 1e-12,
        }
    }
}

/// Dual Simplex solver.
pub struct DualSimplex {
    m: usize,
    n: usize,
    a: CscMatrix,
    c: Vec<f64>,
    b: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    basis: Vec<usize>,
    basic_flags: Vec<bool>,
    lu: Option<LuFactorization>,
    iteration: usize,
    config: DualSimplexConfig,
}

impl DualSimplex {
    /// Create a new dual simplex solver with a given dual feasible basis.
    pub fn new(
        a: CscMatrix,
        c: Vec<f64>,
        b: Vec<f64>,
        lb: Vec<f64>,
        ub: Vec<f64>,
        basis: Vec<usize>,
        config: DualSimplexConfig,
    ) -> SolverResult<Self> {
        let m = a.nrows;
        let n = a.ncols;

        let mut basic_flags = vec![false; n];
        for &j in &basis {
            if j < n {
                basic_flags[j] = true;
            }
        }

        let mut solver = Self {
            m,
            n,
            a,
            c,
            b,
            lb,
            ub,
            basis,
            basic_flags,
            lu: None,
            iteration: 0,
            config,
        };

        solver.update_basis_factorization()?;
        Ok(solver)
    }

    /// Solve using the dual simplex method.
    pub fn solve(&mut self) -> SolverResult<SolverSolution> {
        let start = Instant::now();

        // Nonbasic variable values
        let mut x = vec![0.0; self.n];
        for j in 0..self.n {
            if !self.basic_flags[j] {
                x[j] = if self.lb[j].is_finite() { self.lb[j] } else { 0.0 };
            }
        }

        loop {
            self.iteration += 1;
            if self.iteration > self.config.max_iterations {
                return Ok(SolverSolution {
                    status: SolutionStatus::Unknown,
                    objective_value: f64::NAN,
                    variable_values: x,
                    dual_values: None,
                    stats: SolverStats {
                        wall_time: start.elapsed(),
                        simplex_iterations: self.iteration,
                        ..Default::default()
                    },
                });
            }

            // 1. Compute primal basic solution: x_B = B^{-1} * (b - N * x_N)
            let mut b_eff = self.b.clone();
            for j in 0..self.n {
                if !self.basic_flags[j] && x[j].abs() > 1e-15 {
                    let (start, end) = self.a.column_range(j);
                    for k in start..end {
                        b_eff[self.a.row_indices[k]] -= self.a.values[k] * x[j];
                    }
                }
            }

            let x_b = self.solve_basis(&b_eff);
            for (i, &j) in self.basis.iter().enumerate() {
                x[j] = x_b[i];
            }

            // 2. Dual values: y = c_B^T * B^{-1}
            let c_b: Vec<f64> = self.basis.iter().map(|&j| self.c[j]).collect();
            let y = self.solve_basis_transpose(&c_b);

            // 3. Find most infeasible basic variable (leaving variable)
            let infeas = self.find_most_infeasible_row(&x);

            match infeas {
                None => {
                    // All basic variables are primal feasible -> Optimal!
                    let obj: f64 = self.c.iter().zip(x.iter()).map(|(ci, xi)| ci * xi).sum();
                    return Ok(SolverSolution {
                        status: SolutionStatus::Optimal,
                        objective_value: obj,
                        variable_values: x,
                        dual_values: Some(y),
                        stats: SolverStats {
                            wall_time: start.elapsed(),
                            simplex_iterations: self.iteration,
                            ..Default::default()
                        },
                    });
                }
                Some((leaving_row, violates_lower)) => {
                    let leaving_var = self.basis[leaving_row];

                    // 4. Compute dual row: v = e_p^T * B^{-1}
                    let mut e_p = vec![0.0; self.m];
                    e_p[leaving_row] = 1.0;
                    let v = self.solve_basis_transpose(&e_p);

                    // 5. Dual ratio test: find entering variable
                    let entering = self.dual_ratio_test(&v, &y, violates_lower);

                    match entering {
                        Some(entering_col) => {
                            // 6. Pivot
                            self.basic_flags[leaving_var] = false;
                            self.basic_flags[entering_col] = true;
                            self.basis[leaving_row] = entering_col;

                            // Non-basic variable goes to bound
                            x[leaving_var] = if violates_lower {
                                if self.lb[leaving_var].is_finite() { self.lb[leaving_var] } else { 0.0 }
                            } else {
                                if self.ub[leaving_var].is_finite() { self.ub[leaving_var] } else { 0.0 }
                            };

                            self.update_basis_factorization()?;
                        }
                        None => {
                            // Dual unbounded -> Primal Infeasible
                            return Ok(SolverSolution::infeasible(SolverStats {
                                wall_time: start.elapsed(),
                                simplex_iterations: self.iteration,
                                ..Default::default()
                            }));
                        }
                    }
                }
            }
        }
    }

    /// Find basic variable with largest bound violation.
    fn find_most_infeasible_row(&self, x: &[f64]) -> Option<(usize, bool)> {
        let mut max_infeas = 0.0f64;
        let mut best_row = None;
        let mut violates_lower = true;

        for (i, &j) in self.basis.iter().enumerate() {
            let val = x[j];
            let lb = self.lb[j];
            let ub = self.ub[j];

            if lb.is_finite() && val < lb - self.config.feasibility_tol {
                let diff = lb - val;
                if diff > max_infeas {
                    max_infeas = diff;
                    best_row = Some(i);
                    violates_lower = true;
                }
            } else if ub.is_finite() && val > ub + self.config.feasibility_tol {
                let diff = val - ub;
                if diff > max_infeas {
                    max_infeas = diff;
                    best_row = Some(i);
                    violates_lower = false;
                }
            }
        }

        best_row.map(|r| (r, violates_lower))
    }

    /// Dual ratio test for entering column.
    fn dual_ratio_test(&self, v: &[f64], y: &[f64], violates_lower: bool) -> Option<usize> {
        let mut best_ratio = f64::INFINITY;
        let mut best_col = None;

        for j in 0..self.n {
            if self.basic_flags[j] {
                continue;
            }

            let a_bar_pj = self.a.dot_column(j, v);

            // If x_Bp < lb, we need a_bar_pj < 0 (so increasing entering variable increases x_Bp)
            // If x_Bp > ub, we need a_bar_pj > 0 (so decreasing entering variable decreases x_Bp)
            let is_eligible = if violates_lower {
                a_bar_pj < -self.config.pivot_tol
            } else {
                a_bar_pj > self.config.pivot_tol
            };

            if !is_eligible {
                continue;
            }

            // Reduced cost c_bar_j = c_j - y^T a_j
            let zj = self.a.dot_column(j, y);
            let c_bar_j = (self.c[j] - zj).max(0.0);

            let denom = if violates_lower { -a_bar_pj } else { a_bar_pj };
            let ratio = c_bar_j / denom;

            if ratio < best_ratio {
                best_ratio = ratio;
                best_col = Some(j);
            }
        }

        best_col
    }

    fn solve_basis(&self, b: &[f64]) -> Vec<f64> {
        self.lu.as_ref().expect("LU must be initialized").solve(b)
    }

    fn solve_basis_transpose(&self, c: &[f64]) -> Vec<f64> {
        self.lu.as_ref().expect("LU must be initialized").solve_transpose(c)
    }

    fn update_basis_factorization(&mut self) -> SolverResult<()> {
        let mut bm = DenseMatrix::zeros(self.m, self.basis.len());
        for (j, &col_idx) in self.basis.iter().enumerate() {
            let (start, end) = self.a.column_range(col_idx);
            for kk in start..end {
                let r = self.a.row_indices[kk];
                if r < self.m {
                    bm.set(r, j, self.a.values[kk]);
                }
            }
        }
        self.lu = Some(
            dense::lu_factor(&mut bm)
                .map_err(|e| SolverError::NumericalInstability(format!("Dual simplex LU failed: {}", e)))?,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_sparse::TripletMatrix;

    #[test]
    fn test_dual_simplex_basic() {
        // min 2 x1 + 3 x2
        // s.t. -x1 - x2 + s1 = -4
        //      -x1 - 2 x2 + s2 = -5
        //      x1, x2, s1, s2 >= 0
        // Dual feasible with [s1, s2] basic, c = [2, 3, 0, 0] >= 0.
        // Primal infeasible since s1 = -4, s2 = -5.
        // Optimal solution: x1 = 3, x2 = 1 => obj = 9.
        let mut triplet = TripletMatrix::new(2, 4);
        triplet.push(0, 0, -1.0);
        triplet.push(0, 1, -1.0);
        triplet.push(0, 2, 1.0);
        triplet.push(1, 0, -1.0);
        triplet.push(1, 1, -2.0);
        triplet.push(1, 3, 1.0);
        let a = triplet.to_csc(0.0);

        let c = vec![2.0, 3.0, 0.0, 0.0];
        let b = vec![-4.0, -5.0];
        let lb = vec![0.0; 4];
        let ub = vec![f64::INFINITY; 4];

        // Start with slacks as basis: [s1, s2] = [2, 3]
        let basis = vec![2, 3];
        let config = DualSimplexConfig::default();
        let mut solver = DualSimplex::new(a, c, b, lb, ub, basis, config).unwrap();
        let sol = solver.solve().unwrap();
        println!("Dual simplex solution: status={:?}, obj={}, x={:?}", sol.status, sol.objective_value, sol.variable_values);

        assert!(matches!(sol.status, SolutionStatus::Optimal));
        assert!((sol.objective_value - 9.0).abs() < 1e-5);
    }
}
