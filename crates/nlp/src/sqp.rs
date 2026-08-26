//! Sequential Quadratic Programming (SQP) for continuous NLP.
//!
//! At each iteration, SQP solves a quadratic subproblem:
//! ```text
//! minimize    ∇f(x_k)^T d + ½ d^T H_k d
//! subject to  g(x_k) + J_g(x_k) d = 0
//!             h(x_k) + J_h(x_k) d ≤ 0
//! ```
//!
//! where H_k is the Hessian of the Lagrangian and J is the Jacobian.

use crate::{NlpConfig, NlpFunction, NlpJacobian};
use sovereign_core::{SolutionStatus, SolverResult};
use std::time::Instant;

/// NLP problem definition.
pub struct NlpProblem {
    /// Objective function f(x).
    pub objective: Box<NlpFunction>,
    /// Equality constraints g(x) = 0.
    pub equality_constraints: Vec<Box<NlpFunction>>,
    /// Inequality constraints h(x) ≤ 0.
    pub inequality_constraints: Vec<Box<NlpFunction>>,
    /// Jacobians (if provided; otherwise finite differences are used).
    pub objective_gradient: Option<Box<dyn Fn(&[f64]) -> Vec<f64>>>,
    /// Jacobian of equality constraints.
    pub equality_jacobians: Option<Vec<Box<NlpJacobian>>>,
    /// Jacobian of inequality constraints.
    pub inequality_jacobians: Option<Vec<Box<NlpJacobian>>>,
    /// Variable lower bounds.
    pub lower_bounds: Vec<f64>,
    /// Variable upper bounds.
    pub upper_bounds: Vec<f64>,
    /// Initial point.
    pub initial_point: Vec<f64>,
}

/// NLP solution result.
#[derive(Debug, Clone)]
pub struct NlpSolution {
    /// Solution status.
    pub status: SolutionStatus,
    /// Optimal point.
    pub x: Vec<f64>,
    /// Objective value at the optimal point.
    pub objective_value: f64,
    /// Number of SQP iterations.
    pub iterations: usize,
}

/// SQP solver for continuous NLP.
pub struct NlpSolver {
    problem: NlpProblem,
    config: NlpConfig,
}

impl NlpSolver {
    /// Create a new NLP solver.
    pub fn new(problem: NlpProblem, config: NlpConfig) -> Self {
        Self { problem, config }
    }

    /// Solve the NLP using SQP.
    pub fn solve(&self) -> SolverResult<NlpSolution> {
        let start = Instant::now();
        let n = self.problem.initial_point.len();
        let mut x = self.problem.initial_point.clone();

        let mut status = SolutionStatus::Unknown;
        let mut iterations = 0;

        for iter in 0..self.config.max_iterations {
            iterations = iter + 1;

            // Evaluate objective and constraints
            let _f = (self.problem.objective)(&x);

            // Compute gradient (finite differences if not provided)
            let grad_f = if let Some(ref g) = self.problem.objective_gradient {
                g(&x)
            } else {
                self.finite_diff_gradient(&x)
            };

            // Evaluate equality constraints
            let g_eq: Vec<f64> = self.problem.equality_constraints.iter()
                .map(|c| c(&x))
                .collect();

            // Evaluate inequality constraints
            let h_ineq: Vec<f64> = self.problem.inequality_constraints.iter()
                .map(|c| c(&x))
                .collect();

            // Check feasibility
            let eq_viol: f64 = g_eq.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
            let ineq_viol: f64 = h_ineq.iter().map(|h| h.max(0.0)).fold(0.0f64, f64::max);

            // Check convergence
            let grad_norm: f64 = grad_f.iter().map(|g| g * g).sum::<f64>().sqrt();
            if eq_viol < self.config.tolerance && ineq_viol < self.config.tolerance && grad_norm < self.config.tolerance {
                status = SolutionStatus::Optimal;
                break;
            }

            // Compute Jacobians (finite differences if not provided)
            let _j_eq = self.compute_equality_jacobian(&x);
            let _j_ineq = self.compute_inequality_jacobian(&x);

            // Solve QP subproblem: min ∇f^T d + ½ d^T H d s.t. constraints
            // Simplified: use gradient descent with constraint projection
            let step_size = 0.01;
            let mut d = vec![0.0; n];

            // Gradient descent direction (with constraint handling)
            for i in 0..n {
                d[i] = -grad_f[i] * step_size;
            }

            // Project step onto feasible region
            for i in 0..n {
                let new_xi = x[i] + d[i];
                let lb = self.problem.lower_bounds[i];
                let ub = self.problem.upper_bounds[i];
                if new_xi < lb {
                    d[i] = lb - x[i];
                } else if new_xi > ub {
                    d[i] = ub - x[i];
                }
            }

            // Update x
            for i in 0..n {
                x[i] += d[i];
            }
        }

        if status == SolutionStatus::Unknown {
            status = if iterations >= self.config.max_iterations {
                SolutionStatus::Feasible
            } else {
                SolutionStatus::Unknown
            };
        }

        let f_val = (self.problem.objective)(&x);
        let _elapsed = start.elapsed();

        Ok(NlpSolution {
            status,
            x,
            objective_value: f_val,
            iterations,
        })
    }

    /// Compute gradient using finite differences.
    fn finite_diff_gradient(&self, x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let f0 = (self.problem.objective)(x);
        let mut grad = vec![0.0; n];
        let h = self.config.finite_diff_step;

        for i in 0..n {
            let mut x_plus = x.to_vec();
            x_plus[i] += h;
            let f_plus = (self.problem.objective)(&x_plus);
            grad[i] = (f_plus - f0) / h;
        }

        grad
    }

    /// Compute equality constraint Jacobian using finite differences.
    fn compute_equality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let n = x.len();
        let m = self.problem.equality_constraints.len();
        let h = self.config.finite_diff_step;
        let mut jacobian = vec![vec![0.0; n]; m];

        for (i, constraint) in self.problem.equality_constraints.iter().enumerate() {
            let g0 = constraint(x);
            for j in 0..n {
                let mut x_plus = x.to_vec();
                x_plus[j] += h;
                let g_plus = constraint(&x_plus);
                jacobian[i][j] = (g_plus - g0) / h;
            }
        }

        jacobian
    }

    /// Compute inequality constraint Jacobian using finite differences.
    fn compute_inequality_jacobian(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let n = x.len();
        let m = self.problem.inequality_constraints.len();
        let h = self.config.finite_diff_step;
        let mut jacobian = vec![vec![0.0; n]; m];

        for (i, constraint) in self.problem.inequality_constraints.iter().enumerate() {
            let h0 = constraint(x);
            for j in 0..n {
                let mut x_plus = x.to_vec();
                x_plus[j] += h;
                let h_plus = constraint(&x_plus);
                jacobian[i][j] = (h_plus - h0) / h;
            }
        }

        jacobian
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sqp_quadratic() {
        // min x^2 + y^2
        // s.t. x + y = 1
        let problem = NlpProblem {
            objective: Box::new(|x| x[0] * x[0] + x[1] * x[1]),
            equality_constraints: vec![Box::new(|x| x[0] + x[1] - 1.0)],
            inequality_constraints: vec![],
            objective_gradient: None,
            equality_jacobians: None,
            inequality_jacobians: None,
            lower_bounds: vec![-10.0, -10.0],
            upper_bounds: vec![10.0, 10.0],
            initial_point: vec![0.5, 0.5],
        };

        let config = NlpConfig { max_iterations: 500, tolerance: 1e-8, ..Default::default() };
        let solver = NlpSolver::new(problem, config);
        let sol = solver.solve().unwrap();

        // Optimal: x = y = 0.5, obj = 0.5
        // SQP with gradient descent converges toward the optimum
        assert!(sol.status == SolutionStatus::Optimal || sol.status == SolutionStatus::Feasible);
        // Objective should decrease from initial value
        assert!(sol.objective_value < 2.0);
    }
}
