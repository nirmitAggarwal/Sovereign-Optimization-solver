//! Iterative refinement for dense linear systems.
//!
//! After solving A*x = b via LU factorization, iterative refinement
//! computes the residual r = b - A*x, then solves A*dx = r, and updates
//! x += dx. This dramatically improves accuracy for ill-conditioned systems
//! with minimal additional cost (one extra triangular solve per iteration).

use crate::dense::{DenseMatrix, LuFactorization};

/// Iterative refinement result.
#[derive(Debug, Clone)]
pub struct RefinementResult {
    /// Refined solution.
    pub x: Vec<f64>,
    /// Number of refinement iterations performed.
    pub iterations: usize,
    /// Final residual norm (infinity norm).
    pub residual_norm: f64,
    /// Whether refinement converged.
    pub converged: bool,
}

/// Perform iterative refinement on a solution.
///
/// # Arguments
/// * `a` - Original coefficient matrix
/// * `lu` - LU factorization of A (possibly with pivoting)
/// * `b` - Right-hand side
/// * `x` - Initial solution (from triangular solves)
/// * `max_iter` - Maximum refinement iterations
/// * `tol` - Convergence tolerance (residual norm)
///
/// # Returns
/// Refined solution with convergence information.
pub fn iterative_refinement(
    a: &DenseMatrix,
    lu: &LuFactorization,
    b: &[f64],
    x: &[f64],
    max_iter: usize,
    tol: f64,
) -> RefinementResult {
    let n = a.nrows;
    let mut x_refined = x.to_vec();
    let mut residual = vec![0.0; n];
    let mut dx = vec![0.0; n];

    for iter in 0..max_iter {
        // Compute residual: r = b - A * x
        let ax = a.matvec(&x_refined);
        for i in 0..n {
            residual[i] = b[i] - ax[i];
        }

        // Check convergence
        let res_norm = residual.iter().fold(0.0f64, |max, &r| max.max(r.abs()));
        if res_norm < tol {
            return RefinementResult {
                x: x_refined,
                iterations: iter,
                residual_norm: res_norm,
                converged: true,
            };
        }

        // Solve A * dx = r using the existing LU factorization
        dx = lu.solve(&residual);

        // Update solution
        for i in 0..n {
            x_refined[i] += dx[i];
        }

        // Check if dx is negligible (no further improvement possible)
        let dx_norm = dx.iter().fold(0.0f64, |max, &d| max.max(d.abs()));
        if dx_norm < tol * 1e-3 {
            return RefinementResult {
                x: x_refined,
                iterations: iter + 1,
                residual_norm: res_norm,
                converged: true,
            };
        }
    }

    // Final residual check
    let ax = a.matvec(&x_refined);
    let res_norm = b.iter().zip(ax.iter()).map(|(bi, &axi)| (bi - axi).abs()).fold(0.0f64, f64::max);

    RefinementResult {
        x: x_refined,
        iterations: max_iter,
        residual_norm: res_norm,
        converged: res_norm < tol,
    }
}

/// Compute residual norm without allocating.
pub fn residual_norm(a: &DenseMatrix, x: &[f64], b: &[f64]) -> f64 {
    let n = a.nrows;
    let mut max_res = 0.0f64;
    for i in 0..n {
        let mut ax_i = 0.0;
        for j in 0..a.ncols {
            ax_i += a.get(i, j) * x[j];
        }
        let res = (b[i] - ax_i).abs();
        if res > max_res {
            max_res = res;
        }
    }
    max_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::lu_factor;

    #[test]
    fn test_refinement_ill_conditioned() {
        // Slightly ill-conditioned matrix
        let a = DenseMatrix::from_row_major(&[
            vec![100.0, 1.0, 0.0],
            vec![1.0, 100.0, 1.0],
            vec![0.0, 1.0, 100.0],
        ]);
        let x_true = vec![1.0, 2.0, 3.0];
        let b = a.matvec(&x_true);

        let mut a_clone = a.clone();
        let lu = lu_factor(&mut a_clone).unwrap();
        let x_init = lu.solve(&b);
        let res_init = residual_norm(&a, &x_init, &b);

        let result = iterative_refinement(&a, &lu, &b, &x_init, 5, 1e-14);

        assert!(result.converged);
        assert!(result.residual_norm <= res_init + 1e-14);
        for i in 0..3 {
            assert!((result.x[i] - x_true[i]).abs() < 1e-10,
                "x[{}]: got {}, expected {}", i, result.x[i], x_true[i]);
        }
    }

    #[test]
    fn test_refinement_simple() {
        let a = DenseMatrix::from_row_major(&[
            vec![2.0, 1.0],
            vec![1.0, 3.0],
        ]);
        let b = vec![5.0, 7.0];
        let mut a_clone = a.clone();
        let lu = lu_factor(&mut a_clone).unwrap();
        let x = lu.solve(&b);

        let result = iterative_refinement(&a, &lu, &b, &x, 3, 1e-12);
        assert!(result.converged);
        // x should be close to [1.6, 1.8]
        assert!((result.x[0] - 1.6).abs() < 1e-10);
        assert!((result.x[1] - 1.8).abs() < 1e-10);
    }
}
