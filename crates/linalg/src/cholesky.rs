//! Cholesky and LDL^T factorizations for symmetric positive (semi-)definite matrices.
//!
//! Essential for Interior Point Methods (IPM) for LP and Convex Quadratic Programming (QP).

use crate::dense::DenseMatrix;
use crate::error::LinalgError;

/// Result of Cholesky factorization: A = L * L^T or A = L * D * L^T.
#[derive(Debug, Clone)]
pub struct CholeskyFactorization {
    /// Lower triangular factor L (diagonal elements on diagonal).
    pub l: DenseMatrix,
    /// Diagonal elements D (if LDL^T used, otherwise sqrt(D) absorbed into L).
    pub d: Vec<f64>,
    /// Dimension of matrix.
    pub n: usize,
}

impl CholeskyFactorization {
    /// Solve L * L^T * x = b.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        assert_eq!(b.len(), n);

        // Forward solve: L * y = b
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..i {
                sum += self.l.get(i, j) * y[j];
            }
            let l_ii = self.l.get(i, i);
            y[i] = if l_ii.abs() > 1e-15 { (b[i] - sum) / l_ii } else { 0.0 };
        }

        // Backward solve: L^T * x = y
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = 0.0;
            for j in (i + 1)..n {
                sum += self.l.get(j, i) * x[j];
            }
            let l_ii = self.l.get(i, i);
            x[i] = if l_ii.abs() > 1e-15 { (y[i] - sum) / l_ii } else { 0.0 };
        }

        x
    }
}

/// Compute Cholesky factorization A + delta*I = L * L^T.
///
/// If `delta > 0`, adds diagonal regularization (Tikhonov regularization)
/// to ensure positive definiteness for semi-definite or ill-conditioned systems.
pub fn cholesky_factor(a: &DenseMatrix, delta: f64) -> Result<CholeskyFactorization, LinalgError> {
    let n = a.nrows;
    if a.nrows != a.ncols {
        return Err(LinalgError::NotSquare { nrows: a.nrows, ncols: a.ncols });
    }

    let mut l = DenseMatrix::zeros(n, n);
    let mut d = vec![0.0; n];

    for j in 0..n {
        let mut sum = 0.0;
        for k in 0..j {
            let ljk = l.get(j, k);
            sum += ljk * ljk;
        }

        let diag_val = a.get(j, j) + delta - sum;
        if diag_val <= 0.0 {
            // Attempt with stronger regularization if singular/negative
            let reg_diag = if delta > 0.0 { diag_val.abs().max(1e-12) } else {
                return Err(LinalgError::SingularMatrix { pivot: j });
            };
            let l_jj = reg_diag.sqrt();
            l.set(j, j, l_jj);
            d[j] = reg_diag;
        } else {
            let l_jj = diag_val.sqrt();
            l.set(j, j, l_jj);
            d[j] = diag_val;
        }

        let l_jj = l.get(j, j);
        for i in (j + 1)..n {
            let mut s = 0.0;
            for k in 0..j {
                s += l.get(i, k) * l.get(j, k);
            }
            let a_ij = a.get(i, j);
            let val = if l_jj.abs() > 1e-15 { (a_ij - s) / l_jj } else { 0.0 };
            l.set(i, j, val);
        }
    }

    Ok(CholeskyFactorization { l, d, n })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cholesky_2x2() {
        let mut a = DenseMatrix::zeros(2, 2);
        a.set(0, 0, 4.0);
        a.set(0, 1, 2.0);
        a.set(1, 0, 2.0);
        a.set(1, 1, 5.0);

        let chol = cholesky_factor(&a, 0.0).unwrap();
        let b = vec![6.0, 7.0];
        let x = chol.solve(&b);

        // A * x = [4, 2; 2, 5] * [1, 1] = [6, 7]
        assert!((x[0] - 1.0).abs() < 1e-10);
        assert!((x[1] - 1.0).abs() < 1e-10);
    }
}
