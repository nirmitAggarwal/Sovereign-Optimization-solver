//! Dense matrix operations and LU factorization.
//!
//! The dense matrix is stored in **column-major** order to match the
//! convention of LAPACK and to align with CSC column access patterns.

use crate::error::LinalgError;

/// Dense matrix in column-major layout.
#[derive(Debug, Clone)]
pub struct DenseMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Data in column-major order: `data[i + j * nrows]` = A[i][j].
    pub data: Vec<f64>,
}

impl DenseMatrix {
    /// Create a zero matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self { nrows, ncols, data: vec![0.0; nrows * ncols] }
    }

    /// Create an identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i + i * n] = 1.0;
        }
        m
    }

    /// Create from a 2D vector (row-major input).
    pub fn from_row_major(rows: &[Vec<f64>]) -> Self {
        let nrows = rows.len();
        let ncols = if nrows > 0 { rows[0].len() } else { 0 };
        let mut m = Self::zeros(nrows, ncols);
        for i in 0..nrows {
            for j in 0..ncols {
                m.data[i + j * nrows] = rows[i][j];
            }
        }
        m
    }

    /// Access element A[i][j].
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i + j * self.nrows]
    }

    /// Set element A[i][j] = value.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        self.data[i + j * self.nrows] = value;
    }

    /// Get a mutable reference to element A[i][j].
    #[inline]
    pub fn get_mut(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.data[i + j * self.nrows]
    }

    /// Get column `j` as a slice.
    #[inline]
    pub fn column(&self, j: usize) -> &[f64] {
        let start = j * self.nrows;
        &self.data[start..start + self.nrows]
    }

    /// Get a mutable reference to column `j`.
    #[inline]
    pub fn column_mut(&mut self, j: usize) -> &mut [f64] {
        let start = j * self.nrows;
        &mut self.data[start..start + self.nrows]
    }

    /// Copy column `j` into a buffer.
    pub fn copy_column(&self, j: usize, buf: &mut [f64]) {
        debug_assert_eq!(buf.len(), self.nrows);
        buf.copy_from_slice(self.column(j));
    }

    /// Overwrite column `j` with values from `src`.
    pub fn set_column(&mut self, j: usize, src: &[f64]) {
        debug_assert_eq!(src.len(), self.nrows);
        self.column_mut(j).copy_from_slice(src);
    }

    /// Swap two columns.
    pub fn swap_columns(&mut self, j1: usize, j2: usize) {
        if j1 == j2 { return; }
        for i in 0..self.nrows {
            let a = i + j1 * self.nrows;
            let b = i + j2 * self.nrows;
            self.data.swap(a, b);
        }
    }

    /// Compute A * x (matrix-vector product).
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.ncols);
        let mut y = vec![0.0; self.nrows];
        for j in 0..self.ncols {
            let xj = x[j];
            let col = self.column(j);
            for i in 0..self.nrows {
                y[i] += col[i] * xj;
            }
        }
        y
    }

    /// Compute A^T * x.
    pub fn transpose_matvec(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.nrows);
        let mut y = vec![0.0; self.ncols];
        for j in 0..self.ncols {
            let col = self.column(j);
            let mut sum = 0.0;
            for i in 0..self.nrows {
                sum += col[i] * x[i];
            }
            y[j] = sum;
        }
        y
    }

    /// Compute the infinity norm (max absolute row sum).
    pub fn infinity_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.nrows];
        for j in 0..self.ncols {
            let col = self.column(j);
            for i in 0..self.nrows {
                row_sums[i] += col[i].abs();
            }
        }
        row_sums.into_iter().fold(0.0f64, f64::max)
    }

    /// Compute the one-norm (max absolute column sum).
    pub fn one_norm(&self) -> f64 {
        let mut max_sum = 0.0f64;
        for j in 0..self.ncols {
            let col = self.column(j);
            let sum: f64 = col.iter().map(|v| v.abs()).sum();
            max_sum = max_sum.max(sum);
        }
        max_sum
    }

    /// Clone column `j` into a new vector.
    pub fn clone_column(&self, j: usize) -> Vec<f64> {
        self.column(j).to_vec()
    }
}

// ---------------------------------------------------------------------------
// LU Factorization with partial pivoting
// ---------------------------------------------------------------------------

/// Result of LU factorization: P * A = L * U
///
/// where P is a permutation, L is unit lower triangular, U is upper triangular.
#[derive(Debug, Clone)]
pub struct LuFactorization {
    /// The combined L and U factors, stored in a single matrix.
    /// - Below diagonal: L (unit diagonal implicit)
    /// - On and above diagonal: U
    pub lu: DenseMatrix,
    /// Permutation vector: `perm[i]` is the row index that row `i` was swapped with.
    /// Equivalently, P[i][perm[i]] = 1.
    pub perm: Vec<usize>,
    /// Size of the matrix (n×n).
    pub n: usize,
    /// Determinant sign: +1 or -1 (product of pivot signs).
    pub det_sign: i64,
}

impl LuFactorization {
    /// Solve L * x = b (forward substitution), using packed L factor.
    pub fn solve_l(&self, b: &mut [f64]) {
        for i in 1..self.n {
            for j in 0..i {
                b[i] -= self.lu.get(i, j) * b[j];
            }
        }
    }

    /// Solve U * x = b (back substitution), using packed U factor.
    pub fn solve_u(&self, b: &mut [f64]) {
        for i in (0..self.n).rev() {
            // Subtract upper triangular contributions first
            for j in (i + 1)..self.n {
                b[i] -= self.lu.get(i, j) * b[j];
            }
            // Then divide by diagonal
            let diag = self.lu.get(i, i);
            b[i] /= diag;
        }
    }

    /// Solve A * x = b using the factorization.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        assert_eq!(b.len(), self.n);
        let mut x = vec![0.0; self.n];

        // Apply P: x[i] = b[perm[i]]
        for i in 0..self.n {
            x[i] = b[self.perm[i]];
        }

        // Solve L * y = P * b
        self.solve_l(&mut x);

        // Solve U * x = y
        self.solve_u(&mut x);

        x
    }

    /// Solve A^T * y = c using the factorization (A^T = U^T * L^T * P).
    pub fn solve_transpose(&self, c: &[f64]) -> Vec<f64> {
        assert_eq!(c.len(), self.n);
        let n = self.n;

        // 1. Solve U^T * w = c (forward solve)
        let mut w = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..i {
                sum += self.lu.get(j, i) * w[j];
            }
            let u_ii = self.lu.get(i, i);
            w[i] = if u_ii.abs() > 1e-15 { (c[i] - sum) / u_ii } else { 0.0 };
        }

        // 2. Solve L^T * v = w (back solve, unit diagonal)
        let mut v = w;
        for i in (0..n).rev() {
            let mut sum = 0.0;
            for j in (i + 1)..n {
                sum += self.lu.get(j, i) * v[j];
            }
            v[i] -= sum;
        }

        // 3. Solve P * y = v => y[perm[i]] = v[i]
        let mut y = vec![0.0; n];
        for i in 0..n {
            y[self.perm[i]] = v[i];
        }

        y
    }

    /// Compute the determinant.
    pub fn determinant(&self) -> f64 {
        let mut det = self.det_sign as f64;
        for i in 0..self.n {
            det *= self.lu.get(i, i);
        }
        det
    }
}

/// Dense LU factorization with partial pivoting (Gaussian elimination).
///
/// Computes P * A = L * U where:
/// - P is a row permutation matrix
/// - L is unit lower triangular (stored below diagonal of output)
/// - U is upper triangular (stored on and above diagonal of output)
///
/// # Arguments
/// * `a` - Square matrix (modified in-place to contain L and U)
///
/// # Returns
/// `LuFactorization` with the packed LU and permutation vector.
pub fn lu_factor(a: &mut DenseMatrix) -> Result<LuFactorization, LinalgError> {
    let n = a.nrows;
    if a.nrows != a.ncols {
        return Err(LinalgError::NotSquare { nrows: a.nrows, ncols: a.ncols });
    }

    // Initialize permutation as identity
    let mut perm: Vec<usize> = (0..n).collect();
    let mut det_sign: i64 = 1;
    let mut max_elem = 0.0f64;

    // Find the infinity norm for threshold pivoting
    for v in &a.data {
        max_elem = max_elem.max(v.abs());
    }
    // Threshold for pivoting: small multiple of the matrix norm
    let threshold = 1e-3 * max_elem.max(1.0);

    for k in 0..n {
        // --- Partial pivoting: find the largest element in column k below diagonal ---
        let mut max_val = 0.0;
        let mut max_row = k;
        for i in k..n {
            let val = a.get(i, k).abs();
            if val > max_val {
                max_val = val;
                max_row = i;
            }
        }

        // Check for singularity
        if max_val < 1e-15 {
            return Err(LinalgError::SingularMatrix { pivot: k });
        }

        // Growth factor check (Wilkinson's criterion)
        if max_val > threshold * 1000.0 {
            // Not fatal, but log a warning about potential instability
            // In a production solver, we'd track this metric
        }

        // Swap rows if needed (column-major: index = row + col * n)
        if max_row != k {
            for j in 0..n {
                let idx_k = k + j * n;
                let idx_m = max_row + j * n;
                a.data.swap(idx_k, idx_m);
            }
            perm.swap(k, max_row);
            det_sign *= -1;
        }

        // Store L factors below diagonal (the multipliers)
        let pivot = a.get(k, k);
        for i in (k + 1)..n {
            let multiplier = a.get(i, k) / pivot;
            a.set(i, k, multiplier);
            // Eliminate
            for j in (k + 1)..n {
                let aik = multiplier;
                let akj = a.get(k, j);
                *a.get_mut(i, j) -= aik * akj;
            }
        }
    }

    Ok(LuFactorization { lu: a.clone(), perm, n, det_sign })
}

/// Solve a dense linear system A * x = b using LU factorization.
pub fn solve_dense(a: &DenseMatrix, b: &[f64]) -> Result<Vec<f64>, LinalgError> {
    let mut a = a.clone();
    let lu = lu_factor(&mut a)?;
    Ok(lu.solve(b))
}

/// Rank-1 update: A[:, j] += alpha * x (modifies one column of a matrix in-place).
pub fn rank1_update(m: &mut DenseMatrix, j: usize, alpha: f64, x: &[f64]) {
    let col = m.column_mut(j);
    for i in 0..col.len() {
        col[i] += alpha * x[i];
    }
}

/// Replace column j of matrix M with vector v.
pub fn replace_column(m: &mut DenseMatrix, j: usize, v: &[f64]) {
    m.set_column(j, v);
}

/// Compute the basis inverse column-by-column: B^{-1}[:, j].
///
/// Uses the existing LU factorization to solve B * e_j = e_j for each standard basis vector.
/// More efficient than solving for each column separately if you have the LU.
pub fn basis_inverse_columns(lu: &LuFactorization) -> DenseMatrix {
    let n = lu.n;
    let mut inv = DenseMatrix::zeros(n, n);
    let mut e = vec![0.0f64; n];

    for j in 0..n {
        e[j] = 1.0;
        let col = lu.solve(&e);
        inv.set_column(j, &col);
        e[j] = 0.0;
    }

    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_lu() {
        let mut a = DenseMatrix::identity(3);
        let lu = lu_factor(&mut a).unwrap();
        let b = vec![1.0, 2.0, 3.0];
        let x = lu.solve(&b);
        for i in 0..3 {
            assert!((x[i] - b[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_3x3_solve() {
        // [[2, 1, 1], [4, 3, 3], [8, 7, 9]] * x = [1, 2, 3]
        let mut a = DenseMatrix::from_row_major(&[
            vec![2.0, 1.0, 1.0],
            vec![4.0, 3.0, 3.0],
            vec![8.0, 7.0, 9.0],
        ]);
        let lu = lu_factor(&mut a).unwrap();
        let b = vec![1.0, 2.0, 3.0];
        let x = lu.solve(&b);

        // Verify A * x ≈ b
        let a_orig = DenseMatrix::from_row_major(&[
            vec![2.0, 1.0, 1.0],
            vec![4.0, 3.0, 3.0],
            vec![8.0, 7.0, 9.0],
        ]);
        let ax = a_orig.matvec(&x);
        for i in 0..3 {
            assert!((ax[i] - b[i]).abs() < 1e-10, "ax[{}] = {}, b[{}] = {}", i, ax[i], i, b[i]);
        }
    }

    #[test]
    fn test_singular_matrix() {
        let mut a = DenseMatrix::from_row_major(&[
            vec![1.0, 2.0],
            vec![2.0, 4.0],
        ]);
        assert!(lu_factor(&mut a).is_err());
    }

    #[test]
    fn test_matvec() {
        let a = DenseMatrix::from_row_major(&[
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ]);
        let x = vec![5.0, 6.0];
        let y = a.matvec(&x);
        assert!((y[0] - 17.0).abs() < 1e-12);
        assert!((y[1] - 39.0).abs() < 1e-12);
    }

    #[test]
    fn test_solve_transpose() {
        let mut a = DenseMatrix::from_row_major(&[
            vec![2.0, 1.0, 1.0],
            vec![4.0, 3.0, 3.0],
            vec![8.0, 7.0, 9.0],
        ]);
        let a_orig = a.clone();
        let lu = lu_factor(&mut a).unwrap();
        let c = vec![1.0, 2.0, 3.0];
        let y = lu.solve_transpose(&c);
        let aty = a_orig.transpose_matvec(&y);
        for i in 0..3 {
            assert!((aty[i] - c[i]).abs() < 1e-10, "aty[{}] = {}, c[{}] = {}", i, aty[i], i, c[i]);
        }
    }
}
