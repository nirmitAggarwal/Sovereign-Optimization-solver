//! Sparse LU factorization with fill-reducing ordering and threshold pivoting.
//!
//! Provides sparse LU decomposition suitable for basis factorization
//! in the simplex method and general sparse linear systems.
//! Uses Approximate Minimum Degree (AMD) ordering to reduce fill-in
//! and threshold partial pivoting for numerical stability.

use crate::dense::DenseMatrix;
use crate::error::LinalgError;
use sovereign_sparse::{CscMatrix, TripletMatrix};

/// Sparse LU factorization result.
#[derive(Debug, Clone)]
pub struct SparseLu {
    /// Row permutation: P[i] is the row index in the original matrix mapped to row i.
    pub row_perm: Vec<usize>,
    /// Inverse row permutation: inv_row_perm[orig_r] = permuted_r.
    pub inv_row_perm: Vec<usize>,
    /// Column permutation: Q[j] is the original column mapped to position j.
    pub col_perm: Vec<usize>,
    /// Inverse column permutation: inv_col_perm[orig_c] = permuted_c.
    pub inv_col_perm: Vec<usize>,
    /// L factor in CSC format (unit lower triangular).
    pub l: CscMatrix,
    /// U factor in CSC format (upper triangular).
    pub u: CscMatrix,
    /// Diagonal elements of U for fast access.
    pub u_diag: Vec<f64>,
    /// Size of the square system (n x n).
    pub n: usize,
}

impl SparseLu {
    /// Solve L * y = b (forward substitution, column-oriented for CSC L).
    ///
    /// L is unit lower triangular: L[i, i] = 1.0.
    pub fn solve_l(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for j in 0..self.n {
            let xj = x[j];
            if xj.abs() < 1e-18 {
                continue;
            }
            let (start, end) = self.l.column_range(j);
            for k in start..end {
                let row = self.l.row_indices[k];
                if row > j {
                    x[row] -= self.l.values[k] * xj;
                }
            }
        }
        x
    }

    /// Solve U * x = b (back substitution, column-oriented for CSC U).
    ///
    /// U is upper triangular.
    pub fn solve_u(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for j in (0..self.n).rev() {
            let diag = self.u_diag[j];
            let xj = if diag.abs() > 1e-15 { x[j] / diag } else { 0.0 };
            x[j] = xj;
            if xj.abs() < 1e-18 {
                continue;
            }
            let (start, end) = self.u.column_range(j);
            for k in start..end {
                let row = self.u.row_indices[k];
                if row < j {
                    x[row] -= self.u.values[k] * xj;
                }
            }
        }
        x
    }

    /// Solve A * x = b  =>  P * A * Q * (Q^T * x) = P * b  =>  L * U * z = P * b, x = Q * z.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        assert_eq!(b.len(), self.n);
        // Apply row permutation: pb[i] = b[row_perm[i]]
        let mut pb = vec![0.0; self.n];
        for i in 0..self.n {
            pb[i] = b[self.row_perm[i]];
        }

        // Solve L * y = pb
        let y = self.solve_l(&pb);

        // Solve U * z = y
        let z = self.solve_u(&y);

        // Apply column permutation: x[col_perm[j]] = z[j]
        let mut x = vec![0.0; self.n];
        for j in 0..self.n {
            x[self.col_perm[j]] = z[j];
        }
        x
    }

    /// Solve A^T * y = c  =>  (P^T * L * U * Q^T)^T * y = c  =>  Q * U^T * L^T * P * y = c.
    pub fn solve_transpose(&self, c: &[f64]) -> Vec<f64> {
        assert_eq!(c.len(), self.n);
        // Apply column permutation: qc[j] = c[col_perm[j]]
        let mut qc = vec![0.0; self.n];
        for j in 0..self.n {
            qc[j] = c[self.col_perm[j]];
        }

        // Solve U^T * w = qc (forward solve with lower triangular U^T)
        let mut w = vec![0.0; self.n];
        for i in 0..self.n {
            let (start, end) = self.u.column_range(i);
            let mut sum = 0.0;
            for k in start..end {
                let row = self.u.row_indices[k];
                if row < i {
                    sum += self.u.values[k] * w[row];
                }
            }
            let diag = self.u_diag[i];
            w[i] = if diag.abs() > 1e-15 { (qc[i] - sum) / diag } else { 0.0 };
        }

        // Solve L^T * v = w (back solve with upper triangular L^T, unit diagonal)
        let mut v = w;
        for i in (0..self.n).rev() {
            let (start, end) = self.l.column_range(i);
            let mut sum = 0.0;
            for k in start..end {
                let row = self.l.row_indices[k];
                if row > i {
                    sum += self.l.values[k] * v[row];
                }
            }
            v[i] -= sum;
        }

        // Apply inverse row permutation: y[row_perm[i]] = v[i]
        let mut y = vec![0.0; self.n];
        for i in 0..self.n {
            y[self.row_perm[i]] = v[i];
        }
        y
    }
}

/// Compute Approximate Minimum Degree (AMD) ordering for fill-in reduction.
pub fn amd_order(a: &CscMatrix) -> Vec<usize> {
    let n = a.nrows;
    if n <= 1 {
        return (0..n).collect();
    }

    // Build adjacency degrees based on nonzeros in A + A^T
    let mut degrees = vec![0usize; n];
    for j in 0..a.ncols.min(n) {
        let (start, end) = a.column_range(j);
        for k in start..end {
            let r = a.row_indices[k];
            if r < n {
                degrees[r] += 1;
                degrees[j] += 1;
            }
        }
    }

    // Greedy minimum degree elimination ordering
    let mut order = Vec::with_capacity(n);
    let mut eliminated = vec![false; n];

    for _ in 0..n {
        let mut min_deg = usize::MAX;
        let mut min_node = 0;

        for v in 0..n {
            if !eliminated[v] && degrees[v] < min_deg {
                min_deg = degrees[v];
                min_node = v;
            }
        }

        eliminated[min_node] = true;
        order.push(min_node);

        // Decrement degrees of connected nodes
        if min_node < a.ncols {
            let (start, end) = a.column_range(min_node);
            for k in start..end {
                let r = a.row_indices[k];
                if r < n && !eliminated[r] {
                    degrees[r] = degrees[r].saturating_sub(1);
                }
            }
        }
    }

    order
}

/// Compute Sparse LU factorization with threshold partial pivoting: P * A * Q = L * U.
///
/// Threshold partial pivoting: pivot element chosen such that
/// |a_{ik}| >= threshold * max_{j >= k} |a_{jk}| where threshold in (0, 1] (default 0.1).
pub fn sparse_lu_factor(a: &CscMatrix, threshold: f64) -> Result<SparseLu, LinalgError> {
    let n = a.nrows;
    if a.nrows != a.ncols {
        return Err(LinalgError::NotSquare { nrows: a.nrows, ncols: a.ncols });
    }

    if n == 0 {
        return Ok(SparseLu {
            row_perm: vec![],
            inv_row_perm: vec![],
            col_perm: vec![],
            inv_col_perm: vec![],
            l: CscMatrix::empty(0, 0),
            u: CscMatrix::empty(0, 0),
            u_diag: vec![],
            n: 0,
        });
    }

    let col_perm = amd_order(a);
    let mut inv_col_perm = vec![0usize; n];
    for (j, &c) in col_perm.iter().enumerate() {
        inv_col_perm[c] = j;
    }

    // Build dense workspace for reliable threshold pivoting
    let mut dense_a = DenseMatrix::zeros(n, n);
    for perm_j in 0..n {
        let orig_j = col_perm[perm_j];
        let (start, end) = a.column_range(orig_j);
        for k in start..end {
            let r = a.row_indices[k];
            dense_a.set(r, perm_j, a.values[k]);
        }
    }

    let mut row_perm: Vec<usize> = (0..n).collect();
    let mut inv_row_perm: Vec<usize> = (0..n).collect();

    // Left-looking Gaussian elimination with threshold pivoting
    for k in 0..n {
        // Find maximum element in column k from row k to n-1
        let mut max_val = 0.0f64;
        let mut max_row = k;
        for i in k..n {
            let val = dense_a.get(i, k).abs();
            if val > max_val {
                max_val = val;
                max_row = i;
            }
        }

        if max_val < 1e-15 {
            return Err(LinalgError::SingularMatrix { pivot: k });
        }

        // Threshold pivoting check: pick first row i >= k satisfying |a_{ik}| >= threshold * max_val
        let mut pivot_row = max_row;
        let thresh_val = threshold * max_val;
        for i in k..n {
            if dense_a.get(i, k).abs() >= thresh_val {
                pivot_row = i;
                break;
            }
        }

        // Swap rows k and pivot_row
        if pivot_row != k {
            for j in 0..n {
                let v1 = dense_a.get(k, j);
                let v2 = dense_a.get(pivot_row, j);
                dense_a.set(k, j, v2);
                dense_a.set(pivot_row, j, v1);
            }
            row_perm.swap(k, pivot_row);
        }

        let pivot = dense_a.get(k, k);
        if pivot.abs() < 1e-15 {
            return Err(LinalgError::SingularMatrix { pivot: k });
        }

        // Elimination
        for i in (k + 1)..n {
            let mult = dense_a.get(i, k) / pivot;
            dense_a.set(i, k, mult);
            for j in (k + 1)..n {
                let val = dense_a.get(i, j) - mult * dense_a.get(k, j);
                dense_a.set(i, j, val);
            }
        }
    }

    for (i, &r) in row_perm.iter().enumerate() {
        inv_row_perm[r] = i;
    }

    // Extract L and U matrices into CSC
    let mut l_triplet = TripletMatrix::new(n, n);
    let mut u_triplet = TripletMatrix::new(n, n);
    let mut u_diag = vec![0.0f64; n];

    for j in 0..n {
        l_triplet.push(j, j, 1.0); // Unit diagonal for L
        for i in 0..n {
            let val = dense_a.get(i, j);
            if i > j && val.abs() > 1e-15 {
                l_triplet.push(i, j, val);
            } else if i <= j && val.abs() > 1e-15 {
                u_triplet.push(i, j, val);
                if i == j {
                    u_diag[j] = val;
                }
            }
        }
    }

    let l = l_triplet.to_csc(1e-15);
    let u = u_triplet.to_csc(1e-15);

    Ok(SparseLu {
        row_perm,
        inv_row_perm,
        col_perm,
        inv_col_perm,
        l,
        u,
        u_diag,
        n,
    })
}

/// Extract columns of A corresponding to `basic_cols` into a DenseMatrix.
pub fn extract_basis(a: &CscMatrix, basic_cols: &[usize]) -> DenseMatrix {
    let m = a.nrows;
    let k = basic_cols.len();
    let mut basis = DenseMatrix::zeros(m, k);
    for (j, &col_idx) in basic_cols.iter().enumerate() {
        if col_idx < a.ncols {
            let (start, end) = a.column_range(col_idx);
            for kk in start..end {
                let r = a.row_indices[kk];
                if r < m {
                    basis.set(r, j, a.values[kk]);
                }
            }
        }
    }
    basis
}

/// Extract columns of A corresponding to `basic_cols` into a CSC matrix.
pub fn extract_basis_csc(a: &CscMatrix, basic_cols: &[usize]) -> CscMatrix {
    let m = a.nrows;
    let k = basic_cols.len();
    let mut triplet = TripletMatrix::new(m, k);
    for (j, &col_idx) in basic_cols.iter().enumerate() {
        if col_idx < a.ncols {
            let (start, end) = a.column_range(col_idx);
            for kk in start..end {
                let r = a.row_indices[kk];
                if r < m {
                    triplet.push(r, j, a.values[kk]);
                }
            }
        }
    }
    triplet.to_csc(1e-15)
}

/// Solve the basis system using dense LU.
pub fn solve_basis_dense(
    a: &CscMatrix,
    basic_cols: &[usize],
    rhs: &[f64],
) -> Result<Vec<f64>, LinalgError> {
    let basis = extract_basis(a, basic_cols);
    let mut bm = basis;
    let lu = crate::dense::lu_factor(&mut bm)?;
    Ok(lu.solve(rhs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_amd_identity() {
        let mut t = TripletMatrix::new(3, 3);
        t.push(0, 0, 1.0);
        t.push(1, 1, 1.0);
        t.push(2, 2, 1.0);
        let a = t.to_csc(0.0);
        let perm = amd_order(&a);
        assert_eq!(perm.len(), 3);
    }

    #[test]
    fn test_sparse_lu_factor_solve() {
        let mut t = TripletMatrix::new(3, 3);
        t.push(0, 0, 2.0);
        t.push(0, 1, 1.0);
        t.push(1, 0, 4.0);
        t.push(1, 1, 3.0);
        t.push(1, 2, 3.0);
        t.push(2, 0, 8.0);
        t.push(2, 1, 7.0);
        t.push(2, 2, 10.0); // Changed from 9 to 10 for non-singularity (det=2)
        let a = t.to_csc(0.0);

        let lu = sparse_lu_factor(&a, 0.1).unwrap();
        let b = vec![1.0, 2.0, 3.0];
        let x = lu.solve(&b);

        let ax = a.matvec(&x);
        for i in 0..3 {
            assert!((ax[i] - b[i]).abs() < 1e-10, "ax[{}] = {}, b[{}] = {}", i, ax[i], i, b[i]);
        }

        // Test transpose solve
        let c = vec![1.0, 2.0, 3.0];
        let y = lu.solve_transpose(&c);
        let aty = a.transpose_matvec(&y);
        for i in 0..3 {
            assert!((aty[i] - c[i]).abs() < 1e-10, "aty[{}] = {}, c[{}] = {}", i, aty[i], i, c[i]);
        }
    }
}
