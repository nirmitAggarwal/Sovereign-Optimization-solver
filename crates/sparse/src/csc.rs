//! Compressed Sparse Column (CSC) matrix.
//!
//! Storage layout (column-oriented):
//! ```text
//!   col_ptrs:  [0, 3, 5, 8]        — column boundaries (len = ncols + 1)
//!   row_indices: [0, 1, 3, 0, 2, 1, 2, 3]  — row indices of non-zeros
//!   values:     [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]  — values
//! ```

/// Compressed Sparse Column matrix.
///
/// The canonical format for LP solver internals. Supports efficient column
/// slicing, dot products, and triangular solves.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Column pointers: `col_ptrs[j]` is the start index in `row_indices`/`values`
    /// for column `j`. Length is `ncols + 1`.
    pub col_ptrs: Vec<usize>,
    /// Row indices of non-zero entries. Length = number of non-zeros.
    pub row_indices: Vec<usize>,
    /// Non-zero values. Same length as `row_indices`.
    pub values: Vec<f64>,
}

impl CscMatrix {
    /// Create a CSC matrix from raw components (no validation).
    ///
    /// # Safety contract (caller must verify):
    /// - `col_ptrs` has length `ncols + 1`
    /// - `col_ptrs[0] == 0` and `col_ptrs[ncols] == row_indices.len()`
    /// - `row_indices.len() == values.len()`
    /// - Row indices are sorted within each column and in-bounds
    pub unsafe fn from_raw_parts(
        nrows: usize,
        ncols: usize,
        col_ptrs: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Self {
        Self { nrows, ncols, col_ptrs, row_indices, values }
    }

    /// Create an empty (all-zeros) CSC matrix.
    pub fn empty(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptrs: vec![0; ncols + 1],
            row_indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Create from a dense matrix (for testing / small problems).
    pub fn from_dense(dense: &[Vec<f64>], drop_tol: f64) -> Self {
        let nrows = dense.len();
        let ncols = if nrows > 0 { dense[0].len() } else { 0 };
        let mut col_ptrs = Vec::with_capacity(ncols + 1);
        let mut row_indices = Vec::new();
        let mut values = Vec::new();

        col_ptrs.push(0);
        for j in 0..ncols {
            for i in 0..nrows {
                let v = dense[i][j];
                if v.abs() > drop_tol {
                    row_indices.push(i);
                    values.push(v);
                }
            }
            col_ptrs.push(row_indices.len());
        }

        Self { nrows, ncols, col_ptrs, row_indices, values }
    }

    /// Number of non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Return the non-zero entries in column `j` as `(row_index, value)` pairs.
    #[inline]
    pub fn column(&self, j: usize) -> &[(usize, f64)] {
        let start = self.col_ptrs[j];
        let end = self.col_ptrs[j + 1];
        // Safety: row_indices and values are parallel arrays
        unsafe {
            std::slice::from_raw_parts(
                self.row_indices[start..].as_ptr() as *const (usize, f64),
                end - start,
            )
        }
    }

    /// Get the start/end indices for column `j` in the values array.
    #[inline]
    pub fn column_range(&self, j: usize) -> (usize, usize) {
        (self.col_ptrs[j], self.col_ptrs[j + 1])
    }

    /// Number of non-zeros in column `j`.
    #[inline]
    pub fn column_length(&self, j: usize) -> usize {
        self.col_ptrs[j + 1] - self.col_ptrs[j]
    }

    /// Number of non-zeros in row `i`.
    pub fn row_length(&self, i: usize) -> usize {
        self.row_indices[self.col_ptrs[0]..self.col_ptrs[self.ncols]]
            .iter()
            .filter(|&&r| r == i)
            .count()
    }

    /// Compute the dot product of column `j` with a dense vector `x`.
    ///
    /// Returns `sum_i A[i,j] * x[i]` by iterating only over non-zeros in column j.
    #[inline]
    pub fn dot_column(&self, j: usize, x: &[f64]) -> f64 {
        let (start, end) = self.column_range(j);
        let mut sum = 0.0;
        for k in start..end {
            sum += self.values[k] * x[self.row_indices[k]];
        }
        sum
    }

    /// Compute the dot product of row `i` with a dense vector `x`.
    ///
    /// Returns `sum_j A[i,j] * x[j]` — O(nnz) scan of entire matrix.
    /// For repeated row operations, consider converting to CSR.
    pub fn dot_row(&self, i: usize, x: &[f64]) -> f64 {
        let mut sum = 0.0;
        for j in 0..self.ncols {
            let (start, end) = self.column_range(j);
            for k in start..end {
                if self.row_indices[k] == i {
                    sum += self.values[k] * x[j];
                }
            }
        }
        sum
    }

    /// Extract column `j` as a dense vector.
    pub fn column_dense(&self, j: usize) -> Vec<f64> {
        let mut col = vec![0.0; self.nrows];
        let (start, end) = self.column_range(j);
        for k in start..end {
            col[self.row_indices[k]] = self.values[k];
        }
        col
    }

    /// Scale all values in column `j` by `alpha`.
    pub fn scale_column(&mut self, j: usize, alpha: f64) {
        let (start, end) = self.column_range(j);
        for k in start..end {
            self.values[k] *= alpha;
        }
    }

    /// Add `alpha * x` to column `j`, where `x` is a dense vector.
    /// This may insert new non-zeros, so it requires a full rebuild of column j.
    pub fn add_to_column(&mut self, j: usize, alpha: f64, x: &[f64]) {
        // For simplicity, collect new entries and rebuild
        let (start, end) = self.column_range(j);
        let mut entries: Vec<(usize, f64)> = Vec::new();

        // Existing entries in this column
        for k in start..end {
            let r = self.row_indices[k];
            entries.push((r, self.values[k] + alpha * x[r]));
        }

        // New entries from x that aren't already in the column
        for (i, &xi) in x.iter().enumerate() {
            if xi.abs() < 1e-15 {
                continue;
            }
            if !entries.iter().any(|(r, _)| *r == i) {
                let contribution = alpha * xi;
                if contribution.abs() > 1e-15 {
                    entries.push((i, contribution));
                }
            }
        }

        // Sort by row index
        entries.sort_by_key(|&(r, _)| r);
        entries.retain(|&(_, v)| v.abs() > 1e-15);

        // Rebuild: remove old column, insert new entries
        self.row_indices.drain(start..end);
        self.values.drain(start..end);

        for (k, (r, v)) in entries.into_iter().enumerate() {
            self.row_indices.insert(start + k, r);
            self.values.insert(start + k, v);
        }

        // Update column pointers for columns after j
        let diff = self.row_indices.len() - (self.col_ptrs[self.ncols]);
        for jj in (j + 1)..=self.ncols {
            self.col_ptrs[jj] += diff;
        }
    }

    /// Compute `A * x` for a dense vector `x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.ncols, "dimension mismatch");
        let mut y = vec![0.0; self.nrows];
        for j in 0..self.ncols {
            let (start, end) = self.column_range(j);
            let xj = x[j];
            for k in start..end {
                y[self.row_indices[k]] += self.values[k] * xj;
            }
        }
        y
    }

    /// Compute `A^T * x` for a dense vector `x`.
    pub fn transpose_matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.nrows, "dimension mismatch");
        let mut y = vec![0.0; self.ncols];
        for j in 0..self.ncols {
            let (start, end) = self.column_range(j);
            let mut sum = 0.0;
            for k in start..end {
                sum += self.values[k] * x[self.row_indices[k]];
            }
            y[j] = sum;
        }
        y
    }

    /// Compute the infinity norm of the matrix (max row-sum of absolute values).
    pub fn infinity_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.nrows];
        for k in 0..self.nnz() {
            row_sums[self.row_indices[k]] += self.values[k].abs();
        }
        row_sums.into_iter().fold(0.0f64, f64::max)
    }

    /// Sort each column's entries by row index (needed after incremental construction).
    pub fn sort_columns(&mut self) {
        for j in 0..self.ncols {
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            if end <= start + 1 {
                continue;
            }
            // Zip row_indices and values, sort by row_index, unzip
            let mut pairs: Vec<(usize, f64)> = (start..end)
                .map(|k| (self.row_indices[k], self.values[k]))
                .collect();
            pairs.sort_unstable_by_key(|&(r, _)| r);
            for (k, (r, v)) in pairs.into_iter().enumerate() {
                self.row_indices[start + k] = r;
                self.values[start + k] = v;
            }
        }
    }

    /// Drop explicit zeros (values with |val| < tol).
    pub fn drop_zeros(&mut self, tol: f64) {
        let mut keep = Vec::with_capacity(self.nnz());
        for k in 0..self.nnz() {
            keep.push(self.values[k].abs() > tol);
        }

        let mut new_row_indices = Vec::new();
        let mut new_values = Vec::new();
        let mut new_col_ptrs = vec![0usize; self.ncols + 1];

        for j in 0..self.ncols {
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            for k in start..end {
                if keep[k] {
                    new_row_indices.push(self.row_indices[k]);
                    new_values.push(self.values[k]);
                }
            }
            new_col_ptrs[j + 1] = new_row_indices.len();
        }

        self.row_indices = new_row_indices;
        self.values = new_values;
        self.col_ptrs = new_col_ptrs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_dense() {
        let dense = vec![
            vec![1.0, 0.0, 3.0],
            vec![0.0, 4.0, 0.0],
            vec![0.0, 5.0, 6.0],
        ];
        let csc = CscMatrix::from_dense(&dense, 0.0);
        assert_eq!(csc.nrows, 3);
        assert_eq!(csc.ncols, 3);
        assert_eq!(csc.nnz(), 5);
    }

    #[test]
    fn test_matvec() {
        // [[1, 0, 3], [0, 4, 0], [0, 5, 6]] * [1, 2, 3] = [10, 8, 28]
        let dense = vec![
            vec![1.0, 0.0, 3.0],
            vec![0.0, 4.0, 0.0],
            vec![0.0, 5.0, 6.0],
        ];
        let csc = CscMatrix::from_dense(&dense, 0.0);
        let x = vec![1.0, 2.0, 3.0];
        let y = csc.matvec(&x);
        assert!((y[0] - 10.0).abs() < 1e-12);
        assert!((y[1] - 8.0).abs() < 1e-12);
        assert!((y[2] - 28.0).abs() < 1e-12);
    }

    #[test]
    fn test_transpose_matvec() {
        let dense = vec![
            vec![1.0, 0.0, 3.0],
            vec![0.0, 4.0, 0.0],
            vec![0.0, 5.0, 6.0],
        ];
        let csc = CscMatrix::from_dense(&dense, 0.0);
        let x = vec![1.0, 2.0, 3.0];
        let y = csc.transpose_matvec(&x);
        // A^T * [1,2,3]: col0=[1,0,0]·[1,2,3]=1, col1=[0,4,5]·[1,2,3]=23, col2=[3,0,6]·[1,2,3]=21
        assert!((y[0] - 1.0).abs() < 1e-12);
        assert!((y[1] - 23.0).abs() < 1e-12);
        assert!((y[2] - 21.0).abs() < 1e-12);
    }

    #[test]
    fn test_dot_column() {
        let dense = vec![
            vec![1.0, 0.0],
            vec![0.0, 2.0],
        ];
        let csc = CscMatrix::from_dense(&dense, 0.0);
        let x = vec![3.0, 4.0];
        assert!((csc.dot_column(0, &x) - 3.0).abs() < 1e-12);
        assert!((csc.dot_column(1, &x) - 8.0).abs() < 1e-12);
    }
}
