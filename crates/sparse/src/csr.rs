//! Compressed Sparse Row (CSR) matrix.
//!
//! Dual of CSC — row-oriented storage for efficient row slicing and
//! constraint evaluation.

/// Compressed Sparse Row matrix.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointers: `row_ptrs[i]` is the start index for row `i`.
    pub row_ptrs: Vec<usize>,
    /// Column indices of non-zero entries.
    pub col_indices: Vec<usize>,
    /// Non-zero values.
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Create an empty CSR matrix.
    pub fn empty(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_ptrs: vec![0; nrows + 1],
            col_indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Number of non-zeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Get column indices and values for row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let start = self.row_ptrs[i];
        let end = self.row_ptrs[i + 1];
        (&self.col_indices[start..end], &self.values[start..end])
    }

    /// Compute the dot product of row `i` with vector `x`.
    #[inline]
    pub fn dot_row(&self, i: usize, x: &[f64]) -> f64 {
        let (cols, vals) = self.row(i);
        let mut sum = 0.0;
        for (k, &j) in cols.iter().enumerate() {
            sum += vals[k] * x[j];
        }
        sum
    }

    /// Compute `A * x` for a dense vector `x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.ncols);
        let mut y = vec![0.0; self.nrows];
        for i in 0..self.nrows {
            y[i] = self.dot_row(i, x);
        }
        y
    }

    /// Compute the number of non-zeros in each row.
    pub fn row_lengths(&self) -> Vec<usize> {
        (0..self.nrows)
            .map(|i| self.row_ptrs[i + 1] - self.row_ptrs[i])
            .collect()
    }
}

impl From<&super::CscMatrix> for CsrMatrix {
    /// Convert CSC to CSR by scanning all entries column-by-column.
    fn from(csc: &super::CscMatrix) -> Self {
        // Count entries per row
        let mut row_counts = vec![0usize; csc.nrows];
        for &r in &csc.row_indices {
            row_counts[r] += 1;
        }

        // Build row pointers
        let mut row_ptrs = vec![0usize; csc.nrows + 1];
        for i in 0..csc.nrows {
            row_ptrs[i + 1] = row_ptrs[i] + row_counts[i];
        }

        let nnz = csc.nnz();
        let mut col_indices = vec![0usize; nnz];
        let mut values = vec![0.0f64; nnz];

        let mut cursor = row_ptrs.clone();
        for j in 0..csc.ncols {
            let (start, end) = csc.column_range(j);
            for k in start..end {
                let r = csc.row_indices[k];
                let pos = cursor[r];
                col_indices[pos] = j;
                values[pos] = csc.values[k];
                cursor[r] += 1;
            }
        }

        Self {
            nrows: csc.nrows,
            ncols: csc.ncols,
            row_ptrs,
            col_indices,
            values,
        }
    }
}
