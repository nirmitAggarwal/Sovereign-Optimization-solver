//! Triplet (Coordinate / COO) matrix for incremental construction.
//!
//! This format is used during model building. Entries can be appended in any
//! order, then converted to CSC/CSR for solving.

/// Triplet matrix — stores (row, col, value) triples.
#[derive(Debug, Clone, Default)]
pub struct TripletMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_indices: Vec<usize>,
    pub col_indices: Vec<usize>,
    pub values: Vec<f64>,
}

impl TripletMatrix {
    /// Create an empty triplet matrix.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_indices: Vec::new(),
            col_indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Push a single entry.
    pub fn push(&mut self, row: usize, col: usize, value: f64) {
        debug_assert!(row < self.nrows && col < self.ncols);
        self.row_indices.push(row);
        self.col_indices.push(col);
        self.values.push(value);
    }

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Convert to CSC matrix, summing duplicate entries and dropping values with |val| <= drop_tol.
    pub fn to_csc(&self, drop_tol: f64) -> super::CscMatrix {
        let nrows = self.nrows;
        let ncols = self.ncols;

        // Group entries by (col, row) and sum duplicates
        let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(self.len());
        for k in 0..self.len() {
            if self.values[k].abs() > drop_tol {
                entries.push((self.col_indices[k], self.row_indices[k], self.values[k]));
            }
        }

        // Sort primarily by column, then by row
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Combine duplicates
        let mut unique_entries: Vec<(usize, usize, f64)> = Vec::with_capacity(entries.len());
        for (col, row, val) in entries {
            if let Some(last) = unique_entries.last_mut() {
                if last.0 == col && last.1 == row {
                    last.2 += val;
                    continue;
                }
            }
            unique_entries.push((col, row, val));
        }

        // Filter out any entries that cancelled out to zero
        unique_entries.retain(|&(_, _, val)| val.abs() > drop_tol);

        // Build col_ptrs, row_indices, values
        let mut col_ptrs = vec![0usize; ncols + 1];
        let mut row_indices = Vec::with_capacity(unique_entries.len());
        let mut values = Vec::with_capacity(unique_entries.len());

        let mut current_col = 0;
        for (col, row, val) in unique_entries {
            while current_col < col {
                current_col += 1;
                col_ptrs[current_col] = row_indices.len();
            }
            row_indices.push(row);
            values.push(val);
        }
        while current_col < ncols {
            current_col += 1;
            col_ptrs[current_col] = row_indices.len();
        }

        unsafe {
            super::CscMatrix::from_raw_parts(nrows, ncols, col_ptrs, row_indices, values)
        }
    }

    /// Convert to CSR matrix.
    pub fn to_csr(&self, drop_tol: f64) -> super::CsrMatrix {
        let csc = self.to_csc(drop_tol);
        super::CsrMatrix::from(&csc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_triplet_to_csc() {
        let mut t = TripletMatrix::new(3, 3);
        t.push(0, 0, 1.0);
        t.push(1, 1, 2.0);
        t.push(2, 2, 3.0);
        t.push(0, 2, 4.0);

        let csc = t.to_csc(0.0);
        assert_eq!(csc.nnz(), 4);
        assert_eq!(csc.nrows, 3);
        assert_eq!(csc.ncols, 3);

        // Column 0: row 0, val 1.0
        let (start, end) = csc.column_range(0);
        assert_eq!(end - start, 1);
        assert_eq!(csc.row_indices[start], 0);
        assert!((csc.values[start] - 1.0).abs() < 1e-12);

        // Column 2: rows 0 and 2
        let (start, end) = csc.column_range(2);
        assert_eq!(end - start, 2);
    }
}
