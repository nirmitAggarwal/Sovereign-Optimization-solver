//! Sparse matrix utility operations.
//!
//! These are free functions operating on CSC/CSR matrices for operations
//! that don't naturally belong to a single matrix type.

/// Permute rows of a CSC matrix according to a permutation vector.
///
/// `perm[i] = j` means row `i` of the original becomes row `j` in the result.
pub fn permute_rows(csc: &super::CscMatrix, perm: &[usize]) -> super::CscMatrix {
    assert_eq!(perm.len(), csc.nrows);
    let mut result = super::CscMatrix::empty(csc.nrows, csc.ncols);

    // Copy column pointers
    result.col_ptrs = csc.col_ptrs.clone();
    result.row_indices = vec![0; csc.nnz()];
    result.values = csc.values.clone();

    for k in 0..csc.nnz() {
        result.row_indices[k] = perm[csc.row_indices[k]];
    }

    // Re-sort columns since row indices changed
    result.sort_columns();
    result
}

/// Permute columns of a CSC matrix.
///
/// `perm[j] = k` means column `j` of the original becomes column `k` in the result.
pub fn permute_columns(csc: &super::CscMatrix, perm: &[usize]) -> super::CscMatrix {
    assert_eq!(perm.len(), csc.ncols);

    // Build transposed permutation
    let mut inv_perm = vec![0usize; csc.ncols];
    for (j, &k) in perm.iter().enumerate() {
        inv_perm[k] = j;
    }

    // Collect all entries with new column indices
    let mut new_col_indices: Vec<(usize, usize, f64)> = Vec::with_capacity(csc.nnz());
    for j in 0..csc.ncols {
        let orig_j = inv_perm[j]; // original column that maps to j
        let (start, end) = csc.column_range(orig_j);
        for k in start..end {
            new_col_indices.push((csc.row_indices[k], j, csc.values[k]));
        }
    }

    // Sort by column, then row
    new_col_indices.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));

    // Build CSC
    let mut col_ptrs = vec![0usize; csc.ncols + 1];
    let mut row_indices = Vec::with_capacity(csc.nnz());
    let mut values = Vec::with_capacity(csc.nnz());

    let mut prev_col = 0;
    for &(r, c, v) in &new_col_indices {
        while prev_col < c {
            prev_col += 1;
            col_ptrs[prev_col] = row_indices.len();
        }
        row_indices.push(r);
        values.push(v);
    }
    while prev_col < csc.ncols {
        prev_col += 1;
        col_ptrs[prev_col] = row_indices.len();
    }

    unsafe {
        super::CscMatrix::from_raw_parts(csc.nrows, csc.ncols, col_ptrs, row_indices, values)
    }
}

/// Extract a submatrix by selecting a subset of rows and columns.
pub fn submatrix(
    csc: &super::CscMatrix,
    rows: &[usize],
    cols: &[usize],
) -> super::CscMatrix {
    let nrows = rows.len();
    let ncols = cols.len();

    // Map original row indices to new row indices
    let mut row_map = std::collections::HashMap::new();
    for (new_r, &orig_r) in rows.iter().enumerate() {
        row_map.insert(orig_r, new_r);
    }

    let _result = super::CscMatrix::empty(nrows, ncols);
    let mut new_col_ptrs = vec![0usize; ncols + 1];
    let mut new_row_indices = Vec::new();
    let mut new_values = Vec::new();

    for (new_j, &orig_j) in cols.iter().enumerate() {
        let (start, end) = csc.column_range(orig_j);
        for k in start..end {
            if let Some(&new_r) = row_map.get(&csc.row_indices[k]) {
                new_row_indices.push(new_r);
                new_values.push(csc.values[k]);
            }
        }
        new_col_ptrs[new_j + 1] = new_row_indices.len();
    }

    unsafe {
        super::CscMatrix::from_raw_parts(nrows, ncols, new_col_ptrs, new_row_indices, new_values)
    }
}

/// Scale all values in a CSC matrix by a constant.
pub fn scale(csc: &mut super::CscMatrix, alpha: f64) {
    for v in &mut csc.values {
        *v *= alpha;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_permute_rows() {
        let dense = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let csc = super::super::CscMatrix::from_dense(&dense, 0.0);
        // Swap rows: [1, 0]
        let perm = vec![1, 0];
        let result = permute_rows(&csc, &perm);
        // After swap: row 0 should be [3, 4], row 1 should be [1, 2]
        assert!((result.dot_row(0, &[1.0, 1.0]) - 7.0).abs() < 1e-12);
        assert!((result.dot_row(1, &[1.0, 1.0]) - 3.0).abs() < 1e-12);
    }
}
