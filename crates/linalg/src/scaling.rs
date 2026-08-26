//! Infinity-norm scaling for constraint matrices.
//!
//! Scaling normalizes rows and columns of the constraint matrix A to have
//! unit infinity norm. This is critical for numerical stability in LP/MILP
//! solvers, especially for ill-conditioned problems from industrial applications
//! (refinery scheduling, power dispatch).
//!
//! The algorithm:
//! 1. Row scaling: divide each row by its infinity norm
//! 2. Column scaling: divide each column by its infinity norm
//! 3. Iterate until convergence (typically 5-10 iterations)

use sovereign_sparse::CscMatrix;

/// Scaling factors for the constraint matrix.
#[derive(Debug, Clone)]
pub struct ScalingFactors {
    /// Row scale factors: divide row i by row_scale[i].
    pub row_scale: Vec<f64>,
    /// Column scale factors: divide column j by col_scale[j].
    pub col_scale: Vec<f64>,
    /// Number of scaling iterations performed.
    pub iterations: usize,
}

/// Apply infinity-norm scaling to a CSC matrix.
///
/// Returns the scaled matrix and the scaling factors (for later unscaling).
pub fn infinity_norm_scale(a: &CscMatrix, max_iter: usize, tol: f64) -> (CscMatrix, ScalingFactors) {
    let nrows = a.nrows;
    let ncols = a.ncols;

    let mut row_scale = vec![1.0f64; nrows];
    let mut col_scale = vec![1.0f64; ncols];

    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;

        // Column scaling: divide each column by its infinity norm
        let mut max_change = 0.0f64;
        for j in 0..ncols {
            let (start, end) = a.column_range(j);
            if start == end {
                continue;
            }
            // Compute column infinity norm (after row scaling)
            let mut col_norm = 0.0f64;
            for k in start..end {
                let val = a.values[k].abs() * row_scale[a.row_indices[k]];
                col_norm = col_norm.max(val);
            }
            if col_norm > 1e-15 {
                let new_scale = 1.0 / col_norm;
                let change = (new_scale / col_scale[j] - 1.0).abs();
                max_change = max_change.max(change);
                col_scale[j] = new_scale;
            }
        }

        // Row scaling: divide each row by its infinity norm
        let mut row_norms = vec![0.0f64; nrows];
        for j in 0..ncols {
            let (start, end) = a.column_range(j);
            for k in start..end {
                let r = a.row_indices[k];
                let val = a.values[k].abs() * col_scale[j];
                row_norms[r] = row_norms[r].max(val);
            }
        }
        for i in 0..nrows {
            if row_norms[i] > 1e-15 {
                let new_scale = 1.0 / row_norms[i];
                let change = (new_scale / row_scale[i] - 1.0).abs();
                max_change = max_change.max(change);
                row_scale[i] = new_scale;
            }
        }

        if max_change < tol {
            break;
        }
    }

    // Build scaled matrix: A_scaled[i,j] = row_scale[i] * A[i,j] * col_scale[j]
    let mut scaled_triplet = sovereign_sparse::TripletMatrix::new(nrows, ncols);
    for j in 0..ncols {
        let (start, end) = a.column_range(j);
        for k in start..end {
            let r = a.row_indices[k];
            let val = row_scale[r] * a.values[k] * col_scale[j];
            if val.abs() > 1e-15 {
                scaled_triplet.push(r, j, val);
            }
        }
    }

    let scaled_a = scaled_triplet.to_csc(1e-15);

    (scaled_a, ScalingFactors { row_scale, col_scale, iterations })
}

/// Unscale a solution vector using the scaling factors.
///
/// Given x_scaled (solution of scaled system), compute x = col_scale .* x_scaled.
pub fn unscale_solution(x_scaled: &[f64], col_scale: &[f64]) -> Vec<f64> {
    x_scaled.iter().zip(col_scale.iter()).map(|(x, s)| x / s).collect()
}

/// Unscale RHS using row scaling factors.
pub fn unscale_rhs(b_scaled: &[f64], row_scale: &[f64]) -> Vec<f64> {
    b_scaled.iter().zip(row_scale.iter()).map(|(b, s)| b / s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_scaling() {
        let mut t = sovereign_sparse::TripletMatrix::new(2, 2);
        t.push(0, 0, 1.0);
        t.push(1, 1, 1.0);
        let a = t.to_csc(0.0);

        let (scaled, factors) = infinity_norm_scale(&a, 10, 1e-10);
        // Identity should already be well-scaled
        assert_eq!(factors.iterations, 1);
        // Scaled matrix should be close to identity
        let v = scaled.column_dense(0);
        assert!((v[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_large_coefficients() {
        // Matrix with very different row/column scales
        let mut t = sovereign_sparse::TripletMatrix::new(2, 2);
        t.push(0, 0, 1000.0);
        t.push(0, 1, 0.001);
        t.push(1, 0, 0.001);
        t.push(1, 1, 1000.0);
        let a = t.to_csc(0.0);

        let (scaled, _factors) = infinity_norm_scale(&a, 10, 1e-10);
        // After scaling, all entries should be close to 1.0 or smaller
        for j in 0..2 {
            let (start, end) = scaled.column_range(j);
            for k in start..end {
                assert!(scaled.values[k].abs() <= 1.0 + 1e-10,
                    "scaled value {} exceeds 1.0", scaled.values[k]);
            }
        }
    }

    #[test]
    fn test_unscale_solution() {
        let col_scale = vec![2.0, 0.5];
        let x_scaled = vec![4.0, 1.0];
        let x = unscale_solution(&x_scaled, &col_scale);
        assert!((x[0] - 2.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
    }
}
