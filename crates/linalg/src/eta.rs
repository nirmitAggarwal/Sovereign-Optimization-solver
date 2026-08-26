//! Forest-Tomlin eta/row-wise basis update for the revised simplex method.
//!
//! Instead of full LU refactorization after each pivot, the Forest-Tomlin
//! method updates the basis factorization using a sparse eta vector (rank-1 update).
//!
//! This avoids the O(m³) cost of full refactorization when the eta vector
//! is sparse (which it typically is in practice).

use crate::dense::DenseMatrix;

/// A sparse eta vector representing a rank-1 update to the basis.
///
/// After a pivot on row p with direction d, the eta vector is:
///   eta = e_p - (1/d_p) * d
///
/// where e_p is the p-th standard basis vector and d is the simplex direction.
#[derive(Debug, Clone)]
pub struct EtaVector {
    /// Row index of the pivot element.
    pub pivot_row: usize,
    /// Non-zero elements of the eta vector (row_index, value), excluding the implicit 1.0 on the diagonal.
    pub entries: Vec<(usize, f64)>,
    /// The pivot element value (d_p).
    pub pivot_value: f64,
}

impl EtaVector {
    /// Create an eta vector from a simplex direction and pivot row.
    ///
    /// Given direction d and pivot row p, the eta is:
    ///   eta[i] = -d[i] / d[p]  for i != p
    ///   eta[p] = 1.0 (implicit)
    pub fn from_direction(d: &[f64], pivot_row: usize) -> Self {
        let pivot_value = d[pivot_row];
        let mut entries = Vec::new();

        for (i, &di) in d.iter().enumerate() {
            if i != pivot_row && di.abs() > 1e-15 {
                entries.push((i, -di / pivot_value));
            }
        }

        Self { pivot_row, entries, pivot_value }
    }

    /// Apply this eta to a dense matrix M (column-oriented): M <- E * M
    ///
    /// E is the eta matrix: E = I + e * v^T where e is the unit column
    /// at pivot_row and v contains the eta entries.
    pub fn apply_left(&self, m: &mut DenseMatrix) {
        for j in 0..m.ncols {
            let pivot_val = m.get(self.pivot_row, j);
            for &(i, eta_i) in &self.entries {
                let new_val = m.get(i, j) + eta_i * pivot_val;
                m.set(i, j, new_val);
            }
        }
    }

    /// Apply this eta to solve E * x = b (forward substitution).
    ///
    /// E is unit lower triangular with the eta entries below the diagonal.
    /// Solution: x[b] = b[pivot_row] (unchanged), x[i] = b[i] + eta[i] * b[pivot_row]
    pub fn solve_left(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        let pivot_val = b[self.pivot_row];
        for &(i, eta_i) in &self.entries {
            x[i] += eta_i * pivot_val;
        }
        x
    }

    /// Apply this eta to solve E^T * x = b (transpose forward substitution).
    ///
    /// E^T has the eta entries ABOVE the diagonal.
    /// Solution: x[i] = b[i] for i != pivot_row, x[pivot_row] = b[pivot_row] + sum(eta[j] * x[j])
    pub fn solve_transpose_left(&self, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        let mut sum = 0.0;
        for &(i, eta_i) in &self.entries {
            sum += eta_i * x[i];
        }
        x[self.pivot_row] += sum;
        x
    }
}

/// Forest-Tomlin basis update manager.
///
/// Stores a sequence of eta vectors and provides efficient solve operations
/// without forming the full basis matrix.
pub struct ForestTomlinUpdate {
    /// The eta vectors stored in order (most recent last).
    pub etas: Vec<EtaVector>,
    /// Maximum number of etas before refactorization is triggered.
    pub max_etas: usize,
}

impl ForestTomlinUpdate {
    /// Create a new Forest-Tomlin update manager.
    pub fn new(max_etas: usize) -> Self {
        Self { etas: Vec::new(), max_etas }
    }

    /// Add a new eta vector from a pivot.
    pub fn add_eta(&mut self, eta: EtaVector) {
        self.etas.push(eta);
    }

    /// Check if refactorization is needed.
    pub fn needs_refactor(&self) -> bool {
        self.etas.len() >= self.max_etas
    }

    /// Solve B * x = b using the eta sequence.
    ///
    /// B = E_1 * E_2 * ... * E_k * B_0
    /// So: B^{-1} = B_0^{-1} * E_k^{-1} * ... * E_1^{-1}
    /// And: x = B_0^{-1} * E_k^{-1} * ... * E_1^{-1} * b
    pub fn solve_with_etas(&self, b_0_inv: &DenseMatrix, b: &[f64]) -> Vec<f64> {
        // Apply etas in reverse order: E_k^{-1}, ..., E_1^{-1}
        let mut x = b.to_vec();
        for eta in self.etas.iter().rev() {
            x = eta.solve_left(&x);
        }
        // Apply base inverse
        let mut result = vec![0.0; b_0_inv.nrows];
        for i in 0..b_0_inv.nrows {
            let mut sum = 0.0;
            for j in 0..b_0_inv.ncols {
                sum += b_0_inv.get(i, j) * x[j];
            }
            result[i] = sum;
        }
        result
    }

    /// Solve B^T * y = c using the eta sequence.
    pub fn solve_transpose_with_etas(&self, b_0_inv: &DenseMatrix, c: &[f64]) -> Vec<f64> {
        // B^T = B_0^T * E_1^T * ... * E_k^T
        // B^{-T} = E_k^{-T} * ... * E_1^{-T} * B_0^{-T}
        // y = B^{-T} * c = E_k^{-T} * ... * E_1^{-T} * B_0^{-T} * c

        // First: B_0^{-T} * c
        let mut y = vec![0.0; b_0_inv.ncols];
        for j in 0..b_0_inv.ncols {
            let mut sum = 0.0;
            for i in 0..b_0_inv.nrows {
                sum += b_0_inv.get(i, j) * c[i];
            }
            y[j] = sum;
        }

        // Apply etas in forward order: E_1^{-T}, ..., E_k^{-T}
        for eta in &self.etas {
            y = eta.solve_transpose_left(&y);
        }

        y
    }

    /// Clear all etas (call after refactorization).
    pub fn clear(&mut self) {
        self.etas.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eta_from_direction() {
        let d = vec![2.0, 1.0, -1.0];
        let eta = EtaVector::from_direction(&d, 0);
        // eta[1] = -d[1]/d[0] = -1/2 = -0.5
        // eta[2] = -d[2]/d[0] = 1/2 = 0.5
        assert!((eta.pivot_value - 2.0).abs() < 1e-12);
        assert_eq!(eta.entries.len(), 2);
        assert!((eta.entries[0].1 - (-0.5)).abs() < 1e-12);
        assert!((eta.entries[1].1 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_eta_apply_left() {
        // 3x3 identity matrix
        let mut m = DenseMatrix::identity(3);
        // eta: pivot_row=0, entries=[(1, -0.5), (2, 0.5)]
        let eta = EtaVector { pivot_row: 0, entries: vec![(1, -0.5), (2, 0.5)], pivot_value: 2.0 };

        eta.apply_left(&mut m);

        // E = I + e0 * v^T = [[1,0,0],[-0.5,1,0],[0.5,0,1]]
        assert!((m.get(0, 0) - 1.0).abs() < 1e-12);
        assert!((m.get(1, 0) - (-0.5)).abs() < 1e-12);
        assert!((m.get(2, 0) - 0.5).abs() < 1e-12);
        assert!((m.get(1, 1) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_eta_solve_left() {
        let eta = EtaVector { pivot_row: 0, entries: vec![(1, -0.5), (2, 0.5)], pivot_value: 2.0 };
        let b = vec![2.0, 3.0, 1.0];
        let x = eta.solve_left(&b);
        // x[0] = b[0] = 2.0
        // x[1] = b[1] + eta[1]*b[0] = 3.0 + (-0.5)*2.0 = 2.0
        // x[2] = b[2] + eta[2]*b[0] = 1.0 + 0.5*2.0 = 2.0
        assert!((x[0] - 2.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
        assert!((x[2] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_forest_tomlin_update() {
        let mut ft = ForestTomlinUpdate::new(10);

        // Add two etas
        ft.add_eta(EtaVector { pivot_row: 0, entries: vec![(1, -0.5)], pivot_value: 2.0 });
        ft.add_eta(EtaVector { pivot_row: 1, entries: vec![(2, 0.3)], pivot_value: 1.0 });

        assert!(!ft.needs_refactor());
        assert_eq!(ft.etas.len(), 2);
    }
}
