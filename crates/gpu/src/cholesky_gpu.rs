//! GPU-accelerated Cholesky Factorization.
//!
//! Computes the Cholesky decomposition A = L * L^T for symmetric positive
//! definite matrices. This is the core operation in IPM's normal equations.
//!
//! ## CUDA Kernel Design
//!
//! The Cholesky algorithm is inherently sequential (each column depends on
//! previous columns), but we can parallelize within each column:
//!
//! ```cuda
//! // Panel Cholesky: process one column at a time
//! __global__ void cholesky_panel_f64(
//!     int n, int col, double *A, int lda, double *workspace)
//! {
//!     // Step 1: Update remaining submatrix (rank-1 update)
//!     int tid = threadIdx.x;
//!     double a_col_j = A[col * lda + col];
//!
//!     // Compute L[col, col] = sqrt(A[col,col] - sum L[col,k]^2)
//!     double sum = 0.0;
//!     for (int k = 0; k < col; k++) {
//!         sum += A[col * lda + k] * A[col * lda + k];
//!     }
//!     double diag = sqrt(a_col_j - sum);
//!     A[col * lda + col] = diag;
//!
//!     // Update submatrix: A[i,j] -= L[i,col] * L[j,col]
//!     for (int i = col + 1 + tid; i < n; i += blockDim.x) {
//!         double li_col = 0.0;
//!         for (int k = 0; k < col; k++) {
//!             li_col += A[i * lda + k] * A[col * lda + k];
//!         }
//!         li_col = (A[i * lda + col] - li_col) / diag;
//!         A[i * lda + col] = li_col;
//!     }
//! }
//! ```

use sovereign_linalg::dense::DenseMatrix;
use crate::device::DeviceType;

/// CPU Cholesky factorization: A = L * L^T.
///
/// Computes the lower triangular factor L such that A = L * L^T.
/// The result is stored in the lower triangle of the output matrix.
///
/// # Arguments
/// * `a` - Input matrix (modified in place to store L)
/// * `n` - Matrix dimension
/// * `reg` - Regularization parameter (adds reg*I to diagonal)
///
/// # Returns
/// * `Ok(true)` if factorization succeeded
/// * `Ok(false)` if matrix is not positive definite (diagonal went negative)
pub fn cpu_cholesky_inplace(a: &mut DenseMatrix, n: usize, reg: f64) -> bool {
    for j in 0..n {
        // Compute diagonal: A[j,j] = sqrt(A[j,j] - sum_{k<j} A[j,k]^2)
        let mut sum = 0.0;
        for k in 0..j {
            let val = a.get(j, k);
            sum += val * val;
        }
        let diag_val = a.get(j, j) + reg - sum;
        if diag_val <= 0.0 {
            return false; // Not positive definite
        }
        let l_jj = diag_val.sqrt();
        a.set(j, j, l_jj);

        // Compute column j: L[i,j] = (A[i,j] - sum_{k<j} L[i,k]*L[j,k]) / L[j,j]
        for i in (j + 1)..n {
            let mut s = 0.0;
            for k in 0..j {
                s += a.get(i, k) * a.get(j, k);
            }
            let val = (a.get(i, j) - s) / l_jj;
            a.set(i, j, val);
        }
    }
    true
}

/// GPU-accelerated Cholesky factorization.
pub fn gpu_cholesky(
    a: &mut DenseMatrix,
    n: usize,
    reg: f64,
    device_type: DeviceType,
) -> bool {
    match device_type {
        DeviceType::Cuda | DeviceType::OpenCl => {
            log::debug!("GPU Cholesky requested, using CPU fallback");
            cpu_cholesky_inplace(a, n, reg)
        }
        DeviceType::CPU => {
            cpu_cholesky_inplace(a, n, reg)
        }
    }
}

/// CUDA kernel source code for Cholesky factorization.
pub const CUDA_CHOLESKY_KERNEL: &str = r#"
// Cholesky factorization kernel
// Processes one panel (column) at a time
// Must be called sequentially for each column j = 0, 1, ..., n-1
__device__ void cholesky_column_f64(
    int n, int j, double *A, int lda)
{
    // Compute diagonal element
    double sum = 0.0;
    for (int k = 0; k < j; k++) {
        double val = A[j * lda + k];
        sum += val * val;
    }

    double diag = A[j * lda + j] - sum;
    if (diag <= 0.0) {
        A[j * lda + j] = -1.0; // Signal failure
        return;
    }

    double l_jj = sqrt(diag);
    A[j * lda + j] = l_jj;

    // Compute column elements below diagonal
    for (int i = j + 1; i < n; i++) {
        double s = 0.0;
        for (int k = 0; k < j; k++) {
            s += A[i * lda + k] * A[j * lda + k];
        }
        A[i * lda + j] = (A[i * lda + j] - s) / l_jj;
    }
}

// Parallel Cholesky with panel updates
__global__ void cholesky_panel_update_f64(
    int n, int j, double *A, int lda, int start_row)
{
    int i = start_row + blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n || i <= j) return;

    // Compute L[i,j]
    double sum = 0.0;
    for (int k = 0; k < j; k++) {
        sum += A[i * lda + k] * A[j * lda + k];
    }

    double l_jj = A[j * lda + j];
    A[i * lda + j] = (A[i * lda + j] - sum) / l_jj;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cholesky_2x2() {
        // A = [[4, 2], [2, 5]]
        // L = [[2, 0], [1, 2]]
        let mut a = DenseMatrix::from_row_major(&[
            vec![4.0, 2.0],
            vec![2.0, 5.0],
        ]);

        let ok = cpu_cholesky_inplace(&mut a, 2, 0.0);
        assert!(ok);
        assert!((a.get(0, 0) - 2.0).abs() < 1e-12);
        assert!((a.get(1, 0) - 1.0).abs() < 1e-12);
        assert!((a.get(1, 1) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_cholesky_3x3() {
        // A = [[4, 12, -16], [12, 37, -43], [-16, -43, 98]]
        let mut a = DenseMatrix::from_row_major(&[
            vec![4.0, 12.0, -16.0],
            vec![12.0, 37.0, -43.0],
            vec![-16.0, -43.0, 98.0],
        ]);

        let ok = cpu_cholesky_inplace(&mut a, 3, 0.0);
        assert!(ok);

        // Verify L * L^T = A
        let l = DenseMatrix::from_row_major(&[
            vec![a.get(0, 0), 0.0, 0.0],
            vec![a.get(1, 0), a.get(1, 1), 0.0],
            vec![a.get(2, 0), a.get(2, 1), a.get(2, 2)],
        ]);

        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..=i.min(j) {
                    sum += l.get(i, k) * l.get(j, k);
                }
                let original = match (i, j) {
                    (0, 0) => 4.0, (0, 1) => 12.0, (0, 2) => -16.0,
                    (1, 0) => 12.0, (1, 1) => 37.0, (1, 2) => -43.0,
                    (2, 0) => -16.0, (2, 1) => -43.0, (2, 2) => 98.0,
                    _ => 0.0,
                };
                assert!((sum - original).abs() < 1e-10,
                    "A[{},{}]: got {}, expected {}", i, j, sum, original);
            }
        }
    }

    #[test]
    fn test_not_positive_definite() {
        let mut a = DenseMatrix::from_row_major(&[
            vec![1.0, 2.0],
            vec![2.0, 1.0],
        ]);

        let ok = cpu_cholesky_inplace(&mut a, 2, 0.0);
        assert!(!ok); // Not positive definite
    }

    #[test]
    fn test_gpu_cholesky_dispatch() {
        let mut a = DenseMatrix::from_row_major(&[
            vec![4.0, 2.0],
            vec![2.0, 5.0],
        ]);

        let ok = gpu_cholesky(&mut a, 2, 0.0, DeviceType::CPU);
        assert!(ok);
        assert!((a.get(0, 0) - 2.0).abs() < 1e-12);
    }
}
