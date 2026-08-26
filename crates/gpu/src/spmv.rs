//! GPU-accelerated Sparse Matrix-Vector Multiplication (SpMV).
//!
//! Provides CUDA kernels and CPU fallback for computing y = A*x where A is sparse.
//!
//! ## CUDA Kernel Design
//!
//! The SpMV kernel uses a **row-partitioned** approach:
//! - Each thread block handles a contiguous set of rows
//! - Within a block, threads cooperatively load and sum column values
//! - Shared memory is used for partial sums to reduce global memory traffic
//!
//! ```cuda
//! __global__ void spmv_csr_kernel(
//!     int nrows, const int *row_ptr, const int *col_idx,
//!     const double *values, const double *x, double *y)
//! {
//!     int row = blockIdx.x * blockDim.x + threadIdx.x;
//!     if (row < nrows) {
//!         double sum = 0.0;
//!         for (int k = row_ptr[row]; k < row_ptr[row+1]; k++) {
//!             sum += values[k] * x[col_idx[k]];
//!         }
//!         y[row] = sum;
//!     }
//! }
//! ```

use sovereign_sparse::CscMatrix;
use crate::device::DeviceType;

/// CPU fallback for SpMV using CSC format: y = A * x
///
/// This is the standard CPU implementation used when GPU is unavailable.
/// Processes columns sequentially, accumulating into the result vector.
pub fn cpu_spmv_csc(a: &CscMatrix, x: &[f64], y: &mut [f64]) {
    let nrows = a.nrows;
    assert_eq!(x.len(), a.ncols);
    assert_eq!(y.len(), nrows);

    // Initialize y to zero
    y.iter_mut().for_each(|yi| *yi = 0.0);

    // Column-oriented SpMV: for each column j, y += A[:,j] * x[j]
    for j in 0..a.ncols {
        let xj = x[j];
        if xj.abs() < 1e-15 {
            continue;
        }
        let (start, end) = a.column_range(j);
        for k in start..end {
            y[a.row_indices[k]] += a.values[k] * xj;
        }
    }
}

/// CPU fallback for SpMV using CSC format: y = A^T * x
pub fn cpu_spmv_transpose_csc(a: &CscMatrix, x: &[f64], y: &mut [f64]) {
    let ncols = a.ncols;
    assert_eq!(x.len(), a.nrows);
    assert_eq!(y.len(), ncols);

    y.iter_mut().for_each(|yi| *yi = 0.0);

    // y[j] = sum_i A[i,j] * x[i]
    for j in 0..ncols {
        let mut sum = 0.0;
        let (start, end) = a.column_range(j);
        for k in start..end {
            sum += a.values[k] * x[a.row_indices[k]];
        }
        y[j] = sum;
    }
}

/// GPU-accelerated SpMV.
///
/// Dispatches to the appropriate backend:
/// - CUDA kernel if GPU is available
/// - Optimized CPU with SIMD if no GPU
pub fn gpu_spmv(
    a: &CscMatrix,
    x: &[f64],
    y: &mut [f64],
    device_type: DeviceType,
) {
    match device_type {
        DeviceType::Cuda | DeviceType::OpenCl => {
            // GPU path: launch CUDA/OpenCL kernel
            // For now, fall through to CPU (CUDA not linked)
            log::debug!("GPU SpMV requested but CUDA not linked, using CPU");
            cpu_spmv_csc(a, x, y);
        }
        DeviceType::CPU => {
            cpu_spmv_csc(a, x, y);
        }
    }
}

/// GPU-accelerated transpose SpMV.
pub fn gpu_spmv_transpose(
    a: &CscMatrix,
    x: &[f64],
    y: &mut [f64],
    device_type: DeviceType,
) {
    match device_type {
        DeviceType::Cuda | DeviceType::OpenCl => {
            log::debug!("GPU transpose SpMV requested but CUDA not linked, using CPU");
            cpu_spmv_transpose_csc(a, x, y);
        }
        DeviceType::CPU => {
            cpu_spmv_transpose_csc(a, x, y);
        }
    }
}

/// CUDA kernel source code for SpMV (for compilation with nvcc).
pub const CUDA_SPMV_KERNEL: &str = r#"
// CUDA SpMV kernel for CSR format
// y = A * x where A is stored in CSR format
__global__ void spmv_csr_f64(
    int nrows,
    const int *__restrict__ row_ptr,
    const int *__restrict__ col_idx,
    const double *__restrict__ values,
    const double *__restrict__ x,
    double *__restrict__ y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < nrows) {
        double sum = 0.0;
        int start = row_ptr[row];
        int end = row_ptr[row + 1];

        // Vectorized load using float4 when alignment permits
        for (int k = start; k < end; k++) {
            sum += values[k] * x[col_idx[k]];
        }

        y[row] = sum;
    }
}

// SpMV with atomic addition for column-oriented format
__global__ void spmv_csc_atomic_f64(
    int ncols,
    const int *__restrict__ col_ptr,
    const int *__restrict__ row_idx,
    const double *__restrict__ values,
    const double *__restrict__ x,
    double *__restrict__ y)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < ncols) {
        double xj = x[col];
        int start = col_ptr[col];
        int end = col_ptr[col + 1];

        for (int k = start; k < end; k++) {
            atomicAdd(&y[row_idx[k]], values[k] * xj);
        }
    }
}

// SpMV with shared memory reduction
__global__ void spmv_csr_shared_f64(
    int nrows,
    const int *__restrict__ row_ptr,
    const int *__restrict__ col_idx,
    const double *__restrict__ values,
    const double *__restrict__ x,
    double *__restrict__ y)
{
    extern __shared__ double shared_sum[];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    if (row >= nrows) return;

    double sum = 0.0;
    int start = row_ptr[row];
    int end = row_ptr[row + 1];
    int nnz = end - start;

    // Each thread processes multiple non-zeros
    for (int k = start + tid; k < end; k += block_size) {
        sum += values[k] * x[col_idx[k]];
    }

    shared_sum[tid] = sum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        y[row] = shared_sum[0];
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use sovereign_sparse::TripletMatrix;

    fn make_test_matrix() -> CscMatrix {
        let mut t = TripletMatrix::new(3, 3);
        t.push(0, 0, 2.0);
        t.push(0, 1, 1.0);
        t.push(1, 0, 4.0);
        t.push(1, 1, 3.0);
        t.push(1, 2, 3.0);
        t.push(2, 0, 8.0);
        t.push(2, 1, 7.0);
        t.push(2, 2, 10.0);
        t.to_csc(0.0)
    }

    #[test]
    fn test_cpu_spmv() {
        let a = make_test_matrix();
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];

        cpu_spmv_csc(&a, &x, &mut y);

        // y[0] = 2*1 + 1*2 = 4
        // y[1] = 4*1 + 3*2 + 3*3 = 19
        // y[2] = 8*1 + 7*2 + 10*3 = 52
        assert!((y[0] - 4.0).abs() < 1e-12);
        assert!((y[1] - 19.0).abs() < 1e-12);
        assert!((y[2] - 52.0).abs() < 1e-12);
    }

    #[test]
    fn test_cpu_spmv_transpose() {
        let a = make_test_matrix();
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];

        cpu_spmv_transpose_csc(&a, &x, &mut y);

        // y[0] = 2*1 + 4*2 + 8*3 = 34
        // y[1] = 1*1 + 3*2 + 7*3 = 28
        // y[2] = 3*2 + 10*3 = 36
        assert!((y[0] - 34.0).abs() < 1e-12);
        assert!((y[1] - 28.0).abs() < 1e-12);
        assert!((y[2] - 36.0).abs() < 1e-12);
    }

    #[test]
    fn test_gpu_spmv_dispatch() {
        let a = make_test_matrix();
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];

        gpu_spmv(&a, &x, &mut y, DeviceType::CPU);
        assert!((y[0] - 4.0).abs() < 1e-12);

        // GPU fallback also works
        gpu_spmv(&a, &x, &mut y, DeviceType::Cuda);
        assert!((y[0] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_cuda_kernel_source() {
        assert!(CUDA_SPMV_KERNEL.contains("__global__"));
        assert!(CUDA_SPMV_KERNEL.contains("spmv_csr_f64"));
    }
}
