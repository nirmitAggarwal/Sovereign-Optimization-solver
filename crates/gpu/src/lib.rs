//! # Sovereign GPU
//!
//! GPU-accelerated sparse linear algebra for large-scale IPM and LP solving.
//!
//! Provides CUDA/OpenCL kernels for:
//! - Sparse matrix-vector multiplication (SpMV)
//! - Sparse triangular solves
//! - Dense Cholesky factorization
//! - Parallel node evaluation for B&B
//!
//! Falls back to optimized CPU implementations when GPU is unavailable.
//!
//! ## Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────┐
//! │                  IPM Solver                      │
//! ├─────────────────────────────────────────────────┤
//! │            GPU Abstraction Layer                 │
//! │  ┌──────────────┐  ┌──────────────────────┐    │
//! │  │  GPU Backend  │  │  CPU Fallback        │    │
//! │  │  (CUDA/OpenCL)│  │  (Rayon parallel)    │    │
//! │  └──────────────┘  └──────────────────────┘    │
//! ├─────────────────────────────────────────────────┤
//! │         Sparse Matrix Operations                 │
//! │  SpMV │ Tri Solve │ Cholesky │ Permutation      │
//! └─────────────────────────────────────────────────┘
//! ```

pub mod spmv;
pub mod triangular;
pub mod cholesky_gpu;
pub mod device;

pub use device::{GpuDevice, DeviceInfo, DeviceType};
pub use spmv::gpu_spmv;
pub use triangular::gpu_trsv;
pub use cholesky_gpu::gpu_cholesky;

/// GPU solver configuration.
#[derive(Debug, Clone)]
pub struct GpuConfig {
    /// Enable GPU acceleration if available.
    pub use_gpu: bool,
    /// GPU block size for CUDA kernels.
    pub block_size: usize,
    /// GPU grid size (auto-calculated if 0).
    pub grid_size: usize,
    /// Maximum GPU memory in bytes.
    pub max_gpu_memory: usize,
    /// Use double precision (f64) on GPU.
    pub double_precision: bool,
    /// Fallback to CPU if GPU is unavailable.
    pub fallback_to_cpu: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            use_gpu: true,
            block_size: 256,
            grid_size: 0,
            max_gpu_memory: 2 * 1024 * 1024 * 1024, // 2GB
            double_precision: true,
            fallback_to_cpu: true,
        }
    }
}

/// Check if GPU acceleration is available.
pub fn gpu_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        // In real implementation, check for CUDA device
        false // Placeholder — actual CUDA detection would go here
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Initialize the GPU backend (if available).
pub fn init_gpu(config: &GpuConfig) -> bool {
    if !config.use_gpu {
        log::info!("GPU acceleration disabled by configuration");
        return false;
    }

    if !gpu_available() {
        if config.fallback_to_cpu {
            log::info!("GPU not available, using CPU fallback with rayon parallelism");
        } else {
            log::warn!("GPU not available and fallback disabled");
        }
        return false;
    }

    log::info!("GPU acceleration initialized");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_config_defaults() {
        let config = GpuConfig::default();
        assert!(config.use_gpu);
        assert_eq!(config.block_size, 256);
        assert!(config.fallback_to_cpu);
    }

    #[test]
    fn test_gpu_not_available() {
        // GPU is not available in test environment
        assert!(!gpu_available());
    }

    #[test]
    fn test_init_gpu_fallback() {
        let config = GpuConfig { use_gpu: true, fallback_to_cpu: true, ..Default::default() };
        let result = init_gpu(&config);
        assert!(!result); // Falls back to CPU
    }
}
