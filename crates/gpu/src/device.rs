//! GPU device detection and management.
//!
//! Provides abstraction for CUDA/OpenCL device queries and management.

/// Device type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    /// NVIDIA GPU (CUDA).
    Cuda,
    /// AMD/Intel GPU (OpenCL/ROCm).
    OpenCl,
    /// CPU (fallback).
    CPU,
}

impl std::fmt::Display for DeviceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeviceType::Cuda => write!(f, "CUDA"),
            DeviceType::OpenCl => write!(f, "OpenCL"),
            DeviceType::CPU => write!(f, "CPU"),
        }
    }
}

/// GPU device information.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Device name.
    pub name: String,
    /// Device type.
    pub device_type: DeviceType,
    /// Total GPU memory in bytes.
    pub total_memory: usize,
    /// Number of streaming multiprocessors (CUDA) or compute units (OpenCL).
    pub compute_units: usize,
    /// Clock rate in MHz.
    pub clock_rate_mhz: usize,
    /// Memory bandwidth in GB/s.
    pub memory_bandwidth_gbs: f64,
    /// Compute capability (CUDA) or version (OpenCL).
    pub compute_capability: (u32, u32),
}

impl DeviceInfo {
    /// Create a CPU device info (for fallback).
    pub fn cpu() -> Self {
        Self {
            name: "CPU (fallback)".to_string(),
            device_type: DeviceType::CPU,
            total_memory: 0,
            compute_units: num_cpus(),
            clock_rate_mhz: 0,
            memory_bandwidth_gbs: 0.0,
            compute_capability: (0, 0),
        }
    }

    /// Create a simulated CUDA device info (for testing).
    pub fn simulated_cuda() -> Self {
        Self {
            name: "Simulated CUDA GPU".to_string(),
            device_type: DeviceType::Cuda,
            total_memory: 8 * 1024 * 1024 * 1024, // 8GB
            compute_units: 68,
            clock_rate_mhz: 1700,
            memory_bandwidth_gbs: 900.0,
            compute_capability: (8, 6),
        }
    }

    /// Check if this device is suitable for GPU acceleration.
    pub fn is_suitable(&self) -> bool {
        match self.device_type {
            DeviceType::Cuda | DeviceType::OpenCl => {
                self.total_memory >= 1024 * 1024 * 1024 && // At least 1GB
                self.compute_units >= 4
            }
            DeviceType::CPU => false,
        }
    }
}

/// GPU device handle.
pub struct GpuDevice {
    /// Device information.
    pub info: DeviceInfo,
    /// Whether the device is initialized.
    initialized: bool,
    /// GPU memory allocated (bytes).
    memory_used: usize,
    /// Total GPU memory available.
    memory_total: usize,
}

impl GpuDevice {
    /// Create a new GPU device handle.
    pub fn new(info: DeviceInfo) -> Self {
        let memory_total = info.total_memory;
        Self {
            info,
            initialized: false,
            memory_used: 0,
            memory_total,
        }
    }

    /// Initialize the device for computation.
    pub fn initialize(&mut self) -> bool {
        if self.initialized {
            return true;
        }

        log::info!("Initializing GPU device: {}", self.info.name);
        self.initialized = true;
        true
    }

    /// Check if enough GPU memory is available.
    pub fn has_memory(&self, bytes: usize) -> bool {
        self.memory_used + bytes <= self.memory_total
    }

    /// Allocate GPU memory (simulated).
    pub fn allocate(&mut self, bytes: usize) -> Option<usize> {
        if !self.has_memory(bytes) {
            log::warn!("GPU memory allocation failed: {} bytes requested, {} available",
                bytes, self.memory_total - self.memory_used);
            return None;
        }

        let ptr = self.memory_used;
        self.memory_used += bytes;
        Some(ptr)
    }

    /// Free GPU memory (simulated).
    pub fn free(&mut self, bytes: usize) {
        self.memory_used = self.memory_used.saturating_sub(bytes);
    }

    /// Get available GPU memory.
    pub fn available_memory(&self) -> usize {
        self.memory_total - self.memory_used
    }
}

impl Drop for GpuDevice {
    fn drop(&mut self) {
        if self.initialized {
            log::info!("Releasing GPU device: {} (freed {} bytes)",
                self.info.name, self.memory_used);
        }
    }
}

/// Detect available GPU devices.
pub fn detect_devices() -> Vec<DeviceInfo> {
    let mut devices = Vec::new();

    #[cfg(feature = "cuda")]
    {
        // In real implementation, query CUDA devices via cudaGetDeviceCount/cudaGetDeviceProperties
        // devices.push(query_cuda_device(0));
        log::info!("CUDA feature enabled but not yet linked");
    }

    // Always include CPU as fallback
    devices.push(DeviceInfo::cpu());

    devices
}

/// Get the number of CPU cores (for fallback parallelism).
fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_device_info_cpu() {
        let info = DeviceInfo::cpu();
        assert_eq!(info.device_type, DeviceType::CPU);
        assert!(!info.is_suitable());
    }

    #[test]
    fn test_device_info_simulated_cuda() {
        let info = DeviceInfo::simulated_cuda();
        assert_eq!(info.device_type, DeviceType::Cuda);
        assert!(info.is_suitable());
        assert_eq!(info.total_memory, 8 * 1024 * 1024 * 1024);
    }

    #[test]
    fn test_gpu_device_memory() {
        let info = DeviceInfo::simulated_cuda();
        let mut device = GpuDevice::new(info);
        device.initialize();

        assert!(device.has_memory(1024 * 1024));
        let ptr = device.allocate(1024 * 1024);
        assert!(ptr.is_some());
        assert!(!device.has_memory(device.memory_total));
    }

    #[test]
    fn test_detect_devices() {
        let devices = detect_devices();
        assert!(!devices.is_empty());
        assert!(devices.iter().any(|d| d.device_type == DeviceType::CPU));
    }
}
