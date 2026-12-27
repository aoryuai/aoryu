/// CUDA 13 backend stub (FFI boundary planned).
/// Real kernels are not implemented yet.
pub struct CudaBackend {
    pub device_id: i32,
}

impl CudaBackend {
    pub fn new(device_id: i32) -> Self { Self { device_id } }
    pub fn is_available() -> bool { false }
    pub fn name(&self) -> &'static str { "cuda13-stub" }
}
