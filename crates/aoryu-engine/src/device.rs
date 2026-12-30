//! Preferência e detecção de dispositivo (CPU / CUDA / Vulkan).
//!
//! A detecção é honesta: CUDA exige driver NVIDIA (`nvcuda.dll`) e GPU NVIDIA;
//! Vulkan exige o runtime (`vulkan-1.dll`). Sempre há fallback para CPU.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Auto,
    Cpu,
    Cuda,
    Vulkan,
}

impl DevicePreference {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "cuda" | "nvidia" | "gpu" => Some(Self::Cuda),
            "vulkan" => Some(Self::Vulkan),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceReport {
    pub gpu_name: Option<String>,
    pub vram_total_mb: Option<u64>,
    pub ram_total_mb: u64,
    pub cpu_cores: usize,
    pub cuda_available: bool,
    pub vulkan_available: bool,
    /// Suporte DLSS/NGX detectado (GPU, DLLs do driver, símbolos, presets).
    pub dlss: crate::dlss::DlssReport,
}

fn system32_dll_exists(name: &str) -> bool {
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
    std::path::Path::new(&root)
        .join("System32")
        .join(name)
        .exists()
}

pub fn detect_device_report() -> DeviceReport {
    let sys = aoryu_core::sysinfo::collect();
    let nvidia = sys
        .gpu_name
        .as_deref()
        .map(|n| n.to_ascii_lowercase().contains("nvidia"))
        .unwrap_or(false);
    let cuda_available = cfg!(target_os = "windows") && nvidia && system32_dll_exists("nvcuda.dll");
    let vulkan_available = cfg!(target_os = "windows") && system32_dll_exists("vulkan-1.dll");
    let dlss = crate::dlss::detect_dlss_for(sys.gpu_name.as_deref());
    DeviceReport {
        gpu_name: sys.gpu_name,
        vram_total_mb: sys.vram_total_mb,
        ram_total_mb: sys.ram_total_mb,
        cpu_cores: sys.cpu_cores,
        cuda_available,
        vulkan_available,
        dlss,
    }
}
