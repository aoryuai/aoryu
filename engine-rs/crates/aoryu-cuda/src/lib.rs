use std::process::Command;

#[derive(Debug, Clone, Default)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub vram_bytes: u64,
    pub driver_version: String,
    pub compute_cap: String,
}

pub fn available() -> bool {
    device_info().is_some()
}

pub fn device_info() -> Option<CudaDeviceInfo> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() { return None; }
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().next()?.trim();
    let parts: Vec<String> = line.split(',').map(|x| x.trim().to_string()).collect();
    if parts.len() < 4 { return None; }
    let vram_mib: u64 = parts[1].parse().unwrap_or(0);
    Some(CudaDeviceInfo {
        name: parts[0].clone(),
        vram_bytes: vram_mib * 1024 * 1024,
        driver_version: parts[2].clone(),
        compute_cap: parts[3].clone(),
    })
}

pub fn status() -> String {
    match device_info() {
        Some(d) => format!("cuda available: {} ({} MiB, driver {}, sm {})", d.name, d.vram_bytes / (1024*1024), d.driver_version, d.compute_cap),
        None => "cuda unavailable".to_string(),
    }
}

pub mod dyn_cuda;
