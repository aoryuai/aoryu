//! Informações reais do sistema para a tela inicial e o monitor.
//! Sem dependências pesadas: usa /proc no Linux, sysinfo-like via comandos
//! apenas quando necessário (nvidia-smi), e APIs padrão no restante.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    pub os: String,
    pub arch: String,
    pub cpu_name: String,
    pub cpu_cores: usize,
    pub ram_total_mb: u64,
    pub ram_used_mb: Option<u64>,
    pub gpu_name: Option<String>,
    pub vram_total_mb: Option<u64>,
    pub hostname: String,
}

pub fn collect() -> SystemInfo {
    SystemInfo {
        os: format!(
            "{} {}",
            std::env::consts::OS,
            os_release_name().unwrap_or_default()
        )
        .trim()
        .to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_name: cpu_name(),
        cpu_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0),
        ram_total_mb: total_ram_mb(),
        ram_used_mb: used_ram_mb(),
        gpu_name: gpu_name(),
        vram_total_mb: vram_mb(),
        hostname: hostname(),
    }
}

fn os_release_name() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/etc/os-release").ok()?;
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("PRETTY_NAME=") {
                return Some(v.trim_matches('"').to_string());
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn cpu_name() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut hardware: Option<String> = None;
            let mut model: Option<String> = None;
            for line in text.lines() {
                if let Some(v) = line.strip_prefix("model name") {
                    if let Some(name) = v.split(':').nth(1) {
                        return name.trim().to_string();
                    }
                }
                if let Some(v) = line.strip_prefix("Model") {
                    if let Some(name) = v.split(':').nth(1) {
                        model = Some(name.trim().to_string());
                    }
                }
                if let Some(v) = line.strip_prefix("Hardware") {
                    if let Some(name) = v.split(':').nth(1) {
                        hardware = Some(name.trim().to_string());
                    }
                }
            }
            if let Some(m) = model.filter(|s| !s.is_empty()) {
                return m;
            }
            if let Some(h) = hardware.filter(|s| !s.is_empty()) {
                return h;
            }
        }
        format!("{} (ver /proc/cpuinfo)", std::env::consts::ARCH)
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "unknown".to_string())
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_string())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        "unknown".to_string()
    }
}

fn total_ram_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        return kb / 1024;
                    }
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| b / 1024 / 1024)
            .unwrap_or(0)
    }
    #[cfg(target_os = "windows")]
    {
        // Win32_OperatingSystem.TotalVisibleMemorySize (KB) via CIM.
        // Coleta é pontual (doctor/status/boot), não está no caminho quente da TUI.
        if let Ok(out) = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize",
            ])
            .output()
        {
            if out.status.success() {
                if let Ok(kb) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                    return kb / 1024;
                }
            }
        }
        0
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        0
    }
}

fn used_ram_mb() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total = 0u64;
        let mut avail = 0u64;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = rest.split_whitespace().next()?.parse().ok()?;
            }
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail = rest.split_whitespace().next()?.parse().ok()?;
            }
        }
        if total > 0 {
            Some((total - avail) / 1024)
        } else {
            None
        }
    }
    #[cfg(target_os = "windows")]
    {
        // FreePhysicalMemory (KB) via CIM, mesma coleta pontual acima.
        if let Ok(out) = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory",
            ])
            .output()
        {
            if out.status.success() {
                if let Ok(free_kb) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                    let total = total_ram_mb();
                    if total > 0 {
                        let free_mb = free_kb / 1024;
                        return Some(total.saturating_sub(free_mb));
                    }
                }
            }
        }
        None
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Nome da GPU via nvidia-smi quando disponível (Windows/Linux). Nunca inventa.
fn gpu_name() -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s.lines().next().unwrap_or(&s).to_string())
    }
}

fn vram_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .lines()
        .next()?
        .trim()
        .parse::<u64>()
        .ok()
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| "unknown".to_string())
}

impl SystemInfo {
    pub fn ram_label(&self) -> String {
        match self.ram_used_mb {
            Some(used) if self.ram_total_mb > 0 => format!(
                "{:.1} / {:.1} GB",
                mb_to_gb(used),
                mb_to_gb(self.ram_total_mb)
            ),
            _ if self.ram_total_mb > 0 => format!("{:.1} GB", mb_to_gb(self.ram_total_mb)),
            _ => "—".to_string(),
        }
    }
    pub fn vram_label(&self) -> String {
        match self.vram_total_mb {
            Some(v) => format!("{:.0} GB", mb_to_gb(v)),
            None => "—".to_string(),
        }
    }
}

fn mb_to_gb(mb: u64) -> f64 {
    mb as f64 / 1024.0
}
