//! Runtime Manager: detecção, listagem, load/unload e monitoramento.

use crate::backends::{backend_for, detect_all, LocalBackend, RuntimeKind};
use crate::process::ProcessManager;
use aoryu_core::{AoryuConfig, AoryuError, ModelInfo, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub kind: String,
    pub base_url: String,
    pub healthy: bool,
    pub version: Option<String>,
    pub models: Vec<ModelInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelFile {
    pub path: String,
    pub file_name: String,
    pub size_mb: u64,
    pub format: String,
}

pub struct RuntimeManager {
    pub config: AoryuConfig,
    pub processes: ProcessManager,
}

impl RuntimeManager {
    pub fn new(config: AoryuConfig) -> Self {
        Self {
            config,
            processes: ProcessManager::new(),
        }
    }

    /// Detecta runtimes respondendo em localhost nas portas padrão.
    pub async fn detect(&self) -> Vec<RuntimeStatus> {
        let backends = detect_all().await;
        let mut out = Vec::new();
        for b in backends {
            let models = b.list_models().await.unwrap_or_default();
            let version = b.version().await.unwrap_or(None);
            out.push(RuntimeStatus {
                kind: b.kind().as_str().to_string(),
                base_url: b.base_url().to_string(),
                healthy: true,
                version,
                models,
            });
        }
        out
    }

    pub async fn status_of(&self, kind: RuntimeKind, base: Option<String>) -> RuntimeStatus {
        let b = backend_for(kind, base);
        let healthy = b.health().await.unwrap_or(false);
        let models = if healthy {
            b.list_models().await.unwrap_or_default()
        } else {
            Vec::new()
        };
        let version = if healthy {
            b.version().await.unwrap_or(None)
        } else {
            None
        };
        RuntimeStatus {
            kind: kind.as_str().to_string(),
            base_url: b.base_url().to_string(),
            healthy,
            version,
            models,
        }
    }

    /// Varre diretórios configurados em busca de arquivos de modelo locais.
    /// Nunca varre discos inteiros indiscriminadamente.
    pub fn scan_model_dirs(&self) -> Vec<LocalModelFile> {
        let mut dirs: Vec<PathBuf> = self
            .config
            .models
            .local_model_dirs
            .iter()
            .map(PathBuf::from)
            .collect();
        // Diretórios padrão conhecidos e seguros.
        if let Some(home) = dirs_home() {
            for rel in [".ollama/models", ".lmstudio/models", "models"] {
                dirs.push(home.join(rel));
            }
        }
        if let Ok(v) = std::env::var("AORYU_MODEL_DIRS") {
            for p in v.split(';') {
                if !p.trim().is_empty() {
                    dirs.push(PathBuf::from(p.trim()));
                }
            }
        }
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for d in dirs {
            if !d.exists() {
                continue;
            }
            scan_dir_recursive(&d, &mut out, &mut seen, 0);
        }
        out.sort_by_key(|m| std::cmp::Reverse(m.size_mb));
        out
    }

    /// Carrega um modelo via llama.cpp (llama-server) como processo gerenciado.
    pub async fn load_llama(
        &self,
        model_path: &str,
        port: u16,
        extra_args: &[String],
        background: bool,
    ) -> Result<crate::process::ManagedProcess> {
        let program = find_llama_server().ok_or_else(|| {
            AoryuError::RuntimeUnavailable(
                "llama-server não encontrado. Instale com `aoryu engines install llama` (baixa o release oficial) ou passe `--llama-server <caminho>` / defina AORYU_LLAMA_SERVER.".to_string(),
            )
        })?;
        let mut args = vec![
            "-m".to_string(),
            model_path.to_string(),
            "--port".to_string(),
            port.to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
        ];
        args.extend(extra_args.iter().cloned());
        let id = format!("llama-{}", port);
        self.processes
            .start(
                &id,
                "llama-cpp",
                Some(model_path),
                &program.to_string_lossy(),
                &args,
                Some(port),
                &format!("http://127.0.0.1:{port}"),
                background,
            )
            .await
    }

    /// Carrega via Aoryu (`serve`, API OpenAI-compatible em /v1):
    /// mesmo contrato de processo gerenciado do llama-server.
    /// O Aoryu roda `--gpu` e joga para CPU/RAM os experts que não cabem na
    /// VRAM; `--max-ram`/`--ram-margin`/`--vram-margin` aplicam os tetos de
    /// produção, e `--threads`/`--ctx`/`--kv`/`--parallel` controlam CPU e KV.
    pub async fn load_aoryu(
        &self,
        model_path: &str,
        port: u16,
        opts: &AoryuOptions,
        background: bool,
    ) -> Result<crate::process::ManagedProcess> {
        let program = find_aoryu_executable().ok_or_else(|| {
            AoryuError::RuntimeUnavailable(
                "aoryu não encontrado (instale: https://github.com/RustingStudio/Aoryu/releases ou defina o binário no PATH)".to_string(),
            )
        })?;
        let mut args = vec![
            "serve".to_string(),
            "--model".to_string(),
            model_path.to_string(),
            "--addr".to_string(),
            format!("127.0.0.1:{port}"),
        ];
        let backend = opts.backend.to_ascii_lowercase();
        if backend == "cpu" {
            // Sem GPU: caminho CPU mais rápido do Aoryu.
            args.push("--fast-cpu".to_string());
        } else {
            args.push("--gpu".to_string());
            args.push("--backend".to_string());
            args.push(backend.clone());
        }
        if let Some(device) = opts.device.as_deref().filter(|d| !d.trim().is_empty()) {
            args.push("--device".to_string());
            args.push(device.to_string());
        }
        if let Some(n) = opts.parallel {
            args.push("--parallel".to_string());
            args.push(n.to_string());
        }
        if let Some(t) = opts.threads {
            args.push("--threads".to_string());
            args.push(t.to_string());
        }
        if let Some(c) = opts.ctx {
            args.push("--ctx".to_string());
            args.push(c.to_string());
        }
        if let Some(kv) = opts.kv.as_deref() {
            args.push("--kv".to_string());
            args.push(aoryu_kv_type(kv).to_string());
        }
        if let Some(m) = opts.vram_margin_mb {
            args.push("--vram-margin".to_string());
            args.push(m.to_string());
        }
        if let Some(m) = opts.max_ram_mb {
            args.push("--max-ram".to_string());
            args.push(m.to_string());
        } else if let Some(m) = opts.ram_margin_mb {
            args.push("--ram-margin".to_string());
            args.push(m.to_string());
        }
        if let Some(m) = opts.cache_ram_mb {
            args.push("--cache-ram".to_string());
            args.push(m.to_string());
        }
        if let Some(s) = opts.auto_unload_secs {
            args.push("--auto-unload".to_string());
            args.push(s.to_string());
        }
        let id = format!("aoryu-{}", port);
        self.processes
            .start(
                &id,
                "aoryu",
                Some(model_path),
                &program.to_string_lossy(),
                &args,
                Some(port),
                &format!("http://127.0.0.1:{port}"),
                background,
            )
            .await
    }

    pub async fn unload(&self, id: &str) -> Result<()> {
        self.processes.stop(id).await
    }

    pub async fn restart(&self, id: &str) -> Result<crate::process::ManagedProcess> {
        self.processes.restart(id).await
    }

    pub async fn stop_all(&self) -> usize {
        self.processes.stop_all().await
    }

    pub async fn list_processes(&self) -> Vec<crate::process::ManagedProcess> {
        self.processes.list().await
    }
}

#[derive(Debug, Clone, Default)]
pub struct AoryuOptions {
    /// cuda | vulkan | hip | cpu (padrão: escolhido por `preferred_backend`).
    pub backend: String,
    pub device: Option<String>,
    pub parallel: Option<u32>,
    pub threads: Option<usize>,
    pub ctx: Option<u32>,
    /// Tipo do KV cache do AORYU (q8_0 → q8 no Aoryu, etc.).
    pub kv: Option<String>,
    pub vram_margin_mb: Option<u64>,
    pub ram_margin_mb: Option<u64>,
    pub max_ram_mb: Option<u64>,
    pub cache_ram_mb: Option<i64>,
    pub auto_unload_secs: Option<u64>,
}

/// Mapeia o tipo de KV cache do AORYU para os nomes aceitos pelo Aoryu.
pub fn aoryu_kv_type(kv: &str) -> &'static str {
    match kv.trim().to_ascii_lowercase().as_str() {
        "f16" | "fp16" => "f16",
        "q8_0" | "q8" => "q8",
        "q5_0" | "q5_1" | "q5" => "q5",
        "q4_0" | "q4_1" | "q4" => "q4",
        "q2_k" | "q2" => "q2",
        _ => "q8",
    }
}

/// GPU NVIDIA Turing (RTX 2060, GTX 16xx — sm_75) ou mais nova pelo nome.
/// Turing+ tem CUDA completo; a partir daí o motor prefere o backend CUDA.
pub fn nvidia_turing_or_newer(gpu_name: &str) -> bool {
    let n = gpu_name.to_ascii_lowercase();
    let looks_nvidia = ["nvidia", "geforce", "rtx", "quadro", "tesla"]
        .iter()
        .any(|k| n.contains(k));
    if !looks_nvidia {
        return false;
    }
    let b = n.as_bytes();
    let mut i = 0;
    while i + 3 <= b.len() {
        if &b[i..i + 3] == b"rtx" {
            let mut j = i + 3;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            let start = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > start {
                if let Ok(num) = n[start..j].parse::<u32>() {
                    if num >= 2000 {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    if n.contains("gtx 16") || n.contains("gtx16") {
        return true;
    }
    [
        " t4", "a10", "a100", "h100", "l4", "l40", "a40", "a6000", "b200",
    ]
    .iter()
    .any(|k| n.contains(k))
}

/// Backend preferido para um nome de GPU: CUDA em RTX 2060+; Vulkan nas
/// demais GPUs conhecidas; CPU quando não há GPU detectada.
pub fn preferred_backend(gpu_name: Option<&str>) -> &'static str {
    match gpu_name {
        Some(n) if nvidia_turing_or_newer(n) => "cuda",
        Some(_) => "vulkan",
        None => "cpu",
    }
}

/// Nomes de dispositivos que o llama-server instalado enxerga (`--list-devices`).
fn llama_device_names() -> &'static Vec<String> {
    static DEVICES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    DEVICES.get_or_init(|| {
        let Some(program) = find_llama_server() else {
            return Vec::new();
        };
        let Ok(out) = std::process::Command::new(program)
            .arg("--list-devices")
            .output()
        else {
            return Vec::new();
        };
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let mut devs: Vec<String> = Vec::new();
        for line in text.lines() {
            for tok in line.split_whitespace() {
                if let Some(name) = tok.strip_suffix(':') {
                    let known = ["CUDA", "Vulkan", "ROCm", "Metal", "SYCL", "OpenCL"];
                    if known.iter().any(|p| name.starts_with(p))
                        && !devs.contains(&name.to_string())
                    {
                        devs.push(name.to_string());
                    }
                }
            }
        }
        devs
    })
}

/// Dispositivos que o llama-server instalado anuncia (`--list-devices`).
pub fn llama_available_devices() -> Vec<String> {
    llama_device_names().clone()
}

/// Ajusta o backend pedido ao que o build instalado do llama-server suporta.
/// Ex.: pedido `cuda` com um build Vulkan (só anuncia Vulkan0) -> `vulkan`.
pub fn backend_for_llama_binary(requested: &str) -> String {
    let req = requested.to_ascii_lowercase();
    let devs = llama_device_names();
    let has = |p: &str| devs.iter().any(|d| d.starts_with(p));
    if req == "cpu" {
        return "cpu".to_string();
    }
    let compatible = match req.as_str() {
        "cuda" => has("CUDA"),
        "vulkan" => has("Vulkan"),
        "hip" | "rocm" => has("ROCm"),
        "metal" => has("Metal"),
        _ => !devs.is_empty(),
    };
    if compatible {
        return requested.to_string();
    }
    if has("CUDA") {
        "cuda".to_string()
    } else if has("Vulkan") {
        "vulkan".to_string()
    } else if has("ROCm") {
        "hip".to_string()
    } else if has("Metal") {
        "metal".to_string()
    } else {
        "cpu".to_string()
    }
}

/// Escolhe o dispositivo do llama.cpp para o backend pedido ("CUDA0",
/// "Vulkan0"...). `None` = não passa `--device` (deixa o llama.cpp decidir).
pub fn pick_llama_device(backend: &str) -> Option<String> {
    let prefix = match backend.to_ascii_lowercase().as_str() {
        "cuda" => "CUDA",
        "vulkan" => "Vulkan",
        "hip" | "rocm" => "ROCm",
        "metal" => "Metal",
        _ => return None,
    };
    llama_device_names()
        .iter()
        .find(|d| d.starts_with(prefix))
        .cloned()
}

fn dirs_home() -> Option<PathBuf> {
    dirs::home_dir()
}

fn scan_dir_recursive(
    dir: &Path,
    out: &mut Vec<LocalModelFile>,
    seen: &mut std::collections::HashSet<PathBuf>,
    depth: usize,
) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_dir_recursive(&path, out, seen, depth + 1);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ["gguf", "ggml", "bin", "safetensors", "onnx"].contains(&ext.as_str()) {
            if seen.insert(path.clone()) {
                let size_mb = std::fs::metadata(&path)
                    .map(|m| m.len() / 1024 / 1024)
                    .unwrap_or(0);
                out.push(LocalModelFile {
                    path: path.display().to_string(),
                    file_name: path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
                    size_mb,
                    format: ext,
                });
            }
        }
    }
}

/// Texto de `--help` do llama-server instalado (cacheado por processo),
/// para sondar suporte a flags antes de passá-las (builds antigas variam:
/// `--fit`, `-lm`, `-cram` etc. podem não existir).
fn llama_server_help() -> &'static str {
    static HELP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HELP.get_or_init(|| {
        let program = match find_llama_server() {
            Some(p) => p,
            None => return String::new(),
        };
        match std::process::Command::new(&program).arg("--help").output() {
            Ok(out) => {
                let mut s = String::from_utf8_lossy(&out.stdout).to_string();
                s.push_str(&String::from_utf8_lossy(&out.stderr));
                s
            }
            Err(_) => String::new(),
        }
    })
}

/// O llama-server instalado anuncia esta flag/trecho no `--help`?
pub fn llama_server_supports(flag_hint: &str) -> bool {
    let help = llama_server_help();
    !help.is_empty() && help.contains(flag_hint)
}

/// Localiza o binário Aoryu: PATH ou o local padrão do instalador
/// Windows (%LOCALAPPDATA%\Programs\Aoryu\aoryu.exe).
pub fn find_aoryu_executable() -> Option<PathBuf> {
    if let Some(p) = find_executable("aoryu") {
        return Some(p);
    }
    if cfg!(windows) {
        if let Some(local) = dirs::data_local_dir() {
            let candidate = local.join("Programs").join("Aoryu").join("aoryu.exe");
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    None
}

static LLAMA_OVERRIDE: std::sync::OnceLock<std::sync::Mutex<Option<PathBuf>>> =
    std::sync::OnceLock::new();

/// Permite fixar o caminho do llama-server (flag `--llama-server`).
pub fn set_llama_server_override(path: PathBuf) {
    let lock = LLAMA_OVERRIDE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(mut g) = lock.lock() {
        *g = Some(path);
    }
}

fn exe_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

fn find_in_dir_recursive(dir: &Path, wanted_lower: &str, depth: usize) -> Option<PathBuf> {
    if depth == 0 {
        return None;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            dirs.push(path);
        } else if path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase() == wanted_lower)
            .unwrap_or(false)
        {
            return Some(path);
        }
    }
    dirs.sort();
    for d in dirs {
        if let Some(found) = find_in_dir_recursive(&d, wanted_lower, depth - 1) {
            return Some(found);
        }
    }
    None
}

/// Diretórios comuns onde o llama.cpp costuma ser instalado/compilado.
fn common_llama_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(home) = dirs::home_dir() {
        for rel in [
            "llama.cpp/build/bin/Release",
            "llama.cpp/build/bin/Debug",
            "llama.cpp/build/bin",
            "llama.cpp/build",
            "llama.cpp",
            "llama.cpp/bin",
        ] {
            dirs.push(home.join(rel));
        }
    }
    if cfg!(windows) {
        if let Some(local) = dirs::data_local_dir() {
            dirs.push(local.join("Programs").join("llama.cpp"));
            dirs.push(local.join("Programs").join("llama.cpp").join("bin"));
            dirs.push(local.join("Microsoft").join("WinGet").join("Links"));
            // Pacotes WinGet cujo nome contém "llama" (ex.: ggml.llamacpp).
            let pkgs = local.join("Microsoft").join("WinGet").join("Packages");
            if let Ok(entries) = std::fs::read_dir(&pkgs) {
                for e in entries.flatten() {
                    let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                    if name.contains("llama") {
                        dirs.push(e.path());
                    }
                }
            }
        }
        if let Some(program_data) = std::env::var_os("ProgramData") {
            dirs.push(PathBuf::from(&program_data).join("chocolatey").join("bin"));
        }
        if let Some(home) = dirs::home_dir() {
            dirs.push(home.join("scoop").join("shims"));
        }
        dirs.push(PathBuf::from("C:\\llama.cpp\\build\\bin\\Release"));
        dirs.push(PathBuf::from("C:\\llama.cpp\\build\\bin"));
        dirs.push(PathBuf::from("C:\\tools\\llama.cpp"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(
            cwd.join("llama.cpp")
                .join("build")
                .join("bin")
                .join("Release"),
        );
        dirs.push(cwd.join("llama.cpp"));
    }
    dirs
}

/// Localiza o `llama-server`: override (--llama-server), `AORYU_LLAMA_SERVER`,
/// instalação feita pelo AORYU (`data/engines`), PATH, locais comuns do
/// Windows/WinGet/Scoop/Chocolatey e pastas de build do llama.cpp.
pub fn find_llama_server() -> Option<PathBuf> {
    let wanted = exe_name("llama-server").to_ascii_lowercase();
    if let Some(lock) = LLAMA_OVERRIDE.get() {
        if let Ok(g) = lock.lock() {
            if let Some(p) = g.as_ref() {
                if p.is_file() {
                    return Some(p.clone());
                }
                if p.is_dir() {
                    if let Some(found) = find_in_dir_recursive(p, &wanted, 4) {
                        return Some(found);
                    }
                }
            }
        }
    }
    if let Ok(p) = std::env::var("AORYU_LLAMA_SERVER") {
        let path = PathBuf::from(p.trim());
        if path.is_dir() {
            if let Some(found) = find_in_dir_recursive(&path, &wanted, 4) {
                return Some(found);
            }
        } else if path.is_file() {
            return Some(path);
        }
    }
    // Instalado pelo próprio AORYU (aoryu engines install llama).
    let engines_dir = aoryu_core::data_dir().join("engines");
    if engines_dir.is_dir() {
        if let Some(found) = find_in_dir_recursive(&engines_dir, &wanted, 5) {
            return Some(found);
        }
    }
    if let Some(p) = find_executable("llama-server") {
        return Some(p);
    }
    for dir in common_llama_dirs() {
        let candidate = dir.join(exe_name("llama-server"));
        if candidate.is_file() {
            return Some(candidate);
        }
        if dir.is_dir() {
            if let Some(found) = find_in_dir_recursive(&dir, &wanted, 3) {
                return Some(found);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for d in [
                parent.to_path_buf(),
                parent.join("llama.cpp"),
                parent.join("bin"),
            ] {
                let c = d.join(exe_name("llama-server"));
                if c.is_file() {
                    return Some(c);
                }
            }
        }
    }
    None
}

/// Localiza o executável aoryu-engine-rs.
/// Procura nas mesmas pastas do llama-server, mais:
/// - AORYU_ENGINE_RS env var
/// - Próximo ao executável atual (ancestrais /engine-rs/target/release|debug)
pub fn find_aoryu_engine_rs() -> Option<PathBuf> {
    // Variável de ambiente
    if let Some(p) = std::env::var("AORYU_ENGINE_RS").ok() {
        let path = PathBuf::from(p.trim());
        if path.is_file() {
            return Some(path);
        }
    }
    // Próximo ao executável atual (ancestrais)
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for d in [
                parent.to_path_buf(),
                parent.join("engine-rs"),
                parent.join("engine-rs\\target\\release"),
                parent.join("engine-rs\\target\\debug"),
            ] {
                let c = d.join("aoryu-engine-rs.exe");
                if c.is_file() {
                    return Some(c);
                }
                let c2 = d.join("aoryu-engine-rs");
                if c2.is_file() {
                    return Some(c2);
                }
            }
        }
    }
    // Diretório de dados do AORYU
    let engines_dir = aoryu_core::data_dir().join("engines");
    if engines_dir.is_dir() {
        let wanted = "aoryu-engine-rs".to_ascii_lowercase();
        if let Some(found) = find_in_dir_recursive(&engines_dir, &wanted, 4) {
            return Some(found);
        }
    }
    None
}

// ───────────────────────── Instalação do llama.cpp ─────────────────────────

/// Escolhe o asset do release llama.cpp para o SO/arquitetura/backend.
/// `names` são os nomes dos assets do release. Retorna `None` se não houver
/// binário compatível (ex.: release só com fontes, ou tag "nightly-tag.txt").
pub fn choose_llama_asset(names: &[String], backend: &str) -> Option<String> {
    let os = if cfg!(windows) {
        "win"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    let arch = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x64"
    };
    let candidates: Vec<&String> = names
        .iter()
        .filter(|n| {
            let l = n.to_ascii_lowercase();
            if !l.starts_with("llama-") || l.contains("android") || l.contains("xcframework") {
                return false;
            }
            let ok_ext = if os == "win" {
                l.ends_with(".zip")
            } else {
                l.ends_with(".tar.gz") || l.ends_with(".zip")
            };
            let ok_os = match os {
                "win" => l.contains("-win-"),
                "macos" => l.contains("macos"),
                _ => l.contains("ubuntu") || l.contains("linux"),
            };
            // builds de arquitetura específica: aceita a nossa ou builds genéricos x64
            let ok_arch =
                l.contains(arch) || (arch == "x64" && !l.contains("arm64") && !l.contains("s390x"));
            ok_ext && ok_os && ok_arch
        })
        .collect();
    let has_gpu = |l: &str| {
        [
            "cuda", "vulkan", "rocm", "hip", "sycl", "opencl", "openvino",
        ]
        .iter()
        .any(|k| l.contains(k))
    };
    let b = backend.to_ascii_lowercase();
    let order: Vec<&str> = match b.as_str() {
        "cuda" => vec!["cuda", "vulkan", ""],
        "vulkan" => vec!["vulkan", "cuda", ""],
        "hip" | "rocm" => vec!["rocm", "hip", "vulkan", ""],
        "metal" => vec!["metal", ""],
        _ => vec!["cpu", ""],
    };
    for kw in order {
        let mut matches: Vec<&String> = candidates
            .iter()
            .copied()
            .filter(|n| {
                let l = n.to_ascii_lowercase();
                if kw.is_empty() {
                    !has_gpu(&l)
                } else {
                    l.contains(kw)
                }
            })
            .collect();
        if matches.is_empty() {
            continue;
        }
        // Prefere CUDA 12.x (drivers mais antigos) e builds "cpu"/"x64" simples.
        matches.sort_by_key(|n| {
            let l = n.to_ascii_lowercase();
            let cuda_rank = if l.contains("cuda-12") {
                0
            } else if l.contains("cuda-13") {
                1
            } else {
                2
            };
            (cuda_rank, l.len())
        });
        return matches.first().map(|s| (*s).to_string());
    }
    None
}

/// Asset de runtime CUDA (`cudart-...`) correspondente ao build escolhido.
pub fn choose_cudart_asset(names: &[String], primary: &str) -> Option<String> {
    let l = primary.to_ascii_lowercase();
    if !l.contains("cuda-") {
        return None;
    }
    // "llama-b13712-bin-win-cuda-12.4-x64.zip" -> "bin-win-cuda-12.4-x64.zip"
    let suffix = l.split_once("-bin-").map(|(_, r)| r.to_string())?;
    names
        .iter()
        .find(|n| {
            let nl = n.to_ascii_lowercase();
            nl.starts_with("cudart") && nl.ends_with(&suffix)
        })
        .or_else(|| {
            // linux: cudart inclui o tag do build antes de -bin-
            let tag = l.split_once("-bin-").map(|(l, _)| l).unwrap_or("");
            names.iter().find(|n| {
                let nl = n.to_ascii_lowercase();
                nl.starts_with("cudart") && nl.contains(tag) && nl.ends_with(&suffix)
            })
        })
        .cloned()
}

#[derive(Deserialize)]
struct GhRelease {
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

async fn fetch_releases(client: &reqwest::Client) -> Result<Vec<GhRelease>> {
    let url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10";
    let resp = client
        .get(url)
        .header("User-Agent", "aoryu-ai")
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("falha ao consultar GitHub: {e}")))?;
    if !resp.status().is_success() {
        return Err(AoryuError::RuntimeUnavailable(format!(
            "GitHub respondeu HTTP {}",
            resp.status()
        )));
    }
    resp.json::<Vec<GhRelease>>()
        .await
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("resposta inválida do GitHub: {e}")))
}

async fn download_asset(client: &reqwest::Client, url: &str, dest: &Path) -> Result<()> {
    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;
    let resp = client
        .get(url)
        .header("User-Agent", "aoryu-ai")
        .send()
        .await
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("falha no download: {e}")))?;
    if !resp.status().is_success() {
        return Err(AoryuError::RuntimeUnavailable(format!(
            "download respondeu HTTP {}",
            resp.status()
        )));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            AoryuError::RuntimeUnavailable(format!("não criou pasta de download: {e}"))
        })?;
    }
    let partial = dest.with_extension("part");
    let mut file = tokio::fs::File::create(&partial)
        .await
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("não criou arquivo: {e}")))?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|e| AoryuError::RuntimeUnavailable(format!("erro de rede: {e}")))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| AoryuError::RuntimeUnavailable(format!("erro ao gravar: {e}")))?;
    }
    file.flush()
        .await
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("erro ao gravar: {e}")))?;
    drop(file);
    std::fs::rename(&partial, dest)
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("não renomeou download: {e}")))?;
    Ok(())
}

fn extract_archive(archive: &Path, dest: &Path) -> Result<()> {
    std::fs::create_dir_all(dest)
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("não criou pasta de extração: {e}")))?;
    let name = archive
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let ps_quote = |p: &Path| p.display().to_string().replace('\'', "''");
    let is_zip = name.ends_with(".zip");
    let mut attempts: Vec<(&str, Vec<String>)> = Vec::new();
    if is_zip {
        if cfg!(windows) {
            attempts.push((
                "tar",
                vec![
                    "-xf".into(),
                    archive.display().to_string(),
                    "-C".into(),
                    dest.display().to_string(),
                ],
            ));
            attempts.push((
                "powershell",
                vec![
                    "-NoProfile".into(),
                    "-ExecutionPolicy".into(),
                    "Bypass".into(),
                    "-Command".into(),
                    format!(
                        "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                        ps_quote(archive),
                        ps_quote(dest)
                    ),
                ],
            ));
        } else {
            attempts.push((
                "unzip",
                vec![
                    "-oq".into(),
                    archive.display().to_string(),
                    "-d".into(),
                    dest.display().to_string(),
                ],
            ));
            attempts.push((
                "python3",
                vec![
                    "-m".into(),
                    "zipfile".into(),
                    "-e".into(),
                    archive.display().to_string(),
                    dest.display().to_string(),
                ],
            ));
        }
    } else {
        attempts.push((
            "tar",
            vec![
                "-xzf".into(),
                archive.display().to_string(),
                "-C".into(),
                dest.display().to_string(),
            ],
        ));
    }
    let mut last_err = String::new();
    for (cmd, args) in attempts {
        match std::process::Command::new(cmd).args(&args).output() {
            Ok(out) if out.status.success() => return Ok(()),
            Ok(out) => {
                last_err = format!(
                    "{cmd} falhou: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                )
            }
            Err(e) => last_err = format!("{cmd} indisponível: {e}"),
        }
    }
    Err(AoryuError::RuntimeUnavailable(format!(
        "não foi possível extrair {}: {last_err}",
        archive.display()
    )))
}

/// Baixa e instala o release oficial do llama.cpp (llama-server + DLLs) em
/// `data/engines/llama.cpp` e retorna o caminho do `llama-server`.
/// `backend`: "cuda", "vulkan", "hip", "metal" ou "cpu" (auto resolvido antes).
pub async fn install_llama_cpp(backend: &str) -> Result<PathBuf> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30 * 60))
        .build()
        .map_err(|e| AoryuError::RuntimeUnavailable(format!("cliente HTTP inválido: {e}")))?;
    let releases = fetch_releases(&client).await?;
    let mut chosen: Option<(String, String, u64, String)> = None;
    for rel in &releases {
        let names: Vec<String> = rel.assets.iter().map(|a| a.name.clone()).collect();
        if let Some(pick) = choose_llama_asset(&names, backend) {
            if let Some(asset) = rel.assets.iter().find(|a| a.name == pick) {
                let cudart = choose_cudart_asset(&names, &pick).and_then(|n| {
                    rel.assets
                        .iter()
                        .find(|a| a.name == n)
                        .map(|a| a.browser_download_url.clone())
                });
                chosen = Some((
                    asset.name.clone(),
                    asset.browser_download_url.clone(),
                    asset.size,
                    cudart.unwrap_or_default(),
                ));
                break;
            }
        }
    }
    let Some((name, url, size, cudart_url)) = chosen else {
        return Err(AoryuError::RuntimeUnavailable(
            "nenhum asset do llama.cpp compatível com este sistema/backend no último release"
                .to_string(),
        ));
    };
    let engines = aoryu_core::data_dir().join("engines");
    let dest = engines.join("llama.cpp");
    let downloads = engines.join("downloads");
    eprintln!("Baixando {name} ({} MB)…", size / 1024 / 1024);
    let archive = downloads.join(&name);
    download_asset(&client, &url, &archive).await?;
    if !cudart_url.is_empty() {
        let cudart_name = cudart_url
            .rsplit('/')
            .next()
            .unwrap_or("cudart.zip")
            .to_string();
        eprintln!("Baixando runtime CUDA {cudart_name}…");
        let cudart_archive = downloads.join(&cudart_name);
        download_asset(&client, &cudart_url, &cudart_archive).await?;
        let _ = std::fs::remove_dir_all(&dest);
        extract_archive(&archive, &dest)?;
        extract_archive(&cudart_archive, &dest)?;
        let _ = std::fs::remove_file(&cudart_archive);
    } else {
        let _ = std::fs::remove_dir_all(&dest);
        extract_archive(&archive, &dest)?;
    }
    let _ = std::fs::remove_file(&archive);
    let wanted = exe_name("llama-server").to_ascii_lowercase();
    let found = find_in_dir_recursive(&dest, &wanted, 6).ok_or_else(|| {
        AoryuError::RuntimeUnavailable(format!(
            "asset {name} baixado e extraído, mas llama-server não foi encontrado em {}",
            dest.display()
        ))
    })?;
    set_llama_server_override(found.clone());
    Ok(found)
}

pub fn find_executable(name: &str) -> Option<PathBuf> {
    // Busca simples no PATH (sem crates externos).
    let path_var = std::env::var_os("PATH")?;
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(&exe_name);
        if candidate.exists() {
            return Some(candidate);
        }
        if cfg!(windows) {
            let no_ext = dir.join(name);
            if no_ext.exists() {
                return Some(no_ext);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_executable_known() {
        // `cargo` deve existir neste ambiente; em outros, apenas não deve panicar.
        let _ = find_executable("cargo");
    }

    #[test]
    fn detects_turing_and_newer_nvidia() {
        assert!(nvidia_turing_or_newer("NVIDIA GeForce RTX 2060"));
        assert!(nvidia_turing_or_newer("NVIDIA GeForce RTX 3060"));
        assert!(nvidia_turing_or_newer("NVIDIA GeForce RTX 4090"));
        assert!(nvidia_turing_or_newer("NVIDIA GeForce GTX 1660 SUPER"));
        // Pascal (GTX 10xx) e placas antigas não entram no critério CUDA Turing+.
        assert!(!nvidia_turing_or_newer("NVIDIA GeForce GTX 1080 Ti"));
        assert!(!nvidia_turing_or_newer("NVIDIA GeForce GT 1030"));
        assert!(!nvidia_turing_or_newer("AMD Radeon RX 6600"));
        assert!(!nvidia_turing_or_newer("Intel Arc A770"));
    }

    #[test]
    fn preferred_backend_follows_gpu() {
        assert_eq!(preferred_backend(Some("NVIDIA GeForce RTX 3060")), "cuda");
        assert_eq!(preferred_backend(Some("AMD Radeon RX 7600")), "vulkan");
        assert_eq!(preferred_backend(None), "cpu");
    }

    #[test]
    fn aoryu_kv_mapping() {
        assert_eq!(aoryu_kv_type("q8_0"), "q8");
        assert_eq!(aoryu_kv_type("f16"), "f16");
        assert_eq!(aoryu_kv_type("q4_0"), "q4");
        assert_eq!(aoryu_kv_type("desconhecido"), "q8");
    }
}
