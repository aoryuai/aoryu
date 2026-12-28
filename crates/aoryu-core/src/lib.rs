//! AORYU AI â€” Core
//!
//! Tipos fundamentais, configuraÃ§Ã£o (TOML) e informaÃ§Ãµes do sistema.
//! Nenhuma dependÃªncia de provedor especÃ­fico deve aparecer aqui.

pub mod config;
pub mod error;
pub mod memory_md;
pub mod plugins;
pub mod skills;
pub mod session;
pub mod workflows;
pub mod agent_runs;
pub mod lsp;
pub mod sysinfo;
pub mod types;
pub mod aoryo_context;
// pub mod audio_lib; // TODO: corrigir imports/quebras antes de habilitar

pub use config::{AoryuConfig, ProviderInstance, ResourcesConfig};
pub use error::{sanitize, AoryuError, Result};
pub use types::*;

pub const APP_NAME: &str = "AORYU AI";
pub const CODENAME: &str = "THE BLUE DRAGON ENGINE";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// DiretÃ³rio global canÃ´nico do AORYU: ~/.config/aoryu
/// (compatÃ­vel tambÃ©m no Windows; overrides: AORYU_CONFIG_DIR (especÃ­fico) tem precedÃªncia sobre AORYU_HOME (geral)).
pub fn global_dir() -> std::path::PathBuf {
    if let Ok(v) = std::env::var("AORYU_CONFIG_DIR") {
        if !v.is_empty() { return std::path::PathBuf::from(v); }
    }
    if let Ok(v) = std::env::var("AORYU_HOME") {
        if !v.is_empty() { return std::path::PathBuf::from(v); }
    }
    let preferred = dirs::home_dir().unwrap_or_else(|| std::path::PathBuf::from(".")).join(".config").join("aoryu");
    if preferred.exists() { return preferred; }
    // Compat: se instalaÃ§Ã£o antiga existir, mantÃ©m
    let legacy = dirs::config_dir().unwrap_or_else(|| std::path::PathBuf::from(".")).join("aoryu");
    if legacy.exists() { return legacy; }
    preferred
}

/// DiretÃ³rio de dados do AORYU.
/// PreferÃªncia: AORYU_DATA_DIR > ~/.config/aoryu > legado data_local_dir/aoryu.
pub fn data_dir() -> std::path::PathBuf {
    if let Ok(v) = std::env::var("AORYU_DATA_DIR") {
        if !v.is_empty() { return std::path::PathBuf::from(v); }
    }
    let preferred = global_dir();
    if preferred.exists() { return preferred; }
    let legacy = dirs::data_local_dir().unwrap_or_else(|| std::path::PathBuf::from(".")).join("aoryu");
    if legacy.exists() { return legacy; }
    preferred
}

/// DiretÃ³rio de configuraÃ§Ã£o do AORYU.
pub fn config_dir() -> std::path::PathBuf {
    global_dir()
}

/// DiretÃ³rios legados (leitura/compat).
pub fn legacy_data_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = dirs::data_local_dir() { let p = d.join("aoryu"); if p.exists() { v.push(p); } }
    if let Some(d) = dirs::config_dir() { let p = d.join("aoryu"); if p.exists() && !v.contains(&p) { v.push(p); } }
    v
}

pub fn ensure_dirs() -> std::io::Result<()> {
    let base = global_dir();
    for d in [base.clone(), base.join("logs"), base.join("catalog"), base.join("sessions"), base.join("skills"), base.join("agents"), base.join("plugins"), base.join("memory"), base.join("agent-runs")] {
        std::fs::create_dir_all(&d)?;
    }
    // compat: mantÃ©m data_dir antigo acessÃ­vel tambÃ©m
    let _ = std::fs::create_dir_all(data_dir().join("logs"));
    Ok(())
}
