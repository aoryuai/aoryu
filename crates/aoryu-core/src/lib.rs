//! AORYU AI â€” Core
//!
//! Tipos fundamentais, configuraÃ§Ã£o (TOML) e informaÃ§Ãµes do sistema.
//! Nenhuma dependÃªncia de provedor especÃ­fico deve aparecer aqui.

pub mod agent_runs;
pub mod aoryo_context;
pub mod config;
pub mod error;
pub mod lsp;
pub mod memory_md;
pub mod plugins;
pub mod session;
pub mod skills;
pub mod sysinfo;
pub mod types;
pub mod workflows;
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
        if !v.is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    if let Ok(v) = std::env::var("AORYU_HOME") {
        if !v.is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    let preferred = dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".config")
        .join("aoryu");
    if preferred.exists() {
        return preferred;
    }
    // Compat: se instalaÃ§Ã£o antiga existir, mantÃ©m
    let legacy = dirs::config_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("aoryu");
    if legacy.exists() {
        return legacy;
    }
    preferred
}

/// DiretÃ³rio de dados do AORYU.
/// PreferÃªncia: AORYU_DATA_DIR > ~/.config/aoryu > legado data_local_dir/aoryu.
pub fn data_dir() -> std::path::PathBuf {
    if let Ok(v) = std::env::var("AORYU_DATA_DIR") {
        if !v.is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    let preferred = global_dir();
    if preferred.exists() {
        return preferred;
    }
    let legacy = dirs::data_local_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("aoryu");
    if legacy.exists() {
        return legacy;
    }
    preferred
}

/// DiretÃ³rio de configuraÃ§Ã£o do AORYU.
pub fn config_dir() -> std::path::PathBuf {
    global_dir()
}

/// DiretÃ³rios legados (leitura/compat).
pub fn legacy_data_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = dirs::data_local_dir() {
        let p = d.join("aoryu");
        if p.exists() {
            v.push(p);
        }
    }
    if let Some(d) = dirs::config_dir() {
        let p = d.join("aoryu");
        if p.exists() && !v.contains(&p) {
            v.push(p);
        }
    }
    v
}


/// Pasta onde o executável em execução está (pasta de instalação).
pub fn bin_dir() -> std::path::PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")))
}

/// Localiza um binário irmão na pasta de instalação (ex.: "aoryu",
/// "aoryu-engine-rs", com ou sem .exe).
pub fn sibling_binary(name: &str) -> Option<std::path::PathBuf> {
    let dir = bin_dir();
    let plain = dir.join(name);
    if plain.exists() {
        return Some(plain);
    }
    let exe = dir.join(format!("{name}.exe"));
    if exe.exists() {
        return Some(exe);
    }
    None
}

/// Resultado do setup de primeira execução (instalação limpa estilo
/// Claude/OpenCode: rodar o binário já cria toda a estrutura).
#[derive(Debug, Clone)]
pub struct FirstRun {
    pub created: bool,
    pub home: std::path::PathBuf,
    pub config_path: std::path::PathBuf,
    pub models_dir: std::path::PathBuf,
    pub install_dir: std::path::PathBuf,
}

/// Instalação limpa do motor + CLI: garante todas as pastas do usuário,
/// gera o `config.toml` padrão (com a pasta de modelos já preenchida) e o
/// `install-info.json` na primeira execução. Idempotente: nunca
/// sobrescreve config/credenciais existentes.
pub fn setup_first_run() -> std::io::Result<FirstRun> {
    ensure_dirs()?;
    let home = global_dir();
    for sub in ["models", "workspace"] {
        std::fs::create_dir_all(home.join(sub))?;
    }
    let config_path = crate::config::AoryuConfig::config_path();
    let created = !config_path.exists();
    if created {
        let mut cfg = crate::config::AoryuConfig::default();
        cfg.models.local_model_dirs = vec![home.join("models").to_string_lossy().to_string()];
        cfg.save().map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        let install = bin_dir();
        let info = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "installedAtEpoch": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            "installDir": install.to_string_lossy(),
            "configDir": home.to_string_lossy(),
            "configPath": config_path.to_string_lossy(),
            "modelsDir": home.join("models").to_string_lossy(),
            "binaries": {
                "aoryu": sibling_binary("aoryu").map(|b| b.to_string_lossy().to_string()),
                "engine": sibling_binary("aoryu-engine-rs").map(|b| b.to_string_lossy().to_string()),
                "gui": sibling_binary("aoryu-gui").map(|b| b.to_string_lossy().to_string()),
                "desktop": sibling_binary("aoryu-desktop").map(|b| b.to_string_lossy().to_string()),
            }
        });
        let _ = std::fs::write(
            home.join("install-info.json"),
            serde_json::to_string_pretty(&info).unwrap_or_default(),
        );
    }
    Ok(FirstRun {
        created,
        home: home.clone(),
        config_path,
        models_dir: home.join("models"),
        install_dir: bin_dir(),
    })
}

pub fn ensure_dirs() -> std::io::Result<()> {
    let base = global_dir();
    for d in [
        base.clone(),
        base.join("logs"),
        base.join("catalog"),
        base.join("sessions"),
        base.join("skills"),
        base.join("agents"),
        base.join("plugins"),
        base.join("memory"),
        base.join("agent-runs"),
    ] {
        std::fs::create_dir_all(&d)?;
    }
    // compat: mantÃ©m data_dir antigo acessÃ­vel tambÃ©m
    let _ = std::fs::create_dir_all(data_dir().join("logs"));
    Ok(())
}
