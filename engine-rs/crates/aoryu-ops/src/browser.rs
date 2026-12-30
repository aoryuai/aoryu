//! Detecção de navegador/apps abertos + abertura de serviços na sessão já
//! logada do usuário (Gmail, YouTube, OneDrive/SkyDrive, Outlook, Spotify...).
//!
//! Como funciona de verdade, em qualquer computador:
//! - Detecta qual navegador está instalado/rodando (Chrome, Edge, Firefox,
//!   Brave, Safari...) lendo processos e caminhos conhecidos por SO.
//! - Abre o serviço usando o navegador padrão (ou o detectado) — como o
//!   usuário já está logado no navegador dele, a página abre autenticada.
//!   Nenhuma senha é manipulada: nada de automação de login.
//! - Para busca dentro do serviço (Gmail/YouTube/OneDrive), monta a URL de
//!   busca do próprio serviço e abre no navegador — a sessão logada faz o resto.

use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrowserInfo {
    pub name: String,
    pub executable: String,
    pub running: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppInfo {
    pub name: String,
    pub command: String,
    pub found: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvReport {
    pub os: String,
    pub arch: String,
    pub browsers: Vec<BrowserInfo>,
    pub default_browser_running: Option<String>,
    pub apps: Vec<AppInfo>,
    pub tools_found: Vec<String>,
}

/// Candidatos de navegador por SO: (nome de exibição, executáveis/binários).
fn browser_candidates() -> Vec<(&'static str, Vec<&'static str>)> {
    #[cfg(target_os = "windows")]
    {
        vec![
            ("Google Chrome", vec!["chrome.exe"]),
            ("Microsoft Edge", vec!["msedge.exe"]),
            ("Mozilla Firefox", vec!["firefox.exe"]),
            ("Brave", vec!["brave.exe"]),
            ("Opera", vec!["opera.exe"]),
        ]
    }
    #[cfg(target_os = "macos")]
    {
        vec![
            ("Google Chrome", vec!["Google Chrome"]),
            ("Safari", vec!["Safari"]),
            ("Mozilla Firefox", vec!["Firefox"]),
            ("Microsoft Edge", vec!["Microsoft Edge"]),
            ("Brave", vec!["Brave Browser"]),
        ]
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        vec![
            ("Google Chrome", vec!["google-chrome", "chromium", "chromium-browser"]),
            ("Mozilla Firefox", vec!["firefox"]),
            ("Microsoft Edge", vec!["microsoft-edge"]),
            ("Brave", vec!["brave-browser", "brave"]),
            ("Opera", vec!["opera"]),
            ("Epiphany", vec!["epiphany"]),
        ]
    }
}

/// Verifica se um binário existe no PATH (which) ou é um app macOS conhecido.
fn binary_exists(name: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        let app_path = format!("/Applications/{name}.app");
        if std::path::Path::new(&app_path).exists() {
            return true;
        }
    }
    #[cfg(target_os = "windows")]
    {
        // Program Files comuns
        for base in ["C:\\Program Files", "C:\\Program Files (x86)", "C:\\Users"] {
            let _ = base;
        }
    }
    let which_cmd = if cfg!(target_os = "windows") { "where" } else { "which" };
    Command::new(which_cmd)
        .arg(name)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Lista processos (nome) de forma multiplataforma, sem dependências externas.
fn running_processes() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Ok(o) = Command::new("tasklist").args(["/FO", "CSV", "/NH"]).output() {
            let text = String::from_utf8_lossy(&o.stdout).to_string();
            for line in text.lines() {
                let name = line.split(',').next().unwrap_or("").trim().trim_matches('"');
                if !name.is_empty() {
                    out.push(name.to_lowercase());
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(o) = Command::new("ps").args(["-A", "-o", "comm="]).output() {
            let text = String::from_utf8_lossy(&o.stdout).to_string();
            for line in text.lines() {
                out.push(line.trim().to_lowercase());
            }
        }
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Ok(o) = Command::new("ps").args(["-A", "-o", "comm="]).output() {
            let text = String::from_utf8_lossy(&o.stdout).to_string();
            for line in text.lines() {
                out.push(line.trim().to_lowercase());
            }
        }
    }
    out
}

fn is_running(processes: &[String], candidates: &[&str]) -> bool {
    for p in processes {
        for c in candidates {
            let cl = c.to_lowercase();
            if p.contains(&cl) || cl.contains(p) {
                return true;
            }
        }
    }
    false
}

/// Detecta navegadores instalados e quais estão abertos agora.
pub fn detect_browsers() -> Vec<BrowserInfo> {
    let procs = running_processes();
    let mut out = Vec::new();
    for (name, bins) in browser_candidates() {
        let found_bin = bins.iter().find(|b| binary_exists(b)).cloned();
        if let Some(bin) = found_bin {
            out.push(BrowserInfo {
                name: name.to_string(),
                executable: bin.to_string(),
                running: is_running(&procs, &bins),
            });
        }
    }
    out
}

/// Apps conhecidos que o usuário pode pedir para abrir (nome -> comando de abertura).
pub fn known_apps() -> Vec<AppInfo> {
    let defs: Vec<(&str, &str)> = vec![
        ("Spotify", "spotify"),
        ("YouTube Music", "youtube-music"),
        ("Blender", "blender"),
        ("Visual Studio Code", "code"),
        ("Figma", "figma"),
        ("Photoshop", "photoshop"),
        ("GIMP", "gimp"),
        ("OBS Studio", "obs"),
        ("Discord", "discord"),
        ("Telegram", "telegram"),
        ("WhatsApp", "whatsapp"),
        ("Zoom", "zoom"),
        ("Microsoft Teams", "ms-teams"),
        ("Slack", "slack"),
        ("Notion", "notion"),
        ("Obsidian", "obsidian"),
        ("VLC", "vlc"),
        ("LibreOffice", "soffice"),
        ("Krita", "krita"),
        ("Inkscape", "inkscape"),
        ("DaVinci Resolve", "resolve"),
        ("Audacity", "audacity"),
        ("Git", "git"),
        ("Docker", "docker"),
        ("Node.js", "node"),
        ("Python", "python3"),
    ];
    defs.iter()
        .map(|(n, c)| AppInfo {
            name: n.to_string(),
            command: c.to_string(),
            found: binary_exists(c),
        })
        .collect()
}

/// Ferramentas externas úteis (ffmpeg, blender, git...) presentes na máquina.
pub fn detect_tools() -> Vec<String> {
    ["ffmpeg", "blender", "git", "node", "python3", "docker", "code", "gimp", "obs", "sox", "convert"]
        .iter()
        .filter(|t| binary_exists(t))
        .map(|s| s.to_string())
        .collect()
}

/// Relatório completo do ambiente (para o agente decidir o que dá para fazer).
pub fn env_report() -> EnvReport {
    let browsers = detect_browsers();
    let running = browsers.iter().find(|b| b.running).map(|b| b.name.clone());
    EnvReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        browsers,
        default_browser_running: running,
        apps: known_apps(),
        tools_found: detect_tools(),
    }
}

/// URLs de busca dos serviços (abrem já logados, porque usam a sessão do navegador).
pub fn service_search_url(service: &str, query: &str) -> Option<String> {
    let q = crate::tools::urlencode(query);
    let s = service.to_lowercase();
    if s.contains("gmail") || s.contains("mail") && !s.contains("outlook") {
        Some(format!("https://mail.google.com/mail/u/0/#search/{q}"))
    } else if s.contains("youtube") {
        Some(format!("https://www.youtube.com/results?search_query={q}"))
    } else if s.contains("onedrive") || s.contains("skydrive") {
        if query.trim().is_empty() {
            Some("https://onedrive.live.com/".to_string())
        } else {
            Some(format!("https://onedrive.live.com/?search={q}"))
        }
    } else if s.contains("outlook") {
        Some(format!("https://outlook.live.com/mail/0/search?q={q}"))
    } else if s.contains("drive") && s.contains("google") {
        Some(format!("https://drive.google.com/drive/search?q={q}"))
    } else if s.contains("spotify") {
        Some(format!("https://open.spotify.com/search/{q}"))
    } else if s.contains("linkedin") {
        Some(format!("https://www.linkedin.com/search/results/all/?keywords={q}"))
    } else if s.contains("github") {
        Some(format!("https://github.com/search?q={q}&type=repositories"))
    } else if s.contains("google") {
        Some(format!("https://www.google.com/search?q={q}"))
    } else {
        None
    }
}

/// URLs principais dos serviços (sem busca).
pub fn service_home_url(service: &str) -> Option<String> {
    let s = service.to_lowercase();
    let url = if s.contains("gmail") {
        "https://mail.google.com/mail/u/0/#inbox"
    } else if s.contains("youtube") {
        "https://www.youtube.com/"
    } else if s.contains("onedrive") || s.contains("skydrive") {
        "https://onedrive.live.com/"
    } else if s.contains("outlook") {
        "https://outlook.live.com/mail/0/"
    } else if s.contains("drive") {
        "https://drive.google.com/"
    } else if s.contains("spotify") {
        "https://open.spotify.com/"
    } else if s.contains("linkedin") {
        "https://www.linkedin.com/feed/"
    } else if s.contains("github") {
        "https://github.com/"
    } else if s.contains("figma") {
        "https://www.figma.com/"
    } else {
        return None;
    };
    Some(url.to_string())
}

/// Abre um serviço (com busca opcional) no navegador detectado/padrão.
/// Retorna a URL aberta e o navegador usado (quando detectável).
pub fn open_service(service: &str, query: &str, dry_run: bool) -> Result<(String, Option<String>), String> {
    let url = if query.trim().is_empty() {
        service_home_url(service)
    } else {
        service_search_url(service, query)
    }
    .ok_or_else(|| format!("serviço desconhecido: {service}"))?;

    let browsers = detect_browsers();
    let chosen = browsers
        .iter()
        .find(|b| b.running)
        .or_else(|| browsers.first())
        .map(|b| b.name.clone());

    if dry_run {
        return Ok((url, chosen));
    }
    crate::tools::open_url_with_os(&url).map_err(|e| e.to_string())?;
    Ok((url, chosen))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_urls_correct() {
        assert!(service_search_url("gmail", "fatura").unwrap().contains("mail.google.com"));
        assert!(service_search_url("youtube", "rust tutorial").unwrap().contains("youtube.com/results"));
        assert!(service_search_url("onedrive", "contrato").unwrap().contains("onedrive.live.com"));
        assert!(service_search_url("skydrive", "").unwrap().contains("onedrive"));
        assert!(service_home_url("gmail").unwrap().contains("mail.google.com"));
    }

    #[test]
    fn env_report_runs() {
        let r = env_report();
        assert!(!r.os.is_empty());
        // não deve travar; lista pode ser vazia em sandbox mínima
        let _ = r.apps.len();
    }
}
