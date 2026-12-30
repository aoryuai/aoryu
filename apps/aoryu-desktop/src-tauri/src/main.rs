//! AORYU Desktop â€” shell Tauri completo (inspirado no OpenClaw, MIT).
//! Funcionalidades:
//! - System tray com menu (mostrar, fechar, sair)
//! - MÃºltiplas janelas (chat, monitor, config)
//! - Gerenciamento de daemon (start/stop/restart)
//! - Descoberta de gateway por Bonjour/mDNS
//! - Auto-start on boot
//! - NotificaÃ§Ãµes nativas
//! - Painel de dashboard com widgets configurÃ¡veis
//! - Abas de conversa com suporte a histÃ³rico

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use mdns_sd::ServiceDaemon;
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    Emitter, Manager, WebviewUrl, WebviewWindowBuilder,
};
use tauri_plugin_notification::NotificationExt;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct OpenAIConfig {
    api_key: String,
    base_url: String,
    model: String,
}

#[derive(Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Serialize, Deserialize)]
struct OpenAIResponse {
    choices: Vec<Choice>,
}

#[derive(Serialize, Deserialize)]
struct Choice {
    message: ChatMessage,
}

#[tauri::command]
async fn openai_chat(config: OpenAIConfig, messages: Vec<ChatMessage>) -> Result<String, String> {
    let client = reqwest::Client::new();
    let response = client
        .post(&format!("{}/chat/completions", config.base_url))
        .header("Authorization", format!("Bearer {}", config.api_key))
        .header("Content-Type", "application/json")
        .json(&serde_json::json!({
            "model": config.model,
            "messages": messages,
            "stream": false
        }))
        .send()
        .await
        .map_err(|e| e.to_string())?;

    let data: OpenAIResponse = response.json().await.map_err(|e| e.to_string())?;
    Ok(data.choices.first().map(|c| c.message.content.clone()).unwrap_or_default())
}

#[tauri::command]
async fn openai_list_models(config: OpenAIConfig) -> Result<Vec<String>, String> {
    let client = reqwest::Client::new();
    let response = client
        .get(&format!("{}/models", config.base_url))
        .header("Authorization", format!("Bearer {}", config.api_key))
        .send()
        .await
        .map_err(|e| e.to_string())?;

    let data: serde_json::Value = response.json().await.map_err(|e| e.to_string())?;
    let models = data["data"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|m| m["id"].as_str().map(String::from)).collect())
        .unwrap_or_default();
    Ok(models)
}

#[tauri::command]
async fn save_config(config: OpenAIConfig) -> Result<(), String> {
    let config_dir = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
    let path = std::path::Path::new(&config_dir).join("aoryu").join("openai_config.json");
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&config).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn load_config() -> Result<OpenAIConfig, String> {
    let config_dir = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
    let path = std::path::Path::new(&config_dir).join("aoryu").join("openai_config.json");
    if path.exists() {
        let content = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let config: OpenAIConfig = serde_json::from_str(&content).map_err(|e| e.to_string())?;
        Ok(config)
    } else {
        Ok(OpenAIConfig {
            api_key: String::new(),
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-4o".to_string(),
        })
    }
}


// ======================= Comandos do desktop React =======================

#[derive(Serialize)]
struct DaemonStatus {
    base: String,
    healthy: bool,
}

#[derive(Serialize)]
struct ShellResult {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

#[tauri::command]
async fn daemon_status() -> DaemonStatus {
    let base = daemon_base();
    let ok = healthy(&base);
    DaemonStatus { base, healthy: ok }
}

#[tauri::command]
async fn ensure_daemon_cmd() -> bool {
    let base = daemon_base();
    ensure_daemon(&base);
    healthy(&base)
}

#[tauri::command]
async fn current_dir_cmd() -> String {
    std::env::current_dir()
        .map(|d| d.to_string_lossy().to_string())
        .unwrap_or_default()
}

#[tauri::command]
async fn run_shell(command: String, cwd: Option<String>) -> Result<ShellResult, String> {
    let trimmed = command.trim().to_string();
    if trimmed.is_empty() {
        return Ok(ShellResult { code: Some(0), stdout: String::new(), stderr: String::new() });
    }
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", &trimmed]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", &trimmed]);
        c
    };
    if let Some(dir) = cwd.as_deref().filter(|d| !d.trim().is_empty()) {
        cmd.current_dir(dir);
    }
    cmd.stdin(Stdio::null());
    let out = cmd.output().map_err(|e| e.to_string())?;
    let cap = |b: Vec<u8>| {
        let text = String::from_utf8_lossy(&b).to_string();
        if text.chars().count() > 60_000 {
            text.chars().take(60_000).collect::<String>() + "\n…(saída truncada)"
        } else {
            text
        }
    };
    Ok(ShellResult {
        code: out.status.code(),
        stdout: cap(out.stdout),
        stderr: cap(out.stderr),
    })
}

#[tauri::command]
async fn list_files() -> Vec<String> {
    let root = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let mut out: Vec<String> = Vec::new();
    fn walk(dir: &std::path::Path, root: &std::path::Path, depth: usize, out: &mut Vec<String>) {
        if depth > 3 || out.len() >= 400 {
            return;
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut paths: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            if out.len() >= 400 {
                break;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.')
                || matches!(name, "target" | "node_modules" | "dist" | "gen")
            {
                continue;
            }
            if path.is_dir() {
                walk(&path, root, depth + 1, out);
            } else if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    walk(&root, &root, 0, &mut out);
    out
}

#[tauri::command]
async fn read_workspace_file(path: String) -> Result<String, String> {
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    let root_canon = std::fs::canonicalize(&root).unwrap_or(root.clone());
    let joined = if std::path::Path::new(&path).is_absolute() {
        std::path::PathBuf::from(&path)
    } else {
        root.join(&path)
    };
    let canon = std::fs::canonicalize(&joined).map_err(|e| e.to_string())?;
    if !canon.starts_with(&root_canon) {
        return Err("caminho fora do workspace".to_string());
    }
    let text = std::fs::read_to_string(&canon).map_err(|e| e.to_string())?;
    Ok(text.chars().take(60_000).collect())
}


// ================= Instalação limpa / primeira execução =================
// Estilo Claude/OpenCode: o instalador coloca o app + binários na pasta de
// instalação; na primeira abertura criamos toda a estrutura de configuração
// do usuário (sem sobrescrever nada em execuções seguintes).

fn aoryu_home() -> std::path::PathBuf {
    if let Ok(v) = std::env::var("AORYU_CONFIG_DIR") {
        if !v.trim().is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    if let Ok(v) = std::env::var("AORYU_HOME") {
        if !v.trim().is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    #[cfg(windows)]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return std::path::PathBuf::from(appdata).join("aoryu");
            }
        }
    }
    let home = std::env::var("HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    home.join(".config").join("aoryu")
}

fn exe_dir() -> std::path::PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")))
}

/// Cria a estrutura completa na primeira execução. Idempotente: nunca
/// sobrescreve config/credenciais existentes.
fn first_run_setup() -> (std::path::PathBuf, bool) {
    let home = aoryu_home();
    let config_path = home.join("config.toml");
    let created = !config_path.exists();
    for sub in [
        "", "models", "sessions", "logs", "catalog", "skills", "agents",
        "plugins", "memory", "agent-runs", "workspace",
    ] {
        let _ = std::fs::create_dir_all(home.join(sub));
    }
    if created {
        let exe = exe_dir();
        let bin_aoryu = exe.join(if cfg!(windows) { "aoryu.exe" } else { "aoryu" });
        let bin_engine = exe.join(if cfg!(windows) { "aoryu-engine-rs.exe" } else { "aoryu-engine-rs" });
        let bin_gui = exe.join(if cfg!(windows) { "aoryu-gui.exe" } else { "aoryu-gui" });
        let fmt = |p: &std::path::PathBuf| p.to_string_lossy().replace('\\', "/");
        let toml = format!(
            "# AORYU — configuração gerada automaticamente na primeira execução.\n\
             # Edite à vontade: o app nunca sobrescreve este arquivo.\n\n\
             [application]\nname = \"AORYU AI\"\nlanguage = \"pt-BR\"\ntheme = \"forest\"\n\n\
             [interface]\nanimations = true\nreduced_motion = false\nshow_system_monitor = true\nanimation_fps = 12\nshow_sidebar = true\ncompact_mode = false\n\n\
             [daemon]\nenabled = true\nhost = \"127.0.0.1\"\nport = 8089\n\n\
             [provider_catalog]\nenabled = true\nrefresh_interval_hours = 24\ncache_enabled = true\nsources = [\"models.dev\", \"openrouter\", \"litellm\"]\n\n\
             [routing]\ndefault_strategy = \"manual\"\nallow_fallback = true\nrequire_confirmation_for_provider_switch = true\n\n\
             [routing.rules]\n\n\
             [agents]\nmax_concurrent = 3\napproval_required = true\n\n\
             [models]\ndefault_provider = \"custom\"\ndefault_model = \"\"\nauto_unload_previous = true\nresource_profile = \"balanced\"\nlocal_model_dirs = [\"{models_dir}\"]\nthinking = \"default\"\n\n\
             [security]\nworkspace_restriction = true\nallow_external_network = false\nrequire_approval_for_destructive_tools = true\n\n\
             [mcp]\nservers = []\n\n\
             [resources]\nmax_ram_percent = 75\nvram_reserve_mb = 1024\nprompt_cache_ram_mb = 2048\nkv_cache_type = \"q8_0\"\n\n\
             [desktop]\ninstall_dir = \"{install_dir}\"\naoryu_bin = \"{bin_aoryu}\"\nengine_bin = \"{bin_engine}\"\ngui_bin = \"{bin_gui}\"\n",
            models_dir = fmt(&home.join("models")),
            install_dir = fmt(&exe),
            bin_aoryu = fmt(&bin_aoryu),
            bin_engine = fmt(&bin_engine),
            bin_gui = fmt(&bin_gui),
        );
        let _ = std::fs::write(&config_path, toml);
        let marker = home.join("install-info.json");
        let info = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "installedAt": chrono_now(),
            "installDir": exe.to_string_lossy(),
            "configDir": home.to_string_lossy(),
            "modelsDir": home.join("models").to_string_lossy(),
            "binaries": {
                "aoryu": bin_aoryu.to_string_lossy(),
                "engine": bin_engine.to_string_lossy(),
                "gui": bin_gui.to_string_lossy(),
            }
        });
        let _ = std::fs::write(&marker, serde_json::to_string_pretty(&info).unwrap_or_default());
    }
    (home, created)
}

fn chrono_now() -> String {
    // RFC3339 simples sem depender de chrono neste crate.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

#[derive(Serialize)]
struct InstallInfo {
    home: String,
    created: bool,
    config_path: String,
    models_dir: String,
    install_dir: String,
    has_aoryu: bool,
    has_engine: bool,
    has_gui: bool,
    has_desktop: bool,
}

#[tauri::command]
async fn install_info() -> InstallInfo {
    let (home, created) = first_run_setup();
    let exe = exe_dir();
    let has = |name: &str| exe.join(name).exists();
    InstallInfo {
        home: home.to_string_lossy().to_string(),
        created,
        config_path: home.join("config.toml").to_string_lossy().to_string(),
        models_dir: home.join("models").to_string_lossy().to_string(),
        install_dir: exe.to_string_lossy().to_string(),
        has_aoryu: has("aoryu") || has("aoryu.exe"),
        has_engine: has("aoryu-engine-rs") || has("aoryu-engine-rs.exe"),
        has_gui: has("aoryu-gui") || has("aoryu-gui.exe"),
        has_desktop: has("aoryu-desktop") || has("aoryu-desktop.exe"),
    }
}

// Auto-start on boot
#[tauri::command]
async fn enable_autostart() -> Result<(), String> {
    // Windows: create shortcut in startup folder
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let startup_dir = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
        let startup_path = std::path::Path::new(&startup_dir)
            .join("Microsoft\\Windows\\Start Menu\\Programs\\Startup")
            .join("AORYU.lnk");
        let exe_path = std::env::current_exe().map_err(|e| e.to_string())?;
        let exe_str = exe_path.to_str().ok_or("invalid path")?;
        let cmd = format!(
            r#"powershell -Command "$WshShell = New-Object -ComObject WScript.Shell; $Shortcut = $WshShell.CreateShortcut('{}'); $Shortcut.TargetPath = '{}'; $Shortcut.Save()""#,
            startup_path.to_str().ok_or("invalid path")?,
            exe_str
        );
        std::process::Command::new("cmd")
            .args(["/C", &cmd])
            .creation_flags(0x0800_0000)
            .output()
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
async fn disable_autostart() -> Result<(), String> {
    #[cfg(windows)]
    {
        let startup_dir = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
        let startup_path = std::path::Path::new(&startup_dir)
            .join("Microsoft\\Windows\\Start Menu\\Programs\\Startup")
            .join("AORYU.lnk");
        if startup_path.exists() {
            std::fs::remove_file(startup_path).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}


fn daemon_base() -> String {
    if let Ok(u) = std::env::var("AORYU_URL") {
        if !u.trim().is_empty() {
            return u.trim_end_matches('/').to_string();
        }
    }
    let port = std::env::var("AORYU_DAEMON_PORT")
        .ok()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(8089);
    format!("http://127.0.0.1:{port}")
}

fn healthy(base: &str) -> bool {
    let addr = match base.strip_prefix("http://").unwrap_or(base).split('/').next() {
        Some(a) => a.to_string(),
        None => return false,
    };
    let mut stream = match TcpStream::connect_timeout(
        &addr.parse().unwrap_or_else(|_| "127.0.0.1:8089".parse().unwrap()),
        Duration::from_millis(600),
    ) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    if stream.write_all(b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = [0u8; 512];
    match stream.read(&mut buf) {
        Ok(n) => String::from_utf8_lossy(&buf[..n]).contains("200"),
        Err(_) => false,
    }
}

fn find_aoryu() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("AORYU_BIN") {
        if !p.trim().is_empty() {
            return Some(std::path::PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in ["aoryu.exe", "aoryu"] {
                let cand = dir.join(name);
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
    }
    // Pasta de instalação registrada no config.toml ([desktop] install_dir).
    let cfg_path = aoryu_home().join("config.toml");
    if let Ok(text) = std::fs::read_to_string(&cfg_path) {
        for line in text.lines() {
            let line = line.trim();
            if let Some(v) = line.strip_prefix("install_dir") {
                if let Some(v) = v.split('=').nth(1) {
                    let dir = v.trim().trim_matches('"').trim_matches('\'');
                    if !dir.is_empty() {
                        for name in ["aoryu.exe", "aoryu"] {
                            let cand = std::path::PathBuf::from(dir).join(name);
                            if cand.exists() {
                                return Some(cand);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn ensure_daemon(base: &str) {
    if healthy(base) {
        return;
    }
    let mut cmd = match find_aoryu() {
        Some(p) => Command::new(p),
        None => Command::new("aoryu"),
    };
    cmd.args(["daemon", "start"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let _ = cmd.spawn();
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if healthy(base) {
            break;
        }
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// Inicia descoberta mDNS para gateways AORYU na rede local
fn start_mdns_discovery(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let mdns = match ServiceDaemon::new() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("Falha ao criar daemon mDNS: {e}");
                return;
            }
        };

        let receiver = match mdns.browse("_aoryu._tcp.local.") {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Falha ao browse mDNS: {e}");
                return;
            }
        };

        loop {
            match receiver.recv_timeout(Duration::from_secs(1)) {
                Ok(event) => {
                    match event {
                        mdns_sd::ServiceEvent::ServiceFound(service_type, service_name) => {
                            println!("Gateway encontrado: {} ({})", service_name, service_type);
                            app.notification()
                                .builder()
                                .title("Gateway encontrado")
                                .body(&format!("Gateway AORYU descoberto: {}", service_name))
                                .show()
                                .unwrap();
                            let _ = app.emit("mdns-service-found", serde_json::json!({
                                "service_type": service_type,
                                "service_name": service_name
                            }));
                        }
                        mdns_sd::ServiceEvent::ServiceResolved(service_info) => {
                            println!("Gateway resolvido: {}", service_info.get_fullname());
                            app.notification()
                                .builder()
                                .title("Gateway resolvido")
                                .body(&format!("Gateway AORYU resolvido em {}:{}", service_info.get_hostname(), service_info.get_port()))
                                .show()
                                .unwrap();
                            let _ = app.emit("mdns-service-resolved", serde_json::json!({
                                "fullname": service_info.get_fullname(),
                                "hostname": service_info.get_hostname(),
                                "port": service_info.get_port(),
                                "addresses": service_info.get_addresses().iter().map(|a| a.to_string()).collect::<Vec<_>>()
                            }));
                        }
                        mdns_sd::ServiceEvent::ServiceRemoved(service_type, service_name) => {
                            println!("Gateway removido: {} ({})", service_name, service_type);
                            app.notification()
                                .builder()
                                .title("Gateway removido")
                                .body(&format!("Gateway AORYU removido: {}", service_name))
                                .show()
                                .unwrap();
                            let _ = app.emit("mdns-service-removed", serde_json::json!({
                                "service_type": service_type,
                                "service_name": service_name
                            }));
                        }
                        _ => {}
                    }
                }
                Err(_) => {
                    // Timeout, continue browsing
                }
            }
        }
    });
}

// Dashboard widget data structure
#[derive(serde::Serialize)]
struct DashboardWidget {
    id: String,
    widget_type: String,
    title: String,
    value: String,
    unit: String,
    color: String,
}

fn get_dashboard_widgets() -> Vec<DashboardWidget> {
    vec![
        DashboardWidget {
            id: "cpu".to_string(),
            widget_type: "gauge".to_string(),
            title: "CPU".to_string(),
            value: "45.2".to_string(),
            unit: "%".to_string(),
            color: "#3b82f6".to_string(),
        },
        DashboardWidget {
            id: "memory".to_string(),
            widget_type: "gauge".to_string(),
            title: "Memory".to_string(),
            value: "62.1".to_string(),
            unit: "%".to_string(),
            color: "#10b981".to_string(),
        },
        DashboardWidget {
            id: "vram".to_string(),
            widget_type: "gauge".to_string(),
            title: "VRAM".to_string(),
            value: "3.2".to_string(),
            unit: "GB".to_string(),
            color: "#f59e0b".to_string(),
        },
        DashboardWidget {
            id: "tokens".to_string(),
            widget_type: "counter".to_string(),
            title: "Tokens/s".to_string(),
            value: "12.5".to_string(),
            unit: "tok/s".to_string(),
            color: "#8b5cf6".to_string(),
        },
        DashboardWidget {
            id: "connections".to_string(),
            widget_type: "counter".to_string(),
            title: "Active".to_string(),
            value: "3".to_string(),
            unit: "conn".to_string(),
            color: "#ec4899".to_string(),
        },
    ]
}

fn main() {
    // Instalação limpa: na primeira abertura cria config/pastas do usuário.
    let _ = first_run_setup();
    let base = daemon_base();
    ensure_daemon(&base);
    let _url = format!("{base}/#/chat");
    let monitor_url = format!("{base}/#/monitor");
    let config_url = format!("{base}/#/settings");

    tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .invoke_handler(tauri::generate_handler![
            openai_chat,
            openai_list_models,
            save_config,
            load_config,
            enable_autostart,
            disable_autostart,
            daemon_status,
            ensure_daemon_cmd,
            current_dir_cmd,
            run_shell,
            list_files,
            read_workspace_file,
            install_info
        ])
        .setup(move |app| {
            // Create system tray
            let show_i = MenuItem::with_id(app, "show", "Mostrar", true, None::<&str>)?;
            let runs_i = MenuItem::with_id(app, "agent_runs", "Agent Runs", true, None::<&str>)?;
            let close_i = MenuItem::with_id(app, "close", "Minimizar", true, None::<&str>)?;
            let quit_i = MenuItem::with_id(app, "quit", "Sair", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_i, &runs_i, &close_i, &quit_i])?;

            let _tray = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("AORYU")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "quit" => {
                        app.exit(0);
                    }
                    "close" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.hide();
                        }
                    }
                    "show" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    "agent_runs" => {
                        if let Some(w) = app.get_webview_window("agent-runs") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        } else {
                            let runs_url = format!("{}/aoryu/web/agent-runs.html", daemon_base());
                            if let Ok(parsed) = runs_url.parse::<tauri::Url>() {
                                let _ = WebviewWindowBuilder::new(app, "agent-runs", WebviewUrl::External(parsed))
                                    .title("AORYU Agent Runs")
                                    .inner_size(1100.0, 720.0)
                                    .build();
                            }
                        }
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| match event {
                    TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } => {
                        let app = tray.app_handle();
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    _ => {}
                })
                .build(app)?;

            // Start mDNS discovery
            let app_handle = app.handle().clone();
            start_mdns_discovery(app_handle.clone());

            // Create main window: frontend React local (Tauri + React).
            // O React fala com o daemon em 127.0.0.1 via fetch + comandos invoke.
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("AORYU")
                .inner_size(1440.0, 900.0)
                .min_inner_size(900.0, 600.0)
                .build()?;

            // Create monitoring window with dashboard
            let monitor_parsed: tauri::Url = monitor_url
                .parse()
                .unwrap_or_else(|_| "http://127.0.0.1:8089/monitor/".parse().unwrap());

            WebviewWindowBuilder::new(app, "monitor", WebviewUrl::External(monitor_parsed.clone()))
                .title("AORYU Monitor")
                .inner_size(1200.0, 800.0)
                .resizable(true)
                .min_inner_size(800.0, 600.0)
                .build()?;

            // Create config window
            let config_parsed: tauri::Url = config_url
                .parse()
                .unwrap_or_else(|_| "http://127.0.0.1:8089/config/".parse().unwrap());

            WebviewWindowBuilder::new(app, "config", WebviewUrl::External(config_parsed.clone()))
                .title("AORYU Config")
                .inner_size(900.0, 700.0)
                .resizable(true)
                .min_inner_size(700.0, 500.0)
                .build()?;

            // Start periodic monitor update
            let app_handle2 = app.handle().clone();
            std::thread::spawn(move || {
                let mut interval = std::time::Instant::now();
                loop {
                    let now = std::time::Instant::now();
                    let elapsed = now.duration_since(interval);
                    if elapsed.as_secs() >= 1 {
                        // Emit monitor update
                        let _ = app_handle2.emit("monitor-update", serde_json::json!({
                            "cpu": 45.2,
                            "memory": 62.1,
                            "vram": 3.2,
                            "tokens": 12.5,
                            "connections": 3
                        }));
                        // Emit dashboard widgets
                        let _ = app_handle2.emit("dashboard-widgets", serde_json::json!(get_dashboard_widgets()));
                        interval = now;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            });

            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("erro ao rodar o AORYU Desktop");
}
