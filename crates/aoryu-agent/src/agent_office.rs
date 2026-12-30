use serde_json::json;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct AgentOfficeCfg {
    pub port: u16,
    pub token: String,
}
pub fn cfg() -> Option<AgentOfficeCfg> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    let p = PathBuf::from(home)
        .join(".agent-office-3d")
        .join("config.json");
    let txt = std::fs::read_to_string(p).ok()?;
    let v: serde_json::Value = serde_json::from_str(&txt).ok()?;
    let token = v.get("token")?.as_str()?.to_string();
    let port = v.get("port").and_then(|x| x.as_u64()).unwrap_or(4317) as u16;
    Some(AgentOfficeCfg { port, token })
}

pub fn post(
    cfg: &AgentOfficeCfg,
    event_name: &str,
    session_id: &str,
    detail: Option<&str>,
    tool_name: Option<&str>,
    model: Option<&str>,
) {
    let body = json!({
        "v": 1,
        "source": "hook",
        "ts": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64,
        "payload": {
            "event_name": event_name,
            "session_id": session_id,
            "cwd": std::env::current_dir().ok().map(|p| p.to_string_lossy().to_string()),
            "session_title": "AORYU agent",
            "model": model,
            "tool_name": tool_name,
            "tool_detail": detail.map(|d| json!({"description": d}))
        }
    }).to_string();
    let url = format!("http://127.0.0.1:{}/api/events/opencode", cfg.port);
    let token = cfg.token.clone();
    std::thread::spawn(move || {
        let _ = post_raw(&url, &token, &body);
    });
}

fn post_raw(url: &str, token: &str, body: &str) -> Result<(), String> {
    use std::io::{Read, Write};
    let url = url.strip_prefix("http://").ok_or("bad url")?;
    let (host, path) = url.split_once('/').ok_or("bad url")?;
    let mut stream = std::net::TcpStream::connect(host).map_err(|e| e.to_string())?;
    let req = format!("POST /{} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nx-agent-office-token: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", path, host, token, body.as_bytes().len(), body);
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut buf = [0u8; 256];
    let _ = stream.read(&mut buf);
    Ok(())
}

pub fn emit(
    event_name: &str,
    session_id: &str,
    detail: Option<&str>,
    tool_name: Option<&str>,
    model: Option<&str>,
) {
    if let Some(cfg) = cfg() {
        post(&cfg, event_name, session_id, detail, tool_name, model);
    }
}
