use crate::{check_auth, unauthorized, DaemonState};
use axum::{
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    Json,
};
use serde_json::json;
use std::sync::Arc;

fn ok(v: serde_json::Value) -> axum::response::Response {
    Json(v).into_response()
}
fn err(code: u16, msg: &str) -> axum::response::Response {
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(json!({"error": msg}))).into_response()
}
fn require_ui(headers: &HeaderMap) -> std::result::Result<(), String> {
    // same as auth for now (single-user local daemon)
    let _ = headers;
    Ok(())
}

pub async fn api_control_status(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({
        "engineSetup": false,
        "status": "ready",
        "version": env!("CARGO_PKG_VERSION"),
        "service": "aoryu-daemon"
    }))
    .into_response()
}

pub async fn api_shell_title(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    _body: Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"ok": true})).into_response()
}

pub async fn api_events(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // SSE simples: mantém conexão viva com eventos periódicos.
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures_util::stream;
    let stream = stream::unfold(0u64, |n| async move {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let data = json!({"type":"tick","n":n,"service":"aoryu"}).to_string();
        let ev = Ok::<_, std::convert::Infallible>(Event::default().event("monitor").data(data));
        Some((ev, n + 1))
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn api_monitor(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let sys = aoryu_core::sysinfo::collect();
    Json(json!({
        "ok": true,
        "service": "aoryu-daemon",
        "system": sys,
        "default_provider": state.config.models.default_provider,
        "default_model": state.config.models.default_model,
        "active_chats": state.active_chats.load(std::sync::atomic::Ordering::Relaxed),
        "time": chrono::Utc::now().to_rfc3339(),
    }))
    .into_response()
}

pub async fn api_agent_status(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"state":"idle","paused":false,"reason":"ready"})).into_response()
}

pub async fn api_agent_pending(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"chats": []})).into_response()
}

pub async fn api_agent_compaction(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"model": null})).into_response()
}

pub async fn api_agent_compaction_put(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"ok": true})).into_response()
}

pub async fn api_agent_tools(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"tools": [], "mcp": [], "custom": []})).into_response()
}

pub async fn api_agent_runs(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let runs = state.run_registry.list();
    Json(json!({"runs": runs, "total": runs.len()})).into_response()
}

pub async fn api_engine_first_run(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"status":"ready","gpus":[],"message":"AORYU daemon ativo."})).into_response()
}

pub async fn api_engine_job(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"job": null})).into_response()
}

pub async fn api_locale(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"locale":"pt-BR","language":"pt-BR"})).into_response()
}

pub async fn api_shell(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"desktop": true, "name":"AORYU"})).into_response()
}

pub async fn api_chats(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // Mapeia sessões AORYU para formato esperado pela UI (mínimo).
    let root = Some(aoryu_core::session::sessions_dir());
    let mut chats = Vec::new();
    if let Some(dir) = root {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let path = e.path();
                if path.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(text) = std::fs::read_to_string(&path) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                        let id = v
                            .get("id")
                            .and_then(|x| x.as_str())
                            .unwrap_or_default()
                            .to_string();
                        let title = v
                            .get("title")
                            .and_then(|x| x.as_str())
                            .unwrap_or("Chat")
                            .to_string();
                        let updated = v
                            .get("updated_at")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .to_string();
                        if !id.is_empty() {
                            chats.push(json!({"chatId": id, "title": title, "folder": null, "updatedAt": updated, "rev": 1}));
                        }
                    }
                }
            }
        }
    }
    Json(json!({"chats": chats, "damaged": [], "newer": []})).into_response()
}

pub async fn api_chats_create(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let id = format!("chat-{}", &uuid::Uuid::new_v4().to_string()[..8]);
    Json(
        json!({"chatId": id, "rev": 1, "session": {"id": id, "title":"Novo chat", "messages": []}}),
    )
    .into_response()
}

pub async fn api_tasks(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"tasks": []})).into_response()
}

pub async fn api_native(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // Formato completo de NativeState; motor nativo do Aoryu nao existe no AORYU.
    Json(serde_json::json!({
        "available": false,
        "checking": false,
        "repo": "",
        "summary": "Motor nativo do Aoryu nao instalado. O AORYU usa os modelos locais e os provedores configurados.",
        "error": null,
        "version": null,
        "downloadDirectory": "",
        "visionReader": false,
        "packaged": false,
        "catalog": null,
        "installed": null,
        "hardware": null,
        "fields": [],
        "instances": [],
        "defaultId": null,
        "jobs": [],
        "stoppedForUpdate": null,
        "capabilities": {}
    })).into_response()
}
pub async fn api_native_downloads(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(serde_json::json!({"items": [], "active": 0, "worker": false})).into_response()
}
pub async fn api_app_mode(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(serde_json::json!({"mode":"local","app":"aoryu"})).into_response()
}
pub async fn api_chat_active(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(serde_json::json!({"active":null,"chat":null})).into_response()
}
pub async fn api_shell_prefs(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
    _body: Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(serde_json::json!({"ok":true})).into_response()
}
pub async fn api_engine_validate(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
    _body: Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(serde_json::json!({"ok":true,"valid":true,"engine":"aoryu","issues":[]})).into_response()
}

fn models_dir_path() -> std::path::PathBuf {
    let d = aoryu_core::data_dir().join("models");
    let _ = std::fs::create_dir_all(&d);
    d
}

fn registry_path() -> std::path::PathBuf {
    aoryu_core::data_dir().join("local_models.json")
}

fn read_registry() -> Vec<serde_json::Value> {
    std::fs::read_to_string(registry_path())
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<serde_json::Value>>(&t).ok())
        .unwrap_or_default()
}

fn save_registry(items: &[serde_json::Value]) {
    if let Ok(t) = serde_json::to_string_pretty(items) {
        let _ = std::fs::write(registry_path(), t);
    }
}

fn guess_quant(name: &str) -> String {
    let up = name.to_ascii_uppercase();
    for q in [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1",
        "IQ4_XS", "IQ4_NL", "BF16", "F16", "F32",
    ] {
        if up.contains(q) {
            return q.to_string();
        }
    }
    "Q4_K_M".to_string()
}

fn is_model_ext(path: &std::path::Path) -> bool {
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("gguf") | Some("aoryu")
    )
}

fn local_variant(path: &std::path::Path, name: &str, loaded: bool) -> serde_json::Value {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let info = if ext == "gguf" {
        aoryu_runtime::gguf::parse_gguf_header(path).ok()
    } else {
        None
    };
    let architecture = info
        .as_ref()
        .and_then(|g| g.architecture.clone())
        .unwrap_or_else(|| {
            if ext == "aoryu" {
                "aoryu".into()
            } else {
                "gguf".into()
            }
        });
    let context = info
        .as_ref()
        .and_then(|g| g.context_length)
        .unwrap_or(8192)
        .max(1024);
    let layers = info.as_ref().and_then(|g| g.block_count).unwrap_or(0);
    let meta = std::fs::metadata(path).ok();
    let bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model");
    let quant = guess_quant(stem);
    let id = path.display().to_string();
    json!({
        "id": id,
        "name": name,
        "family": "local",
        "quant": quant,
        "label": name,
        "params": "",
        "blurb": "",
        "role": "best-fit",
        "ramClass": {"minGb": 0, "maxGb": 0, "label": ""},
        "diskGb": (bytes as f64) / 1_073_741_824.0,
        "downloadGb": 0,
        "contextMax": context,
        "layerCount": layers,
        "experts": 0,
        "hasDraft": false,
        "kvModes": [],
        "tags": ["local"],
        "state": if loaded { "loaded" } else { "installed" },
        "local": {
            "path": id,
            "files": [{"path": id, "bytes": bytes, "mtimeMs": mtime, "ctimeMs": mtime}],
            "architecture": architecture,
            "contextLength": context,
            "hasChatTemplate": ext == "gguf",
            "shards": 1,
            "metadataSignature": format!("{}:{}", bytes, mtime)
        }
    })
}

pub fn build_library(state: &DaemonState) -> serde_json::Value {
    let active = state.active_model_path();
    let loaded_id = if state.loaded.load(std::sync::atomic::Ordering::SeqCst)
        && !active.is_empty()
        && std::path::Path::new(&active).exists()
    {
        Some(active.clone())
    } else {
        None
    };
    let mut variants: Vec<serde_json::Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut add = |path: &std::path::Path,
                   name: &str,
                   variants: &mut Vec<serde_json::Value>,
                   seen: &mut Vec<String>| {
        if !path.is_file() || !is_model_ext(path) {
            return;
        }
        let id = path.display().to_string();
        if seen.contains(&id) {
            return;
        }
        seen.push(id.clone());
        let nm = if name.trim().is_empty() {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-model")
        } else {
            name.trim()
        };
        variants.push(local_variant(
            path,
            nm,
            loaded_id.as_deref() == Some(id.as_str()),
        ));
    };
    for item in read_registry() {
        let p = item.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let n = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let nm = if n.is_empty() {
            item.get("id").and_then(|v| v.as_str()).unwrap_or(p)
        } else {
            n
        };
        add(std::path::Path::new(p), nm, &mut variants, &mut seen);
    }
    if let Some(active_path) = loaded_id.clone() {
        add(
            std::path::Path::new(&active_path),
            "",
            &mut variants,
            &mut seen,
        );
    }
    let dir = models_dir_path();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            if name.to_ascii_lowercase().contains("mmproj") {
                continue;
            }
            add(&p, "", &mut variants, &mut seen);
        }
    }
    let current = loaded_id.clone().or_else(|| {
        if active.is_empty() {
            None
        } else {
            Some(active.clone())
        }
    });
    json!({
        "models": [],
        "default": active,
        "mode": "real",
        "current": current,
        "loaded": loaded_id,
        "variants": variants,
        "downloads": {"active": 0, "queued": 0, "totalGbToday": 0},
        "disk": {"modelsDir": dir.display().to_string(), "usedGb": 0, "freeGb": 0}
    })
}

pub async fn api_local_models_browse(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let requested = q
        .get("directory")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let dir = match requested {
        Some(d) => {
            let p = std::path::PathBuf::from(&d);
            if !p.exists() {
                return err(400, &format!("Pasta nao encontrada: {d}"));
            }
            if p.is_file() {
                return err(
                    400,
                    "Esse caminho e um arquivo. Informe o caminho do arquivo ou de uma pasta.",
                );
            }
            p
        }
        None => models_dir_path(),
    };
    let parent = dir
        .parent()
        .filter(|p| p.exists())
        .map(|p| p.display().to_string());
    let mut entries: Vec<serde_json::Value> = Vec::new();
    let mut total = 0usize;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                total += 1;
                if entries.len() < 1000 {
                    entries.push(
                        json!({"name": name, "path": p.display().to_string(), "kind": "folder"}),
                    );
                }
            } else if is_model_ext(&p) && !name.to_ascii_lowercase().contains("mmproj") {
                total += 1;
                if entries.len() < 1000 {
                    let bytes = e.metadata().map(|m| m.len()).unwrap_or(0);
                    entries.push(json!({"name": name, "path": p.display().to_string(), "kind": "model", "bytes": bytes}));
                }
            }
        }
    }
    entries.sort_by(|a, b| {
        let ak = a.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        let bk = b.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        let af = ak == "folder";
        let bf = bk == "folder";
        bf.cmp(&af).then(
            a.get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase()
                .cmp(
                    &b.get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_lowercase(),
                ),
        )
    });
    let mut shortcuts =
        vec![json!({"name": "Models", "path": models_dir_path().display().to_string()})];
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()
        .map(std::path::PathBuf::from);
    if let Some(h) = home {
        if h.exists() {
            shortcuts.push(json!({"name": "Home", "path": h.display().to_string()}));
        }
        let dl = h.join("Downloads");
        if dl.exists() {
            shortcuts.push(json!({"name": "Downloads", "path": dl.display().to_string()}));
        }
    }
    let active = state.active_model_path();
    if let Some(ap) = std::path::Path::new(&active).parent() {
        if ap.exists()
            && !shortcuts
                .iter()
                .any(|s| s.get("path").and_then(|v| v.as_str()) == Some(&ap.display().to_string()))
        {
            shortcuts.push(json!({"name": "Active model", "path": ap.display().to_string()}));
        }
    }
    ok(
        json!({"directory": dir.display().to_string(), "parent": parent, "entries": entries, "shortcuts": shortcuts, "truncated": total > entries.len()}),
    )
}

pub async fn api_local_models_inspect(
    state: State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let path = body
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .to_string();
    if path.is_empty() {
        return err(400, "Informe o caminho do arquivo do modelo.");
    }
    let p = std::path::PathBuf::from(&path);
    if !p.exists() {
        return err(404, &format!("Arquivo nao encontrado: {path}"));
    }
    if p.is_dir() {
        return err(400, "Escolha um arquivo de modelo, nao uma pasta.");
    }
    if !is_model_ext(&p) {
        return err(
            400,
            "Escolha um arquivo de modelo de texto completo (.aoryu ou .gguf).",
        );
    }
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.contains("mmproj") {
        return err(400, "mmproj e um projetor de imagem, nao um modelo de texto. Escolha um arquivo .gguf ou .aoryu do modelo.");
    }
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model");
    let variant = local_variant(&p, stem, false);
    ok(json!({"variant": variant, "files": [p.display().to_string()], "warnings": []}))
}

pub async fn api_local_models_add(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let path = body
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .to_string();
    if path.is_empty() {
        return err(400, "Informe o caminho do arquivo do modelo.");
    }
    let p = std::path::PathBuf::from(&path);
    if !p.is_file() {
        return err(400, &format!("Arquivo nao encontrado: {path}"));
    }
    if !is_model_ext(&p) {
        return err(
            400,
            "Escolha um arquivo de modelo de texto completo (.aoryu ou .gguf).",
        );
    }
    let name_in = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let name = if name_in.is_empty() {
        p.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string()
    } else {
        name_in
    };
    let id = path.clone();
    let mut items = read_registry();
    items.retain(|it| it.get("id").and_then(|v| v.as_str()) != Some(id.as_str()));
    items.push(json!({"id": id, "name": name, "path": path}));
    save_registry(&items);
    ok(json!({"library": build_library(&state), "variantId": id}))
}

pub async fn api_model_load(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let path = id.trim().to_string();
    let p = std::path::PathBuf::from(&path);
    if !p.is_file() {
        return err(404, &format!("Modelo nao encontrado: {path}"));
    }
    if !is_model_ext(&p) {
        return err(
            400,
            "Escolha um arquivo de modelo de texto completo (.aoryu ou .gguf).",
        );
    }
    if let Ok(mut g) = state.active_model.lock() {
        *g = Some(path.clone());
    }
    state
        .loaded
        .store(true, std::sync::atomic::Ordering::SeqCst);
    if let Ok(mut cfg) = aoryu_core::AoryuConfig::load_or_default() {
        cfg.models.default_model = path;
        let _ = cfg.save();
    }
    ok(build_library(&state))
}

pub async fn api_models_unload(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    if let Ok(mut g) = state.active_model.lock() {
        *g = None;
    }
    state
        .loaded
        .store(false, std::sync::atomic::Ordering::SeqCst);
    ok(build_library(&state))
}

pub async fn api_model_remove(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut items = read_registry();
    items.retain(|it| {
        it.get("id").and_then(|v| v.as_str()) != Some(id.as_str())
            && it.get("path").and_then(|v| v.as_str()) != Some(id.as_str())
    });
    save_registry(&items);
    if let Ok(mut g) = state.active_model.lock() {
        if g.as_deref() == Some(id.as_str()) {
            *g = None;
        }
    }
    ok(build_library(&state))
}

fn engine_json(state: &DaemonState) -> serde_json::Value {
    json!({
        "variantId": state.active_model_path(),
        "beginner": {"priority": "balanced", "contextLength": "recommended", "readImages": false, "gpuIdle": "never"},
        "expert": [],
        "predicted": {"responseSpeed": "", "memory": "", "restartNeeded": false, "notes": []},
        "dirty": false,
        "engine": {
            "status": "ready",
            "error": null,
            "port": state.config.daemon.port,
            "running": true,
            "uptimeSec": 0,
            "version": env!("CARGO_PKG_VERSION"),
            "backend": "aoryu"
        }
    })
}

pub async fn api_models(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(build_library(&state))
}

pub async fn api_setup(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let data = aoryu_core::data_dir();
    Json(json!({
        "flowVersion": 1,
        "dismissed": true,
        "complete": true,
        "step": 99,
        "history": [],
        "app": {
            "version": env!("CARGO_PKG_VERSION"),
            "modelsDir": data.join("models").to_string_lossy(),
            "dataDir": data.to_string_lossy()
        }
    }))
    .into_response()
}

pub async fn api_engine(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(engine_json(&state))
}

pub async fn api_engine_patch(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    if let Some(v) = body.get("variantId").and_then(|v| v.as_str()) {
        let p = std::path::PathBuf::from(v);
        if p.is_file() && is_model_ext(&p) {
            if let Ok(mut g) = state.active_model.lock() {
                *g = Some(v.to_string());
            }
            state
                .loaded
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    ok(engine_json(&state))
}

pub async fn api_engine_restart(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(engine_json(&state))
}

pub async fn api_engine_reset(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(engine_json(&state))
}

pub async fn api_engine_export(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(json!({"filename": "aoryu-engine.json", "config": engine_json(&state)}))
}

pub async fn api_workspaces(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let path = std::env::current_dir().unwrap_or_else(|_| aoryu_core::data_dir());
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string();
    Json(json!({
        "workspaces": [{"id": "default", "name": name, "path": path.to_string_lossy()}]
    }))
    .into_response()
}

pub async fn api_native_models(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"models": [], "default": state.config.models.default_model})).into_response()
}

pub async fn api_native_auto_load(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"enabled": true})).into_response()
}
pub async fn api_native_model_port(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"port": state.config.daemon.port})).into_response()
}
pub async fn api_native_prompt_cache_spread(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"enabled": false})).into_response()
}
pub async fn api_native_download_source(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"source":"huggingface","sources":["huggingface"]})).into_response()
}
pub async fn api_native_ram_reserve(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"gib": null})).into_response()
}
pub async fn api_serving(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let port = state.config.daemon.port;
    Json(json!({
        "enabled": false,
        "models": [],
        "revision": 1,
        "running": true,
        "baseUrl": format!("http://127.0.0.1:{}", port),
        "localUrl": format!("http://127.0.0.1:{}", port),
        "port": port,
        "endpoints": {
            "openai": "/v1/chat/completions",
            "anthropic": "/v1/messages",
            "models": "/v1/models"
        },
        "access": {"otherDevices": false, "apiKeySet": false, "apiKeyHint": null, "allowOrigin": ""},
        "stats": {"running": 0, "waiting": 0, "completed": 0, "failed": 0, "tokensOut": 0},
        "requests": [],
        "pauseServing": false
    })).into_response()
}
pub async fn api_model_providers(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let providers: Vec<_> = state
        .config
        .providers
        .instances
        .iter()
        .map(|i| json!({"id": i.provider, "name": i.provider, "enabled": i.enabled}))
        .collect();
    // A UI Aoryu espera `connections` (e `catalog`), nao `providers`.
    let connections: Vec<_> = state
        .config
        .providers
        .instances
        .iter()
        .map(|i| {
            json!({
                "id": i.provider,
                "kind": "provider",
                "provider": i.provider,
                "name": i.provider,
                "baseUrl": "",
                "protocol": "openai-chat",
                "apiKeySet": false,
                "models": []
            })
        })
        .collect();
    Json(json!({"providers": providers, "catalog": [], "connections": connections})).into_response()
}
pub async fn api_helper_limit(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"helperLimitMin": null})).into_response()
}
pub async fn api_native_engine(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"engine":"aoryu","version": env!("CARGO_PKG_VERSION")})).into_response()
}

pub async fn api_hardware(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let sys = aoryu_core::sysinfo::collect();
    Json(json!({"hardware": sys, "ok": true})).into_response()
}

pub async fn api_image_models(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"mode":"real","family":"","sourceUrl":"","revision":"","selected":"off","applied":"off","generationAvailable":false,"variants":[]})).into_response()
}

pub async fn api_runtime(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"models": [], "status":"ready"})).into_response()
}

pub async fn api_skills(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!([])).into_response()
}

pub async fn api_chat_attach(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(_body): Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"ok": true, "attached": false, "message":"chat attach não implementado nesta API; use /chat ou /v1/chat/completions"})).into_response()
}
pub async fn api_chat_attachments(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(_body): Json<serde_json::Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"ok": true, "id": null})).into_response()
}
