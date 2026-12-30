//! Rotas /api/* da UI web AORYU (app React em web/).
//!
//! Centraliza o contrato com a UI: chat em streaming NDJSON, persistencia de
//! chats/workspaces/tasks, setup, skills, serving, runtime, monitor e
//! hardware. Rotas antigas (modelos locais, engine, providers) continuam em
//! `web_api.rs` e sao registradas aqui no mesmo router.

use crate::{check_auth, unauthorized, DaemonState};
use axum::{
    body::Bytes,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
    Json, Router,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn ok(v: Value) -> Response {
    Json(v).into_response()
}
fn err(code: u16, msg: &str) -> Response {
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(json!({ "error": msg }))).into_response()
}
fn ok_empty() -> Response {
    ok(json!({ "ok": true }))
}

pub fn api_router() -> Router<Arc<DaemonState>> {
    Router::new()
        // --- shell / eventos / monitor ---
        .route("/api/control/status", get(web_api::api_control_status))
        .route("/api/shell/title", post(web_api::api_shell_title))
        .route("/api/shell/prefs", post(web_api::api_shell_prefs))
        .route("/api/shell", get(web_api::api_shell))
        .route("/api/events", get(api_events))
        .route("/ws", get(api_ws))
        .route("/api/ws", get(api_ws))
        .route("/mcp", post(api_mcp))
        .route("/api/mcp", post(api_mcp))
        .route("/api/locale", get(web_api::api_locale))
        .route("/api/app/mode", get(web_api::api_app_mode))
        .route("/api/monitor", get(api_monitor))
        .route("/api/hardware", get(api_hardware))
        // --- setup ---
        .route("/api/setup", get(api_setup))
        .route("/api/fonts", get(api_fonts))
        .route("/api/setup/step", post(api_setup_step))
        .route("/api/setup/complete", post(api_setup_complete))
        // --- chats ---
        .route("/api/chats", get(api_chats).post(api_chats_create))
        .route("/api/chats/import", post(api_chats_import))
        .route(
            "/api/chats/{id}",
            get(api_chat_get).put(api_chat_put).delete(api_chat_delete),
        )
        .route("/api/chat/stream", post(api_chat_stream))
        .route("/api/chat/attach", post(api_chat_attach))
        .route("/api/chat/active", get(api_chat_active))
        .route("/api/chat/stop", post(api_chat_stop))
        .route("/api/chat/title", post(api_chat_title))
        .route("/api/chat/steer", post(api_ok))
        .route("/api/chat/mode", post(api_ok))
        .route("/api/chat/answer", post(api_ok))
        .route("/api/chat/approval", post(api_ok))
        .route("/api/chat/attachments", post(api_ok))
        .route(
            "/api/chat/folder",
            get(api_chat_folder_get).post(api_chat_folder_post),
        )
        .route("/api/chat/helpers", get(api_helpers_get).post(api_ok))
        .route("/api/chat/helper/stop", post(api_ok))
        .route(
            "/api/chat/queue",
            get(api_chat_queue_get).post(api_chat_queue_post),
        )
        .route("/api/chat/queue/cancel", post(api_chat_queue_get))
        .route("/api/chat/oversize", post(api_ok))
        .route("/api/chat/pause-for-update", post(api_ok))
        .route("/api/chat/resume-after-update", post(api_ok))
        .route("/api/agent/chat/forget", post(api_ok))
        // --- agente / runs ---
        .route("/api/agent/status", get(web_api::api_agent_status))
        .route("/api/agent/pending", get(api_agent_pending))
        .route(
            "/api/agent/compaction",
            get(web_api::api_agent_compaction).put(web_api::api_agent_compaction_put),
        )
        .route(
            "/api/agent/tools",
            get(web_api::api_agent_tools).put(web_api::api_agent_tools),
        )
        .route(
            "/api/agent/tools/custom",
            get(api_agent_tools_custom).post(api_agent_tools_custom),
        )
        .route(
            "/api/agent/tools/custom/{id}",
            delete(api_agent_tools_custom_delete),
        )
        .route("/api/agent/runs", get(web_api::api_agent_runs))
        .route("/api/agent/helper-limit", get(web_api::api_helper_limit))
        // --- plano / goal / regras ---
        .route("/api/plan", get(api_plan_get))
        .route("/api/plan/edit", post(api_plan_action))
        .route("/api/plan/reject", post(api_plan_action))
        .route("/api/plan/approve", post(api_plan_action))
        .route("/api/plan/start-goal", post(api_plan_action))
        .route("/api/goal", get(api_goal_get))
        .route("/api/goal/{action}", post(api_goal_action))
        .route("/api/rules", get(api_rules_get).put(api_rules_put))
        // --- workspaces / arquivos ---
        .route(
            "/api/workspaces",
            get(api_workspaces).post(api_workspaces_create),
        )
        .route(
            "/api/workspaces/{id}",
            axum::routing::patch(api_workspaces_patch).delete(api_workspaces_delete),
        )
        .route("/api/workspace", get(api_workspace_files))
        .route("/api/files/open", post(api_ok))
        .route("/api/artifacts/open", post(api_ok))
        // --- modelos / providers / motores ---
        .route("/api/models", get(web_api::api_models))
        .route("/api/models/unload", post(web_api::api_models_unload))
        .route("/api/models/{id}/load", post(web_api::api_model_load))
        .route("/api/models/{id}/install", post(api_model_install))
        .route("/api/models/{id}/cancel", post(api_model_cancel))
        .route("/api/models/{id}", delete(web_api::api_model_remove))
        .route(
            "/api/local-models/browse",
            get(web_api::api_local_models_browse),
        )
        .route(
            "/api/local-models/inspect",
            post(web_api::api_local_models_inspect),
        )
        .route("/api/local-models", post(web_api::api_local_models_add))
        .route(
            "/api/model-providers",
            get(api_model_providers).post(api_model_providers_save),
        )
        .route(
            "/api/model-providers/{id}",
            delete(api_model_providers_delete),
        )
        .route(
            "/api/image-models",
            get(api_image_models).patch(api_image_models_patch),
        )
        .route("/api/image-models/apply", post(api_image_models_same))
        .route(
            "/api/image-models/{id}/install",
            post(api_image_models_same),
        )
        .route("/api/image-models/{id}/cancel", post(api_image_models_same))
        .route(
            "/api/engine",
            get(web_api::api_engine).patch(web_api::api_engine_patch),
        )
        .route("/api/engine/first-run", get(web_api::api_engine_first_run))
        .route("/api/engine/job", get(web_api::api_engine_job))
        .route("/api/engine/restart", post(web_api::api_engine_restart))
        .route("/api/engine/reset", post(web_api::api_engine_reset))
        .route("/api/engine/export", get(web_api::api_engine_export))
        .route("/api/engine/validate", post(web_api::api_engine_validate))
        .route("/api/engines", get(api_engines))
        .route("/api/engines/{id}", post(api_ok))
        // --- runtime ---
        .route("/api/runtime", get(api_runtime))
        .route("/api/runtime/load", post(api_runtime_load))
        .route(
            "/api/runtime/plan",
            get(api_runtime_plan).post(api_runtime_plan_post),
        )
        .route("/api/runtime/{id}/{action}", post(api_runtime_action))
        // --- native (motor nativo do Aoryu nao existe no AORYU) ---
        .route("/api/native", get(web_api::api_native))
        .route("/api/native/models", get(web_api::api_native_models))
        .route("/api/native/auto-load", get(web_api::api_native_auto_load))
        .route("/api/native/downloads", get(web_api::api_native_downloads))
        .route("/api/native/downloads/clear", post(api_native_empty))
        .route(
            "/api/native/model-port",
            get(web_api::api_native_model_port),
        )
        .route(
            "/api/native/prompt-cache-spread",
            get(web_api::api_native_prompt_cache_spread),
        )
        .route(
            "/api/native/download-source",
            get(web_api::api_native_download_source),
        )
        .route(
            "/api/native/ram-reserve",
            get(web_api::api_native_ram_reserve),
        )
        .route("/api/native/engine", get(web_api::api_native_engine))
        .route("/api/native/plan", get(api_native_unavailable))
        .route("/api/native/operations", post(api_native_unavailable))
        .route("/api/native/benchmark", post(api_native_unavailable))
        .route("/api/native/tune/status", get(api_native_empty))
        .route("/api/native/tune/effective", get(api_native_empty))
        .route("/api/native/tune/off", post(api_native_empty))
        .route("/api/native/tune/undo", post(api_native_empty))
        .route(
            "/api/native/tune/presets/{id}/{action}",
            post(api_native_empty),
        )
        .route("/api/native/reset-plan", post(api_native_empty))
        .route("/api/native/logs/save", post(api_native_empty))
        .route(
            "/api/native/files/verify",
            get(api_native_empty).post(api_native_empty),
        )
        .route("/api/native/files/verify/{id}", post(api_native_empty))
        .route(
            "/api/native/files/scan",
            get(api_native_empty).post(api_native_empty),
        )
        .route("/api/native/models-folder/plan", post(api_native_empty))
        .route("/api/native/models-folder/start", post(api_native_empty))
        .route("/api/native/models-folder/resume", post(api_native_empty))
        .route("/api/native/models-folder/leave", post(api_native_empty))
        .route("/api/native/local/preview", post(api_native_unavailable))
        .route("/api/native/{id}", get(api_native_unavailable))
        // --- serving ---
        .route("/api/serving", get(api_serving).patch(api_serving_patch))
        .route("/api/serving/share", post(api_serving_same))
        .route("/api/serving/tunnel", post(api_serving_same))
        .route("/api/serving/requests/{id}/cancel", post(api_serving_same))
        // --- tasks ---
        .route("/api/tasks", get(api_tasks).post(api_tasks_create))
        .route(
            "/api/tasks/{id}",
            get(api_task_get)
                .patch(api_task_patch)
                .delete(api_task_delete),
        )
        .route("/api/tasks/{id}/run", post(api_task_run))
        .route("/api/tasks/{id}/stop", post(api_task_stop))
        .route(
            "/api/autonomous/tasks",
            get(api_autonomous_tasks).post(api_autonomous_task_create),
        )
        .route("/api/autonomous/tasks/{id}", get(api_autonomous_task_get))
        .route(
            "/api/autonomous/tasks/{id}/pause",
            post(api_autonomous_task_pause),
        )
        .route(
            "/api/autonomous/tasks/{id}/cancel",
            post(api_autonomous_task_cancel),
        )
        .route(
            "/api/autonomous/tasks/{id}/verify",
            post(api_autonomous_task_verify),
        )
        .route(
            "/api/autonomous/tasks/{id}/resume",
            post(api_autonomous_task_resume),
        )
        .route(
            "/api/autonomous/tasks/{id}/run",
            post(api_autonomous_task_resume),
        )
        .route(
            "/api/autonomous/tasks/{id}/events",
            get(api_autonomous_task_events),
        )
        // --- skills ---
        .route("/api/skills", get(api_skills).post(api_skills_create))
        .route(
            "/api/skills/{id}",
            axum::routing::patch(api_skills_patch).delete(api_skills_delete),
        )
        // --- timeskip / visual browser (sem engine dedicado; respondem vazio) ---
        .route("/api/timeskip/start", post(api_native_unavailable))
        .route("/api/timeskip/status", get(api_native_empty))
        .route("/api/timeskip/files", get(api_native_empty))
        .route("/api/timeskip/stop", post(api_native_empty))
        .route("/api/timeskip/apply", post(api_native_empty))
        .route("/api/visual-browser/viewport", post(api_native_empty))
        .route("/api/visual-browser/state", get(api_native_empty))
        .route("/api/visual-browser/close", post(api_native_empty))
        .route("/api/storage/models-directory", post(api_native_empty))
}

use crate::web_api;

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}
fn data_file(name: &str) -> PathBuf {
    let d = aoryu_core::data_dir();
    let _ = std::fs::create_dir_all(&d);
    d.join(name)
}
fn read_json_file(path: &PathBuf) -> Value {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .unwrap_or(Value::Null)
}
fn write_json_file(path: &PathBuf, v: &Value) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(t) = serde_json::to_string_pretty(v) {
        let _ = std::fs::write(path, t);
    }
}
fn new_id(prefix: &str) -> String {
    format!(
        "{}-{}",
        prefix,
        &uuid::Uuid::new_v4().simple().to_string()[..10]
    )
}

// ---------------------------------------------------------------------------
// Hardware / monitor / runtime
// ---------------------------------------------------------------------------

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn hardware_json() -> Value {
    // Coleta do sistema custa ~2s no Windows (consulta GPU); cache curto de 2s.
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(std::time::Instant, Value)>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(g) = cache.lock() {
        if let Some((at, v)) = g.as_ref() {
            if at.elapsed() < std::time::Duration::from_secs(2) {
                return v.clone();
            }
        }
    }
    let value = hardware_json_uncached();
    if let Ok(mut g) = cache.lock() {
        *g = Some((std::time::Instant::now(), value.clone()));
    }
    value
}

fn hardware_json_uncached() -> Value {
    let sys = aoryu_core::sysinfo::collect();
    let ram_total = sys.ram_total_mb as f64 / 1024.0;
    let ram_used = sys.ram_used_mb.unwrap_or(0) as f64 / 1024.0;
    let free = (ram_total - ram_used).max(0.0);
    let vram = sys.vram_total_mb.unwrap_or(0) as f64 / 1024.0;
    let gpu_name = sys.gpu_name.clone().unwrap_or_default();
    let low = gpu_name.to_ascii_lowercase();
    let vendor = if low.contains("nvidia") || low.contains("rtx") || low.contains("gtx") {
        "nvidia"
    } else if low.contains("amd") || low.contains("radeon") {
        "amd"
    } else if low.contains("intel") {
        "intel"
    } else {
        "unknown"
    };
    let backend = match vendor {
        "nvidia" => "cuda",
        "amd" => "rocm",
        "intel" => "vulkan",
        _ => "cpu",
    };
    let gpus: Vec<Value> = if gpu_name.is_empty() {
        vec![]
    } else {
        vec![json!({
            "id": format!("{}:0", vendor),
            "index": 0,
            "vendor": vendor,
            "name": gpu_name,
            "vramGb": round1(vram),
            "freeVramGb": Value::Null,
            "unified": false,
            "backend": backend
        })]
    };
    let pressure = if ram_total > 0.0 && ram_used / ram_total > 0.9 {
        "high"
    } else if ram_total > 0.0 && ram_used / ram_total > 0.75 {
        "medium"
    } else {
        "low"
    };
    let models_dir = aoryu_core::data_dir().join("models").display().to_string();
    let checks = json!([
        {"id": "gpu", "label": "Graphics card", "state": if gpu_name.is_empty() { "warn" } else { "pass" }, "detail": if gpu_name.is_empty() { "Nenhuma GPU detectada" } else { "GPU detectada" }, "value": if gpu_name.is_empty() { Value::Null } else { json!(format!("{} GB", round1(vram))) }},
        {"id": "memory", "label": "Memory", "state": if ram_total >= 4.0 { "pass" } else { "warn" }, "detail": format!("{} GB livres de {} GB", round1(free), round1(ram_total)), "value": json!(format!("{} GB", round1(ram_total)))},
        {"id": "cpu", "label": "Processor", "state": "pass", "detail": format!("{} nucleos", sys.cpu_cores), "value": json!(format!("{} nucleos", sys.cpu_cores))},
        {"id": "storage", "label": "Storage", "state": "pass", "detail": models_dir, "value": Value::Null}
    ]);
    json!({
        "probedAt": now_rfc3339(),
        "host": {"name": sys.hostname, "platform": std::env::consts::OS, "release": "", "arch": sys.arch, "app": "AORYU"},
        "cpu": {"model": sys.cpu_name, "cores": sys.cpu_cores, "threads": sys.cpu_cores, "arch": sys.arch, "ghz": 0},
        "memory": {"totalGb": round1(ram_total), "freeGb": round1(free), "usedGb": round1(ram_used), "pressure": pressure},
        "disk": {"path": models_dir, "totalGb": 0, "freeGb": 0, "modelsDir": models_dir},
        "gpus": gpus,
        "accelerator": {"backend": backend, "label": if gpu_name.is_empty() { "CPU".to_string() } else { gpu_name.clone() }, "usableVramGb": round1(vram), "unified": false},
        "checks": checks,
        "verdict": {"ok": true, "headline": "Pronto para rodar", "detail": if gpu_name.is_empty() { "Uso em CPU".to_string() } else { format!("GPU {} detectada", gpu_name) }},
        "recommendedVariantId": ""
    })
}

pub async fn api_hardware(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(hardware_json())
}

pub async fn api_monitor(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(monitor_json(&state).await)
}

pub async fn monitor_json(state: &DaemonState) -> Value {
    let hw = hardware_json();
    let ram_total = hw["memory"]["totalGb"].as_f64().unwrap_or(0.0);
    let ram_used = hw["memory"]["usedGb"].as_f64().unwrap_or(0.0);
    let vram_total = hw["accelerator"]["usableVramGb"].as_f64().unwrap_or(0.0);
    let active = state.active_chats.load(std::sync::atomic::Ordering::SeqCst);
    let tok_s = *state.last_tok_s.lock().await;
    let reqs: Vec<Value> =
        {
            let ring = state.requests.lock().await;
            ring.iter().rev().take(50).map(|r| json!({
            "id": r.id,
            "at": r.time,
            "client": "local",
            "endpoint": r.endpoint,
            "state": if r.status >= 400 || r.state == "error" { "error" } else { "done" },
            "tokensIn": r.prompt_tokens,
            "tokensOut": r.completion_tokens,
            "durationMs": r.duration_ms,
            "model": r.model.clone().unwrap_or_default(),
            "error": r.error
        })).collect()
        };
    let (tokens_in, tokens_out, nreq) = {
        let ring = state.requests.lock().await;
        let ti: u64 = ring.iter().filter_map(|r| r.prompt_tokens).sum();
        let to: u64 = ring.iter().filter_map(|r| r.completion_tokens).sum();
        (ti, to, ring.len())
    };
    let gpus_read: Vec<Value> = hw["gpus"]
        .as_array()
        .map(|a| {
            a.iter().map(|g| json!({
        "id": g["id"], "temperatureC": null, "utilizationPct": null, "memoryUsedGb": null,
        "memoryTotalGb": g["vramGb"], "source": "unavailable", "sampledAt": now_rfc3339(),
        "powerW": null, "powerLimitW": null, "pcieGen": null, "pcieGenMax": null,
        "pcieWidth": null, "pcieRxMbs": null, "fanPct": null, "clockMhz": null
    })).collect()
        })
        .unwrap_or_default();
    let loaded = state.active_model_path();
    let loaded_variant =
        if state.loaded.load(std::sync::atomic::Ordering::SeqCst) && !loaded.is_empty() {
            Some(loaded.clone())
        } else {
            None
        };
    json!({
        "telemetry": {},
        "phase": if active > 0 { "generating" } else { "idle" },
        "phaseLabel": if active > 0 { "Gerando" } else { "Ocioso" },
        "variantId": loaded_variant,
        "prompt": {"done": 0, "total": 0, "pct": 0},
        "outputTps": tok_s.unwrap_or(0.0),
        "promptTps": 0.0,
        "queue": {"running": active, "waiting": 0},
        "context": {"usedTokens": 0, "maxTokens": 0, "pct": 0},
        "expertCache": {"used": 0, "total": 0},
        "hardware": {
            "gpus": gpus_read,
            "cpus": [],
            "cpuLoad": null,
            "powerW": null,
            "powerLimitW": null,
            "pcieRxMbs": null,
            "cpuTempC": null,
            "ssdTempC": null,
            "energyWh": null,
            "diskReadGbs": null,
            "diskWriteMbs": null,
            "gpuLoad": null,
            "vramUsedGb": null,
            "vramTotalGb": round1(vram_total),
            "ramUsedGb": round1(ram_used),
            "ramTotalGb": round1(ram_total),
            "gpuTempC": null,
            "tempLimitC": 90
        },
        "history": [],
        "requests": reqs,
        "totals": {
            "promptMs": 0, "decodeMs": 0, "usageRequests": nreq, "latencyRequests": nreq,
            "tokensIn": tokens_in, "tokensOut": tokens_out, "requests": nreq,
            "avgTps": tok_s.unwrap_or(0.0),
            "since": chrono::DateTime::from_timestamp(state.started_at_epoch as i64, 0).map(|d| d.to_rfc3339()).unwrap_or_else(now_rfc3339),
            "ttftMs": 0, "cachedTokens": 0, "uncachedTokens": tokens_in
        }
    })
}

pub async fn api_runtime(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(runtime_json(&state).await)
}

pub async fn runtime_json(state: &DaemonState) -> Value {
    let lib = web_api::build_library(state);
    let loaded = lib
        .get("loaded")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let tok_s = state.last_tok_s.lock().await.unwrap_or(0.0);
    let active = state.active_chats.load(std::sync::atomic::Ordering::SeqCst);
    let sys = aoryu_core::sysinfo::collect();
    let ram_total = round1(sys.ram_total_mb as f64 / 1024.0);
    let mut instances = Vec::new();
    if let Some(id) = &loaded {
        let variant = lib
            .get("variants")
            .and_then(|v| v.as_array())
            .and_then(|a| {
                a.iter()
                    .find(|v| v.get("id").and_then(|x| x.as_str()) == Some(id.as_str()))
            })
            .cloned();
        let name = variant
            .as_ref()
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("local")
            .to_string();
        let quant = variant
            .as_ref()
            .and_then(|v| v.get("quant"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let ctx = variant
            .as_ref()
            .and_then(|v| v.get("contextMax"))
            .and_then(|v| v.as_u64())
            .unwrap_or(8192);
        instances.push(json!({
            "id": id,
            "apiModelId": id,
            "variantId": id,
            "family": "local",
            "name": name,
            "quant": quant,
            "gpuIds": [],
            "loadedAt": now_rfc3339(),
            "status": "ready",
            "phase": if active > 0 { "generating" } else { "idle" },
            "active": active,
            "queued": 0,
            "prompt": {"done": 0, "total": 0, "pct": 0},
            "outputTps": tok_s,
            "promptTps": 0.0,
            "context": {"usedTokens": 0, "maxTokens": ctx, "pct": 0},
            "memory": {"context": ctx, "ramGb": 0, "gpuGb": 0, "spillGb": 0, "reserveGb": 0, "totalGb": 0, "devices": []}
        }));
    }
    json!({
        "revision": 1,
        "mode": "real",
        "capabilities": {"multipleModels": false, "deviceAssignment": false},
        "defaultId": loaded,
        "instances": instances,
        "memory": {"ramGb": ram_total, "budgetGb": ram_total, "reserveGb": 0, "totalGb": ram_total, "fits": true, "devices": []}
    })
}

pub async fn api_runtime_load(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let id = body
        .get("variantId")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if !id.is_empty() {
        let p = std::path::PathBuf::from(&id);
        if p.is_file() {
            if let Ok(mut g) = state.active_model.lock() {
                *g = Some(id.clone());
            }
            state
                .loaded
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    ok(json!({"state": runtime_json(&state).await, "instance": {"id": id}}))
}
pub async fn api_runtime_action(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path((id, action)): Path<(String, String)>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match action.as_str() {
        "unload" | "stop" => {
            if let Ok(mut g) = state.active_model.lock() {
                if g.as_deref() == Some(id.as_str()) {
                    *g = None;
                }
            }
            state
                .loaded
                .store(false, std::sync::atomic::Ordering::SeqCst);
        }
        "load" | "default" | "start" => {
            let p = std::path::PathBuf::from(&id);
            if p.is_file() {
                if let Ok(mut g) = state.active_model.lock() {
                    *g = Some(id.clone());
                }
                state
                    .loaded
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        _ => {}
    }
    ok(runtime_json(&state).await)
}
pub async fn api_runtime_plan_post(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let rt = runtime_json(&state).await;
    let budget = rt["memory"].clone();
    let variant_id = body
        .get("variantId")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let loaded = rt["defaultId"].as_str().unwrap_or("").to_string();
    let already_loaded = !variant_id.is_empty() && variant_id == loaded;
    let existing = rt["instances"]
        .as_array()
        .and_then(|a| {
            a.iter()
                .find(|i| i.get("id").and_then(|x| x.as_str()) == Some(variant_id.as_str()))
        })
        .and_then(|i| i.get("memory"))
        .cloned();
    let ctx = body
        .get("config")
        .and_then(|c| c.get("context"))
        .or_else(|| body.get("context"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let lib = web_api::build_library(&state);
    let variant = lib
        .get("variants")
        .and_then(|v| v.as_array())
        .and_then(|a| {
            a.iter()
                .find(|v| v.get("id").and_then(|x| x.as_str()) == Some(variant_id.as_str()))
        });
    let disk_gb = variant
        .and_then(|v| v.get("diskGb"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let ctx_max = variant
        .and_then(|v| v.get("contextMax"))
        .and_then(|v| v.as_u64())
        .unwrap_or(8192);
    let use_ctx = if ctx > 0 { ctx } else { ctx_max };
    let mem = existing.unwrap_or_else(|| {
        // Estimativa simples: pesos (~tamanho do arquivo) + cache KV proporcional ao contexto.
        let kv = round1(use_ctx as f64 / 1024.0 * 0.05);
        let total = round1(disk_gb + kv);
        json!({"context": use_ctx, "ramGb": total, "gpuGb": 0.0, "spillGb": 0.0, "reserveGb": 0.0, "totalGb": total, "devices": []})
    });
    let total = mem.get("totalGb").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let budget_gb = budget
        .get("budgetGb")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    ok(json!({
        "memory": mem,
        "budget": budget,
        "allowed": budget_gb <= 0.0 || total <= budget_gb,
        "alreadyLoaded": already_loaded,
        "reloads": !loaded.is_empty() && !already_loaded
    }))
}

pub async fn api_fonts(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // O navegador nao expoe fontes instaladas; a UI permite digitar o nome manualmente.
    ok(json!({"fonts": []}))
}

pub async fn api_runtime_plan(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(
        json!({"available": false, "reason": "Plano de runtime nativo nao disponivel; use /api/runtime/load"}),
    )
}

fn emit_daemon_event(state: &DaemonState, payload: serde_json::Value) {
    let _ = state.events_tx.send(payload);
}

pub fn emit_agent_event(state: &DaemonState, event_type: &str, data: serde_json::Value) {
    let mut obj = data;
    if let Some(m) = obj.as_object_mut() {
        m.entry("type".to_string())
            .or_insert(serde_json::json!(event_type));
        m.entry("ts".to_string())
            .or_insert(serde_json::json!(now_rfc3339()));
    }
    emit_daemon_event(state, obj);
}

async fn api_ws(
    ws: axum::extract::ws::WebSocketUpgrade,
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: axum::extract::ws::WebSocket, state: Arc<DaemonState>) {
    use axum::extract::ws::Message;
    let mut rx = state.events_tx.subscribe();
    // hello
    let hello = json!({"type":"hello","ts":now_rfc3339(),"service":"aoryu-daemon","version":env!("CARGO_PKG_VERSION")});
    if socket
        .send(Message::Text(hello.to_string().into()))
        .await
        .is_err()
    {
        return;
    }

    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(ev) => {
                        if socket.send(Message::Text(ev.to_string().into())).await.is_err() { break; }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            inbound = socket.recv() => {
                match inbound {
                    Some(Ok(Message::Text(txt))) => {
                        // simple ping protocol
                        if txt.trim() == "ping" { let _ = socket.send(Message::Text(json!({"type":"pong","ts":now_rfc3339()}).to_string().into())).await; }
                    }
                    Some(Ok(Message::Ping(v))) => { let _ = socket.send(Message::Pong(v)).await; }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Eventos SSE (monitor ao vivo para a UI)
// ---------------------------------------------------------------------------

async fn api_events(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures_util::stream;
    let st = state.clone();
    let s = stream::unfold(0u64, move |n| {
        let st = st.clone();
        async move {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            // A UI substitui o estado monitor inteiro pelo que chega no evento "monitor".
            let full = monitor_json(&st).await.to_string();
            Some((
                Ok::<_, std::convert::Infallible>(Event::default().event("monitor").data(full)),
                n + 1,
            ))
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

fn setup_json() -> Value {
    let path = data_file("setup.json");
    let saved = read_json_file(&path);
    let data = aoryu_core::data_dir();
    let base = json!({
        "flowVersion": 2,
        "dismissed": true,
        "complete": true,
        "step": 99,
        "completedAt": now_rfc3339(),
        "history": [],
        "choices": {},
        "app": {
            "version": env!("CARGO_PKG_VERSION"),
            "modelsDir": data.join("models").to_string_lossy(),
            "dataDir": data.to_string_lossy()
        }
    });
    if saved.is_object() {
        let mut out = base;
        for key in [
            "flowVersion",
            "dismissed",
            "complete",
            "step",
            "completedAt",
            "history",
            "choices",
        ] {
            if let Some(v) = saved.get(key) {
                out[key] = v.clone();
            }
        }
        out
    } else {
        base
    }
}

pub async fn api_setup(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(setup_json())
}
pub async fn api_setup_step(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut st = setup_json();
    for key in ["step", "choices", "dismissed", "flowVersion"] {
        if let Some(v) = body.get(key) {
            st[key] = v.clone();
        }
    }
    if let Some(step) = st.get("step").and_then(|v| v.as_i64()) {
        if let Some(hist) = st.get_mut("history").and_then(|v| v.as_array_mut()) {
            hist.push(json!({"step": step, "at": now_rfc3339()}));
        }
    }
    write_json_file(&data_file("setup.json"), &st);
    ok(st)
}
pub async fn api_setup_complete(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut st = setup_json();
    st["complete"] = json!(true);
    st["dismissed"] = json!(true);
    st["step"] = json!(99);
    st["completedAt"] = json!(now_rfc3339());
    write_json_file(&data_file("setup.json"), &st);
    ok(st)
}

// ---------------------------------------------------------------------------
// Chats (persistencia no disco, mesmo contrato da UI)
// ---------------------------------------------------------------------------

fn chats_dir() -> PathBuf {
    let d = aoryu_core::data_dir().join("chats");
    let _ = std::fs::create_dir_all(&d);
    d
}
fn safe_chat_id(id: &str) -> Option<String> {
    if id.is_empty() || id.len() > 128 {
        return None;
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return None;
    }
    if id.contains("..") {
        return None;
    }
    Some(id.to_string())
}
fn chat_file(id: &str) -> PathBuf {
    chats_dir().join(format!("{id}.json"))
}

pub async fn api_chats(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut chats: Vec<Value> = Vec::new();
    let mut damaged: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(chats_dir()) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Some(id) = p
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
            else {
                continue;
            };
            match std::fs::read_to_string(&p)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            {
                Some(v) => {
                    let sess = v.get("session").cloned().unwrap_or(Value::Null);
                    chats.push(json!({
                        "id": id,
                        "rev": v.get("rev").and_then(|r| r.as_u64()).unwrap_or(0),
                        "createdAt": sess.get("createdAt").cloned().unwrap_or(Value::Null),
                        "updatedAt": sess.get("updatedAt").cloned().unwrap_or(Value::Null)
                    }));
                }
                None => damaged.push(id),
            }
        }
    }
    chats.sort_by(|a, b| {
        let au = a.get("updatedAt").and_then(|v| v.as_str()).unwrap_or("");
        let bu = b.get("updatedAt").and_then(|v| v.as_str()).unwrap_or("");
        bu.cmp(au)
    });
    ok(json!({"chats": chats, "damaged": damaged, "newer": []}))
}

pub async fn api_chats_create(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let id = body
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| new_id("chat"));
    let now = now_rfc3339();
    let title = body
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("Novo chat");
    let session = json!({
        "id": id, "title": title, "defaultTitle": true, "createdAt": now, "updatedAt": now,
        "messages": [], "workspace": "", "tokensIn": 0, "tokensOut": 0
    });
    write_json_file(&chat_file(&id), &json!({"rev": 1, "session": session}));
    ok(json!({"chatId": id, "rev": 1, "session": session}))
}

pub async fn api_chat_get(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let Some(id) = safe_chat_id(&id) else {
        return err(400, "id de chat invalido");
    };
    let v = read_json_file(&chat_file(&id));
    if v.is_null() {
        return err(404, "chat nao encontrado");
    }
    ok(
        json!({"rev": v.get("rev").and_then(|r| r.as_u64()).unwrap_or(0), "session": v.get("session").cloned().unwrap_or(Value::Null)}),
    )
}

pub async fn api_chat_put(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let Some(id) = safe_chat_id(&id) else {
        return err(400, "id de chat invalido");
    };
    let session: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return err(400, "corpo do chat invalido (JSON esperado)"),
    };
    let existing = read_json_file(&chat_file(&id));
    let cur_rev = existing.get("rev").and_then(|r| r.as_u64()).unwrap_or(0);
    let base_rev = headers
        .get("x-aoryu-base-rev")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    if let Some(base) = base_rev {
        if cur_rev > 0 && base != cur_rev {
            return ok(json!({"rev": cur_rev, "conflict": true}));
        }
    }
    let rev = cur_rev + 1;
    write_json_file(&chat_file(&id), &json!({"rev": rev, "session": session}));
    ok(json!({"rev": rev, "conflict": false}))
}

pub async fn api_chat_delete(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let Some(id) = safe_chat_id(&id) else {
        return err(400, "id de chat invalido");
    };
    let _ = std::fs::remove_file(chat_file(&id));
    ok(json!({"deleted": true}))
}

pub async fn api_chats_import(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut imported = Vec::new();
    let mut skipped = Vec::new();
    let mut failed = Vec::new();
    if let Some(arr) = body.get("sessions").and_then(|v| v.as_array()) {
        for s in arr {
            let id = s.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let Some(id) = safe_chat_id(id) else {
                failed.push(json!({"id": id, "error": "id invalido", "code": "bad-id"}));
                continue;
            };
            let p = chat_file(&id);
            if p.is_file() {
                skipped.push(id.to_string());
                continue;
            }
            write_json_file(&p, &json!({"rev": 1, "session": s}));
            imported.push(id.to_string());
        }
    }
    ok(json!({"imported": imported, "skipped": skipped, "failed": failed}))
}

// ---------------------------------------------------------------------------
// Chat em streaming (NDJSON)
// ---------------------------------------------------------------------------

fn content_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn system_prompt() -> String {
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    format!(
        "Você é o AORYU, a IA local e assistente de código deste projeto. Responda no idioma do usuário, de forma clara e direta. Use Markdown quando ajudar. Workspace atual: {cwd}"
    )
}

fn resolve_for_ui(
    state: &DaemonState,
    model_req: Option<&str>,
) -> Result<(aoryu_core::ProviderInstance, String, String), String> {
    let cfg = state.active_cfg();
    let req = model_req
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let req = req.or_else(|| {
        let am = state.active_model_path();
        if am.trim().is_empty() {
            None
        } else {
            Some(am)
        }
    });
    let Some(r) = crate::compat::resolve_compat(&cfg, req.as_deref()) else {
        return Err("Nenhuma conta/provedor configurado. Configure um provedor em Providers ou carregue um modelo local.".to_string());
    };
    if r.model_for_provider.trim().is_empty() {
        return Err(
            "Nenhum modelo definido. Carregue um modelo local ou escolha um provedor/modelo."
                .to_string(),
        );
    }
    Ok((r.instance, r.model_for_provider, r.display_model))
}

fn ui_model_request(body: &Value) -> Option<String> {
    if let Some(rm) = body.get("remoteModel") {
        if let Some(mid) = rm.get("modelId").and_then(|v| v.as_str()) {
            let cid = rm
                .get("connectionId")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !cid.is_empty() {
                return Some(format!("{cid}/{mid}"));
            }
            return Some(mid.to_string());
        }
        if let Some(s) = rm.as_str() {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }
    body.get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

pub async fn api_chat_stream(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let message = body
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if message.is_empty() {
        return err(400, "mensagem vazia");
    }
    let (instance, model_for_provider, display_model) =
        match resolve_for_ui(&state, ui_model_request(&body).as_deref()) {
            Ok(v) => v,
            Err(msg) => return err(400, &msg),
        };
    let creds = match aoryu_providers::CredentialManager::new() {
        Ok(c) => c,
        Err(e) => return err(500, &aoryu_core::sanitize(&e.to_string(), 300)),
    };
    let cfg = state.active_cfg();
    let gateway = aoryu_providers::ApiGateway::new(cfg, creds).with_catalog(state.catalog.clone());

    let mut messages: Vec<aoryu_core::ChatMessage> =
        vec![aoryu_core::ChatMessage::system(system_prompt())];
    if let Some(hist) = body.get("history").and_then(|v| v.as_array()) {
        let start = hist.len().saturating_sub(30);
        for m in &hist[start..] {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let text = m.get("content").map(content_string).unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            match role {
                "assistant" => messages.push(aoryu_core::ChatMessage::assistant(text)),
                "system" => messages.push(aoryu_core::ChatMessage::system(text)),
                _ => messages.push(aoryu_core::ChatMessage::user(text)),
            }
        }
    }
    messages.push(aoryu_core::ChatMessage::user(message));

    let mut req = aoryu_core::ChatRequest::new(model_for_provider.clone(), messages);
    req.stream = true;
    let started = std::time::Instant::now();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::convert::Infallible>>(256);
    let st = state.clone();
    let display = display_model.clone();
    tokio::spawn(async move {
        st.active_chats
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        st.loaded.store(true, std::sync::atomic::Ordering::SeqCst);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let tx2 = tx.clone();
        let usage_box: Arc<std::sync::Mutex<Option<aoryu_core::Usage>>> =
            Arc::new(std::sync::Mutex::new(None));
        let usage_cb = usage_box.clone();
        let send =
            move |tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::convert::Infallible>>,
                  v: Value| {
                let line = format!("{}\n", v);
                let _ = tx.try_send(Ok(Bytes::from(line)));
            };
        let _ = tx.try_send(Ok(Bytes::from(format!(
            "{}\n",
            json!({"type": "start", "requestId": uuid::Uuid::new_v4().simple().to_string(), "model": display, "contextMax": 0})
        ))));
        let _start_frame = true;
        let res = gateway
            .chat_stream_cb(&instance, &req, &cancel, &move |ev| match ev {
                aoryu_core::StreamEvent::TextDelta { text } => {
                    let _ = tx2.try_send(Ok(Bytes::from(format!(
                        "{}\n",
                        json!({"type": "delta", "text": text})
                    ))));
                    true
                }
                aoryu_core::StreamEvent::ThinkingDelta { text } => {
                    let _ = tx2.try_send(Ok(Bytes::from(format!(
                        "{}\n",
                        json!({"type": "reasoning", "text": text})
                    ))));
                    true
                }
                aoryu_core::StreamEvent::Usage { usage } => {
                    if let Ok(mut g) = usage_cb.lock() {
                        *g = Some(usage.clone());
                    }
                    true
                }
                aoryu_core::StreamEvent::Error { message } => {
                    let _ = tx2.try_send(Ok(Bytes::from(format!(
                        "{}\n",
                        json!({"type": "error", "message": aoryu_core::sanitize(&message, 500)})
                    ))));
                    false
                }
                _ => true,
            })
            .await;
        let usage = usage_box.lock().ok().and_then(|g| g.clone());
        let duration_ms = started.elapsed().as_millis() as u64;
        match res {
            Ok(_) => {
                let tokens_in = usage.as_ref().and_then(|u| u.input_tokens).unwrap_or(0);
                let tokens_out = usage.as_ref().and_then(|u| u.output_tokens).unwrap_or(0);
                let tps = if duration_ms > 0 {
                    tokens_out as f64 / (duration_ms as f64 / 1000.0)
                } else {
                    0.0
                };
                send(
                    &tx,
                    json!({
                        "type": "done",
                        "durationMs": duration_ms,
                        "tokensIn": tokens_in,
                        "tokensOut": tokens_out,
                        "tps": tps,
                        "usageSource": if usage.is_some() { "reported" } else { "estimated" },
                        "model": display,
                        "requestId": uuid::Uuid::new_v4().simple().to_string()
                    }),
                );
            }
            Err(e) => {
                let msg = aoryu_core::sanitize(&e.to_string(), 500);
                send(&tx, json!({"type": "error", "message": msg}));
            }
        }
        st.active_chats
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "application/x-ndjson")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .body(axum::body::Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub async fn api_chat_attach(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    err(404, "nenhum turno ativo para reconectar")
}
pub async fn api_chat_active(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(json!({"turns": [], "woken": []}))
}
pub async fn api_chat_stop(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(json!({"stopped": false}))
}
pub async fn api_chat_title(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(json!({"title": null}))
}
pub async fn api_ok() -> Response {
    ok_empty()
}
pub async fn api_chat_folder_get() -> Response {
    ok(json!({"folder": null}))
}
pub async fn api_chat_folder_post(Json(body): Json<Value>) -> Response {
    ok(json!({"folder": {"path": body.get("path").cloned().unwrap_or(Value::Null)}}))
}
pub async fn api_chat_queue_get() -> Response {
    ok(json!({"queue": []}))
}
pub async fn api_chat_queue_post(Json(body): Json<Value>) -> Response {
    let msg = body.get("message").cloned().unwrap_or(Value::Null);
    let text = msg
        .get("text")
        .and_then(|v| v.as_str())
        .or_else(|| msg.as_str())
        .unwrap_or("")
        .to_string();
    let queue = if text.is_empty() {
        vec![]
    } else {
        vec![json!({"id": new_id("q"), "text": text, "deliverAt": "end"})]
    };
    ok(json!({"queue": queue}))
}
pub async fn api_helpers_get() -> Response {
    ok(json!({"helpers": [], "records": {}}))
}
pub async fn api_agent_pending() -> Response {
    ok(json!({"pending": [], "chats": []}))
}
pub async fn api_agent_tools_custom() -> Response {
    ok(json!({"tools": []}))
}
pub async fn api_agent_tools_custom_delete() -> Response {
    ok_empty()
}

// ---------------------------------------------------------------------------
// Plan / Goal / Rules
// ---------------------------------------------------------------------------

pub async fn api_plan_get(Query(q): Query<HashMap<String, String>>) -> Response {
    let sid = q.get("sessionId").cloned().unwrap_or_default();
    let plans = read_json_file(&data_file("plans.json"));
    ok(json!({"plan": plans.get(&sid).cloned().unwrap_or(Value::Null)}))
}
pub async fn api_plan_action(Json(body): Json<Value>) -> Response {
    let sid = body
        .get("sessionId")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut plans = read_json_file(&data_file("plans.json"));
    if let Some(plan) = plans.get_mut(&sid).and_then(|v| v.as_object_mut()) {
        if let Some(obj) = plan.get_mut("state") {
            let action_state = match body.get("planId").and_then(|v| v.as_str()) {
                _ => "",
            };
            let _ = action_state;
            *obj = json!("proposed");
        }
    }
    ok(json!({"plan": plans.get(&sid).cloned().unwrap_or(Value::Null), "prompt": ""}))
}
pub async fn api_goal_get(Query(q): Query<HashMap<String, String>>) -> Response {
    let cid = q.get("chatId").cloned().unwrap_or_default();
    let goals = read_json_file(&data_file("goals.json"));
    ok(json!({"goal": goals.get(&cid).cloned().unwrap_or(Value::Null)}))
}
pub async fn api_goal_action() -> Response {
    ok(json!({"goal": null}))
}
pub async fn api_rules_get() -> Response {
    let path = data_file("rules.json");
    let v = read_json_file(&path);
    let text = v
        .get("text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    ok(json!({"text": text, "revision": v.get("revision").and_then(|r| r.as_u64()).unwrap_or(0)}))
}
pub async fn api_rules_put(Json(body): Json<Value>) -> Response {
    let path = data_file("rules.json");
    let cur = read_json_file(&path);
    let rev = cur.get("revision").and_then(|r| r.as_u64()).unwrap_or(0) + 1;
    let text = body
        .get("text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    write_json_file(&path, &json!({"text": text, "revision": rev}));
    ok(json!({"text": text, "revision": rev}))
}

// ---------------------------------------------------------------------------
// Workspaces
// ---------------------------------------------------------------------------

fn default_workspaces() -> Value {
    let path = std::env::current_dir().unwrap_or_else(|_| aoryu_core::data_dir());
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string();
    json!({"active": "default", "workspaces": [{"id": "default", "name": name, "path": path.to_string_lossy()}]})
}

pub fn workspaces_state() -> Value {
    let path = data_file("workspaces.json");
    let v = read_json_file(&path);
    if v.get("workspaces")
        .and_then(|w| w.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
    {
        v
    } else {
        default_workspaces()
    }
}
fn save_workspaces(v: &Value) {
    write_json_file(&data_file("workspaces.json"), v);
}

pub async fn api_workspaces(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let v = workspaces_state();
    ok(json!({"workspaces": v.get("workspaces").cloned().unwrap_or_else(|| json!([]))}))
}

pub async fn api_workspaces_create(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let raw = body
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if raw.is_empty() {
        return err(400, "informe o caminho da pasta");
    }
    let path = std::path::PathBuf::from(&raw);
    if !path.is_dir() {
        return err(400, &format!("pasta nao encontrada: {raw}"));
    }
    let mut st = workspaces_state();
    let list = st.get_mut("workspaces").and_then(|v| v.as_array_mut());
    let Some(list) = list else {
        return err(500, "estado de workspaces invalido");
    };
    if let Some(existing) = list
        .iter()
        .find(|w| w.get("path").and_then(|p| p.as_str()) == Some(raw.as_str()))
    {
        return ok(existing.clone());
    }
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| {
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("workspace")
                .to_string()
        });
    let ws = json!({"id": new_id("ws"), "name": name, "path": path.to_string_lossy()});
    list.push(ws.clone());
    save_workspaces(&st);
    ok(ws)
}

pub async fn api_workspaces_patch(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut st = workspaces_state();
    if let Some(list) = st.get_mut("workspaces").and_then(|v| v.as_array_mut()) {
        if let Some(ws) = list
            .iter_mut()
            .find(|w| w.get("id").and_then(|x| x.as_str()) == Some(id.as_str()))
        {
            if let Some(name) = body.get("name").and_then(|v| v.as_str()) {
                ws["name"] = json!(name);
            }
            let out = ws.clone();
            save_workspaces(&st);
            return ok(out);
        }
    }
    err(404, "workspace nao encontrado")
}

pub async fn api_workspaces_delete(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut st = workspaces_state();
    if let Some(list) = st.get_mut("workspaces").and_then(|v| v.as_array_mut()) {
        list.retain(|w| w.get("id").and_then(|x| x.as_str()) != Some(id.as_str()));
        if list.is_empty() {
            st = default_workspaces();
        }
        save_workspaces(&st);
    }
    ok_empty()
}

pub async fn api_workspace_files(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let root = q
        .get("root")
        .cloned()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            workspaces_state()
                .get("workspaces")
                .and_then(|w| w.as_array())
                .and_then(|a| a.first())
                .and_then(|w| w.get("path"))
                .and_then(|p| p.as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| {
            std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        });
    let p = std::path::PathBuf::from(&root);
    if !p.is_dir() {
        return err(404, "pasta nao encontrada");
    }
    let mut entries: Vec<Value> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&p) {
        for e in rd.flatten() {
            let ep = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || name == "node_modules" || name == "target" {
                continue;
            }
            let meta = e.metadata().ok();
            let is_dir = ep.is_dir();
            let size_kb = meta
                .as_ref()
                .filter(|_| !is_dir)
                .map(|m| m.len() as f64 / 1024.0);
            let updated = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .map(|t| chrono::DateTime::<chrono::Utc>::from(t).to_rfc3339());
            entries.push(json!({"path": name, "kind": if is_dir { "dir" } else { "file" }, "sizeKb": size_kb, "updatedAt": updated}));
        }
    }
    entries.sort_by(|a, b| {
        let ad = a.get("kind").and_then(|v| v.as_str()) == Some("dir");
        let bd = b.get("kind").and_then(|v| v.as_str()) == Some("dir");
        bd.cmp(&ad).then(
            a.get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase()
                .cmp(
                    &b.get("path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_lowercase(),
                ),
        )
    });
    ok(json!({"path": p.display().to_string(), "entries": entries}))
}

// ---------------------------------------------------------------------------
// Engines / modelos / providers / imagem
// ---------------------------------------------------------------------------

pub async fn api_engines() -> Response {
    ok(json!({"engines": [], "families": [], "available": false}))
}
pub async fn api_model_install(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(_id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(web_api::build_library(&state))
}
pub async fn api_model_cancel(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(_id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(web_api::build_library(&state))
}

pub async fn api_model_providers(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(model_providers_json(&state))
}
fn model_providers_json(state: &DaemonState) -> Value {
    let cfg = state.active_cfg();
    let connections: Vec<Value> = cfg.providers.instances.iter().map(|i| {
        let mut models: Vec<Value> = Vec::new();
        if !cfg.models.default_model.is_empty() && (cfg.models.default_provider == i.provider || cfg.models.default_provider == i.id) {
            let name = std::path::Path::new(&cfg.models.default_model).file_stem().and_then(|s| s.to_str()).unwrap_or(&cfg.models.default_model).to_string();
            models.push(json!({"id": cfg.models.default_model, "name": name}));
        }
        json!({
            "id": i.id,
            "kind": "provider",
            "provider": i.provider,
            "name": if i.account_name.is_empty() { i.id.clone() } else { i.account_name.clone() },
            "baseUrl": i.base_url.clone().unwrap_or_default(),
            "protocol": i.protocol.clone().filter(|p| p == "openai-chat" || p == "openai-responses" || p == "anthropic").unwrap_or_else(|| "openai-chat".to_string()),
            "apiKeySet": i.credential_ref.is_some(),
            "models": models
        })
    }).collect();
    json!({
        "catalog": [
            {"id": "openai", "name": "OpenAI", "baseUrl": "https://api.openai.com/v1", "protocol": "openai-chat"},
            {"id": "anthropic", "name": "Anthropic", "baseUrl": "https://api.anthropic.com/v1", "protocol": "anthropic"},
            {"id": "openrouter", "name": "OpenRouter", "baseUrl": "https://openrouter.ai/api/v1", "protocol": "openai-chat"},
            {"id": "gemini", "name": "Google Gemini", "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai", "protocol": "openai-chat"},
            {"id": "deepseek", "name": "DeepSeek", "baseUrl": "https://api.deepseek.com/v1", "protocol": "openai-chat"},
            {"id": "ollama", "name": "Ollama (local)", "baseUrl": "http://127.0.0.1:11434/v1", "protocol": "openai-chat"},
            {"id": "llama-cpp", "name": "llama.cpp / llama-server (local)", "baseUrl": "http://127.0.0.1:8081/v1", "protocol": "openai-chat"}
        ],
        "connections": connections
    })
}
pub async fn api_model_providers_save(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // Persiste conexoes extras (provedores custom) em data_dir/ui_providers.json;
    // instancias nativas continuam vindo do config.toml.
    let path = data_file("ui_providers.json");
    let mut saved = read_json_file(&path);
    if !saved.is_array() {
        saved = json!([]);
    }
    let draft = body.clone();
    let id = draft
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| new_id("conn"));
    if let Some(arr) = saved.as_array_mut() {
        arr.retain(|c| c.get("id").and_then(|v| v.as_str()) != Some(id.as_str()));
        arr.push(json!({"id": id, "kind": draft.get("kind").cloned().unwrap_or(json!("custom")), "provider": draft.get("provider").cloned().unwrap_or(Value::Null), "name": draft.get("name").cloned().unwrap_or(json!(id)), "baseUrl": draft.get("baseUrl").cloned().unwrap_or(json!("")), "protocol": draft.get("protocol").cloned().unwrap_or(json!("openai-chat")), "models": draft.get("models").cloned().unwrap_or(json!([]))}));
        write_json_file(&path, &json!(arr));
    }
    ok(model_providers_json(&state))
}
pub async fn api_model_providers_delete(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let path = data_file("ui_providers.json");
    let saved = read_json_file(&path);
    if let Some(arr) = saved.as_array() {
        let filtered: Vec<Value> = arr
            .iter()
            .filter(|c| c.get("id").and_then(|v| v.as_str()) != Some(id.as_str()))
            .cloned()
            .collect();
        write_json_file(&path, &json!(filtered));
    }
    ok(model_providers_json(&state))
}
fn image_models_json(state: &DaemonState) -> Value {
    let path = data_file("image_models.json");
    let sel = read_json_file(&path)
        .get("selected")
        .and_then(|v| v.as_str())
        .unwrap_or("off")
        .to_string();
    json!({"mode": "real", "family": "", "sourceUrl": "", "revision": "", "selected": sel, "applied": "off", "generationAvailable": false, "variants": []})
}
pub async fn api_image_models(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(image_models_json(&state))
}
pub async fn api_image_models_patch(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let selected = body
        .get("selected")
        .and_then(|v| v.as_str())
        .unwrap_or("off")
        .to_string();
    write_json_file(
        &data_file("image_models.json"),
        &json!({"selected": selected}),
    );
    ok(image_models_json(&state))
}
pub async fn api_image_models_same(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(image_models_json(&state))
}

// ---------------------------------------------------------------------------
// Serving
// ---------------------------------------------------------------------------

pub fn serving_json(state: &DaemonState) -> Value {
    let port = state.config.daemon.port;
    let base = format!("http://127.0.0.1:{port}");
    let ring = state.requests.try_lock();
    let reqs: Vec<Value> = match ring {
        Ok(r) => r.iter().rev().take(50).map(|rec| json!({
            "id": rec.id, "at": rec.time, "client": "local", "endpoint": rec.endpoint,
            "state": if rec.status >= 400 || rec.state == "error" { "error" } else { "done" },
            "tokensIn": rec.prompt_tokens, "tokensOut": rec.completion_tokens,
            "durationMs": rec.duration_ms, "model": rec.model.clone().unwrap_or_default(), "error": rec.error
        })).collect(),
        Err(_) => Vec::new(),
    };
    json!({
        "enabled": true,
        "models": [],
        "revision": 1,
        "running": true,
        "baseUrl": base,
        "localUrl": base,
        "port": port,
        "endpoints": {"openai": "/v1/chat/completions", "anthropic": "/v1/messages", "models": "/v1/models"},
        "access": {"otherDevices": false, "apiKeySet": false, "apiKeyHint": null, "allowOrigin": ""},
        "stats": {"running": state.active_chats.load(std::sync::atomic::Ordering::SeqCst), "waiting": 0, "completed": reqs.len(), "failed": 0, "tokensOut": 0},
        "requests": reqs,
        "pauseServing": false,
        "mcpTools": [],
        "trustedOrigins": [],
        "sharing": {"active": false, "url": null},
        "tunnel": {"status": "idle", "mode": null, "url": null, "error": null, "installed": false, "originUrl": base}
    })
}
pub async fn api_serving(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(serving_json(&state))
}
pub async fn api_serving_patch(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(serving_json(&state))
}
pub async fn api_serving_same(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(serving_json(&state))
}

// ---------------------------------------------------------------------------
// Native (stubs honestos: o motor nativo do Aoryu nao existe no AORYU)
// ---------------------------------------------------------------------------

pub async fn api_native_empty() -> Response {
    ok(json!({}))
}
pub async fn api_native_unavailable() -> Response {
    err(501, "O motor nativo do Aoryu nao esta disponivel no AORYU. Use os modelos locais em /api/models.")
}

// ---------------------------------------------------------------------------
// Tasks (agendador simples persistido; execucao manual usa o modelo ativo)
// ---------------------------------------------------------------------------

fn load_tasks() -> Vec<Value> {
    read_json_file(&data_file("tasks.json"))
        .as_array()
        .cloned()
        .unwrap_or_default()
}
fn save_tasks(tasks: &[Value]) {
    write_json_file(&data_file("tasks.json"), &json!(tasks));
}

pub async fn api_tasks(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(json!({"tasks": load_tasks()}))
}
pub async fn api_tasks_create(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let title = body
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if title.is_empty() {
        return err(400, "informe o titulo da tarefa");
    }
    let id = new_id("task");
    let task = json!({
        "id": id,
        "title": title,
        "prompt": body.get("prompt").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        "frequency": body.get("frequency").and_then(|v| v.as_str()).unwrap_or("daily"),
        "at": body.get("at").and_then(|v| v.as_str()).unwrap_or("09:00"),
        "weekday": body.get("weekday").and_then(|v| v.as_i64()).unwrap_or(0),
        "timeZone": body.get("timeZone").and_then(|v| v.as_str()).unwrap_or("local"),
        "mode": body.get("mode").and_then(|v| v.as_str()).unwrap_or("plan"),
        "enabled": body.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
        "archived": false,
        "status": "idle",
        "createdAt": now_rfc3339()
    });
    let mut tasks = load_tasks();
    tasks.push(task.clone());
    save_tasks(&tasks);
    ok(task)
}
pub async fn api_task_get(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match load_tasks()
        .into_iter()
        .find(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
    {
        Some(t) => ok(t),
        None => err(404, "tarefa nao encontrada"),
    }
}
pub async fn api_task_patch(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut tasks = load_tasks();
    if let Some(t) = tasks
        .iter_mut()
        .find(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
    {
        if let (Some(obj), Some(patch)) = (t.as_object_mut(), body.as_object()) {
            for (k, v) in patch {
                if k == "id" {
                    continue;
                }
                obj.insert(k.clone(), v.clone());
            }
        }
        let out = t.clone();
        save_tasks(&tasks);
        return ok(out);
    }
    err(404, "tarefa nao encontrada")
}
pub async fn api_task_delete(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut tasks = load_tasks();
    tasks.retain(|t| t.get("id").and_then(|v| v.as_str()) != Some(id.as_str()));
    save_tasks(&tasks);
    ok_empty()
}
pub async fn api_task_stop(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut tasks = load_tasks();
    if let Some(t) = tasks
        .iter_mut()
        .find(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
    {
        t["status"] = json!("idle");
        let out = t.clone();
        save_tasks(&tasks);
        return ok(out);
    }
    err(404, "tarefa nao encontrada")
}

struct DaemonExecutor {
    gateway: aoryu_providers::ApiGateway,
    instance: aoryu_core::ProviderInstance,
}

#[async_trait::async_trait]
impl aoryu_agent::r#loop::ChatExecutor for DaemonExecutor {
    async fn chat(
        &self,
        req: &aoryu_core::ChatRequest,
    ) -> aoryu_core::Result<aoryu_core::ChatResponse> {
        self.gateway.chat(&self.instance, req).await
    }
}

fn resolve_autonomous_target(
    state: &DaemonState,
    model_req: Option<&str>,
) -> Result<(aoryu_core::ProviderInstance, String), String> {
    let (instance, model_for_provider, _display) = resolve_for_ui(state, model_req)?;
    Ok((instance, model_for_provider))
}

pub async fn api_autonomous_tasks(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_agent::autonomous::task_store::list() {
        Ok(tasks) => ok(json!({"tasks": tasks})),
        Err(e) => err(500, &format!("{e}")),
    }
}
pub async fn api_autonomous_task_create(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mission = body
        .get("mission")
        .or_else(|| body.get("prompt"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if mission.is_empty() {
        return err(400, "informe mission");
    }
    let mode = body
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("build")
        .to_string();
    let agent = body
        .get("agent")
        .and_then(|v| v.as_str())
        .unwrap_or("developer")
        .to_string();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_string();
    let mut task = aoryu_agent::autonomous::MissionTask::new(mission, mode, agent, model);
    task.push_event("created", "task criada via daemon");
    if let Err(e) = aoryu_agent::autonomous::task_store::save(&task) {
        return err(500, &format!("{e}"));
    }
    ok(json!({"task": task}))
}
pub async fn api_autonomous_task_get(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_agent::autonomous::task_store::load(&id) {
        Ok(task) => ok(json!({"task": task})),
        Err(e) => err(404, &format!("{e}")),
    }
}
pub async fn api_autonomous_task_pause(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_agent::autonomous::task_store::load(&id) {
        Ok(mut t) => {
            if !t.state.is_terminal() {
                t.state = aoryu_agent::autonomous::TaskState::Paused;
                t.push_event("pause", "pausada via daemon");
                let _ = aoryu_agent::autonomous::task_store::save(&t);
            }
            ok(json!({"task": t}))
        }
        Err(e) => err(404, &format!("{e}")),
    }
}
pub async fn api_autonomous_task_cancel(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_agent::autonomous::task_store::load(&id) {
        Ok(mut t) => {
            t.state = aoryu_agent::autonomous::TaskState::Cancelled;
            t.push_event("cancel", "cancelada via daemon");
            let _ = aoryu_agent::autonomous::task_store::save(&t);
            ok(json!({"task": t}))
        }
        Err(e) => err(404, &format!("{e}")),
    }
}
pub async fn api_autonomous_task_verify(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_agent::autonomous::task_store::load(&id) {
        Ok(mut t) => {
            let (okv, issues) = aoryu_agent::autonomous::completion::evaluate(&t);
            t.verification_summary = if okv { "ok".into() } else { issues.join("; ") };
            t.push_event("verify", t.verification_summary.clone());
            let _ = aoryu_agent::autonomous::task_store::save(&t);
            ok(json!({"ok": okv, "issues": issues, "task": t}))
        }
        Err(e) => err(404, &format!("{e}")),
    }
}

pub async fn api_autonomous_task_events(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_agent::autonomous::task_store::load(&id) {
        Ok(t) => ok(
            json!({"task_id": t.id, "state": t.state.as_str(), "events": t.events, "checkpoints": t.checkpoints, "verification_summary": t.verification_summary}),
        ),
        Err(e) => err(404, &format!("{e}")),
    }
}

pub async fn api_autonomous_task_resume(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut t = match aoryu_agent::autonomous::task_store::load(&id) {
        Ok(t) => t,
        Err(e) => return err(404, &format!("{e}")),
    };
    if t.state.is_terminal() {
        return ok(json!({"task": t, "resumed": false, "reason":"terminal"}));
    }
    t.state = aoryu_agent::autonomous::TaskState::Queued;
    t.push_event("resume", "execução em background solicitada (daemon)");
    let _ = aoryu_agent::autonomous::task_store::save(&t);

    let task_id = t.id.clone();
    let cfg = state.active_cfg();
    let model_req = if t.model_id == "default" {
        None
    } else {
        Some(t.model_id.clone())
    };
    let spawn = (|| -> Result<(), String> {
        let (instance, model_for_provider) =
            resolve_autonomous_target(&state, model_req.as_deref())?;
        let creds = aoryu_providers::CredentialManager::new().map_err(|e| e.to_string())?;
        let gateway =
            aoryu_providers::ApiGateway::new(cfg, creds).with_catalog(state.catalog.clone());
        let executor = DaemonExecutor { gateway, instance };
        let profile = aoryu_agent::agents::AgentRegistry::builtin()
            .get(&t.agent_id)
            .cloned()
            .unwrap_or_else(|| {
                aoryu_agent::agents::builtin_agents()
                    .into_iter()
                    .find(|a| a.id == "developer")
                    .unwrap()
            });
        let ctx = aoryu_agent::tools::ToolContext::new(
            std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
        );
        let mut task = t.clone();
        task.model_id = model_for_provider.clone();
        let st = state.clone();
        let task_id_ev = task.id.clone();
        let agent_id_ev = task.agent_id.clone();
        let model_ev = model_for_provider.clone();
        tokio::spawn(async move {
            let on_event = |msg: &str| {
                emit_agent_event(
                    &st,
                    "agent.event",
                    serde_json::json!({
                        "task_id": task_id_ev,
                        "agent_id": agent_id_ev,
                        "model": model_ev,
                        "session_id": serde_json::Value::Null,
                        "message": msg,
                    }),
                );
            };
            emit_agent_event(
                &st,
                "task.started",
                serde_json::json!({"task_id": task.id, "agent_id": task.agent_id, "model": task.model_id, "state":"running"}),
            );
            let res = aoryu_agent::autonomous::run_task(
                &executor,
                &profile,
                &ctx,
                task.clone(),
                aoryu_agent::autonomous::RunOptions::default(),
                Some(&on_event),
                None,
            )
            .await;
            match res {
                Ok(done) => emit_agent_event(
                    &st,
                    "task.finished",
                    serde_json::json!({"task_id": done.id, "agent_id": done.agent_id, "model": done.model_id, "state": done.state.as_str(), "verification_summary": done.verification_summary, "last_error": done.last_error}),
                ),
                Err(e) => emit_agent_event(
                    &st,
                    "task.failed",
                    serde_json::json!({"task_id": task.id, "agent_id": task.agent_id, "error": e.to_string()}),
                ),
            }
        });
        Ok(())
    })();

    match spawn {
        Ok(()) => ok(json!({"task_id": task_id, "resumed": true, "mode":"background"})),
        Err(e) => err(500, &format!("{e}")),
    }
}

pub async fn api_task_run(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut tasks = load_tasks();
    let Some(idx) = tasks
        .iter()
        .position(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
    else {
        return err(404, "tarefa nao encontrada");
    };
    tasks[idx]["status"] = json!("running");
    tasks[idx]["lastRunAt"] = json!(now_rfc3339());
    let prompt = tasks[idx]
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    save_tasks(&tasks);

    let result = run_text(&state, &prompt).await;
    let mut tasks = load_tasks();
    let Some(t) = tasks
        .iter_mut()
        .find(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
    else {
        return err(404, "tarefa nao encontrada");
    };
    match result {
        Ok(text) => {
            t["status"] = json!("done");
            t["output"] = json!(text);
            t["lastLine"] = json!(text
                .lines()
                .last()
                .unwrap_or("")
                .chars()
                .take(160)
                .collect::<String>());
            t["error"] = Value::Null;
        }
        Err(e) => {
            t["status"] = json!("error");
            t["error"] = json!(e);
        }
    }
    t["finishedAt"] = json!(now_rfc3339());
    let out = t.clone();
    save_tasks(&tasks);
    ok(out)
}

async fn run_text(state: &DaemonState, prompt: &str) -> Result<String, String> {
    if prompt.trim().is_empty() {
        return Err("tarefa sem prompt".into());
    }
    let (instance, model_for_provider, _display) = resolve_for_ui(state, None)?;
    let creds = aoryu_providers::CredentialManager::new().map_err(|e| e.to_string())?;
    let gateway = aoryu_providers::ApiGateway::new(state.active_cfg(), creds)
        .with_catalog(state.catalog.clone());
    let req = aoryu_core::ChatRequest::new(
        model_for_provider,
        vec![
            aoryu_core::ChatMessage::system(system_prompt()),
            aoryu_core::ChatMessage::user(prompt.to_string()),
        ],
    );
    match gateway.chat(&instance, &req).await {
        Ok(r) => Ok(r.text),
        Err(e) => Err(aoryu_core::sanitize(&e.to_string(), 500)),
    }
}

// ---------------------------------------------------------------------------
// Skills (arquivos .md reais do AORYU)
// ---------------------------------------------------------------------------

fn disabled_skills() -> Vec<String> {
    read_json_file(&data_file("disabled_skills.json"))
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}
fn skills_json() -> Value {
    let disabled = disabled_skills();
    let list: Vec<Value> = aoryu_core::skills::list_skills()
        .into_iter()
        .map(|s| {
            let content = std::fs::read_to_string(&s.path).unwrap_or_default();
            let meta = std::fs::metadata(&s.path).ok();
            let size_kb = meta
                .map(|m| (m.len() as f64 / 1024.0 * 10.0).round() / 10.0)
                .unwrap_or(0.0);
            json!({
                "id": s.name,
                "name": s.name,
                "description": s.summary,
                "source": if s.source == "global" { "user" } else { "workspace" },
                "enabled": !disabled.iter().any(|d| d.eq_ignore_ascii_case(&s.name)),
                "triggers": [s.name],
                "body": content,
                "onlyIn": null,
                "useCount": 0,
                "lastUsedAt": null,
                "sizeKb": size_kb
            })
        })
        .collect();
    json!(list)
}
pub async fn api_skills(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    ok(skills_json())
}
pub async fn api_skills_create(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if name.is_empty() || name.contains(['/', '\\', ':', '.']) {
        return err(400, "nome de skill invalido");
    }
    let body_text = body
        .get("body")
        .and_then(|v| v.as_str())
        .or_else(|| body.get("description").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string();
    let dir = aoryu_core::skills::skills_dirs()
        .into_iter()
        .next()
        .unwrap_or_else(|| aoryu_core::global_dir().join("skills"));
    let _ = std::fs::create_dir_all(&dir);
    let content = if body_text.contains('\n') || body_text.starts_with('#') {
        body_text
    } else {
        format!("# {name}\n\n{body_text}\n")
    };
    if let Err(e) = std::fs::write(dir.join(format!("{name}.md")), content) {
        return err(500, &e.to_string());
    }
    ok(skills_json())
}
pub async fn api_skills_patch(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    if let Some(enabled) = body.get("enabled").and_then(|v| v.as_bool()) {
        let mut disabled = disabled_skills();
        if enabled {
            disabled.retain(|d| !d.eq_ignore_ascii_case(&id));
        } else if !disabled.iter().any(|d| d.eq_ignore_ascii_case(&id)) {
            disabled.push(id.clone());
        }
        write_json_file(&data_file("disabled_skills.json"), &json!(disabled));
    }
    ok(skills_json())
}
pub async fn api_skills_delete(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    if let Ok((path, _)) = aoryu_core::skills::load_skill(&id) {
        let _ = std::fs::remove_file(path);
    }
    ok(skills_json())
}

// put is used by routes registered above (keep import referenced)
#[allow(dead_code)]
fn _method_keepalive() -> axum::routing::MethodRouter<Arc<DaemonState>> {
    put(api_ok)
}

async fn api_mcp(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> impl IntoResponse {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let method = req.get("method").and_then(|x| x.as_str()).unwrap_or("");
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let params = req.get("params").cloned().unwrap_or(json!({}));
    let result = match method {
        "initialize" => json!({
            "protocolVersion":"2024-11-05",
            "capabilities":{"tools":{"listChanged":false}},
            "serverInfo":{"name":"aoryu-daemon","version":"0.1.0"}
        }),
        "notifications/initialized" => json!({}),
        "ping" => json!({}),
        "tools/list" => json!({"tools":[
            {"name":"run_command","description":"Run a shell command on Windows (PowerShell/cmd)","inputSchema":{"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string"}},"required":["command"]}},
            {"name":"read_file","description":"Read a UTF-8 text file","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},"end_line":{"type":"integer"}},"required":["path"]}},
            {"name":"write_file","description":"Write UTF-8 text file","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}},
            {"name":"list_dir","description":"List directory entries","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
            {"name":"search_files","description":"Search text in files (ripgrep-like via PowerShell)","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"pattern":{"type":"string"}},"required":["path","pattern"]}},
            {"name":"fetch_url","description":"Fetch URL content (text)","inputSchema":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}},
            {"name":"python_eval","description":"Run Python code and return output","inputSchema":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}},
            {"name":"get_time","description":"Get local time","inputSchema":{"type":"object","properties":{}}},
            {"name":"engine_chat","description":"Call local AORYU engine-rs /v1/chat/completions","inputSchema":{"type":"object","properties":{"prompt":{"type":"string"},"model":{"type":"string"},"base_url":{"type":"string"}},"required":["prompt"]}}
        ]}),
        "tools/call" => {
            let name = params.get("name").and_then(|x| x.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            let out = mcp_tool_call(name, &args).await;
            match out {
                Ok(text) => json!({"content":[{"type":"text","text":text}]}),
                Err(e) => {
                    json!({"content":[{"type":"text","text":format!("error: {e}")}],"isError":true})
                }
            }
        }
        _ => return Json(
            json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"method not found"}}),
        )
        .into_response(),
    };
    if id.is_null() && method.starts_with("notifications/") {
        return (StatusCode::NO_CONTENT, "").into_response();
    }
    Json(json!({"jsonrpc":"2.0","id":id,"result":result})).into_response()
}

async fn mcp_tool_call(name: &str, args: &Value) -> Result<String, String> {
    match name {
        "run_command" => {
            let command = args
                .get("command")
                .and_then(|x| x.as_str())
                .ok_or("missing command")?;
            let cwd = args.get("cwd").and_then(|x| x.as_str());
            let mut cmd = std::process::Command::new("powershell");
            cmd.arg("-NoProfile").arg("-Command").arg(command);
            if let Some(c) = cwd {
                cmd.current_dir(c);
            }
            let out = cmd.output().map_err(|e| e.to_string())?;
            let mut s = String::new();
            s.push_str(&String::from_utf8_lossy(&out.stdout));
            if !out.stderr.is_empty() {
                s.push_str("\n[stderr]\n");
                s.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            s.push_str(&format!("\n[exit:{}]", out.status.code().unwrap_or(-1)));
            Ok(s.chars().take(20000).collect())
        }
        "read_file" => {
            let path = args
                .get("path")
                .and_then(|x| x.as_str())
                .ok_or("missing path")?;
            let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
            let start = args
                .get("start_line")
                .and_then(|x| x.as_u64())
                .unwrap_or(1)
                .saturating_sub(1) as usize;
            let end = args
                .get("end_line")
                .and_then(|x| x.as_u64())
                .map(|v| v as usize);
            let lines: Vec<&str> = text.lines().collect();
            let end = end.unwrap_or(lines.len()).min(lines.len());
            let start = start.min(end);
            Ok(lines[start..end].join("\n"))
        }
        "write_file" => {
            let path = args
                .get("path")
                .and_then(|x| x.as_str())
                .ok_or("missing path")?;
            let content = args
                .get("content")
                .and_then(|x| x.as_str())
                .ok_or("missing content")?;
            if let Some(parent) = std::path::Path::new(path).parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::write(path, content).map_err(|e| e.to_string())?;
            Ok(format!("ok: wrote {} bytes to {}", content.len(), path))
        }
        "list_dir" => {
            let path = args
                .get("path")
                .and_then(|x| x.as_str())
                .ok_or("missing path")?;
            let mut out = Vec::new();
            for e in std::fs::read_dir(path).map_err(|e| e.to_string())? {
                let e = e.map_err(|e| e.to_string())?;
                let meta = e.metadata().ok();
                let kind = meta
                    .as_ref()
                    .map(|m| if m.is_dir() { "dir" } else { "file" })
                    .unwrap_or("?");
                out.push(format!("{kind}\t{}", e.path().display()));
            }
            out.sort();
            Ok(out.join("\n"))
        }
        "search_files" => {
            let path = args
                .get("path")
                .and_then(|x| x.as_str())
                .ok_or("missing path")?;
            let pattern = args
                .get("pattern")
                .and_then(|x| x.as_str())
                .ok_or("missing pattern")?;
            let ps = format!("Select-String -Path (Join-Path '{p}' '*') -Pattern '{q}' -SimpleMatch -ErrorAction SilentlyContinue | Select-Object -First 100 | ForEach-Object {{ '{{0}}:{{1}}:{{2}}' -f $_.Path,$_.LineNumber,$_.Line }}", p=path.replace("'","''"), q=pattern.replace("'","''"));
            let mut cmd = std::process::Command::new("powershell");
            cmd.arg("-NoProfile").arg("-Command").arg(ps);
            let out = cmd.output().map_err(|e| e.to_string())?;
            Ok(String::from_utf8_lossy(&out.stdout)
                .chars()
                .take(20000)
                .collect())
        }
        "fetch_url" => {
            let url = args
                .get("url")
                .and_then(|x| x.as_str())
                .ok_or("missing url")?;
            let mut cmd = std::process::Command::new("powershell");
            cmd.arg("-NoProfile").arg("-Command").arg(format!(
                "(Invoke-WebRequest -UseBasicParsing -Uri '{}' -TimeoutSec 30).Content",
                url.replace("'", "''")
            ));
            let out = cmd.output().map_err(|e| e.to_string())?;
            let mut s = String::from_utf8_lossy(&out.stdout).to_string();
            if !out.status.success() {
                s.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            Ok(s.chars().take(20000).collect())
        }
        "python_eval" => {
            let code = args
                .get("code")
                .and_then(|x| x.as_str())
                .ok_or("missing code")?;
            let mut cmd = std::process::Command::new("python");
            cmd.arg("-c").arg(code);
            let out = cmd.output().map_err(|e| e.to_string())?;
            let mut s = String::from_utf8_lossy(&out.stdout).to_string();
            if !out.stderr.is_empty() {
                s.push_str(
                    "
[stderr]
",
                );
                s.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            s.push_str(&format!(
                "
[exit:{}]",
                out.status.code().unwrap_or(-1)
            ));
            Ok(s.chars().take(20000).collect())
        }
        "get_time" => Ok(chrono::Local::now().to_rfc3339()),
        "engine_chat" => {
            let prompt = args
                .get("prompt")
                .and_then(|x| x.as_str())
                .ok_or("missing prompt")?;
            let base = args
                .get("base_url")
                .and_then(|x| x.as_str())
                .unwrap_or("http://127.0.0.1:8095/v1");
            let model = args
                .get("model")
                .and_then(|x| x.as_str())
                .unwrap_or("gemma-4-E4B-it-Q4_K_M");
            let body = json!({"model":model,"messages":[{"role":"user","content":prompt}],"max_tokens":256,"stream":false}).to_string();
            let url = format!("{}/chat/completions", base.trim_end_matches('/'));
            let mut cmd = std::process::Command::new("powershell");
            cmd.arg("-NoProfile").arg("-Command").arg(format!("$b=@'
{}
'@; (Invoke-WebRequest -UseBasicParsing -Method POST -Uri '{}' -ContentType 'application/json' -Body $b -TimeoutSec 120).Content", body.replace("'","''"), url.replace("'","''")));
            let out = cmd.output().map_err(|e| e.to_string())?;
            let s = String::from_utf8_lossy(&out.stdout).to_string();
            if !out.status.success() {
                return Err(format!("{} {}", s, String::from_utf8_lossy(&out.stderr)));
            }
            let v: Value = serde_json::from_str(&s).map_err(|e| format!("{e}: {s}"))?;
            let text = v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            Ok(if text.is_empty() { v.to_string() } else { text })
        }
        _ => Err("unknown tool".into()),
    }
}
