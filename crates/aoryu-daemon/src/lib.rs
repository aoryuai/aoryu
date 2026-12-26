//! AORYU Daemon — API HTTP local (127.0.0.1 por padrão, nunca exposta
//! externamente por padrão). Autenticação por token local quando configurado.

use aoryu_agent::agents::AgentRegistry;
use aoryu_core::{AoryuConfig, sysinfo};
use aoryu_providers::{CredentialManager, ModelCatalog, ProviderRegistry};
use aoryu_runtime::RuntimeManager;
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use tower_http::services::{ServeDir, ServeFile};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;

#[derive(Clone)]
pub struct DaemonState {
    pub config: AoryuConfig,
    pub registry: ProviderRegistry,
    pub catalog: Arc<tokio::sync::Mutex<ModelCatalog>>,
    pub credentials: Arc<tokio::sync::Mutex<CredentialManager>>,
    pub runtimes: Arc<RuntimeManager>,
    pub agents: AgentRegistry,
}

#[derive(Deserialize)]
pub struct SearchParams {
    pub q: Option<String>,
    pub provider: Option<String>,
    pub vision: Option<bool>,
    pub tools: Option<bool>,
    pub local: Option<bool>,
    pub free: Option<bool>,
    pub context_min: Option<u64>,
}

fn unauthorized() -> axum::response::Response {
    (StatusCode::UNAUTHORIZED, Json(json!({"error": "token inválido ou ausente"}))).into_response()
}

fn check_auth(state: &DaemonState, headers: &HeaderMap) -> bool {
    match &state.config.daemon.token {
        None => true,
        Some(token) if token.is_empty() => true,
        Some(token) => {
            let provided = headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "))
                .or_else(|| headers.get("x-aoryu-token").and_then(|v| v.to_str().ok()));
            provided == Some(token.as_str())
        }
    }
}

pub fn build_router(state: DaemonState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/status", get(status))
        .route("/providers", get(list_providers))
        .route("/providers/search", get(search_providers))
        .route("/models", get(list_models))
        .route("/models/search", get(search_models))
        .route("/catalog/stats", get(catalog_stats))
        .route("/runtimes", get(list_runtimes))
        .route("/processes", get(list_processes))
        .route("/system", get(system_info))
        .route("/usage", get(usage_summary))
        .route("/logs", get(logs_tail))
        .route("/chat", post(chat))
        .route("/chat/stream", post(chat_stream))
        .route("/agent/run", post(agent_run))
        .route("/agent/run/stream", post(agent_run_stream))
        .route("/chat/echo", post(chat_echo))
        .route("/sessions", get(list_sessions).post(create_session))
        .route("/sessions/{id}", get(get_session).delete(delete_session))
        .route("/sessions/{id}/export", get(export_session))
        .route("/sessions/{id}/fork", post(fork_session))
        .route("/sessions/import", post(import_session))
        .route("/agents", get(list_agents).post(create_agent))
        .route("/memory", get(get_memory).post(set_memory).put(replace_memory).delete(clear_memory_handler))
        .route("/config", get(get_config))
        .fallback_service(ServeDir::new("web/dist").not_found_service(ServeFile::new("web/dist/index.html")))
        .with_state(Arc::new(state))
}

async fn health(State(state): State<Arc<DaemonState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "aoryu-daemon",
        "version": env!("CARGO_PKG_VERSION"),
        "host": state.config.daemon.host,
        "port": state.config.daemon.port,
        "time": chrono::Utc::now().to_rfc3339(),
    }))
}

async fn status(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let catalog = state.catalog.lock().await;
    let stats = catalog.stats();
    let connected = state.config.providers.instances.iter().filter(|i| i.enabled).count();
    Json(json!({
        "providers_registered": state.registry.len(),
        "accounts_configured": state.config.providers.instances.len(),
        "accounts_enabled": connected,
        "models_in_catalog": stats.total_models,
        "catalog_providers": stats.providers,
        "default_provider": state.config.models.default_provider,
        "default_model": state.config.models.default_model,
        "agents": state.agents.list().len(),
        "time": chrono::Utc::now().to_rfc3339(),
    })).into_response()
}

async fn list_providers(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({ "providers": state.registry.list() })).into_response()
}

async fn search_providers(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(p): Query<SearchParams>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let q = p.q.unwrap_or_default();
    let results = state.registry.search(&q);
    Json(json!({ "query": q, "results": results })).into_response()
}

async fn list_models(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let catalog = state.catalog.lock().await;
    Json(json!({ "models": catalog.all() })).into_response()
}

async fn search_models(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(p): Query<SearchParams>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let query = aoryu_providers::catalog::ModelQuery {
        text: p.q.unwrap_or_default(),
        provider: p.provider,
        vision: p.vision.unwrap_or(false),
        tools: p.tools.unwrap_or(false),
        local_only: p.local.unwrap_or(false),
        free_only: p.free.unwrap_or(false),
        context_min: p.context_min,
        max_price_per_1m: None,
    };
    let catalog = state.catalog.lock().await;
    let results = catalog.search(&query);
    Json(json!({ "results": results })).into_response()
}

async fn catalog_stats(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let catalog = state.catalog.lock().await;
    Json(json!(catalog.stats())).into_response()
}

async fn list_runtimes(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let runtimes = state.runtimes.detect().await;
    Json(json!({ "runtimes": runtimes })).into_response()
}

async fn list_agents(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({ "agents": state.agents.list() })).into_response()
}

async fn system_info(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!(sysinfo::collect())).into_response()
}

#[derive(Deserialize)]
pub struct ChatEchoRequest {
    pub message: String,
}

/// Endpoint mínimo de fumaça: confirma conectividade sem executar inferência.
async fn chat_echo(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<ChatEchoRequest>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({
        "echo": body.message,
        "note": "daemon ok; use POST /chat para inferência real",
        "default_provider": state.config.models.default_provider,
        "default_model": state.config.models.default_model,
    })).into_response()
}

#[derive(Deserialize)]
pub struct ChatRequestBody {
    pub message: String,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

/// Inferência real via API Gateway (§19): resolve conta/modelo padrão,
/// executa com retry/telemetria e devolve a resposta normalizada.
/// Erros são sanitizados (sem segredos) e classificados por HTTP.
async fn chat(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<ChatRequestBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let cfg = state.config.clone();
    let instance = resolve_instance(&cfg, body.provider.as_deref()).cloned();
    let Some(instance) = instance else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "nenhuma conta configurada para o provedor solicitado; conecte com `aoryu accounts add <provedor>`"})),
        ).into_response();
    };
    let model_id = body
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "nenhum modelo definido; informe \"model\" ou rode `aoryu models use <provedor/modelo>`"})),
        ).into_response();
    }
    let creds = match CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": aoryu_core::sanitize(&e.to_string(), 300)}))).into_response();
        }
    };
    let gateway = aoryu_providers::ApiGateway::new(cfg, creds).with_catalog(state.catalog.clone());
    let req = aoryu_core::ChatRequest::new(model_id.clone(), vec![aoryu_core::ChatMessage::user(body.message)]);
    match gateway.chat(&instance, &req).await {
        Ok(resp) => Json(json!({
            "text": resp.text,
            "provider": instance.provider,
            "account": instance.id,
            "model": resp.model.unwrap_or(model_id),
            "request_id": resp.request_id,
            "usage": resp.usage,
        })).into_response(),
        Err(e) => {
            let (code, _) = classify_error(&e);
            (
                code,
                Json(json!({"error": aoryu_core::sanitize(&e.to_string(), 500), "provider": instance.provider, "model": model_id})),
            ).into_response()
        }
    }
}

fn resolve_instance<'a>(cfg: &'a AoryuConfig, provider: Option<&str>) -> Option<&'a aoryu_core::ProviderInstance> {
    if let Some(p) = provider {
        if let Some(i) = cfg.providers.instances.iter().find(|i| i.id == p && i.enabled) {
            return Some(i);
        }
        if let Some(i) = cfg.providers.instances.iter().find(|i| i.provider == p && i.enabled) {
            return Some(i);
        }
        return None;
    }
    cfg.default_instance()
}

fn classify_error(e: &aoryu_core::AoryuError) -> (StatusCode, &'static str) {
    use aoryu_core::AoryuError::*;
    match e {
        InvalidCredential(_) | AuthRequired(_) => (StatusCode::UNAUTHORIZED, "auth"),
        RateLimited(_) => (StatusCode::TOO_MANY_REQUESTS, "rate_limited"),
        ModelNotFound(_) => (StatusCode::NOT_FOUND, "model_not_found"),
        BadRequest(_) | ProviderNotFound(_) | AccountNotFound(_) => (StatusCode::BAD_REQUEST, "bad_request"),
        UnsupportedCapability(_) | UnsupportedEndpoint(_) => (StatusCode::NOT_IMPLEMENTED, "unsupported"),
        _ => (StatusCode::BAD_GATEWAY, "provider_error"),
    }
}

async fn usage_summary(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut tracker = aoryu_providers::router::UsageTracker::default();
    let loaded = tracker.load_persisted();
    Json(json!({"loaded_records": loaded, "summary": tracker.summary()})).into_response()
}

async fn list_processes(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let procs = state.runtimes.list_processes().await;
    Json(json!({"processes": procs})).into_response()
}

#[derive(Deserialize)]
pub struct LogsParams {
    pub lines: Option<usize>,
}

/// Cauda do log principal do AORYU (mesma fonte de `aoryu logs`).
async fn logs_tail(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(p): Query<LogsParams>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let take = p.lines.unwrap_or(100).min(1000);
    let path = aoryu_core::data_dir().join("logs").join("aoryu.log");
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    let tail: Vec<&str> = all.iter().skip(all.len().saturating_sub(take)).cloned().collect();
    Json(json!({"path": path.display().to_string(), "lines": tail})).into_response()
}

async fn list_sessions(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::session::list() {
        Ok(items) => Json(json!({"sessions": items})).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn get_memory(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    Json(json!({"path": aoryu_core::memory_md::memory_file().display().to_string(), "content": aoryu_core::memory_md::load_memory()})).into_response()
}

#[derive(Deserialize)]
pub struct MemoryBody { pub text: String }
async fn set_memory(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<MemoryBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::memory_md::append_memory(&body.text) {
        Ok(path) => Json(json!({"ok": true, "path": path.display().to_string()})).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize)]
pub struct CreateSessionBody { pub title: Option<String>, pub provider_id: Option<String>, pub model_id: Option<String> }
async fn create_session(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<CreateSessionBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    let mut s = aoryu_core::session::Session::new(
        body.title.unwrap_or_else(|| "Nova sessão".into()),
        body.provider_id.unwrap_or_else(|| state.config.models.default_provider.clone()),
        body.model_id.unwrap_or_else(|| state.config.models.default_model.clone()),
    );
    s.updated_at = chrono::Utc::now().to_rfc3339();
    match aoryu_core::session::save(&s) { Ok(_) => Json(json!({"ok":true,"session":s})).into_response(), Err(e)=> (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":e.to_string()}))).into_response() }
}

#[derive(Deserialize)]
pub struct CreateAgentBody { pub id: String, pub name: Option<String>, pub prompt: Option<String> }
async fn create_agent(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<CreateAgentBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    let id = body.id.trim().to_string();
    if id.is_empty() { return (StatusCode::BAD_REQUEST, Json(json!({"error":"id obrigatório"}))).into_response(); }
    let dir = aoryu_core::config_dir().join("agents");
    let _ = std::fs::create_dir_all(&dir);
    let name = body.name.unwrap_or_else(|| id.clone());
    let prompt = body.prompt.unwrap_or_else(|| "Você é um agente AORYU personalizado.".into());
    let text = format!("id = \"{id}\"\nname = \"{name}\"\nrole = \"Personalizado\"\nsystem_prompt = \"{}\"\nprovider_id = \"\"\nmodel_id = \"\"\naccount_id = \"\"\nallowed_tools = []\napproval_required = true\nmax_steps = 25\n", prompt.replace('"', "'"));
    let path = dir.join(format!("{id}.toml"));
    match std::fs::write(&path, text) { Ok(_) => Json(json!({"ok":true,"id":id,"path":path.display().to_string()})).into_response(), Err(e)=> (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":e.to_string()}))).into_response() }
}

async fn get_session(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Path(id): Path<String>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::session::load(&id) {
        Ok(s) => Json(json!(s)).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn export_session(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Path(id): Path<String>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::session::export_json(&id) {
        Ok(text) => (StatusCode::OK, [(axum::http::header::CONTENT_TYPE, "application/json")], text).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize)]
pub struct ForkBody { pub title: Option<String> }
async fn fork_session(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Path(id): Path<String>, Json(body): Json<ForkBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::session::fork(&id, body.title) {
        Ok(s) => Json(json!({"ok":true,"session":s})).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize)]
pub struct ImportBody { pub json: String }
async fn import_session(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<ImportBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::session::import_json(&body.json) {
        Ok(s) => Json(json!({"ok":true,"session":s})).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn delete_session(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Path(id): Path<String>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::session::delete(&id) {
        Ok(_) => Json(json!({"ok":true,"id":id})).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn replace_memory(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<MemoryBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    let path = aoryu_core::memory_md::memory_file();
    if let Some(parent) = path.parent() { let _ = std::fs::create_dir_all(parent); }
    match std::fs::write(&path, body.text) {
        Ok(_) => Json(json!({"ok": true, "path": path.display().to_string()})).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn clear_memory_handler(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    match aoryu_core::memory_md::clear_memory() {
        Ok(path) => Json(json!({"ok":true,"path":path.display().to_string(),"cleared":true})).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn get_config(State(state): State<Arc<DaemonState>>, headers: HeaderMap) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    // sanitiza: não expõe token/segredos
    let mut cfg = state.config.clone();
    cfg.daemon.token = None;
    Json(json!(cfg)).into_response()
}

#[derive(Deserialize)]
pub struct AgentRunBody {
    pub message: String,
    #[serde(default)] pub provider: Option<String>,
    #[serde(default)] pub model: Option<String>,
    #[serde(default)] pub agent: Option<String>,
    #[serde(default)] pub mode: Option<String>,
    #[serde(default)] pub session: Option<String>,
    #[serde(default)] pub tools: Option<bool>,
    #[serde(default)] pub yes: Option<bool>,
}

/// Execução de agente (não-streaming, JSON) - base para UI web/desktop.
async fn agent_run(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<AgentRunBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    let cfg = state.config.clone();
    let agent_id = body.agent.unwrap_or_else(|| "developer".to_string());
    let mode = match body.mode.as_deref().unwrap_or("build") {
        "plan" => aoryu_agent::r#loop::AgentMode::Plan,
        "review" => aoryu_agent::r#loop::AgentMode::Review,
        "debug" => aoryu_agent::r#loop::AgentMode::Debug,
        _ => aoryu_agent::r#loop::AgentMode::Build,
    };
    let profile = match aoryu_agent::agents::AgentRegistry::builtin().get(&agent_id).cloned() {
        Some(p) => p,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error":"agente não encontrado"}))).into_response(),
    };
    let instance = resolve_instance(&cfg, body.provider.as_deref()).cloned();
    let Some(instance) = instance else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error":"nenhuma conta configurada"}))).into_response();
    };
    let model_id = body.model.filter(|m| !m.is_empty()).unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() { return (StatusCode::BAD_REQUEST, Json(json!({"error":"modelo não definido"}))).into_response(); }
    let creds = match CredentialManager::new() { Ok(c)=>c, Err(e)=> return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":e.to_string()}))).into_response() };
    let gateway = aoryu_providers::ApiGateway::new(cfg.clone(), creds).with_catalog(state.catalog.clone());
    struct Exec { gateway: aoryu_providers::ApiGateway, instance: aoryu_core::ProviderInstance }
    #[async_trait::async_trait]
    impl aoryu_agent::r#loop::ChatExecutor for Exec {
        async fn chat(&self, req: &aoryu_core::ChatRequest) -> aoryu_core::Result<aoryu_core::ChatResponse> {
            self.gateway.chat(&self.instance, req).await
        }
    }
    let exec = Exec { gateway, instance: instance.clone() };
    let mut tool_ctx = aoryu_agent::tools::ToolContext::new(std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")));
    tool_ctx.allow_external_network = cfg.security.allow_external_network;
    if body.yes.unwrap_or(false) { tool_ctx.approval_required = false; } else { tool_ctx.approval_required = false; /* API mode: sem stdin */ }
    let prior = if let Some(sid) = &body.session { aoryu_core::session::load(sid).map(|s| s.messages).unwrap_or_default() } else { vec![] };
    let result = aoryu_agent::r#loop::run_agent_loop(&exec, &profile, &model_id, &tool_ctx, mode, body.message.clone(), None, prior, None, None).await;
    match result {
        Ok(r) => {
            if let Some(sid) = &body.session {
                let mut sess = aoryu_core::session::load(sid).unwrap_or_else(|_| aoryu_core::session::Session::new(sid.clone(), instance.provider.clone(), model_id.clone()));
                sess.push(aoryu_core::ChatMessage::user(body.message));
                sess.push(aoryu_core::ChatMessage::assistant(r.final_text.clone()));
                sess.provider_id = instance.provider.clone();
                sess.model_id = model_id.clone();
                let _ = aoryu_core::session::save(&sess);
            }
            Json(json!({"text": r.final_text, "steps": r.steps, "tool_calls": r.tool_calls_made, "model": model_id, "provider": instance.provider})).into_response()
        }
        Err(e) => (StatusCode::BAD_GATEWAY, Json(json!({"error": aoryu_core::sanitize(&e.to_string(), 500)}))).into_response(),
    }
}

/// SSE streaming do agent loop (eventos de tool + resposta final).
async fn agent_run_stream(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<AgentRunBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    let cfg = state.config.clone();
    let agent_id = body.agent.unwrap_or_else(|| "developer".to_string());
    let mode = match body.mode.as_deref().unwrap_or("build") {
        "plan" => aoryu_agent::r#loop::AgentMode::Plan,
        "review" => aoryu_agent::r#loop::AgentMode::Review,
        "debug" => aoryu_agent::r#loop::AgentMode::Debug,
        _ => aoryu_agent::r#loop::AgentMode::Build,
    };
    let profile = match aoryu_agent::agents::AgentRegistry::builtin().get(&agent_id).cloned() {
        Some(p) => p,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error":"agente não encontrado"}))).into_response(),
    };
    let instance = match resolve_instance(&cfg, body.provider.as_deref()).cloned() {
        Some(i) => i,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error":"nenhuma conta configurada"}))).into_response(),
    };
    let model_id = body.model.filter(|m| !m.is_empty()).unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() { return (StatusCode::BAD_REQUEST, Json(json!({"error":"modelo não definido"}))).into_response(); }
    let creds = match CredentialManager::new() { Ok(c)=>c, Err(e)=> return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":e.to_string()}))).into_response() };
    let gateway = aoryu_providers::ApiGateway::new(cfg.clone(), creds).with_catalog(state.catalog.clone());
    struct Exec { gateway: aoryu_providers::ApiGateway, instance: aoryu_core::ProviderInstance }
    #[async_trait::async_trait]
    impl aoryu_agent::r#loop::ChatExecutor for Exec {
        async fn chat(&self, req: &aoryu_core::ChatRequest) -> aoryu_core::Result<aoryu_core::ChatResponse> {
            self.gateway.chat(&self.instance, req).await
        }
    }
    let exec = Exec { gateway, instance: instance.clone() };
    let mut tool_ctx = aoryu_agent::tools::ToolContext::new(std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")));
    tool_ctx.allow_external_network = cfg.security.allow_external_network;
    tool_ctx.approval_required = false; // API/web sem stdin
    let prior = if let Some(sid) = &body.session { aoryu_core::session::load(sid).map(|s| s.messages).unwrap_or_default() } else { vec![] };
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::response::sse::Event, std::convert::Infallible>>(128);
    let msg = body.message.clone();
    let session_id = body.session.clone();
    tokio::spawn(async move {
        let tx_evt = tx.clone();
        let on: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |s: &str| {
            let _ = tx_evt.blocking_send(Ok(axum::response::sse::Event::default().data(json!({"type":"tool","event":s}).to_string())));
        });
        let _ = tx.send(Ok(axum::response::sse::Event::default().data(json!({"type":"start","model":model_id,"agent":agent_id}).to_string()))).await;
        let result = aoryu_agent::r#loop::run_agent_loop(&exec, &profile, &model_id, &tool_ctx, mode, msg.clone(), None, prior, Some(on.as_ref()), None).await;
        match result {
            Ok(r) => {
                if let Some(sid) = &session_id {
                    let mut sess = aoryu_core::session::load(sid).unwrap_or_else(|_| aoryu_core::session::Session::new(sid.clone(), instance.provider.clone(), model_id.clone()));
                    sess.push(aoryu_core::ChatMessage::user(msg));
                    sess.push(aoryu_core::ChatMessage::assistant(r.final_text.clone()));
                    sess.provider_id = instance.provider.clone();
                    sess.model_id = model_id.clone();
                    let _ = aoryu_core::session::save(&sess);
                }
                let _ = tx.send(Ok(axum::response::sse::Event::default().data(json!({"type":"final","text":r.final_text,"steps":r.steps,"tool_calls":r.tool_calls_made}).to_string()))).await;
            }
            Err(e) => {
                let _ = tx.send(Ok(axum::response::sse::Event::default().data(json!({"type":"error","message":aoryu_core::sanitize(&e.to_string(),500)}).to_string()))).await;
            }
        }
        let _ = tx.send(Ok(axum::response::sse::Event::default().data("[DONE]"))).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    axum::response::Sse::new(stream).into_response()
}

/// SSE streaming de chat (texto deltas). Base para interface web.
async fn chat_stream(State(state): State<Arc<DaemonState>>, headers: HeaderMap, Json(body): Json<ChatRequestBody>) -> axum::response::Response {
    if !check_auth(&state, &headers) { return unauthorized(); }
    let cfg = state.config.clone();
    let instance = match resolve_instance(&cfg, body.provider.as_deref()).cloned() {
        Some(i) => i,
        None => return (StatusCode::BAD_REQUEST, Json(json!({"error":"nenhuma conta configurada"}))).into_response(),
    };
    let model_id = body.model.filter(|m| !m.is_empty()).unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() { return (StatusCode::BAD_REQUEST, Json(json!({"error":"modelo não definido"}))).into_response(); }
    let creds = match CredentialManager::new() { Ok(c)=>c, Err(e)=> return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error":e.to_string()}))).into_response() };
    let gateway = aoryu_providers::ApiGateway::new(cfg, creds).with_catalog(state.catalog.clone());
    let req = aoryu_core::ChatRequest::new(model_id.clone(), vec![aoryu_core::ChatMessage::user(body.message)]);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::response::sse::Event, std::convert::Infallible>>(64);
    tokio::spawn(async move {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let tx2 = tx.clone();
        let res = gateway.chat_stream_cb(&instance, &req, &cancel, &move |ev| {
            let data = match &ev {
                aoryu_core::StreamEvent::TextDelta { text } => json!({"type":"text","text":text}).to_string(),
                aoryu_core::StreamEvent::ThinkingDelta { text } => json!({"type":"thinking","text":text}).to_string(),
                aoryu_core::StreamEvent::Done { finish_reason } => json!({"type":"done","finish_reason":finish_reason}).to_string(),
                aoryu_core::StreamEvent::Error { message } => json!({"type":"error","message":message}).to_string(),
                aoryu_core::StreamEvent::Usage { usage } => json!({"type":"usage","usage":usage}).to_string(),
                aoryu_core::StreamEvent::ToolCallDelta { delta } => json!({"type":"tool_delta","delta":delta}).to_string(),
                aoryu_core::StreamEvent::Event { kind, message } => json!({"type":"event","kind":kind,"message":message}).to_string(),
            };
            let _ = tx2.blocking_send(Ok(axum::response::sse::Event::default().data(data)));
            true
        }).await;
        if let Err(e) = res {
            let _ = tx.send(Ok(axum::response::sse::Event::default().data(json!({"type":"error","message":e.to_string()}).to_string()))).await;
        }
        let _ = tx.send(Ok(axum::response::sse::Event::default().data("[DONE]"))).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    axum::response::Sse::new(stream).into_response()
}

pub async fn serve(state: DaemonState) -> anyhow::Result<()> {
    let host = state.config.daemon.host.clone();
    let port = state.config.daemon.port;
    // Segurança: recusa bind fora de loopback sem token configurado.
    let is_loopback = host == "127.0.0.1" || host == "::1" || host == "localhost";
    if !is_loopback && state.config.daemon.token.as_deref().map(|t| t.is_empty()).unwrap_or(true) {
        anyhow::bail!("daemon: host não-loopback exige token configurado em [daemon].token");
    }
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(%addr, "AORYU daemon escutando");
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}
