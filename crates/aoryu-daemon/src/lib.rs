//! AORYU Daemon — API HTTP local (127.0.0.1 por padrão, nunca exposta
//! externamente por padrão). Autenticação por token local quando configurado.

use aoryu_agent::agents::AgentRegistry;
use aoryu_agent::run::RunRegistry;
use aoryu_core::{sysinfo, AoryuConfig};
use aoryu_providers::{CredentialManager, ModelCatalog, ProviderRegistry};
use aoryu_runtime::RuntimeManager;
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};

pub mod compat;
pub mod web_api;
pub mod web_ui;

#[derive(Clone)]
pub struct DaemonState {
    pub config: AoryuConfig,
    pub registry: ProviderRegistry,
    pub catalog: Arc<tokio::sync::Mutex<ModelCatalog>>,
    pub credentials: Arc<tokio::sync::Mutex<CredentialManager>>,
    pub runtimes: Arc<RuntimeManager>,
    pub agents: AgentRegistry,
    /// Anel (500) de requisições da API compatível (/metrics, /api/requests).
    pub requests: Arc<tokio::sync::Mutex<std::collections::VecDeque<compat::RequestRecord>>>,
    /// Chats em streaming agora (live.state do /metrics).
    pub active_chats: Arc<std::sync::atomic::AtomicUsize>,
    pub last_tok_s: Arc<tokio::sync::Mutex<Option<f64>>>,
    /// Modelo "carregado" para fins de /load /unload e do monitor.
    pub loaded: Arc<std::sync::atomic::AtomicBool>,
    /// Defaults compartilhados da UI web do Aoryu (POST /settings).
    pub shared_settings: Arc<tokio::sync::Mutex<Option<serde_json::Value>>>,
    /// Época (s) em que o daemon subiu: janela de totals do /metrics.
    pub started_at_epoch: f64,
    /// Acordado pelo POST /shutdown (compat) para encerrar com graça.
    pub shutdown: Arc<tokio::sync::Notify>,
    /// Registro de execuções de agentes (estado/observabilidade).
    pub run_registry: RunRegistry,
    /// Caminho do modelo ativo escolhido na UI (override da config em memória).
    pub active_model: Arc<std::sync::Mutex<Option<String>>>,
    /// Eventos em tempo real (WebSocket/SSE) para agentes/tasks/sessões.
    pub events_tx: tokio::sync::broadcast::Sender<serde_json::Value>,
}

impl DaemonState {
    pub fn new(
        config: AoryuConfig,
        registry: ProviderRegistry,
        catalog: Arc<tokio::sync::Mutex<ModelCatalog>>,
        credentials: Arc<tokio::sync::Mutex<CredentialManager>>,
        runtimes: Arc<RuntimeManager>,
        agents: AgentRegistry,
    ) -> Self {
        let initial_model = if config.models.default_model.is_empty()
            || !std::path::Path::new(&config.models.default_model).is_file()
        {
            None
        } else {
            Some(config.models.default_model.clone())
        };
        let (events_tx, _) = tokio::sync::broadcast::channel(1024);
        Self {
            config,
            registry,
            catalog,
            credentials,
            runtimes,
            agents,
            requests: Arc::new(tokio::sync::Mutex::new(std::collections::VecDeque::new())),
            active_chats: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            last_tok_s: Arc::new(tokio::sync::Mutex::new(None)),
            loaded: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            shared_settings: Arc::new(tokio::sync::Mutex::new(None)),
            started_at_epoch: chrono::Utc::now().timestamp() as f64,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            run_registry: RunRegistry::new(),
            active_model: Arc::new(std::sync::Mutex::new(initial_model)),
            events_tx,
        }
    }

    /// Caminho do modelo ativo (UI) ou o default da config.
    pub fn active_model_path(&self) -> String {
        self.active_model
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| self.config.models.default_model.clone())
    }

    /// Config com o modelo ativo aplicado.
    pub fn active_cfg(&self) -> AoryuConfig {
        let mut cfg = self.config.clone();
        let m = self.active_model_path();
        if !m.is_empty() {
            cfg.models.default_model = m;
        }
        cfg
    }
}

/// Diretório da web vanilla do Aoryu adaptada (env > relativo ao repo > relativo ao exe).
fn aoryu_web_dir() -> std::path::PathBuf {
    if let Ok(v) = std::env::var("AORYU_WEB_DIR") {
        if !v.is_empty() {
            return std::path::PathBuf::from(v);
        }
    }
    let rel = std::path::Path::new("crates/aoryu-daemon/aoryu-web");
    if rel.is_dir() {
        return rel.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..5 {
            match cur {
                Some(d) => {
                    let cand = d.join("crates/aoryu-daemon/aoryu-web");
                    if cand.is_dir() {
                        return cand;
                    }
                    cur = d.parent().map(|p| p.to_path_buf());
                }
                None => break,
            }
        }
    }
    rel.to_path_buf()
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

pub(crate) fn unauthorized() -> axum::response::Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": "token inválido ou ausente"})),
    )
        .into_response()
}

pub(crate) fn check_auth(state: &DaemonState, headers: &HeaderMap) -> bool {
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
        .route("/agent/runs", get(agent_runs))
        .route("/agent/runs/stream", get(agent_runs_stream))
        .route("/agent/runs/{id}", get(agent_run_info))
        .route("/agent/runs/{id}/cancel", post(agent_run_cancel))
        .route("/agent/runs/{id}/stream", get(agent_run_events_stream))
        .route("/agent/team", post(agent_team))
        .route("/agent/plan", post(agent_plan))
        .route("/chat/echo", post(chat_echo))
        .route("/sessions", get(list_sessions).post(create_session))
        .route("/sessions/{id}", get(get_session).delete(delete_session))
        .route("/sessions/{id}/export", get(export_session))
        .route("/sessions/{id}/fork", post(fork_session))
        .route("/sessions/import", post(import_session))
        .route("/agents", get(list_agents).post(create_agent))
        .route(
            "/memory",
            get(get_memory)
                .post(set_memory)
                .put(replace_memory)
                .delete(clear_memory_handler),
        )
        .route("/config", get(get_config))
        // API compatível com o Aoryu/OpenAI/Anthropic na raiz (ferramentas de
        // código) e aninhada em /aoryu (UI vanilla com URLs relativas).
        .merge(compat::compat_router_root())
        .nest("/aoryu", compat::compat_router())
        // Rotas /api/* da UI web AORYU (contrato completo em web_ui.rs).
        .merge(web_ui::api_router())
        // Web vanilla do Aoryu adaptada: /aoryu/ + assets em /aoryu/web/.
        .route_service("/aoryu", ServeFile::new(aoryu_web_dir().join("index.html")))
        .route_service(
            "/aoryu/",
            ServeFile::new(aoryu_web_dir().join("index.html")),
        )
        .route_service(
            "/aoryu/index.html",
            ServeFile::new(aoryu_web_dir().join("index.html")),
        )
        .nest_service("/aoryu/web", ServeDir::new(aoryu_web_dir().join("web")))
        .fallback(api_fallback)
        // CORS para frontends locais (Tauri/React e dev Vite em localhost):
        // o daemon escuta em 127.0.0.1 por padrão; origens não-locais seguem
        // bloqueadas pelo token quando configurado.
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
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

async fn status(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let catalog = state.catalog.lock().await;
    let stats = catalog.stats();
    let connected = state
        .config
        .providers
        .instances
        .iter()
        .filter(|i| i.enabled)
        .count();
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
    }))
    .into_response()
}

async fn list_providers(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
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

async fn list_models(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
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

async fn catalog_stats(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let catalog = state.catalog.lock().await;
    Json(json!(catalog.stats())).into_response()
}

async fn list_runtimes(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let runtimes = state.runtimes.detect().await;
    Json(json!({ "runtimes": runtimes })).into_response()
}

async fn list_agents(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let reg = AgentRegistry::load_effective();
    Json(json!({ "agents": reg.list() })).into_response()
}

async fn system_info(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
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
    }))
    .into_response()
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
    let cfg = state.active_cfg();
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
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": aoryu_core::sanitize(&e.to_string(), 300)})),
            )
                .into_response();
        }
    };
    let gateway = aoryu_providers::ApiGateway::new(cfg, creds).with_catalog(state.catalog.clone());
    let req = aoryu_core::ChatRequest::new(
        model_id.clone(),
        vec![aoryu_core::ChatMessage::user(body.message)],
    );
    match gateway.chat(&instance, &req).await {
        Ok(resp) => Json(json!({
            "text": resp.text,
            "provider": instance.provider,
            "account": instance.id,
            "model": resp.model.unwrap_or(model_id),
            "request_id": resp.request_id,
            "usage": resp.usage,
        }))
        .into_response(),
        Err(e) => {
            let (code, _) = classify_error(&e);
            (
                code,
                Json(json!({"error": aoryu_core::sanitize(&e.to_string(), 500), "provider": instance.provider, "model": model_id})),
            ).into_response()
        }
    }
}

fn resolve_instance<'a>(
    cfg: &'a AoryuConfig,
    provider: Option<&str>,
) -> Option<&'a aoryu_core::ProviderInstance> {
    if let Some(p) = provider {
        if let Some(i) = cfg
            .providers
            .instances
            .iter()
            .find(|i| i.id == p && i.enabled)
        {
            return Some(i);
        }
        if let Some(i) = cfg
            .providers
            .instances
            .iter()
            .find(|i| i.provider == p && i.enabled)
        {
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
        BadRequest(_) | ProviderNotFound(_) | AccountNotFound(_) => {
            (StatusCode::BAD_REQUEST, "bad_request")
        }
        UnsupportedCapability(_) | UnsupportedEndpoint(_) => {
            (StatusCode::NOT_IMPLEMENTED, "unsupported")
        }
        _ => (StatusCode::BAD_GATEWAY, "provider_error"),
    }
}

async fn usage_summary(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut tracker = aoryu_providers::router::UsageTracker::default();
    let loaded = tracker.load_persisted();
    Json(json!({"loaded_records": loaded, "summary": tracker.summary()})).into_response()
}

async fn list_processes(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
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
    let tail: Vec<&str> = all
        .iter()
        .skip(all.len().saturating_sub(take))
        .cloned()
        .collect();
    Json(json!({"path": path.display().to_string(), "lines": tail})).into_response()
}

async fn list_sessions(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::session::list() {
        Ok(items) => Json(json!({"sessions": items})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn get_memory(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"path": aoryu_core::memory_md::memory_file().display().to_string(), "content": aoryu_core::memory_md::load_memory()})).into_response()
}

#[derive(Deserialize)]
pub struct MemoryBody {
    pub text: String,
}
async fn set_memory(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<MemoryBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::memory_md::append_memory(&body.text) {
        Ok(path) => Json(json!({"ok": true, "path": path.display().to_string()})).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub struct CreateSessionBody {
    pub title: Option<String>,
    pub provider_id: Option<String>,
    pub model_id: Option<String>,
}
async fn create_session(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<CreateSessionBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let mut s = aoryu_core::session::Session::new(
        body.title.unwrap_or_else(|| "Nova sessão".into()),
        body.provider_id
            .unwrap_or_else(|| state.config.models.default_provider.clone()),
        body.model_id.unwrap_or_else(|| state.active_model_path()),
    );
    s.updated_at = chrono::Utc::now().to_rfc3339();
    match aoryu_core::session::save(&s) {
        Ok(_) => Json(json!({"ok":true,"session":s})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error":e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub struct CreateAgentBody {
    pub id: String,
    pub name: Option<String>,
    pub prompt: Option<String>,
}
async fn create_agent(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<CreateAgentBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let id = body.id.trim().to_string();
    if id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"id obrigatório"})),
        )
            .into_response();
    }
    let dir = aoryu_core::config_dir().join("agents");
    let _ = std::fs::create_dir_all(&dir);
    let name = body.name.unwrap_or_else(|| id.clone());
    let prompt = body
        .prompt
        .unwrap_or_else(|| "Você é um agente AORYU personalizado.".into());
    let text = format!("id = \"{id}\"\nname = \"{name}\"\nrole = \"Personalizado\"\nsystem_prompt = \"{}\"\nprovider_id = \"\"\nmodel_id = \"\"\naccount_id = \"\"\nallowed_tools = []\napproval_required = true\nmax_steps = 25\n", prompt.replace('"', "'"));
    let path = dir.join(format!("{id}.toml"));
    match std::fs::write(&path, text) {
        Ok(_) => Json(json!({"ok":true,"id":id,"path":path.display().to_string()})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error":e.to_string()})),
        )
            .into_response(),
    }
}

async fn get_session(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::session::load(&id) {
        Ok(s) => Json(json!(s)).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn export_session(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::session::export_json(&id) {
        Ok(text) => (
            StatusCode::OK,
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            text,
        )
            .into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize)]
pub struct ForkBody {
    pub title: Option<String>,
}
async fn fork_session(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<ForkBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::session::fork(&id, body.title) {
        Ok(s) => Json(json!({"ok":true,"session":s})).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize)]
pub struct ImportBody {
    pub json: String,
}
async fn import_session(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<ImportBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::session::import_json(&body.json) {
        Ok(s) => Json(json!({"ok":true,"session":s})).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn delete_session(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::session::delete(&id) {
        Ok(_) => Json(json!({"ok":true,"id":id})).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn replace_memory(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<MemoryBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let path = aoryu_core::memory_md::memory_file();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&path, body.text) {
        Ok(_) => Json(json!({"ok": true, "path": path.display().to_string()})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn clear_memory_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    match aoryu_core::memory_md::clear_memory() {
        Ok(path) => Json(json!({"ok":true,"path":path.display().to_string(),"cleared":true}))
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn get_config(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // sanitiza: não expõe token/segredos
    let mut cfg = state.config.clone();
    cfg.daemon.token = None;
    Json(json!(cfg)).into_response()
}

#[derive(Deserialize)]
pub struct AgentRunBody {
    pub message: String,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub tools: Option<bool>,
    #[serde(default)]
    pub yes: Option<bool>,
}
/// Execução de agente (não-streaming, JSON) - base para UI web/desktop.
async fn api_fallback(req: axum::http::Request<axum::body::Body>) -> axum::response::Response {
    let path = req.uri().path().to_string();
    if path.starts_with("/api/") || path.starts_with("/v1/") || path == "/api" {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error":"endpoint não encontrado","path":path})),
        )
            .into_response();
    }
    // Serve static from web/dist, else SPA index.html (tenta CWD e depois ao lado do exe)
    let rel = path.trim_start_matches('/');
    let mut bases: Vec<std::path::PathBuf> = vec![std::path::PathBuf::from("web/dist")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            bases.push(dir.join("web/dist"));
            bases.push(dir.join("../../web/dist"));
        }
    }
    let mut file_path = std::path::PathBuf::from("web/dist/index.html");
    for base in &bases {
        let cand = base.join(rel);
        if !rel.is_empty() && cand.is_file() {
            file_path = cand;
            break;
        }
        let idx = base.join("index.html");
        if idx.is_file() {
            file_path = idx;
        }
    }
    match std::fs::read(&file_path) {
        Ok(bytes) => {
            let ct = match file_path.extension().and_then(|e| e.to_str()).unwrap_or("") {
                "html" => "text/html; charset=utf-8",
                "js" => "application/javascript; charset=utf-8",
                "css" => "text/css; charset=utf-8",
                "svg" => "image/svg+xml",
                "png" => "image/png",
                "json" => "application/json",
                "woff2" => "font/woff2",
                "woff" => "font/woff",
                "wav" => "audio/wav",
                _ => "application/octet-stream",
            };
            ([(axum::http::header::CONTENT_TYPE, ct)], bytes).into_response()
        }
        Err(_) => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

async fn agent_runs(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let runs = state.run_registry.list();
    Json(json!({"runs": runs, "total": runs.len()})).into_response()
}

async fn agent_runs_stream(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures_util::stream;
    let reg = state.run_registry.clone();
    let s = stream::unfold(0u64, move |n| {
        let reg = reg.clone();
        async move {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            let runs = reg.list();
            let data = json!({"type":"runs","n":n,"total":runs.len(),"runs":runs}).to_string();
            Some((
                Ok::<_, std::convert::Infallible>(Event::default().event("runs").data(data)),
                n + 1,
            ))
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

async fn agent_run(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<AgentRunBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let cfg = state.active_cfg();
    let agent_id = body.agent.unwrap_or_else(|| "developer".to_string());
    let mode = match body.mode.as_deref().unwrap_or("build") {
        "plan" => aoryu_agent::r#loop::AgentMode::Plan,
        "review" => aoryu_agent::r#loop::AgentMode::Review,
        "debug" => aoryu_agent::r#loop::AgentMode::Debug,
        _ => aoryu_agent::r#loop::AgentMode::Build,
    };
    let profile = match AgentRegistry::load_effective().get(&agent_id).cloned() {
        Some(p) => p,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":"agente não encontrado"})),
            )
                .into_response()
        }
    };
    let instance = resolve_instance(&cfg, body.provider.as_deref()).cloned();
    let Some(instance) = instance else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"nenhuma conta configurada"})),
        )
            .into_response();
    };
    let model_id = body
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"modelo não definido"})),
        )
            .into_response();
    }
    let creds = match CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":e.to_string()})),
            )
                .into_response()
        }
    };
    let gateway =
        aoryu_providers::ApiGateway::new(cfg.clone(), creds).with_catalog(state.catalog.clone());
    struct Exec {
        gateway: aoryu_providers::ApiGateway,
        instance: aoryu_core::ProviderInstance,
    }
    #[async_trait::async_trait]
    impl aoryu_agent::r#loop::ChatExecutor for Exec {
        async fn chat(
            &self,
            req: &aoryu_core::ChatRequest,
        ) -> aoryu_core::Result<aoryu_core::ChatResponse> {
            self.gateway.chat(&self.instance, req).await
        }
    }
    let exec = Exec {
        gateway,
        instance: instance.clone(),
    };
    let mut tool_ctx = aoryu_agent::tools::ToolContext::new(
        std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
    );
    tool_ctx.allow_external_network = cfg.security.allow_external_network;
    if body.yes.unwrap_or(false) {
        tool_ctx.approval_required = false;
    } else {
        tool_ctx.approval_required = false; /* API mode: sem stdin */
    }
    let prior = if let Some(sid) = &body.session {
        aoryu_core::session::load(sid)
            .map(|s| s.messages)
            .unwrap_or_default()
    } else {
        vec![]
    };
    // fonte unica: persiste no core e espelha no registry em memoria (SSE)
    let mut core_run = aoryu_core::agent_runs::AgentRun::new(
        agent_id.clone(),
        profile.name.clone(),
        body.message.clone(),
        body.mode.clone().unwrap_or_else(|| "build".into()),
        instance.provider.clone(),
        model_id.clone(),
    );
    core_run.session_id = body.session.clone();
    core_run.status = aoryu_core::agent_runs::AgentRunStatus::Running;
    core_run.started_at = Some(core_run.updated_at.clone());
    let _ = aoryu_core::agent_runs::save(&core_run);
    let _ = aoryu_core::agent_runs::append_event(
        &core_run.run_id,
        "start",
        "run started",
        serde_json::json!({"agent":agent_id,"model":model_id}),
    );
    let run_id = core_run.run_id.clone();
    let mut run_rec = aoryu_agent::run::AgentRunRecord::new(&agent_id, &body.message);
    run_rec.run_id = run_id.clone();
    run_rec.mark_running();
    state.run_registry.push(run_rec);

    let result = aoryu_agent::r#loop::run_agent_loop(
        &exec,
        &profile,
        &model_id,
        &tool_ctx,
        mode,
        body.message.clone(),
        None,
        prior,
        None,
        None,
    )
    .await;
    match result {
        Ok(r) => {
            state.run_registry.update(&run_id, |rec| {
                rec.mark_completed(
                    r.final_text.chars().take(500).collect(),
                    r.steps,
                    r.tool_calls_made.clone(),
                )
            });
            let _ = aoryu_core::agent_runs::update_status(
                &run_id,
                aoryu_core::agent_runs::AgentRunStatus::Completed,
                Some(r.final_text.chars().take(500).collect()),
                None,
            );
            let _ = aoryu_core::agent_runs::append_event(
                &run_id,
                "completed",
                "run completed",
                serde_json::json!({"steps":r.steps}),
            );
            if let Some(sid) = &body.session {
                let mut sess = aoryu_core::session::load(sid).unwrap_or_else(|_| {
                    aoryu_core::session::Session::new(
                        sid.clone(),
                        instance.provider.clone(),
                        model_id.clone(),
                    )
                });
                sess.push(aoryu_core::ChatMessage::user(body.message));
                sess.push(aoryu_core::ChatMessage::assistant(r.final_text.clone()));
                sess.provider_id = instance.provider.clone();
                sess.model_id = model_id.clone();
                let _ = aoryu_core::session::save(&sess);
            }
            Json(json!({"run_id": run_id, "status":"completed", "text": r.final_text, "steps": r.steps, "tool_calls": r.tool_calls_made, "model": model_id, "provider": instance.provider})).into_response()
        }
        Err(e) => {
            let msg = aoryu_core::sanitize(&e.to_string(), 500);
            state
                .run_registry
                .update(&run_id, |rec| rec.mark_failed(msg.clone()));
            let _ = aoryu_core::agent_runs::update_status(
                &run_id,
                aoryu_core::agent_runs::AgentRunStatus::Failed,
                None,
                Some(msg.clone()),
            );
            let _ = aoryu_core::agent_runs::append_event(
                &run_id,
                "failed",
                "run failed",
                serde_json::json!({"error":msg}),
            );
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"run_id": run_id, "status":"failed", "error": msg})),
            )
                .into_response()
        }
    }
}

/// SSE streaming do agent loop (eventos de tool + resposta final).
async fn agent_run_stream(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<AgentRunBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let cfg = state.active_cfg();
    let agent_id = body.agent.unwrap_or_else(|| "developer".to_string());
    let mode = match body.mode.as_deref().unwrap_or("build") {
        "plan" => aoryu_agent::r#loop::AgentMode::Plan,
        "review" => aoryu_agent::r#loop::AgentMode::Review,
        "debug" => aoryu_agent::r#loop::AgentMode::Debug,
        _ => aoryu_agent::r#loop::AgentMode::Build,
    };
    let profile = match AgentRegistry::load_effective().get(&agent_id).cloned() {
        Some(p) => p,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":"agente não encontrado"})),
            )
                .into_response()
        }
    };
    let instance = match resolve_instance(&cfg, body.provider.as_deref()).cloned() {
        Some(i) => i,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":"nenhuma conta configurada"})),
            )
                .into_response()
        }
    };
    let model_id = body
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"modelo não definido"})),
        )
            .into_response();
    }
    let creds = match CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":e.to_string()})),
            )
                .into_response()
        }
    };
    let gateway =
        aoryu_providers::ApiGateway::new(cfg.clone(), creds).with_catalog(state.catalog.clone());
    struct Exec {
        gateway: aoryu_providers::ApiGateway,
        instance: aoryu_core::ProviderInstance,
    }
    #[async_trait::async_trait]
    impl aoryu_agent::r#loop::ChatExecutor for Exec {
        async fn chat(
            &self,
            req: &aoryu_core::ChatRequest,
        ) -> aoryu_core::Result<aoryu_core::ChatResponse> {
            self.gateway.chat(&self.instance, req).await
        }
    }
    let exec = Exec {
        gateway,
        instance: instance.clone(),
    };
    let mut tool_ctx = aoryu_agent::tools::ToolContext::new(
        std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
    );
    tool_ctx.allow_external_network = cfg.security.allow_external_network;
    tool_ctx.approval_required = false; // API/web sem stdin
    let prior = if let Some(sid) = &body.session {
        aoryu_core::session::load(sid)
            .map(|s| s.messages)
            .unwrap_or_default()
    } else {
        vec![]
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<
        Result<axum::response::sse::Event, std::convert::Infallible>,
    >(128);
    let msg = body.message.clone();
    let session_id = body.session.clone();
    let run_registry = state.run_registry.clone();
    let mut core_run = aoryu_core::agent_runs::AgentRun::new(
        agent_id.clone(),
        profile.name.clone(),
        msg.clone(),
        body.mode.clone().unwrap_or_else(|| "build".into()),
        instance.provider.clone(),
        model_id.clone(),
    );
    core_run.session_id = session_id.clone();
    core_run.status = aoryu_core::agent_runs::AgentRunStatus::Running;
    core_run.started_at = Some(core_run.updated_at.clone());
    let _ = aoryu_core::agent_runs::save(&core_run);
    let _ = aoryu_core::agent_runs::append_event(
        &core_run.run_id,
        "start",
        "run started",
        serde_json::json!({"agent":agent_id}),
    );
    let run_id = core_run.run_id.clone();
    let mut run_rec = aoryu_agent::run::AgentRunRecord::new(&agent_id, &msg);
    run_rec.run_id = run_id.clone();
    run_rec.mark_running();
    run_registry.push(run_rec);
    let run_agent_id = agent_id.clone();
    tokio::spawn(async move {
        let tx_evt = tx.clone();
        let on: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(move |s: &str| {
            let _ = tx_evt.blocking_send(Ok(axum::response::sse::Event::default()
                .data(json!({"type":"tool","event":s}).to_string())));
        });
        let _ = tx
            .send(Ok(axum::response::sse::Event::default().data(
                json!({"type":"start","run_id":run_id,"model":model_id,"agent":run_agent_id})
                    .to_string(),
            )))
            .await;
        let result = aoryu_agent::r#loop::run_agent_loop(
            &exec,
            &profile,
            &model_id,
            &tool_ctx,
            mode,
            msg.clone(),
            None,
            prior,
            Some(on.as_ref()),
            None,
        )
        .await;
        match result {
            Ok(r) => {
                if let Some(sid) = &session_id {
                    let mut sess = aoryu_core::session::load(sid).unwrap_or_else(|_| {
                        aoryu_core::session::Session::new(
                            sid.clone(),
                            instance.provider.clone(),
                            model_id.clone(),
                        )
                    });
                    sess.push(aoryu_core::ChatMessage::user(msg));
                    sess.push(aoryu_core::ChatMessage::assistant(r.final_text.clone()));
                    sess.provider_id = instance.provider.clone();
                    sess.model_id = model_id.clone();
                    let _ = aoryu_core::session::save(&sess);
                }
                run_registry.update(&run_id, |rec| {
                    rec.mark_completed(
                        r.final_text.chars().take(500).collect(),
                        r.steps,
                        r.tool_calls_made.clone(),
                    )
                });
                let _ = aoryu_core::agent_runs::update_status(
                    &run_id,
                    aoryu_core::agent_runs::AgentRunStatus::Completed,
                    Some(r.final_text.chars().take(500).collect()),
                    None,
                );
                let _ = aoryu_core::agent_runs::append_event(
                    &run_id,
                    "completed",
                    "run completed",
                    serde_json::json!({"steps":r.steps}),
                );
                let _ = tx.send(Ok(axum::response::sse::Event::default().data(json!({"type":"final","run_id":run_id,"status":"completed","text":r.final_text,"steps":r.steps,"tool_calls":r.tool_calls_made}).to_string()))).await;
            }
            Err(e) => {
                let msg = aoryu_core::sanitize(&e.to_string(), 500);
                run_registry.update(&run_id, |rec| rec.mark_failed(msg.clone()));
                let _ = aoryu_core::agent_runs::update_status(
                    &run_id,
                    aoryu_core::agent_runs::AgentRunStatus::Failed,
                    None,
                    Some(msg.clone()),
                );
                let _ = aoryu_core::agent_runs::append_event(
                    &run_id,
                    "failed",
                    "run failed",
                    serde_json::json!({"error":msg}),
                );
                let _ = tx
                    .send(Ok(axum::response::sse::Event::default().data(
                        json!({"type":"error","run_id":run_id,"status":"failed","message":msg})
                            .to_string(),
                    )))
                    .await;
            }
        }
        let _ = tx
            .send(Ok(axum::response::sse::Event::default().data("[DONE]")))
            .await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    axum::response::Sse::new(stream).into_response()
}

fn parse_agent_mode(mode: Option<&str>) -> aoryu_agent::r#loop::AgentMode {
    match mode.unwrap_or("build") {
        "plan" => aoryu_agent::r#loop::AgentMode::Plan,
        "review" => aoryu_agent::r#loop::AgentMode::Review,
        "debug" => aoryu_agent::r#loop::AgentMode::Debug,
        _ => aoryu_agent::r#loop::AgentMode::Build,
    }
}

/// Executor de chat concreto do daemon (gateway + instância de provedor).
struct DaemonExec {
    gateway: aoryu_providers::ApiGateway,
    instance: aoryu_core::ProviderInstance,
}

#[async_trait::async_trait]
impl aoryu_agent::r#loop::ChatExecutor for DaemonExec {
    async fn chat(
        &self,
        req: &aoryu_core::ChatRequest,
    ) -> aoryu_core::Result<aoryu_core::ChatResponse> {
        self.gateway.chat(&self.instance, req).await
    }
}

/// Roda um agente (perfil) no contexto do daemon e devolve o resultado do loop.
async fn daemon_run_agent(
    state: &Arc<DaemonState>,
    profile: &aoryu_agent::agents::AgentProfile,
    provider: Option<&str>,
    model: Option<&str>,
    mode: aoryu_agent::r#loop::AgentMode,
    prompt: String,
    context_note: Option<String>,
) -> Result<aoryu_agent::r#loop::AgentRunResult, String> {
    let cfg = state.active_cfg();
    let instance = resolve_instance(&cfg, provider)
        .cloned()
        .ok_or_else(|| "nenhuma conta configurada".to_string())?;
    let model_id = model
        .filter(|m| !m.is_empty())
        .map(|m| m.to_string())
        .unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() {
        return Err("modelo não definido".to_string());
    }
    let creds = CredentialManager::new().map_err(|e| e.to_string())?;
    let gateway =
        aoryu_providers::ApiGateway::new(cfg.clone(), creds).with_catalog(state.catalog.clone());
    let exec = DaemonExec { gateway, instance };
    let mut tool_ctx = aoryu_agent::tools::ToolContext::new(
        std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
    );
    tool_ctx.allow_external_network = cfg.security.allow_external_network;
    tool_ctx.approval_required = false; // API/web sem stdin
    aoryu_agent::r#loop::run_agent_loop(
        &exec,
        profile,
        &model_id,
        &tool_ctx,
        mode,
        prompt,
        context_note,
        vec![],
        None,
        None,
    )
    .await
    .map_err(|e| aoryu_core::sanitize(&e.to_string(), 500))
}

#[derive(Deserialize)]
pub struct AgentTeamBody {
    pub task: String,
    #[serde(default)]
    pub agents: Vec<String>,
    #[serde(default)]
    pub count: Option<usize>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

/// Time/swarm: roda vários agentes em paralelo no mesmo objetivo.
async fn agent_runs_list() -> impl axum::response::IntoResponse {
    match aoryu_core::agent_runs::list(100) {
        Ok(runs) => (
            axum::http::StatusCode::OK,
            axum::Json(serde_json::json!({"runs": runs})),
        )
            .into_response(),
        Err(e) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn agent_run_info(
    axum::extract::Path(id): axum::extract::Path<String>,
) -> impl axum::response::IntoResponse {
    match aoryu_core::agent_runs::load(&id) {
        Ok(run) => {
            let events = aoryu_core::agent_runs::read_events(&run.run_id, 100).unwrap_or_default();
            (
                axum::http::StatusCode::OK,
                axum::Json(serde_json::json!({"run": run, "events": events})),
            )
                .into_response()
        }
        Err(e) => (
            axum::http::StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn agent_run_events_stream(
    axum::extract::Path(id): axum::extract::Path<String>,
) -> impl axum::response::IntoResponse {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures_util::stream;
    let run = match aoryu_core::agent_runs::load(&id) {
        Ok(r) => r,
        Err(e) => {
            return (
                axum::http::StatusCode::NOT_FOUND,
                axum::Json(serde_json::json!({"error":e.to_string()})),
            )
                .into_response()
        }
    };
    let run_id = run.run_id.clone();
    let st = stream::unfold((0usize, false), move |(pos, done)| {
        let rid = run_id.clone();
        async move {
            if done {
                return None;
            }
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            let events = aoryu_core::agent_runs::read_events(&rid, 1000).unwrap_or_default();
            let mut new_pos = pos;
            let mut buf = String::new();
            if events.len() > pos {
                for ev in events.iter().skip(pos) {
                    if let Ok(j) = serde_json::to_string(ev) {
                        buf.push_str(&format!("data: {j}\n\n"));
                    }
                }
                new_pos = events.len();
            }
            let terminal = aoryu_core::agent_runs::load(&rid)
                .map(|r| r.status.is_terminal())
                .unwrap_or(false);
            let msg = if buf.is_empty() {
                Event::default().comment("tick")
            } else {
                Event::default().data(buf.trim_end().to_string())
            };
            Some((
                Ok::<Event, std::convert::Infallible>(msg),
                (new_pos, terminal),
            ))
        }
    });
    Sse::new(st)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn agent_run_cancel(
    axum::extract::Path(id): axum::extract::Path<String>,
) -> impl axum::response::IntoResponse {
    match aoryu_core::agent_runs::request_cancel(&id) {
        Ok(run) => (
            axum::http::StatusCode::OK,
            axum::Json(serde_json::json!({"ok":true,"run":run})),
        )
            .into_response(),
        Err(e) => (
            axum::http::StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({"error":e.to_string()})),
        )
            .into_response(),
    }
}

async fn agent_team(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<AgentTeamBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let task = body.task.trim().to_string();
    if task.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"task obrigatória"})),
        )
            .into_response();
    }
    let reg = AgentRegistry::load_effective();
    let mode = parse_agent_mode(body.mode.as_deref());
    let count = body.count.unwrap_or(5).clamp(1, 50);
    let selected: Vec<aoryu_agent::agents::AgentProfile> = if !body.agents.is_empty() {
        body.agents
            .iter()
            .filter_map(|id| reg.get(id.trim()).cloned())
            .collect()
    } else {
        reg.list().iter().take(count).cloned().collect()
    };
    if selected.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"nenhum agente selecionado"})),
        )
            .into_response();
    }
    let total = selected.len();
    let provider = body.provider.clone();
    let model = body.model.clone();
    let task_c = task.clone();
    let mut join_set = tokio::task::JoinSet::new();
    for (idx, profile) in selected.into_iter().enumerate() {
        let st = state.clone();
        let task2 = task_c.clone();
        let provider2 = provider.clone();
        let model2 = model.clone();
        let agent_num = idx + 1;
        let prompt = format!(
            "Você é o agente '{}' ({}) em um time de {} agentes trabalhando em paralelo.\nObjetivo do time: {}\n\nSua responsabilidade: atue conforme seu papel ({}). Seja objetivo e entregue um resultado concreto. Ao final, traga um resumo curto do que fez/encontrou.",
            profile.id, profile.name, total, task2, profile.role
        );
        join_set.spawn(async move {
            let res = daemon_run_agent(
                &st,
                &profile,
                provider2.as_deref(),
                model2.as_deref(),
                mode,
                prompt,
                None,
            )
            .await;
            (agent_num, total, profile.id, profile.name, res)
        });
    }
    let mut reports: Vec<serde_json::Value> = Vec::new();
    while let Some(joined) = join_set.join_next().await {
        if let Ok((agent_num, total, id, name, res)) = joined {
            match res {
                Ok(r) => reports.push(json!({
                    "agent": id, "name": name, "ok": true, "index": agent_num, "total": total,
                    "summary": r.final_text, "steps": r.steps, "tool_calls": r.tool_calls_made
                })),
                Err(e) => reports.push(json!({
                    "agent": id, "name": name, "ok": false, "index": agent_num, "total": total,
                    "error": e
                })),
            }
        }
    }
    reports.sort_by_key(|r| r["index"].as_u64().unwrap_or(0));
    Json(json!({"task": task, "total": reports.len(), "reports": reports})).into_response()
}

#[derive(Deserialize)]
pub struct AgentPlanBody {
    pub goal: String,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    /// Subtarefas customizadas (opcional). Sem isso usa o plano padrão do Orchestrator.
    #[serde(default)]
    pub subtasks: Option<Vec<aoryu_agent::orchestrator::SubTask>>,
}

/// Plano multi-agente: valida dependências/conflitos e executa em ordem topológica.
async fn agent_plan(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<AgentPlanBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let goal = body.goal.trim().to_string();
    if goal.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"goal obrigatório"})),
        )
            .into_response();
    }
    let reg = AgentRegistry::load_effective();
    let orch = aoryu_agent::orchestrator::Orchestrator::new(
        reg.clone(),
        state.config.agents.max_concurrent,
    );
    let plan = match body.subtasks {
        Some(subtasks) if !subtasks.is_empty() => aoryu_agent::orchestrator::TaskPlan {
            goal: goal.clone(),
            subtasks,
        },
        _ => orch.default_feature_plan(&goal),
    };
    if let Err(e) = orch.validate_plan(&plan) {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response();
    }
    let order = match orch.execution_order(&plan) {
        Ok(o) => o,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    };
    let mode = parse_agent_mode(body.mode.as_deref());
    let mut summaries: Vec<String> = Vec::new();
    let mut reports: Vec<serde_json::Value> = Vec::new();
    for subtask_id in &order {
        let st = plan.subtasks.iter().find(|s| &s.id == subtask_id).unwrap();
        let Some(profile) = reg.get(&st.agent_id).cloned() else {
            reports.push(json!({"subtask": st.id, "agent": st.agent_id, "ok": false, "error": "agente desconhecido"}));
            continue;
        };
        let context_note = if summaries.is_empty() {
            None
        } else {
            Some(format!(
                "Resultados das etapas anteriores:\n{}",
                summaries.join("\n\n")
            ))
        };
        match daemon_run_agent(
            &state,
            &profile,
            body.provider.as_deref(),
            body.model.as_deref(),
            mode,
            st.prompt.clone(),
            context_note,
        )
        .await
        {
            Ok(r) => {
                summaries.push(format!(
                    "[{} via {}] {}",
                    st.id,
                    st.agent_id,
                    r.final_text.chars().take(1500).collect::<String>()
                ));
                reports.push(json!({
                    "subtask": st.id, "agent": st.agent_id, "ok": true,
                    "summary": r.final_text, "steps": r.steps, "tool_calls": r.tool_calls_made
                }));
            }
            Err(e) => reports
                .push(json!({"subtask": st.id, "agent": st.agent_id, "ok": false, "error": e})),
        }
    }
    Json(json!({"goal": goal, "order": order, "reports": reports})).into_response()
}

/// SSE streaming de chat (texto deltas). Base para interface web.
async fn chat_stream(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<ChatRequestBody>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let cfg = state.active_cfg();
    let instance = match resolve_instance(&cfg, body.provider.as_deref()).cloned() {
        Some(i) => i,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error":"nenhuma conta configurada"})),
            )
                .into_response()
        }
    };
    let model_id = body
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.models.default_model.clone());
    if model_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"modelo não definido"})),
        )
            .into_response();
    }
    let creds = match CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":e.to_string()})),
            )
                .into_response()
        }
    };
    let gateway = aoryu_providers::ApiGateway::new(cfg, creds).with_catalog(state.catalog.clone());
    let req = aoryu_core::ChatRequest::new(
        model_id.clone(),
        vec![aoryu_core::ChatMessage::user(body.message)],
    );
    let (tx, rx) = tokio::sync::mpsc::channel::<
        Result<axum::response::sse::Event, std::convert::Infallible>,
    >(64);
    tokio::spawn(async move {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let tx2 = tx.clone();
        let res = gateway
            .chat_stream_cb(&instance, &req, &cancel, &move |ev| {
                let data = match &ev {
                    aoryu_core::StreamEvent::TextDelta { text } => {
                        json!({"type":"text","text":text}).to_string()
                    }
                    aoryu_core::StreamEvent::ThinkingDelta { text } => {
                        json!({"type":"thinking","text":text}).to_string()
                    }
                    aoryu_core::StreamEvent::Done { finish_reason } => {
                        json!({"type":"done","finish_reason":finish_reason}).to_string()
                    }
                    aoryu_core::StreamEvent::Error { message } => {
                        json!({"type":"error","message":message}).to_string()
                    }
                    aoryu_core::StreamEvent::Usage { usage } => {
                        json!({"type":"usage","usage":usage}).to_string()
                    }
                    aoryu_core::StreamEvent::ToolCallDelta { delta } => {
                        json!({"type":"tool_delta","delta":delta}).to_string()
                    }
                    aoryu_core::StreamEvent::Event { kind, message } => {
                        json!({"type":"event","kind":kind,"message":message}).to_string()
                    }
                };
                let _ = tx2.blocking_send(Ok(axum::response::sse::Event::default().data(data)));
                true
            })
            .await;
        if let Err(e) = res {
            let _ = tx
                .send(Ok(axum::response::sse::Event::default().data(
                    json!({"type":"error","message":e.to_string()}).to_string(),
                )))
                .await;
        }
        let _ = tx
            .send(Ok(axum::response::sse::Event::default().data("[DONE]")))
            .await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    axum::response::Sse::new(stream).into_response()
}

pub async fn serve(state: DaemonState) -> anyhow::Result<()> {
    let host = state.config.daemon.host.clone();
    let port = state.config.daemon.port;
    // Segurança: recusa bind fora de loopback sem token configurado.
    let is_loopback = host == "127.0.0.1" || host == "::1" || host == "localhost";
    if !is_loopback
        && state
            .config
            .daemon
            .token
            .as_deref()
            .map(|t| t.is_empty())
            .unwrap_or(true)
    {
        anyhow::bail!("daemon: host não-loopback exige token configurado em [daemon].token");
    }
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(%addr, "AORYU daemon escutando");
    let shutdown = state.shutdown.clone();
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(async move {
            shutdown.notified().await;
        })
        .await?;
    Ok(())
}
