use aoryu_runtime::{format_chat, generate_stream, ChatMessage, GenParams, InferenceSession, LlamaModel};
use axum::{
    extract::{Path, State},
    http::{Method, StatusCode},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use tower_http::cors::{Any, CorsLayer};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use std::{convert::Infallible, sync::{atomic::{AtomicU64, AtomicUsize, Ordering}, Arc}, time::{SystemTime, UNIX_EPOCH}};

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests_total: AtomicU64,
    pub active_requests: AtomicUsize,
    pub generated_tokens_total: AtomicU64,
    pub errors_total: AtomicU64,
}

impl Metrics {
    fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "requests_total": self.requests_total.load(Ordering::Relaxed),
            "active_requests": self.active_requests.load(Ordering::Relaxed),
            "generated_tokens_total": self.generated_tokens_total.load(Ordering::Relaxed),
            "errors_total": self.errors_total.load(Ordering::Relaxed),
        })
    }
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub name: String,
    pub arch: String,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub loaded: bool,
    pub device: String,
}

#[derive(Clone)]
pub struct AppState {
    pub tx: tokio::sync::mpsc::Sender<InferJob>,
    pub model_name: String,
    pub chat_template: Option<String>,
    pub metrics: Arc<Metrics>,
    pub model_info: ModelInfo,
    pub model: Arc<LlamaModel>,
}

struct RequestGuard(Arc<Metrics>);
impl RequestGuard {
    fn new(metrics: Arc<Metrics>) -> Self {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        metrics.active_requests.fetch_add(1, Ordering::Relaxed);
        Self(metrics)
    }
}
impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.0.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct InferJob {
    pub prompt: String,
    pub params: GenParams,
    pub stream_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    pub resp_tx: tokio::sync::oneshot::Sender<Result<aoryu_runtime::GenerateResult, String>>,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ApiMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopValue>,
    #[serde(default)]
    pub tools: Option<Vec<ApiTool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
pub enum StopValue { One(String), Many(Vec<String>) }
impl StopValue { fn into_vec(self) -> Vec<String> { match self { StopValue::One(s)=>vec![s], StopValue::Many(v)=>v } } }

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ApiFunctionCall { pub name: String, pub arguments: String }
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ApiToolCall { #[serde(default)] pub id: String, #[serde(rename="type", default="default_tool_type")] pub kind: String, pub function: ApiFunctionCall }
fn default_tool_type() -> String { "function".into() }
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ApiMessage {
    pub role: String,
    #[serde(default)] pub content: Option<serde_json::Value>,
    #[serde(default)] pub tool_calls: Option<Vec<ApiToolCall>>,
    #[serde(default)] pub tool_call_id: Option<String>,
    #[serde(default)] pub name: Option<String>,
}
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ApiToolFunction { pub name: String, #[serde(default)] pub description: Option<String>, #[serde(default)] pub parameters: Option<serde_json::Value> }
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ApiTool { #[serde(rename="type", default="default_tool_type")] pub kind: String, pub function: ApiToolFunction }

#[derive(Debug, Serialize)]
struct ChatCompletionResponse { id: String, object: String, created: u64, model: String, choices: Vec<Choice>, usage: Usage }
#[derive(Debug, Serialize)]
struct Choice { index: usize, message: ApiMessage, finish_reason: String }
#[derive(Debug, Serialize)]
struct Usage { prompt_tokens: usize, completion_tokens: usize, total_tokens: usize }
#[derive(Debug, Serialize)]
struct StreamChunk { id: String, object: String, created: u64, model: String, choices: Vec<StreamChoice> }
#[derive(Debug, Serialize)]
struct StreamChoice { index: usize, delta: Delta, finish_reason: Option<String> }
#[derive(Debug, Serialize)]
struct Delta { #[serde(skip_serializing_if="Option::is_none")] role: Option<String>, #[serde(skip_serializing_if="Option::is_none")] content: Option<String>, #[serde(skip_serializing_if="Option::is_none")] tool_calls: Option<Vec<ApiToolCall>> }

fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
fn mk_id() -> String { format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()) }
fn content_to_text(content: &Option<serde_json::Value>) -> String {
    match content {
        None => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts { if let Some(t)=p.get("text").and_then(|x|x.as_str()) { out.push_str(t); } else if let Some(t)=p.get("content").and_then(|x|x.as_str()) { out.push_str(t); } }
            out
        }
        Some(v) => v.to_string(),
    }
}
fn to_runtime_messages(messages: &[ApiMessage]) -> Vec<ChatMessage> {
    messages.iter().map(|m| {
        let mut content = content_to_text(&m.content);
        if let Some(tool_calls) = &m.tool_calls { if !tool_calls.is_empty() {
            let calls = tool_calls.iter().map(|tc| serde_json::json!({"id":tc.id,"type":tc.kind,"function":{"name":tc.function.name,"arguments":tc.function.arguments}})).collect::<Vec<_>>();
            if !content.is_empty() { content.push('\n'); }
            content.push_str(&format!("<tool_calls>{}</tool_calls>", serde_json::to_string(&calls).unwrap_or_default()));
        }}
        if m.role == "tool" { let name = m.name.clone().unwrap_or_else(|| "tool".into()); content = format!("<tool_result name=\"{}\">{}</tool_result>", name, content); }
        ChatMessage { role: m.role.clone(), content }
    }).collect()
}
fn build_params(req: &ChatCompletionRequest) -> GenParams {
    let mut stop = req.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
    if !stop.iter().any(|s| s=="<|im_end|>") { stop.push("<|im_end|>".into()); }
    if !stop.iter().any(|s| s=="<|endoftext|>") { stop.push("<|endoftext|>".into()); }
    GenParams { max_tokens: req.max_tokens.unwrap_or(128), temperature: req.temperature.unwrap_or(0.7), top_k: req.top_k.unwrap_or(40), top_p: req.top_p.unwrap_or(0.9), min_p: req.min_p.unwrap_or(0.0), repeat_penalty: req.repeat_penalty.unwrap_or(1.1), repeat_last_n: 64, seed: req.seed.unwrap_or(42), stop, stop_token_ids: vec![] }
}
fn maybe_inject_tools(messages: &mut Vec<ChatMessage>, tools: &Option<Vec<ApiTool>>, tool_choice: &Option<serde_json::Value>) {
    let Some(tools) = tools else { return; }; if tools.is_empty() { return; }
    let tool_json = serde_json::to_string(tools).unwrap_or_default();
    let choice = tool_choice.clone().unwrap_or(serde_json::json!("auto"));
    let sys = format!("You have access to tools. tools={tool_json}. tool_choice={choice}. If you call a tool, respond with <tool_call>{{\"name\":...,\"arguments\":...}}</tool_call>.");
    if let Some(first) = messages.first_mut() { if first.role == "system" { first.content.push_str("\n\n"); first.content.push_str(&sys); return; } }
    messages.insert(0, ChatMessage { role: "system".into(), content: sys });
}
fn parse_tool_calls(text: &str) -> Option<Vec<ApiToolCall>> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = after[..end].trim();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
                let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("tool").to_string();
                let args = v.get("arguments").map(|a| if a.is_string() { a.as_str().unwrap_or("{}").to_string() } else { a.to_string() }).unwrap_or_else(|| "{}".into());
                calls.push(ApiToolCall { id: format!("call_{}", uuid::Uuid::new_v4().simple()), kind: "function".into(), function: ApiFunctionCall { name, arguments: args } });
            }
            rest = &after[end + "</tool_call>".len()..];
        } else { break; }
    }
    if calls.is_empty() { None } else { Some(calls) }
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status":"ok",
        "model": st.model_info.name,
        "loaded": st.model_info.loaded,
        "device": st.model_info.device,
        "arch": st.model_info.arch,
        "n_ctx": st.model_info.n_ctx,
        "n_vocab": st.model_info.n_vocab,
        "n_layer": st.model_info.n_layer,
        "n_embd": st.model_info.n_embd,
        "n_head": st.model_info.n_head,
        "n_head_kv": st.model_info.n_head_kv,
        "n_ff": st.model_info.n_ff
    }))
}
async fn metrics(State(st): State<AppState>) -> impl IntoResponse { Json(st.metrics.snapshot()) }
async fn models(State(st): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({"object":"list","data":[{"id": st.model_name, "object":"model", "owned_by":"aoryu-engine-rs"}]}))
}

async fn chat_completions(State(st): State<AppState>, Json(req): Json<ChatCompletionRequest>) -> axum::response::Response {
    let _req_guard = RequestGuard::new(st.metrics.clone());
    if req.messages.is_empty() {
        st.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error":{"message":"messages must not be empty","type":"invalid_request_error"}}))).into_response();
    }
    let model_name = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let mut msgs = to_runtime_messages(&req.messages);
    maybe_inject_tools(&mut msgs, &req.tools, &req.tool_choice);
    let prompt = format_chat(&msgs, st.chat_template.as_deref(), Some("You are a helpful assistant."));
    let params = build_params(&req);
    let id = mk_id();
    let created = now_unix();

    if req.stream {
        let (stream_tx, mut stream_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let (resp_tx, _resp_rx) = tokio::sync::oneshot::channel();
        let job = InferJob { prompt, params, stream_tx: Some(stream_tx), resp_tx };
        if st.tx.send(job).await.is_err() {
            st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (axum::http::StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response();
        }
        let id2 = id.clone();
        let model_name2 = model_name.clone();
        let event_stream = stream::unfold((stream_rx, false), move |(mut rx, done)| {
            let id3 = id2.clone(); let mn = model_name2.clone();
            async move {
                if done { return None; }
                match rx.recv().await {
                    Some(msg) if msg == "[DONE]" => {
                        let done_chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index:0, delta: Delta{role:None,content:None,tool_calls:None}, finish_reason: Some("stop".into()) }] };
                        let ev = Event::default().data(serde_json::to_string(&done_chunk).unwrap_or_default());
                        Some((Ok::<Event, Infallible>(ev), (rx, true)))
                    }
                    Some(msg) => {
                        let chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index:0, delta: Delta{role:None,content:Some(msg),tool_calls:None}, finish_reason: None }] };
                        Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())), (rx, false)))
                    }
                    None => {
                        let done_chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index:0, delta: Delta{role:None,content:None,tool_calls:None}, finish_reason: Some("stop".into()) }] };
                        Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&done_chunk).unwrap_or_default())), (rx, true)))
                    }
                }
            }
        });
        return Sse::new(event_stream).keep_alive(KeepAlive::default()).into_response();
    }

    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let job = InferJob { prompt, params, stream_tx: None, resp_tx };
    if st.tx.send(job).await.is_err() {
        st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (axum::http::StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response();
    }
    match resp_rx.await {
        Ok(Ok(out)) => { st.metrics.generated_tokens_total.fetch_add(out.tokens.len() as u64, Ordering::Relaxed);
            let tool_calls = parse_tool_calls(&out.text);
            let (content, finish_reason) = if tool_calls.is_some() { (None, "tool_calls".to_string()) } else { (Some(serde_json::Value::String(out.text.clone())), "stop".to_string()) };
            Json(ChatCompletionResponse { id, object: "chat.completion".into(), created, model: model_name, choices: vec![Choice { index:0, message: ApiMessage { role:"assistant".into(), content, tool_calls, tool_call_id: None, name: None }, finish_reason }], usage: Usage { prompt_tokens: out.prompt_tokens, completion_tokens: out.tokens.len(), total_tokens: out.prompt_tokens + out.tokens.len() } }).into_response()
        }
        Ok(Err(e)) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (axum::http::StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e,"type":"engine_error"}}))).into_response() },
        Err(e) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (axum::http::StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string(),"type":"join_error"}}))).into_response() },
    }
}

pub fn router(state: AppState) -> Router {
    let cors = CorsLayer::new().allow_origin(Any).allow_methods([Method::GET, Method::POST, Method::OPTIONS]).allow_headers(Any);
    Router::new()
        .route("/", get(root_info))
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model_by_id))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/messages", post(anthropic_messages))
        .route("/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/responses", post(openai_responses))
        .route("/responses", post(openai_responses))
        .route("/mcp", post(mcp_http))
        .layer(cors)
        .with_state(state)
}

async fn root_info(State(st): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({"name":"aoryu-engine-rs","status":"ok","model":st.model_name,"endpoints":["/health","/metrics","/v1/models","/v1/chat/completions","/v1/completions","/v1/embeddings","/v1/messages","/v1/responses","/mcp"]}))
}
async fn model_by_id(State(st): State<AppState>, Path(_id): Path<String>) -> impl IntoResponse {
    Json(serde_json::json!({"id": st.model_name, "object":"model", "owned_by":"aoryu-engine-rs"}))
}
async fn not_implemented() -> impl IntoResponse {
    (StatusCode::NOT_IMPLEMENTED, Json(serde_json::json!({"error":{"message":"endpoint not implemented in engine-rs yet","type":"not_implemented"}})))
}
#[derive(Debug, Deserialize)]
struct EmbeddingsReq {
    model: Option<String>,
    input: serde_json::Value,
    #[serde(default)]
    encoding_format: Option<String>,
}
fn embeddings_inputs(v: &serde_json::Value) -> Vec<String> {
    match v {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(arr) => arr.iter().map(|x| match x {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        }).collect(),
        _ => vec![],
    }
}
async fn embeddings(State(st): State<AppState>, Json(req): Json<EmbeddingsReq>) -> axum::response::Response {
    let _req_guard = RequestGuard::new(st.metrics.clone());
    let inputs = embeddings_inputs(&req.input);
    if inputs.is_empty() {
        st.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error":{"message":"input must be a string or array of strings","type":"invalid_request_error"}}))).into_response();
    }
    let model_name = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let mut data = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    for (idx, text) in inputs.iter().enumerate() {
        let ids = st.model.tokenizer.encode(text);
        let toks = ids.len().max(1);
        total_tokens += toks;
        let emb = st.model.embed_tokens(&ids);
        data.push(serde_json::json!({"object":"embedding","index":idx,"embedding":emb}));
    }
    Json(serde_json::json!({
        "object":"list",
        "data":data,
        "model":model_name,
        "usage":{"prompt_tokens":total_tokens,"total_tokens":total_tokens}
    })).into_response()
}
#[derive(Debug, Deserialize)]
struct CountTokensReq { #[serde(default)] messages: Vec<serde_json::Value>, #[serde(default)] system: Option<serde_json::Value> }
async fn count_tokens(Json(req): Json<CountTokensReq>) -> impl IntoResponse {
    let mut text = String::new();
    if let Some(s)=req.system { text.push_str(&anthropic_blocks_to_text(&s)); }
    for m in req.messages { if let Some(c)=m.get("content") { text.push_str(&anthropic_blocks_to_text(c)); } }
    let approx = (text.chars().count() / 4).max(1);
    Json(serde_json::json!({"input_tokens": approx}))
}
#[derive(Debug, Deserialize)]
struct CompletionReq { #[serde(default)] model: Option<String>, #[serde(default)] prompt: serde_json::Value, #[serde(default)] max_tokens: Option<usize>, #[serde(default)] temperature: Option<f32>, #[serde(default)] top_p: Option<f32>, #[serde(default)] stop: Option<StopValue> }
async fn completions(State(st): State<AppState>, Json(req): Json<CompletionReq>) -> axum::response::Response {
    let _req_guard = RequestGuard::new(st.metrics.clone());
    let model_name = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let prompt_text = match &req.prompt { serde_json::Value::String(s)=>s.clone(), serde_json::Value::Array(a)=>a.iter().filter_map(|x|x.as_str()).collect::<Vec<_>>().join("\n"), v=>v.to_string() };
    let msgs = vec![ChatMessage { role: "user".into(), content: prompt_text }];
    let prompt = format_chat(&msgs, st.chat_template.as_deref(), Some("You are a helpful assistant."));
    let mut stop = req.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
    if !stop.iter().any(|s| s=="<|im_end|>") { stop.push("<|im_end|>".into()); }
    let params = GenParams { max_tokens: req.max_tokens.unwrap_or(128), temperature: req.temperature.unwrap_or(0.7), top_k: 40, top_p: req.top_p.unwrap_or(0.9), min_p: 0.0, repeat_penalty: 1.1, repeat_last_n: 64, seed: 42, stop, stop_token_ids: vec![] };
    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let job = InferJob { prompt, params, stream_tx: None, resp_tx };
    if st.tx.send(job).await.is_err() { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response(); }
    match resp_rx.await {
        Ok(Ok(out)) => { st.metrics.generated_tokens_total.fetch_add(out.tokens.len() as u64, Ordering::Relaxed); Json(serde_json::json!({"id":mk_id(),"object":"text_completion","created":now_unix(),"model":model_name,"choices":[{"text":out.text,"index":0,"finish_reason":"stop"}],"usage":{"prompt_tokens":out.prompt_tokens,"completion_tokens":out.tokens.len(),"total_tokens":out.prompt_tokens+out.tokens.len()}})).into_response() },
        Ok(Err(e)) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e}}))).into_response() },
        Err(e) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string()}}))).into_response() },
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicRequest { #[serde(default)] model: Option<String>, #[serde(default)] messages: Vec<serde_json::Value>, #[serde(default)] system: Option<serde_json::Value>, #[serde(default)] max_tokens: Option<usize>, #[serde(default)] temperature: Option<f32>, #[serde(default)] top_p: Option<f32>, #[serde(default)] top_k: Option<usize>, #[serde(default)] stream: bool, #[serde(default)] stop_sequences: Option<Vec<String>> }
fn anthropic_blocks_to_text(v: &serde_json::Value) -> String {
    match v { serde_json::Value::String(s)=>s.clone(), serde_json::Value::Array(arr)=>arr.iter().filter_map(|b| match b.get("type").and_then(|x|x.as_str()) { Some("text")=>b.get("text").and_then(|x|x.as_str()).map(|s|s.to_string()), Some("tool_result")=>b.get("content").map(anthropic_blocks_to_text), _=>b.get("text").and_then(|x|x.as_str()).map(|s|s.to_string()) }).collect::<Vec<_>>().join("\n"), _=>content_to_text(&Some(v.clone())) }
}
async fn anthropic_messages(State(st): State<AppState>, Json(req): Json<AnthropicRequest>) -> axum::response::Response {
    let _req_guard = RequestGuard::new(st.metrics.clone());
    if req.messages.is_empty() {
        st.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"type":"error","error":{"type":"invalid_request_error","message":"messages must not be empty"}}))).into_response();
    }
    let model_name = req.model.clone().unwrap_or_else(|| st.model_name.clone());
    let mut msgs: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = &req.system { msgs.push(ChatMessage { role: "system".into(), content: anthropic_blocks_to_text(sys) }); }
    for m in &req.messages { let role = m.get("role").and_then(|x|x.as_str()).unwrap_or("user").to_string(); let content = m.get("content").map(anthropic_blocks_to_text).unwrap_or_default(); msgs.push(ChatMessage { role, content }); }
    let prompt = format_chat(&msgs, st.chat_template.as_deref(), Some("You are a helpful assistant."));
    let mut stop = req.stop_sequences.clone().unwrap_or_default();
    if !stop.iter().any(|s| s=="<|im_end|>") { stop.push("<|im_end|>".into()); }
    let params = GenParams { max_tokens: req.max_tokens.unwrap_or(256), temperature: req.temperature.unwrap_or(0.7), top_k: req.top_k.unwrap_or(40), top_p: req.top_p.unwrap_or(0.9), min_p: 0.0, repeat_penalty: 1.1, repeat_last_n: 64, seed: 42, stop, stop_token_ids: vec![] };
    let id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    if req.stream {
        let (stream_tx, mut stream_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let (resp_tx, _resp_rx) = tokio::sync::oneshot::channel();
        let job = InferJob { prompt, params, stream_tx: Some(stream_tx), resp_tx };
        if st.tx.send(job).await.is_err() { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"type":"error","error":{"type":"api_error","message":"inference worker unavailable"}}))).into_response(); }
        let id2=id.clone(); let mn=model_name.clone();
        let s = stream::unfold((stream_rx, 0u8, 0usize), move |(mut rx, stage, out_tokens)| { let id3=id2.clone(); let mn2=mn.clone(); async move { match stage { 0 => { let ev=Event::default().event("message_start").data(serde_json::json!({"type":"message_start","message":{"id":id3,"type":"message","role":"assistant","model":mn2,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,1u8,out_tokens))) } 1 => { let ev=Event::default().event("content_block_start").data(serde_json::json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,2u8,out_tokens))) } 2 => match rx.recv().await { Some(msg) if msg=="[DONE]" => { let ev=Event::default().event("content_block_stop").data(serde_json::json!({"type":"content_block_stop","index":0}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,3u8,out_tokens))) } Some(msg) => { let ev=Event::default().event("content_block_delta").data(serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":msg}}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,2u8,out_tokens+1))) } None => { let ev=Event::default().event("content_block_stop").data(serde_json::json!({"type":"content_block_stop","index":0}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,3u8,out_tokens))) } }, 3 => { let ev=Event::default().event("message_delta").data(serde_json::json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":out_tokens}}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,4u8,out_tokens))) } 4 => { let ev=Event::default().event("message_stop").data(serde_json::json!({"type":"message_stop"}).to_string()); Some((Ok::<Event,Infallible>(ev),(rx,5u8,out_tokens))) } _ => None } }});
        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
    }
    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    let job = InferJob { prompt, params, stream_tx: None, resp_tx };
    if st.tx.send(job).await.is_err() { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"type":"error","error":{"type":"api_error","message":"inference worker unavailable"}}))).into_response(); }
    match resp_rx.await {
        Ok(Ok(out)) => { st.metrics.generated_tokens_total.fetch_add(out.tokens.len() as u64, Ordering::Relaxed); Json(serde_json::json!({"id":id,"type":"message","role":"assistant","model":model_name,"content":[{"type":"text","text":out.text}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":out.prompt_tokens,"output_tokens":out.tokens.len()}})).into_response() },
        Ok(Err(e)) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"type":"error","error":{"type":"api_error","message":e}}))).into_response() },
        Err(e) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"type":"error","error":{"type":"api_error","message":e.to_string()}}))).into_response() },
    }
}
#[derive(Debug, Deserialize)]
struct ResponsesRequest { #[serde(default)] model: Option<String>, #[serde(default)] input: serde_json::Value, #[serde(default)] instructions: Option<String>, #[serde(default)] stream: bool, #[serde(default)] max_output_tokens: Option<usize>, #[serde(default)] temperature: Option<f32>, #[serde(default)] top_p: Option<f32> }
fn responses_input_to_messages(input: &serde_json::Value, instructions: &Option<String>) -> Vec<ChatMessage> { let mut msgs=Vec::new(); if let Some(inst)=instructions { msgs.push(ChatMessage{role:"system".into(),content:inst.clone()}); } match input { serde_json::Value::String(s)=>msgs.push(ChatMessage{role:"user".into(),content:s.clone()}), serde_json::Value::Array(arr)=>{ for item in arr { let role=item.get("role").and_then(|x|x.as_str()).unwrap_or("user").to_string(); let content=item.get("content").map(anthropic_blocks_to_text).unwrap_or_else(|| item.get("text").and_then(|x|x.as_str()).unwrap_or("").to_string()); msgs.push(ChatMessage{role,content}); } } _=>msgs.push(ChatMessage{role:"user".into(),content:input.to_string()}) } msgs }
async fn openai_responses(State(st): State<AppState>, Json(req): Json<ResponsesRequest>) -> axum::response::Response {
    let _req_guard = RequestGuard::new(st.metrics.clone());
    let model_name=req.model.clone().unwrap_or_else(|| st.model_name.clone()); let msgs=responses_input_to_messages(&req.input,&req.instructions); let prompt=format_chat(&msgs, st.chat_template.as_deref(), Some("You are a helpful assistant."));
    let params=GenParams{ max_tokens:req.max_output_tokens.unwrap_or(256), temperature:req.temperature.unwrap_or(0.7), top_k:40, top_p:req.top_p.unwrap_or(0.9), min_p:0.0, repeat_penalty:1.1, repeat_last_n:64, seed:42, stop:vec!["<|im_end|>".into()], stop_token_ids:vec![] };
    let id=format!("resp_{}", uuid::Uuid::new_v4().simple());
    let (resp_tx, resp_rx)=tokio::sync::oneshot::channel(); let job=InferJob{prompt,params,stream_tx:None,resp_tx}; if st.tx.send(job).await.is_err() { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response(); }
    match resp_rx.await {
        Ok(Ok(out)) => { st.metrics.generated_tokens_total.fetch_add(out.tokens.len() as u64, Ordering::Relaxed); Json(serde_json::json!({"id":id,"object":"response","created_at":now_unix(),"model":model_name,"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":out.text}]}],"usage":{"input_tokens":out.prompt_tokens,"output_tokens":out.tokens.len(),"total_tokens":out.prompt_tokens+out.tokens.len()}})).into_response() },
        Ok(Err(e)) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e}}))).into_response() },
        Err(e) => { st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string()}}))).into_response() },
    }
}
async fn mcp_http(State(st): State<AppState>, Json(req): Json<serde_json::Value>) -> axum::response::Response {
    let _req_guard = RequestGuard::new(st.metrics.clone());
    let method=req.get("method").and_then(|x|x.as_str()).unwrap_or(""); let id=req.get("id").cloned().unwrap_or(serde_json::Value::Null); let params=req.get("params").cloned().unwrap_or(serde_json::json!({}));
    let result = match method {
        "initialize" => serde_json::json!({"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"aoryu-engine-rs","version":env!("CARGO_PKG_VERSION")}}),
        "notifications/initialized" | "ping" => serde_json::json!({}),
        "tools/list" => serde_json::json!({"tools":[{"name":"chat_complete","description":"Generate text with loaded local model","inputSchema":{"type":"object","properties":{"prompt":{"type":"string"},"max_tokens":{"type":"integer"}},"required":["prompt"]}}]}),
        "tools/call" => { let name=params.get("name").and_then(|x|x.as_str()).unwrap_or(""); if name!="chat_complete" { return Json(serde_json::json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"unknown tool"}})).into_response(); } let prompt=params.get("arguments").and_then(|a|a.get("prompt")).and_then(|x|x.as_str()).unwrap_or("").to_string(); let max_tokens=params.get("arguments").and_then(|a|a.get("max_tokens")).and_then(|x|x.as_u64()).unwrap_or(128) as usize; let (resp_tx,resp_rx)=tokio::sync::oneshot::channel(); let job=InferJob{prompt,params:GenParams{max_tokens,temperature:0.7,top_k:40,top_p:0.9,min_p:0.0,repeat_penalty:1.1,repeat_last_n:64,seed:42,stop:vec!["<|im_end|>".into()],stop_token_ids:vec![]},stream_tx:None,resp_tx}; if st.tx.send(job).await.is_err() { return Json(serde_json::json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":"inference worker unavailable"}})).into_response(); } match resp_rx.await { Ok(Ok(out))=>serde_json::json!({"content":[{"type":"text","text":out.text}]}), Ok(Err(e))=>serde_json::json!({"content":[{"type":"text","text":format!("error: {e}")}],"isError":true}), Err(e)=>serde_json::json!({"content":[{"type":"text","text":format!("error: {e}")}],"isError":true}) } }
        _ => return Json(serde_json::json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"method not found"}})).into_response(),
    };
    Json(serde_json::json!({"jsonrpc":"2.0","id":id,"result":result})).into_response()
}

struct ActiveJob {
    session: InferenceSession,
    stream_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    resp_tx: Option<tokio::sync::oneshot::Sender<Result<aoryu_runtime::GenerateResult, String>>>,
}

pub async fn serve(model: Arc<LlamaModel>, model_name: String, addr: &str) -> Result<(), String> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<InferJob>(64);
    let worker_model = model.clone();
    std::thread::spawn(move || {
        let mut active: Vec<ActiveJob> = Vec::new();
        loop {
            // admit new jobs (non-blocking if already running; blocking if idle)
            if active.is_empty() {
                match rx.blocking_recv() {
                    Some(job) => {
                        match InferenceSession::new(worker_model.clone(), &job.prompt, job.params) {
                            Ok(session) => active.push(ActiveJob { session, stream_tx: job.stream_tx, resp_tx: Some(job.resp_tx) }),
                            Err(e) => { let _ = job.resp_tx.send(Err(e.to_string())); }
                        }
                    }
                    None => break,
                }
            }
            while let Ok(job) = rx.try_recv() {
                match InferenceSession::new(worker_model.clone(), &job.prompt, job.params) {
                    Ok(session) => active.push(ActiveJob { session, stream_tx: job.stream_tx, resp_tx: Some(job.resp_tx) }),
                    Err(e) => { let _ = job.resp_tx.send(Err(e.to_string())); }
                }
            }

            // round-robin token stepping (basic token-level batching across requests)
            let mut i = 0usize;
            while i < active.len() {
                let step = active[i].session.step();
                match step {
                    Ok(Some(piece)) => {
                        if let Some(tx) = &active[i].stream_tx { let _ = tx.send(piece); }
                        i += 1;
                    }
                    Ok(None) => {
                        let mut job = active.remove(i);
                        if let Some(tx) = &job.stream_tx { let _ = tx.send("[DONE]".into()); }
                        if let Some(resp_tx) = job.resp_tx.take() {
                            let _ = resp_tx.send(Ok(aoryu_runtime::GenerateResult {
                                text: job.session.text().to_string(),
                                tokens: vec![0; job.session.output_tokens()],
                                prompt_tokens: job.session.prompt_tokens(),
                                prefill_ms: 0,
                                decode_ms: 0,
                                ttft_ms: 0,
                            }));
                        }
                    }
                    Err(e) => {
                        let mut job = active.remove(i);
                        if let Some(tx) = &job.stream_tx { let _ = tx.send("[DONE]".into()); }
                        if let Some(resp_tx) = job.resp_tx.take() { let _ = resp_tx.send(Err(e.to_string())); }
                    }
                }
            }
        }
    });

    let chat_template = model.chat_template().map(|s| s.to_string());
    let model_info = ModelInfo {
        name: model_name.clone(),
        arch: model.arch().to_string(),
        n_ctx: model.n_ctx(),
        n_vocab: model.n_vocab(),
        n_layer: model.n_layer(),
        n_embd: model.n_embd(),
        n_head: model.n_head(),
        n_head_kv: model.n_head_kv(),
        n_ff: model.n_ff(),
        loaded: true,
        device: "cpu".to_string(),
    };
    let app = router(AppState { tx, model_name: model_name.clone(), chat_template, metrics: Arc::new(Metrics::default()), model_info, model: model.clone() });
    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|e| e.to_string())?;
    axum::serve(listener, app).await.map_err(|e| e.to_string())
}
