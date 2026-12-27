use aoryu_runtime::{format_chat, generate_stream, ChatMessage, GenParams, InferenceSession, LlamaModel};
use axum::{
    extract::State,
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use std::{convert::Infallible, sync::Arc, time::{SystemTime, UNIX_EPOCH}};

#[derive(Clone)]
pub struct AppState {
    pub tx: tokio::sync::mpsc::Sender<InferJob>,
    pub model_name: String,
    pub chat_template: Option<String>,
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

async fn health() -> impl IntoResponse { Json(serde_json::json!({"status":"ok"})) }
async fn models(State(st): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({"object":"list","data":[{"id": st.model_name, "object":"model", "owned_by":"aoryu-engine-rs"}]}))
}

async fn chat_completions(State(st): State<AppState>, Json(req): Json<ChatCompletionRequest>) -> axum::response::Response {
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
            return (axum::http::StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response();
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
        return (axum::http::StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response();
    }
    match resp_rx.await {
        Ok(Ok(out)) => {
            let tool_calls = parse_tool_calls(&out.text);
            let (content, finish_reason) = if tool_calls.is_some() { (None, "tool_calls".to_string()) } else { (Some(serde_json::Value::String(out.text.clone())), "stop".to_string()) };
            Json(ChatCompletionResponse { id, object: "chat.completion".into(), created, model: model_name, choices: vec![Choice { index:0, message: ApiMessage { role:"assistant".into(), content, tool_calls, tool_call_id: None, name: None }, finish_reason }], usage: Usage { prompt_tokens: out.prompt_tokens, completion_tokens: out.tokens.len(), total_tokens: out.prompt_tokens + out.tokens.len() } }).into_response()
        }
        Ok(Err(e)) => (axum::http::StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e,"type":"engine_error"}}))).into_response(),
        Err(e) => (axum::http::StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string(),"type":"join_error"}}))).into_response(),
    }
}

pub fn router(state: AppState) -> Router {
    Router::new().route("/health", get(health)).route("/v1/health", get(health)).route("/v1/models", get(models)).route("/v1/chat/completions", post(chat_completions)).with_state(state)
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
    let app = router(AppState { tx, model_name, chat_template });
    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|e| e.to_string())?;
    axum::serve(listener, app).await.map_err(|e| e.to_string())
}
