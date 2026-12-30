use aoryu_runtime::{format_chat, generate_stream, ChatMessage, GenParams, InferenceSession, LlamaModel, MediaAttachment};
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
    pub max_completion_tokens: Option<usize>,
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
    pub typical_p: Option<f32>,
    pub xtc_probability: Option<f32>,
    pub xtc_threshold: Option<f32>,
    pub mirostat: Option<u8>,
    pub mirostat_tau: Option<f32>,
    pub mirostat_eta: Option<f32>,
    pub penalize_nl: Option<bool>,
    pub dry_multiplier: Option<f32>,
    pub dry_base: Option<f32>,
    pub dry_allowed_length: Option<usize>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub grammar: Option<serde_json::Value>,
    pub response_format: Option<serde_json::Value>,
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
struct Delta { #[serde(skip_serializing_if="Option::is_none")] role: Option<String>, #[serde(skip_serializing_if="Option::is_none")] content: Option<String>, #[serde(skip_serializing_if="Option::is_none")] tool_calls: Option<Vec<StreamToolCallDelta>> }
#[derive(Debug, Serialize, Clone)]
struct StreamToolCallDelta { index: usize, #[serde(default)] id: String, #[serde(rename="type")] kind: String, function: ApiFunctionCall }

fn now_unix() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }
fn mk_id() -> String { format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()) }
fn content_to_text(content: &Option<serde_json::Value>) -> String {
    match content {
        None => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                let ty = p.get("type").and_then(|x|x.as_str()).unwrap_or("");
                match ty {
                    "image_url" | "input_image" | "image" => { out.push_str("<|image_start|>"); }
                    "input_audio" | "audio" => { out.push_str("<|audio_start|>"); }
                    "video" | "input_video" => { out.push_str("<|video_start|>"); }
                    _ => {
                        if let Some(tx)=p.get("text").and_then(|x|x.as_str()) { out.push_str(tx); }
                        else if let Some(c)=p.get("content").and_then(|x|x.as_str()) { out.push_str(c); }
                        else if let Some(c)=p.get("content") { out.push_str(&content_to_text(&Some(c.clone()))); }
                    }
                }
            }
            out
        }
        Some(v) => v.to_string(),
    }
}
fn to_runtime_messages(messages: &[ApiMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut names_by_id: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for m in messages {
        let mut content = content_to_text(&m.content);
        if let Some(tool_calls) = &m.tool_calls { if !tool_calls.is_empty() {
            if !content.is_empty() { content.push('\n'); }
            for tc in tool_calls {
                names_by_id.insert(tc.id.clone(), tc.function.name.clone());
                let args: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| serde_json::Value::String(tc.function.arguments.clone()));
                content.push_str(&format!(
                    "<tool_call>{{\"name\":{},\"arguments\":{}}}</tool_call>",
                    serde_json::to_string(&tc.function.name).unwrap_or_else(|_| "\"\"".to_string()),
                    args.to_string()
                ));
            }
        }}
        if m.role == "tool" {
            let name = m.name.clone()
                .or_else(|| m.tool_call_id.as_ref().and_then(|id| names_by_id.get(id)).cloned())
                .unwrap_or_else(|| "tool".into());
            content = format!("<tool_result name=\"{}\">{}</tool_result>", name, content);
        }
        out.push(ChatMessage { role: m.role.clone(), content });
    }
    out
}
fn grammar_from_req(req: &ChatCompletionRequest) -> Option<String> {
    if let Some(g) = &req.grammar {
        match g {
            serde_json::Value::String(s) => return Some(s.clone()),
            serde_json::Value::Object(_) => return Some("json".into()),
            _ => {}
        }
    }
    if let Some(rf) = &req.response_format {
        let ty = rf.get("type").and_then(|x| x.as_str()).unwrap_or("");
        if ty == "json_object" || ty == "json" { return Some("json".into()); }
        if ty == "json_schema" {
            // Schema é honrado como "json" (objeto válido); validação estrita por schema
            // fica no cliente/CI — o motor garante JSON sintaticamente válido.
            return Some("json".into());
        }
    }
    None
}

fn build_params(req: &ChatCompletionRequest) -> GenParams {
    let mut stop = req.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
    if !stop.iter().any(|s| s=="<|im_end|>") { stop.push("<|im_end|>".into()); }
    if !stop.iter().any(|s| s=="<|endoftext|>") { stop.push("<|endoftext|>".into()); }
    let media = extract_media_from_messages(&req.messages);
    GenParams { max_tokens: req.max_tokens.or(req.max_completion_tokens).unwrap_or(128), temperature: req.temperature.unwrap_or(0.7), top_k: req.top_k.unwrap_or(40), top_p: req.top_p.unwrap_or(0.9), min_p: req.min_p.unwrap_or(0.0), repeat_penalty: req.repeat_penalty.unwrap_or(1.1), repeat_last_n: 64, seed: req.seed.unwrap_or(42), stop, stop_token_ids: vec![], typical_p: req.typical_p.unwrap_or(0.0), xtc_probability: req.xtc_probability.unwrap_or(0.0), xtc_threshold: req.xtc_threshold.unwrap_or(0.1), mirostat: req.mirostat.unwrap_or(0), mirostat_tau: req.mirostat_tau.unwrap_or(5.0), mirostat_eta: req.mirostat_eta.unwrap_or(0.1), penalize_nl: req.penalize_nl.unwrap_or(false), dry_multiplier: req.dry_multiplier.unwrap_or(0.0), dry_base: req.dry_base.unwrap_or(1.75), dry_allowed_length: req.dry_allowed_length.unwrap_or(2), presence_penalty: req.presence_penalty.unwrap_or(0.0), frequency_penalty: req.frequency_penalty.unwrap_or(0.0), grammar: grammar_from_req(req), media }
}

/// Decodifica base64 (padrão, com/sem padding) sem dependências externas.
pub fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut table = [255u8; 256];
    for (i, c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().enumerate() { table[*c as usize] = i as u8; }
    table[b'-' as usize] = 62; table[b'_' as usize] = 63; // url-safe
    let bytes = clean.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut nbits = 0u32;
    for &b in bytes {
        if b == b'=' { break; }
        let v = table[b as usize];
        if v == 255 { return None; }
        acc = (acc << 6) | v as u32;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
        }
    }
    Some(out)
}

fn media_from_url(url: &str, kind: &str) -> Option<MediaAttachment> {
    // data:<mime>;base64,XXXX
    if let Some(idx) = url.find(",") {
        let head = &url[..idx];
        if head.starts_with("data:") && head.contains("base64") {
            let mime = head[5..].split(';').next().unwrap_or("").to_string();
            let data = b64_decode(&url[idx+1..])?;
            return Some(MediaAttachment { kind: kind.into(), data, features: vec![], feat_dim: 0, mime, name: format!("{kind}-inline") });
        }
    }
    // http(s):// ou caminho local: baixa/lê
    if url.starts_with("http://") || url.starts_with("https://") {
        // Download simples via curl externo se presente (sem deps TLS embutidas).
        let tmp = std::env::temp_dir().join(format!("aoryu_dl_{}", uuid::Uuid::new_v4().simple()));
        let ok = std::process::Command::new("curl").args(["-fsSL", "-o", &tmp.to_string_lossy(), url]).status().map(|s| s.success()).unwrap_or(false);
        if !ok { return None; }
        let data = std::fs::read(&tmp).ok()?;
        let _ = std::fs::remove_file(&tmp);
        let mime = if kind == "audio" { "audio/wav" } else if kind == "video" { "video/mp4" } else { "image/png" }.to_string();
        return Some(MediaAttachment { kind: kind.into(), data, features: vec![], feat_dim: 0, mime, name: url.rsplit('/').next().unwrap_or(kind).to_string() });
    }
    // caminho local
    let data = std::fs::read(url).ok()?;
    Some(MediaAttachment { kind: kind.into(), data, features: vec![], feat_dim: 0, mime: String::new(), name: url.rsplit('/').next().unwrap_or(kind).to_string() })
}

/// Extrai anexos de imagem/áudio/vídeo de mensagens OpenAI/Anthropic:
/// parts {type:"image_url",image_url:{url}}, {type:"input_audio",input_audio:{data,format}},
/// {type:"input_image",image_url|url}, Anthropic {type:"image",source:{type:"base64",data,media_type}},
/// {type:"audio",source:{...}}, {type:"video",...}.
fn extract_media_from_messages(messages: &[ApiMessage]) -> Vec<MediaAttachment> {
    let mut out = Vec::new();
    for m in messages {
        let Some(content) = &m.content else { continue; };
        let parts: Vec<&serde_json::Value> = match content {
            serde_json::Value::Array(a) => a.iter().collect(),
            other => vec![other],
        };
        for part in parts {
            let ty = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
            let kind = match ty {
                "image_url" | "input_image" | "image" => "image",
                "input_audio" | "audio" => "audio",
                "video" | "input_video" => "video",
                _ => continue,
            };
            // URL direta
            let url = part.get("image_url").and_then(|x| x.get("url")).and_then(|x| x.as_str())
                .or_else(|| part.get("url").and_then(|x| x.as_str()))
                .or_else(|| part.get("source").and_then(|x| x.get("url")).and_then(|x| x.as_str()));
            if let Some(u) = url {
                if let Some(att) = media_from_url(u, kind) { out.push(att); continue; }
            }
            // base64 Anthropic source {type:"base64", data, media_type}
            if let Some(src) = part.get("source") {
                if let Some(data_b64) = src.get("data").and_then(|x| x.as_str()) {
                    if let Some(data) = b64_decode(data_b64) {
                        let mime = src.get("media_type").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        out.push(MediaAttachment { kind: kind.into(), data, features: vec![], feat_dim: 0, mime, name: format!("{kind}-anthropic") });
                        continue;
                    }
                }
            }
            // input_audio {data: "<base64>", format: "wav"}
            if let Some(ia) = part.get("input_audio") {
                if let Some(d) = ia.get("data").and_then(|x| x.as_str()) {
                    if let Some(data) = b64_decode(d) {
                        let fmt = ia.get("format").and_then(|x| x.as_str()).unwrap_or(if kind == "audio" { "wav" } else { "mp4" });
                        out.push(MediaAttachment { kind: kind.into(), data, features: vec![], feat_dim: 0, mime: format!("{kind}/{fmt}"), name: format!("{kind}-inline") });
                        continue;
                    }
                }
            }
            // data base64 solto em "data"
            if let Some(d) = part.get("data").and_then(|x| x.as_str()) {
                if let Some(data) = b64_decode(d) {
                    out.push(MediaAttachment { kind: kind.into(), data, features: vec![], feat_dim: 0, mime: String::new(), name: format!("{kind}-data") });
                }
            }
        }
    }
    out
}

fn maybe_inject_tools(messages: &mut Vec<ChatMessage>, tools: &Option<Vec<ApiTool>>, tool_choice: &Option<serde_json::Value>) {
    let Some(tools) = tools else { return; }; if tools.is_empty() { return; }
    if matches!(tool_choice, Some(serde_json::Value::String(s)) if s == "none") { return; }
    let tool_json = serde_json::to_string(tools).unwrap_or_default();
    let choice = tool_choice.clone().unwrap_or(serde_json::json!("auto"));
    let mut sys = format!(
        "You have access to the following tools (JSON): {tool_json}\ntool_choice={choice}\nWhen you call a tool, output ONLY one tool call block per call and nothing else, then stop:\n<tool_call>{{\"name\":\"<tool_name>\",\"arguments\":{{...}}}}</tool_call>\nThe \"arguments\" value MUST be a JSON object conforming to that tool's parameters schema. Never write a function call in plain prose or code fences."
    );
    match tool_choice {
        Some(serde_json::Value::String(s)) if s == "required" => {
            sys.push_str("\nYou MUST call at least one tool in your next message.");
        }
        Some(v) => {
            if let Some(name) = v.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) {
                sys.push_str(&format!("\nYou MUST call the tool \"{name}\" in your next message."));
            }
        }
        None => {}
    }
    if let Some(first) = messages.first_mut() { if first.role == "system" { first.content.push_str("\n\n"); first.content.push_str(&sys); return; } }
    messages.insert(0, ChatMessage { role: "system".into(), content: sys });
}

fn make_tool_call(name: String, arguments: String) -> ApiToolCall {
    ApiToolCall { id: format!("call_{}", uuid::Uuid::new_v4().simple()), kind: "function".into(), function: ApiFunctionCall { name, arguments } }
}

fn schema_type_for(tools: Option<&[ApiTool]>, tool_name: &str, param: &str) -> Option<String> {
    let tool = tools?.iter().find(|t| t.function.name == tool_name)?;
    let params = tool.function.parameters.as_ref()?;
    params.get("properties")?.get(param)?.get("type")?.as_str().map(|s| s.to_string())
}

fn coerce_native_value(raw: &str, ty: Option<&str>) -> serde_json::Value {
    let raw = raw.trim();
    match ty {
        Some("integer") => raw.parse::<i64>().map(serde_json::Value::from).unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
        Some("number") => raw.parse::<f64>().ok().and_then(serde_json::Number::from_f64).map(serde_json::Value::Number).unwrap_or_else(|| serde_json::Value::String(raw.to_string())),
        Some("boolean") => raw.parse::<bool>().map(serde_json::Value::from).unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
        Some("array") | Some("object") => serde_json::from_str(raw).unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
        _ => serde_json::Value::String(raw.to_string()),
    }
}

fn strip_code_fence(body: &str) -> &str {
    let b = body.trim();
    let b = b.strip_prefix("```json").or_else(|| b.strip_prefix("```")).unwrap_or(b);
    b.trim().strip_suffix("```").unwrap_or(b.trim())
}

/// Parse one `<tool_call>...</tool_call>` body. Accepts: JSON
/// `{"name":...,"arguments":...}`, `name, {json}` (observed from models),
/// `name{json}`, and the native Qwen `<function=name><parameter=k>v</parameter>` form.
fn parse_tool_call_body(body: &str, tools: Option<&[ApiTool]>) -> Option<ApiToolCall> {
    let body = strip_code_fence(body);
    if let Some(fpos) = body.find("<function=") {
        let after = &body[fpos + "<function=".len()..];
        if let Some(gt) = after.find('>') {
            let name = after[..gt].trim().to_string();
            let mut map = serde_json::Map::new();
            let mut rest = &after[gt + 1..];
            while let Some(ppos) = rest.find("<parameter=") {
                let pafter = &rest[ppos + "<parameter=".len()..];
                let Some(pgt) = pafter.find('>') else { break };
                let key = pafter[..pgt].trim().to_string();
                let rest2 = &pafter[pgt + 1..];
                let (val, next) = match rest2.find("</parameter>") {
                    Some(e) => (&rest2[..e], &rest2[e + "</parameter>".len()..]),
                    None => (rest2, ""),
                };
                let ty = schema_type_for(tools, &name, &key);
                map.insert(key, coerce_native_value(val, ty.as_deref()));
                rest = next;
            }
            if !name.is_empty() {
                return Some(make_tool_call(name, serde_json::Value::Object(map).to_string()));
            }
        }
    }
    // JSON object forms: full body, or the outermost {...} span inside it.
    let mut candidates: Vec<&str> = vec![body];
    if let (Some(s), Some(e)) = (body.find('{'), body.rfind('}')) {
        if e + 1 > s { candidates.push(&body[s..=e]); }
    }
    for cand in candidates {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(cand) {
            if !v.is_object() { continue; }
            let name = v.get("name").and_then(|x| x.as_str())
                .or_else(|| v.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()))
                .or_else(|| v.get("tool").and_then(|x| x.as_str()));
            if let Some(name) = name {
                let args = v.get("arguments").or_else(|| v.get("parameters")).or_else(|| v.get("args")).or_else(|| v.get("input"));
                let arguments = match args {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                return Some(make_tool_call(name.to_string(), arguments));
            }
        }
    }
    // Fallback: `name, {json}` or `name{json}`.
    if let (Some(s), Some(e)) = (body.find('{'), body.rfind('}')) {
        if e + 1 > s {
            let head = body[..s].trim();
            let head = head.rsplit('\n').next().unwrap_or(head).trim().trim_end_matches(',').trim().trim_matches(['"', '`', ' ']);
            let name = head.rsplit(|c: char| c.is_whitespace()).next().unwrap_or("").trim().trim_matches(['"', '`']);
            let valid_name = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '.' || c == ':');
            if valid_name {
                let args_raw = &body[s..=e];
                let arguments = serde_json::from_str::<serde_json::Value>(args_raw)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|_| args_raw.to_string());
                return Some(make_tool_call(name.to_string(), arguments));
            }
        }
    }
    None
}

/// Split generated text into (text before the first tool block, structured calls).
/// Calls whose name is not in `tools` (when a non-empty list is given) are dropped.
/// Unterminated `<tool_call>` at end of text is still parsed.
fn split_tool_calls(text: &str, tools: Option<&[ApiTool]>) -> (String, Vec<ApiToolCall>) {
    let known: Option<std::collections::HashSet<String>> = tools
        .filter(|t| !t.is_empty())
        .map(|t| t.iter().map(|x| x.function.name.clone()).collect());
    let mut calls = Vec::new();
    let mut rest = text;
    let mut prefix: Option<String> = None;
    while let Some(start) = rest.find("<tool_call>") {
        if prefix.is_none() {
            let consumed = text.len() - rest.len();
            prefix = Some(text[..consumed + start].to_string());
        }
        let body_start = start + "<tool_call>".len();
        let after = &rest[body_start..];
        let (body, consumed_end) = match after.find("</tool_call>") {
            Some(end) => (&after[..end], body_start + end + "</tool_call>".len()),
            None => (after, rest.len()),
        };
        if let Some(call) = parse_tool_call_body(body, tools) {
            if known.as_ref().map_or(true, |k| k.contains(&call.function.name)) {
                calls.push(call);
            }
        }
        if consumed_end >= rest.len() { break; }
        rest = &rest[consumed_end..];
    }
    if calls.is_empty() {
        (text.to_string(), calls)
    } else {
        (prefix.unwrap_or_default(), calls)
    }
}

const TOOL_CALL_MARKER: &str = "<tool_call>";

/// Accumulates streamed pieces. Emits plain content immediately, but holds
/// everything from `<tool_call>` onward (marker may be split across pieces)
/// so the caller can emit structured `tool_calls` instead of raw text.
struct ToolStreamAccumulator {
    buf: String,
    in_tool: bool,
    tools: Option<Vec<ApiTool>>,
}

impl ToolStreamAccumulator {
    fn with_tools(tools: Option<Vec<ApiTool>>) -> Self {
        let tools = tools.filter(|t| !t.is_empty());
        Self { buf: String::new(), in_tool: false, tools }
    }

    fn push(&mut self, chunk: &str) -> String {
        if self.in_tool {
            self.buf.push_str(chunk);
            return String::new();
        }
        self.buf.push_str(chunk);
        if self.tools.is_some() {
            if let Some(idx) = self.buf.find(TOOL_CALL_MARKER) {
                let out = self.buf[..idx].to_string();
                self.buf = self.buf[idx..].to_string();
                self.in_tool = true;
                return out;
            }
        }
        // Hold back a trailing partial marker (split across chunks).
        let mut hold = 0usize;
        let max_hold = (TOOL_CALL_MARKER.len() - 1).min(self.buf.len());
        for len in (1..=max_hold).rev() {
            let start = self.buf.len() - len;
            if self.buf.is_char_boundary(start) && TOOL_CALL_MARKER.starts_with(&self.buf[start..]) {
                hold = len;
                break;
            }
        }
        let emit_len = self.buf.len() - hold;
        let out = self.buf[..emit_len].to_string();
        self.buf = self.buf[emit_len..].to_string();
        out
    }

    /// Returns (content to flush when no tool call was produced, parsed calls).
    fn finish(&mut self) -> (String, Vec<ApiToolCall>) {
        if !self.in_tool {
            return (std::mem::take(&mut self.buf), Vec::new());
        }
        let text = std::mem::take(&mut self.buf);
        self.in_tool = false;
        let (_prefix, calls) = split_tool_calls(&text, self.tools.as_deref());
        (String::new(), calls)
    }
}

enum ChatStreamStage {
    Active,
    Final(String),
    DoneMarker,
    Finished,
}

struct ChatStreamState {
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    stage: ChatStreamStage,
    acc: ToolStreamAccumulator,
    role_sent: bool,
}

fn to_stream_deltas(calls: &[ApiToolCall]) -> Vec<StreamToolCallDelta> {
    calls.iter().enumerate().map(|(i, c)| StreamToolCallDelta {
        index: i,
        id: c.id.clone(),
        kind: "function".to_string(),
        function: c.function.clone(),
    }).collect()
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
        let (stream_tx, stream_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let (resp_tx, _resp_rx) = tokio::sync::oneshot::channel();
        let job = InferJob { prompt, params, stream_tx: Some(stream_tx), resp_tx };
        if st.tx.send(job).await.is_err() {
            st.metrics.errors_total.fetch_add(1, Ordering::Relaxed); return (axum::http::StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"error":{"message":"inference worker unavailable"}}))).into_response();
        }
        let id2 = id.clone();
        let model_name2 = model_name.clone();
        let init = ChatStreamState { rx: stream_rx, stage: ChatStreamStage::Active, acc: ToolStreamAccumulator::with_tools(req.tools.clone()), role_sent: false };
        let event_stream = stream::unfold(init, move |mut st| {
            let id3 = id2.clone(); let mn = model_name2.clone();
            async move {
                match st.stage {
                    ChatStreamStage::Finished => None,
                    ChatStreamStage::DoneMarker => {
                        st.stage = ChatStreamStage::Finished;
                        Some((Ok::<Event, Infallible>(Event::default().data("[DONE]")), st))
                    }
                    ChatStreamStage::Final(reason) => {
                        st.stage = ChatStreamStage::DoneMarker;
                        let chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index: 0, delta: Delta { role: None, content: None, tool_calls: None }, finish_reason: Some(reason) }] };
                        Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())), st))
                    }
                    ChatStreamStage::Active => {
                        let result = loop {
                            let incoming = st.rx.recv().await;
                            if matches!(incoming.as_deref(), None | Some("[DONE]")) {
                                let (flush, calls) = st.acc.finish();
                                if !calls.is_empty() {
                                    let role = if st.role_sent { None } else { st.role_sent = true; Some("assistant".to_string()) };
                                    let chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index: 0, delta: Delta { role, content: None, tool_calls: Some(to_stream_deltas(&calls)) }, finish_reason: None }] };
                                    st.stage = ChatStreamStage::Final("tool_calls".to_string());
                                    break Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())), st));
                                } else if !flush.is_empty() {
                                    let role = if st.role_sent { None } else { st.role_sent = true; Some("assistant".to_string()) };
                                    let chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index: 0, delta: Delta { role, content: Some(flush), tool_calls: None }, finish_reason: None }] };
                                    st.stage = ChatStreamStage::Final("stop".to_string());
                                    break Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())), st));
                                } else {
                                    st.stage = ChatStreamStage::DoneMarker;
                                    let chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index: 0, delta: Delta { role: None, content: None, tool_calls: None }, finish_reason: Some("stop".to_string()) }] };
                                    break Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())), st));
                                }
                            } else if let Some(msg) = incoming {
                                let out = st.acc.push(&msg);
                                if out.is_empty() { continue; }
                                let role = if st.role_sent { None } else { st.role_sent = true; Some("assistant".to_string()) };
                                let chunk = StreamChunk { id: id3, object: "chat.completion.chunk".into(), created, model: mn, choices: vec![StreamChoice { index: 0, delta: Delta { role, content: Some(out), tool_calls: None }, finish_reason: None }] };
                                break Some((Ok::<Event, Infallible>(Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())), st));
                            }
                        };
                        result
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
            let (content_text, calls) = split_tool_calls(&out.text, req.tools.as_deref());
            let (content, finish_reason, tool_calls) = if calls.is_empty() {
                (Some(serde_json::Value::String(content_text)), "stop".to_string(), None)
            } else {
                let c = content_text.trim().to_string();
                (if c.is_empty() { None } else { Some(serde_json::Value::String(c)) }, "tool_calls".to_string(), Some(calls))
            };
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
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/audio/speech", post(audio_speech))
        .route("/v1/images/generations", post(images_generations))
        .route("/images/generations", post(images_generations))
        .route("/v1/capabilities", get(capabilities))
        .route("/capabilities", get(capabilities))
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
        let emb = st.model.embed_contextual(text).unwrap_or_else(|_| st.model.embed_tokens(&ids));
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
    let params = GenParams { max_tokens: req.max_tokens.unwrap_or(128), temperature: req.temperature.unwrap_or(0.7), top_k: 40, top_p: req.top_p.unwrap_or(0.9), min_p: 0.0, repeat_penalty: 1.1, repeat_last_n: 64, seed: 42, stop, stop_token_ids: vec![], typical_p:0.0, xtc_probability:0.0, xtc_threshold:0.1, mirostat:0, mirostat_tau:5.0, mirostat_eta:0.1, penalize_nl:false, dry_multiplier:0.0, dry_base:1.75, dry_allowed_length:2, presence_penalty:0.0, frequency_penalty:0.0, grammar:None, media:Vec::new() };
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
    let params = GenParams { max_tokens: req.max_tokens.unwrap_or(256), temperature: req.temperature.unwrap_or(0.7), top_k: req.top_k.unwrap_or(40), top_p: req.top_p.unwrap_or(0.9), min_p: 0.0, repeat_penalty: 1.1, repeat_last_n: 64, seed: 42, stop, stop_token_ids: vec![], typical_p:0.0, xtc_probability:0.0, xtc_threshold:0.1, mirostat:0, mirostat_tau:5.0, mirostat_eta:0.1, penalize_nl:false, dry_multiplier:0.0, dry_base:1.75, dry_allowed_length:2, presence_penalty:0.0, frequency_penalty:0.0, grammar:None, media:Vec::new() };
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
    let params=GenParams{ max_tokens:req.max_output_tokens.unwrap_or(256), temperature:req.temperature.unwrap_or(0.7), top_k:40, top_p:req.top_p.unwrap_or(0.9), min_p:0.0, repeat_penalty:1.1, repeat_last_n:64, seed:42, stop:vec!["<|im_end|>".into()], stop_token_ids:vec![], typical_p:0.0, xtc_probability:0.0, xtc_threshold:0.1, mirostat:0, mirostat_tau:5.0, mirostat_eta:0.1, penalize_nl:false, dry_multiplier:0.0, dry_base:1.75, dry_allowed_length:2, presence_penalty:0.0, frequency_penalty:0.0, grammar:None, media:Vec::new() };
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
        "tools/call" => { let name=params.get("name").and_then(|x|x.as_str()).unwrap_or(""); if name!="chat_complete" { return Json(serde_json::json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"unknown tool"}})).into_response(); } let prompt=params.get("arguments").and_then(|a|a.get("prompt")).and_then(|x|x.as_str()).unwrap_or("").to_string(); let max_tokens=params.get("arguments").and_then(|a|a.get("max_tokens")).and_then(|x|x.as_u64()).unwrap_or(128) as usize; let (resp_tx,resp_rx)=tokio::sync::oneshot::channel(); let job=InferJob{prompt,params:GenParams{max_tokens,temperature:0.7,top_k:40,top_p:0.9,min_p:0.0,repeat_penalty:1.1,repeat_last_n:64,seed:42,stop:vec!["<|im_end|>".into()],stop_token_ids:vec![], typical_p:0.0, xtc_probability:0.0, xtc_threshold:0.1, mirostat:0, mirostat_tau:5.0, mirostat_eta:0.1, penalize_nl:false, dry_multiplier:0.0, dry_base:1.75, dry_allowed_length:2, presence_penalty:0.0, frequency_penalty:0.0, grammar:None, media:Vec::new() },stream_tx:None,resp_tx}; if st.tx.send(job).await.is_err() { return Json(serde_json::json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":"inference worker unavailable"}})).into_response(); } match resp_rx.await { Ok(Ok(out))=>serde_json::json!({"content":[{"type":"text","text":out.text}]}), Ok(Err(e))=>serde_json::json!({"content":[{"type":"text","text":format!("error: {e}")}],"isError":true}), Err(e)=>serde_json::json!({"content":[{"type":"text","text":format!("error: {e}")}],"isError":true}) } }
        _ => return Json(serde_json::json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"method not found"}})).into_response(),
    };
    Json(serde_json::json!({"jsonrpc":"2.0","id":id,"result":result})).into_response()
}

struct ActiveJob {
    session: InferenceSession,
    stream_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    resp_tx: Option<tokio::sync::oneshot::Sender<Result<aoryu_runtime::GenerateResult, String>>>,
}


async fn capabilities(State(st): State<AppState>) -> impl IntoResponse {
    let mm = &st.model_info;
    Json(serde_json::json!({
        "model": st.model_name,
        "arch": mm.arch,
        "device": mm.device,
        "modalities_in": ["text", "image", "audio", "video"],
        "modalities_out": ["text"],
        "multimodal_projector": st.model.multimodal.is_some(),
        "samplers": ["greedy","top_k","top_p","min_p","typical_p","xtc","mirostat","dry","repeat_penalty","presence_penalty","frequency_penalty"],
        "grammar": ["json","gbnf"],
        "endpoints": ["/v1/chat/completions","/v1/completions","/v1/embeddings","/v1/messages","/v1/responses","/v1/audio/transcriptions","/v1/audio/speech","/v1/images/generations","/v1/capabilities","/mcp"],
        "external_encoders": {"image":"AORYU_CLIP_CMD","audio":"AORYU_WHISPER_CMD","tts":"AORYU_TTS_CMD","image_gen":"AORYU_IMAGE_CMD"}
    }))
}

#[derive(Debug, Deserialize)]
struct TranscriptionReq {
    #[serde(default)] model: Option<String>,
    #[serde(default)] file: Option<serde_json::Value>,
    #[serde(default)] audio: Option<serde_json::Value>,
    #[serde(default)] url: Option<String>,
    #[serde(default)] data: Option<String>,
    #[serde(default)] language: Option<String>,
    #[serde(default)] response_format: Option<String>,
}

fn att_from_value(v: &serde_json::Value, kind: &str) -> Option<MediaAttachment> {
    match v {
        serde_json::Value::String(s) => {
            if s.starts_with("data:") || s.contains("://") { media_from_url(s, kind) }
            else if let Some(d) = b64_decode(s) { Some(MediaAttachment { kind: kind.into(), data: d, features: vec![], feat_dim: 0, mime: String::new(), name: format!("{kind}-b64") }) }
            else { media_from_url(s, kind) }
        }
        serde_json::Value::Object(_) => {
            let url = v.get("url").and_then(|x| x.as_str()).or_else(|| v.get("data").and_then(|x| x.as_str()));
            url.and_then(|u| media_from_url(u, kind))
        }
        _ => None,
    }
}

/// STT: transcreve áudio usando AORYU_WHISPER_CMD (whisper.cpp/ faster-whisper cli)
/// ou, se o modelo tiver projector de áudio + features, descreve via LLM.
/// Aceita JSON {audio|file|url|data(base64)} — multipart de verdade fica no cliente converter p/ JSON.
async fn audio_transcriptions(State(st): State<AppState>, Json(req): Json<TranscriptionReq>) -> axum::response::Response {
    let _g = RequestGuard::new(st.metrics.clone());
    let mut att: Option<MediaAttachment> = None;
    if let Some(v) = &req.audio { att = att_from_value(v, "audio"); }
    if att.is_none() { if let Some(v) = &req.file { att = att_from_value(v, "audio"); } }
    if att.is_none() { if let Some(u) = &req.url { att = media_from_url(u, "audio"); } }
    if att.is_none() { if let Some(d) = &req.data { if let Some(bytes) = b64_decode(d) { att = Some(MediaAttachment { kind: "audio".into(), data: bytes, features: vec![], feat_dim: 0, mime: String::new(), name: "audio-b64".into() }); } } }
    let Some(att) = att else {
        st.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error":{"message":"envie audio/file/url/data (base64)","type":"invalid_request_error"}}))).into_response();
    };
    // 1) Encoder externo direto p/ texto (whisper cli imprime transcrição)
    if let Ok(cmd) = std::env::var("AORYU_WHISPER_CMD") {
        if !cmd.trim().is_empty() {
            let ext = "wav";
            let tmp = std::env::temp_dir().join(format!("aoryu_stt_{}.{}", uuid::Uuid::new_v4().simple(), ext));
            if std::fs::write(&tmp, &att.data).is_ok() {
                let line = cmd.replace("{}", &tmp.to_string_lossy());
                let out = std::process::Command::new("sh").args(["-c", &line]).output();
                let _ = std::fs::remove_file(&tmp);
                if let Ok(o) = out {
                    if o.status.success() {
                        let text = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        return Json(serde_json::json!({"text": text})).into_response();
                    }
                }
            }
        }
    }
    // 2) Via LLM multimodal (projector de áudio): pede transcrição
    if st.model.multimodal.is_some() {
        let prompt = "<|im_start|>user\n<|audio_start|>Transcreva o áudio acima palavra por palavra.<|im_end|>\n<|im_start|>assistant\n";
        let mut params = GenParams::default();
        params.max_tokens = 512;
        params.temperature = 0.0;
        params.media = vec![att];
        match aoryu_runtime::generate(&st.model, prompt, &params) {
            Ok(out) => return Json(serde_json::json!({"text": out.text})).into_response(),
            Err(e) => {
                st.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string()}}))).into_response();
            }
        }
    }
    st.metrics.errors_total.fetch_add(1, Ordering::Relaxed);
    (StatusCode::NOT_IMPLEMENTED, Json(serde_json::json!({"error":{"message":"STT requer AORYU_WHISPER_CMD configurado ou modelo com projector de áudio (mmproj)","type":"not_implemented"}}))).into_response()
}

#[derive(Debug, Deserialize)]
struct SpeechReq {
    #[serde(default)] model: Option<String>,
    input: String,
    #[serde(default)] voice: Option<String>,
    #[serde(default)] response_format: Option<String>,
    #[serde(default)] speed: Option<f32>,
}

/// TTS: sintetiza fala via AORYU_TTS_CMD (ex.: piper, espeak-ng, coqui cli).
/// O comando recebe o texto via stdin e escreve WAV em stdout.
/// `{}` no comando = caminho do arquivo de texto temporário.
async fn audio_speech(Json(req): Json<SpeechReq>) -> axum::response::Response {
    let cmd = match std::env::var("AORYU_TTS_CMD") {
        Ok(c) if !c.trim().is_empty() => c,
        _ => return (StatusCode::NOT_IMPLEMENTED, Json(serde_json::json!({"error":{"message":"TTS requer AORYU_TTS_CMD configurado (ex.: piper/espeak-ng)","type":"not_implemented"}}))).into_response(),
    };
    let tmp = std::env::temp_dir().join(format!("aoryu_tts_{}.txt", uuid::Uuid::new_v4().simple()));
    let _ = std::fs::write(&tmp, &req.input);
    let use_stdin = !cmd.contains("{}");
    let line = cmd.replace("{}", &tmp.to_string_lossy());
    let mut command = std::process::Command::new("sh");
    command.args(["-c", &line]).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    if use_stdin { command.stdin(std::process::Stdio::piped()); }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":format!("TTS falhou ao iniciar: {e}")}}))).into_response(),
    };
    if use_stdin {
        use std::io::Write as _;
        if let Some(mut si) = child.stdin.take() { let _ = si.write_all(req.input.as_bytes()); }
    }
    let out = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => { let _ = std::fs::remove_file(&tmp); return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string()}}))).into_response(); }
    };
    let _ = std::fs::remove_file(&tmp);
    if !out.status.success() || out.stdout.is_empty() {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":format!("TTS retornou erro: {}", String::from_utf8_lossy(&out.stderr))}}))).into_response();
    }
    let fmt = req.response_format.clone().unwrap_or_else(|| "wav".into());
    let mime = match fmt.as_str() { "mp3" => "audio/mpeg", "opus" => "audio/opus", "aac" => "audio/aac", "flac" => "audio/flac", _ => "audio/wav" };
    ([(axum::http::header::CONTENT_TYPE, mime)], out.stdout).into_response()
}

#[derive(Debug, Deserialize)]
struct ImageGenReq {
    #[serde(default)] model: Option<String>,
    prompt: String,
    #[serde(default)] n: Option<usize>,
    #[serde(default)] size: Option<String>,
    #[serde(default)] response_format: Option<String>,
}

/// Geração de imagens via AORYU_IMAGE_CMD (stable-diffusion.cpp / diffusers cli):
/// recebe prompt via stdin (ou {} = arquivo), escreve PNG em stdout.
/// Sem o comando, retorna 501 honesto em vez de fingir uma imagem.
async fn images_generations(Json(req): Json<ImageGenReq>) -> axum::response::Response {
    let cmd = match std::env::var("AORYU_IMAGE_CMD") {
        Ok(c) if !c.trim().is_empty() => c,
        _ => return (StatusCode::NOT_IMPLEMENTED, Json(serde_json::json!({"error":{"message":"geração de imagem requer AORYU_IMAGE_CMD configurado (ex.: stable-diffusion-cli/diffusers)","type":"not_implemented"}}))).into_response(),
    };
    let n = req.n.unwrap_or(1).min(4);
    let size = req.size.clone().unwrap_or_else(|| "1024x1024".into());
    let tmp = std::env::temp_dir().join(format!("aoryu_img_{}.txt", uuid::Uuid::new_v4().simple()));
    let _ = std::fs::write(&tmp, &req.prompt);
    let line = cmd.replace("{}", &tmp.to_string_lossy()).replace("{size}", &size);
    let out = std::process::Command::new("sh").args(["-c", &line]).output();
    let _ = std::fs::remove_file(&tmp);
    match out {
        Ok(o) if o.status.success() && !o.stdout.is_empty() => {
            // stdout pode ser PNG binário único ou caminhos (1 por linha)
            let stdout = o.stdout;
            let is_png = stdout.len() > 8 && &stdout[1..4] == b"PNG";
            if is_png {
                fn b64_encode(data: &[u8]) -> String {
                    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                    let mut out = String::new();
                    for ch in data.chunks(3) {
                        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
                        out.push(T[(b[0] >> 2) as usize] as char);
                        out.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
                        out.push(if ch.len() > 1 { T[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char } else { '=' });
                        out.push(if ch.len() > 2 { T[(b[2] & 63) as usize] as char } else { '=' });
                    }
                    out
                }
                let mut data = Vec::new();
                for _ in 0..n { data.push(serde_json::json!({"b64_json": b64_encode(&stdout)})); }
                Json(serde_json::json!({"created": now_unix(), "data": data})).into_response()
            } else {
                let text = String::from_utf8_lossy(&stdout);
                let mut data = Vec::new();
                for line in text.lines().take(n) {
                    let p = line.trim();
                    if !p.is_empty() { data.push(serde_json::json!({"url": p})); }
                }
                if data.is_empty() { data.push(serde_json::json!({"url": text.trim()})); }
                Json(serde_json::json!({"created": now_unix(), "data": data})).into_response()
            }
        }
        Ok(o) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":format!("image cmd falhou: {}", String::from_utf8_lossy(&o.stderr))}}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":{"message":e.to_string()}}))).into_response(),
    }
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

#[cfg(test)]
mod tool_call_tests {
    use super::*;

    fn weather_tool() -> ApiTool {
        ApiTool {
            kind: "function".to_string(),
            function: ApiToolFunction {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    },
                    "required": ["city"]
                })),
            },
        }
    }

    fn args_json(call: &ApiToolCall) -> serde_json::Value {
        serde_json::from_str(&call.function.arguments).expect("arguments must be valid JSON")
    }

    #[test]
    fn parses_json_tool_call() {
        let tools = vec![weather_tool()];
        let (prefix, calls) = split_tool_calls(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
            Some(&tools),
        );
        assert_eq!(prefix, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(args_json(&calls[0])["city"], "Paris");
    }

    #[test]
    fn parses_name_comma_format_observed_from_model() {
        let tools = vec![weather_tool()];
        let (_prefix, calls) = split_tool_calls(
            "<tool_call>\nget_weather, {\"city\": \"Paris\"}\n</tool_call>",
            Some(&tools),
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(args_json(&calls[0])["city"], "Paris");
    }

    #[test]
    fn parses_qwen_native_function_format_with_schema_types() {
        let tools = vec![weather_tool()];
        let (_prefix, calls) = split_tool_calls(
            "<tool_call><function=get_weather><parameter=city>Paris</parameter><parameter=days>3</parameter></function></tool_call>",
            Some(&tools),
        );
        assert_eq!(calls.len(), 1);
        let args = args_json(&calls[0]);
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);
    }

    #[test]
    fn preserves_prefix_and_multiple_calls() {
        let tools = vec![weather_tool()];
        let (prefix, calls) = split_tool_calls(
            "Let me check. <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"London\"}}</tool_call>",
            Some(&tools),
        );
        assert!(prefix.contains("Let me check."));
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn drops_unknown_tool_when_tools_are_known() {
        let tools = vec![weather_tool()];
        let (_prefix, calls) = split_tool_calls(
            "<tool_call>{\"name\":\"evil_tool\",\"arguments\":{}}</tool_call>",
            Some(&tools),
        );
        assert!(calls.is_empty());
    }

    #[test]
    fn no_tool_call_returns_text_unchanged() {
        let (text, calls) = split_tool_calls("just text", None);
        assert_eq!(text, "just text");
        assert!(calls.is_empty());
    }

    #[test]
    fn stream_accumulator_holds_tool_call_split_across_chunks() {
        let tools = vec![weather_tool()];
        let mut acc = ToolStreamAccumulator::with_tools(Some(tools));
        assert_eq!(acc.push("Answer <tool_"), "Answer ");
        assert_eq!(
            acc.push("call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>"),
            ""
        );
        let (flush, calls) = acc.finish();
        assert_eq!(flush, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn stream_accumulator_flushes_partial_marker_at_finish() {
        let mut acc = ToolStreamAccumulator::with_tools(None);
        assert_eq!(acc.push("abc <to"), "abc ");
        let (flush, calls) = acc.finish();
        assert_eq!(flush, "<to");
        assert!(calls.is_empty());
    }

    #[test]
    fn history_renders_tool_calls_in_output_format_and_maps_tool_result_name() {
        let msgs = vec![
            ApiMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![ApiToolCall {
                    id: "call_1".to_string(),
                    kind: "function".to_string(),
                    function: ApiFunctionCall {
                        name: "get_weather".to_string(),
                        arguments: "{\"city\":\"Paris\"}".to_string(),
                    },
                }]),
                tool_call_id: None,
                name: None,
            },
            ApiMessage {
                role: "tool".to_string(),
                content: Some(serde_json::Value::String("sunny".to_string())),
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
                name: None,
            },
        ];
        let rendered = to_runtime_messages(&msgs);
        assert!(
            rendered[0]
                .content
                .contains("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>"),
            "assistant history mismatch: {}",
            rendered[0].content
        );
        assert_eq!(rendered[1].content, "<tool_result name=\"get_weather\">sunny</tool_result>");
    }
}
