//! Compatibilidade com o servidor do Aoryu (e com as APIs OpenAI/Anthropic):
//! mesmos endpoints e formatos que o `aoryu serve` expõe, para que
//! 1. a interface web vanilla do Aoryu (`aoryu-web/`) funcione no daemon AORYU;
//! 2. ferramentas de código (OpenCode, Codex CLI, Claude Code, omp, pi,
//!    Hermes, OpenClaw...) apontem para o AORYU como base URL OpenAI/Anthropic.
//!
//! Endpoints: /v1/models, /v1/chat/completions, /v1/completions,
//! /v1/responses, /v1/messages, /v1/images/generations, /v1/audio/speech, /v1/audio/transcriptions,
//! /v1/status, /props, /slots, /metrics (+Prometheus), /mcp, /api/requests,
//! /api-monitor, /api/expert-heat, /load, /unload, /settings, /config,
//! /shutdown. A inferência real vai para o provider configurado no AORYU
//! (a mesma resolução de conta/modelo do POST /chat).

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Sse},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use crate::{check_auth, classify_error, resolve_instance, unauthorized, DaemonState};
use aoryu_providers::gateway::ApiGateway;

// ---------------------------------------------------------------------------
// Registro de requisições (anel de 500, alimenta /metrics e /api/requests)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize)]
pub struct RequestRecord {
    pub id: String,
    pub time: String,
    pub started_at: f64,
    pub endpoint: String,
    pub method: String,
    pub model: Option<String>,
    pub provider: Option<String>,
    pub status: u16,
    pub duration_ms: u64,
    pub stream: bool,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub state: String,
    pub error: Option<String>,
    pub timings: Value,
}

pub async fn record(state: &DaemonState, mut rec: RequestRecord) {
    let predicted_n = rec.completion_tokens.unwrap_or(0);
    let prompt_n = rec.prompt_tokens.unwrap_or(0);
    rec.timings = json!({
        "prompt_n": prompt_n,
        "prompt_ms": rec.duration_ms, // sem telemetria separada de prefill no gateway
        "predicted_n": predicted_n,
        "predicted_ms": rec.duration_ms,
    });
    let mut buf = state.requests.lock().await;
    buf.push_back(rec);
    while buf.len() > 500 {
        buf.pop_front();
    }
}

fn new_record(
    endpoint: &str,
    model: Option<String>,
    stream: bool,
    _started: Instant,
) -> RequestRecord {
    RequestRecord {
        id: format!("req-{}", uuid::Uuid::new_v4().simple()),
        time: chrono::Utc::now().to_rfc3339(),
        started_at: chrono::Utc::now().timestamp() as f64,
        endpoint: endpoint.to_string(),
        method: "POST".into(),
        model,
        provider: None,
        status: 0,
        duration_ms: 0,
        stream,
        prompt_tokens: None,
        completion_tokens: None,
        state: "running".into(),
        error: None,
        timings: json!({}),
    }
}

async fn finish_record(
    state: &DaemonState,
    mut rec: RequestRecord,
    started: Instant,
    status: u16,
    provider: Option<String>,
    usage: Option<&aoryu_core::Usage>,
    error: Option<String>,
) {
    rec.duration_ms = started.elapsed().as_millis() as u64;
    rec.status = status;
    rec.provider = provider;
    rec.state = if (200..300).contains(&status) {
        "completed"
    } else {
        "error"
    }
    .into();
    rec.error = error;
    if let Some(u) = usage {
        rec.prompt_tokens = u.input_tokens;
        rec.completion_tokens = u.output_tokens;
    }
    if rec.state == "completed" {
        if let Some(out) = rec.completion_tokens {
            let secs = started.elapsed().as_secs_f64();
            if out > 0 && secs > 0.01 {
                *state.last_tok_s.lock().await = Some(out as f64 / secs);
            }
        }
    }
    record(state, rec).await;
}

// ---------------------------------------------------------------------------
// Resolução de conta/modelo (aceita "provider/modelo", modelo do catálogo,
// placeholder "aoryu"/"aoryu" ou vazio = padrão configurado)
// ---------------------------------------------------------------------------

pub struct Resolved {
    pub instance: aoryu_core::ProviderInstance,
    pub model_for_provider: String,
    pub display_model: String,
}

pub fn resolve_compat(cfg: &aoryu_core::AoryuConfig, model_req: Option<&str>) -> Option<Resolved> {
    let req = model_req.unwrap_or("").trim().to_string();
    if let Some((p, m)) = req.split_once('/') {
        if let Some(inst) = cfg
            .providers
            .instances
            .iter()
            .find(|i| i.enabled && (i.id == p || i.provider == p))
        {
            return Some(Resolved {
                instance: inst.clone(),
                model_for_provider: m.to_string(),
                display_model: req.clone(),
            });
        }
    }
    let inst = resolve_instance(cfg, None)?.clone();
    let effective = if req.is_empty()
        || matches!(
            req.as_str(),
            "aoryu" | "aoryu" | "aoryu-local" | "aoryu-local"
        ) {
        cfg.models.default_model.clone()
    } else {
        req.clone()
    };
    let display = if req.is_empty() {
        effective.clone()
    } else {
        req.clone()
    };
    Some(Resolved {
        instance: inst,
        model_for_provider: effective,
        display_model: display,
    })
}

fn gateway_for(
    state: &DaemonState,
) -> Result<aoryu_providers::ApiGateway, axum::response::Response> {
    match aoryu_providers::CredentialManager::new() {
        Ok(creds) => Ok(
            aoryu_providers::ApiGateway::new(state.config.clone(), creds)
                .with_catalog(state.catalog.clone()),
        ),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(openai_error(&e.to_string(), "internal_error")),
        )
            .into_response()),
    }
}

pub fn openai_error(message: &str, kind: &str) -> Value {
    json!({"error": {"message": aoryu_core::sanitize(message, 600), "type": kind, "code": kind}})
}

fn anthropic_error(message: &str, kind: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": aoryu_core::sanitize(message, 600)}})
}

// ---------------------------------------------------------------------------
// Conversão de mensagens (OpenAI/Anthropic/Responses -> ChatMessage)
// ---------------------------------------------------------------------------

fn content_to_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_messages(arr: &[Value]) -> Vec<aoryu_core::ChatMessage> {
    arr.iter()
        .map(|m| {
            let role_s = m.get("role").and_then(|x| x.as_str()).unwrap_or("user");
            let content = m.get("content").map(content_to_text).unwrap_or_default();
            let mut msg = match role_s {
                "system" | "developer" => aoryu_core::ChatMessage::system(content),
                "assistant" => aoryu_core::ChatMessage::assistant(content),
                "tool" => {
                    let mut t = aoryu_core::ChatMessage::user(content);
                    t.role = aoryu_core::Role::Tool;
                    t
                }
                _ => aoryu_core::ChatMessage::user(content),
            };
            if let Some(id) = m.get("tool_call_id").and_then(|x| x.as_str()) {
                msg.tool_call_id = Some(id.to_string());
            }
            if let Some(tc) = m.get("tool_calls") {
                msg.tool_calls = Some(tc.clone());
            }
            msg
        })
        .collect()
}

fn parse_tools(v: Option<&Value>) -> Vec<aoryu_core::ToolDefinition> {
    let Some(Value::Array(arr)) = v else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name")?.as_str()?.to_string();
            Some(aoryu_core::ToolDefinition {
                name,
                description: f
                    .get("description")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                parameters: f
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            })
        })
        .collect()
}

fn build_request(
    model: &str,
    messages: Vec<aoryu_core::ChatMessage>,
    body: &Value,
) -> aoryu_core::ChatRequest {
    let mut req = aoryu_core::ChatRequest::new(model.to_string(), messages);
    req.temperature = body
        .get("temperature")
        .and_then(|x| x.as_f64())
        .map(|x| x as f32);
    req.top_p = body.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32);
    req.max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|x| x.as_u64())
        .map(|x| x as u32);
    req.tools = parse_tools(body.get("tools"));
    req.stream = body
        .get("stream")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    req
}

fn tool_calls_out(resp: &aoryu_core::ChatResponse) -> Option<Value> {
    resp.tool_calls.clone()
}

fn usage_json(u: &aoryu_core::Usage) -> Value {
    json!({
        "prompt_tokens": u.input_tokens.unwrap_or(0),
        "completion_tokens": u.output_tokens.unwrap_or(0),
        "total_tokens": u.total_tokens.unwrap_or(u.input_tokens.unwrap_or(0) + u.output_tokens.unwrap_or(0)),
    })
}

// ---------------------------------------------------------------------------
// /v1/models
// ---------------------------------------------------------------------------

async fn list_models_v1(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inválido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    let mut data: Vec<Value> = Vec::new();
    let (def_provider, def_model) = (
        state.config.models.default_provider.clone(),
        state.config.models.default_model.clone(),
    );
    let mut seen: Vec<String> = Vec::new();
    let push = |data: &mut Vec<Value>, seen: &mut Vec<String>, id: String, owned: String| {
        if !id.is_empty() && !seen.contains(&id) {
            seen.push(id.clone());
            data.push(json!({"id": id, "object": "model", "created": 0, "owned_by": owned}));
        }
    };
    push(
        &mut data,
        &mut seen,
        def_model.clone(),
        def_provider.clone(),
    );
    {
        let catalog = state.catalog.lock().await;
        for m in catalog.all().iter().take(500) {
            let id = if m.canonical_id.is_empty() {
                m.id.clone()
            } else {
                m.canonical_id.clone()
            };
            push(&mut data, &mut seen, id, m.provider_id.clone());
        }
    }
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn get_model_v1(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inválido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    if id == state.config.models.default_model && !id.is_empty() {
        return Json(json!({"id": id, "object": "model", "created": 0, "owned_by": state.config.models.default_provider})).into_response();
    }
    let catalog = state.catalog.lock().await;
    match catalog.get(&id) {
        Some(m) => Json(json!({"id": if m.canonical_id.is_empty() { m.id.clone() } else { m.canonical_id.clone() }, "object": "model", "created": 0, "owned_by": m.provider_id})).into_response(),
        None => (StatusCode::NOT_FOUND, Json(openai_error(&format!("modelo '{id}' não encontrado"), "model_not_found"))).into_response(),
    }
}

// ---------------------------------------------------------------------------
// Chat (OpenAI completions / Anthropic messages / Responses)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Proto {
    OpenAI,
    Anthropic,
    Responses,
    Completion,
}

async fn run_chat(
    state: Arc<DaemonState>,
    proto: Proto,
    body: Value,
    stream: bool,
    started: Instant,
) -> axum::response::Response {
    let model_req = body
        .get("model")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let endpoint = match proto {
        Proto::OpenAI => "/v1/chat/completions",
        Proto::Anthropic => "/v1/messages",
        Proto::Responses => "/v1/responses",
        Proto::Completion => "/v1/completions",
    };
    let Some(resolved) = resolve_compat(&state.config, model_req.as_deref()) else {
        let msg = "nenhuma conta configurada; conecte com `aoryu accounts add <provedor>`";
        let rec = new_record(endpoint, model_req.clone(), stream, started);
        finish_record(&state, rec, started, 400, None, None, Some(msg.into())).await;
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(msg, "invalid_request_error")),
        )
            .into_response();
    };
    if resolved.model_for_provider.is_empty() {
        let msg = "nenhum modelo definido; informe \"model\" ou rode `aoryu models use <provedor/modelo>`";
        let rec = new_record(
            endpoint,
            Some(resolved.display_model.clone()),
            stream,
            started,
        );
        finish_record(
            &state,
            rec,
            started,
            400,
            Some(resolved.instance.provider.clone()),
            None,
            Some(msg.into()),
        )
        .await;
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(msg, "invalid_request_error")),
        )
            .into_response();
    }
    let gateway = match gateway_for(&state) {
        Ok(g) => g,
        Err(r) => return r,
    };
    // Mensagens por protocolo.
    let messages: Vec<aoryu_core::ChatMessage> = match proto {
        Proto::OpenAI | Proto::Completion => {
            if proto == Proto::Completion {
                let prompt = match body.get("prompt") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(a)) => a
                        .iter()
                        .filter_map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                };
                vec![aoryu_core::ChatMessage::user(prompt)]
            } else {
                let arr = body
                    .get("messages")
                    .and_then(|x| x.as_array())
                    .cloned()
                    .unwrap_or_default();
                parse_messages(&arr)
            }
        }
        Proto::Anthropic => {
            let mut msgs = Vec::new();
            if let Some(sys) = body.get("system") {
                msgs.push(aoryu_core::ChatMessage::system(content_to_text(sys)));
            }
            let arr = body
                .get("messages")
                .and_then(|x| x.as_array())
                .cloned()
                .unwrap_or_default();
            msgs.extend(parse_messages(&arr));
            msgs
        }
        Proto::Responses => {
            let mut msgs = Vec::new();
            if let Some(ins) = body.get("instructions").and_then(|x| x.as_str()) {
                if !ins.is_empty() {
                    msgs.push(aoryu_core::ChatMessage::system(ins.to_string()));
                }
            }
            match body.get("input") {
                Some(Value::String(s)) => msgs.push(aoryu_core::ChatMessage::user(s.clone())),
                Some(Value::Array(a)) => msgs.extend(parse_messages(a)),
                _ => {}
            }
            msgs
        }
    };
    let req = build_request(&resolved.model_for_provider, messages, &body);
    let instance = resolved.instance.clone();
    let provider_name = instance.provider.clone();
    state.loaded.store(true, Ordering::SeqCst);

    if !stream {
        let rec = new_record(
            endpoint,
            Some(resolved.display_model.clone()),
            false,
            started,
        );
        match gateway.chat(&instance, &req).await {
            Ok(resp) => {
                finish_record(
                    &state,
                    rec,
                    started,
                    200,
                    Some(provider_name.clone()),
                    Some(&resp.usage),
                    None,
                )
                .await;
                let model_out = resp
                    .model
                    .clone()
                    .unwrap_or_else(|| resolved.display_model.clone());
                let text = resp.text.clone();
                let usage = usage_json(&resp.usage);
                let resp_tc = tool_calls_out(&resp);
                Json(match proto {
                    Proto::OpenAI => {
                        let mut message = json!({"role": "assistant", "content": text});
                        if let Some(ref tc) = resp_tc { message["tool_calls"] = tc.clone(); }
                        json!({"id": format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()), "object": "chat.completion", "created": chrono::Utc::now().timestamp(), "model": model_out,
                               "choices": [{"index": 0, "message": message, "finish_reason": if resp_tc.is_some() { "tool_calls" } else { "stop" }}], "usage": usage})
                    }
                    Proto::Completion => json!({"id": format!("cmpl-{}", uuid::Uuid::new_v4().simple()), "object": "text_completion", "created": chrono::Utc::now().timestamp(), "model": model_out,
                        "choices": [{"text": text, "index": 0, "finish_reason": "stop"}], "usage": usage}),
                    Proto::Anthropic => json!({"id": format!("msg_{}", uuid::Uuid::new_v4().simple()), "type": "message", "role": "assistant", "model": model_out,
                        "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                        "usage": {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"]}}),
                    Proto::Responses => json!({"id": format!("resp_{}", uuid::Uuid::new_v4().simple()), "object": "response", "created_at": chrono::Utc::now().timestamp(), "model": model_out, "status": "completed",
                        "output": [{"type": "message", "id": format!("msg_{}", uuid::Uuid::new_v4().simple()), "role": "assistant", "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                        "usage": {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"], "total_tokens": usage["total_tokens"]}}),
                }).into_response()
            }
            Err(e) => {
                let (code, kind) = classify_error(&e);
                let msg = aoryu_core::sanitize(&e.to_string(), 500);
                finish_record(
                    &state,
                    rec,
                    started,
                    code.as_u16(),
                    Some(provider_name.clone()),
                    None,
                    Some(msg.clone()),
                )
                .await;
                let body = if proto == Proto::Anthropic {
                    anthropic_error(&msg, kind)
                } else {
                    openai_error(&msg, kind)
                };
                (code, Json(body)).into_response()
            }
        }
    } else {
        // Streaming SSE no formato do protocolo.
        state.active_chats.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(64);
        let display = resolved.display_model.clone();
        let st = state.clone();
        let prov = provider_name.clone();
        let rec_model = resolved.display_model.clone();
        tokio::spawn(async move {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
            let resp_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
            let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
            let created = chrono::Utc::now().timestamp();
            let usage_box: Arc<std::sync::Mutex<Option<aoryu_core::Usage>>> =
                Arc::new(std::sync::Mutex::new(None));
            let usage_cb = usage_box.clone();
            let tx2 = tx.clone();
            let display2 = display.clone();
            // Abertura do stream por protocolo.
            match proto {
                Proto::OpenAI | Proto::Completion => {
                    let _ = tx.send(Ok(ev("", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": display,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]})))).await;
                }
                Proto::Anthropic => {
                    let _ = tx.send(Ok(ev("message_start", json!({"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": display, "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 0, "output_tokens": 0}}})))).await;
                    let _ = tx.send(Ok(ev("content_block_start", json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})))).await;
                }
                Proto::Responses => {
                    let _ = tx.send(Ok(ev("response.created", json!({"type": "response.created", "response": {"id": resp_id, "object": "response", "model": display, "status": "in_progress"}})))).await;
                    let _ = tx.send(Ok(ev("response.output_item.added", json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": msg_id, "role": "assistant", "content": []}})))).await;
                    let _ = tx.send(Ok(ev("response.content_part.added", json!({"type": "response.content_part.added", "item_id": msg_id, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})))).await;
                }
            }
            let id_cb = id.clone();
            let display_cb = display2.clone();
            let msg_id_cb = msg_id.clone();
            let res = gateway.chat_stream_cb(&instance, &req, &cancel, &move |evt| {
                match evt {
                    aoryu_core::StreamEvent::TextDelta { text } => {
                        let (name, data) = match proto {
                            Proto::OpenAI | Proto::Completion => ("", json!({"id": id_cb, "object": "chat.completion.chunk", "created": created, "model": display_cb,
                                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]})),
                            Proto::Anthropic => ("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})),
                            Proto::Responses => ("response.output_text.delta", json!({"type": "response.output_text.delta", "item_id": msg_id_cb, "output_index": 0, "content_index": 0, "delta": text})),
                        };
                        let _ = tx2.blocking_send(Ok(ev(name, data)));
                        true
                    }
                    aoryu_core::StreamEvent::Usage { usage } => {
                        if let Ok(mut g) = usage_cb.lock() { *g = Some(usage.clone()); }
                        true
                    }
                    aoryu_core::StreamEvent::Error { .. } => false,
                    _ => true,
                }
            }).await;
            let usage = usage_box.lock().ok().and_then(|g| g.clone());
            let mut rec = new_record(endpoint, Some(rec_model.clone()), true, started);
            match &res {
                Ok(_) => {
                    finish_record(
                        &st,
                        rec.clone(),
                        started,
                        200,
                        Some(prov.clone()),
                        usage.as_ref(),
                        None,
                    )
                    .await;
                }
                Err(e) => {
                    let (code, kind) = classify_error(e);
                    let msg = aoryu_core::sanitize(&e.to_string(), 500);
                    rec.state = "error".into();
                    finish_record(
                        &st,
                        rec.clone(),
                        started,
                        code.as_u16(),
                        Some(prov.clone()),
                        usage.as_ref(),
                        Some(msg.clone()),
                    )
                    .await;
                    let (name, data) = match proto {
                        Proto::Anthropic => ("error", anthropic_error(&msg, kind)),
                        _ => ("", openai_error(&msg, kind)),
                    };
                    let _ = tx.send(Ok(ev(name, data))).await;
                }
            }
            // Fechamento do stream por protocolo.
            match proto {
                Proto::OpenAI | Proto::Completion => {
                    let _ = tx.send(Ok(ev("", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": display,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})))).await;
                    if let Some(u) = &usage {
                        let _ = tx.send(Ok(ev("", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": display,
                            "choices": [], "usage": usage_json(u)})))).await;
                    }
                    let _ = tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
                }
                Proto::Anthropic => {
                    let out = usage.as_ref().and_then(|u| u.output_tokens).unwrap_or(0);
                    let inp = usage.as_ref().and_then(|u| u.input_tokens).unwrap_or(0);
                    let _ = tx
                        .send(Ok(ev(
                            "content_block_stop",
                            json!({"type": "content_block_stop", "index": 0}),
                        )))
                        .await;
                    let _ = tx.send(Ok(ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"input_tokens": inp, "output_tokens": out}})))).await;
                    let _ = tx
                        .send(Ok(ev("message_stop", json!({"type": "message_stop"}))))
                        .await;
                }
                Proto::Responses => {
                    let u = usage.as_ref();
                    let usage_v = json!({"input_tokens": u.and_then(|x| x.input_tokens).unwrap_or(0), "output_tokens": u.and_then(|x| x.output_tokens).unwrap_or(0),
                                         "total_tokens": u.map(|x| x.total_tokens.unwrap_or(0)).unwrap_or(0)});
                    let _ = tx.send(Ok(ev("response.output_text.done", json!({"type": "response.output_text.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "text": ""})))).await;
                    let _ = tx.send(Ok(ev("response.content_part.done", json!({"type": "response.content_part.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})))).await;
                    let _ = tx.send(Ok(ev("response.output_item.done", json!({"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", "id": msg_id, "role": "assistant", "content": [{"type": "output_text", "text": "", "annotations": []}]}})))).await;
                    let _ = tx.send(Ok(ev("response.completed", json!({"type": "response.completed", "response": {"id": resp_id, "object": "response", "model": display, "status": "completed", "usage": usage_v}})))).await;
                }
            }
            st.active_chats.fetch_sub(1, Ordering::SeqCst);
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Sse::new(stream).into_response()
    }
}

type SseEvent = axum::response::sse::Event;

fn ev(name: &str, data: Value) -> SseEvent {
    let e = SseEvent::default();
    let e = if name.is_empty() { e } else { e.event(name) };
    e.data(data.to_string())
}

async fn chat_completions(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inválido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    let stream = body
        .get("stream")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    run_chat(state, Proto::OpenAI, body, stream, Instant::now()).await
}

async fn completions(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inválido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    let stream = body
        .get("stream")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    run_chat(state, Proto::Completion, body, stream, Instant::now()).await
}

async fn responses_api(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inválido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    let stream = body
        .get("stream")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    run_chat(state, Proto::Responses, body, stream, Instant::now()).await
}

async fn anthropic_messages(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(anthropic_error(
                "token inválido ou ausente",
                "authentication_error",
            )),
        )
            .into_response();
    }
    let stream = body
        .get("stream")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    run_chat(state, Proto::Anthropic, body, stream, Instant::now()).await
}

async fn audio_speech(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inv?lido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    let input = body
        .get("input")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if input.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error("input ? obrigat?rio", "invalid_request_error")),
        )
            .into_response();
    }
    let model_req = body
        .get("model")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let Some(resolved) = resolve_compat(&state.config, model_req.as_deref()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(
                "nenhum provider/modelo configurado para ?udio",
                "invalid_request_error",
            )),
        )
            .into_response();
    };
    let model = model_req.unwrap_or_else(|| "tts-1".to_string());
    let mut req = aoryu_core::AudioSpeechRequest::new(model, input);
    req.voice = body
        .get("voice")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    req.format = body
        .get("response_format")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    req.speed = body.get("speed").and_then(|x| x.as_f64()).map(|v| v as f32);
    req.instructions = body
        .get("instructions")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let creds = match aoryu_providers::CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(openai_error(&format!("credenciais: {e}"), "internal_error")),
            )
                .into_response()
        }
    };
    let gw = ApiGateway::new(state.config.clone(), creds).with_catalog(state.catalog.clone());
    match gw.generate_speech(&resolved.instance, &req).await {
        Ok(resp) => {
            let ct = resp
                .mime
                .clone()
                .unwrap_or_else(|| "audio/mpeg".to_string());
            (
                StatusCode::OK,
                [(axum::http::header::CONTENT_TYPE, ct)],
                resp.audio,
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(openai_error(&format!("{e}"), "provider_error")),
        )
            .into_response(),
    }
}

async fn audio_transcriptions(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inv?lido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    // Aceita JSON {model, audio_b64, filename, language?, prompt?} (atalho do daemon).
    // Para multipart OpenAI padr?o, use o endpoint do provider diretamente.
    let b64 = body
        .get("audio_b64")
        .or_else(|| body.get("audio"))
        .and_then(|x| x.as_str())
        .unwrap_or("");
    if b64.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(
                "audio_b64 (base64) ? obrigat?rio; para multipart use o provider diretamente",
                "invalid_request_error",
            )),
        )
            .into_response();
    }
    use base64::Engine as _;
    let audio = match base64::engine::general_purpose::STANDARD.decode(b64) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(openai_error(
                    &format!("audio_b64 inv?lido: {e}"),
                    "invalid_request_error",
                )),
            )
                .into_response()
        }
    };
    let model_req = body
        .get("model")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let Some(resolved) = resolve_compat(&state.config, model_req.as_deref()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(
                "nenhum provider/modelo configurado para transcri??o",
                "invalid_request_error",
            )),
        )
            .into_response();
    };
    let model = model_req.unwrap_or_else(|| "whisper-1".to_string());
    let filename = body
        .get("filename")
        .and_then(|x| x.as_str())
        .unwrap_or("audio.wav")
        .to_string();
    let req = aoryu_core::AudioTranscriptionRequest {
        model,
        filename,
        audio,
        language: body
            .get("language")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string()),
        prompt: body
            .get("prompt")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string()),
        temperature: body
            .get("temperature")
            .and_then(|x| x.as_f64())
            .map(|v| v as f32),
        provider_options: Default::default(),
    };
    let creds = match aoryu_providers::CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(openai_error(&format!("credenciais: {e}"), "internal_error")),
            )
                .into_response()
        }
    };
    let gw = ApiGateway::new(state.config.clone(), creds).with_catalog(state.catalog.clone());
    match gw.transcribe_audio(&resolved.instance, &req).await {
        Ok(resp) => (StatusCode::OK, Json(json!({"text": resp.text, "language": resp.language, "duration": resp.duration_secs}))).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, Json(openai_error(&format!("{e}"), "provider_error"))).into_response(),
    }
}

async fn images_generations(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(openai_error("token inv?lido ou ausente", "invalid_api_key")),
        )
            .into_response();
    }
    let prompt = body
        .get("prompt")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    if prompt.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(
                "prompt ? obrigat?rio",
                "invalid_request_error",
            )),
        )
            .into_response();
    }
    let model_req = body
        .get("model")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let Some(resolved) = resolve_compat(&state.config, model_req.as_deref()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(openai_error(
                "nenhum provider/modelo configurado para gera??o de imagem",
                "invalid_request_error",
            )),
        )
            .into_response();
    };
    let model = if let Some(m) = model_req {
        if m.contains('/') {
            m.split_once('/').map(|x| x.1.to_string()).unwrap_or(m)
        } else {
            m
        }
    } else {
        "dall-e-3".to_string()
    };
    let mut req = aoryu_core::ImageGenerationRequest::new(model, prompt);
    req.n = body.get("n").and_then(|x| x.as_u64()).map(|v| v as u32);
    req.size = body
        .get("size")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    req.quality = body
        .get("quality")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    req.response_format = body
        .get("response_format")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    req.style = body
        .get("style")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let creds = match aoryu_providers::CredentialManager::new() {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(openai_error(&format!("credenciais: {e}"), "internal_error")),
            )
                .into_response()
        }
    };
    let gw = ApiGateway::new(state.config.clone(), creds).with_catalog(state.catalog.clone());
    match gw.generate_image(&resolved.instance, &req).await {
        Ok(resp) => {
            let data: Vec<Value> = resp
                .images
                .iter()
                .map(|img| {
                    let mut o = serde_json::Map::new();
                    if let Some(u) = &img.url {
                        o.insert("url".into(), Value::String(u.clone()));
                    }
                    if let Some(b) = &img.b64_json {
                        o.insert("b64_json".into(), Value::String(b.clone()));
                    }
                    if let Some(rp) = &img.revised_prompt {
                        o.insert("revised_prompt".into(), Value::String(rp.clone()));
                    }
                    Value::Object(o)
                })
                .collect();
            (
                StatusCode::OK,
                Json(json!({"created": chrono::Utc::now().timestamp(), "data": data})),
            )
                .into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(openai_error(&format!("{e}"), "provider_error")),
        )
            .into_response(),
    }
}

// ---------------------------------------------------------------------------
// Telemetria do Aoryu: /metrics, /props, /slots, /v1/status, /mcp, requests
// ---------------------------------------------------------------------------

fn live_state(state: &DaemonState) -> String {
    if !state.loaded.load(Ordering::SeqCst) {
        "unloaded".into()
    } else if state.active_chats.load(Ordering::SeqCst) > 0 {
        "generating".into()
    } else {
        "idle".into()
    }
}

fn hardware_json(_state: &DaemonState) -> Value {
    let info = aoryu_core::sysinfo::collect();
    let vram_total = info.vram_total_mb.map(|mb| mb * 1024 * 1024);
    let gpu = json!({
        "name": info.gpu_name.clone().unwrap_or_else(|| "GPU não detectada".into()),
        "util": null, "mem_used": null, "mem_total": vram_total,
        "temperature": null, "power": null, "pcie_rx_mb": null, "pcie_tx_mb": null,
    });
    json!({
        "gpus": [gpu],
        "gpu_util": null,
        "gpu_mem_used": null,
        "gpu_mem_total": vram_total,
        "gpu_temp": null,
        "gpu_power": null,
        "cpu_name": info.cpu_name,
        "ram_total": info.ram_total_mb * 1024 * 1024,
        "ram_used": info.ram_used_mb.map(|mb| mb * 1024 * 1024),
    })
}

async fn metrics_body(state: &DaemonState, all_requests: bool) -> Value {
    let buf = state.requests.lock().await;
    let total_requests = buf.len() as u64;
    let prompt_tokens: u64 = buf.iter().map(|r| r.prompt_tokens.unwrap_or(0)).sum();
    let completion_tokens: u64 = buf.iter().map(|r| r.completion_tokens.unwrap_or(0)).sum();
    let errors = buf.iter().filter(|r| r.state == "error").count() as u64;
    let requests: Vec<Value> = {
        let skip = if all_requests {
            0
        } else {
            buf.len().saturating_sub(50)
        };
        buf.iter()
            .skip(skip)
            .map(|r| serde_json::to_value(r).unwrap_or(Value::Null))
            .collect()
    };
    drop(buf);
    let since = state.started_at_epoch;
    json!({
        "live": {"state": live_state(state), "tok_s": *state.last_tok_s.lock().await, "active": state.active_chats.load(Ordering::SeqCst)},
        "engine": {"model": state.config.models.default_model, "loaded": state.loaded.load(Ordering::SeqCst), "provider": state.config.models.default_provider},
        "hardware": hardware_json(state),
        "totals": {"since": since, "requests": total_requests, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "errors": errors},
        "requests": requests,
    })
}

fn prometheus_text(
    state: &DaemonState,
    buf: &std::collections::VecDeque<RequestRecord>,
    tok_s: Option<f64>,
) -> String {
    let total = buf.len();
    let prompt: u64 = buf.iter().map(|r| r.prompt_tokens.unwrap_or(0)).sum();
    let completion: u64 = buf.iter().map(|r| r.completion_tokens.unwrap_or(0)).sum();
    let active = state.active_chats.load(Ordering::SeqCst);
    format!(
        "# TYPE aoryu_requests_total counter\naoryu_requests_total {total}\n\
         # TYPE aoryu_prompt_tokens_total counter\naoryu_prompt_tokens_total {prompt}\n\
         # TYPE aoryu_completion_tokens_total counter\naoryu_completion_tokens_total {completion}\n\
         # TYPE aoryu_active_chats gauge\naoryu_active_chats {active}\n\
         # TYPE aoryu_last_tok_s gauge\naoryu_last_tok_s {}\n\
         # TYPE vllm:num_requests_running gauge\nvllm:num_requests_running {active}\n\
         # TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total {prompt}\n\
         # TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total {completion}\n",
        tok_s.unwrap_or(0.0)
    )
}

async fn metrics(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let accept = headers
        .get("accept")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let wants_prom = q.get("format").map(|f| f == "prometheus").unwrap_or(false)
        || accept.contains("text/plain");
    if wants_prom {
        let buf = state.requests.lock().await;
        let tok = *state.last_tok_s.lock().await;
        let text = prometheus_text(&state, &buf, tok);
        return (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; version=0.0.4",
            )],
            text,
        )
            .into_response();
    }
    let all = q.get("requests").map(|r| r == "all").unwrap_or(false);
    Json(metrics_body(&state, all).await).into_response()
}

async fn metrics_prometheus(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let buf = state.requests.lock().await;
    let tok = *state.last_tok_s.lock().await;
    let text = prometheus_text(&state, &buf, tok);
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        text,
    )
        .into_response()
}

async fn status_v1(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let body = metrics_body(&state, false).await;
    let mut out = body.as_object().cloned().unwrap_or_default();
    if let Some(live) = body.get("live") {
        out.insert(
            "state".into(),
            live.get("state").cloned().unwrap_or(Value::Null),
        );
        out.insert(
            "tok_s".into(),
            live.get("tok_s").cloned().unwrap_or(Value::Null),
        );
    }
    out.insert("model".into(), json!(state.config.models.default_model));
    out.insert("loaded".into(), json!(state.loaded.load(Ordering::SeqCst)));
    Json(Value::Object(out)).into_response()
}

async fn props(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({
        "model": state.config.models.default_model,
        "model_alias": state.config.models.default_model,
        "model_path": state.config.models.default_model,
        "default_generation_settings": {"n_ctx": 32768, "temperature": 0.7},
        "total_slots": 1,
        "endpoint": format!("http://{}:{}", state.config.daemon.host, state.config.daemon.port),
    }))
    .into_response()
}

async fn slots(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let active = state.active_chats.load(Ordering::SeqCst);
    Json(json!([{"id": 0, "n_pid": null, "state": if active > 0 { "processing" } else { "idle" }, "is_processing": active > 0, "n_prompt_tokens": 0, "next_token": null}])).into_response()
}

async fn slot_action(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Path(_id): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let _ = &state;
    let action = q.get("action").map(|s| s.as_str()).unwrap_or("");
    let msg = format!("sessões em arquivo (slots?action={action}) não implementadas no AORYU ainda; use /sessions do daemon");
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(openai_error(&msg, "not_implemented")),
    )
        .into_response()
}

async fn mcp_info(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let servers: Vec<Value> = state.config.mcp.servers.iter().map(|s| json!({
        "name": s.name, "command": s.command, "enabled": s.enabled, "tools": [], "state": if s.enabled { "configured" } else { "disabled" },
    })).collect();
    Json(json!({"servers": servers, "note": "tools são descobertas pelo agent loop do AORYU (aoryu mcp / REPL /mcp)"})).into_response()
}

async fn api_requests(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let buf = state.requests.lock().await;
    if let Some(id) = q.get("id") {
        return match buf.iter().find(|r| &r.id == id) {
            Some(r) => Json(serde_json::to_value(r).unwrap_or(Value::Null)).into_response(),
            None => (
                StatusCode::NOT_FOUND,
                Json(openai_error(
                    "requisição não encontrada no anel atual",
                    "not_found",
                )),
            )
                .into_response(),
        };
    }
    let requests: Vec<Value> = buf
        .iter()
        .rev()
        .map(|r| serde_json::to_value(r).unwrap_or(Value::Null))
        .collect();
    Json(json!({"requests": requests})).into_response()
}

async fn expert_heat(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    Json(json!({"configured": false})).into_response()
}

async fn load_model(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    state.loaded.store(true, Ordering::SeqCst);
    Json(json!({"ok": true, "loaded": true, "model": state.config.models.default_model, "provider": state.config.models.default_provider})).into_response()
}

async fn unload_model(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    state.loaded.store(false, Ordering::SeqCst);
    Json(json!({"ok": true, "loaded": false, "model": state.config.models.default_model}))
        .into_response()
}

async fn get_settings(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let shared = state.shared_settings.lock().await.is_some();
    Json(json!({"shared": shared})).into_response()
}

async fn post_settings(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    let defaults = body.get("defaults").cloned().unwrap_or(Value::Null);
    *state.shared_settings.lock().await = if defaults.is_null() {
        None
    } else {
        Some(defaults)
    };
    Json(json!({"ok": true, "shared": state.shared_settings.lock().await.is_some()}))
        .into_response()
}

async fn get_config_aoryu(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    // Sem chaves editáveis nesta UI: o cartão de config some sozinho.
    // A configuração real do AORYU vive em `aoryu config` / GET /config.
    Json(json!({"keys": []})).into_response()
}

async fn post_config_aoryu(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    (StatusCode::NOT_IMPLEMENTED, Json(openai_error("edição de config pela web do Aoryu não suportada no AORYU; use `aoryu config --set k=v`", "not_implemented"))).into_response()
}

async fn shutdown(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
) -> axum::response::Response {
    if !check_auth(&state, &headers) {
        return unauthorized();
    }
    state.loaded.store(false, Ordering::SeqCst);
    state.shutdown.notify_waiters();
    Json(json!({"ok": true, "shutting_down": true})).into_response()
}

/// Router compatível na raiz. Sem `/config`: essa rota já é a config do
/// próprio daemon AORYU (a UI vanilla aninhada usa o router completo).
pub fn compat_router_root() -> Router<Arc<DaemonState>> {
    compat_routes(false)
}

/// Router compatível montável em `/aoryu` (a UI vanilla usa URLs relativas;
/// o monitor antigo usa absolutas, que a raiz também atende).
pub fn compat_router() -> Router<Arc<DaemonState>> {
    compat_routes(true)
}

fn compat_routes(with_config: bool) -> Router<Arc<DaemonState>> {
    let mut r = Router::new()
        .route("/v1/models", get(list_models_v1))
        .route("/v1/models/{id}", get(get_model_v1))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses_api))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/images/generations", post(images_generations))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/status", get(status_v1))
        .route("/props", get(props))
        .route("/slots", get(slots))
        .route("/slots/{id}", post(slot_action))
        .route("/metrics", get(metrics))
        .route("/metrics/prometheus", get(metrics_prometheus))
        .route("/mcp", get(mcp_info))
        .route("/api/requests", get(api_requests))
        .route("/api-monitor", get(api_requests))
        .route("/api/expert-heat", get(expert_heat))
        .route("/load", post(load_model))
        .route("/unload", post(unload_model))
        .route("/settings", get(get_settings).post(post_settings))
        .route("/shutdown", post(shutdown));
    if with_config {
        r = r.route("/config", get(get_config_aoryu).post(post_config_aoryu));
    }
    r
}
