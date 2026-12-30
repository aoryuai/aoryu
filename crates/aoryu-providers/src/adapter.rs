//! Adaptadores de provedores por protocolo.
//!
//! Contratos separados por capacidade: um adaptador anuncia apenas o que
//! realmente implementa. Operação não suportada retorna erro explícito —
//! nunca simulamos endpoints inexistentes.

use aoryu_core::{
    AoryuError, AudioSpeechRequest, AudioSpeechResponse, AudioTranscriptionRequest,
    AudioTranscriptionResponse, ChatRequest, ChatResponse, ConnectionStatus,
    ImageGenerationRequest, ImageGenerationResponse, ModelInfo, Result, StreamEvent,
};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Contexto de execução de uma conta de provedor.
#[derive(Debug, Clone)]
pub struct ProviderContext {
    pub provider_id: String,
    pub instance_id: String,
    pub account_name: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub region: Option<String>,
    pub deployment: Option<String>,
    pub custom_headers: HashMap<String, String>,
    pub timeout_secs: u64,
}

impl ProviderContext {
    pub fn new(provider_id: &str, base_url: &str) -> Self {
        Self {
            provider_id: provider_id.to_string(),
            instance_id: String::new(),
            account_name: String::new(),
            base_url: base_url.to_string(),
            api_key: None,
            region: None,
            deployment: None,
            custom_headers: HashMap::new(),
            timeout_secs: 120,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConnectionReport {
    pub status: ConnectionStatus,
    pub latency_ms: Option<u64>,
    pub models_found: usize,
    pub message: String,
    pub checked_at: String,
}

#[derive(Debug, Clone)]
pub struct ProviderHealth {
    pub status: ConnectionStatus,
    pub latency_ms: Option<u64>,
    pub message: String,
}

/// Contrato comum mínimo. Capacidades especializadas são traits separadas.
#[async_trait]
pub trait ProviderAdapter: Send + Sync {
    fn provider_id(&self) -> &str;
    fn protocol(&self) -> aoryu_core::ApiProtocol;

    async fn validate_connection(&self, ctx: &ProviderContext) -> Result<ConnectionReport>;
    async fn discover_models(&self, ctx: &ProviderContext) -> Result<Vec<ModelInfo>>;
    async fn execute_chat(&self, req: &ChatRequest, ctx: &ProviderContext) -> Result<ChatResponse>;
    async fn health_check(&self, ctx: &ProviderContext) -> Result<ProviderHealth> {
        let r = self.validate_connection(ctx).await?;
        Ok(ProviderHealth {
            status: r.status,
            latency_ms: r.latency_ms,
            message: r.message,
        })
    }

    /// Streaming é opcional por protocolo; padrão = não suportado.
    async fn execute_chat_stream(
        &self,
        _req: &ChatRequest,
        _ctx: &ProviderContext,
    ) -> Result<Vec<StreamEvent>> {
        Err(AoryuError::UnsupportedCapability(format!(
            "streaming não implementado para {}",
            self.provider_id()
        )))
    }

    /// Streaming com callback por evento e cancelamento cooperativo.
    /// Padrão: coleta via `execute_chat_stream` e replaya (ainda assim
    /// entrega thinking/texto de forma ordenada e respeita `cancel`).
    /// Adaptadores com SSE real sobrescrevem para entrega incremental.
    /// Retorna `false` do callback ou `cancel=true` ⇒ `Err(Cancelled)`.
    async fn execute_chat_stream_cb(
        &self,
        req: &ChatRequest,
        ctx: &ProviderContext,
        cancel: &std::sync::atomic::AtomicBool,
        on: &(dyn Fn(StreamEvent) -> bool + Send + Sync),
    ) -> Result<ChatResponse> {
        let events = self.execute_chat_stream(req, ctx).await?;
        let mut text = String::new();
        let mut usage = aoryu_core::Usage::default();
        for ev in events {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(AoryuError::Cancelled);
            }
            match &ev {
                StreamEvent::TextDelta { text: t } => text.push_str(t),
                StreamEvent::Usage { usage: u } => usage = u.clone(),
                _ => {}
            }
            if !on(ev) {
                return Err(AoryuError::Cancelled);
            }
        }
        Ok(ChatResponse {
            text,
            tool_calls: None,
            usage,
            model: Some(req.model.clone()),
            request_id: None,
            raw: None,
        })
    }

    /// Embeddings (opcional).
    async fn execute_embeddings(
        &self,
        _input: &[String],
        _model: &str,
        _ctx: &ProviderContext,
    ) -> Result<Vec<Vec<f32>>> {
        Err(AoryuError::UnsupportedCapability(format!(
            "embeddings não suportado por {}",
            self.provider_id()
        )))
    }

    /// Gera??o de imagem (opcional).
    async fn generate_image(
        &self,
        _req: &ImageGenerationRequest,
        _ctx: &ProviderContext,
    ) -> Result<ImageGenerationResponse> {
        Err(AoryuError::UnsupportedCapability(format!(
            "gera??o de imagem n?o suportada por {}",
            self.provider_id()
        )))
    }

    /// Gera??o de ?udio/fala TTS (opcional).
    async fn generate_speech(
        &self,
        _req: &AudioSpeechRequest,
        _ctx: &ProviderContext,
    ) -> Result<AudioSpeechResponse> {
        Err(AoryuError::UnsupportedCapability(format!(
            "gera??o de ?udio (TTS) n?o suportada por {}",
            self.provider_id()
        )))
    }

    /// Transcri??o de ?udio STT (opcional).
    async fn transcribe_audio(
        &self,
        _req: &AudioTranscriptionRequest,
        _ctx: &ProviderContext,
    ) -> Result<AudioTranscriptionResponse> {
        Err(AoryuError::UnsupportedCapability(format!(
            "transcri??o de ?udio n?o suportada por {}",
            self.provider_id()
        )))
    }
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

pub fn http_client(timeout_secs: u64) -> reqwest::Client {
    let env_t = std::env::var("AORYU_HTTP_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok());
    let t = env_t.unwrap_or(timeout_secs).max(30);
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(t))
        .user_agent(concat!("AORYU-AI/", env!("CARGO_PKG_VERSION")))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

pub fn apply_headers(
    req: reqwest::RequestBuilder,
    ctx: &ProviderContext,
) -> reqwest::RequestBuilder {
    let mut req = req;
    for (k, v) in &ctx.custom_headers {
        req = req.header(k.as_str(), v.as_str());
    }
    req
}

pub async fn ensure_ok(resp: reqwest::Response, provider: &str) -> Result<Value> {
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if (200..300).contains(&status) {
        if text.trim().is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_str(&text)
            .map_err(|e| AoryuError::Other(format!("{provider}: resposta inválida: {e}")))
    } else {
        Err(AoryuError::from_http_status(provider, status, &text))
    }
}

pub fn bearer(ctx: &ProviderContext) -> String {
    match &ctx.api_key {
        Some(k) if !k.is_empty() => format!("Bearer {k}"),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// OpenAI / OpenAI-compatible
// ---------------------------------------------------------------------------

pub struct OpenAiAdapter {
    pub provider_id: String,
}

impl OpenAiAdapter {
    pub fn new(provider_id: &str) -> Self {
        Self {
            provider_id: provider_id.to_string(),
        }
    }
}

#[async_trait]
impl ProviderAdapter for OpenAiAdapter {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }
    fn protocol(&self) -> aoryu_core::ApiProtocol {
        aoryu_core::ApiProtocol::OpenAi
    }

    async fn validate_connection(&self, ctx: &ProviderContext) -> Result<ConnectionReport> {
        let start = Instant::now();
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/models", ctx.base_url.trim_end_matches('/'));
        let req = apply_headers(client.get(&url), ctx);
        let req = if ctx.api_key.is_some() {
            req.bearer_auth(ctx.api_key.clone().unwrap())
        } else {
            req
        };
        match req.send().await {
            Ok(resp) => {
                let latency = start.elapsed().as_millis() as u64;
                let status_code = resp.status().as_u16();
                if (200..300).contains(&status_code) {
                    let v: Value = resp.json().await.unwrap_or(json!({}));
                    let count = v
                        .get("data")
                        .and_then(|d| d.as_array())
                        .map(|a| a.len())
                        .unwrap_or(0);
                    // OpenRouter: GET /models é público e NÃO valida a chave.
                    // Verificamos a chave em GET /auth/key (documentado) quando há credencial.
                    if self.provider_id == "openrouter" {
                        if let Some(key) = &ctx.api_key {
                            if !key.is_empty() {
                                let auth_url =
                                    format!("{}/auth/key", ctx.base_url.trim_end_matches('/'));
                                let auth_req = apply_headers(client.get(&auth_url), ctx)
                                    .bearer_auth(key.clone());
                                match auth_req.send().await {
                                    Ok(ar)
                                        if ar.status().as_u16() == 401
                                            || ar.status().as_u16() == 403 =>
                                    {
                                        return Ok(ConnectionReport {
                                            status: ConnectionStatus::InvalidCredentials,
                                            latency_ms: Some(latency),
                                            models_found: count,
                                            message: "openrouter: chave rejeitada em /auth/key (401) — verifique a API key".to_string(),
                                            checked_at: chrono::Utc::now().to_rfc3339(),
                                        });
                                    }
                                    Ok(ar) if ar.status().is_success() => {
                                        return Ok(ConnectionReport {
                                            status: ConnectionStatus::Connected,
                                            latency_ms: Some(latency),
                                            models_found: count,
                                            message: format!("openrouter conectado e chave validada em /auth/key ({count} modelos públicos)"),
                                            checked_at: chrono::Utc::now().to_rfc3339(),
                                        });
                                    }
                                    _ => {
                                        // /auth/key indisponível: não afirmamos validação da chave.
                                        return Ok(ConnectionReport {
                                            status: ConnectionStatus::Connected,
                                            latency_ms: Some(latency),
                                            models_found: count,
                                            message: format!("openrouter: /models público OK ({count} modelos); não foi possível validar a chave em /auth/key"),
                                            checked_at: chrono::Utc::now().to_rfc3339(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    Ok(ConnectionReport {
                        status: ConnectionStatus::Connected,
                        latency_ms: Some(latency),
                        models_found: count,
                        message: format!(
                            "{} conectado ({count} modelos listados)",
                            self.provider_id
                        ),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                } else {
                    let body = resp.text().await.unwrap_or_default();
                    let err = AoryuError::from_http_status(&self.provider_id, status_code, &body);
                    let st = match err {
                        AoryuError::InvalidCredential(_) => ConnectionStatus::InvalidCredentials,
                        AoryuError::RateLimited(_) => ConnectionStatus::RateLimited,
                        AoryuError::ServiceUnavailable(_) => ConnectionStatus::ServiceUnavailable,
                        _ => ConnectionStatus::Unknown,
                    };
                    Ok(ConnectionReport {
                        status: st,
                        latency_ms: Some(latency),
                        models_found: 0,
                        message: err.to_string(),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                }
            }
            Err(e) => Ok(ConnectionReport {
                status: ConnectionStatus::NetworkError,
                latency_ms: Some(start.elapsed().as_millis() as u64),
                models_found: 0,
                message: format!("erro de rede: {e}"),
                checked_at: chrono::Utc::now().to_rfc3339(),
            }),
        }
    }

    async fn discover_models(&self, ctx: &ProviderContext) -> Result<Vec<ModelInfo>> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/models", ctx.base_url.trim_end_matches('/'));
        let req = apply_headers(client.get(&url), ctx);
        let req = if let Some(k) = &ctx.api_key {
            req.bearer_auth(k.clone())
        } else {
            req
        };
        let resp = req
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, &self.provider_id).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for m in arr {
                if let Some(id) = m.get("id").and_then(|x| x.as_str()) {
                    let mut info = ModelInfo::new(
                        id,
                        &self.provider_id,
                        format!("provider:{}", self.provider_id),
                    );
                    info.accessible = true;
                    info.confidence = aoryu_core::Confidence::ProviderReported;
                    info.updated_at = Some(chrono::Utc::now().to_rfc3339());
                    if let Some(owned) = m.get("owned_by").and_then(|x| x.as_str()) {
                        info.creator = Some(owned.to_string());
                    }
                    out.push(info);
                }
            }
        }
        Ok(out)
    }

    async fn execute_chat(&self, req: &ChatRequest, ctx: &ProviderContext) -> Result<ChatResponse> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/chat/completions", ctx.base_url.trim_end_matches('/'));
        let mut body = json!({
            "model": req.model,
            "messages": req.messages.iter().map(|m| {
                let mut msg = json!({ "role": m.role.as_str(), "content": m.content });
                if let Some(tc) = &m.tool_calls { msg["tool_calls"] = tc.clone(); }
                if let Some(id) = &m.tool_call_id { msg["tool_call_id"] = json!(id); }
                msg
            }).collect::<Vec<_>>(),
            "stream": false,
        });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(t) = req.max_tokens {
            body["max_tokens"] = json!(t);
        }
        if let Some(t) = req.top_p {
            body["top_p"] = json!(t);
        }
        if !req.tools.is_empty() {
            body["tools"] = json!(req.tools.iter().map(|t| json!({
                "type": "function",
                "function": { "name": t.name, "description": t.description, "parameters": t.parameters }
            })).collect::<Vec<_>>());
        }
        for (k, v) in &req.provider_options {
            body[k] = v.clone();
        }
        let r = apply_headers(client.post(&url).json(&body), ctx);
        let r = if let Some(k) = &ctx.api_key {
            r.bearer_auth(k.clone())
        } else {
            r
        };
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, &self.provider_id).await?;
        parse_openai_chat(&v)
    }

    async fn execute_chat_stream(
        &self,
        req: &ChatRequest,
        ctx: &ProviderContext,
    ) -> Result<Vec<StreamEvent>> {
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<StreamEvent>::new()));
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let sink = events.clone();
        let _ = self
            .execute_chat_stream_cb(req, ctx, &cancel, &move |ev| {
                sink.lock().unwrap().push(ev);
                true
            })
            .await?;
        let mut guard = events.lock().unwrap();
        Ok(std::mem::take(&mut *guard))
    }

    async fn execute_chat_stream_cb(
        &self,
        req: &ChatRequest,
        ctx: &ProviderContext,
        cancel: &std::sync::atomic::AtomicBool,
        on: &(dyn Fn(StreamEvent) -> bool + Send + Sync),
    ) -> Result<ChatResponse> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/chat/completions", ctx.base_url.trim_end_matches('/'));
        let mut body = json!({
            "model": req.model,
            "messages": req.messages.iter().map(|m| {
                let mut msg = json!({ "role": m.role.as_str(), "content": m.content });
                if let Some(tc) = &m.tool_calls { msg["tool_calls"] = tc.clone(); }
                if let Some(id) = &m.tool_call_id { msg["tool_call_id"] = json!(id); }
                msg
            }).collect::<Vec<_>>(),
            "stream": true,
        });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(t) = req.max_tokens {
            body["max_tokens"] = json!(t);
        }
        if let Some(t) = req.top_p {
            body["top_p"] = json!(t);
        }
        if !req.tools.is_empty() {
            body["tools"] = json!(req.tools.iter().map(|t| json!({
                "type": "function",
                "function": { "name": t.name, "description": t.description, "parameters": t.parameters }
            })).collect::<Vec<_>>());
        }
        for (k, v) in &req.provider_options {
            body[k] = v.clone();
        }
        let r = apply_headers(client.post(&url).json(&body), ctx);
        let r = if let Some(k) = &ctx.api_key {
            r.bearer_auth(k.clone())
        } else {
            r
        };
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            return Err(AoryuError::from_http_status(&self.provider_id, code, &text));
        }
        let mut text_acc = String::new();
        let mut usage = aoryu_core::Usage::default();
        let mut model_seen: Option<String> = None;
        let mut think = ThinkSplitter::new();
        // Acumula tool_calls em streaming (index -> id, nome, argumentos JSON).
        let mut tool_acc: Vec<(String, String, String)> = Vec::new();
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        'outer: while let Some(chunk) = stream.next().await {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(AoryuError::Cancelled);
            }
            let chunk = chunk.map_err(|e| AoryuError::Network(format!("{e}")))?;
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    let mut tail = Vec::new();
                    think.flush(&mut tail);
                    let got_text = !text_acc.trim().is_empty();
                    for ev in tail {
                        match &ev {
                            StreamEvent::TextDelta { text } => {
                                text_acc.push_str(text);
                                if !on(ev) {
                                    return Err(AoryuError::Cancelled);
                                }
                            }
                            StreamEvent::ThinkingDelta { text } if !got_text => {
                                // Modelo abriu <think> mas não fechou (ou colocou toda a resposta
                                // no bloco de raciocínio). Promove para texto para não perder a resposta.
                                text_acc.push_str(text);
                                if !on(StreamEvent::TextDelta { text: text.clone() }) {
                                    return Err(AoryuError::Cancelled);
                                }
                            }
                            _ => {
                                if !on(ev) {
                                    return Err(AoryuError::Cancelled);
                                }
                            }
                        }
                    }
                    if !on(StreamEvent::Done {
                        finish_reason: None,
                    }) {
                        return Err(AoryuError::Cancelled);
                    }
                    break 'outer;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(m) = v.get("model").and_then(|x| x.as_str()) {
                        model_seen = Some(m.to_string());
                    }
                    if let Some(tcs) = v
                        .pointer("/choices/0/delta/tool_calls")
                        .and_then(|x| x.as_array())
                    {
                        for tc in tcs {
                            let index =
                                tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                            while tool_acc.len() <= index {
                                tool_acc.push((String::new(), String::new(), String::new()));
                            }
                            if let Some(id) = tc.get("id").and_then(|x| x.as_str()) {
                                if !id.is_empty() {
                                    tool_acc[index].0 = id.to_string();
                                }
                            }
                            if let Some(f) = tc.get("function") {
                                if let Some(n) = f.get("name").and_then(|x| x.as_str()) {
                                    tool_acc[index].1.push_str(n);
                                }
                                if let Some(a) = f.get("arguments").and_then(|x| x.as_str()) {
                                    tool_acc[index].2.push_str(a);
                                }
                            }
                        }
                    }
                    for ev in extract_stream_deltas(&v, &mut think) {
                        match &ev {
                            StreamEvent::TextDelta { text } => text_acc.push_str(text),
                            StreamEvent::Usage { usage: u } => usage = u.clone(),
                            _ => {}
                        }
                        if cancel.load(std::sync::atomic::Ordering::Relaxed) || !on(ev) {
                            return Err(AoryuError::Cancelled);
                        }
                    }
                }
            }
        }
        // Stream encerrou sem [DONE]: flush do buffer pendente do splitter.
        {
            let mut tail = Vec::new();
            think.flush(&mut tail);
            let got_text = !text_acc.trim().is_empty();
            for ev in tail {
                match &ev {
                    StreamEvent::TextDelta { text } => {
                        text_acc.push_str(text);
                        if !on(ev) {
                            return Err(AoryuError::Cancelled);
                        }
                    }
                    StreamEvent::ThinkingDelta { text } if !got_text => {
                        text_acc.push_str(text);
                        if !on(StreamEvent::TextDelta { text: text.clone() }) {
                            return Err(AoryuError::Cancelled);
                        }
                    }
                    _ => {
                        if !on(ev) {
                            return Err(AoryuError::Cancelled);
                        }
                    }
                }
            }
        }
        let tool_calls = if tool_acc.is_empty() {
            None
        } else {
            let items: Vec<Value> = tool_acc
                .into_iter()
                .filter(|(_, name, _)| !name.is_empty())
                .map(|(id, name, args)| {
                    let id_val = if id.is_empty() { Value::Null } else { json!(id) };
                    json!({"id": id_val, "type": "function", "function": {"name": name, "arguments": args}})
                })
                .collect();
            if items.is_empty() {
                None
            } else {
                Some(json!(items))
            }
        };
        Ok(ChatResponse {
            text: text_acc,
            tool_calls,
            usage,
            model: model_seen,
            request_id: None,
            raw: None,
        })
    }

    async fn execute_embeddings(
        &self,
        input: &[String],
        model: &str,
        ctx: &ProviderContext,
    ) -> Result<Vec<Vec<f32>>> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/embeddings", ctx.base_url.trim_end_matches('/'));
        let body = json!({ "model": model, "input": input });
        let r = apply_headers(client.post(&url).json(&body), ctx);
        let r = if let Some(k) = &ctx.api_key {
            r.bearer_auth(k.clone())
        } else {
            r
        };
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, &self.provider_id).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for item in arr {
                if let Some(emb) = item.get("embedding").and_then(|e| e.as_array()) {
                    out.push(
                        emb.iter()
                            .filter_map(|n| n.as_f64().map(|f| f as f32))
                            .collect(),
                    );
                }
            }
        }
        Ok(out)
    }

    async fn generate_image(
        &self,
        req: &ImageGenerationRequest,
        ctx: &ProviderContext,
    ) -> Result<ImageGenerationResponse> {
        let client = http_client(ctx.timeout_secs.max(120));
        let url = format!("{}/images/generations", ctx.base_url.trim_end_matches('/'));
        let mut body = json!({ "model": req.model, "prompt": req.prompt });
        if let Some(n) = req.n {
            body["n"] = json!(n);
        }
        if let Some(s) = &req.size {
            body["size"] = json!(s);
        }
        if let Some(q) = &req.quality {
            body["quality"] = json!(q);
        }
        if let Some(f) = &req.response_format {
            body["response_format"] = json!(f);
        }
        if let Some(s) = &req.style {
            body["style"] = json!(s);
        }
        for (k, v) in &req.provider_options {
            body[k] = v.clone();
        }
        let r = apply_headers(client.post(&url).json(&body), ctx);
        let r = if let Some(k) = &ctx.api_key {
            r.bearer_auth(k.clone())
        } else {
            r
        };
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, &self.provider_id).await?;
        let mut images = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for item in arr {
                images.push(aoryu_core::GeneratedImage {
                    url: item
                        .get("url")
                        .and_then(|x| x.as_str())
                        .map(|s| s.to_string()),
                    b64_json: item
                        .get("b64_json")
                        .and_then(|x| x.as_str())
                        .map(|s| s.to_string()),
                    revised_prompt: item
                        .get("revised_prompt")
                        .and_then(|x| x.as_str())
                        .map(|s| s.to_string()),
                    mime: Some("image/png".to_string()),
                });
            }
        }
        Ok(ImageGenerationResponse {
            images,
            model: Some(req.model.clone()),
            request_id: v
                .get("id")
                .and_then(|i| i.as_str())
                .map(|s| s.to_string())
                .or_else(|| v.get("created").map(|c| c.to_string())),
            raw: Some(v),
        })
    }

    async fn generate_speech(
        &self,
        req: &AudioSpeechRequest,
        ctx: &ProviderContext,
    ) -> Result<AudioSpeechResponse> {
        let client = http_client(ctx.timeout_secs.max(120));
        let url = format!("{}/audio/speech", ctx.base_url.trim_end_matches('/'));
        let mut body = json!({ "model": req.model, "input": req.input });
        if let Some(v) = &req.voice {
            body["voice"] = json!(v);
        } else {
            body["voice"] = json!("alloy");
        }
        let fmt = req.format.clone().unwrap_or_else(|| "mp3".to_string());
        body["response_format"] = json!(fmt);
        if let Some(s) = req.speed {
            body["speed"] = json!(s);
        }
        if let Some(i) = &req.instructions {
            body["instructions"] = json!(i);
        }
        for (k, v) in &req.provider_options {
            body[k] = v.clone();
        }
        let r = apply_headers(client.post(&url).json(&body), ctx);
        let r = if let Some(k) = &ctx.api_key {
            r.bearer_auth(k.clone())
        } else {
            r
        };
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        if !(200..300).contains(&status) {
            let text = String::from_utf8_lossy(&bytes).to_string();
            return Err(AoryuError::from_http_status(
                &self.provider_id,
                status,
                &text,
            ));
        }
        let mime = headers
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| match fmt.as_str() {
                "wav" => "audio/wav".to_string(),
                "opus" => "audio/opus".to_string(),
                "aac" => "audio/aac".to_string(),
                "flac" => "audio/flac".to_string(),
                "pcm" => "audio/pcm".to_string(),
                _ => "audio/mpeg".to_string(),
            });
        Ok(AudioSpeechResponse {
            audio: bytes.to_vec(),
            mime: Some(mime),
            format: Some(fmt),
            model: Some(req.model.clone()),
            request_id: None,
        })
    }

    async fn transcribe_audio(
        &self,
        req: &AudioTranscriptionRequest,
        ctx: &ProviderContext,
    ) -> Result<AudioTranscriptionResponse> {
        let client = http_client(ctx.timeout_secs.max(120));
        let url = format!(
            "{}/audio/transcriptions",
            ctx.base_url.trim_end_matches('/')
        );
        let part = reqwest::multipart::Part::bytes(req.audio.clone())
            .file_name(req.filename.clone())
            .mime_str(&mime_for_audio_filename(&req.filename))
            .unwrap_or_else(|_| {
                reqwest::multipart::Part::bytes(req.audio.clone()).file_name(req.filename.clone())
            });
        let mut form = reqwest::multipart::Form::new()
            .text("model", req.model.clone())
            .part("file", part);
        if let Some(lang) = &req.language {
            form = form.text("language", lang.clone());
        }
        if let Some(p) = &req.prompt {
            form = form.text("prompt", p.clone());
        }
        if let Some(t) = req.temperature {
            form = form.text("temperature", t.to_string());
        }
        form = form.text("response_format", "json");
        for (k, v) in &req.provider_options {
            let val = match v {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            form = form.text(k.clone(), val);
        }
        let r = apply_headers(client.post(&url).multipart(form), ctx);
        let r = if let Some(k) = &ctx.api_key {
            r.bearer_auth(k.clone())
        } else {
            r
        };
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, &self.provider_id).await?;
        let text = v
            .get("text")
            .and_then(|x| x.as_str())
            .unwrap_or_default()
            .to_string();
        Ok(AudioTranscriptionResponse {
            text,
            language: v
                .get("language")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string()),
            duration_secs: v.get("duration").and_then(|x| x.as_f64()).map(|f| f as f32),
            model: Some(req.model.clone()),
            request_id: None,
            raw: Some(v),
        })
    }
}

fn mime_for_audio_filename(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".wav") {
        return "audio/wav".into();
    }
    if lower.ends_with(".mp3") {
        return "audio/mpeg".into();
    }
    if lower.ends_with(".m4a") {
        return "audio/mp4".into();
    }
    if lower.ends_with(".ogg") {
        return "audio/ogg".into();
    }
    if lower.ends_with(".flac") {
        return "audio/flac".into();
    }
    if lower.ends_with(".webm") {
        return "audio/webm".into();
    }
    if lower.ends_with(".aac") {
        return "audio/aac".into();
    }
    if lower.ends_with(".opus") {
        return "audio/opus".into();
    }
    "application/octet-stream".into()
}

pub fn parse_openai_chat(v: &Value) -> Result<ChatResponse> {
    let content = v
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .unwrap_or_default()
        .to_string();
    // Alguns modelos "reasoning" devolvem a resposta só em reasoning_content.
    let text = if !content.trim().is_empty() {
        content
    } else {
        v.pointer("/choices/0/message/reasoning_content")
            .or_else(|| v.pointer("/choices/0/message/reasoning"))
            .and_then(|c| c.as_str())
            .unwrap_or_default()
            .to_string()
    };
    let tool_calls = v.pointer("/choices/0/message/tool_calls").cloned();
    let usage = v.get("usage").map(parse_openai_usage).unwrap_or_default();
    Ok(ChatResponse {
        text,
        tool_calls,
        usage,
        model: v
            .get("model")
            .and_then(|m| m.as_str())
            .map(|s| s.to_string()),
        request_id: v.get("id").and_then(|i| i.as_str()).map(|s| s.to_string()),
        raw: Some(v.clone()),
    })
}

/// Divide deltas de conteúdo entre raciocínio (`<think>…</think>`) e texto,
/// tolerando marcadores partidos entre chunks (buffers parciais).
#[derive(Debug, Default)]
pub struct ThinkSplitter {
    in_think: bool,
    pending: String,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

fn holdback_len(buf: &str, marker: &str) -> usize {
    let max = buf.len().min(marker.len().saturating_sub(1));
    for n in (1..=max).rev() {
        if buf.ends_with(&marker[..n]) {
            return n;
        }
    }
    0
}

impl ThinkSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, text: &str, out: &mut Vec<StreamEvent>) {
        self.pending.push_str(text);
        loop {
            if self.in_think {
                match self.pending.find(THINK_CLOSE) {
                    Some(pos) => {
                        let before: String = self.pending.drain(..pos).collect();
                        self.pending.drain(..THINK_CLOSE.len());
                        if !before.is_empty() {
                            out.push(StreamEvent::ThinkingDelta { text: before });
                        }
                        self.in_think = false;
                        continue;
                    }
                    None => {
                        let keep = holdback_len(&self.pending, THINK_CLOSE);
                        let emit_len = self.pending.len() - keep;
                        if emit_len > 0 {
                            let chunk: String = self.pending.drain(..emit_len).collect();
                            out.push(StreamEvent::ThinkingDelta { text: chunk });
                        }
                        break;
                    }
                }
            } else {
                match self.pending.find(THINK_OPEN) {
                    Some(pos) => {
                        let before: String = self.pending.drain(..pos).collect();
                        self.pending.drain(..THINK_OPEN.len());
                        if !before.is_empty() {
                            out.push(StreamEvent::TextDelta { text: before });
                        }
                        self.in_think = true;
                        continue;
                    }
                    None => {
                        let keep = holdback_len(&self.pending, THINK_OPEN);
                        let emit_len = self.pending.len() - keep;
                        if emit_len > 0 {
                            let chunk: String = self.pending.drain(..emit_len).collect();
                            out.push(StreamEvent::TextDelta { text: chunk });
                        }
                        break;
                    }
                }
            }
        }
    }

    pub fn flush(&mut self, out: &mut Vec<StreamEvent>) {
        if self.pending.is_empty() {
            return;
        }
        let rest = std::mem::take(&mut self.pending);
        if self.in_think {
            out.push(StreamEvent::ThinkingDelta { text: rest });
        } else {
            out.push(StreamEvent::TextDelta { text: rest });
        }
        self.in_think = false;
    }
}

/// Extrai eventos de um chunk SSE do formato OpenAI-compatible:
/// `delta.reasoning_content`/`reasoning` → thinking; `delta.content` →
/// texto (com divisão `<think>`); `usage` → Usage.
pub fn extract_stream_deltas(v: &Value, think: &mut ThinkSplitter) -> Vec<StreamEvent> {
    let mut out = Vec::new();
    for key in ["reasoning_content", "reasoning"] {
        if let Some(r) = v
            .pointer(&format!("/choices/0/delta/{key}"))
            .and_then(|c| c.as_str())
        {
            if !r.is_empty() {
                out.push(StreamEvent::ThinkingDelta {
                    text: r.to_string(),
                });
            }
        }
    }
    if let Some(content) = v
        .pointer("/choices/0/delta/content")
        .and_then(|c| c.as_str())
    {
        if !content.is_empty() {
            think.push(content, &mut out);
        }
    }
    if let Some(usage) = v.get("usage") {
        out.push(StreamEvent::Usage {
            usage: parse_openai_usage(usage),
        });
    }
    out
}

pub fn parse_openai_usage(u: &Value) -> aoryu_core::Usage {
    aoryu_core::Usage {
        input_tokens: u.get("prompt_tokens").and_then(|x| x.as_u64()),
        output_tokens: u.get("completion_tokens").and_then(|x| x.as_u64()),
        reasoning_tokens: u
            .pointer("/completion_tokens_details/reasoning_tokens")
            .and_then(|x| x.as_u64()),
        cached_input_tokens: u
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(|x| x.as_u64()),
        total_tokens: u.get("total_tokens").and_then(|x| x.as_u64()),
    }
}

// ---------------------------------------------------------------------------
// Anthropic (Messages API)
// ---------------------------------------------------------------------------

pub struct AnthropicAdapter;

#[async_trait]
impl ProviderAdapter for AnthropicAdapter {
    fn provider_id(&self) -> &str {
        "anthropic"
    }
    fn protocol(&self) -> aoryu_core::ApiProtocol {
        aoryu_core::ApiProtocol::Anthropic
    }

    async fn validate_connection(&self, ctx: &ProviderContext) -> Result<ConnectionReport> {
        // Anthropic não possui GET /models público estável em todas as contas;
        // validamos com uma requisição mínima de contagem? Usamos /models quando
        // disponível e, se 404, tentamos uma mensagem mínima apenas se houver chave.
        let start = Instant::now();
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/models", ctx.base_url.trim_end_matches('/'));
        let mut req =
            apply_headers(client.get(&url), ctx).header("anthropic-version", "2023-06-01");
        if let Some(k) = &ctx.api_key {
            req = req.header("x-api-key", k.as_str());
        }
        match req.send().await {
            Ok(resp) => {
                let latency = start.elapsed().as_millis() as u64;
                let code = resp.status().as_u16();
                if (200..300).contains(&code) {
                    let v: Value = resp.json().await.unwrap_or(json!({}));
                    let count = v
                        .get("data")
                        .and_then(|d| d.as_array())
                        .map(|a| a.len())
                        .unwrap_or(0);
                    Ok(ConnectionReport {
                        status: ConnectionStatus::Connected,
                        latency_ms: Some(latency),
                        models_found: count,
                        message: format!("anthropic conectado ({count} modelos)"),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                } else if code == 404 {
                    // Endpoint de listagem indisponível: conexão pode estar ok;
                    // marcamos como conectado apenas se houver chave configurada.
                    let has_key = ctx
                        .api_key
                        .as_deref()
                        .map(|k| !k.is_empty())
                        .unwrap_or(false);
                    Ok(ConnectionReport {
                        status: if has_key { ConnectionStatus::Connected } else { ConnectionStatus::AuthenticationRequired },
                        latency_ms: Some(latency),
                        models_found: 0,
                        message: "anthropic: /models indisponível (404); verifique com uma requisição de chat".to_string(),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                } else {
                    let body = resp.text().await.unwrap_or_default();
                    let err = AoryuError::from_http_status("anthropic", code, &body);
                    Ok(ConnectionReport {
                        status: ConnectionStatus::Unknown,
                        latency_ms: Some(latency),
                        models_found: 0,
                        message: err.to_string(),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                }
            }
            Err(e) => Ok(ConnectionReport {
                status: ConnectionStatus::NetworkError,
                latency_ms: Some(start.elapsed().as_millis() as u64),
                models_found: 0,
                message: format!("erro de rede: {e}"),
                checked_at: chrono::Utc::now().to_rfc3339(),
            }),
        }
    }

    async fn discover_models(&self, ctx: &ProviderContext) -> Result<Vec<ModelInfo>> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/models", ctx.base_url.trim_end_matches('/'));
        let mut req =
            apply_headers(client.get(&url), ctx).header("anthropic-version", "2023-06-01");
        if let Some(k) = &ctx.api_key {
            req = req.header("x-api-key", k.as_str());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        if resp.status().as_u16() == 404 {
            return Err(AoryuError::UnsupportedEndpoint(
                "anthropic: endpoint /models não disponível para esta conta; use cadastro manual ou catálogo".to_string(),
            ));
        }
        let v = ensure_ok(resp, "anthropic").await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for m in arr {
                if let Some(id) = m.get("id").and_then(|x| x.as_str()) {
                    let mut info = ModelInfo::new(id, "anthropic", "provider:anthropic");
                    info.accessible = true;
                    info.confidence = aoryu_core::Confidence::ProviderReported;
                    info.creator = Some("Anthropic".to_string());
                    if let Some(name) = m.get("display_name").and_then(|x| x.as_str()) {
                        info.name = name.to_string();
                    }
                    out.push(info);
                }
            }
        }
        Ok(out)
    }

    async fn execute_chat(&self, req: &ChatRequest, ctx: &ProviderContext) -> Result<ChatResponse> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/messages", ctx.base_url.trim_end_matches('/'));
        // Separar system prompt
        let mut system = String::new();
        let mut messages = Vec::new();
        for m in &req.messages {
            if m.role == aoryu_core::Role::System {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&m.content);
            } else {
                messages.push(json!({ "role": m.role.as_str(), "content": m.content }));
            }
        }
        let mut body = json!({
            "model": req.model,
            "messages": messages,
            "max_tokens": req.max_tokens.unwrap_or(4096),
        });
        if !system.is_empty() {
            body["system"] = json!(system);
        }
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if !req.tools.is_empty() {
            body["tools"] = json!(req
                .tools
                .iter()
                .map(|t| json!({
                    "name": t.name, "description": t.description, "input_schema": t.parameters
                }))
                .collect::<Vec<_>>());
        }
        for (k, v) in &req.provider_options {
            body[k] = v.clone();
        }
        let mut r = apply_headers(client.post(&url).json(&body), ctx)
            .header("anthropic-version", "2023-06-01");
        if let Some(k) = &ctx.api_key {
            r = r.header("x-api-key", k.as_str());
        }
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, "anthropic").await?;
        // Parse: content blocks
        let mut text = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        if let Some(blocks) = v.get("content").and_then(|c| c.as_array()) {
            for b in blocks {
                match b.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(|x| x.as_str()) {
                            text.push_str(t);
                        }
                    }
                    Some("tool_use") => tool_calls.push(b.clone()),
                    _ => {}
                }
            }
        }
        let usage = v
            .get("usage")
            .map(|u| aoryu_core::Usage {
                input_tokens: u.get("input_tokens").and_then(|x| x.as_u64()),
                output_tokens: u.get("output_tokens").and_then(|x| x.as_u64()),
                reasoning_tokens: None,
                cached_input_tokens: u
                    .pointer("/cache_read_input_tokens")
                    .and_then(|x| x.as_u64()),
                total_tokens: None,
            })
            .unwrap_or_default();
        Ok(ChatResponse {
            text,
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(json!(tool_calls))
            },
            usage,
            model: v
                .get("model")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string()),
            request_id: v.get("id").and_then(|i| i.as_str()).map(|s| s.to_string()),
            raw: Some(v),
        })
    }
}

// ---------------------------------------------------------------------------
// Google Gemini (generateContent)
// ---------------------------------------------------------------------------

pub struct GeminiAdapter;

#[async_trait]
impl ProviderAdapter for GeminiAdapter {
    fn provider_id(&self) -> &str {
        "google-gemini"
    }
    fn protocol(&self) -> aoryu_core::ApiProtocol {
        aoryu_core::ApiProtocol::Gemini
    }

    async fn validate_connection(&self, ctx: &ProviderContext) -> Result<ConnectionReport> {
        let start = Instant::now();
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/models", ctx.base_url.trim_end_matches('/'));
        let mut req = apply_headers(client.get(&url), ctx);
        if let Some(k) = &ctx.api_key {
            req = req.header("x-goog-api-key", k.as_str());
        }
        match req.send().await {
            Ok(resp) => {
                let latency = start.elapsed().as_millis() as u64;
                let code = resp.status().as_u16();
                if (200..300).contains(&code) {
                    let v: Value = resp.json().await.unwrap_or(json!({}));
                    let count = v
                        .get("models")
                        .and_then(|d| d.as_array())
                        .map(|a| a.len())
                        .unwrap_or(0);
                    Ok(ConnectionReport {
                        status: ConnectionStatus::Connected,
                        latency_ms: Some(latency),
                        models_found: count,
                        message: format!("gemini conectado ({count} modelos)"),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                } else {
                    let body = resp.text().await.unwrap_or_default();
                    let err = AoryuError::from_http_status("gemini", code, &body);
                    Ok(ConnectionReport {
                        status: ConnectionStatus::Unknown,
                        latency_ms: Some(latency),
                        models_found: 0,
                        message: err.to_string(),
                        checked_at: chrono::Utc::now().to_rfc3339(),
                    })
                }
            }
            Err(e) => Ok(ConnectionReport {
                status: ConnectionStatus::NetworkError,
                latency_ms: Some(start.elapsed().as_millis() as u64),
                models_found: 0,
                message: format!("erro de rede: {e}"),
                checked_at: chrono::Utc::now().to_rfc3339(),
            }),
        }
    }

    async fn discover_models(&self, ctx: &ProviderContext) -> Result<Vec<ModelInfo>> {
        let client = http_client(ctx.timeout_secs);
        let url = format!("{}/models", ctx.base_url.trim_end_matches('/'));
        let mut req = apply_headers(client.get(&url), ctx);
        if let Some(k) = &ctx.api_key {
            req = req.header("x-goog-api-key", k.as_str());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, "gemini").await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("models").and_then(|d| d.as_array()) {
            for m in arr {
                if let Some(name) = m.get("name").and_then(|x| x.as_str()) {
                    let id = name.strip_prefix("models/").unwrap_or(name).to_string();
                    let mut info = ModelInfo::new(id, "google-gemini", "provider:google-gemini");
                    info.accessible = true;
                    info.confidence = aoryu_core::Confidence::ProviderReported;
                    info.creator = Some("Google".to_string());
                    if let Some(dn) = m.get("displayName").and_then(|x| x.as_str()) {
                        info.name = dn.to_string();
                    }
                    if let Some(ctxw) = m.get("inputTokenLimit").and_then(|x| x.as_u64()) {
                        info.context_window = Some(ctxw);
                    }
                    if let Some(mout) = m.get("outputTokenLimit").and_then(|x| x.as_u64()) {
                        info.max_output_tokens = Some(mout);
                    }
                    out.push(info);
                }
            }
        }
        Ok(out)
    }

    async fn execute_chat(&self, req: &ChatRequest, ctx: &ProviderContext) -> Result<ChatResponse> {
        let client = http_client(ctx.timeout_secs);
        let model = req.model.trim_start_matches("models/");
        let url = format!(
            "{}/models/{model}:generateContent",
            ctx.base_url.trim_end_matches('/')
        );
        let mut system_text = String::new();
        let mut contents = Vec::new();
        for m in &req.messages {
            if m.role == aoryu_core::Role::System {
                if !system_text.is_empty() {
                    system_text.push('\n');
                }
                system_text.push_str(&m.content);
            } else {
                contents.push(json!({
                    "role": if m.role == aoryu_core::Role::Assistant { "model" } else { "user" },
                    "parts": [{ "text": m.content }]
                }));
            }
        }
        let mut body = json!({ "contents": contents });
        if !system_text.is_empty() {
            body["systemInstruction"] = json!({ "parts": [{ "text": system_text }] });
        }
        let mut gen_config = json!({});
        if let Some(t) = req.temperature {
            gen_config["temperature"] = json!(t);
        }
        if let Some(t) = req.max_tokens {
            gen_config["maxOutputTokens"] = json!(t);
        }
        if !gen_config.as_object().unwrap().is_empty() {
            body["generationConfig"] = gen_config;
        }
        if !req.tools.is_empty() {
            body["tools"] = json!([{ "functionDeclarations": req.tools.iter().map(|t| json!({
                "name": t.name, "description": t.description, "parameters": t.parameters
            })).collect::<Vec<_>>() }]);
        }
        for (k, v) in &req.provider_options {
            body[k] = v.clone();
        }
        let mut r = apply_headers(client.post(&url).json(&body), ctx);
        if let Some(k) = &ctx.api_key {
            r = r.header("x-goog-api-key", k.as_str());
        }
        let resp = r
            .send()
            .await
            .map_err(|e| AoryuError::Network(format!("{e}")))?;
        let v = ensure_ok(resp, "gemini").await?;
        let text = v
            .pointer("/candidates/0/content/parts")
            .and_then(|p| p.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|part| part.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        // functionCall parts preservadas (formato Gemini) para o loop de ferramentas.
        let tool_calls = v
            .pointer("/candidates/0/content/parts")
            .and_then(|p| p.as_array())
            .map(|arr| {
                let calls: Vec<&Value> = arr
                    .iter()
                    .filter(|part| part.get("functionCall").is_some())
                    .collect();
                if calls.is_empty() {
                    None
                } else {
                    Some(json!(calls))
                }
            })
            .unwrap_or(None);
        let usage = v
            .get("usageMetadata")
            .map(|u| aoryu_core::Usage {
                input_tokens: u.get("promptTokenCount").and_then(|x| x.as_u64()),
                output_tokens: u.get("candidatesTokenCount").and_then(|x| x.as_u64()),
                reasoning_tokens: u.get("thoughtsTokenCount").and_then(|x| x.as_u64()),
                cached_input_tokens: u.get("cachedContentTokenCount").and_then(|x| x.as_u64()),
                total_tokens: u.get("totalTokenCount").and_then(|x| x.as_u64()),
            })
            .unwrap_or_default();
        Ok(ChatResponse {
            text,
            tool_calls,
            usage,
            model: v
                .get("modelVersion")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string()),
            request_id: None,
            raw: Some(v),
        })
    }
}

/// Fábrica de adaptadores por provider_id/protocolo.
pub fn create_adapter(
    provider_id: &str,
    protocol: aoryu_core::ApiProtocol,
) -> Box<dyn ProviderAdapter> {
    match provider_id {
        "anthropic" => Box::new(AnthropicAdapter),
        "google-gemini" | "gemini" => Box::new(GeminiAdapter),
        "openai" => Box::new(OpenAiAdapter::new("openai")),
        _ => {
            // OpenAI-compatible cobre OpenRouter, Groq, Together, locais etc.
            // quando o usuário configurar a base_url correta. O provider_id
            // real é preservado nos metadados do catálogo.
            let _ = protocol;
            Box::new(OpenAiAdapter::new(provider_id))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_creates_adapters() {
        let a = create_adapter("openai", aoryu_core::ApiProtocol::OpenAi);
        assert_eq!(a.provider_id(), "openai");
        let b = create_adapter("anthropic", aoryu_core::ApiProtocol::Anthropic);
        assert_eq!(b.provider_id(), "anthropic");
        let c = create_adapter("openrouter", aoryu_core::ApiProtocol::OpenAiCompatible);
        assert_eq!(c.provider_id(), "openrouter");
    }

    #[test]
    fn parse_openai_response() {
        let v = json!({
            "id": "chatcmpl-1",
            "model": "gpt-test",
            "choices": [{ "message": { "content": "olá" } }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
        });
        let r = parse_openai_chat(&v).unwrap();
        assert_eq!(r.text, "olá");
        assert_eq!(r.usage.input_tokens, Some(5));
    }

    #[test]
    fn think_splitter_handles_chunk_boundaries() {
        let mut s = ThinkSplitter::new();
        let mut out = Vec::new();
        s.push("antes <thi", &mut out);
        s.push("nk>pensando aqui</thi", &mut out);
        s.push("nk>resposta final", &mut out);
        s.flush(&mut out);
        let thinking: String = out
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ThinkingDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        let text: String = out
            .iter()
            .filter_map(|e| match e {
                StreamEvent::TextDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        assert_eq!(
            thinking, "pensando aqui",
            "thinking={thinking:?} eventos={out:?}"
        );
        assert_eq!(text, "antes resposta final", "text={text:?}");
    }

    #[test]
    fn extract_deltas_reasoning_content_becomes_thinking() {
        let mut think = ThinkSplitter::new();
        let v = json!({"choices":[{"delta":{"reasoning_content":"hmm ","content":"oi"}}]});
        let evs = extract_stream_deltas(&v, &mut think);
        assert!(
            evs.iter()
                .any(|e| matches!(e, StreamEvent::ThinkingDelta { text } if text == "hmm ")),
            "{evs:?}"
        );
        assert!(
            evs.iter()
                .any(|e| matches!(e, StreamEvent::TextDelta { text } if text == "oi")),
            "{evs:?}"
        );
    }
}
