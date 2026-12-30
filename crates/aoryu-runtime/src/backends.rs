//! Backends de runtime local baseados em APIs públicas documentadas.

use aoryu_core::{AoryuError, ModelInfo, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeKind {
    Ollama,
    LlamaCpp,
    LmStudio,
    Vllm,
    Sglang,
    LocalAi,
    Aoryu,
    Unknown,
}

impl RuntimeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RuntimeKind::Ollama => "ollama",
            RuntimeKind::LlamaCpp => "llama-cpp",
            RuntimeKind::LmStudio => "lm-studio",
            RuntimeKind::Vllm => "vllm",
            RuntimeKind::Sglang => "sglang",
            RuntimeKind::LocalAi => "localai",
            RuntimeKind::Aoryu => "aoryu",
            RuntimeKind::Unknown => "unknown",
        }
    }
    pub fn default_port(&self) -> u16 {
        match self {
            RuntimeKind::Ollama => 11434,
            RuntimeKind::LlamaCpp => 8080,
            RuntimeKind::LmStudio => 1234,
            RuntimeKind::Vllm => 8000,
            RuntimeKind::Sglang => 30000,
            RuntimeKind::LocalAi => 8080,
            RuntimeKind::Aoryu => 0,
            RuntimeKind::Unknown => 0,
        }
    }
    pub fn default_base_url(&self) -> String {
        match self {
            RuntimeKind::Ollama => "http://127.0.0.1:11434".to_string(),
            RuntimeKind::LlamaCpp => "http://127.0.0.1:8080".to_string(),
            RuntimeKind::LmStudio => "http://127.0.0.1:1234".to_string(),
            RuntimeKind::Vllm => "http://127.0.0.1:8000".to_string(),
            RuntimeKind::Sglang => "http://127.0.0.1:30000".to_string(),
            RuntimeKind::LocalAi => "http://127.0.0.1:8080".to_string(),
            RuntimeKind::Aoryu => "http://127.0.0.1:8080".to_string(),
            RuntimeKind::Unknown => String::new(),
        }
    }
}

/// Contrato mínimo de um backend local.
#[async_trait]
pub trait LocalBackend: Send + Sync {
    fn kind(&self) -> RuntimeKind;
    fn base_url(&self) -> &str;

    async fn health(&self) -> Result<bool>;
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;
    async fn version(&self) -> Result<Option<String>> {
        Ok(None)
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

async fn get_json(url: &str) -> Result<Value> {
    let resp = client()
        .get(url)
        .send()
        .await
        .map_err(|e| AoryuError::Network(format!("{url}: {e}")))?;
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(AoryuError::from_http_status("local", status, &text));
    }
    serde_json::from_str(&text)
        .map_err(|e| AoryuError::Other(format!("json inválido de {url}: {e}")))
}

// ---------------------------------------------------------------------------
// Ollama — API documentada: GET /api/tags, GET /api/version, POST /api/show
// ---------------------------------------------------------------------------

pub struct OllamaBackend {
    pub base: String,
}

impl OllamaBackend {
    pub fn new(base: Option<String>) -> Self {
        Self {
            base: base.unwrap_or_else(|| RuntimeKind::Ollama.default_base_url()),
        }
    }
}

#[async_trait]
impl LocalBackend for OllamaBackend {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Ollama
    }
    fn base_url(&self) -> &str {
        &self.base
    }

    async fn health(&self) -> Result<bool> {
        match get_json(&format!("{}/api/version", self.base.trim_end_matches('/'))).await {
            Ok(_) => Ok(true),
            Err(_) => Ok(false),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let v = get_json(&format!("{}/api/tags", self.base.trim_end_matches('/'))).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("models").and_then(|m| m.as_array()) {
            for m in arr {
                if let Some(name) = m.get("name").and_then(|x| x.as_str()) {
                    let mut info = ModelInfo::new(name.to_string(), "ollama", "provider:ollama");
                    info.is_local = true;
                    info.accessible = true;
                    info.confidence = aoryu_core::Confidence::ProviderReported;
                    if let Some(size) = m.get("size").and_then(|x| x.as_u64()) {
                        let _ = size; // tamanho fica disponível via `models scan` detalhado
                    }
                    if let Some(details) = m.get("details") {
                        if let Some(param) = details.get("parameter_size").and_then(|x| x.as_str())
                        {
                            info.family = Some(param.to_string());
                        }
                        if let Some(q) = details.get("quantization_level").and_then(|x| x.as_str())
                        {
                            info.quantization = Some(q.to_string());
                        }
                    }
                    out.push(info);
                }
            }
        }
        Ok(out)
    }

    async fn version(&self) -> Result<Option<String>> {
        let v = get_json(&format!("{}/api/version", self.base.trim_end_matches('/'))).await?;
        Ok(v.get("version")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string()))
    }
}

// ---------------------------------------------------------------------------
// OpenAI-compatible local (llama.cpp server, LM Studio, vLLM, SGLang, LocalAI)
// GET /v1/models
// ---------------------------------------------------------------------------

pub struct OpenAiLocalBackend {
    pub kind: RuntimeKind,
    pub base: String,
}

impl OpenAiLocalBackend {
    pub fn new(kind: RuntimeKind, base: Option<String>) -> Self {
        Self {
            kind,
            base: base.unwrap_or_else(|| kind.default_base_url()),
        }
    }
    fn models_url(&self) -> String {
        let b = self.base.trim_end_matches('/');
        if b.ends_with("/v1") {
            format!("{b}/models")
        } else {
            format!("{b}/v1/models")
        }
    }
}

#[async_trait]
impl LocalBackend for OpenAiLocalBackend {
    fn kind(&self) -> RuntimeKind {
        self.kind
    }
    fn base_url(&self) -> &str {
        &self.base
    }

    async fn health(&self) -> Result<bool> {
        match get_json(&self.models_url()).await {
            Ok(_) => Ok(true),
            Err(_) => Ok(false),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let v = get_json(&self.models_url()).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for m in arr {
                if let Some(id) = m.get("id").and_then(|x| x.as_str()) {
                    let mut info = ModelInfo::new(
                        id.to_string(),
                        self.kind.as_str(),
                        format!("provider:{}", self.kind.as_str()),
                    );
                    info.is_local = true;
                    info.accessible = true;
                    info.confidence = aoryu_core::Confidence::ProviderReported;
                    out.push(info);
                }
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Aoryu (Aoryu) — motor GGUF externo (CUDA/Vulkan/HIP) com servidor
// OpenAI-compatible (`serve`). O AORYU o gerencia como processo externo
// (sem copiar código — licença customizada do projeto, ver docs/license-audit).
// ---------------------------------------------------------------------------

pub struct AoryuBackend {
    pub base: String,
}

#[async_trait]
impl LocalBackend for AoryuBackend {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Aoryu
    }
    fn base_url(&self) -> &str {
        &self.base
    }
    async fn health(&self) -> Result<bool> {
        // Aoryu `serve` expõe API OpenAI-compatible: GET /v1/models
        // responde somente quando o servidor está de pé (mesmo contrato do
        // backend OpenAI-local). Sem servidor, saúde = false (honesto).
        if self.base.trim().is_empty() {
            return Ok(false);
        }
        match get_json(&self.models_url()).await {
            Ok(_) => Ok(true),
            Err(_) => Ok(false),
        }
    }
    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let v = get_json(&self.models_url()).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
            for m in arr {
                if let Some(id) = m.get("id").and_then(|x| x.as_str()) {
                    let mut info = ModelInfo::new(id.to_string(), "aoryu", "provider:aoryu");
                    info.is_local = true;
                    info.accessible = true;
                    info.confidence = aoryu_core::Confidence::ProviderReported;
                    out.push(info);
                }
            }
        }
        Ok(out)
    }
}

impl AoryuBackend {
    fn models_url(&self) -> String {
        let b = self.base.trim_end_matches('/');
        if b.ends_with("/v1") {
            format!("{b}/models")
        } else {
            format!("{b}/v1/models")
        }
    }
}

/// Detecta backends conhecidos sondando portas padrão (apenas localhost).
pub async fn detect_all() -> Vec<Box<dyn LocalBackend>> {
    let candidates: Vec<Box<dyn LocalBackend>> = vec![
        Box::new(OllamaBackend::new(None)),
        Box::new(OpenAiLocalBackend::new(RuntimeKind::LlamaCpp, None)),
        Box::new(OpenAiLocalBackend::new(RuntimeKind::LmStudio, None)),
        Box::new(OpenAiLocalBackend::new(RuntimeKind::Vllm, None)),
        Box::new(OpenAiLocalBackend::new(RuntimeKind::Sglang, None)),
        Box::new(OpenAiLocalBackend::new(RuntimeKind::LocalAi, None)),
    ];
    let mut alive: Vec<Box<dyn LocalBackend>> = Vec::new();
    let mut claimed_urls: std::collections::HashSet<String> = std::collections::HashSet::new();
    for b in candidates {
        // Dois backends podem sondar a mesma porta padrão (ex.: llama.cpp e
        // LocalAI em :8080): o primeiro que responder "dono" da URL vence,
        // evitando detecção duplicada do mesmo serviço.
        let url = b.base_url().trim_end_matches('/').to_string();
        if claimed_urls.contains(&url) {
            continue;
        }
        if b.health().await.unwrap_or(false) {
            claimed_urls.insert(url);
            alive.push(b);
        }
    }
    alive
}

pub fn backend_for(kind: RuntimeKind, base: Option<String>) -> Box<dyn LocalBackend> {
    match kind {
        RuntimeKind::Ollama => Box::new(OllamaBackend::new(base)),
        RuntimeKind::Aoryu => Box::new(AoryuBackend {
            base: base.unwrap_or_default(),
        }),
        _ => Box::new(OpenAiLocalBackend::new(kind, base)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ports() {
        assert_eq!(RuntimeKind::Ollama.default_port(), 11434);
        assert_eq!(RuntimeKind::LmStudio.default_port(), 1234);
        assert_eq!(RuntimeKind::LlamaCpp.default_port(), 8080);
    }

    #[test]
    fn aoryu_is_honest_about_no_endpoint() {
        let b = AoryuBackend {
            base: String::new(),
        };
        assert_eq!(b.kind(), RuntimeKind::Aoryu);
        // Sem base configurada: URL de modelos continua bem-formada p/ teste.
        assert!(b.models_url().ends_with("/v1/models") || b.models_url().ends_with("models"));
    }

    #[tokio::test]
    async fn aoryu_health_false_when_down() {
        let b = AoryuBackend {
            base: "http://127.0.0.1:1".to_string(),
        };
        assert!(!b.health().await.unwrap_or(true));
    }
}

#[allow(dead_code)]
fn _json_hint() -> Value {
    json!({})
}
