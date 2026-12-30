//! Tipos normalizados internos do AORYU.
//!
//! A normalização é apenas para a camada interna (chat, router, agentes).
//! Recursos exclusivos de cada provedor são preservados via `extra` /
//! `provider_options` e repassados ao adaptador correspondente.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Protocolo de API suportado por um provedor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiProtocol {
    OpenAi,
    Anthropic,
    Gemini,
    AwsBedrock,
    AzureOpenAi,
    VertexAi,
    OpenAiCompatible,
    CustomHttp,
    LocalRuntime,
}

impl ApiProtocol {
    pub fn as_str(&self) -> &'static str {
        match self {
            ApiProtocol::OpenAi => "openai",
            ApiProtocol::Anthropic => "anthropic",
            ApiProtocol::Gemini => "gemini",
            ApiProtocol::AwsBedrock => "aws_bedrock",
            ApiProtocol::AzureOpenAi => "azure_openai",
            ApiProtocol::VertexAi => "vertex_ai",
            ApiProtocol::OpenAiCompatible => "openai_compatible",
            ApiProtocol::CustomHttp => "custom_http",
            ApiProtocol::LocalRuntime => "local_runtime",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai" => Some(ApiProtocol::OpenAi),
            "anthropic" => Some(ApiProtocol::Anthropic),
            "gemini" | "google" | "google_ai" => Some(ApiProtocol::Gemini),
            "aws_bedrock" | "bedrock" | "amazon_bedrock" => Some(ApiProtocol::AwsBedrock),
            "azure_openai" | "azure" => Some(ApiProtocol::AzureOpenAi),
            "vertex_ai" | "vertex" => Some(ApiProtocol::VertexAi),
            "openai_compatible" | "openai-compatible" => Some(ApiProtocol::OpenAiCompatible),
            "custom_http" | "custom" | "http" => Some(ApiProtocol::CustomHttp),
            "local_runtime" | "local" => Some(ApiProtocol::LocalRuntime),
            _ => None,
        }
    }
}

/// Modalidade (entrada ou saída).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
    Embedding,
    File,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::Text => "text",
            Modality::Image => "image",
            Modality::Audio => "audio",
            Modality::Video => "video",
            Modality::Embedding => "embedding",
            Modality::File => "file",
        }
    }
}

/// Papel de uma mensagem no chat normalizado.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Entrada de imagem (scaffolding visão). Um dos campos deve ser preenchido.
/// Mantido simples para compatibilidade; adaptadores podem traduzir para o formato do provedor.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageInput {
    /// Caminho local da imagem (workspace ou absoluto, conforme política do chamador).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// URL remota (http/https/data).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Conteúdo base64 (sem prefixo data:; use `mime`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base64: Option<String>,
    /// MIME type (ex.: image/png, image/jpeg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime: Option<String>,
}

/// Mensagem normalizada. `content` pode conter texto ou blocos multimodais
/// serializados (o adaptador traduz para o formato do provedor).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Nome da ferramenta quando role == Tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Chamada de ferramenta feita pelo assistente (JSON do provedor normalizado).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    /// Conteúdo multimodal bruto (imagens etc.) no formato aceito pelo adaptador.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<Vec<serde_json::Value>>,
    /// Imagens anexadas (scaffolding de visão; adaptadores podem ignorar se não suportado).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageInput>,
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
            parts: None,
            images: Vec::new(),
        }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
            parts: None,
            images: Vec::new(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
            parts: None,
            images: Vec::new(),
        }
    }
}

/// Definição de ferramenta (function calling) normalizada.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    /// JSON Schema dos parâmetros.
    pub parameters: serde_json::Value,
}

/// Requisição normalizada de chat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    /// Imagens no nível da requisição (scaffolding visão; opcional).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageInput>,
    /// Opções específicas do provedor (preservadas, nunca removidas silenciosamente).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub provider_options: HashMap<String, serde_json::Value>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            temperature: None,
            max_tokens: None,
            top_p: None,
            stream: false,
            tools: Vec::new(),
            images: Vec::new(),
            provider_options: HashMap::new(),
        }
    }
}

/// Uso reportado por um provedor (nem sempre disponível).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
}

/// Resposta normalizada de chat (não-streaming).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    pub usage: Usage,
    /// Modelo efetivamente respondido (quando o provedor informa).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Identificador de requisição do provedor (para rastreabilidade).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// Payload bruto da resposta (para debug/inspeção local; nunca contém segredos).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

/// Evento de streaming normalizado.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    TextDelta {
        text: String,
    },
    /// Raciocínio do modelo em tempo real (reasoning_content ou bloco </think>`).
    ThinkingDelta {
        text: String,
    },
    ToolCallDelta {
        delta: serde_json::Value,
    },
    Usage {
        usage: Usage,
    },
    Done {
        finish_reason: Option<String>,
    },
    Error {
        message: String,
    },
    /// Evento estruturado para UI: status, progresso, cancelamento etc.
    Event {
        kind: EventKind,
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    #[default]
    None,
    StartTask,
    EndTask,
    StartTool {
        tool: String,
    },
    EndTool {
        tool: String,
        ok: bool,
    },
    Progress {
        percentage: u8,
    },
    Cancelled,
    ThinkingStart,
    ThinkingEnd,
    Token {
        delta: usize,
    },
    Done,
}

/// Estado de uma conexão/conta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionStatus {
    Connected,
    NotConfigured,
    AuthenticationRequired,
    InvalidCredentials,
    RateLimited,
    NetworkError,
    ServiceUnavailable,
    UnsupportedEndpoint,
    Unknown,
}

impl ConnectionStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            ConnectionStatus::Connected => "connected",
            ConnectionStatus::NotConfigured => "not_configured",
            ConnectionStatus::AuthenticationRequired => "authentication_required",
            ConnectionStatus::InvalidCredentials => "invalid_credentials",
            ConnectionStatus::RateLimited => "rate_limited",
            ConnectionStatus::NetworkError => "network_error",
            ConnectionStatus::ServiceUnavailable => "service_unavailable",
            ConnectionStatus::UnsupportedEndpoint => "unsupported_endpoint",
            ConnectionStatus::Unknown => "unknown",
        }
    }
}

/// Nível de confiança de um metadado (nunca inventar dados ausentes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Known,
    #[default]
    Unknown,
    NotApplicable,
    ProviderReported,
    CommunityReported,
    UserConfigured,
}

/// Categoria de provedor no registro.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCategory {
    ModelProvider,
    CloudPlatform,
    InferenceProvider,
    Gateway,
    LocalRuntime,
    ImageProvider,
    AudioProvider,
    VideoProvider,
    EmbeddingProvider,
    Custom,
}

impl ProviderCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProviderCategory::ModelProvider => "model_provider",
            ProviderCategory::CloudPlatform => "cloud_platform",
            ProviderCategory::InferenceProvider => "inference_provider",
            ProviderCategory::Gateway => "gateway",
            ProviderCategory::LocalRuntime => "local_runtime",
            ProviderCategory::ImageProvider => "image_provider",
            ProviderCategory::AudioProvider => "audio_provider",
            ProviderCategory::VideoProvider => "video_provider",
            ProviderCategory::EmbeddingProvider => "embedding_provider",
            ProviderCategory::Custom => "custom",
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            ProviderCategory::ModelProvider => "Model Providers",
            ProviderCategory::CloudPlatform => "Cloud Platforms",
            ProviderCategory::InferenceProvider => "Inference Providers",
            ProviderCategory::Gateway => "AI Gateways",
            ProviderCategory::LocalRuntime => "Local Runtimes",
            ProviderCategory::ImageProvider => "Image Providers",
            ProviderCategory::AudioProvider => "Audio Providers",
            ProviderCategory::VideoProvider => "Video Providers",
            ProviderCategory::EmbeddingProvider => "Embeddings & Reranking",
            ProviderCategory::Custom => "Custom Endpoints",
        }
    }
}

/// Estado real de uma integração (nunca declarar "implementado" sem adaptador).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrationStatus {
    CatalogOnly,
    Planned,
    Experimental,
    Partial,
    FullyTested,
    Deprecated,
}

impl IntegrationStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            IntegrationStatus::CatalogOnly => "catalog_only",
            IntegrationStatus::Planned => "planned",
            IntegrationStatus::Experimental => "experimental",
            IntegrationStatus::Partial => "partial",
            IntegrationStatus::FullyTested => "fully_tested",
            IntegrationStatus::Deprecated => "deprecated",
        }
    }
}

/// Metadado de modelo normalizado (catálogo).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// ID original do provedor/gateway.
    pub id: String,
    /// ID normalizado canônico (ex.: "openai/gpt-5" ou "gpt-5").
    #[serde(default)]
    pub canonical_id: String,
    pub name: String,
    /// Provedor que expõe o modelo (pode ser gateway).
    pub provider_id: String,
    /// Laboratório/criador original do modelo, quando conhecido.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    #[serde(default)]
    pub input_modalities: Vec<Modality>,
    #[serde(default)]
    pub output_modalities: Vec<Modality>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub supports_reasoning: Option<bool>,
    #[serde(default)]
    pub supports_tools: Option<bool>,
    #[serde(default)]
    pub supports_streaming: Option<bool>,
    #[serde(default)]
    pub supports_vision: Option<bool>,
    #[serde(default)]
    pub supports_json_mode: Option<bool>,
    #[serde(default)]
    pub supports_structured_output: Option<bool>,
    #[serde(default)]
    pub quantization: Option<String>,
    /// Preço por 1M tokens de entrada (USD), quando a fonte informa.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_input_per_1m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_output_per_1m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_cached_input_per_1m: Option<f64>,
    #[serde(default)]
    pub is_local: bool,
    #[serde(default)]
    pub is_free: Option<bool>,
    /// Origem dos dados (ex.: "models.dev", "openrouter", "provider:openai", "user").
    pub source: String,
    /// Confiança geral dos metadados.
    #[serde(default)]
    pub confidence: Confidence,
    /// ISO-8601 da última atualização dos metadados.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
    /// Modelo acessível pela conta conectada (vs. apenas documento publicamente).
    #[serde(default)]
    pub accessible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployment: Option<String>,
}

impl ModelInfo {
    pub fn new(
        id: impl Into<String>,
        provider_id: impl Into<String>,
        source: impl Into<String>,
    ) -> Self {
        let id = id.into();
        Self {
            id: id.clone(),
            canonical_id: id.clone(),
            name: id.clone(),
            provider_id: provider_id.into(),
            creator: None,
            family: None,
            model_type: None,
            input_modalities: vec![Modality::Text],
            output_modalities: vec![Modality::Text],
            context_window: None,
            max_output_tokens: None,
            supports_reasoning: None,
            supports_tools: None,
            supports_streaming: None,
            supports_vision: None,
            supports_json_mode: None,
            supports_structured_output: None,
            quantization: None,
            price_input_per_1m: None,
            price_output_per_1m: None,
            price_cached_input_per_1m: None,
            is_local: false,
            is_free: None,
            source: source.into(),
            confidence: Confidence::Unknown,
            updated_at: None,
            accessible: false,
            region: None,
            deployment: None,
        }
    }
}
// ---------------------------------------------------------------------------
// Geração de imagem (image generation)
// ---------------------------------------------------------------------------

/// Requisição normalizada de geração de imagem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationRequest {
    pub model: String,
    pub prompt: String,
    /// Número de imagens (quando suportado). Padrão: 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// Tamanho (ex.: "1024x1024", "1024x1536").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Qualidade (ex.: "standard", "hd", "low", "medium", "high").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    /// Formato de resposta: "url" ou "b64_json".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// Estilo (ex.: "vivid", "natural"), quando suportado.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    /// Opções específicas do provedor.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub provider_options: HashMap<String, serde_json::Value>,
}

impl ImageGenerationRequest {
    pub fn new(model: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            prompt: prompt.into(),
            n: None,
            size: None,
            quality: None,
            response_format: None,
            style: None,
            provider_options: HashMap::new(),
        }
    }
}

/// Uma imagem gerada.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedImage {
    /// URL temporária da imagem (quando retornada pelo provedor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Conteúdo base64 (quando retornado pelo provedor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// Prompt revisado pelo modelo (quando o provedor retorna).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
    /// MIME type inferido (ex.: image/png).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime: Option<String>,
}

/// Resposta normalizada de geração de imagem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationResponse {
    pub images: Vec<GeneratedImage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Geração de áudio (TTS / speech)
// ---------------------------------------------------------------------------

/// Requisição normalizada de geração de fala (text-to-speech).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSpeechRequest {
    pub model: String,
    pub input: String,
    /// Voz (ex.: "alloy", "nova"). Depende do provedor/modelo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Formato de saída (ex.: "mp3", "wav", "opus", "aac", "flac", "pcm").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Velocidade (ex.: 1.0). Depende do provedor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    /// Instruções de estilo/entonação (modelos que suportam).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Opções específicas do provedor.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub provider_options: HashMap<String, serde_json::Value>,
}

impl AudioSpeechRequest {
    pub fn new(model: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            input: input.into(),
            voice: None,
            format: None,
            speed: None,
            instructions: None,
            provider_options: HashMap::new(),
        }
    }
}

/// Resposta normalizada de geração de fala.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSpeechResponse {
    /// Áudio gerado em bytes.
    #[serde(with = "serde_bytes_base64")]
    pub audio: Vec<u8>,
    /// MIME type (ex.: audio/mpeg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime: Option<String>,
    /// Formato (ex.: mp3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// Requisição normalizada de transcrição de áudio (speech-to-text).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptionRequest {
    pub model: String,
    /// Nome do arquivo (usado para inferir formato/content-type).
    pub filename: String,
    /// Bytes do áudio.
    #[serde(with = "serde_bytes_base64")]
    pub audio: Vec<u8>,
    /// Idioma (ISO-639-1, ex.: "pt", "en"), quando conhecido.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Prompt/contexto opcional para guiar a transcrição.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Temperatura (quando suportada).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Opções específicas do provedor.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub provider_options: HashMap<String, serde_json::Value>,
}

/// Resposta normalizada de transcrição de áudio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptionResponse {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_secs: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

/// Serializa bytes como base64 em JSON (para transporte em structs normalizadas).
mod serde_bytes_base64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(bytes: &Vec<u8>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use base64::Engine as _;
        let s = base64::engine::general_purpose::STANDARD.encode(bytes);
        serializer.serialize_str(&s)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        use base64::Engine as _;
        let s = String::deserialize(deserializer)?;
        base64::engine::general_purpose::STANDARD
            .decode(s.as_bytes())
            .map_err(serde::de::Error::custom)
    }
}
