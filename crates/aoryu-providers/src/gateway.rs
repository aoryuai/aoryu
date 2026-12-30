//! API Gateway — ponto único de execução.
//!
//! Nenhum agente fala HTTP direto com provedores. O gateway resolve
//! conta/credencial, aplica timeout/retry, normaliza erros e registra uso.

use crate::adapter::{create_adapter, ProviderAdapter, ProviderContext};
use crate::credentials::CredentialManager;
use crate::router::{UsageRecord, UsageTracker};
use aoryu_core::{
    AoryuConfig, AudioSpeechRequest, AudioSpeechResponse, AudioTranscriptionRequest,
    AudioTranscriptionResponse, ChatRequest, ChatResponse, ImageGenerationRequest,
    ImageGenerationResponse, ProviderInstance, Result, StreamEvent,
};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;

pub struct ApiGateway {
    pub config: AoryuConfig,
    pub credentials: Arc<Mutex<CredentialManager>>,
    pub usage: Arc<Mutex<UsageTracker>>,
    catalog: Option<Arc<Mutex<crate::catalog::ModelCatalog>>>,
}

impl ApiGateway {
    pub fn new(config: AoryuConfig, credentials: CredentialManager) -> Self {
        Self {
            config,
            credentials: Arc::new(Mutex::new(credentials)),
            usage: Arc::new(Mutex::new(UsageTracker::default())),
            catalog: None,
        }
    }

    /// Anexa o catálogo para estimativa de custo a partir de preços reais
    /// (com origem/data). Sem catálogo ou sem preço, o custo fica `None` —
    /// nunca inventamos valor.
    pub fn with_catalog(mut self, catalog: Arc<Mutex<crate::catalog::ModelCatalog>>) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Monta o contexto de uma instância resolvendo a credencial (sem logar).
    pub async fn build_context(&self, instance: &ProviderInstance) -> Result<ProviderContext> {
        let base_url = instance
            .base_url
            .clone()
            .or_else(|| {
                crate::registry::ProviderRegistry::builtin()
                    .get(&instance.provider)
                    .and_then(|d| d.default_base_url.clone())
            })
            .unwrap_or_default();
        if base_url.is_empty() {
            return Err(aoryu_core::AoryuError::UnsupportedEndpoint(format!(
                "sem base_url para o provedor {} (configure a instância ou use um provedor com endpoint padrão)",
                instance.provider
            )));
        }
        let mut api_key = None;
        if let Some(cred_ref) = &instance.credential_ref {
            let mut creds = self.credentials.lock().await;
            api_key = creds.get_secret(cred_ref)?;
            if api_key.is_some() {
                creds.touch_used(cred_ref);
            }
        }
        Ok(ProviderContext {
            provider_id: instance.provider.clone(),
            instance_id: instance.id.clone(),
            account_name: instance.account_name.clone(),
            base_url,
            api_key,
            region: instance.region.clone(),
            deployment: None,
            custom_headers: instance.custom_headers.clone(),
            timeout_secs: 120,
        })
    }

    pub fn adapter_for(&self, instance: &ProviderInstance) -> Box<dyn ProviderAdapter> {
        let protocol = instance
            .protocol
            .as_deref()
            .and_then(aoryu_core::ApiProtocol::from_str)
            .unwrap_or(aoryu_core::ApiProtocol::OpenAiCompatible);
        create_adapter(&instance.provider, protocol)
    }

    /// Executa chat com retry simples (backoff exponencial, apenas erros retryable).
    pub async fn chat(
        &self,
        instance: &ProviderInstance,
        req: &ChatRequest,
    ) -> Result<ChatResponse> {
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        let start = Instant::now();
        let request_id = uuid::Uuid::new_v4().to_string();
        let mut last_err: Option<aoryu_core::AoryuError> = None;
        for attempt in 0..3 {
            match adapter.execute_chat(req, &ctx).await {
                Ok(resp) => {
                    let latency = start.elapsed().as_millis() as u64;
                    let cost = self.estimate_cost(instance, req, &resp).await;
                    self.usage.lock().await.record(UsageRecord {
                        request_id: request_id.clone(),
                        at: chrono::Utc::now().to_rfc3339(),
                        provider_id: instance.provider.clone(),
                        account_id: instance.id.clone(),
                        model: req.model.clone(),
                        input_tokens: resp.usage.input_tokens,
                        output_tokens: resp.usage.output_tokens,
                        reasoning_tokens: resp.usage.reasoning_tokens,
                        estimated_cost_usd: cost,
                        latency_ms: Some(latency),
                        success: true,
                        error: None,
                    });
                    return Ok(resp);
                }
                Err(e) => {
                    if e.is_retryable() && attempt < 2 {
                        last_err = Some(e);
                        tokio::time::sleep(std::time::Duration::from_millis(
                            300 * (attempt as u64 + 1),
                        ))
                        .await;
                        continue;
                    }
                    let latency = start.elapsed().as_millis() as u64;
                    self.usage.lock().await.record(UsageRecord {
                        request_id: request_id.clone(),
                        at: chrono::Utc::now().to_rfc3339(),
                        provider_id: instance.provider.clone(),
                        account_id: instance.id.clone(),
                        model: req.model.clone(),
                        input_tokens: None,
                        output_tokens: None,
                        reasoning_tokens: None,
                        estimated_cost_usd: None,
                        latency_ms: Some(latency),
                        success: false,
                        error: Some(aoryu_core::sanitize(&e.to_string(), 300)),
                    });
                    return Err(e);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| aoryu_core::AoryuError::other("falha desconhecida")))
    }

    pub async fn chat_stream(
        &self,
        instance: &ProviderInstance,
        req: &mut ChatRequest,
    ) -> Result<Vec<StreamEvent>> {
        req.stream = true;
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        adapter.execute_chat_stream(req, &ctx).await
    }

    /// Streaming incremental com callback + cancelamento cooperativo.
    /// Sem retry (não é seguro repetir após deltas entregues); registra
    /// telemetria de sucesso/falha/cancelamento ao final.
    pub async fn chat_stream_cb(
        &self,
        instance: &ProviderInstance,
        req: &ChatRequest,
        cancel: &std::sync::atomic::AtomicBool,
        on: &(dyn Fn(StreamEvent) -> bool + Send + Sync),
    ) -> Result<ChatResponse> {
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        let start = Instant::now();
        let request_id = uuid::Uuid::new_v4().to_string();
        match adapter.execute_chat_stream_cb(req, &ctx, cancel, on).await {
            Ok(resp) => {
                let latency = start.elapsed().as_millis() as u64;
                let cost = self.estimate_cost(instance, req, &resp).await;
                self.usage.lock().await.record(UsageRecord {
                    request_id,
                    at: chrono::Utc::now().to_rfc3339(),
                    provider_id: instance.provider.clone(),
                    account_id: instance.id.clone(),
                    model: req.model.clone(),
                    input_tokens: resp.usage.input_tokens,
                    output_tokens: resp.usage.output_tokens,
                    reasoning_tokens: resp.usage.reasoning_tokens,
                    estimated_cost_usd: cost,
                    latency_ms: Some(latency),
                    success: true,
                    error: None,
                });
                Ok(resp)
            }
            Err(e) => {
                let latency = start.elapsed().as_millis() as u64;
                self.usage.lock().await.record(UsageRecord {
                    request_id,
                    at: chrono::Utc::now().to_rfc3339(),
                    provider_id: instance.provider.clone(),
                    account_id: instance.id.clone(),
                    model: req.model.clone(),
                    input_tokens: None,
                    output_tokens: None,
                    reasoning_tokens: None,
                    estimated_cost_usd: None,
                    latency_ms: Some(latency),
                    success: false,
                    error: Some(aoryu_core::sanitize(&e.to_string(), 300)),
                });
                Err(e)
            }
        }
    }

    pub async fn embeddings(
        &self,
        instance: &ProviderInstance,
        input: &[String],
        model: &str,
    ) -> Result<Vec<Vec<f32>>> {
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        adapter.execute_embeddings(input, model, &ctx).await
    }

    /// Gera??o de imagem (modelos de imagem: DALL-E, gpt-image, etc.).
    pub async fn generate_image(
        &self,
        instance: &ProviderInstance,
        req: &ImageGenerationRequest,
    ) -> Result<ImageGenerationResponse> {
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        adapter.generate_image(req, &ctx).await
    }

    /// Gera??o de fala/?udio TTS (modelos de ?udio).
    pub async fn generate_speech(
        &self,
        instance: &ProviderInstance,
        req: &AudioSpeechRequest,
    ) -> Result<AudioSpeechResponse> {
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        adapter.generate_speech(req, &ctx).await
    }

    /// Transcri??o de ?udio STT (modelos de ?udio).
    pub async fn transcribe_audio(
        &self,
        instance: &ProviderInstance,
        req: &AudioTranscriptionRequest,
    ) -> Result<AudioTranscriptionResponse> {
        let ctx = self.build_context(instance).await?;
        let adapter = self.adapter_for(instance);
        adapter.transcribe_audio(req, &ctx).await
    }

    /// Custo estimado a partir dos preços do catálogo quando disponíveis.
    /// Retorna None quando não há preço confiável (nunca inventar custo).
    async fn estimate_cost(
        &self,
        instance: &ProviderInstance,
        req: &ChatRequest,
        resp: &ChatResponse,
    ) -> Option<f64> {
        let catalog = self.catalog.as_ref()?;
        let cat = catalog.lock().await;
        let info = cat
            .get(&req.model)
            .filter(|m| m.provider_id == instance.provider);
        let info = info?;
        let pin = info.price_input_per_1m?;
        let pout = info.price_output_per_1m.unwrap_or(pin);
        let tin = resp.usage.input_tokens.unwrap_or(0) as f64;
        let tout = resp.usage.output_tokens.unwrap_or(0) as f64;
        if tin == 0.0 && tout == 0.0 {
            return None;
        }
        Some((tin * pin + tout * pout) / 1_000_000.0)
    }

    pub async fn usage_summary(&self) -> crate::router::UsageSummary {
        self.usage.lock().await.summary()
    }
}

/// Teste puro da fórmula de custo (tokens × preço/1M).
pub fn estimate_cost_from_prices(
    pin_per_1m: f64,
    pout_per_1m: f64,
    input_tokens: u64,
    output_tokens: u64,
) -> f64 {
    (input_tokens as f64 * pin_per_1m + output_tokens as f64 * pout_per_1m) / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_formula() {
        // 1000 in @ $5/1M + 500 out @ $15/1M = $0.0125
        let c = estimate_cost_from_prices(5.0, 15.0, 1000, 500);
        assert!((c - 0.0125).abs() < 1e-9, "custo={c}");
    }
}
