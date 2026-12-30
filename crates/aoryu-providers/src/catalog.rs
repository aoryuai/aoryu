//! AORYU Model Catalog Engine
//!
//! Fontes (complementares, nenhuma é verdade absoluta):
//! - models.dev  (GET https://models.dev/api.json?type=all)
//! - OpenRouter  (GET https://openrouter.ai/api/v1/models)
//! - Descoberta direta por conta conectada (adaptadores)
//! - Cadastro manual do usuário
//!
//! Regra: modelos documentados publicamente != modelos acessíveis pela conta.

use aoryu_core::{data_dir, Confidence, Modality, ModelInfo, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogStats {
    pub total_models: usize,
    pub providers: usize,
    pub local_models: usize,
    pub free_models: usize,
    pub last_refresh: Option<String>,
    pub sources: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ModelQuery {
    pub text: String,
    pub provider: Option<String>,
    pub vision: bool,
    pub tools: bool,
    pub local_only: bool,
    pub free_only: bool,
    pub context_min: Option<u64>,
    pub max_price_per_1m: Option<f64>,
}

pub struct ModelCatalog {
    models: Vec<ModelInfo>,
    cache_path: PathBuf,
    last_refresh: Option<Instant>,
}

impl ModelCatalog {
    pub fn new() -> Self {
        Self {
            models: Vec::new(),
            cache_path: data_dir().join("catalog").join("models-cache.json"),
            last_refresh: None,
        }
    }

    pub fn load_cache(&mut self) -> Result<usize> {
        if self.cache_path.exists() {
            let text = std::fs::read_to_string(&self.cache_path)?;
            if let Ok(models) = serde_json::from_str::<Vec<ModelInfo>>(&text) {
                self.models = models;
                return Ok(self.models.len());
            }
        }
        Ok(0)
    }

    pub fn save_cache(&self) -> Result<()> {
        if let Some(parent) = self.cache_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text =
            serde_json::to_string_pretty(&self.models).map_err(aoryu_core::AoryuError::Json)?;
        std::fs::write(&self.cache_path, text)?;
        Ok(())
    }

    pub fn all(&self) -> &[ModelInfo] {
        &self.models
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&ModelInfo> {
        self.models
            .iter()
            .find(|m| m.id == id || m.canonical_id == id)
    }

    pub fn add_or_update(&mut self, mut info: ModelInfo) {
        if info.canonical_id.is_empty() {
            info.canonical_id = info.id.clone();
        }
        if let Some(existing) = self
            .models
            .iter_mut()
            .find(|m| m.id == info.id && m.provider_id == info.provider_id)
        {
            // Preserva acessibilidade conhecida se a nova fonte não informar.
            if info.accessible == false && existing.accessible {
                info.accessible = true;
            }
            *existing = info;
        } else {
            self.models.push(info);
        }
    }

    pub fn add_many(&mut self, infos: Vec<ModelInfo>) {
        for info in infos {
            self.add_or_update(info);
        }
    }

    pub fn search(&self, q: &ModelQuery) -> Vec<&ModelInfo> {
        let needle = q.text.to_ascii_lowercase();
        self.models
            .iter()
            .filter(|m| {
                if !needle.is_empty()
                    && !m.id.to_ascii_lowercase().contains(&needle)
                    && !m.name.to_ascii_lowercase().contains(&needle)
                    && !m.canonical_id.to_ascii_lowercase().contains(&needle)
                {
                    return false;
                }
                if let Some(p) = &q.provider {
                    if !m.provider_id.eq_ignore_ascii_case(p) {
                        return false;
                    }
                }
                if q.vision
                    && m.supports_vision != Some(true)
                    && !m.input_modalities.contains(&Modality::Image)
                {
                    return false;
                }
                if q.tools && m.supports_tools != Some(true) {
                    return false;
                }
                if q.local_only && !m.is_local {
                    return false;
                }
                if q.free_only && m.is_free != Some(true) && m.price_input_per_1m != Some(0.0) {
                    return false;
                }
                if let Some(min_ctx) = q.context_min {
                    match m.context_window {
                        Some(c) if c >= min_ctx => {}
                        _ => return false,
                    }
                }
                if let Some(max_price) = q.max_price_per_1m {
                    match m.price_input_per_1m {
                        Some(p) if p <= max_price => {}
                        None => return false,
                        Some(_) => return false,
                    }
                }
                true
            })
            .collect()
    }

    pub fn stats(&self) -> CatalogStats {
        let mut providers = std::collections::HashSet::new();
        let mut local = 0;
        let mut free = 0;
        for m in &self.models {
            providers.insert(m.provider_id.clone());
            if m.is_local {
                local += 1;
            }
            if m.is_free == Some(true) {
                free += 1;
            }
        }
        CatalogStats {
            total_models: self.models.len(),
            providers: providers.len(),
            local_models: local,
            free_models: free,
            last_refresh: self
                .models
                .iter()
                .filter_map(|m| m.updated_at.clone())
                .max(),
            sources: vec![
                "models.dev".to_string(),
                "openrouter".to_string(),
                "provider-direct".to_string(),
                "user".to_string(),
            ],
        }
    }

    // -----------------------------------------------------------------------
    // Fontes externas
    // -----------------------------------------------------------------------

    /// Atualiza a partir de models.dev (api.json). Retorna nº de modelos.
    pub async fn refresh_from_models_dev(&mut self) -> Result<usize> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .user_agent(concat!("AORYU-AI/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| aoryu_core::AoryuError::Network(format!("{e}")))?;
        let resp = client
            .get("https://models.dev/api.json?type=all")
            .send()
            .await
            .map_err(|e| aoryu_core::AoryuError::Network(format!("models.dev: {e}")))?;
        if !resp.status().is_success() {
            return Err(aoryu_core::AoryuError::from_http_status(
                "models.dev",
                resp.status().as_u16(),
                "falha ao baixar catálogo",
            ));
        }
        let v: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| aoryu_core::AoryuError::Network(format!("models.dev json: {e}")))?;
        let count = self.ingest_models_dev(&v);
        self.last_refresh = Some(Instant::now());
        let _ = self.save_cache();
        Ok(count)
    }

    /// Atualiza a partir de OpenRouter (endpoint público de modelos).
    pub async fn refresh_from_openrouter(&mut self) -> Result<usize> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .user_agent(concat!("AORYU-AI/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| aoryu_core::AoryuError::Network(format!("{e}")))?;
        let resp = client
            .get("https://openrouter.ai/api/v1/models")
            .send()
            .await
            .map_err(|e| aoryu_core::AoryuError::Network(format!("openrouter: {e}")))?;
        if !resp.status().is_success() {
            return Err(aoryu_core::AoryuError::from_http_status(
                "openrouter",
                resp.status().as_u16(),
                "falha ao baixar modelos",
            ));
        }
        let v: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| aoryu_core::AoryuError::Network(format!("openrouter json: {e}")))?;
        let count = self.ingest_openrouter(&v);
        let _ = self.save_cache();
        Ok(count)
    }

    pub fn ingest_models_dev(&mut self, v: &serde_json::Value) -> usize {
        // Formato models.dev/api.json: mapa provider_id -> { models: { id: {...} } }
        // ou lista. Suportamos ambos defensivamente.
        let now = chrono::Utc::now().to_rfc3339();
        let mut count = 0usize;
        if let Some(obj) = v.as_object() {
            for (provider_key, pval) in obj {
                let models_obj = pval.get("models").and_then(|m| m.as_object());
                if let Some(models) = models_obj {
                    for (model_id, m) in models {
                        let mut info =
                            ModelInfo::new(model_id.clone(), provider_key.clone(), "models.dev");
                        info.name = m
                            .get("name")
                            .and_then(|x| x.as_str())
                            .unwrap_or(model_id)
                            .to_string();
                        info.confidence = Confidence::CommunityReported;
                        info.updated_at = Some(now.clone());
                        if let Some(lim) = m.get("limit") {
                            info.context_window = lim.get("context").and_then(|x| x.as_u64());
                            info.max_output_tokens = lim.get("output").and_then(|x| x.as_u64());
                        }
                        if let Some(cost) = m.get("cost") {
                            info.price_input_per_1m = cost.get("input").and_then(|x| x.as_f64());
                            info.price_output_per_1m = cost.get("output").and_then(|x| x.as_f64());
                            info.price_cached_input_per_1m =
                                cost.get("cache_read").and_then(|x| x.as_f64());
                        }
                        // Modalidades/capacidades quando presentes no payload.
                        if let Some(mods) = m.get("modalities") {
                            if let Some(inp) = mods.get("input").and_then(|x| x.as_array()) {
                                info.input_modalities = inp
                                    .iter()
                                    .filter_map(|x| parse_modality(x.as_str()?))
                                    .collect();
                            }
                            if let Some(out) = mods.get("output").and_then(|x| x.as_array()) {
                                info.output_modalities = out
                                    .iter()
                                    .filter_map(|x| parse_modality(x.as_str()?))
                                    .collect();
                            }
                        }
                        if let Some(att) = m.get("attachment").and_then(|x| x.as_bool()) {
                            info.supports_vision = Some(att);
                        }
                        if let Some(reason) = m.get("reasoning").and_then(|x| x.as_bool()) {
                            info.supports_reasoning = Some(reason);
                        }
                        if let Some(tools) = m.get("tool_call").and_then(|x| x.as_bool()) {
                            info.supports_tools = Some(tools);
                        }
                        self.add_or_update(info);
                        count += 1;
                    }
                }
            }
        } else if let Some(arr) = v.as_array() {
            for m in arr {
                if let Some(id) = m.get("id").and_then(|x| x.as_str()) {
                    let prov = m
                        .get("provider")
                        .and_then(|x| x.as_str())
                        .unwrap_or("unknown")
                        .to_string();
                    let mut info = ModelInfo::new(id, prov, "models.dev");
                    info.name = m
                        .get("name")
                        .and_then(|x| x.as_str())
                        .unwrap_or(id)
                        .to_string();
                    info.updated_at = Some(now.clone());
                    self.add_or_update(info);
                    count += 1;
                }
            }
        }
        count
    }

    pub fn ingest_openrouter(&mut self, v: &serde_json::Value) -> usize {
        let now = chrono::Utc::now().to_rfc3339();
        let mut count = 0usize;
        let arr = v.get("data").and_then(|d| d.as_array());
        if let Some(arr) = arr {
            for m in arr {
                let Some(id) = m.get("id").and_then(|x| x.as_str()) else {
                    continue;
                };
                let mut info = ModelInfo::new(id.to_string(), "openrouter", "openrouter");
                info.name = m
                    .get("name")
                    .and_then(|x| x.as_str())
                    .unwrap_or(id)
                    .to_string();
                info.confidence = Confidence::ProviderReported;
                info.updated_at = Some(now.clone());
                // canonical_id do OpenRouter já é "autor/modelo"
                info.canonical_id = format!("openrouter/{id}");
                if let Some(ctx) = m.get("context_length").and_then(|x| x.as_u64()) {
                    info.context_window = Some(ctx);
                }
                if let Some(arch) = m.get("architecture") {
                    if let Some(inp) = arch.get("input_modalities").and_then(|x| x.as_array()) {
                        info.input_modalities = inp
                            .iter()
                            .filter_map(|x| parse_modality(x.as_str()?))
                            .collect();
                    }
                    if let Some(out) = arch.get("output_modalities").and_then(|x| x.as_array()) {
                        info.output_modalities = out
                            .iter()
                            .filter_map(|x| parse_modality(x.as_str()?))
                            .collect();
                    }
                    if let Some(modality) = arch.get("modality").and_then(|x| x.as_str()) {
                        if modality.contains("image") {
                            info.supports_vision = Some(true);
                        }
                    }
                }
                if let Some(pricing) = m.get("pricing") {
                    // OpenRouter: preço por token (string). Convertemos para USD/1M.
                    let pin = pricing
                        .get("prompt")
                        .and_then(|x| x.as_str())
                        .and_then(|s| s.parse::<f64>().ok());
                    let pout = pricing
                        .get("completion")
                        .and_then(|x| x.as_str())
                        .and_then(|s| s.parse::<f64>().ok());
                    if let Some(p) = pin {
                        info.price_input_per_1m = Some(p * 1_000_000.0);
                    }
                    if let Some(p) = pout {
                        info.price_output_per_1m = Some(p * 1_000_000.0);
                    }
                    if pin == Some(0.0) && pout == Some(0.0) {
                        info.is_free = Some(true);
                    }
                }
                if let Some(supported) = m.get("supported_parameters").and_then(|x| x.as_array()) {
                    let params: Vec<&str> = supported.iter().filter_map(|x| x.as_str()).collect();
                    if params.contains(&"tools") {
                        info.supports_tools = Some(true);
                    }
                    if params.contains(&"structured_outputs") {
                        info.supports_structured_output = Some(true);
                    }
                }
                // Autor como criador quando o id tem prefixo "autor/modelo".
                if let Some((author, _)) = id.split_once('/') {
                    info.creator = Some(author.to_string());
                }
                self.add_or_update(info);
                count += 1;
            }
        }
        count
    }
}

pub fn parse_modality(s: &str) -> Option<Modality> {
    match s.to_ascii_lowercase().as_str() {
        "text" => Some(Modality::Text),
        "image" => Some(Modality::Image),
        "audio" => Some(Modality::Audio),
        "video" => Some(Modality::Video),
        "embedding" | "embeddings" => Some(Modality::Embedding),
        "file" => Some(Modality::File),
        _ => None,
    }
}

/// Resultado de uma sincronização com diff resumido (novos/removidos detectados
/// pelo chamador comparando antes/depois).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyncReport {
    pub source: String,
    pub fetched: usize,
    pub added: usize,
    pub total_after: usize,
    pub at: String,
    pub message: String,
}

impl ModelCatalog {
    pub fn snapshot_ids(&self) -> std::collections::HashSet<String> {
        self.models
            .iter()
            .map(|m| format!("{}:{}", m.provider_id, m.id))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ingest_openrouter_parses_prices() {
        let mut cat = ModelCatalog::new();
        let v = json!({
            "data": [{
                "id": "openai/gpt-test",
                "name": "GPT Test",
                "context_length": 128000,
                "pricing": { "prompt": "0.000005", "completion": "0.000015" },
                "architecture": { "modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"] },
                "supported_parameters": ["tools"]
            }]
        });
        let n = cat.ingest_openrouter(&v);
        assert_eq!(n, 1);
        let m = cat.get("openai/gpt-test").unwrap();
        assert_eq!(m.context_window, Some(128000));
        assert_eq!(m.price_input_per_1m, Some(5.0));
        assert_eq!(m.supports_tools, Some(true));
        assert_eq!(m.creator.as_deref(), Some("openai"));
    }

    #[test]
    fn ingest_models_dev_map() {
        let mut cat = ModelCatalog::new();
        let v = json!({
            "openai": { "models": { "gpt-x": { "name": "GPT X", "limit": { "context": 200000, "output": 8192 }, "cost": { "input": 2.5, "output": 10.0 } } } }
        });
        let n = cat.ingest_models_dev(&v);
        assert_eq!(n, 1);
        let m = cat.get("gpt-x").unwrap();
        assert_eq!(m.context_window, Some(200000));
        assert_eq!(m.price_input_per_1m, Some(2.5));
    }

    #[test]
    fn search_filters() {
        let mut cat = ModelCatalog::new();
        let mut a = ModelInfo::new("local-llama", "ollama", "user");
        a.is_local = true;
        a.supports_tools = Some(true);
        cat.add_or_update(a);
        let q = ModelQuery {
            text: "llama".into(),
            local_only: true,
            ..Default::default()
        };
        assert_eq!(cat.search(&q).len(), 1);
        let q2 = ModelQuery {
            text: "gpt".into(),
            ..Default::default()
        };
        assert_eq!(cat.search(&q2).len(), 0);
    }

    #[test]
    fn dedup_by_provider_and_id() {
        let mut cat = ModelCatalog::new();
        cat.add_or_update(ModelInfo::new("m1", "openai", "x"));
        cat.add_or_update(ModelInfo::new("m1", "openai", "y"));
        cat.add_or_update(ModelInfo::new("m1", "anthropic", "z"));
        assert_eq!(cat.len(), 2);
    }
}

// HashMap importado para extensões futuras de filtros.
#[allow(dead_code)]
fn _unused(_: &HashMap<String, String>) {}
