//! Model Router — seleção de provedor/modelo por política.
//!
//! Políticas: manual, cheapest, lowest_latency, highest_context,
//! local_first, cloud_first, privacy_first, best_coding, best_reasoning.
//! Fallback nunca troca silenciosamente quando a política exige confirmação
//! (a decisão é registrada e exposta ao chamador).

use aoryu_core::{AoryuConfig, ModelInfo};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingPolicy {
    Manual,
    CheapestAvailable,
    LowestLatency,
    HighestContext,
    LocalFirst,
    CloudFirst,
    PrivacyFirst,
    BestCoding,
    BestReasoning,
    SpecificProvider,
}

impl RoutingPolicy {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cheapest" | "cheapest_available" => RoutingPolicy::CheapestAvailable,
            "lowest_latency" | "fastest" => RoutingPolicy::LowestLatency,
            "highest_context" => RoutingPolicy::HighestContext,
            "local_first" => RoutingPolicy::LocalFirst,
            "cloud_first" => RoutingPolicy::CloudFirst,
            "privacy_first" | "privacy" => RoutingPolicy::PrivacyFirst,
            "best_coding" | "coding" => RoutingPolicy::BestCoding,
            "best_reasoning" | "reasoning" => RoutingPolicy::BestReasoning,
            "specific" | "specific_provider" => RoutingPolicy::SpecificProvider,
            _ => RoutingPolicy::Manual,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            RoutingPolicy::Manual => "manual",
            RoutingPolicy::CheapestAvailable => "cheapest_available",
            RoutingPolicy::LowestLatency => "lowest_latency",
            RoutingPolicy::HighestContext => "highest_context",
            RoutingPolicy::LocalFirst => "local_first",
            RoutingPolicy::CloudFirst => "cloud_first",
            RoutingPolicy::PrivacyFirst => "privacy_first",
            RoutingPolicy::BestCoding => "best_coding",
            RoutingPolicy::BestReasoning => "best_reasoning",
            RoutingPolicy::SpecificProvider => "specific_provider",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub provider_id: String,
    pub model_id: String,
    pub policy: RoutingPolicy,
    pub reason: String,
    /// Alternativas ordenadas para fallback autorizado.
    pub fallbacks: Vec<(String, String)>,
    /// true quando a troca de provedor exige confirmação do usuário.
    pub requires_confirmation: bool,
}

pub struct ModelRouter {
    pub config: AoryuConfig,
}

impl ModelRouter {
    pub fn new(config: AoryuConfig) -> Self {
        Self { config }
    }

    pub fn policy(&self) -> RoutingPolicy {
        RoutingPolicy::from_str(&self.config.routing.default_strategy)
    }

    /// Decide provedor/modelo para uma tarefa.
    ///
    /// `available` = modelos do catálogo (idealmente apenas acessíveis/local).
    /// `task` permite regras por tarefa no config (`[routing.rules]`).
    pub fn decide(&self, task: Option<&str>, available: &[ModelInfo]) -> Option<RoutingDecision> {
        // 1) Regra explícita por tarefa: "provider/model"
        if let Some(task) = task {
            if let Some(rule) = self.config.routing.rules.get(task) {
                if let Some((p, m)) = rule.split_once('/') {
                    return Some(RoutingDecision {
                        provider_id: p.to_string(),
                        model_id: m.to_string(),
                        policy: RoutingPolicy::Manual,
                        reason: format!("regra por tarefa '{task}'"),
                        fallbacks: Vec::new(),
                        requires_confirmation: false,
                    });
                }
            }
        }

        // 2) Padrão configurado
        if !self.config.models.default_model.is_empty() {
            let provider = if !self.config.models.default_provider.is_empty() {
                self.config.models.default_provider.clone()
            } else {
                self.config
                    .default_instance()
                    .map(|i| i.provider.clone())
                    .unwrap_or_default()
            };
            if !provider.is_empty() {
                return Some(RoutingDecision {
                    provider_id: provider,
                    model_id: self.config.models.default_model.clone(),
                    policy: RoutingPolicy::Manual,
                    reason: "modelo padrão configurado".to_string(),
                    fallbacks: self.fallbacks(available, None),
                    requires_confirmation: self
                        .config
                        .routing
                        .require_confirmation_for_provider_switch,
                });
            }
        }

        // 3) Política automática sobre o catálogo
        let policy = self.policy();
        let mut candidates: Vec<&ModelInfo> = available.iter().collect();
        match policy {
            RoutingPolicy::Manual | RoutingPolicy::SpecificProvider => {
                // Sem padrão: pega o primeiro acessível/local disponível.
                candidates.sort_by_key(|m| !(m.accessible || m.is_local));
            }
            RoutingPolicy::CheapestAvailable => {
                candidates.sort_by(|a, b| {
                    let pa = a.price_input_per_1m.unwrap_or(f64::MAX);
                    let pb = b.price_input_per_1m.unwrap_or(f64::MAX);
                    pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            RoutingPolicy::HighestContext => {
                candidates.sort_by_key(|m| std::cmp::Reverse(m.context_window.unwrap_or(0)));
            }
            RoutingPolicy::LocalFirst | RoutingPolicy::PrivacyFirst => {
                candidates.sort_by_key(|m| !m.is_local);
            }
            RoutingPolicy::CloudFirst => {
                candidates.sort_by_key(|m| m.is_local);
            }
            RoutingPolicy::BestReasoning => {
                candidates
                    .sort_by_key(|m| std::cmp::Reverse(m.supports_reasoning.unwrap_or(false)));
            }
            RoutingPolicy::BestCoding => {
                // Heurística honesta: prioriza ferramentas + contexto grande.
                candidates.sort_by(|a, b| {
                    let score = |m: &ModelInfo| {
                        (m.supports_tools.unwrap_or(false) as u64) * 1_000_000
                            + m.context_window.unwrap_or(0) / 1000
                    };
                    score(b).cmp(&score(a))
                });
            }
            RoutingPolicy::LowestLatency => {
                // Latência real por modelo não está no catálogo estático;
                // prioriza locais (tipicamente menor latência de rede).
                candidates.sort_by_key(|m| !m.is_local);
            }
        }

        let first = candidates.first()?;
        Some(RoutingDecision {
            provider_id: first.provider_id.clone(),
            model_id: first.id.clone(),
            policy,
            reason: format!("política {}", policy.as_str()),
            fallbacks: self.fallbacks(available, Some(&first.id)),
            requires_confirmation: self.config.routing.require_confirmation_for_provider_switch,
        })
    }

    fn fallbacks(&self, available: &[ModelInfo], exclude: Option<&str>) -> Vec<(String, String)> {
        if !self.config.routing.allow_fallback {
            return Vec::new();
        }
        available
            .iter()
            .filter(|m| Some(m.id.as_str()) != exclude)
            .take(3)
            .map(|m| (m.provider_id.clone(), m.id.clone()))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Telemetria de uso/custo
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageRecord {
    pub request_id: String,
    pub at: String,
    pub provider_id: String,
    pub account_id: String,
    pub model: String,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    /// Custo estimado localmente (None quando não há preço confiável).
    pub estimated_cost_usd: Option<f64>,
    pub latency_ms: Option<u64>,
    pub success: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageSummary {
    pub total_requests: u64,
    pub successful: u64,
    pub failed: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub estimated_cost_usd: f64,
    pub avg_latency_ms: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct UsageTracker {
    records: Vec<UsageRecord>,
}

impl UsageTracker {
    /// Arquivo append-only de telemetria (sobrevive ao encerramento do CLI).
    pub fn persist_path() -> std::path::PathBuf {
        aoryu_core::data_dir().join("usage.jsonl")
    }

    /// Carrega registros persistidos anteriores (best effort).
    pub fn load_persisted(&mut self) -> usize {
        let path = Self::persist_path();
        let Ok(text) = std::fs::read_to_string(&path) else {
            return 0;
        };
        let mut n = 0;
        for line in text.lines() {
            if let Ok(rec) = serde_json::from_str::<UsageRecord>(line) {
                self.records.push(rec);
                n += 1;
            }
        }
        n
    }

    pub fn record(&mut self, r: UsageRecord) {
        // Persiste antes de empurrar: CLI de vida curta não perde a telemetria.
        if let Ok(line) = serde_json::to_string(&r) {
            use std::io::Write;
            let path = Self::persist_path();
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                let _ = writeln!(f, "{line}");
            }
        }
        self.records.push(r);
        // Mantém os últimos 10k registros em memória.
        if self.records.len() > 10_000 {
            let drain = self.records.len() - 10_000;
            self.records.drain(..drain);
        }
    }

    pub fn summary(&self) -> UsageSummary {
        let mut s = UsageSummary::default();
        let mut latency_sum = 0u64;
        let mut latency_n = 0u64;
        for r in &self.records {
            s.total_requests += 1;
            if r.success {
                s.successful += 1;
            } else {
                s.failed += 1;
            }
            s.input_tokens += r.input_tokens.unwrap_or(0);
            s.output_tokens += r.output_tokens.unwrap_or(0);
            if let Some(c) = r.estimated_cost_usd {
                s.estimated_cost_usd += c;
            }
            if let Some(l) = r.latency_ms {
                latency_sum += l;
                latency_n += 1;
            }
        }
        if latency_n > 0 {
            s.avg_latency_ms = Some(latency_sum as f64 / latency_n as f64);
        }
        s
    }

    pub fn recent(&self, n: usize) -> Vec<&UsageRecord> {
        self.records.iter().rev().take(n).collect()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aoryu_core::{AoryuConfig, ModelInfo};

    #[test]
    fn manual_default_wins() {
        let mut cfg = AoryuConfig::default();
        cfg.models.default_provider = "openai".into();
        cfg.models.default_model = "gpt-x".into();
        let router = ModelRouter::new(cfg);
        let d = router.decide(None, &[]).unwrap();
        assert_eq!(d.provider_id, "openai");
        assert_eq!(d.model_id, "gpt-x");
    }

    #[test]
    fn cheapest_policy_picks_lowest_price() {
        let mut cfg = AoryuConfig::default();
        cfg.routing.default_strategy = "cheapest_available".into();
        cfg.models.default_model = String::new();
        let router = ModelRouter::new(cfg);
        let mut a = ModelInfo::new("exp", "p1", "t");
        a.price_input_per_1m = Some(10.0);
        let mut b = ModelInfo::new("cheap", "p2", "t");
        b.price_input_per_1m = Some(0.5);
        let d = router.decide(None, &[a, b]).unwrap();
        assert_eq!(d.model_id, "cheap");
    }

    #[test]
    fn task_rule_overrides() {
        let mut cfg = AoryuConfig::default();
        cfg.routing
            .rules
            .insert("coding".into(), "local/qwen".into());
        let router = ModelRouter::new(cfg);
        let d = router.decide(Some("coding"), &[]).unwrap();
        assert_eq!(d.provider_id, "local");
        assert_eq!(d.model_id, "qwen");
    }
}
