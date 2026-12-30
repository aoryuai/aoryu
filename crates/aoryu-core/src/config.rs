//! ConfiguraÃ§Ã£o do AORYU (TOML).
//!
//! Segredos reais NUNCA ficam neste arquivo â€” apenas `credential_ref`.
//! As credenciais vivem no Credential Manager (keyring/arquivo protegido).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

use crate::{config_dir, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AoryuConfig {
    #[serde(default)]
    pub application: ApplicationConfig,
    #[serde(default)]
    pub interface: InterfaceConfig,
    #[serde(default)]
    pub daemon: DaemonConfig,
    #[serde(default)]
    pub provider_catalog: ProviderCatalogConfig,
    #[serde(default)]
    pub routing: RoutingConfig,
    #[serde(default)]
    pub agents: AgentsConfig,
    #[serde(default)]
    pub models: ModelsConfig,
    #[serde(default)]
    pub security: SecurityConfig,
    #[serde(default)]
    pub mcp: McpConfig,
    #[serde(default)]
    pub resources: ResourcesConfig,
    #[serde(default)]
    pub providers: ProvidersConfig,
}

impl Default for AoryuConfig {
    fn default() -> Self {
        Self {
            application: ApplicationConfig::default(),
            interface: InterfaceConfig::default(),
            daemon: DaemonConfig::default(),
            provider_catalog: ProviderCatalogConfig::default(),
            routing: RoutingConfig::default(),
            agents: AgentsConfig::default(),
            models: ModelsConfig::default(),
            security: SecurityConfig::default(),
            mcp: McpConfig::default(),
            resources: ResourcesConfig::default(),
            providers: ProvidersConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplicationConfig {
    #[serde(default = "default_app_name")]
    pub name: String,
    #[serde(default = "default_lang")]
    pub language: String,
    #[serde(default = "default_theme")]
    pub theme: String,
}

fn default_app_name() -> String {
    "Aoryu AI".to_string()
}
fn default_lang() -> String {
    "pt-BR".to_string()
}
fn default_theme() -> String {
    "blue-dragon".to_string()
}

impl Default for ApplicationConfig {
    fn default() -> Self {
        Self {
            name: default_app_name(),
            language: default_lang(),
            theme: default_theme(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterfaceConfig {
    #[serde(default = "default_true")]
    pub animations: bool,
    #[serde(default)]
    pub reduced_motion: bool,
    #[serde(default = "default_true")]
    pub show_system_monitor: bool,
    /// FPS mÃ¡ximo das animaÃ§Ãµes (econÃ´mico em recursos).
    #[serde(default = "default_fps")]
    pub animation_fps: u32,
    /// Sidebar da TUI visível ao abrir (persistido por Ctrl+B).
    #[serde(default = "default_true")]
    pub show_sidebar: bool,
    /// Modo compacto da TUI ao abrir (persistido pelo toggle da TUI).
    #[serde(default)]
    pub compact_mode: bool,
    /// Última sessão persistente usada na TUI (retomada automática ao abrir).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_session_id: Option<String>,
}

fn default_true() -> bool {
    true
}
fn default_fps() -> u32 {
    12
}

impl Default for InterfaceConfig {
    fn default() -> Self {
        Self {
            animations: true,
            reduced_motion: false,
            show_system_monitor: true,
            animation_fps: default_fps(),
            show_sidebar: true,
            compact_mode: false,
            last_session_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_daemon_port")]
    pub port: u16,
    /// Token local exigido pela API do daemon (gerado na primeira inicializaÃ§Ã£o).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}
fn default_daemon_port() -> u16 {
    8089
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            host: default_host(),
            port: default_daemon_port(),
            token: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderCatalogConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_refresh_hours")]
    pub refresh_interval_hours: u64,
    #[serde(default = "default_true")]
    pub cache_enabled: bool,
    #[serde(default = "default_sources")]
    pub sources: Vec<String>,
}

fn default_refresh_hours() -> u64 {
    24
}
fn default_sources() -> Vec<String> {
    vec![
        "models.dev".to_string(),
        "openrouter".to_string(),
        "litellm".to_string(),
    ]
}

impl Default for ProviderCatalogConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            refresh_interval_hours: 24,
            cache_enabled: true,
            sources: default_sources(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingConfig {
    #[serde(default = "default_strategy")]
    pub default_strategy: String,
    #[serde(default = "default_true")]
    pub allow_fallback: bool,
    #[serde(default = "default_true")]
    pub require_confirmation_for_provider_switch: bool,
    /// Regras por tarefa: tarefa -> "provider/model" (primÃ¡rio).
    #[serde(default)]
    pub rules: HashMap<String, String>,
}

fn default_strategy() -> String {
    "manual".to_string()
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            default_strategy: default_strategy(),
            allow_fallback: true,
            require_confirmation_for_provider_switch: true,
            rules: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentsConfig {
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    #[serde(default = "default_true")]
    pub approval_required: bool,
}

fn default_max_concurrent() -> usize {
    3
}

impl Default for AgentsConfig {
    fn default() -> Self {
        Self {
            max_concurrent: default_max_concurrent(),
            approval_required: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsConfig {
    #[serde(default)]
    pub default_provider: String,
    #[serde(default)]
    pub default_model: String,
    #[serde(default = "default_true")]
    pub auto_unload_previous: bool,
    #[serde(default = "default_profile")]
    pub resource_profile: String,
    /// DiretÃ³rios adicionais onde procurar modelos locais (GGUF etc.).
    #[serde(default)]
    pub local_model_dirs: Vec<String>,
    /// Nível de raciocínio: off|default|low|medium|high|max
    #[serde(default = "default_thinking")]
    pub thinking: String,
}

fn default_profile() -> String {
    "balanced".to_string()
}

fn default_thinking() -> String {
    "default".to_string()
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            default_provider: String::new(),
            default_model: String::new(),
            auto_unload_previous: true,
            resource_profile: default_profile(),
            local_model_dirs: Vec::new(),
            thinking: default_thinking(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityConfig {
    #[serde(default = "default_true")]
    pub workspace_restriction: bool,
    #[serde(default)]
    pub allow_external_network: bool,
    #[serde(default = "default_true")]
    pub require_approval_for_destructive_tools: bool,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            workspace_restriction: true,
            allow_external_network: false,
            require_approval_for_destructive_tools: true,
        }
    }
}

/// Tetos rÃ­gidos de recursos (Â§14.5 + regras de produÃ§Ã£o em
/// `docs/engine-and-resources.md`): o motor NUNCA ultrapassa estes limites
/// ao carregar modelo local â€” a carga Ã© recusada (salvo `--force` explÃ­cito)
/// em vez de estourar RAM/VRAM e derrubar a mÃ¡quina.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: Vec<McpServerConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourcesConfig {
    /// FraÃ§Ã£o mÃ¡xima da RAM total para inferÃªncia local (75 = 75%).
    #[serde(default = "default_ram_percent")]
    pub max_ram_percent: u32,
    /// Teto absoluto de RAM em MB (sobrepÃµe a porcentagem quando definido).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ram_mb: Option<u64>,
    /// Reserva de VRAM sempre livre (margem do `--fit` do llama.cpp, em MB).
    #[serde(default = "default_vram_reserve")]
    pub vram_reserve_mb: u64,
    /// Teto absoluto de VRAM em MB (limitado tambÃ©m pela reserva).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_vram_mb: Option<u64>,
    /// Cache de prompts do llama-server (`-cram`, MiB). -1 = sem limite (proibido pela regra: use teto).
    #[serde(default = "default_cache_ram")]
    pub prompt_cache_ram_mb: i64,
    /// Tipo do KV cache (`-ctk/-ctv`): q8_0 = metade da VRAM do f16 com perda desprezÃ­vel.
    #[serde(default = "default_kv_type")]
    pub kv_cache_type: String,
    /// Flash Attention: auto | on | off.
    #[serde(default = "default_flash")]
    pub flash_attention: String,
    /// Modo de carregamento: auto (mmap) | mmap | mlock | mmap+mlock | none.
    #[serde(default = "default_load_mode")]
    pub load_mode: String,
    /// Batch fÃ­sico (`-ub`) quando definido.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<u32>,
    /// DLSS: auto (usa NGX se presente+registrado, senao upscaler espacial) | off | dlss | fallback.
    #[serde(default = "default_dlss_mode")]
    pub dlss_mode: String,
    /// Preset DLSS: ultra_performance|performance|balanced|quality|ultra_quality|dlaa|auto.
    #[serde(default = "default_dlss_preset")]
    pub dlss_preset: String,
    /// Nitidez (unsharp) do upscaler espacial de fallback, 0..2 (0 = desligado).
    #[serde(default = "default_dlss_sharpness")]
    pub dlss_sharpness: f32,
    /// Frame Generation (requer RTX 40+ e NGX  registrado; na RTX 30 fica inativo).
    #[serde(default)]
    pub dlss_frame_generation: bool,
    /// ProjectId NGX registrado na NVIDIA (ou env AORYU_DLSS_PROJECT_ID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dlss_project_id: Option<String>,
}

fn default_ram_percent() -> u32 {
    75
}
fn default_vram_reserve() -> u64 {
    1024
}
fn default_cache_ram() -> i64 {
    2048
}
fn default_kv_type() -> String {
    "q8_0".to_string()
}
fn default_flash() -> String {
    "auto".to_string()
}
fn default_load_mode() -> String {
    "auto".to_string()
}
fn default_dlss_mode() -> String {
    "auto".to_string()
}
fn default_dlss_preset() -> String {
    "quality".to_string()
}
fn default_dlss_sharpness() -> f32 {
    0.2
}

impl Default for ResourcesConfig {
    fn default() -> Self {
        Self {
            max_ram_percent: default_ram_percent(),
            max_ram_mb: None,
            vram_reserve_mb: default_vram_reserve(),
            max_vram_mb: None,
            prompt_cache_ram_mb: default_cache_ram(),
            kv_cache_type: default_kv_type(),
            flash_attention: default_flash(),
            load_mode: default_load_mode(),
            ubatch_size: None,
            dlss_mode: default_dlss_mode(),
            dlss_preset: default_dlss_preset(),
            dlss_sharpness: default_dlss_sharpness(),
            dlss_frame_generation: false,
            dlss_project_id: None,
        }
    }
}

impl ResourcesConfig {
    /// OrÃ§amento de RAM (MB) derivada do total conhecido. 0 = desconhecido (sem teto aplicÃ¡vel).
    pub fn ram_budget_mb(&self, total_ram_mb: u64) -> u64 {
        if let Some(m) = self.max_ram_mb {
            return if total_ram_mb > 0 {
                m.min(total_ram_mb)
            } else {
                m
            };
        }
        if total_ram_mb == 0 {
            return 0;
        }
        total_ram_mb * (self.max_ram_percent.min(100) as u64) / 100
    }

    /// OrÃ§amento de VRAM (MB): total menos reserva, limitado pelo teto explÃ­cito.
    pub fn vram_budget_mb(&self, total_vram_mb: Option<u64>) -> Option<u64> {
        match total_vram_mb {
            Some(total) => {
                let by_reserve = total.saturating_sub(self.vram_reserve_mb);
                Some(match self.max_vram_mb {
                    Some(m) => m.min(by_reserve),
                    None => by_reserve,
                })
            }
            None => self.max_vram_mb,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProvidersConfig {
    #[serde(default)]
    pub instances: Vec<ProviderInstance>,
}

/// Uma conta/configuraÃ§Ã£o de provedor (sem segredo â€” apenas referÃªncia).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderInstance {
    /// ID Ãºnico da instÃ¢ncia (ex.: "openai-main").
    pub id: String,
    /// ID do provedor no registry (ex.: "openai", "openrouter", "custom-...").
    pub provider: String,
    #[serde(default)]
    pub account_name: String,
    /// ReferÃªncia ao segredo no Credential Manager: "credential:<instance-id>".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential_ref: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub custom_headers: HashMap<String, String>,
    #[serde(default)]
    pub is_default_account: bool,
}

impl ProviderInstance {
    pub fn new(
        id: impl Into<String>,
        provider: impl Into<String>,
        account_name: impl Into<String>,
    ) -> Self {
        let id = id.into();
        Self {
            credential_ref: Some(format!("credential:{id}")),
            id,
            provider: provider.into(),
            account_name: account_name.into(),
            enabled: true,
            base_url: None,
            region: None,
            protocol: None,
            custom_headers: HashMap::new(),
            is_default_account: false,
        }
    }
}

impl AoryuConfig {
    pub fn config_path() -> PathBuf {
        config_dir().join("config.toml")
    }

    /// Carrega a configuraÃ§Ã£o; se nÃ£o existir, cria uma padrÃ£o.
    pub fn load_or_default() -> Result<Self> {
        crate::ensure_dirs().map_err(crate::AoryuError::Io)?;
        let path = Self::config_path();
        if path.exists() {
            let text = std::fs::read_to_string(&path)?;
            let cfg: AoryuConfig = toml::from_str(&text)
                .map_err(|e| crate::AoryuError::Config(format!("{path:?}: {e}")))?;
            Ok(cfg)
        } else {
            let cfg = AoryuConfig::default();
            cfg.save()?;
            Ok(cfg)
        }
    }

    pub fn save(&self) -> Result<()> {
        crate::ensure_dirs().map_err(crate::AoryuError::Io)?;
        let path = Self::config_path();
        let text = toml::to_string_pretty(self)
            .map_err(|e| crate::AoryuError::Config(format!("serializar config: {e}")))?;
        std::fs::write(&path, text)?;
        Ok(())
    }

    pub fn find_instance(&self, id: &str) -> Option<&ProviderInstance> {
        self.providers.instances.iter().find(|p| p.id == id)
    }

    pub fn default_instance(&self) -> Option<&ProviderInstance> {
        self.providers
            .instances
            .iter()
            .find(|p| p.is_default_account && p.enabled)
            .or_else(|| self.providers.instances.iter().find(|p| p.enabled))
    }

    /// Resolve provedor+modelo padrÃ£o para execuÃ§Ã£o.
    pub fn default_target(&self) -> Option<(String, String)> {
        if !self.models.default_provider.is_empty() && !self.models.default_model.is_empty() {
            return Some((
                self.models.default_provider.clone(),
                self.models.default_model.clone(),
            ));
        }
        self.default_instance()
            .map(|inst| (inst.provider.clone(), self.models.default_model.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_roundtrip() {
        let cfg = AoryuConfig::default();
        let text = toml::to_string_pretty(&cfg).unwrap();
        let back: AoryuConfig = toml::from_str(&text).unwrap();
        assert_eq!(back.daemon.port, 8089);
        assert_eq!(back.daemon.host, "127.0.0.1");
    }

    #[test]
    fn instance_has_credential_ref_not_secret() {
        let inst = ProviderInstance::new("openai-main", "openai", "Main");
        assert_eq!(
            inst.credential_ref.as_deref(),
            Some("credential:openai-main")
        );
    }

    #[test]
    fn resource_budgets_respect_reserve_and_caps() {
        let r = ResourcesConfig::default();
        // 24 GB RAM, 75% = 18432 MB (24576*0.75)
        assert_eq!(r.ram_budget_mb(24576), 18432);
        // VRAM 12288 - reserva 1024 = 11264
        assert_eq!(r.vram_budget_mb(Some(12288)), Some(11264));
        // Teto explÃ­cito menor vence; reserva nunca Ã© furada.
        let mut r2 = ResourcesConfig::default();
        r2.max_vram_mb = Some(4096);
        assert_eq!(r2.vram_budget_mb(Some(12288)), Some(4096));
        r2.max_vram_mb = Some(99999);
        assert_eq!(r2.vram_budget_mb(Some(12288)), Some(11264));
        r2.max_ram_mb = Some(8192);
        assert_eq!(r2.ram_budget_mb(24576), 8192);
    }
}
