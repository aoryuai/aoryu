//! Registry central de provedores.
//!
//! Cada provedor conhecido (mesmo sem adaptador) pode ser catalogado com
//! metadados reais e estado de integração honesto. Adicionar um provedor
//! novo não exige alterar o núcleo: basta uma entrada aqui ou um arquivo
//! TOML em `provider-registry/custom/`.

use aoryu_core::{ApiProtocol, IntegrationStatus, Modality, ProviderCategory};
use serde::{Deserialize, Serialize};

/// Descritor completo de um provedor (seção 7.2 do prompt mestre).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderDescriptor {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub category: ProviderCategory,
    #[serde(default)]
    pub website: String,
    #[serde(default)]
    pub docs_url: String,
    #[serde(default)]
    pub api_docs_url: String,
    /// Endpoint base padrão (quando documentado publicamente).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_base_url: Option<String>,
    #[serde(default)]
    pub protocols: Vec<ApiProtocol>,
    /// Métodos de autenticação documentados (ex.: "api_key", "oauth2", "sigv4").
    #[serde(default)]
    pub auth_methods: Vec<String>,
    #[serde(default)]
    pub regions: Vec<String>,
    #[serde(default)]
    pub modalities: Vec<Modality>,
    /// Como os modelos são descobertos: "api", "catalog", "manual", "deployment".
    #[serde(default = "default_discovery")]
    pub discovery: String,
    pub status: IntegrationStatus,
    #[serde(default = "default_adapter_version")]
    pub adapter_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verified: Option<String>,
    /// true quando o provedor expõe modelos de terceiros (gateway/agregador).
    #[serde(default)]
    pub is_gateway: bool,
    /// true quando exige configuração de deployment/região (Azure, Bedrock...).
    #[serde(default)]
    pub requires_deployment: bool,
}

fn default_discovery() -> String {
    "api".to_string()
}
fn default_adapter_version() -> String {
    "0.1.0".to_string()
}

impl ProviderDescriptor {
    pub fn new(
        id: &str,
        name: &str,
        category: ProviderCategory,
        status: IntegrationStatus,
    ) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            description: String::new(),
            category,
            website: String::new(),
            docs_url: String::new(),
            api_docs_url: String::new(),
            default_base_url: None,
            protocols: Vec::new(),
            auth_methods: vec!["api_key".to_string()],
            regions: Vec::new(),
            modalities: vec![Modality::Text],
            discovery: default_discovery(),
            status,
            adapter_version: default_adapter_version(),
            last_verified: None,
            is_gateway: false,
            requires_deployment: false,
        }
    }

    pub fn with_url(mut self, base: &str) -> Self {
        self.default_base_url = Some(base.to_string());
        self
    }
    pub fn with_protocols(mut self, p: Vec<ApiProtocol>) -> Self {
        self.protocols = p;
        self
    }
    pub fn with_modalities(mut self, m: Vec<Modality>) -> Self {
        self.modalities = m;
        self
    }
    pub fn with_auth(mut self, a: Vec<&str>) -> Self {
        self.auth_methods = a.iter().map(|s| s.to_string()).collect();
        self
    }
    pub fn gateway(mut self) -> Self {
        self.is_gateway = true;
        self
    }
    pub fn with_discovery(mut self, d: &str) -> Self {
        self.discovery = d.to_string();
        self
    }

    /// Invariantes mínimas de um descritor TOML profissional do registry.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.is_empty()
            || !self
                .id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!("id inválido (use [a-z0-9-_]): '{}'", self.id));
        }
        if self.name.trim().is_empty() {
            return Err("name obrigatório".to_string());
        }
        if let Some(u) = &self.default_base_url {
            if !(u.starts_with("http://") || u.starts_with("https://")) {
                return Err(format!(
                    "default_base_url deve começar com http(s)://: '{u}'"
                ));
            }
        }
        if !["api", "catalog", "manual", "deployment"].contains(&self.discovery.as_str()) {
            return Err(format!(
                "discovery inválido: '{}' (esperado api|catalog|manual|deployment)",
                self.discovery
            ));
        }
        Ok(())
    }
}

/// Registro em memória + persistência opcional em TOML (custom providers).
#[derive(Debug, Clone, Default)]
pub struct ProviderRegistry {
    providers: Vec<ProviderDescriptor>,
}

impl ProviderRegistry {
    pub fn builtin() -> Self {
        let mut r = ProviderRegistry::default();
        for d in builtin_providers() {
            r.register(d);
        }
        r
    }

    pub fn register(&mut self, d: ProviderDescriptor) {
        if let Some(existing) = self.providers.iter_mut().find(|p| p.id == d.id) {
            *existing = d;
        } else {
            self.providers.push(d);
        }
    }

    pub fn get(&self, id: &str) -> Option<&ProviderDescriptor> {
        self.providers.iter().find(|p| p.id == id)
    }

    pub fn list(&self) -> &[ProviderDescriptor] {
        &self.providers
    }

    pub fn search(&self, query: &str) -> Vec<&ProviderDescriptor> {
        let q = query.to_ascii_lowercase();
        self.providers
            .iter()
            .filter(|p| {
                p.id.to_ascii_lowercase().contains(&q)
                    || p.name.to_ascii_lowercase().contains(&q)
                    || p.description.to_ascii_lowercase().contains(&q)
            })
            .collect()
    }

    pub fn by_category(&self, cat: ProviderCategory) -> Vec<&ProviderDescriptor> {
        self.providers
            .iter()
            .filter(|p| p.category == cat)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.providers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Carrega provedores customizados de um diretório TOML (sem recompilar).
    /// Recursivo: `official/`, `gateways/`, `local/`, `specialized/`,
    /// `custom/` e subpastas arbitrárias são percorridas em ordem estável.
    /// IDs repetidos substituem o descritor anterior (arquivo vence builtin).
    pub fn load_custom_dir(&mut self, dir: &std::path::Path) -> usize {
        self.load_dir_recursive(dir).loaded
    }

    /// Como `load_custom_dir`, mas relatando arquivos inválidos em vez de
    /// ignorá-los silenciosamente (parse ou validação de descritor).
    pub fn load_dir_recursive(&mut self, dir: &std::path::Path) -> RegistryLoadReport {
        let mut report = RegistryLoadReport::default();
        let mut files = Vec::new();
        collect_toml_files(dir, &mut files);
        for path in files {
            match std::fs::read_to_string(&path) {
                Ok(text) => match toml::from_str::<ProviderDescriptor>(&text) {
                    Ok(d) => match d.validate() {
                        Ok(()) => {
                            self.register(d);
                            report.loaded += 1;
                        }
                        Err(e) => report.errors.push(format!("{}: {e}", path.display())),
                    },
                    Err(e) => report.errors.push(format!("{}: {e}", path.display())),
                },
                Err(e) => report.errors.push(format!("{}: {e}", path.display())),
            }
        }
        report
    }
}

/// Resultado de um carregamento recursivo do registry (TOML por categoria).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RegistryLoadReport {
    pub loaded: usize,
    pub errors: Vec<String>,
}

fn collect_toml_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_toml_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            out.push(path);
        }
    }
}

/// Catálogo builtin. Adaptadores reais: OpenAI, Anthropic, Gemini e
/// OpenAI-compatible (inclui provedores com chat completions documentado
/// marcados `Partial`, executáveis via `OpenAiAdapter` com a base_url daqui).
/// Os demais são `CatalogOnly`/`Planned` com metadados públicos documentados
/// — nunca fingimos integração.
pub fn builtin_providers() -> Vec<ProviderDescriptor> {
    use IntegrationStatus::*;
    use ProviderCategory::*;

    let text = vec![Modality::Text];
    let mut v: Vec<ProviderDescriptor> = Vec::new();

    // ---- Adaptadores implementados (Fase 2/3) ----
    v.push(
        ProviderDescriptor::new("openai", "OpenAI", ModelProvider, Partial)
            .with_url("https://api.openai.com/v1")
            .with_protocols(vec![ApiProtocol::OpenAi])
            .with_modalities(vec![
                Modality::Text,
                Modality::Image,
                Modality::Audio,
                Modality::Embedding,
            ]),
    );
    v.push(
        ProviderDescriptor::new("anthropic", "Anthropic", ModelProvider, Partial)
            .with_url("https://api.anthropic.com/v1")
            .with_protocols(vec![ApiProtocol::Anthropic])
            .with_modalities(vec![Modality::Text, Modality::Image]),
    );
    v.push(
        ProviderDescriptor::new(
            "google-gemini",
            "Google Gemini (AI Studio)",
            ModelProvider,
            Partial,
        )
        .with_url("https://generativelanguage.googleapis.com/v1beta")
        .with_protocols(vec![ApiProtocol::Gemini])
        .with_modalities(vec![
            Modality::Text,
            Modality::Image,
            Modality::Audio,
            Modality::Video,
        ]),
    );
    v.push(
        ProviderDescriptor::new("openrouter", "OpenRouter", Gateway, Partial)
            .with_url("https://openrouter.ai/api/v1")
            .with_protocols(vec![ApiProtocol::OpenAiCompatible])
            .gateway(),
    );
    v.push(
        ProviderDescriptor::new(
            "openai-compatible",
            "OpenAI-compatible (genérico)",
            Custom,
            Partial,
        )
        .with_protocols(vec![ApiProtocol::OpenAiCompatible]),
    );

    // ---- Laboratórios / provedores de modelo (catalogados, adaptador planejado) ----
    let labs: &[(&str, &str, Option<&str>)] = &[
        ("google-vertex", "Google Vertex AI", None),
        ("azure-openai", "Microsoft Azure OpenAI", None),
        ("azure-foundry", "Microsoft Azure AI Foundry", None),
        ("amazon-bedrock", "Amazon Bedrock", None),
        ("amazon-sagemaker", "Amazon SageMaker", None),
        ("mistral", "Mistral AI", Some("https://api.mistral.ai/v1")),
        ("xai", "xAI", Some("https://api.x.ai/v1")),
        ("deepseek", "DeepSeek", Some("https://api.deepseek.com/v1")),
        ("cohere", "Cohere", Some("https://api.cohere.com/v2")),
        ("ai21", "AI21 Labs", None),
        ("meta", "Meta (Llama API)", None),
        (
            "perplexity",
            "Perplexity",
            Some("https://api.perplexity.ai"),
        ),
        ("qwen-cloud", "Qwen Cloud (Alibaba)", None),
        ("moonshot", "Moonshot AI / Kimi", None),
        ("minimax", "MiniMax", None),
        ("zhipu", "Z.AI / Zhipu", None),
        ("reka", "Reka AI", None),
        ("writer", "Writer", None),
        ("ibm-watsonx", "IBM watsonx.ai", None),
        ("databricks", "Databricks", None),
        ("snowflake-cortex", "Snowflake Cortex AI", None),
        ("oracle-oci", "Oracle OCI Generative AI", None),
        ("sap-ai-core", "SAP AI Core", None),
    ];
    // OpenAI-compatible documentado (chat completions em base_url conhecida):
    // executável hoje via OpenAiAdapter com a base_url do registry.
    const LABS_COMPAT: &[&str] = &["mistral", "xai", "deepseek", "perplexity"];
    for (id, name, url) in labs {
        let status = if LABS_COMPAT.contains(id) {
            Partial
        } else {
            CatalogOnly
        };
        let mut d = ProviderDescriptor::new(id, name, ModelProvider, status)
            .with_protocols(vec![ApiProtocol::OpenAiCompatible]);
        if let Some(u) = url {
            d = d.with_url(u);
        }
        if *id == "azure-openai" || *id == "amazon-bedrock" || *id == "google-vertex" {
            d.requires_deployment = true;
            d.discovery = "deployment".to_string();
            d.category = CloudPlatform;
        }
        v.push(d);
    }

    // ---- Plataformas de inferência ----
    let inference: &[(&str, &str, Option<&str>)] = &[
        ("groq", "Groq", Some("https://api.groq.com/openai/v1")),
        ("cerebras", "Cerebras", Some("https://api.cerebras.ai/v1")),
        (
            "together",
            "Together AI",
            Some("https://api.together.xyz/v1"),
        ),
        (
            "fireworks",
            "Fireworks AI",
            Some("https://api.fireworks.ai/inference/v1"),
        ),
        (
            "deepinfra",
            "DeepInfra",
            Some("https://api.deepinfra.com/v1/openai"),
        ),
        (
            "huggingface",
            "Hugging Face Inference Providers",
            Some("https://router.huggingface.co/v1"),
        ),
        (
            "replicate",
            "Replicate",
            Some("https://api.replicate.com/v1"),
        ),
        ("baseten", "Baseten", None),
        ("runpod", "RunPod", None),
        ("modal", "Modal", None),
        ("hyperbolic", "Hyperbolic", None),
        ("novita", "Novita AI", None),
        ("nebius", "Nebius AI Studio", None),
        ("lambda", "Lambda AI", None),
        (
            "sambanova",
            "SambaNova",
            Some("https://api.sambanova.ai/v1"),
        ),
        ("nvidia-nim", "NVIDIA NIM", None),
        ("coreweave", "CoreWeave", None),
        ("scaleway", "Scaleway", None),
        ("ovhcloud", "OVHcloud AI Endpoints", None),
        ("cloudflare-workers-ai", "Cloudflare Workers AI", None),
        ("featherless", "Featherless AI", None),
        ("friendliai", "FriendliAI", None),
        ("gmi-cloud", "GMI Cloud", None),
        ("crusoe", "Crusoe", None),
        ("chutes", "Chutes", None),
        ("zerogpu", "ZeroGPU", None),
    ];
    // OpenAI-compatible documentado com base_url pública de chat completions.
    // Replicate (predictions API) e os sem endpoint ficam CatalogOnly honestos.
    const INFERENCE_COMPAT: &[&str] = &[
        "groq",
        "cerebras",
        "together",
        "fireworks",
        "deepinfra",
        "sambanova",
        "huggingface",
    ];
    for (id, name, url) in inference {
        let status = if INFERENCE_COMPAT.contains(id) {
            Partial
        } else {
            CatalogOnly
        };
        let mut d = ProviderDescriptor::new(id, name, InferenceProvider, status)
            .with_protocols(vec![ApiProtocol::OpenAiCompatible]);
        if let Some(u) = url {
            d = d.with_url(u);
        }
        v.push(d);
    }

    // ---- Gateways / agregadores ----
    let gateways: &[(&str, &str, Option<&str>)] = &[
        ("litellm", "LiteLLM Proxy", Some("http://127.0.0.1:4000/v1")),
        ("vercel-ai-gateway", "Vercel AI Gateway", None),
        ("helicone", "Helicone", None),
        ("cometapi", "CometAPI", None),
        ("eden-ai", "Eden AI", None),
        ("nanogpt", "NanoGPT", None),
        ("hostinger-router", "Hostinger AI Router", None),
        ("aiml-api", "AI/ML API", None),
    ];
    for (id, name, url) in gateways {
        let mut d = ProviderDescriptor::new(id, name, Gateway, CatalogOnly)
            .with_protocols(vec![ApiProtocol::OpenAiCompatible])
            .gateway();
        if let Some(u) = url {
            d = d.with_url(u);
        }
        v.push(d);
    }

    // ---- Especializados multimodais ----
    let specialized: &[(&str, &str, ProviderCategory, Vec<Modality>)] = &[
        (
            "black-forest-labs",
            "Black Forest Labs",
            ImageProvider,
            vec![Modality::Image],
        ),
        (
            "stability-ai",
            "Stability AI",
            ImageProvider,
            vec![Modality::Image],
        ),
        ("recraft", "Recraft", ImageProvider, vec![Modality::Image]),
        (
            "fal-ai",
            "fal.ai",
            ImageProvider,
            vec![Modality::Image, Modality::Video],
        ),
        (
            "elevenlabs",
            "ElevenLabs",
            AudioProvider,
            vec![Modality::Audio],
        ),
        ("deepgram", "Deepgram", AudioProvider, vec![Modality::Audio]),
        (
            "assemblyai",
            "AssemblyAI",
            AudioProvider,
            vec![Modality::Audio],
        ),
        ("soniox", "Soniox", AudioProvider, vec![Modality::Audio]),
        (
            "voyage-ai",
            "Voyage AI",
            EmbeddingProvider,
            vec![Modality::Embedding],
        ),
        (
            "jina-ai",
            "Jina AI",
            EmbeddingProvider,
            vec![Modality::Embedding],
        ),
        ("runway", "Runway", VideoProvider, vec![Modality::Video]),
    ];
    for (id, name, cat, mods) in specialized {
        v.push(ProviderDescriptor::new(id, name, *cat, CatalogOnly).with_modalities(mods.clone()));
    }

    // ---- Runtimes locais (adaptadores em aoryu-runtime) ----
    let locals: &[(&str, &str, Option<&str>)] = &[
        (
            "aoryu",
            "Aoryu Runtime (local)",
            Some("http://127.0.0.1:8080/v1"),
        ),
        ("ollama", "Ollama", Some("http://127.0.0.1:11434")),
        ("llama-cpp", "llama.cpp", Some("http://127.0.0.1:8080/v1")),
        ("lm-studio", "LM Studio", Some("http://127.0.0.1:1234/v1")),
        ("vllm", "vLLM", Some("http://127.0.0.1:8000/v1")),
        ("sglang", "SGLang", Some("http://127.0.0.1:30000/v1")),
        ("localai", "LocalAI", Some("http://127.0.0.1:8080/v1")),
        ("jan", "Jan", Some("http://127.0.0.1:1337/v1")),
        ("docker-model-runner", "Docker Model Runner", None),
        ("xinference", "Xinference", None),
        ("tgi", "Hugging Face TGI", None),
    ];
    for (id, name, url) in locals {
        let status = if *id == "aoryu"
            || *id == "ollama"
            || *id == "llama-cpp"
            || *id == "lm-studio"
            || *id == "vllm"
        {
            Experimental
        } else {
            CatalogOnly
        };
        let mut d = ProviderDescriptor::new(id, name, LocalRuntime, status)
            .with_protocols(vec![
                ApiProtocol::LocalRuntime,
                ApiProtocol::OpenAiCompatible,
            ])
            .with_discovery("api");
        if let Some(u) = url {
            d = d.with_url(u);
        }
        v.push(d);
    }

    let _ = text;
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registry_has_core_providers() {
        let r = ProviderRegistry::builtin();
        assert!(r.get("openai").is_some());
        assert!(r.get("anthropic").is_some());
        assert!(r.get("openrouter").is_some());
        assert!(r.get("ollama").is_some());
        assert!(
            r.len() >= 60,
            "catálogo base deve ser amplo, tem {}",
            r.len()
        );
    }

    #[test]
    fn search_works() {
        let r = ProviderRegistry::builtin();
        assert!(!r.search("openai").is_empty());
        assert!(r.search("zzz-nonexistent").is_empty());
    }

    #[test]
    fn load_dir_recursive_loads_nested_and_reports_errors() {
        let dir = std::env::temp_dir().join(format!("aoryu-registry-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("official")).unwrap();
        std::fs::create_dir_all(dir.join("local")).unwrap();
        std::fs::write(
            dir.join("official").join("demo.toml"),
            "id=\"demo-prov\"\nname=\"Demo\"\ncategory=\"custom\"\nstatus=\"catalog_only\"\nprotocols=[\"open_ai_compatible\"]\n",
        )
        .unwrap();
        std::fs::write(dir.join("local").join("broken.toml"), "id = [\n").unwrap();
        std::fs::write(
            dir.join("local").join("invalid.toml"),
            "id=\"Demo Ruim!\"\nname=\"X\"\ncategory=\"custom\"\nstatus=\"catalog_only\"\n",
        )
        .unwrap();
        let mut r = ProviderRegistry::builtin();
        let report = r.load_dir_recursive(&dir);
        assert_eq!(report.loaded, 1, "erros: {:?}", report.errors);
        assert_eq!(report.errors.len(), 2, "erros: {:?}", report.errors);
        assert!(r.get("demo-prov").is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn descriptor_validate_rejects_bad_base_url() {
        let mut d = ProviderDescriptor::new(
            "demo-prov",
            "Demo",
            ProviderCategory::Custom,
            IntegrationStatus::CatalogOnly,
        );
        d.default_base_url = Some("ftp://exemplo.invalid".into());
        assert!(d.validate().is_err());
        d.default_base_url = Some("https://exemplo.invalid/v1".into());
        assert!(d.validate().is_ok());
    }

    #[test]
    fn unimplemented_providers_are_honest() {
        let r = ProviderRegistry::builtin();
        // groq está catalogado, mas NÃO tem adaptador HTTP próprio nesta fase
        let groq = r.get("groq").unwrap();
        assert_ne!(groq.status, IntegrationStatus::FullyTested);
    }
}
