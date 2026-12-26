//! AORYU Provider Hub
//!
//! - Registry central de provedores (extensível, sem tocar o core).
//! - Adaptadores por protocolo: OpenAI, Anthropic, Gemini, OpenAI-compatible.
//! - Credential Manager (múltiplas contas, segredos fora do config.toml).
//! - Model Catalog (models.dev + OpenRouter + descoberta direta).
//! - API Gateway + Model Router (fallback, custo, telemetria).
//!
//! Regra de ouro: um provedor no catálogo NÃO significa adaptador implementado.
//! `IntegrationStatus` registra o estado real de cada integração.

pub mod adapter;
pub mod catalog;
pub mod credentials;
pub mod gateway;
pub mod registry;
pub mod router;

pub use adapter::{ProviderAdapter, ProviderContext, ConnectionReport, ProviderHealth};
pub use catalog::ModelCatalog;
pub use credentials::{CredentialManager, CredentialEntry};
pub use gateway::ApiGateway;
pub use registry::{ProviderDescriptor, ProviderRegistry, RegistryLoadReport};
pub use router::{ModelRouter, RoutingPolicy, UsageRecord};
