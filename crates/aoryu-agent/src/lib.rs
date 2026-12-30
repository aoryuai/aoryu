//! AORYU Agent Engine
//!
//! - Dez perfis de agentes iniciais com modelo/provedor configuráveis.
//! - Loop de agente com ferramentas (filesystem, search, terminal, git...).
//! - Orquestrador com delegação, limites de concorrência e isolamento.
//! - Segurança: workspace sandbox, aprovação para ações destrutivas,
//!   proteção contra path traversal e command injection.

pub mod agent_office;
pub mod agents;
pub mod autonomous;
pub mod emotion;
pub mod r#loop;
pub mod mcp;
pub mod memory;
pub mod orchestrator;
pub mod run;
pub mod tools;

pub use agents::{builtin_agents, AgentProfile, AgentRegistry};
pub use emotion::{AgentEmotionState, Emotion};
pub use memory::{AgentMemory, MemoryEntry, MemoryHub, MemoryKind};
pub use orchestrator::{Orchestrator, TaskPlan};
pub use r#loop::{run_agent_loop, AgentMode, AgentRunResult, ChatExecutor};
pub use run::{AgentRunRecord, AgentRunStatus, RunRegistry};
pub use tools::{ToolContext, ToolEngine, ToolResult};
