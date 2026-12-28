//! AORYU Agent Engine
//!
//! - Dez perfis de agentes iniciais com modelo/provedor configuráveis.
//! - Loop de agente com ferramentas (filesystem, search, terminal, git...).
//! - Orquestrador com delegação, limites de concorrência e isolamento.
//! - Segurança: workspace sandbox, aprovação para ações destrutivas,
//!   proteção contra path traversal e command injection.

pub mod agents;
pub mod r#loop;
pub mod mcp;
pub mod orchestrator;
pub mod tools;
pub mod emotion;
pub mod memory;
pub mod run;
pub mod autonomous;
pub mod agent_office;

pub use agents::{AgentProfile, AgentRegistry, builtin_agents};
pub use r#loop::{run_agent_loop, AgentMode, AgentRunResult, ChatExecutor};
pub use orchestrator::{Orchestrator, TaskPlan};
pub use tools::{ToolEngine, ToolResult, ToolContext};
pub use emotion::{Emotion, AgentEmotionState};
pub use memory::{AgentMemory, MemoryHub, MemoryEntry, MemoryKind};
pub use run::{AgentRunRecord, AgentRunStatus, RunRegistry};
