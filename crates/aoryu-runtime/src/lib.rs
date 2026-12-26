//! AORYU Local Runtime Manager
//!
//! Integra engines existentes (não desenvolve inferência do zero):
//! Ollama, llama.cpp (llama-server), LM Studio, vLLM.
//! O Strata usa adaptador próprio apenas quando sua API estiver documentada
//! na versão instalada — nunca inventamos endpoints.

pub mod backends;
pub mod gguf;
pub mod manager;
pub mod process;

pub use backends::{LocalBackend, RuntimeKind};
pub use manager::{LocalModelFile, RuntimeManager, RuntimeStatus};
