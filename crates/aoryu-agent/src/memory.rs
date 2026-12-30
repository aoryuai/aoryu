//! Sistema de memória compartilhada entre agentes.
//!
//! Cada agente pode escrever memórias (fatos, insights, decisões) que
//! outros agentes podem ler. A memória é persistida em disco e injetada
//! no prompt de sistema de cada agente para manter contexto.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub agent_id: String,
    pub kind: MemoryKind,
    pub content: String,
    pub timestamp: String,
    pub tags: Vec<String>,
    pub importance: f32, // 0.0 a 1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Fact,
    Decision,
    Insight,
    Error,
    Preference,
    Skill,
    Context,
}

impl MemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryKind::Fact => "fato",
            MemoryKind::Decision => "decisão",
            MemoryKind::Insight => "insight",
            MemoryKind::Error => "erro",
            MemoryKind::Preference => "preferência",
            MemoryKind::Skill => "habilidade",
            MemoryKind::Context => "contexto",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentMemory {
    pub entries: Vec<MemoryEntry>,
    pub agent_id: String,
}

impl AgentMemory {
    pub fn new(agent_id: &str) -> Self {
        Self {
            entries: Vec::new(),
            agent_id: agent_id.to_string(),
        }
    }

    pub fn add(&mut self, kind: MemoryKind, content: &str, tags: Vec<String>, importance: f32) {
        let entry = MemoryEntry {
            id: uuid::Uuid::new_v4().to_string(),
            agent_id: self.agent_id.clone(),
            kind,
            content: content.to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            tags,
            importance: importance.clamp(0.0, 1.0),
        };
        self.entries.push(entry);
        // Limita a 200 entradas por agente
        if self.entries.len() > 200 {
            self.entries.drain(0..(self.entries.len() - 200));
        }
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<&MemoryEntry> {
        let q = query.to_lowercase();
        self.entries
            .iter()
            .filter(|e| {
                e.content.to_lowercase().contains(&q)
                    || e.tags.iter().any(|t| t.to_lowercase().contains(&q))
            })
            .take(limit)
            .collect()
    }

    pub fn recent(&self, limit: usize) -> Vec<&MemoryEntry> {
        self.entries.iter().rev().take(limit).collect()
    }

    pub fn important(&self, threshold: f32) -> Vec<&MemoryEntry> {
        self.entries
            .iter()
            .filter(|e| e.importance >= threshold)
            .collect()
    }

    pub fn prompt_section(&self, max_entries: usize) -> String {
        let recent = self.recent(max_entries);
        if recent.is_empty() {
            return "Memória: sem entradas recentes.".to_string();
        }
        let mut section = String::from("Memória do agente (últimas entradas):\n");
        for e in recent {
            section.push_str(&format!(
                "- [{}] {}: {}\n",
                e.kind.as_str(),
                e.timestamp,
                e.content
            ));
        }
        section
    }
}

/// Hub de memória compartilhada entre múltiplos agentes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryHub {
    pub agents: HashMap<String, AgentMemory>,
    pub shared: Vec<MemoryEntry>,
}

impl MemoryHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn agent_memory(&mut self, agent_id: &str) -> &mut AgentMemory {
        self.agents
            .entry(agent_id.to_string())
            .or_insert_with(|| AgentMemory::new(agent_id))
    }

    pub fn publish_shared(&mut self, entry: MemoryEntry) {
        self.shared.push(entry);
        if self.shared.len() > 500 {
            self.shared.drain(0..(self.shared.len() - 500));
        }
    }

    pub fn broadcast(
        &mut self,
        from_agent: &str,
        kind: MemoryKind,
        content: &str,
        tags: Vec<String>,
        importance: f32,
    ) {
        let entry = MemoryEntry {
            id: uuid::Uuid::new_v4().to_string(),
            agent_id: from_agent.to_string(),
            kind,
            content: content.to_string(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            tags,
            importance: importance.clamp(0.0, 1.0),
        };
        self.publish_shared(entry);
    }

    pub fn shared_prompt_section(&self, max_entries: usize) -> String {
        if self.shared.is_empty() {
            return "Memória compartilhada: vazia.".to_string();
        }
        let mut section = String::from("Memória compartilhada entre agentes:\n");
        for e in self.shared.iter().rev().take(max_entries) {
            section.push_str(&format!(
                "- [{}] {} ({}): {}\n",
                e.kind.as_str(),
                e.agent_id,
                e.timestamp,
                e.content
            ));
        }
        section
    }

    pub fn save_to_disk(&self, path: &PathBuf) -> Result<(), std::io::Error> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    pub fn load_from_disk(path: &PathBuf) -> Result<Self, std::io::Error> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let content = std::fs::read_to_string(path)?;
        serde_json::from_str(&content)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }
}
