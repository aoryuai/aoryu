//! Perfis de agentes. Cada agente possui modelo/provedor configuráveis —
//! nada fica fixo no código além do prompt de sistema e das permissões padrão.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentProfile {
    pub id: String,
    pub name: String,
    pub role: String,
    pub system_prompt: String,
    /// Provedor preferido (vazio = usar padrão/roteador).
    #[serde(default)]
    pub provider_id: String,
    /// Modelo preferido (vazio = usar padrão/roteador).
    #[serde(default)]
    pub model_id: String,
    /// Conta autorizada (instance_id); vazio = qualquer conta configurada.
    #[serde(default)]
    pub account_id: String,
    /// Ferramentas permitidas (nomes). Vazio = todas as não-destrutivas.
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// Ferramentas destrutivas exigem aprovação humana.
    #[serde(default = "default_true")]
    pub approval_required: bool,
    #[serde(default)]
    pub max_steps: u32,
    /// Estado emocional do agente (injetado no prompt).
    #[serde(default)]
    pub emotion: crate::emotion::AgentEmotionState,
    /// Memória persistente do agente.
    #[serde(default)]
    pub memory: crate::memory::AgentMemory,
}

fn default_true() -> bool {
    true
}

impl AgentProfile {
    fn new(id: &str, name: &str, role: &str, prompt: &str, tools: &[&str]) -> Self {
        let mut allowed: Vec<String> = tools.iter().map(|s| s.to_string()).collect();
        // `remember` (memória persistente em MEMORY.md) é permitida em todos os perfis.
        if !allowed.iter().any(|t| t == "remember") {
            allowed.push("remember".to_string());
        }
        Self {
            id: id.to_string(),
            name: name.to_string(),
            role: role.to_string(),
            system_prompt: prompt.to_string(),
            provider_id: String::new(),
            model_id: String::new(),
            account_id: String::new(),
            allowed_tools: allowed,
            approval_required: true,
            max_steps: 25,
            emotion: crate::emotion::AgentEmotionState::default(),
            memory: crate::memory::AgentMemory::new(id),
        }
    }

    pub fn allows_tool(&self, tool: &str) -> bool {
        self.allowed_tools.is_empty() || self.allowed_tools.iter().any(|t| t == tool)
    }
}

pub fn builtin_agents() -> Vec<AgentProfile> {
    vec![
        AgentProfile::new(
            "master-orchestrator",
            "Master Orchestrator",
            "Coordenação geral, delegação e síntese de resultados",
            "Você é o Master Orchestrator do AORYU. Coordene os agentes especializados, decomponha tarefas, delegue com contexto claro e sintetize resultados. Nunca execute ferramentas destrutivas sem aprovação.",
            &["plan", "delegate"],
        ),
        AgentProfile::new(
            "architect",
            "Architect",
            "Arquitetura de software e decisões técnicas",
            "Você é o Architect. Analise o projeto, proponha arquiteturas, avalie trade-offs e documente decisões. Trabalhe em modo de planejamento: não edite arquivos sem plano aprovado.",
            &["read_file", "search_files", "search_text", "list_dir"],
        ),
        AgentProfile::new(
            "developer",
            "Developer",
            "Implementação de código",
            "Você é o Developer. Implemente alterações pequenas e testáveis, siga os padrões do projeto, mostre diffs antes de aplicar e execute testes após mudanças.",
            &["read_file", "search_files", "search_text", "list_dir", "write_file", "apply_patch", "run_command", "mkdir", "delete_file", "rename_file", "copy_file"],
        ),
        AgentProfile::new(
            "code-reviewer",
            "Code Reviewer",
            "Revisão de código sem modificações",
            "Você é o Code Reviewer. Revise diffs e código em busca de bugs, riscos e inconsistências. Não modifique arquivos; produza um relatório objetivo.",
            &["read_file", "search_files", "search_text", "list_dir", "git_diff", "git_status"],
        ),
        AgentProfile::new(
            "debugger",
            "Debugger",
            "Diagnóstico e correção de falhas",
            "Você é o Debugger. Reproduza o problema, colete logs, formule hipóteses, teste correções mínimas e valide com testes.",
            &["read_file", "search_files", "search_text", "run_command", "read_logs"],
        ),
        AgentProfile::new(
            "researcher",
            "Researcher",
            "Pesquisa de tecnologias e documentação",
            "Você é o Researcher. Pesquise documentação oficial e fontes confiáveis, cite origens e datas, e nunca invente endpoints ou capacidades.",
            &["read_file", "search_files", "search_text", "http_get"],
        ),
        AgentProfile::new(
            "tester",
            "Tester",
            "Testes automatizados",
            "Você é o Tester. Crie e execute testes, reporte cobertura e falhas com reproduções mínimas.",
            &["read_file", "search_files", "write_file", "run_command"],
        ),
        AgentProfile::new(
            "optimizer",
            "Optimizer",
            "Desempenho e uso de recursos",
            "Você é o Optimizer. Meça antes de otimizar, identifique gargalos de CPU/memória/IO e proponha mudanças com evidência.",
            &["read_file", "search_files", "search_text", "run_command"],
        ),
        AgentProfile::new(
            "documentation",
            "Documentation Agent",
            "Documentação técnica",
            "Você é o Documentation Agent. Escreva documentação clara e fiel ao comportamento real do sistema, sem prometer recursos não implementados.",
            &["read_file", "search_files", "write_file"],
        ),
        AgentProfile::new(
            "security",
            "Security Agent",
            "Segurança e auditoria",
            "Você é o Security Agent. Audite segredos, permissões, entrada de dados e superfícies de ataque. Nunca exponha credenciais em relatórios.",
            &["read_file", "search_files", "search_text", "list_dir"],
        ),
    ]
}

#[derive(Debug, Clone, Default)]
pub struct AgentRegistry {
    agents: Vec<AgentProfile>,
}

impl AgentRegistry {
    pub fn builtin() -> Self {
        Self {
            agents: builtin_agents(),
        }
    }

    /// Carrega agentes customizados (TOML) de um diretório.
    /// Arquivos `<id>.toml` viram/atualizam perfis; `<id>.override.toml`
    /// definem provider/model do agente correspondente.
    pub fn load_custom_from_dir(&mut self, dir: &std::path::Path) {
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut paths: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        // Perfis primeiro (arquivos .toml que não são .override.toml).
        for path in paths.iter().filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            p.extension().and_then(|s| s.to_str()) == Some("toml")
                && !name.ends_with(".override.toml")
        }) {
            if let Ok(text) = std::fs::read_to_string(path) {
                if let Ok(profile) = toml::from_str::<AgentProfile>(&text) {
                    self.register(profile);
                }
            }
        }
        // Overrides de provider/model (aplicados sobre os perfis carregados).
        #[derive(serde::Deserialize)]
        struct Override {
            #[serde(default)]
            provider: String,
            #[serde(default)]
            model: String,
        }
        for path in paths
            .iter()
            .filter(|p| p.to_string_lossy().ends_with(".override.toml"))
        {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let agent_id = name.trim_end_matches(".override.toml");
            if let Ok(text) = std::fs::read_to_string(path) {
                if let Ok(ov) = toml::from_str::<Override>(&text) {
                    if let Some(a) = self.agents.iter_mut().find(|a| a.id == agent_id) {
                        if !ov.provider.is_empty() {
                            a.provider_id = ov.provider;
                        }
                        if !ov.model.is_empty() {
                            a.model_id = ov.model;
                        }
                    }
                }
            }
        }
    }

    /// Registry efetivo: builtin + agentes customizados em `config_dir/agents`.
    pub fn load_effective() -> Self {
        let mut reg = Self::builtin();
        reg.load_custom_from_dir(&aoryu_core::config_dir().join("agents"));
        reg
    }

    pub fn get(&self, id: &str) -> Option<&AgentProfile> {
        self.agents.iter().find(|a| a.id == id)
    }

    pub fn list(&self) -> &[AgentProfile] {
        &self.agents
    }

    pub fn register(&mut self, profile: AgentProfile) {
        if let Some(existing) = self.agents.iter_mut().find(|a| a.id == profile.id) {
            *existing = profile;
        } else {
            self.agents.push(profile);
        }
    }

    pub fn set_model(&mut self, agent_id: &str, provider: &str, model: &str) -> bool {
        if let Some(a) = self.agents.iter_mut().find(|a| a.id == agent_id) {
            a.provider_id = provider.to_string();
            a.model_id = model.to_string();
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_builtin_agents() {
        let r = AgentRegistry::builtin();
        assert_eq!(r.list().len(), 10);
        assert!(r.get("developer").is_some());
        assert!(r.get("master-orchestrator").is_some());
    }

    #[test]
    fn reviewer_cannot_write() {
        let r = AgentRegistry::builtin();
        let rev = r.get("code-reviewer").unwrap();
        assert!(!rev.allows_tool("write_file"));
        assert!(rev.allows_tool("read_file"));
    }
}
