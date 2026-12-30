//! Multi-Agent Orchestrator: delegação, paralelismo limitado, dependências
//! simples e isolamento por workspace (Git worktree quando disponível).

use crate::agents::{AgentProfile, AgentRegistry};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubTask {
    pub id: String,
    pub title: String,
    pub agent_id: String,
    pub prompt: String,
    /// IDs de subtarefas das quais esta depende.
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Arquivos que esta subtarefa pode tocar (para detectar conflitos).
    #[serde(default)]
    pub touches: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskPlan {
    pub goal: String,
    pub subtasks: Vec<SubTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DelegationResult {
    pub subtask_id: String,
    pub agent_id: String,
    pub status: String,
    pub summary: String,
}

pub struct Orchestrator {
    pub registry: AgentRegistry,
    pub max_concurrent: usize,
}

impl Orchestrator {
    pub fn new(registry: AgentRegistry, max_concurrent: usize) -> Self {
        Self {
            registry,
            max_concurrent: max_concurrent.max(1),
        }
    }

    pub fn agent(&self, id: &str) -> Option<&AgentProfile> {
        self.registry.get(id)
    }

    /// Valida um plano: agentes existentes, dependências válidas e conflitos
    /// de arquivos entre subtarefas paralelas (sem dependência entre elas).
    pub fn validate_plan(&self, plan: &TaskPlan) -> Result<(), String> {
        let ids: std::collections::HashSet<&str> =
            plan.subtasks.iter().map(|s| s.id.as_str()).collect();
        for st in &plan.subtasks {
            if self.registry.get(&st.agent_id).is_none() {
                return Err(format!("agente desconhecido: {}", st.agent_id));
            }
            for dep in &st.depends_on {
                if !ids.contains(dep.as_str()) {
                    return Err(format!(
                        "subtarefa {} depende de id inexistente: {}",
                        st.id, dep
                    ));
                }
                if dep == &st.id {
                    return Err(format!("subtarefa {} depende de si mesma", st.id));
                }
            }
        }
        // Conflito: duas subtarefas independentes tocando o mesmo arquivo.
        for i in 0..plan.subtasks.len() {
            for j in (i + 1)..plan.subtasks.len() {
                let a = &plan.subtasks[i];
                let b = &plan.subtasks[j];
                let a_depends_b = a.depends_on.contains(&b.id);
                let b_depends_a = b.depends_on.contains(&a.id);
                if a_depends_b || b_depends_a {
                    continue; // serializadas pela dependência
                }
                for f in &a.touches {
                    if b.touches.contains(f) {
                        return Err(format!(
                            "conflito de arquivos: '{}' é tocado por {} e {} sem dependência entre elas (use Git worktree ou adicione dependência)",
                            f, a.id, b.id
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Ordem topológica simples (Kahn) respeitando dependências.
    pub fn execution_order(&self, plan: &TaskPlan) -> Result<Vec<String>, String> {
        let mut order = Vec::new();
        let mut done = std::collections::HashSet::new();
        let mut remaining: Vec<&SubTask> = plan.subtasks.iter().collect();
        while !remaining.is_empty() {
            let mut progressed = false;
            let mut next = Vec::new();
            for st in remaining.drain(..) {
                if st.depends_on.iter().all(|d| done.contains(d.as_str())) {
                    order.push(st.id.clone());
                    done.insert(st.id.clone());
                    progressed = true;
                } else {
                    next.push(st);
                }
            }
            if !progressed {
                return Err("ciclo de dependências detectado no plano".to_string());
            }
            remaining = next;
        }
        Ok(order)
    }

    /// Plano padrão para "implementar uma funcionalidade".
    pub fn default_feature_plan(&self, goal: &str) -> TaskPlan {
        TaskPlan {
            goal: goal.to_string(),
            subtasks: vec![
                SubTask {
                    id: "explore".into(),
                    title: "Explorar o projeto e a arquitetura".into(),
                    agent_id: "architect".into(),
                    prompt: format!("Analise o projeto e planeje a implementação de: {goal}"),
                    depends_on: vec![],
                    touches: vec![],
                },
                SubTask {
                    id: "implement".into(),
                    title: "Implementar".into(),
                    agent_id: "developer".into(),
                    prompt: format!("Implemente: {goal}. Mostre diffs e rode testes."),
                    depends_on: vec!["explore".into()],
                    touches: vec![],
                },
                SubTask {
                    id: "review".into(),
                    title: "Revisar".into(),
                    agent_id: "code-reviewer".into(),
                    prompt: "Revise as alterações em busca de bugs e riscos.".into(),
                    depends_on: vec!["implement".into()],
                    touches: vec![],
                },
                SubTask {
                    id: "test".into(),
                    title: "Testar".into(),
                    agent_id: "tester".into(),
                    prompt: "Execute a suíte de testes relevante e reporte resultados.".into(),
                    depends_on: vec!["implement".into()],
                    touches: vec![],
                },
                SubTask {
                    id: "docs".into(),
                    title: "Documentar".into(),
                    agent_id: "documentation".into(),
                    prompt: format!("Atualize a documentação sobre: {goal}"),
                    depends_on: vec!["review".into(), "test".into()],
                    touches: vec![],
                },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_plan_validates_and_orders() {
        let orch = Orchestrator::new(AgentRegistry::builtin(), 3);
        let plan = orch.default_feature_plan("suporte a embeddings");
        orch.validate_plan(&plan).unwrap();
        let order = orch.execution_order(&plan).unwrap();
        assert_eq!(order.first().unwrap(), "explore");
        assert_eq!(order.last().unwrap(), "docs");
    }

    #[test]
    fn file_conflict_detected() {
        let orch = Orchestrator::new(AgentRegistry::builtin(), 3);
        let plan = TaskPlan {
            goal: "x".into(),
            subtasks: vec![
                SubTask {
                    id: "a".into(),
                    title: "A".into(),
                    agent_id: "developer".into(),
                    prompt: "".into(),
                    depends_on: vec![],
                    touches: vec!["src/main.rs".into()],
                },
                SubTask {
                    id: "b".into(),
                    title: "B".into(),
                    agent_id: "developer".into(),
                    prompt: "".into(),
                    depends_on: vec![],
                    touches: vec!["src/main.rs".into()],
                },
            ],
        };
        assert!(orch.validate_plan(&plan).is_err());
    }

    #[test]
    fn cycle_detected() {
        let orch = Orchestrator::new(AgentRegistry::builtin(), 3);
        let plan = TaskPlan {
            goal: "x".into(),
            subtasks: vec![
                SubTask {
                    id: "a".into(),
                    title: "A".into(),
                    agent_id: "developer".into(),
                    prompt: "".into(),
                    depends_on: vec!["b".into()],
                    touches: vec![],
                },
                SubTask {
                    id: "b".into(),
                    title: "B".into(),
                    agent_id: "developer".into(),
                    prompt: "".into(),
                    depends_on: vec!["a".into()],
                    touches: vec![],
                },
            ],
        };
        assert!(orch.execution_order(&plan).is_err());
    }
}
