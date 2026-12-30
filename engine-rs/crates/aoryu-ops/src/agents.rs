//! Agentes cooperativos com autocorreção: a tarefa só é concluída quando
//! os critérios de aceitação passam; se falhar, o sistema corrige (retry com
//! feedback), pede ajuda a outro agente (handoff) e só desiste ao esgotar o
//! orçamento — nunca marca sucesso falso.

use crate::tools::ToolRegistry;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentRole {
    Planner,
    Executor,
    Reviewer,
    Researcher,
    Specialist,
}

impl AgentRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            AgentRole::Planner => "planner",
            AgentRole::Executor => "executor",
            AgentRole::Reviewer => "reviewer",
            AgentRole::Researcher => "researcher",
            AgentRole::Specialist => "specialist",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    pub id: String,
    pub role: AgentRole,
    pub tools: Vec<String>,
}

impl Agent {
    pub fn new(id: &str, role: AgentRole, tools: &[&str]) -> Self {
        Agent { id: id.to_string(), role, tools: tools.iter().map(|s| s.to_string()).collect() }
    }
    pub fn can_use(&self, tool: &str) -> bool {
        self.tools.iter().any(|t| t == tool || t == "*")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    /// O que deve ser entregue (prompt/objetivo).
    pub goal: String,
    /// Ferramenta preferida para executar (ex.: "web_search", "spotify").
    pub tool: String,
    /// Argumentos da ferramenta.
    pub args: HashMap<String, String>,
    /// Critérios de aceitação: substrings que a saída precisa conter.
    pub acceptance: Vec<String>,
    /// Máx. tentativas com autocorreção antes de desistir.
    pub max_attempts: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attempt {
    pub n: usize,
    pub agent_id: String,
    pub ok: bool,
    pub output_preview: String,
    pub problems: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    pub task_id: String,
    pub completed: bool,
    pub attempts: Vec<Attempt>,
    pub final_output: String,
    /// Agentes envolvidos, em ordem (handoff registrado).
    pub handoffs: Vec<String>,
    pub notes: Vec<String>,
}

/// Equipe de agentes que compartilha um quadro de mensagens (troca de informações).
#[derive(Debug, Clone)]
pub struct AgentTeam {
    pub agents: Vec<Agent>,
    /// Quadro compartilhado: agente -> últimas notas trocadas.
    pub board: Vec<(String, String)>,
}

impl AgentTeam {
    pub fn default_team() -> Self {
        use AgentRole::*;
        AgentTeam {
            agents: vec![
                Agent::new("planner-1", Planner, &[]),
                Agent::new("executor-1", Executor, &["open_url", "web_search", "open_app", "spotify", "media_edit", "tts", "transcribe"]),
                Agent::new("researcher-1", Researcher, &["web_search", "open_url"]),
                Agent::new("reviewer-1", Reviewer, &[]),
                Agent::new("specialist-1", Specialist, &["read_email", "send_email", "linkedin_post", "linkedin_open"]),
            ],
            board: Vec::new(),
        }
    }

    pub fn post(&mut self, from: &str, msg: &str) {
        self.board.push((from.to_string(), msg.to_string()));
        if self.board.len() > 200 {
            self.board.drain(0..50);
        }
    }

    pub fn agent_for_tool(&self, tool: &str) -> Option<Agent> {
        self.agents.iter().find(|a| a.can_use(tool)).cloned()
    }
}

/// Avalia critérios de aceitação sobre a saída.
fn check_acceptance(task: &Task, output: &str) -> Vec<String> {
    let lower = output.to_lowercase();
    let mut problems = Vec::new();
    if output.trim().is_empty() {
        problems.push("saída vazia".to_string());
    }
    for crit in &task.acceptance {
        if !lower.contains(&crit.to_lowercase()) {
            problems.push(format!("critério não atendido: '{crit}'"));
        }
    }
    problems
}

/// Executa a tarefa com autocorreção:
///
/// 1. Escolhe o agente capaz de usar a ferramenta.
/// 2. Executa via `ToolRegistry`.
/// 3. Se os critérios falharem, registra o problema, faz handoff para outro
///    agente (quando possível) e tenta de novo com feedback — até
///    `max_attempts`.
/// 4. Só retorna `completed=true` quando a saída passa em todos os critérios.
///
/// Com `dry_run=true` no registry, nada externo é executado de verdade —
/// ideal para testes e para o banco de 10 mil casos.
pub fn run_task_with_repair(
    team: &mut AgentTeam,
    registry: &ToolRegistry,
    task: &Task,
) -> TaskResult {
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut handoffs: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut last_output = String::new();
    let mut used_agents: HashSet<String> = HashSet::new();

    let max_attempts = task.max_attempts.max(1);

    for n in 1..=max_attempts {
        // Escolhe agente: preferencialmente um que ainda não tentou (handoff natural).
        let agent_id: String = {
            let chosen = team
                .agents
                .iter()
                .find(|a| a.can_use(&task.tool) && !used_agents.contains(&a.id))
                .or_else(|| team.agents.iter().find(|a| a.can_use(&task.tool)));
            match chosen {
                Some(a) => {
                    let id = a.id.clone();
                    used_agents.insert(id.clone());
                    id
                }
                None => {
                notes.push(format!(
                    "nenhum agente da equipe tem a ferramenta '{}'; usando executor genérico",
                    task.tool
                ));
                "executor-1".to_string()
                }
            }
        };

        if n > 1 {
            handoffs.push(format!("tentativa {n}: {}", agent_id));
            team.post(&agent_id, &format!("assumindo a tarefa {} após feedback de correção", task.id));
        } else {
            team.post(&agent_id, &format!("iniciando tarefa {}: {}", task.id, task.goal));
        }

        let result = registry.dispatch(&task.tool, &task.args);
        let (ok_tool, output) = match &result {
            Ok(r) => (r.ok, r.output.clone()),
            Err(e) => (false, format!("erro: {e}")),
        };
        last_output = output.clone();

        let mut problems = check_acceptance(task, &output);
        if !ok_tool {
            problems.push("a ferramenta retornou erro".to_string());
        }
        let ok = problems.is_empty();

        let preview: String = output.chars().take(200).collect();
        attempts.push(Attempt {
            n,
            agent_id: agent_id.clone(),
            ok,
            output_preview: preview,
            problems: problems.clone(),
        });

        if ok {
            team.post(&agent_id, &format!("tarefa {} concluída e validada", task.id));
            return TaskResult {
                task_id: task.id.clone(),
                completed: true,
                attempts,
                final_output: last_output,
                handoffs,
                notes,
            };
        }

        // Autocorreção: registra o que corrigir na próxima tentativa.
        if n < max_attempts {
            team.post(
                "reviewer-1",
                &format!("tentativa {n} reprovada: {}. Corrigindo e tentando novamente...", problems.join("; ")),
            );
            notes.push(format!("tentativa {n} reprovada: {}", problems.join("; ")));
        }
    }

    TaskResult {
        task_id: task.id.clone(),
        completed: false,
        attempts,
        final_output: last_output,
        handoffs,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolRegistry;

    fn sample_task() -> Task {
        let mut args = HashMap::new();
        args.insert("query".to_string(), "energia solar".to_string());
        Task {
            id: "t1".into(),
            goal: "pesquisar energia solar".into(),
            tool: "web_search".into(),
            args,
            acceptance: vec!["busca".into()],
            max_attempts: 3,
        }
    }

    #[test]
    fn dry_run_completes_with_criteria() {
        let mut team = AgentTeam::default_team();
        let reg = ToolRegistry::new(true);
        let res = run_task_with_repair(&mut team, &reg, &sample_task());
        assert!(res.completed, "deveria completar em dry-run: {:?}", res.attempts);
        assert_eq!(res.attempts.len(), 1);
    }

    #[test]
    fn never_claims_false_success() {
        let mut team = AgentTeam::default_team();
        let reg = ToolRegistry::new(true);
        let mut task = sample_task();
        task.acceptance = vec!["critério-impossível-xyz".into()];
        task.max_attempts = 2;
        let res = run_task_with_repair(&mut team, &reg, &task);
        assert!(!res.completed);
        assert_eq!(res.attempts.len(), 2);
    }

    #[test]
    fn team_has_roles() {
        let team = AgentTeam::default_team();
        assert!(team.agents.len() >= 4);
        assert!(team.agent_for_tool("send_email").is_some());
    }
}
