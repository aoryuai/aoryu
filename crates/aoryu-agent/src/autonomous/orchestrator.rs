use crate::autonomous::{completion, task_store};
use crate::autonomous::task::{MissionTask, SubtaskStatus, TaskState};
use crate::agents::AgentProfile;
use crate::r#loop::{run_agent_loop, AgentMode, ChatExecutor};
use crate::tools::ToolContext;
use aoryu_core::{AoryuError, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct RunOptions {
    pub max_continuations: u32,
}

impl Default for RunOptions {
    fn default() -> Self { Self { max_continuations: 4 } }
}

pub fn is_limit_reached(text: &str) -> bool {
    text.contains("etapas atingido; interrompendo o loop")
}

pub fn looks_incomplete(text: &str) -> bool {
    let t = text.to_lowercase();
    is_limit_reached(text)
        || t.contains("ainda falta")
        || t.contains("próximo passo")
        || t.contains("proximo passo")
        || t.contains("preciso implementar")
        || t.contains("vou implementar")
        || t.contains("falta implementar")
        || t.contains("não implementei")
        || t.contains("nao implementei")
}

fn continuation_prompt(task: &MissionTask) -> String {
    let done: Vec<String> = task.subtasks.iter().filter(|s| s.status==SubtaskStatus::Done).map(|s| format!("- {}", s.title)).collect();
    let pending: Vec<String> = task.subtasks.iter().filter(|s| s.status!=SubtaskStatus::Done).map(|s| format!("- {}", s.title)).collect();
    format!(
        "CONTINUAÇÃO AUTOMÁTICA (não repita o plano, execute).\nMissão original: {}\nEstado atual: {}\nSubtarefas concluídas:\n{}\nSubtarefas pendentes:\n{}\nÚltima saída:\n{}\n\nContinue de onde parou. Use ferramentas. Só pare quando a missão estiver realmente concluída e validada.",
        task.mission,
        task.state.as_str(),
        if done.is_empty() { "- (nenhuma)".into() } else { done.join("\n") },
        if pending.is_empty() { "- (verificar conclusão)".into() } else { pending.join("\n") },
        task.last_output.chars().take(4000).collect::<String>()
    )
}

pub async fn run_task(
    executor: &dyn ChatExecutor,
    profile: &AgentProfile,
    ctx: &ToolContext,
    mut task: MissionTask,
    opts: RunOptions,
    on_event: Option<&(dyn Fn(&str) + Send + Sync)>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<MissionTask> {
    task.attempts += 1;
    task.transition(TaskState::Planning, "início").map_err(AoryuError::BadRequest)?;
    task_store::save(&task)?;
    task.transition(TaskState::Executing, "plano mínimo pronto").map_err(AoryuError::BadRequest)?;
    if let Some(s) = task.subtasks.get_mut(0) { s.status = SubtaskStatus::InProgress; }
    task_store::save(&task)?;

    let mode = AgentMode::from_str(&task.mode).unwrap_or(AgentMode::Build);
    let mut continuations = 0u32;
    loop {
        if cancel.as_ref().map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
            task.transition(TaskState::Paused, "cancelado pelo usuário").ok();
            task_store::save(&task)?;
            return Err(AoryuError::Cancelled);
        }

        let prompt = if continuations == 0 { task.mission.clone() } else { continuation_prompt(&task) };
        let res = run_agent_loop(
            executor,
            profile,
            &task.model_id,
            ctx,
            mode,
            prompt,
            None,
            vec![],
            on_event,
            cancel.clone(),
        ).await;

        match res {
            Ok(run) => {
                task.last_output = run.final_text.clone();
                for t in &run.tool_calls_made { task.tool_log.push(t.clone()); }
                task.push_event("run", format!("step={} tools={}", run.steps, run.tool_calls_made.len()));
                task_store::save(&task)?;

                let incomplete = looks_incomplete(&run.final_text) || run.tool_calls_made.is_empty() && run.final_text.trim().is_empty();
                if incomplete && continuations < opts.max_continuations {
                    continuations += 1;
                    task.attempts += 1;
                    task.push_event("continue", format!("continuação automática {}/{}", continuations, opts.max_continuations));
                    task_store::save(&task)?;
                    continue;
                }

                task.transition(TaskState::Verifying, "verificação").map_err(AoryuError::BadRequest)?;
                let evidence = format!("steps={} tools={} final_len={}", run.steps, run.tool_calls_made.len(), run.final_text.len());
                if is_limit_reached(&run.final_text) {
                    completion::mark_failed(&mut task, "limite de etapas atingido");
                    task.transition(TaskState::Recovering, "limite atingido").map_err(AoryuError::BadRequest)?;
                    task_store::save(&task)?;
                    if continuations < opts.max_continuations {
                        continuations += 1;
                        task.transition(TaskState::Executing, "retry após limite").map_err(AoryuError::BadRequest)?;
                        task_store::save(&task)?;
                        continue;
                    }
                    task.transition(TaskState::Failed, "limite e tentativas esgotados").ok();
                    task_store::save(&task)?;
                    return Ok(task);
                }

                // basic verification: completed run with non-empty output and no explicit incomplete marker
                if looks_incomplete(&run.final_text) {
                    completion::mark_failed(&mut task, "saída ainda indica trabalho pendente");
                    task.transition(TaskState::Paused, "pendente verificação/manual").ok();
                    task_store::save(&task)?;
                    return Ok(task);
                }

                completion::mark_all_passed(&mut task, evidence);
                if let Some(s) = task.subtasks.get_mut(0) { s.status = SubtaskStatus::Done; }
                if completion::can_complete(&task) {
                    task.transition(TaskState::Completed, "critérios verificados").map_err(AoryuError::BadRequest)?;
                } else {
                    task.transition(TaskState::Paused, "verificação incompleta").ok();
                }
                task_store::save(&task)?;
                return Ok(task);
            }
            Err(e) => {
                let msg = e.to_string();
                task.last_error = Some(msg.clone());
                task.push_event("error", msg.clone());
                if matches!(e, AoryuError::Cancelled) {
                    task.transition(TaskState::Paused, "cancelled").ok();
                    task_store::save(&task)?;
                    return Ok(task);
                }
                if task.attempts < task.max_attempts {
                    task.attempts += 1;
                    task.transition(TaskState::Recovering, "erro; retry").ok();
                    task.transition(TaskState::Executing, "retry").ok();
                    task_store::save(&task)?;
                    continue;
                }
                task.transition(TaskState::Failed, "erro sem recuperação").ok();
                task_store::save(&task)?;
                return Ok(task);
            }
        }
    }
}

pub async fn resume_task(
    executor: &dyn ChatExecutor,
    profile: &AgentProfile,
    ctx: &ToolContext,
    task_id: &str,
    opts: RunOptions,
    on_event: Option<&(dyn Fn(&str) + Send + Sync)>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<MissionTask> {
    let mut task = task_store::load(task_id)?;
    if task.state.is_terminal() { return Ok(task); }
    if !matches!(task.state, TaskState::Queued | TaskState::Paused | TaskState::Blocked | TaskState::Failed | TaskState::Recovering) {
        // normalize
        task.state = TaskState::Queued;
    } else {
        task.state = TaskState::Queued;
    }
    task.push_event("resume", "retomada solicitada");
    task_store::save(&task)?;
    run_task(executor, profile, ctx, task, opts, on_event, cancel).await
}
