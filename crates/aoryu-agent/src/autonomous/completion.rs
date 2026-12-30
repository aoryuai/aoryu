use crate::autonomous::task::{AcceptanceCriterion, CriterionStatus, MissionTask, TaskState};

pub fn evaluate(task: &MissionTask) -> (bool, Vec<String>) {
    let mut issues = Vec::new();
    if task.mission.trim().is_empty() {
        issues.push("missão vazia".into());
    }
    if task.acceptance_criteria.is_empty() {
        issues.push("sem critérios de aceitação".into());
    }
    for c in &task.acceptance_criteria {
        match c.status {
            CriterionStatus::Passed | CriterionStatus::Skipped => {}
            CriterionStatus::ManualRequired => issues.push(format!(
                "critério requer aprovação/manual: {}",
                c.description
            )),
            CriterionStatus::Pending => {
                issues.push(format!("critério não verificado: {}", c.description))
            }
            CriterionStatus::Failed => issues.push(format!("critério falhou: {}", c.description)),
        }
    }
    if task
        .last_error
        .as_ref()
        .map(|e| !e.trim().is_empty())
        .unwrap_or(false)
    {
        issues.push(format!(
            "erro pendente: {}",
            task.last_error.clone().unwrap_or_default()
        ));
    }
    if task.last_output.contains("[limite de") && task.last_output.contains("etapas atingido") {
        issues.push("execução terminou por limite de etapas (não concluída)".into());
    }
    (issues.is_empty(), issues)
}

pub fn mark_all_passed(task: &mut MissionTask, evidence: impl Into<String>) {
    let ev = evidence.into();
    if task.acceptance_criteria.is_empty() {
        task.acceptance_criteria.push(AcceptanceCriterion {
            id: "c1".into(),
            description: "Missão executada e verificada".into(),
            status: CriterionStatus::Passed,
            evidence: ev.clone(),
        });
    }
    for c in &mut task.acceptance_criteria {
        c.status = CriterionStatus::Passed;
        if c.evidence.is_empty() {
            c.evidence = ev.clone();
        }
    }
    task.verification_summary = ev;
}

pub fn mark_failed(task: &mut MissionTask, reason: impl Into<String>) {
    let reason = reason.into();
    for c in &mut task.acceptance_criteria {
        if matches!(c.status, CriterionStatus::Pending) {
            c.status = CriterionStatus::Failed;
            c.evidence = reason.clone();
        }
    }
    task.last_error = Some(reason);
}

pub fn can_complete(task: &MissionTask) -> bool {
    evaluate(task).0 && task.state == TaskState::Verifying
}
