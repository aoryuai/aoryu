#[cfg(test)]
mod tests {
    use crate::autonomous::task::{CriterionStatus, MissionTask, TaskState};
    use crate::autonomous::{completion, orchestrator, task_store};
    use std::sync::{Mutex, OnceLock};

    pub(crate) fn env_lock() -> &'static std::sync::Mutex<()> {
        crate::autonomous::test_env_lock()
    }

    #[test]
    fn task_persists_and_loads() {
        let _g = env_lock().lock().unwrap();
        let dir = std::env::temp_dir().join(format!("aoryu-task-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let mut t = MissionTask::new("missão teste", "build", "developer", "fake/model");
        t.push_event("test", "ok");
        task_store::save(&t).unwrap();
        let loaded = task_store::load(&t.id).unwrap();
        assert_eq!(loaded.mission, "missão teste");
        assert_eq!(loaded.state, TaskState::Queued);
        let list = task_store::list().unwrap();
        assert!(list.iter().any(|x| x.id == t.id));
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn transition_validation() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        assert!(t.transition(TaskState::Planning, "go").is_ok());
        assert!(t.transition(TaskState::Completed, "bad").is_err());
    }

    #[test]
    fn completion_gate_blocks_pending() {
        let t = MissionTask::new("m", "build", "developer", "m");
        let (ok, issues) = completion::evaluate(&t);
        assert!(!ok);
        assert!(!issues.is_empty());
    }

    #[test]
    fn completion_gate_passes_when_verified() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        t.state = TaskState::Verifying;
        completion::mark_all_passed(&mut t, "evidência");
        let (ok, issues) = completion::evaluate(&t);
        assert!(ok, "{issues:?}");
        assert!(completion::can_complete(&t));
    }

    #[test]
    fn limit_marker_is_incomplete() {
        assert!(orchestrator::is_limit_reached("x\n\n[limite de 25 etapas atingido; interrompendo o loop. �ltima sa�da do modelo acima.]"));
        assert!(orchestrator::looks_incomplete("vou implementar depois"));
    }

    struct FakeExec {
        replies: std::sync::Mutex<Vec<String>>,
    }
    #[async_trait::async_trait]
    impl crate::r#loop::ChatExecutor for FakeExec {
        async fn chat(
            &self,
            _req: &aoryu_core::ChatRequest,
        ) -> aoryu_core::Result<aoryu_core::ChatResponse> {
            let mut g = self.replies.lock().unwrap();
            let text = if g.is_empty() {
                "feito".into()
            } else {
                g.remove(0)
            };
            Ok(aoryu_core::ChatResponse {
                text,
                tool_calls: None,
                usage: aoryu_core::Usage::default(),
                model: None,
                request_id: None,
                raw: None,
            })
        }
    }

    #[tokio::test]
    async fn orchestrator_marks_completed_on_plain_completion() {
        let _g = env_lock().lock().unwrap();
        let dir = std::env::temp_dir().join(format!("aoryu-task-orch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let exec = FakeExec {
            replies: std::sync::Mutex::new(vec!["implementado e validado".into()]),
        };
        let profile = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "developer")
            .unwrap();
        let ctx = crate::tools::ToolContext::new(dir.clone());
        let task = MissionTask::new("missão teste", "plan", "developer", "fake/model");
        let out = orchestrator::run_task(
            &exec,
            &profile,
            &ctx,
            task,
            orchestrator::RunOptions::default(),
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.state, TaskState::Completed);
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_and_pause_transitions() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        t.transition(TaskState::Planning, "p").unwrap();
        t.transition(TaskState::Executing, "e").unwrap();
        t.transition(TaskState::Paused, "pause").unwrap();
        assert_eq!(t.state, TaskState::Paused);
        t.transition(TaskState::Executing, "resume").unwrap();
        t.transition(TaskState::Cancelled, "cancel").unwrap();
        assert!(t.state.is_terminal());
    }

    #[test]
    fn completion_gate_blocks_limit_marker() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        completion::mark_all_passed(&mut t, "ok");
        t.last_output = "[limite de 25 etapas atingido; interrompendo o loop.]".into();
        let (ok, issues) = completion::evaluate(&t);
        assert!(!ok);
        assert!(issues.iter().any(|i| i.contains("limite")));
    }

    #[test]
    fn failed_can_be_requeued() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        t.transition(TaskState::Planning, "p").unwrap();
        t.transition(TaskState::Executing, "e").unwrap();
        t.transition(TaskState::Failed, "err").unwrap();
        assert!(t.transition(TaskState::Queued, "retry").is_ok());
    }
}
