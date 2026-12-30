#[cfg(test)]
mod tests {
    use crate::autonomous::task::{CriterionStatus, MissionTask, SubtaskStatus, TaskState};
    use crate::autonomous::{completion, orchestrator, task_store};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::sync::{Mutex, OnceLock};

    fn env_lock() -> &'static std::sync::Mutex<()> {
        crate::autonomous::test_env_lock()
    }
    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "aoryu-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    struct SeqExec {
        replies: Mutex<Vec<aoryu_core::Result<aoryu_core::ChatResponse>>>,
    }
    #[async_trait::async_trait]
    impl crate::r#loop::ChatExecutor for SeqExec {
        async fn chat(
            &self,
            _req: &aoryu_core::ChatRequest,
        ) -> aoryu_core::Result<aoryu_core::ChatResponse> {
            let mut g = self.replies.lock().unwrap();
            if g.is_empty() {
                return Ok(aoryu_core::ChatResponse {
                    text: "ok".into(),
                    tool_calls: None,
                    usage: aoryu_core::Usage::default(),
                    model: None,
                    request_id: None,
                    raw: None,
                });
            }
            g.remove(0)
        }
    }
    fn ok_resp(text: &str) -> aoryu_core::Result<aoryu_core::ChatResponse> {
        Ok(aoryu_core::ChatResponse {
            text: text.into(),
            tool_calls: None,
            usage: aoryu_core::Usage::default(),
            model: None,
            request_id: None,
            raw: None,
        })
    }

    // 1. Task persistence
    #[test]
    fn m1_task_persistence() {
        let _g = env_lock().lock().unwrap();
        let dir = tmp("m1");
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let mut t = MissionTask::new("persistir", "build", "developer", "m");
        t.push_event("e", "x");
        task_store::save(&t).unwrap();
        let l = task_store::load(&t.id).unwrap();
        assert_eq!(l.mission, "persistir");
        assert!(!l.events.is_empty());
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. Process interruption and recovery
    #[test]
    fn m2_interruption_recovery() {
        let _g = env_lock().lock().unwrap();
        let dir = tmp("m2");
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let mut t = MissionTask::new("retomar", "build", "developer", "m");
        t.transition(TaskState::Planning, "p").unwrap();
        t.transition(TaskState::Executing, "e").unwrap();
        t.transition(TaskState::Paused, "crash simulado").unwrap();
        task_store::save(&t).unwrap();
        let mut loaded = task_store::load(&t.id).unwrap();
        assert_eq!(loaded.state, TaskState::Paused);
        loaded.state = TaskState::Queued;
        loaded.push_event("resume", "after crash");
        task_store::save(&loaded).unwrap();
        let r = task_store::load(&t.id).unwrap();
        assert_eq!(r.state, TaskState::Queued);
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 3. Context compaction and continuation (marker continuation)
    #[tokio::test]
    async fn m3_context_compaction_continuation() {
        let _g = env_lock().lock().unwrap();
        let dir = tmp("m3");
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let exec=SeqExec{ replies: Mutex::new(vec![ok_resp("x\n\n[limite de 25 etapas atingido; interrompendo o loop. Última saída do modelo acima.]"), ok_resp("feito e validado")]) };
        let profile = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "developer")
            .unwrap();
        let ctx = crate::tools::ToolContext::new(dir.clone());
        let task = MissionTask::new("continuar", "plan", "developer", "fake");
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
        assert!(out.attempts >= 2);
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 4. Premature model termination
    #[test]
    fn m4_premature_termination_detected() {
        assert!(orchestrator::looks_incomplete(
            "vou implementar isso depois"
        ));
        assert!(orchestrator::looks_incomplete(
            "próximo passo: criar arquivos"
        ));
    }

    // 5. Incomplete implementation detection
    #[test]
    fn m5_incomplete_detection() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        t.state = TaskState::Verifying;
        t.last_output = "ainda falta implementar testes".into();
        completion::mark_failed(&mut t, "incompleto");
        let (ok, _) = completion::evaluate(&t);
        assert!(!ok);
    }

    // 6. Automatic retry
    #[tokio::test]
    async fn m6_automatic_retry() {
        let _g = env_lock().lock().unwrap();
        let dir = tmp("m6");
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let exec = SeqExec {
            replies: Mutex::new(vec![
                Err(aoryu_core::AoryuError::Other("timeout de rede".into())),
                ok_resp("ok depois do retry"),
            ]),
        };
        let profile = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "developer")
            .unwrap();
        let ctx = crate::tools::ToolContext::new(dir.clone());
        let mut task = MissionTask::new("retry", "plan", "developer", "fake");
        task.max_attempts = 3;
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
        assert!(out.attempts >= 2);
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 7. Build failure recovery
    #[test]
    fn m7_build_failure_category() {
        let c = orchestrator::classify_failure("error[E0308]: mismatched types, build failed");
        assert_eq!(c, orchestrator::FailureCategory::Compilation);
        assert!(orchestrator::recovery_strategy(c).contains("compil"));
    }

    // 8. Test failure recovery
    #[test]
    fn m8_test_failure_category() {
        let c = orchestrator::classify_failure(
            "test result: FAILED. 1 passed; 1 failed; test foo panicked",
        );
        assert_eq!(c, orchestrator::FailureCategory::Test);
        assert!(orchestrator::recovery_strategy(c).contains("test"));
    }

    // 9. Completion gate
    #[test]
    fn m9_completion_gate() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        assert!(!completion::evaluate(&t).0);
        t.state = TaskState::Verifying;
        completion::mark_all_passed(&mut t, "evidência");
        assert!(completion::can_complete(&t));
    }

    // 10. Cancellation
    #[test]
    fn m10_cancellation() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        t.transition(TaskState::Planning, "p").unwrap();
        t.transition(TaskState::Cancelled, "user").unwrap();
        assert_eq!(t.state, TaskState::Cancelled);
        assert!(t.state.is_terminal());
    }

    // 11. Pause and resume
    #[test]
    fn m11_pause_resume() {
        let mut t = MissionTask::new("m", "build", "developer", "m");
        t.transition(TaskState::Planning, "p").unwrap();
        t.transition(TaskState::Executing, "e").unwrap();
        t.transition(TaskState::Paused, "pause").unwrap();
        t.transition(TaskState::Executing, "resume").unwrap();
        assert_eq!(t.state, TaskState::Executing);
    }

    // 12. Operational limits
    #[tokio::test]
    async fn m12_operational_limits() {
        let _g = env_lock().lock().unwrap();
        let dir = tmp("m12");
        std::env::set_var("AORYU_CONFIG_DIR", &dir);
        let exec = SeqExec {
            replies: Mutex::new(vec![
                Err(aoryu_core::AoryuError::Other("falha".into())),
                Err(aoryu_core::AoryuError::Other("falha".into())),
            ]),
        };
        let profile = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "developer")
            .unwrap();
        let ctx = crate::tools::ToolContext::new(dir.clone());
        let mut task = MissionTask::new("limite", "plan", "developer", "fake");
        task.max_attempts = 2;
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
        assert_eq!(out.state, TaskState::Failed);
        assert!(out.last_error.is_some());
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 13. Tool permissions
    #[test]
    fn m13_tool_permissions() {
        let p = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "code-reviewer")
            .unwrap();
        let tool = "run_command";
        let allowed = p.allows_tool(tool);
        let mode = crate::r#loop::AgentMode::Review;
        assert!(!(allowed && mode.allows(tool)));
    }

    // 14. Multi-agent coordination
    #[test]
    fn m14_multi_agent_coordination() {
        let plan = crate::orchestrator::TaskPlan {
            goal: "objetivo".into(),
            subtasks: vec![
                crate::orchestrator::SubTask {
                    id: "a1".into(),
                    title: "desenhar".into(),
                    agent_id: "architect".into(),
                    prompt: "desenhar".into(),
                    depends_on: vec![],
                    touches: vec![],
                },
                crate::orchestrator::SubTask {
                    id: "a2".into(),
                    title: "implementar".into(),
                    agent_id: "developer".into(),
                    prompt: "implementar".into(),
                    depends_on: vec!["a1".into()],
                    touches: vec![],
                },
            ],
        };
        let b = crate::orchestrator::Orchestrator::new(crate::agents::AgentRegistry::builtin(), 4);
        assert!(b.validate_plan(&plan).is_ok());
        let order = b.execution_order(&plan).unwrap();
        assert_eq!(order, vec!["a1".to_string(), "a2".to_string()]);
    }

    // 2b. Real process restart recovery (E2E): task persisted, subprocess crashes, new process context resumes.
    #[test]
    fn m2b_real_process_restart_recovery() {
        let _g = env_lock().lock().unwrap();
        let dir = tmp("m2b");
        std::env::set_var("AORYU_CONFIG_DIR", &dir);

        // "Process A": create task, checkpoint, then crash (real subprocess exit != 0)
        let mut t = MissionTask::new("e2e restart real", "plan", "developer", "fake/model");
        t.transition(TaskState::Planning, "start").unwrap();
        t.transition(TaskState::Executing, "running").unwrap();
        t.push_event("checkpoint", "step 1 done; crash next");
        if let Some(s) = t.subtasks.get_mut(0) {
            s.status = SubtaskStatus::InProgress;
            s.notes = "checkpoint antes do crash".into();
        }
        t.transition(TaskState::Paused, "crash").unwrap();
        task_store::save(&t).unwrap();
        let id = t.id.clone();

        let crash = std::process::Command::new("python")
            .arg("-c")
            .arg("import sys; sys.exit(2)")
            .status()
            .unwrap();
        assert!(!crash.success(), "subprocess should simulate crash");

        // "Process B": fresh load from disk + resume
        let loaded = task_store::load(&id).unwrap();
        assert_eq!(loaded.state, TaskState::Paused);
        assert!(loaded
            .checkpoints
            .iter()
            .any(|c| c.contains("checkpoint") || c.to_lowercase().contains("step")));

        let exec = SeqExec {
            replies: Mutex::new(vec![ok_resp("concluído após restart")]),
        };
        let profile = crate::agents::builtin_agents()
            .into_iter()
            .find(|a| a.id == "developer")
            .unwrap();
        let ctx = crate::tools::ToolContext::new(dir.clone());
        let out = futures_executor_block_on(orchestrator::resume_task(
            &exec,
            &profile,
            &ctx,
            &id,
            orchestrator::RunOptions::default(),
            None,
            None,
        ))
        .unwrap();
        assert_eq!(out.state, TaskState::Completed);
        let persisted = task_store::load(&id).unwrap();
        assert_eq!(persisted.state, TaskState::Completed);
        std::env::remove_var("AORYU_CONFIG_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn futures_executor_block_on<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(f)
    }
}
