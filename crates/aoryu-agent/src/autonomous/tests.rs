#[cfg(test)]
mod tests {
    use crate::autonomous::task::{MissionTask, TaskState, CriterionStatus};
    use crate::autonomous::{task_store, completion, orchestrator};
    use std::sync::{Mutex, OnceLock};

    fn env_lock() -> &'static Mutex<()> { static L: OnceLock<Mutex<()>> = OnceLock::new(); L.get_or_init(|| Mutex::new(())) }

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
}
