pub mod task;
pub mod task_store;
pub mod completion;
pub mod orchestrator;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod matrix_tests;

pub use task::{MissionTask, TaskState, Subtask, SubtaskStatus, AcceptanceCriterion, CriterionStatus};
pub use orchestrator::{run_task, resume_task, RunOptions};

#[cfg(test)]
pub(crate) fn test_env_lock() -> &'static std::sync::Mutex<()> {
    static L: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::sync::Mutex::new(()))
}

