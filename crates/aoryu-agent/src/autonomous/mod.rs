pub mod completion;
#[cfg(test)]
mod matrix_tests;
pub mod orchestrator;
pub mod task;
pub mod task_store;
#[cfg(test)]
mod tests;

pub use orchestrator::{resume_task, run_task, RunOptions};
pub use task::{
    AcceptanceCriterion, CriterionStatus, MissionTask, Subtask, SubtaskStatus, TaskState,
};

#[cfg(test)]
pub(crate) fn test_env_lock() -> &'static std::sync::Mutex<()> {
    static L: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::sync::Mutex::new(()))
}
