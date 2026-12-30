use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Queued,
    Planning,
    Executing,
    Verifying,
    Recovering,
    Paused,
    Blocked,
    Completed,
    Failed,
    Cancelled,
}

impl TaskState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Planning => "planning",
            Self::Executing => "executing",
            Self::Verifying => "verifying",
            Self::Recovering => "recovering",
            Self::Paused => "paused",
            Self::Blocked => "blocked",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CriterionStatus {
    Pending,
    Passed,
    Failed,
    Skipped,
    ManualRequired,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcceptanceCriterion {
    pub id: String,
    pub description: String,
    pub status: CriterionStatus,
    #[serde(default)]
    pub evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SubtaskStatus {
    Pending,
    InProgress,
    Done,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Subtask {
    pub id: String,
    pub title: String,
    pub status: SubtaskStatus,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvent {
    pub ts: String,
    pub kind: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionTask {
    pub id: String,
    pub mission: String,
    pub state: TaskState,
    pub mode: String,
    pub agent_id: String,
    pub model_id: String,
    #[serde(default)]
    pub acceptance_criteria: Vec<AcceptanceCriterion>,
    #[serde(default)]
    pub subtasks: Vec<Subtask>,
    #[serde(default)]
    pub history_refs: Vec<String>,
    #[serde(default)]
    pub tool_log: Vec<String>,
    #[serde(default)]
    pub checkpoints: Vec<String>,
    #[serde(default)]
    pub events: Vec<TaskEvent>,
    pub attempts: u32,
    pub max_attempts: u32,
    pub max_steps: u32,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub last_output: String,
    #[serde(default)]
    pub verification_summary: String,
    pub created_at: String,
    pub updated_at: String,
}

impl MissionTask {
    pub fn new(
        mission: impl Into<String>,
        mode: impl Into<String>,
        agent_id: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        let mission = mission.into();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            mission: mission.clone(),
            state: TaskState::Queued,
            mode: mode.into(),
            agent_id: agent_id.into(),
            model_id: model_id.into(),
            acceptance_criteria: vec![AcceptanceCriterion {
                id: "c1".into(),
                description: "Missão executada e verificada".into(),
                status: CriterionStatus::Pending,
                evidence: String::new(),
            }],
            subtasks: vec![Subtask {
                id: "s1".into(),
                title: mission.chars().take(120).collect(),
                status: SubtaskStatus::Pending,
                notes: String::new(),
            }],
            history_refs: vec![],
            tool_log: vec![],
            checkpoints: vec![],
            events: vec![],
            attempts: 0,
            max_attempts: 5,
            max_steps: 25,
            last_error: None,
            last_output: String::new(),
            verification_summary: String::new(),
            created_at: now.clone(),
            updated_at: now,
        }
    }

    pub fn touch(&mut self) {
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    pub fn push_event(&mut self, kind: impl Into<String>, message: impl Into<String>) {
        let ev = TaskEvent {
            ts: chrono::Utc::now().to_rfc3339(),
            kind: kind.into(),
            message: message.into(),
        };
        self.events.push(ev.clone());
        // keep bounded
        if self.events.len() > 500 {
            let drop = self.events.len() - 500;
            self.events.drain(0..drop);
        }
        self.checkpoints.push(format!("{}:{}", ev.ts, ev.kind));
        if self.checkpoints.len() > 200 {
            let drop = self.checkpoints.len() - 200;
            self.checkpoints.drain(0..drop);
        }
        self.touch();
    }

    pub fn transition(&mut self, next: TaskState, reason: impl Into<String>) -> Result<(), String> {
        let ok = matches!(
            (self.state, next),
            (TaskState::Queued, TaskState::Planning)
                | (TaskState::Queued, TaskState::Cancelled)
                | (TaskState::Planning, TaskState::Executing)
                | (TaskState::Planning, TaskState::Failed)
                | (TaskState::Planning, TaskState::Blocked)
                | (TaskState::Planning, TaskState::Cancelled)
                | (TaskState::Executing, TaskState::Verifying)
                | (TaskState::Executing, TaskState::Recovering)
                | (TaskState::Executing, TaskState::Paused)
                | (TaskState::Executing, TaskState::Blocked)
                | (TaskState::Executing, TaskState::Failed)
                | (TaskState::Executing, TaskState::Cancelled)
                | (TaskState::Verifying, TaskState::Completed)
                | (TaskState::Verifying, TaskState::Recovering)
                | (TaskState::Verifying, TaskState::Executing)
                | (TaskState::Verifying, TaskState::Failed)
                | (TaskState::Recovering, TaskState::Executing)
                | (TaskState::Recovering, TaskState::Verifying)
                | (TaskState::Recovering, TaskState::Blocked)
                | (TaskState::Recovering, TaskState::Failed)
                | (TaskState::Paused, TaskState::Executing)
                | (TaskState::Paused, TaskState::Queued)
                | (TaskState::Paused, TaskState::Cancelled)
                | (TaskState::Blocked, TaskState::Queued)
                | (TaskState::Blocked, TaskState::Planning)
                | (TaskState::Blocked, TaskState::Cancelled)
                | (TaskState::Failed, TaskState::Queued)
        );
        if !ok {
            return Err(format!(
                "invalid transition {} -> {}",
                self.state.as_str(),
                next.as_str()
            ));
        }
        let reason = reason.into();
        self.state = next;
        self.push_event("state", format!("{} ({})", next.as_str(), reason));
        Ok(())
    }
}
