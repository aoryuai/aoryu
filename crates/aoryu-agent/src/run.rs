use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRunStatus {
    Created,
    Queued,
    Running,
    WaitingTool,
    Completed,
    Failed,
    Cancelled,
}

impl AgentRunStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::WaitingTool => "waiting_tool",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunRecord {
    pub run_id: String,
    pub agent_id: String,
    pub task: String,
    pub status: AgentRunStatus,
    pub started_at: String,
    pub finished_at: Option<String>,
    pub steps: u32,
    pub tool_calls: Vec<String>,
    pub summary: String,
    pub error: Option<String>,
}

impl AgentRunRecord {
    pub fn new(agent_id: &str, task: &str) -> Self {
        Self {
            run_id: uuid::Uuid::new_v4().to_string(),
            agent_id: agent_id.to_string(),
            task: task.to_string(),
            status: AgentRunStatus::Created,
            started_at: Utc::now().to_rfc3339(),
            finished_at: None,
            steps: 0,
            tool_calls: Vec::new(),
            summary: String::new(),
            error: None,
        }
    }

    pub fn mark_running(&mut self) {
        self.status = AgentRunStatus::Running;
    }
    pub fn mark_completed(&mut self, summary: String, steps: u32, tool_calls: Vec<String>) {
        self.status = AgentRunStatus::Completed;
        self.finished_at = Some(Utc::now().to_rfc3339());
        self.summary = summary;
        self.steps = steps;
        self.tool_calls = tool_calls;
    }
    pub fn mark_failed(&mut self, err: String) {
        self.status = AgentRunStatus::Failed;
        self.finished_at = Some(Utc::now().to_rfc3339());
        self.error = Some(err);
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunRegistry {
    inner: Arc<Mutex<VecDeque<AgentRunRecord>>>,
}

impl RunRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&self, rec: AgentRunRecord) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.push_front(rec);
        while g.len() > 200 {
            g.pop_back();
        }
    }
    pub fn update(&self, run_id: &str, f: impl FnOnce(&mut AgentRunRecord)) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = g.iter_mut().find(|r| r.run_id == run_id) {
            f(r);
        }
    }
    pub fn list(&self) -> Vec<AgentRunRecord> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.iter().cloned().collect()
    }
}
