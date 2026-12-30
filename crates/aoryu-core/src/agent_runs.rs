//! Agent run/instance persistence (Definition vs Instance).
//!
//! Each execution gets a run_id + session_id + status + events (JSONL).

use crate::{global_dir, AoryuError, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRun {
    pub run_id: String,
    pub agent_id: String,
    pub agent_name: String,
    #[serde(default)]
    pub parent_run_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    pub task: String,
    pub mode: String,
    pub provider: String,
    pub model: String,
    pub status: AgentRunStatus,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub ended_at: Option<String>,
    #[serde(default)]
    pub steps: u32,
    #[serde(default)]
    pub tool_calls: Vec<String>,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub error: Option<String>,
}

impl AgentRun {
    pub fn new(
        agent_id: impl Into<String>,
        agent_name: impl Into<String>,
        task: impl Into<String>,
        mode: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        Self {
            run_id: uuid::Uuid::new_v4().to_string(),
            agent_id: agent_id.into(),
            agent_name: agent_name.into(),
            parent_run_id: None,
            session_id: None,
            task: task.into(),
            mode: mode.into(),
            provider: provider.into(),
            model: model.into(),
            status: AgentRunStatus::Created,
            created_at: now.clone(),
            updated_at: now,
            started_at: None,
            ended_at: None,
            steps: 0,
            tool_calls: Vec::new(),
            summary: String::new(),
            error: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunEvent {
    pub ts: String,
    pub run_id: String,
    pub kind: String,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub data: serde_json::Value,
}

pub fn runs_dir() -> PathBuf {
    global_dir().join("agent-runs")
}
fn run_path(run_id: &str) -> Result<PathBuf> {
    if run_id.is_empty() || run_id.contains('/') || run_id.contains('\\') || run_id.contains("..") {
        return Err(AoryuError::BadRequest(format!("run_id inválido: {run_id}")));
    }
    Ok(runs_dir().join(format!("{run_id}.json")))
}
fn events_path(run_id: &str) -> Result<PathBuf> {
    if run_id.is_empty() || run_id.contains('/') || run_id.contains('\\') || run_id.contains("..") {
        return Err(AoryuError::BadRequest(format!("run_id inválido: {run_id}")));
    }
    Ok(runs_dir().join(format!("{run_id}.events.jsonl")))
}

pub fn save(run: &AgentRun) -> Result<()> {
    std::fs::create_dir_all(runs_dir())?;
    let path = run_path(&run.run_id)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(
        &tmp,
        serde_json::to_string_pretty(run).map_err(AoryuError::Json)?,
    )?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn load(run_id: &str) -> Result<AgentRun> {
    let path = run_path(run_id)?;
    if path.exists() {
        let text = std::fs::read_to_string(&path)?;
        return serde_json::from_str(&text).map_err(AoryuError::Json);
    }
    // prefix match
    for r in list(200)? {
        if r.run_id.starts_with(run_id) {
            return load(&r.run_id);
        }
    }
    Err(AoryuError::Other(format!("run não encontrado: {run_id}")))
}

pub fn list(limit: usize) -> Result<Vec<AgentRun>> {
    let dir = runs_dir();
    let mut out = Vec::new();
    if !dir.exists() {
        return Ok(out);
    }
    for entry in std::fs::read_dir(&dir)?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(r) = serde_json::from_str::<AgentRun>(&text) {
                out.push(r);
            }
        }
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    out.truncate(limit);
    Ok(out)
}

pub fn append_event(
    run_id: &str,
    kind: impl Into<String>,
    message: impl Into<String>,
    data: serde_json::Value,
) -> Result<()> {
    std::fs::create_dir_all(runs_dir())?;
    let ev = AgentRunEvent {
        ts: chrono::Utc::now().to_rfc3339(),
        run_id: run_id.to_string(),
        kind: kind.into(),
        message: message.into(),
        data,
    };
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(events_path(run_id)?)?;
    writeln!(
        f,
        "{}",
        serde_json::to_string(&ev).map_err(AoryuError::Json)?
    )?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedRun {
    pub run_id: String,
    pub agent_id: String,
    pub task: String,
    pub priority: i32,
    pub enqueued_at: String,
    pub status: String, // queued|running|done|failed|cancelled
}

fn queue_path() -> PathBuf {
    runs_dir().join("queue.json")
}

pub fn enqueue(item: QueuedRun) -> Result<()> {
    std::fs::create_dir_all(runs_dir())?;
    let mut q = list_queue()?;
    q.push(item);
    q.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then(a.enqueued_at.cmp(&b.enqueued_at))
    });
    let tmp = queue_path().with_extension("json.tmp");
    std::fs::write(
        &tmp,
        serde_json::to_string_pretty(&q).map_err(AoryuError::Json)?,
    )?;
    std::fs::rename(tmp, queue_path())?;
    Ok(())
}

pub fn list_queue() -> Result<Vec<QueuedRun>> {
    let p = queue_path();
    if !p.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(p)?;
    let v: Vec<QueuedRun> = serde_json::from_str(&text).unwrap_or_default();
    Ok(v)
}

pub fn update_queue_status(run_id: &str, status: &str) -> Result<()> {
    let mut q = list_queue()?;
    for it in &mut q {
        if it.run_id == run_id {
            it.status = status.to_string();
        }
    }
    let tmp = queue_path().with_extension("json.tmp");
    std::fs::write(
        &tmp,
        serde_json::to_string_pretty(&q).map_err(AoryuError::Json)?,
    )?;
    std::fs::rename(tmp, queue_path())?;
    Ok(())
}

pub fn read_events(run_id: &str, limit: usize) -> Result<Vec<AgentRunEvent>> {
    let path = events_path(run_id)?;
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(path)?;
    let mut out: Vec<AgentRunEvent> = text
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    if out.len() > limit {
        out = out.split_off(out.len() - limit);
    }
    Ok(out)
}

pub fn request_cancel(run_id: &str) -> Result<AgentRun> {
    let mut run = load(run_id)?;
    if run.status.is_terminal() {
        return Ok(run);
    }
    run.status = AgentRunStatus::Cancelled;
    run.updated_at = chrono::Utc::now().to_rfc3339();
    run.ended_at = Some(run.updated_at.clone());
    run.error = Some("cancelado pelo usuario".into());
    save(&run)?;
    let _ = append_event(
        run_id,
        "cancelled",
        "cancel requested",
        serde_json::json!({}),
    );
    // flag file for cooperative cancellation
    let flag = runs_dir().join(format!("{}.cancel", run.run_id));
    let _ = std::fs::write(flag, "1");
    Ok(run)
}

pub fn is_cancel_requested(run_id: &str) -> bool {
    runs_dir().join(format!("{run_id}.cancel")).exists()
}

pub fn update_status(
    run_id: &str,
    status: AgentRunStatus,
    summary: Option<String>,
    error: Option<String>,
) -> Result<AgentRun> {
    let mut run = load(run_id)?;
    run.status = status;
    run.updated_at = chrono::Utc::now().to_rfc3339();
    if status == AgentRunStatus::Running && run.started_at.is_none() {
        run.started_at = Some(run.updated_at.clone());
    }
    if status.is_terminal() {
        run.ended_at = Some(run.updated_at.clone());
    }
    if let Some(s) = summary {
        run.summary = s;
    }
    if let Some(e) = error {
        run.error = Some(e);
    }
    save(&run)?;
    Ok(run)
}
