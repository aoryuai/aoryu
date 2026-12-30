use crate::autonomous::task::MissionTask;
use aoryu_core::{AoryuError, Result};
use std::path::PathBuf;

pub fn tasks_dir() -> PathBuf {
    aoryu_core::global_dir().join("autonomous-tasks")
}

fn task_path(id: &str) -> Result<PathBuf> {
    if id.is_empty() || id.contains('/') || id.contains('\\') || id.contains("..") {
        return Err(AoryuError::BadRequest(format!("id de task inválido: {id}")));
    }
    Ok(tasks_dir().join(format!("{id}.json")))
}

pub fn save(task: &MissionTask) -> Result<()> {
    std::fs::create_dir_all(tasks_dir())?;
    let path = task_path(&task.id)?;
    let text = serde_json::to_string_pretty(task).map_err(AoryuError::Json)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn load(id: &str) -> Result<MissionTask> {
    let path = task_path(id)?;
    if path.exists() {
        let text = std::fs::read_to_string(&path)?;
        return serde_json::from_str(&text).map_err(AoryuError::Json);
    }
    // prefix match
    for t in list()? {
        if t.id.starts_with(id) {
            let text = std::fs::read_to_string(task_path(&t.id)?)?;
            return serde_json::from_str(&text).map_err(AoryuError::Json);
        }
    }
    Err(AoryuError::other(format!("task não encontrada: {id}")))
}

pub fn list() -> Result<Vec<MissionTask>> {
    let dir = tasks_dir();
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Ok(out);
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(&p) {
            if let Ok(task) = serde_json::from_str::<MissionTask>(&text) {
                out.push(task);
            }
        }
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(out)
}
