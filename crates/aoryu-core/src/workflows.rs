use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{AoryuError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workflow {
    pub name: String,
    pub steps: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

fn workflows_path() -> PathBuf {
    crate::data_dir().join("workflows.json")
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn normalize_name(name: &str) -> Result<String> {
    let name = name.trim().to_lowercase().replace(' ', "-");
    let ok = !name.is_empty()
        && name.len() <= 48
        && name
            .chars()
            .next()
            .map(|c| c.is_ascii_alphabetic())
            .unwrap_or(false)
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !ok {
        return Err(AoryuError::Config(
            "Use um nome curto (letras/numeros/hifen), ex.: resumo-readme".into(),
        ));
    }
    Ok(name)
}

pub fn load_all() -> Result<Vec<Workflow>> {
    let path = workflows_path();
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(&path)?;
    let mut items: Vec<Workflow> = serde_json::from_str(&text)
        .map_err(|e| AoryuError::Config(format!("workflows.json invalido: {e}")))?;
    items.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(items)
}

fn save_all(items: &[Workflow]) -> Result<()> {
    let path = workflows_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(items)
        .map_err(|e| AoryuError::Other(format!("serializar workflows: {e}")))?;
    std::fs::write(path, text)?;
    Ok(())
}

pub fn list() -> Result<Vec<Workflow>> {
    load_all()
}

pub fn get(name: &str) -> Result<Option<Workflow>> {
    let name = normalize_name(name)?;
    Ok(load_all()?.into_iter().find(|w| w.name == name))
}

pub fn save(name: &str, steps: Vec<String>, description: Option<String>) -> Result<Workflow> {
    let name = normalize_name(name)?;
    let steps: Vec<String> = steps
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if steps.is_empty() || steps.len() > 16 {
        return Err(AoryuError::Config("Informe de 1 a 16 passos.".into()));
    }
    let mut items = load_all()?;
    let ts = now();
    let wf = if let Some(existing) = items.iter_mut().find(|w| w.name == name) {
        existing.steps = steps;
        if let Some(d) = description {
            existing.description = d;
        }
        existing.updated_at = ts;
        existing.clone()
    } else {
        let wf = Workflow {
            name: name.clone(),
            steps,
            description: description.unwrap_or_default(),
            created_at: ts.clone(),
            updated_at: ts,
        };
        items.push(wf.clone());
        wf
    };
    save_all(&items)?;
    Ok(wf)
}

pub fn delete(name: &str) -> Result<()> {
    let name = normalize_name(name)?;
    let mut items = load_all()?;
    let before = items.len();
    // Backup before delete for undo.
    let _ = save_all_backup(&items);
    items.retain(|w| w.name != name);
    if items.len() == before {
        return Err(AoryuError::Other(format!(
            "Workflow nao encontrado: {name}"
        )));
    }
    save_all(&items)
}

fn backup_path() -> PathBuf {
    crate::data_dir().join("workflows.bak.json")
}

fn save_all_backup(items: &[Workflow]) -> Result<()> {
    let path = backup_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(items)
        .map_err(|e| AoryuError::Other(format!("serializar backup workflows: {e}")))?;
    std::fs::write(path, text)?;
    Ok(())
}

pub fn undo_delete() -> Result<usize> {
    let path = backup_path();
    if !path.exists() {
        return Err(AoryuError::Other(
            "Nenhum backup de workflows para desfazer.".into(),
        ));
    }
    let text = std::fs::read_to_string(&path)?;
    let items: Vec<Workflow> = serde_json::from_str(&text)
        .map_err(|e| AoryuError::Config(format!("workflows.bak.json invalido: {e}")))?;
    let n = items.len();
    save_all(&items)?;
    let _ = std::fs::remove_file(&path);
    Ok(n)
}

pub fn render_steps(steps: &[String], input: Option<&str>) -> Vec<String> {
    steps
        .iter()
        .map(|s| {
            let mut out = s.clone();
            if let Some(inp) = input {
                out = out.replace("{{input}}", inp).replace("{{query}}", inp);
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_name_ok() {
        assert_eq!(normalize_name("Meu Fluxo").unwrap(), "meu-fluxo");
    }

    #[test]
    fn render_replaces_input() {
        let steps = vec!["resuma {{input}}".to_string(), "liste riscos".to_string()];
        let out = render_steps(&steps, Some("README.md"));
        assert_eq!(out[0], "resuma README.md");
    }
}
