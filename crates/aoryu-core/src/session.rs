//! Session Manager + memória mínima de conversa (§18 do prompt mestre).
//!
//! Sessões persistem em `data_dir()/sessions/<id>.json` como JSON legível.
//! Nenhum segredo entra aqui: apenas mensagens, provedor/modelo e timestamps.
//! A compactação (`compact`) preserva system + início + cauda recente e
//! substitui o miolo por um marcador honesto — nunca resume inventando conteúdo.

use crate::types::{ChatMessage, Role};
use crate::{data_dir, AoryuError, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    #[serde(default)]
    pub title: String,
    pub provider_id: String,
    pub model_id: String,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

impl Session {
    pub fn new(
        title: impl Into<String>,
        provider_id: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            title: title.into(),
            provider_id: provider_id.into(),
            model_id: model_id.into(),
            messages: Vec::new(),
            created_at: now.clone(),
            updated_at: now,
        }
    }

    pub fn push(&mut self, msg: ChatMessage) {
        self.messages.push(msg);
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    /// Total aproximado de caracteres de todas as mensagens (estimativa barata
    /// para decidir compactação; não é contagem de tokens do provedor).
    pub fn approx_chars(&self) -> usize {
        self.messages.iter().map(|m| m.content.len()).sum()
    }
}

pub fn sessions_dir() -> PathBuf {
    // preferencial: ~/.config/aoryu/sessions
    let preferred = crate::global_dir().join("sessions");
    if preferred.exists() {
        return preferred;
    }
    let legacy = data_dir().join("sessions");
    if legacy.exists() {
        return legacy;
    }
    preferred
}

pub fn session_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![
        crate::global_dir().join("sessions"),
        data_dir().join("sessions"),
    ];
    // legado extra
    for d in crate::legacy_data_dirs() {
        dirs.push(d.join("sessions"));
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

fn session_path(id: &str) -> Result<PathBuf> {
    // IDs são UUIDs gerados aqui ou título slug informado pelo usuário:
    // bloqueamos separadores de caminho para nunca sair de sessions/.
    if id.is_empty() || id.contains('/') || id.contains('\\') || id.contains("..") {
        return Err(AoryuError::BadRequest(format!(
            "id de sessão inválido: {id}"
        )));
    }
    Ok(sessions_dir().join(format!("{id}.json")))
}

pub fn save(session: &Session) -> Result<()> {
    std::fs::create_dir_all(sessions_dir())?;
    let path = session_path(&session.id)?;
    let text = serde_json::to_string_pretty(session).map_err(AoryuError::Json)?;
    // Escrita atômica simples: tmp + rename (não corrompe em crash no meio).
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn load(id: &str) -> Result<Session> {
    let path = session_path(id)?;
    // Aceita também título como identificador via listagem (primeiro match).
    if path.exists() {
        let text = std::fs::read_to_string(&path)?;
        return serde_json::from_str(&text).map_err(AoryuError::Json);
    }
    for s in list()? {
        if s.title == id || s.id.starts_with(id) {
            let text = std::fs::read_to_string(session_path(&s.id)?)?;
            return serde_json::from_str(&text).map_err(AoryuError::Json);
        }
    }
    Err(AoryuError::Other(format!("sessão não encontrada: {id}")))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub provider_id: String,
    pub model_id: String,
    pub messages: usize,
    pub created_at: String,
    pub updated_at: String,
}

/// Lista resumos ordenados da sessão mais recente para a mais antiga.
pub fn list() -> Result<Vec<SessionSummary>> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in session_dirs() {
        if !dir.exists() {
            continue;
        }
        for entry in std::fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(text) = std::fs::read_to_string(&path) {
                    if let Ok(s) = serde_json::from_str::<Session>(&text) {
                        if !seen.insert(s.id.clone()) {
                            continue;
                        }
                        out.push(SessionSummary {
                            id: s.id.clone(),
                            title: s.title.clone(),
                            provider_id: s.provider_id.clone(),
                            model_id: s.model_id.clone(),
                            messages: s.messages.len(),
                            created_at: s.created_at.clone(),
                            updated_at: s.updated_at.clone(),
                        });
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(out)
}

pub fn delete(id: &str) -> Result<()> {
    let s = load(id)?;
    let path = sessions_dir().join(format!("{}.json", sanitize_id(&s.id)));
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

pub fn export_json(id: &str) -> Result<String> {
    let s = load(id)?;
    Ok(serde_json::to_string_pretty(&s)?)
}

pub fn import_json(text: &str) -> Result<Session> {
    let mut s: Session = serde_json::from_str(text)?;
    if s.id.trim().is_empty() {
        s.id = uuid::Uuid::new_v4().to_string();
    }
    s.id = sanitize_id(&s.id);
    s.updated_at = chrono::Utc::now().to_rfc3339();
    save(&s)?;
    Ok(s)
}

pub fn fork(id: &str, new_title: Option<String>) -> Result<Session> {
    let mut s = load(id)?;
    let old = s.id.clone();
    s.id = uuid::Uuid::new_v4().to_string();
    s.title =
        new_title.unwrap_or_else(|| format!("Fork de {}: {}", &old[..8.min(old.len())], s.title));
    s.created_at = chrono::Utc::now().to_rfc3339();
    s.updated_at = s.created_at.clone();
    save(&s)?;
    Ok(s)
}

fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Compacta o histórico para caber em ~`max_chars` caracteres (aproximação
/// antes da contagem real de tokens pelo provedor). Preserva mensagens de
/// sistema, a primeira mensagem do usuário e a cauda recente.
pub fn compact(messages: &[ChatMessage], max_chars: usize) -> Vec<ChatMessage> {
    let total: usize = messages.iter().map(|m| m.content.len()).sum();
    if total <= max_chars || messages.len() <= 4 {
        return messages.to_vec();
    }
    let mut out: Vec<ChatMessage> = Vec::new();
    // System prompts sempre preservados.
    for m in messages.iter().filter(|m| m.role == Role::System) {
        out.push(m.clone());
    }
    // Primeira mensagem não-system (contexto inicial da tarefa).
    if let Some(first) = messages.iter().find(|m| m.role != Role::System) {
        out.push(first.clone());
    }
    // Cauda recente até estourar o teto (com folga para o marcador).
    let mut tail: Vec<ChatMessage> = Vec::new();
    let mut tail_chars = 0usize;
    for m in messages.iter().rev() {
        if m.role == Role::System {
            continue;
        }
        if tail_chars + m.content.len() > max_chars.saturating_sub(200) && !tail.is_empty() {
            break;
        }
        tail_chars += m.content.len();
        tail.push(m.clone());
    }
    tail.reverse();
    let omitted = messages.len().saturating_sub(out.len() + tail.len());
    out.push(ChatMessage::system(format!(
        "[contexto compactado pelo AORYU: {omitted} mensagens anteriores omitidas para caber no limite; resumo não gerado automaticamente]"
    )));
    out.extend(tail);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_preserves_system_and_tail() {
        let mut msgs = vec![ChatMessage::system("sys")];
        for i in 0..20 {
            msgs.push(ChatMessage::user(format!(
                "mensagem número {i} com algum texto repetido para ocupar espaço xxxxx"
            )));
        }
        let out = compact(&msgs, 300);
        assert!(out
            .iter()
            .any(|m| m.role == Role::System && m.content == "sys"));
        assert!(out.iter().any(|m| m.content.contains("compactado")));
        let total: usize = out.iter().map(|m| m.content.len()).sum();
        assert!(total <= 300 + 200, "compactado={total}");
    }

    #[test]
    fn compact_noop_when_small() {
        let msgs = vec![ChatMessage::user("oi")];
        assert_eq!(compact(&msgs, 10_000).len(), 1);
    }

    #[test]
    fn bad_id_rejected() {
        assert!(session_path("../etc/passwd").is_err());
        assert!(session_path("a/b").is_err());
    }
}
