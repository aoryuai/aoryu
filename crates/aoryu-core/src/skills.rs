//! Skills em Markdown.
//!
//! Uma skill é um arquivo `.md` com instruções para o agente. O AORYU procura em:
//! 1. `%LOCALAPPDATA%\aoryu\skills\` (global; `~/.local/share/aoryu/skills` no Linux)
//! 2. `.aoryu/skills/` no diretório atual (por projeto)
//!
//! Comandos: `/skills` lista, `/skills <nome>` ativa (injeta no prompt do
//! agente), `/skills off` desativa. Override para testes: `AORYU_SKILLS_DIR`.

use crate::{AoryuError, Result};
use std::path::PathBuf;

const MAX_SKILL_CHARS: usize = 20_000;

#[derive(Debug, Clone)]
pub struct SkillInfo {
    pub name: String,
    pub path: PathBuf,
    pub summary: String,
    pub source: String,
}

pub fn skills_dirs() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("AORYU_SKILLS_DIR") {
        if !p.trim().is_empty() {
            return vec![PathBuf::from(p.trim())];
        }
    }
    let mut dirs = Vec::new();
    // global novo: ~/.config/aoryu/skills
    dirs.push(crate::global_dir().join("skills"));
    // legado
    if let Some(d) = dirs::data_dir() { dirs.push(d.join("aoryu").join("skills")); }
    // local do projeto
    dirs.push(std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join(".aoryu").join("skills"));
    dirs.sort(); dirs.dedup();
    dirs
}

fn summary_of(content: &str) -> String {
    let line = content
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .or_else(|| content.lines().map(|l| l.trim().trim_start_matches('#').trim()).find(|l| !l.is_empty()))
        .unwrap_or("");
    let s: String = line.chars().take(100).collect();
    if s.is_empty() {
        "sem descrição".to_string()
    } else {
        s
    }
}

/// Lista skills `.md` das pastas indicadas. Nomes repetidos: a primeira pasta vence.
pub fn list_skills_in(dirs: &[PathBuf]) -> Vec<SkillInfo> {
    let mut out: Vec<SkillInfo> = Vec::new();
    for (idx, dir) in dirs.iter().enumerate() {
        let source = if idx == 0 { "global" } else { "projeto" };
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let ext = p.extension().map(|x| x.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            if ext != "md" {
                continue;
            }
            let name = p.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if name.is_empty() || out.iter().any(|s| s.name.eq_ignore_ascii_case(&name)) {
                continue;
            }
            let content = std::fs::read_to_string(&p).unwrap_or_default();
            out.push(SkillInfo { name, path: p, summary: summary_of(&content), source: source.to_string() });
        }
    }
    out.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    out
}

pub fn list_skills() -> Vec<SkillInfo> {
    list_skills_in(&skills_dirs())
}

fn safe_skill_name(name: &str) -> Result<String> {
    let n = name.trim().trim_end_matches(".md");
    if n.is_empty() || n.contains(['/', '\\', ':', '.']) || n.contains("..") {
        return Err(AoryuError::BadRequest(format!("nome de skill inválido: '{name}'")));
    }
    Ok(n.to_string())
}

/// Carrega uma skill pelo nome (sem `.md`), procurando nas pastas indicadas.
pub fn load_skill_in(name: &str, dirs: &[PathBuf]) -> Result<(PathBuf, String)> {
    let n = safe_skill_name(name)?;
    for dir in dirs {
        let exact = dir.join(format!("{n}.md"));
        if exact.is_file() {
            let content = std::fs::read_to_string(&exact)?;
            return Ok((exact, content));
        }
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file()
                    && p.extension().map(|x| x.to_string_lossy().eq_ignore_ascii_case("md")).unwrap_or(false)
                    && p.file_stem()
                        .map(|s| s.to_string_lossy().eq_ignore_ascii_case(&n))
                        .unwrap_or(false)
                {
                    let content = std::fs::read_to_string(&p)?;
                    return Ok((p, content));
                }
            }
        }
    }
    Err(AoryuError::BadRequest(format!(
        "skill '{n}' não encontrada. Pastas procuradas: {}",
        dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
    )))
}

pub fn load_skill(name: &str) -> Result<(PathBuf, String)> {
    load_skill_in(name, &skills_dirs())
}

/// Seção de prompt com a skill ativa.
pub fn prompt_section(name: &str) -> Result<String> {
    let (path, content) = load_skill(name)?;
    let shown: String = content.chars().take(MAX_SKILL_CHARS).collect();
    Ok(format!(
        "## Skill ativa: {name} ({}) — siga estas instruções:\n{}",
        path.display(),
        shown.trim()
    ))
}

pub fn usage_hint() -> String {
    let dirs = skills_dirs();
    let global = dirs.first().map(|d| d.display().to_string()).unwrap_or_else(|| "?".into());
    format!(
        "Nenhuma skill encontrada. Crie um arquivo .md com as instruções em {global} (ou .aoryu/skills no projeto) e rode /skills de novo. Use /skills <nome> para ativar e /skills off para desativar."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_load_and_validate_skills() {
        let dir = std::env::temp_dir().join(format!("aoryu-skills-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("rust.md"), "# Rust\nUse cargo test antes de entregar.\n").unwrap();
        let list = list_skills_in(std::slice::from_ref(&dir));
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "rust");
        assert!(list[0].summary.contains("cargo test"));
        let (_, content) = load_skill_in("RUST", std::slice::from_ref(&dir)).unwrap();
        assert!(content.contains("cargo test"));
        assert!(load_skill_in("../segredo", std::slice::from_ref(&dir)).is_err());
        assert!(load_skill_in("nao-existe", std::slice::from_ref(&dir)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
