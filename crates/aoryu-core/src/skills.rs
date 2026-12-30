use crate::{AoryuError, Result};
use std::path::{Path, PathBuf};

const MAX_SKILL_CHARS: usize = 20_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillInfo {
    pub name: String,
    pub path: PathBuf,
    pub summary: String,
    pub source: String,
    pub kind: String, // skill | command
}

#[derive(Debug, Clone, Default)]
struct SkillFrontmatter {
    name: Option<String>,
    description: Option<String>,
}

fn parse_frontmatter(content: &str) -> SkillFrontmatter {
    let mut out = SkillFrontmatter::default();
    let mut lines = content.lines();
    if lines.next().map(str::trim) != Some("---") {
        return out;
    }
    for line in lines {
        let t = line.trim();
        if t == "---" {
            break;
        }
        if let Some(v) = t.strip_prefix("name:") {
            let v = v.trim().trim_matches('"').trim_matches('\'').trim();
            if !v.is_empty() {
                out.name = Some(v.to_string());
            }
        } else if let Some(v) = t.strip_prefix("description:") {
            let v = v.trim().trim_matches('"').trim_matches('\'').trim();
            if !v.is_empty() && v != ">" && v != "|" {
                out.description = Some(v.to_string());
            }
        }
    }
    out
}

fn summary_of(content: &str) -> String {
    let fm = parse_frontmatter(content);
    if let Some(desc) = fm.description {
        return desc.chars().take(140).collect();
    }
    let mut in_frontmatter = false;
    for (i, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if i == 0 && line == "---" {
            in_frontmatter = true;
            continue;
        }
        if in_frontmatter {
            if line == "---" {
                in_frontmatter = false;
            }
            continue;
        }
        if line.is_empty() || line.starts_with('#') || line.starts_with("```") {
            continue;
        }
        return line.chars().take(140).collect();
    }
    "sem descrição".to_string()
}

fn push_dir(out: &mut Vec<(PathBuf, String, String)>, path: PathBuf, source: &str, kind: &str) {
    if !out.iter().any(|(p, _, _)| p == &path) {
        out.push((path, source.to_string(), kind.to_string()));
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
}

/// Diretórios de skills/commands (ordem de precedência: projeto > global usuário > compat).
/// Suporta formatos AORYU, OpenCode e Claude Code sem modificar arquivos.
pub fn skill_roots() -> Vec<(PathBuf, String, String)> {
    if let Ok(p) = std::env::var("AORYU_SKILLS_DIR") {
        if !p.trim().is_empty() {
            return vec![(PathBuf::from(p.trim()), "aoryu".into(), "skill".into())];
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let home = home_dir();
    let mut out: Vec<(PathBuf, String, String)> = Vec::new();

    // Projeto (AORYU)
    push_dir(
        &mut out,
        cwd.join(".aoryu").join("skills"),
        "projeto:aoryu",
        "skill",
    );
    push_dir(
        &mut out,
        cwd.join(".aoryu").join("commands"),
        "projeto:aoryu",
        "command",
    );
    // Projeto (OpenCode / Claude Code)
    push_dir(
        &mut out,
        cwd.join(".opencode").join("skills"),
        "projeto:opencode",
        "skill",
    );
    push_dir(
        &mut out,
        cwd.join(".opencode").join("commands"),
        "projeto:opencode",
        "command",
    );
    push_dir(
        &mut out,
        cwd.join(".claude").join("skills"),
        "projeto:claude",
        "skill",
    );
    push_dir(
        &mut out,
        cwd.join(".claude").join("commands"),
        "projeto:claude",
        "command",
    );
    // Convenções comuns compat
    push_dir(&mut out, cwd.join("skills"), "projeto:skills", "skill");

    // Global AORYU
    push_dir(
        &mut out,
        crate::global_dir().join("skills"),
        "global:aoryu",
        "skill",
    );
    push_dir(
        &mut out,
        crate::global_dir().join("commands"),
        "global:aoryu",
        "command",
    );
    if let Some(d) = dirs::data_dir() {
        push_dir(
            &mut out,
            d.join("aoryu").join("skills"),
            "global:aoryu-legado",
            "skill",
        );
    }

    if let Some(home) = home {
        // OpenCode global
        push_dir(
            &mut out,
            home.join(".config").join("opencode").join("skills"),
            "global:opencode",
            "skill",
        );
        push_dir(
            &mut out,
            home.join(".config").join("opencode").join("commands"),
            "global:opencode",
            "command",
        );
        // Claude Code global
        push_dir(
            &mut out,
            home.join(".claude").join("skills"),
            "global:claude",
            "skill",
        );
        push_dir(
            &mut out,
            home.join(".claude").join("commands"),
            "global:claude",
            "command",
        );
        // AgentSkills / Codex compat
        push_dir(
            &mut out,
            home.join(".agents").join("skills"),
            "global:agents",
            "skill",
        );
    }
    out
}

pub fn skills_dirs() -> Vec<PathBuf> {
    skill_roots()
        .into_iter()
        .filter(|(_, _, k)| k == "skill")
        .map(|(p, _, _)| p)
        .collect()
}

fn load_name_from_dir_skill(dir: &Path) -> Option<(String, PathBuf, String)> {
    // OpenCode/Claude format: <dir>/SKILL.md
    for name in ["SKILL.md", "skill.md"] {
        let p = dir.join(name);
        if p.is_file() {
            let content = std::fs::read_to_string(&p).unwrap_or_default();
            let fm = parse_frontmatter(&content);
            let skill_name = fm.name.unwrap_or_else(|| {
                dir.file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default()
            });
            return Some((skill_name, p, content));
        }
    }
    None
}

fn push_skill(
    out: &mut Vec<SkillInfo>,
    name: String,
    path: PathBuf,
    content: String,
    source: String,
    kind: String,
) {
    let key = name.to_ascii_lowercase();
    if name.trim().is_empty()
        || out
            .iter()
            .any(|s| s.name.to_ascii_lowercase() == key && s.kind == kind)
    {
        return;
    }
    out.push(SkillInfo {
        summary: summary_of(&content),
        name,
        path,
        source,
        kind,
    });
}

pub fn list_skills_in(dirs: &[PathBuf]) -> Vec<SkillInfo> {
    let roots: Vec<(PathBuf, String, String)> = dirs
        .iter()
        .map(|d| (d.clone(), "custom".to_string(), "skill".to_string()))
        .collect();
    list_all_in(&roots)
        .into_iter()
        .filter(|s| s.kind == "skill")
        .collect()
}

pub fn list_all_in(roots: &[(PathBuf, String, String)]) -> Vec<SkillInfo> {
    let mut out: Vec<SkillInfo> = Vec::new();
    for (dir, source, kind) in roots {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                if let Some((name, skill_md, content)) = load_name_from_dir_skill(&p) {
                    push_skill(
                        &mut out,
                        name,
                        skill_md,
                        content,
                        source.clone(),
                        kind.clone(),
                    );
                }
                continue;
            }
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .map(|x| x.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if ext != "md" && ext != "markdown" {
                continue;
            }
            let stem = p
                .file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            if stem.eq_ignore_ascii_case("skill") {
                continue;
            } // handled via dir
            let content = std::fs::read_to_string(&p).unwrap_or_default();
            let fm = parse_frontmatter(&content);
            let name = fm.name.unwrap_or(stem);
            push_skill(&mut out, name, p, content, source.clone(), kind.clone());
        }
    }
    out.sort_by(|a, b| {
        a.kind.cmp(&b.kind).then(
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase()),
        )
    });
    out
}

pub fn list_skills() -> Vec<SkillInfo> {
    list_all_in(&skill_roots())
        .into_iter()
        .filter(|s| s.kind == "skill")
        .collect()
}

pub fn list_commands() -> Vec<SkillInfo> {
    list_all_in(&skill_roots())
        .into_iter()
        .filter(|s| s.kind == "command")
        .collect()
}

pub fn list_all() -> Vec<SkillInfo> {
    list_all_in(&skill_roots())
}

fn safe_skill_name(name: &str) -> Result<String> {
    let n = name
        .trim()
        .trim_end_matches(".md")
        .trim_end_matches(".markdown")
        .trim();
    if n.is_empty() || n.contains("..") || n.contains('/') || n.contains('\\') {
        return Err(AoryuError::BadRequest(format!(
            "nome de skill inválido: '{name}'"
        )));
    }
    Ok(n.to_string())
}

pub fn load_skill_in(name: &str, dirs: &[PathBuf]) -> Result<(PathBuf, String)> {
    let roots: Vec<(PathBuf, String, String)> = dirs
        .iter()
        .map(|d| (d.clone(), "custom".into(), "skill".into()))
        .collect();
    load_skill_from_roots(name, &roots)
}

pub fn load_skill_from_roots(
    name: &str,
    roots: &[(PathBuf, String, String)],
) -> Result<(PathBuf, String)> {
    let n = safe_skill_name(name)?;
    for (dir, _, _kind) in roots {
        // dir/<name>/SKILL.md
        let nested = dir.join(&n);
        if nested.is_dir() {
            for f in ["SKILL.md", "skill.md"] {
                let p = nested.join(f);
                if p.is_file() {
                    return Ok((p.clone(), std::fs::read_to_string(&p)?));
                }
            }
        }
        // dir/<name>.md
        let exact = dir.join(format!("{n}.md"));
        if exact.is_file() {
            return Ok((exact.clone(), std::fs::read_to_string(&exact)?));
        }
        // case-insensitive scan
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                let dir_name = p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                if dir_name.eq_ignore_ascii_case(&n) {
                    for f in ["SKILL.md", "skill.md"] {
                        let sp = p.join(f);
                        if sp.is_file() {
                            return Ok((sp.clone(), std::fs::read_to_string(&sp)?));
                        }
                    }
                }
                // frontmatter name match
                if let Some((fm_name, sp, content)) = load_name_from_dir_skill(&p) {
                    if fm_name.eq_ignore_ascii_case(&n) {
                        return Ok((sp, content));
                    }
                }
            } else if p.is_file() {
                let ext = p
                    .extension()
                    .map(|x| x.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if ext != "md" && ext != "markdown" {
                    continue;
                }
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                if stem.eq_ignore_ascii_case(&n) {
                    return Ok((p.clone(), std::fs::read_to_string(&p)?));
                }
                let content = std::fs::read_to_string(&p).unwrap_or_default();
                let fm = parse_frontmatter(&content);
                if fm.name.map(|x| x.eq_ignore_ascii_case(&n)).unwrap_or(false) {
                    return Ok((p, content));
                }
            }
        }
    }
    Err(AoryuError::BadRequest(format!(
        "skill '{n}' não encontrada. Procurado em: {}",
        roots
            .iter()
            .map(|(d, s, _)| format!("{} ({})", d.display(), s))
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

pub fn load_skill(name: &str) -> Result<(PathBuf, String)> {
    load_skill_from_roots(name, &skill_roots())
}

pub fn prompt_section(name: &str) -> Result<String> {
    let (path, content) = load_skill(name)?;
    let shown: String = content.chars().take(MAX_SKILL_CHARS).collect();
    Ok(format!(
        "## Skill ativa: {name} ({})\nSiga estas instruções:\n{}",
        path.display(),
        shown.trim()
    ))
}

pub fn usage_hint() -> String {
    let roots = skill_roots();
    let global = roots
        .iter()
        .find(|(_, s, k)| s == "global:aoryu" && k == "skill")
        .map(|(p, _, _)| p.display().to_string())
        .unwrap_or_else(|| "<config>/skills".into());
    format!(
        "Nenhuma skill encontrada. Formatos aceitos: <dir>/<nome>.md ou <dir>/<nome>/SKILL.md (OpenCode/Claude compat). Pastas: {global} | .opencode/skills | .claude/skills | .aoryu/skills. Use /skills <nome> para ativar e /skills off para desativar."
    )
}

/// Instala skill/command a partir de caminho local (arquivo .md ou diretório com SKILL.md).
pub fn install_from_path(source: &Path, scope_global: bool) -> Result<PathBuf> {
    let dest_root = if scope_global {
        crate::global_dir().join("skills")
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(".aoryu")
            .join("skills")
    };
    std::fs::create_dir_all(&dest_root)?;
    let src = source
        .canonicalize()
        .unwrap_or_else(|_| source.to_path_buf());
    if !src.exists() {
        return Err(AoryuError::BadRequest(format!(
            "origem não existe: {}",
            src.display()
        )));
    }

    if src.is_file() {
        let ext = src
            .extension()
            .map(|x| x.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "md" && ext != "markdown" {
            return Err(AoryuError::BadRequest(
                "arquivo de skill deve ser .md".into(),
            ));
        }
        let name = src
            .file_name()
            .ok_or_else(|| AoryuError::BadRequest("nome inválido".into()))?;
        let dest = dest_root.join(name);
        std::fs::copy(&src, &dest)?;
        return Ok(dest);
    }

    // directory: copy whole dir (supports <name>/SKILL.md)
    let name = src
        .file_name()
        .ok_or_else(|| AoryuError::BadRequest("nome de diretório inválido".into()))?;
    let dest = dest_root.join(name);
    if dest.exists() {
        std::fs::remove_dir_all(&dest).ok();
    }
    copy_dir_recursive(&src, &dest)?;
    Ok(dest)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for e in std::fs::read_dir(src)? {
        let e = e?;
        let p = e.path();
        let to = dst.join(e.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &to)?;
        } else if p.is_file() {
            std::fs::copy(&p, &to)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_load_flat_md() {
        let dir = std::env::temp_dir().join(format!("aoryu-skills-flat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("rust.md"),
            "---\nname: rust\ndescription: Rust skill\n---\nUse cargo test.\n",
        )
        .unwrap();
        let list = list_skills_in(std::slice::from_ref(&dir));
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "rust");
        assert!(list[0].summary.contains("Rust skill"));
        let (_, content) = load_skill_in("RUST", std::slice::from_ref(&dir)).unwrap();
        assert!(content.contains("cargo test"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_load_opencode_dir_skill() {
        let dir = std::env::temp_dir().join(format!("aoryu-skills-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("caveman")).unwrap();
        std::fs::write(
            dir.join("caveman").join("SKILL.md"),
            "---\nname: caveman\ndescription: Terse mode\n---\n# caveman\n",
        )
        .unwrap();
        let list = list_skills_in(std::slice::from_ref(&dir));
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "caveman");
        let (p, _) = load_skill_in("caveman", std::slice::from_ref(&dir)).unwrap();
        assert!(p.ends_with("SKILL.md"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
