//! Tool Engine extensível.
//!
//! Toda ferramenta declara nome, descrição, schema, permissões e timeout.
//! Ferramentas destrutivas exigem aprovação. O workspace é um sandbox:
//! nenhum caminho fora da raiz do projeto pode ser lido/escrito por agentes.

use aoryu_core::lsp::LspClient;
use aoryu_core::{AoryuError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool: String,
    pub success: bool,
    pub output: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub duration_ms: u64,
}

#[derive(Clone)]
pub struct ToolContext {
    /// Raiz do workspace (sandbox).
    pub workspace_root: PathBuf,
    /// Exige aprovação para ações destrutivas.
    pub approval_required: bool,
    /// Aprovador: retorna true se o humano aprovou a ação.
    pub approver: Option<std::sync::Arc<dyn Fn(&str) -> bool + Send + Sync>>,
    /// Permite chamadas HTTP externas (ferramenta `http_get`).
    /// Padrão conservador: false; o chamador (CLI) deriva de
    /// `[security] allow_external_network` ou de invocação direta explícita.
    pub allow_external_network: bool,
}

impl ToolContext {
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            workspace_root,
            approval_required: true,
            approver: None,
            allow_external_network: false,
        }
    }

    pub fn resolve_in_workspace(&self, relative: &str) -> Result<PathBuf> {
        // Proteção contra path traversal.
        if relative == "." || relative.is_empty() {
            return Ok(self.workspace_root.clone());
        }
        // Modelos pequenos frequentemente emitem caminhos estilo container
        // ("/workspace/..."). Mapeamos esse prefixo exato para a raiz do
        // workspace e mantemos TODAS as validações abaixo sobre o restante
        // (inclusive "..", que continua bloqueado após o strip).
        let stripped = relative
            .strip_prefix("/workspace/")
            .or_else(|| relative.strip_prefix("/workspace\\"))
            .unwrap_or(relative);

        let input = Path::new(stripped);

        // Caminho absoluto: aceita SOMENTE se resolver dentro do workspace.
        // Isso cobre modelos que emitem paths absolutos (ex.: Windows
        // C:\...\workspace\foo.txt) em vez de relativos.
        if input.is_absolute() {
            let canonical_root = canonicalize_best_effort(&self.workspace_root);
            let candidate = canonicalize_absolute_allow_missing(input)?;
            if !path_starts_with_workspace(&candidate, &canonical_root) {
                return Err(AoryuError::PermissionDenied(format!(
                    "caminho fora do workspace bloqueado: {stripped}"
                )));
            }
            return Ok(candidate);
        }

        let rel = input;
        for comp in rel.components() {
            if matches!(
                comp,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                return Err(AoryuError::PermissionDenied(format!(
                    "caminho fora do workspace bloqueado: {stripped}"
                )));
            }
        }
        let joined = self.workspace_root.join(rel);
        // Canonicaliza o pai para verificar prefixo real (resolve symlinks).
        let parent = joined.parent().unwrap_or(&self.workspace_root);
        let canonical_root = canonicalize_best_effort(&self.workspace_root);
        // Quando o pai ainda não existe, não há symlink para resolver;
        // os componentes já foram validados acima (sem .. / RootDir / Prefix).
        if parent.exists() {
            let canonical_parent = canonicalize_best_effort(parent);
            if !path_starts_with_workspace(&canonical_parent, &canonical_root) {
                return Err(AoryuError::PermissionDenied(format!(
                    "caminho escapa do workspace: {relative}"
                )));
            }
        }
        Ok(joined)
    }

    pub fn approve(&self, action_description: &str) -> Result<()> {
        if !self.approval_required {
            return Ok(());
        }
        match &self.approver {
            Some(f) if f(action_description) => Ok(()),
            Some(_) => Err(AoryuError::PermissionDenied(format!(
                "ação não aprovada pelo usuário: {action_description}"
            ))),
            None => Err(AoryuError::PermissionDenied(format!(
                "aprovação necessária (nenhum aprovador configurado): {action_description}"
            ))),
        }
    }
}

/// Canonicaliza removendo o prefixo verbatim do Windows (`\\?\`) para
/// comparações consistentes.
fn strip_verbatim_prefix(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{}", rest))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        p.to_path_buf()
    }
}

fn canonicalize_best_effort(p: &Path) -> PathBuf {
    match p.canonicalize() {
        Ok(c) => strip_verbatim_prefix(&c),
        Err(_) => strip_verbatim_prefix(p),
    }
}

/// Canonicaliza um caminho absoluto, inclusive quando o alvo final ainda
/// não existe (caso de `write_file` criando arquivo/pastas novas).
/// Bloqueia `..` no sufixo não-existente para evitar escapes.
fn canonicalize_absolute_allow_missing(input: &Path) -> Result<PathBuf> {
    if let Ok(c) = input.canonicalize() {
        return Ok(strip_verbatim_prefix(&c));
    }

    let mut ancestor = input.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if ancestor.exists() {
            let base = canonicalize_best_effort(&ancestor);
            // Rejeita qualquer ".." no tail (defesa em profundidade).
            for part in &tail {
                if Path::new(part)
                    .components()
                    .any(|c| matches!(c, Component::ParentDir))
                {
                    return Err(AoryuError::PermissionDenied(format!(
                        "caminho fora do workspace bloqueado: {}",
                        input.display()
                    )));
                }
            }
            let mut out = base;
            for part in tail.iter().rev() {
                out.push(part);
            }
            return Ok(out);
        }
        match ancestor.parent() {
            Some(parent) if parent != ancestor => {
                if let Some(name) = ancestor.file_name() {
                    tail.push(name.to_os_string());
                } else {
                    // prefixo/root sem nome de arquivo (ex.: "C:\") — nada a empilhar
                }
                ancestor = parent.to_path_buf();
            }
            _ => break,
        }
    }

    Err(AoryuError::PermissionDenied(format!(
        "caminho fora do workspace bloqueado: {}",
        input.display()
    )))
}

/// Compara prefixo de caminho. No Windows a comparação é case-insensitive
/// (filesystem padrão). Garante fronteira de componente.
fn path_starts_with_workspace(path: &Path, base: &Path) -> bool {
    #[cfg(windows)]
    {
        let p = path.to_string_lossy().to_lowercase();
        let b = base
            .to_string_lossy()
            .to_lowercase()
            .trim_end_matches('\\')
            .trim_end_matches('/')
            .to_string();
        if p == b {
            return true;
        }
        let p_norm = p.replace('/', "\\");
        let b_norm = format!("{}\\", b.replace('/', "\\"));
        return p_norm.starts_with(&b_norm);
    }
    #[cfg(not(windows))]
    {
        path.starts_with(base)
    }
}

pub struct ToolEngine;

impl ToolEngine {
    pub fn tool_names() -> Vec<&'static str> {
        vec![
            "list_dir",
            "read_file",
            "write_file",
            "search_files",
            "search_text",
            "apply_patch",
            "undo_file",
            "run_command",
            "git_status",
            "git_diff",
            "git_add",
            "git_commit",
            "git_branch",
            "git_log",
            "git_stash",
            "read_logs",
            "http_get",
            "web_search",
            "remember",
            "delete_file",
            "rename_file",
            "copy_file",
            "mkdir",
            "skydive_capture",
            "skydive_status",
            "skydive_windows",
            "skydive_mouse_move",
            "skydive_click",
            "skydive_type",
            "skydive_key",
            "skydive_scroll",
        ]
    }

    pub fn is_destructive(tool: &str) -> bool {
        matches!(
            tool,
            "write_file"
                | "apply_patch"
                | "undo_file"
                | "run_command"
                | "delete_file"
                | "rename_file"
                | "git_add"
                | "git_commit"
                | "git_stash"
                | "skydive_mouse_move"
                | "skydive_click"
                | "skydive_type"
                | "skydive_key"
                | "skydive_scroll"
        )
    }

    /// Definições normalizadas (function calling) filtradas por permissão.
    pub fn tool_definitions(allowed: &[String]) -> Vec<aoryu_core::ToolDefinition> {
        tool_schemas()
            .into_iter()
            .filter(|s| {
                let name = s.get("name").and_then(|v| v.as_str()).unwrap_or("");
                allowed.is_empty() || allowed.iter().any(|a| a == name)
            })
            .map(|s| aoryu_core::ToolDefinition {
                name: s
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                description: s
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                parameters: s
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type":"object","properties":{}})),
            })
            .collect()
    }

    /// Executa uma ferramenta pelo nome com argumentos JSON.
    pub fn execute(&self, ctx: &ToolContext, tool: &str, args: &Value) -> ToolResult {
        let start = std::time::Instant::now();
        let result = self.execute_inner(ctx, tool, args);
        let duration_ms = start.elapsed().as_millis() as u64;
        match result {
            Ok(output) => ToolResult {
                tool: tool.to_string(),
                success: true,
                output,
                error: None,
                duration_ms,
            },
            Err(e) => ToolResult {
                tool: tool.to_string(),
                success: false,
                output: String::new(),
                error: Some(aoryu_core::sanitize(&e.to_string(), 500)),
                duration_ms,
            },
        }
    }

    fn execute_inner(&self, ctx: &ToolContext, tool: &str, args: &Value) -> Result<String> {
        if Self::is_destructive(tool) || tool.starts_with("mcp__") {
            ctx.approve(&format!("{tool} {:?}", args))?;
        }
        match tool {
            "list_dir" => {
                let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
                let path = ctx.resolve_in_workspace(rel)?;
                let mut lines = Vec::new();
                for entry in std::fs::read_dir(&path)? {
                    let entry = entry?;
                    let p = entry.path();
                    let kind = if p.is_dir() { "/" } else { "" };
                    lines.push(format!(
                        "{}{}",
                        p.file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default(),
                        kind
                    ));
                }
                lines.sort();
                Ok(lines.join("\n"))
            }
            "read_file" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                let max = args
                    .get("max_bytes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(200_000) as usize;
                let text = std::fs::read_to_string(&path)?;
                if text.len() > max {
                    Ok(format!("{}…\n[truncado em {max} bytes]", &text[..max]))
                } else {
                    Ok(text)
                }
            }
            "write_file" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let content = args
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("content obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                // Backup automático antes de sobrescrever (undo simples).
                if path.exists() {
                    let backup = path.with_extension("aoryu-bak");
                    let _ = std::fs::copy(&path, &backup);
                }
                std::fs::write(&path, content)?;
                Ok(format!(
                    "escrito: {} ({} bytes)",
                    path.display(),
                    content.len()
                ))
            }
            "delete_file" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                if path.is_dir() {
                    std::fs::remove_dir_all(&path)?;
                } else {
                    // Backup antes de deletar
                    let backup = path.with_extension("aoryu-bak");
                    let _ = std::fs::copy(&path, &backup);
                    std::fs::remove_file(&path)?;
                }
                Ok(format!("deletado: {}", path.display()))
            }
            "rename_file" => {
                let old_rel = args
                    .get("old_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("old_path obrigatório".into()))?;
                let new_rel = args
                    .get("new_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("new_path obrigatório".into()))?;
                let old_path = ctx.resolve_in_workspace(old_rel)?;
                let new_path = ctx.resolve_in_workspace(new_rel)?;
                if let Some(parent) = new_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                if old_path.is_dir() {
                    std::fs::rename(&old_path, &new_path)?;
                } else {
                    let backup = old_path.with_extension("aoryu-bak");
                    let _ = std::fs::copy(&old_path, &backup);
                    std::fs::rename(&old_path, &new_path)?;
                }
                Ok(format!(
                    "renomeado: {} -> {}",
                    old_path.display(),
                    new_path.display()
                ))
            }
            "copy_file" => {
                let src_rel = args
                    .get("src_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("src_path obrigatório".into()))?;
                let dst_rel = args
                    .get("dst_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("dst_path obrigatório".into()))?;
                let src_path = ctx.resolve_in_workspace(src_rel)?;
                let dst_path = ctx.resolve_in_workspace(dst_rel)?;
                if let Some(parent) = dst_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                if src_path.is_dir() {
                    return Err(AoryuError::BadRequest(
                        "copiar diretório não suportado".into(),
                    ));
                }
                std::fs::copy(&src_path, &dst_path)?;
                Ok(format!(
                    "copiado: {} -> {}",
                    src_path.display(),
                    dst_path.display()
                ))
            }
            "mkdir" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                std::fs::create_dir_all(&path)?;
                Ok(format!("diretório criado: {}", path.display()))
            }
            "search_files" => {
                let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
                let mut out = Vec::new();
                collect_files(&ctx.workspace_root, pattern, &mut out, 0);
                Ok(out.join("\n"))
            }
            "search_text" => {
                let query = args
                    .get("query")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("query obrigatória".into()))?;
                let mut hits = Vec::new();
                search_text_in(&ctx.workspace_root, query, &mut hits, 0);
                if hits.len() > 200 {
                    hits.truncate(200);
                    hits.push("…[resultados truncados]".to_string());
                }
                Ok(hits.join("\n"))
            }
            "apply_patch" => {
                // Patch simples: substitui uma ocorrência exata (old -> new).
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let old = args
                    .get("old")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("old obrigatório".into()))?;
                let new = args
                    .get("new")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("new obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                let text = std::fs::read_to_string(&path)?;
                if !text.contains(old) {
                    return Err(AoryuError::BadRequest(
                        "trecho 'old' não encontrado no arquivo".into(),
                    ));
                }
                let backup = path.with_extension("aoryu-bak");
                let _ = std::fs::copy(&path, &backup);
                let updated = text.replacen(old, new, 1);
                std::fs::write(&path, updated)?;
                Ok(format!(
                    "patch aplicado em {rel} (backup: {})",
                    backup.display()
                ))
            }
            "run_command" => {
                let command = args
                    .get("command")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("command obrigatório".into()))?;
                run_shell_command(&ctx.workspace_root, command)
            }
            "git_status" => {
                let out = Command::new("git")
                    .args(["status", "--porcelain"])
                    .current_dir(&ctx.workspace_root)
                    .output()?;
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            }
            "git_diff" => {
                let out = Command::new("git")
                    .args(["diff"])
                    .current_dir(&ctx.workspace_root)
                    .output()?;
                let text = String::from_utf8_lossy(&out.stdout).to_string();
                if text.len() > 100_000 {
                    Ok(format!("{}…[diff truncado]", &text[..100_000]))
                } else {
                    Ok(text)
                }
            }
            "git_add" => {
                let paths = args.get("paths").and_then(|v| v.as_str()).unwrap_or(".");
                let out = Command::new("git")
                    .args(["add", paths])
                    .current_dir(&ctx.workspace_root)
                    .output()?;
                if !out.status.success() {
                    return Err(AoryuError::other(
                        String::from_utf8_lossy(&out.stderr).to_string(),
                    ));
                }
                Ok(format!("staged: {}", paths))
            }
            "git_commit" => {
                let msg = args
                    .get("message")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("message obrigatório".into()))?;
                let out = Command::new("git")
                    .args(["commit", "-m", msg])
                    .current_dir(&ctx.workspace_root)
                    .output()?;
                if !out.status.success() {
                    return Err(AoryuError::other(
                        String::from_utf8_lossy(&out.stderr).to_string(),
                    ));
                }
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            }
            "git_branch" => {
                let name = args.get("name").and_then(|v| v.as_str());
                let mut cmd = Command::new("git");
                if let Some(n) = name {
                    cmd.args(["checkout", "-b", n]);
                } else {
                    cmd.args(["branch", "-a"]);
                }
                let out = cmd.current_dir(&ctx.workspace_root).output()?;
                if !out.status.success() {
                    return Err(AoryuError::other(
                        String::from_utf8_lossy(&out.stderr).to_string(),
                    ));
                }
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            }
            "git_log" => {
                let n = args.get("count").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
                let out = Command::new("git")
                    .args(["log", "--oneline", &format!("-{}", n)])
                    .current_dir(&ctx.workspace_root)
                    .output()?;
                if !out.status.success() {
                    return Err(AoryuError::other(
                        String::from_utf8_lossy(&out.stderr).to_string(),
                    ));
                }
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            }
            "git_stash" => {
                let action = args
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("push");
                let out = Command::new("git")
                    .args(["stash", action])
                    .current_dir(&ctx.workspace_root)
                    .output()?;
                if !out.status.success() {
                    return Err(AoryuError::other(
                        String::from_utf8_lossy(&out.stderr).to_string(),
                    ));
                }
                Ok(String::from_utf8_lossy(&out.stdout).to_string())
            }
            "read_logs" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("aoryu.log");
                let path = ctx.resolve_in_workspace(rel)?;
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                let lines: Vec<&str> = text.lines().collect();
                let n = lines.len();
                let take = args
                    .get("lines")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(100);
                Ok(lines
                    .iter()
                    .skip(n.saturating_sub(take))
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
            "undo_file" => {
                // Restaura o backup `.aoryu-bak` criado por write_file/apply_patch.
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                let backup = path.with_extension("aoryu-bak");
                if !backup.exists() {
                    return Err(AoryuError::BadRequest(format!(
                        "sem backup para '{rel}' (nenhum write/patch anterior)"
                    )));
                }
                std::fs::copy(&backup, &path)?;
                let _ = std::fs::remove_file(&backup);
                Ok(format!("restaurado: {rel} (backup removido)"))
            }
            "skydive_status" => {
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                let st = session.status();
                Ok(serde_json::to_string_pretty(&st)?)
            }
            "skydive_capture" => {
                let out = args
                    .get("out")
                    .and_then(|v| v.as_str())
                    .unwrap_or(".aoryu/skydive-capture.png");
                let out_path = ctx.resolve_in_workspace(out)?;
                if let Some(parent) = out_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                session.start();
                let frame = session
                    .capture_frame()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                std::fs::write(&out_path, &frame.png_bytes)?;
                Ok(format!(
                    "captura salva: {} ({}x{}, {} bytes)",
                    out_path.display(),
                    frame.width,
                    frame.height,
                    frame.png_bytes.len()
                ))
            }
            "skydive_windows" => {
                #[cfg(windows)]
                {
                    let script = r#"Get-Process | Where-Object { $_.MainWindowTitle -ne '' } | Select-Object -First 40 Id,ProcessName,MainWindowTitle | ForEach-Object { "{0}`t{1}`t{2}" -f $_.Id,$_.ProcessName,$_.MainWindowTitle }"#;
                    let out = std::process::Command::new("powershell")
                        .args(["-NoProfile", "-Command", script])
                        .output()
                        .map_err(|e| AoryuError::other(e.to_string()))?;
                    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    Ok(if s.is_empty() {
                        "(nenhuma janela encontrada)".into()
                    } else {
                        s
                    })
                }
                #[cfg(not(windows))]
                {
                    Ok("(suportado apenas no Windows)".into())
                }
            }
            "skydive_mouse_move" => {
                let x = args
                    .get("x")
                    .and_then(|v| v.as_i64())
                    .ok_or_else(|| AoryuError::BadRequest("x obrigat?rio".into()))?
                    as i32;
                let y = args
                    .get("y")
                    .and_then(|v| v.as_i64())
                    .ok_or_else(|| AoryuError::BadRequest("y obrigat?rio".into()))?
                    as i32;
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                session.start();
                session
                    .move_mouse(x, y)
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                Ok(format!("mouse movido para ({x},{y})"))
            }
            "skydive_click" => {
                let b = args
                    .get("button")
                    .and_then(|v| v.as_str())
                    .unwrap_or("left");
                let btn = match b.to_ascii_lowercase().as_str() {
                    "right" => aoryu_skydive::MouseButtonKind::Right,
                    "middle" => aoryu_skydive::MouseButtonKind::Middle,
                    _ => aoryu_skydive::MouseButtonKind::Left,
                };
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                session.start();
                session
                    .click(btn)
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                Ok(format!("click {b}"))
            }
            "skydive_type" => {
                let text = args
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("text obrigat?rio".into()))?;
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                session.start();
                session
                    .type_text(text)
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                Ok(format!("digitado ({} chars)", text.chars().count()))
            }
            "skydive_key" => {
                let key = args
                    .get("key")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("key obrigat?rio".into()))?;
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                session.start();
                session
                    .press_key(key)
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                Ok(format!("tecla {key}"))
            }
            "skydive_scroll" => {
                let amount = args.get("amount").and_then(|v| v.as_i64()).unwrap_or(-120) as i32;
                let session = aoryu_skydive::SkydiveSession::new()
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                session.start();
                session
                    .scroll(amount)
                    .map_err(|e| AoryuError::other(e.to_string()))?;
                Ok(format!("scroll {amount}"))
            }
            "remember" => {
                // Memória persistente em MEMORY.md: vale para todas as sessões.
                let text = args
                    .get("text")
                    .or_else(|| args.get("content"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("text obrigatório".into()))?;
                let path = aoryu_core::memory_md::append_memory(text)?;
                Ok(format!(
                    "memória gravada em {} (o agente lembra em todas as sessões)",
                    path.display()
                ))
            }
            other if other.starts_with("mcp__") => {
                // Formato: mcp__<server>__<tool>
                let rest = other.trim_start_matches("mcp__");
                let (server, tool_name) = rest.split_once("__").ok_or_else(|| {
                    AoryuError::BadRequest(
                        "nome de ferramenta MCP inválido (esperado mcp__<server>__<tool>)".into(),
                    )
                })?;
                let servers = aoryu_core::AoryuConfig::load_or_default()
                    .map(|c| c.mcp.servers)
                    .unwrap_or_default();
                let srv = servers
                    .iter()
                    .find(|s| s.enabled && s.name == server)
                    .ok_or_else(|| {
                        AoryuError::BadRequest(format!(
                            "servidor MCP não configurado/habilitado: {server}"
                        ))
                    })?;
                let (mut client, _init) = crate::mcp::McpClient::start(&srv.command)?;
                let result = client.call_tool(tool_name, args.clone())?;
                Ok(crate::mcp::extract_text(&result))
            }
            "http_get" => {
                if !ctx.allow_external_network {
                    return Err(AoryuError::PermissionDenied(
                        "rede externa desabilitada para ferramentas (defina [security] allow_external_network = true ou invoque `aoryu tools http-get` diretamente)".into(),
                    ));
                }
                let url = args
                    .get("url")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("url obrigatória".into()))?;
                if !url.starts_with("https://") && !url.starts_with("http://") {
                    return Err(AoryuError::BadRequest(
                        "url deve começar com http:// ou https://".into(),
                    ));
                }
                let max_chars = args
                    .get("max_chars")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(50_000) as usize;
                http_get_text(url, max_chars)
            }
            "web_search" => {
                if !ctx.allow_external_network {
                    return Err(AoryuError::PermissionDenied(
                        "web_search bloqueado: rede externa desabilitada ([security] allow_external_network=true)".into(),
                    ));
                }
                let query = args
                    .get("query")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("query obrigatória".into()))?;
                let max_results = args
                    .get("max_results")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(5)
                    .min(10) as usize;
                let provider = std::env::var("AORYU_WEB_SEARCH_PROVIDER")
                    .unwrap_or_else(|_| "ddg".to_string());
                web_search_text(query, max_results, &provider)
            }
            "lsp_diagnostics" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let path = ctx.resolve_in_workspace(rel)?;
                let content = std::fs::read_to_string(&path)?;
                // Tenta rust-analyzer por padrão; configuração futura via config.toml
                let mut client =
                    LspClient::start("rust-analyzer", &ctx.workspace_root.to_string_lossy())?;
                client.open_document(&path.to_string_lossy(), &content)?;
                let result = client.diagnostics(&path.to_string_lossy())?;
                Ok(result.to_string())
            }
            "lsp_definition" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let line = args.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let character = args.get("character").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let path = ctx.resolve_in_workspace(rel)?;
                let content = std::fs::read_to_string(&path)?;
                let mut client =
                    LspClient::start("rust-analyzer", &ctx.workspace_root.to_string_lossy())?;
                client.open_document(&path.to_string_lossy(), &content)?;
                let result = client.definition(&path.to_string_lossy(), line, character)?;
                Ok(result.to_string())
            }
            "lsp_references" => {
                let rel = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AoryuError::BadRequest("path obrigatório".into()))?;
                let line = args.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let character = args.get("character").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let path = ctx.resolve_in_workspace(rel)?;
                let content = std::fs::read_to_string(&path)?;
                let mut client =
                    LspClient::start("rust-analyzer", &ctx.workspace_root.to_string_lossy())?;
                client.open_document(&path.to_string_lossy(), &content)?;
                let result = client.references(&path.to_string_lossy(), line, character)?;
                Ok(result.to_string())
            }
            _ => Err(AoryuError::UnsupportedCapability(format!(
                "ferramenta desconhecida: {tool}"
            ))),
        }
    }
}

fn collect_files(dir: &Path, pattern: &str, out: &mut Vec<String>, depth: usize) {
    if depth > 6 || out.len() > 500 {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                if name == "target" || name == ".git" || name == "node_modules" {
                    continue;
                }
                collect_files(&p, pattern, out, depth + 1);
            } else {
                let rel = p.to_string_lossy().to_string();
                if pattern.is_empty()
                    || rel
                        .to_ascii_lowercase()
                        .contains(&pattern.to_ascii_lowercase())
                {
                    out.push(rel);
                }
            }
        }
    }
}

fn search_text_in(dir: &Path, query: &str, hits: &mut Vec<String>, depth: usize) {
    if depth > 6 || hits.len() > 500 {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                if name == "target" || name == ".git" || name == "node_modules" {
                    continue;
                }
                search_text_in(&p, query, hits, depth + 1);
            } else if p
                .extension()
                .map(|x| x.to_string_lossy().to_ascii_lowercase())
                .map(|x| {
                    matches!(
                        x.as_str(),
                        "rs" | "py" | "js" | "ts" | "md" | "toml" | "txt" | "json"
                    )
                })
                .unwrap_or(false)
            {
                if let Ok(text) = std::fs::read_to_string(&p) {
                    for (i, line) in text.lines().enumerate() {
                        if line.contains(query) {
                            hits.push(format!("{}:{}: {}", p.display(), i + 1, line.trim()));
                            if hits.len() > 500 {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// GET texto via `curl` (presente no Windows 11 e na maioria dos Linux).
/// Timeout de 20s; saída truncada em `max_chars`. Nenhum dado local é enviado.
fn web_search_text(query: &str, max_results: usize, provider: &str) -> Result<String> {
    // Providers: ddg (default, HTML), searxng (JSON), custom (AORYU_WEB_SEARCH_URL, JSON/text).
    let q = query.trim();
    if q.is_empty() {
        return Err(AoryuError::BadRequest("query vazia".into()));
    }
    let provider = provider.trim().to_ascii_lowercase();

    match provider.as_str() {
        "searxng" => {
            let base = std::env::var("AORYU_SEARXNG_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8085/search".to_string());
            let sep = if base.contains('?') { "&" } else { "?" };
            let url = format!("{base}{sep}q={}&format=json", url_encode(q));
            let body = http_get_text(&url, 120_000)?;
            return format_web_results_json(q, &body, max_results, "searxng");
        }
        "custom" => {
            let custom = std::env::var("AORYU_WEB_SEARCH_URL").map_err(|_| {
                AoryuError::BadRequest(
                    "AORYU_WEB_SEARCH_URL não definido para provider=custom".into(),
                )
            })?;
            let sep = if custom.contains('?') { "&" } else { "?" };
            let url = format!("{custom}{sep}q={}", url_encode(q));
            let body = http_get_text(&url, 120_000)?;
            // Tenta JSON; se não for JSON, retorna texto bruto.
            if let Ok(formatted) = format_web_results_json(q, &body, max_results, "custom") {
                return Ok(formatted);
            }
            return Ok(format!(
                "Resultados web (custom) para: {q}\n{}",
                truncate_chars(&body, 12_000)
            ));
        }
        _ => {
            // ddg (default). Mantém fallback: se AORYU_WEB_SEARCH_URL estiver definido, usa como endpoint custom-text.
            if let Ok(custom) = std::env::var("AORYU_WEB_SEARCH_URL") {
                let sep = if custom.contains('?') { "&" } else { "?" };
                let url = format!("{custom}{sep}q={}", url_encode(q));
                let body = http_get_text(&url, 120_000)?;
                if let Ok(formatted) = format_web_results_json(q, &body, max_results, "custom") {
                    return Ok(formatted);
                }
                return Ok(format!(
                    "Resultados web para: {q}\n{}",
                    truncate_chars(&body, 12_000)
                ));
            }
            let url = format!("https://html.duckduckgo.com/html/?q={}", url_encode(q));
            let html = http_get_text(&url, 60_000)?;
            return format_web_results_ddg_html(q, &html, max_results);
        }
    }
}

fn format_web_results_ddg_html(query: &str, html: &str, max_results: usize) -> Result<String> {
    let mut results: Vec<String> = Vec::new();
    // Extração leve de links/resultados do HTML do DDG.
    for chunk in html.split("result__a") {
        if results.len() >= max_results {
            break;
        }
        if let Some(href_idx) = chunk.find("href=\"") {
            let rest = &chunk[href_idx + 6..];
            if let Some(end) = rest.find('"') {
                let href = rest[..end].trim();
                // título: texto após > até <
                let title = rest[end + 1..]
                    .split('>')
                    .nth(1)
                    .unwrap_or("")
                    .split('<')
                    .next()
                    .unwrap_or("")
                    .trim();
                if !href.is_empty() && !title.is_empty() && href.starts_with("http") {
                    results.push(format!("- {} ({})", title, href));
                }
            }
        }
    }
    if results.is_empty() {
        Ok(format!(
            "Nenhum resultado parseado. Query: {query}\n(Configure AORYU_WEB_SEARCH_PROVIDER=searxng|custom ou AORYU_WEB_SEARCH_URL.)\n\nTrecho bruto:\n{}",
            truncate_chars(html, 2000)
        ))
    } else {
        Ok(format!(
            "Resultados web para: {query}\n{}",
            results.join("\n")
        ))
    }
}

fn format_web_results_json(
    query: &str,
    body: &str,
    max_results: usize,
    provider: &str,
) -> Result<String> {
    let v: serde_json::Value = serde_json::from_str(body).map_err(|e| {
        AoryuError::BadRequest(format!(
            "resposta de busca não é JSON válido ({provider}): {e}"
        ))
    })?;
    // Formatos aceitos:
    // - SearxNG: { "results": [ { "title","url","content" } ] }
    // - Genérico: [ {title,url,content/snippet} ] ou { "results": [...] }
    let items = v
        .get("results")
        .and_then(|x| x.as_array())
        .or_else(|| v.as_array())
        .ok_or_else(|| {
            AoryuError::BadRequest(format!("JSON de busca sem campo results[] ({provider})"))
        })?;

    let mut out: Vec<String> = Vec::new();
    for item in items.iter().take(max_results) {
        let title = item
            .get("title")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        let url = item
            .get("url")
            .or_else(|| item.get("link"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        let content = item
            .get("content")
            .or_else(|| item.get("snippet"))
            .or_else(|| item.get("description"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        if title.is_empty() && url.is_empty() {
            continue;
        }
        let mut line = format!("- {}", if title.is_empty() { url } else { title });
        if !url.is_empty() && !title.is_empty() {
            line.push_str(&format!(" ({url})"));
        }
        if !content.is_empty() {
            line.push_str(&format!("\n  {}", truncate_chars(content, 240)));
        }
        out.push(line);
    }

    if out.is_empty() {
        return Err(AoryuError::BadRequest(format!(
            "nenhum resultado utilizável no JSON ({provider})"
        )));
    }
    Ok(format!(
        "Resultados web ({provider}) para: {query}\n{}",
        out.join("\n")
    ))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() > max_chars {
        format!("{}…", s.chars().take(max_chars).collect::<String>())
    } else {
        s.to_string()
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn http_get_text(url: &str, max_chars: usize) -> Result<String> {
    let out = Command::new("curl")
        .args(["-sSL", "--max-time", "20", "-A", "AORYU-AI/0.1", url])
        .output();
    let out = match out {
        Ok(o) if o.status.success() => o,
        Ok(o) => {
            return Err(AoryuError::Network(format!(
                "http_get falhou para {url} (curl exit {:?}): {}",
                o.status.code(),
                String::from_utf8_lossy(&o.stderr).trim()
            )))
        }
        Err(e) => {
            return Err(AoryuError::RuntimeUnavailable(format!(
                "http_get requer `curl` no PATH: {e}"
            )))
        }
    };
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    if text.chars().count() > max_chars {
        Ok(format!(
            "{}\n…[truncado em {max_chars} caracteres]",
            text.chars().take(max_chars).collect::<String>()
        ))
    } else {
        Ok(text)
    }
}

fn run_shell_command(cwd: &Path, command: &str) -> Result<String> {
    // Bloqueia encadeamentos óbvios de destruição em massa.
    let lower = command.to_ascii_lowercase();
    for bad in [
        "rm -rf /",
        "format c:",
        "del /s /q c:",
        ":(){",
        "mkfs",
        "dd if=",
    ] {
        if lower.contains(bad) {
            return Err(AoryuError::PermissionDenied(format!(
                "comando bloqueado por segurança: {command}"
            )));
        }
    }
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-Command", command]);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("bash");
        c.args(["-lc", command]);
        c
    };
    cmd.current_dir(cwd);
    let out = cmd.output()?;
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    if !err.is_empty() {
        text.push_str("\n[stderr]\n");
        text.push_str(&err);
    }
    if text.len() > 100_000 {
        text.truncate(100_000);
        text.push_str("\n…[saída truncada]");
    }
    if out.status.success() {
        Ok(text)
    } else {
        Err(AoryuError::other(format!(
            "comando falhou (exit {:?}):\n{}",
            out.status.code(),
            text
        )))
    }
}

/// Schema JSON das ferramentas (para function calling).
pub fn tool_schemas() -> Vec<Value> {
    vec![
        json!({"name":"read_file","description":"Lê um arquivo do workspace","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}),
        json!({"name":"write_file","description":"Escreve/sobrescreve um arquivo (requer aprovação; cria backup .aoryu-bak)","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}),
        json!({"name":"search_files","description":"Busca arquivos por padrão no nome/caminho","parameters":{"type":"object","properties":{"pattern":{"type":"string"}}}}),
        json!({"name":"search_text","description":"Busca texto em arquivos de código/documentação","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}),
        json!({"name":"list_dir","description":"Lista diretório do workspace","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}),
        json!({"name":"apply_patch","description":"Substitui um trecho exato em um arquivo (requer aprovação)","parameters":{"type":"object","properties":{"path":{"type":"string"},"old":{"type":"string"},"new":{"type":"string"}},"required":["path","old","new"]}}),
        json!({"name":"run_command","description":"Executa comando no workspace (requer aprovação)","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}),
        json!({"name":"git_status","description":"git status --porcelain","parameters":{"type":"object","properties":{}}}),
        json!({"name":"git_diff","description":"git diff","parameters":{"type":"object","properties":{}}}),
        json!({"name":"git_add","description":"Stage files for commit (git add)","parameters":{"type":"object","properties":{"paths":{"type":"string"}}}}),
        json!({"name":"git_commit","description":"Create a commit with the given message","parameters":{"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}}),
        json!({"name":"git_branch","description":"Create and checkout a new branch, or list branches if no name given","parameters":{"type":"object","properties":{"name":{"type":"string"}}}}),
        json!({"name":"git_log","description":"Show recent commit log","parameters":{"type":"object","properties":{"count":{"type":"integer"}}}}),
        json!({"name":"git_stash","description":"Stash or restore changes (push/pop/apply)","parameters":{"type":"object","properties":{"action":{"type":"string"}}}}),
        json!({"name":"delete_file","description":"Delete a file or directory (creates .aoryu-bak backup first)","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}),
        json!({"name":"rename_file","description":"Rename/move a file or directory","parameters":{"type":"object","properties":{"old_path":{"type":"string"},"new_path":{"type":"string"}},"required":["old_path","new_path"]}}),
        json!({"name":"copy_file","description":"Copy a file","parameters":{"type":"object","properties":{"src_path":{"type":"string"},"dst_path":{"type":"string"}},"required":["src_path","dst_path"]}}),
        json!({"name":"mkdir","description":"Create a directory (and parents)","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}),
        json!({"name":"undo_file","description":"Restaura o backup .aoryu-bak de um arquivo (requer aprovação; desfaz write/patch anterior)","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}),
        json!({"name":"read_logs","description":"Lê as últimas N linhas de um log do workspace","parameters":{"type":"object","properties":{"path":{"type":"string"},"lines":{"type":"integer"}}}}),
        json!({"name":"http_get","description":"GET HTTP/HTTPS de uma URL pública (somente leitura; requer rede externa habilitada)","parameters":{"type":"object","properties":{"url":{"type":"string"},"max_chars":{"type":"integer"}},"required":["url"]}}),
        json!({"name":"web_search","description":"Busca na web (somente leitura; requer rede externa habilitada). Providers via AORYU_WEB_SEARCH_PROVIDER=ddg|searxng|custom (searxng usa AORYU_SEARXNG_URL, custom usa AORYU_WEB_SEARCH_URL). Retorna resultados resumidos.","parameters":{"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer"}},"required":["query"]}}),
        json!({"name":"lsp_diagnostics","description":"Obtém diagnósticos (erros/warnings) de um arquivo via LSP","parameters":{"type":"object","properties":{"path":{"type":"string"},"lines":{"type":"integer"}}}}),
        json!({"name":"lsp_definition","description":"Obtém a definição/implementation de um símbolo na posição de linha/coluna","parameters":{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"},"character":{"type":"integer"}}}}),
        json!({"name":"lsp_references","description":"Obtém referências de um símbolo na posição de linha/coluna","parameters":{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"},"character":{"type":"integer"}}}}),
        json!({"name":"remember","description":"Grava um fato na memória persistente (MEMORY.md) para lembrar em todas as sessões. Use quando o usuário pedir para guardar/lembrar de algo","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}),
        json!({"name":"skydive_status","description":"Status do Skydive/computer-use (tela, cursor, sessao).","parameters":{"type":"object","properties":{}}}),
        json!({"name":"skydive_capture","description":"Captura screenshot da tela (PNG). Retorna caminho do arquivo para analise visual.","parameters":{"type":"object","properties":{"out":{"type":"string"},"monitor":{"type":"integer"}}}}),
        json!({"name":"skydive_windows","description":"Lista janelas abertas no Windows (id, processo, titulo).","parameters":{"type":"object","properties":{}}}),
        json!({"name":"skydive_mouse_move","description":"Move mouse para coordenada absoluta x,y.","parameters":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"]}}),
        json!({"name":"skydive_click","description":"Clique de mouse.","parameters":{"type":"object","properties":{"button":{"type":"string","description":"left|right|middle"}}}}),
        json!({"name":"skydive_type","description":"Digita texto no app em foco.","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}),
        json!({"name":"skydive_key","description":"Pressiona tecla (Enter, Tab, Esc, etc).","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}),
        json!({"name":"skydive_scroll","description":"Scroll do mouse (amount negativo sobe, positivo desce).","parameters":{"type":"object","properties":{"amount":{"type":"integer"}},"required":["amount"]}}),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn path_traversal_blocked() {
        let ctx = ToolContext::new(PathBuf::from("/tmp/aoryu-test-ws"));
        assert!(ctx.resolve_in_workspace("../secret.txt").is_err());
        assert!(ctx.resolve_in_workspace("/etc/passwd").is_err());
        // O strip de "/workspace/" não abre brecha: ".." continua bloqueado.
        assert!(ctx
            .resolve_in_workspace("/workspace/../secret.txt")
            .is_err());
    }

    #[test]
    fn workspace_prefix_maps_to_root() {
        let ctx = ToolContext::new(PathBuf::from("/tmp/aoryu-test-ws"));
        let p = ctx.resolve_in_workspace("/workspace/Cargo.toml").unwrap();
        assert!(p.ends_with("Cargo.toml"));
        assert!(
            p.to_string_lossy().contains("aoryu-test-ws"),
            "deveria cair na raiz: {p:?}"
        );
    }

    #[test]
    fn absolute_path_inside_workspace_allowed() {
        let dir = std::env::temp_dir().join("aoryu-tool-abs-test");
        fs::create_dir_all(&dir).unwrap();
        let ctx = ToolContext::new(dir.clone());
        // Caminho absoluto dentro do workspace deve ser aceito (bug report).
        let abs = dir
            .join("projects")
            .join("ultra-ocean")
            .join("public")
            .join("index.html");
        let resolved = ctx.resolve_in_workspace(&abs.to_string_lossy()).unwrap();
        assert!(resolved
            .to_string_lossy()
            .to_lowercase()
            .ends_with("index.html"));
        // Caminho absoluto fora do workspace deve ser bloqueado.
        let outside = if cfg!(windows) {
            r"C:\Windows\System32\evil.txt"
        } else {
            "/etc/passwd"
        };
        assert!(ctx.resolve_in_workspace(outside).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn absolute_path_traversal_blocked() {
        let dir = std::env::temp_dir().join("aoryu-tool-abs-trav-test");
        fs::create_dir_all(&dir).unwrap();
        let ctx = ToolContext::new(dir.clone());
        // Tentativa de escapar via ".." em caminho absoluto.
        let evil = dir.join("..").join("escaped.txt");
        assert!(ctx.resolve_in_workspace(&evil.to_string_lossy()).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_write_roundtrip_with_approval() {
        let dir = std::env::temp_dir().join("aoryu-tool-test");
        fs::create_dir_all(&dir).unwrap();
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approver = Some(std::sync::Arc::new(|_| true));
        let engine = ToolEngine;
        let r = engine.execute(
            &ctx,
            "write_file",
            &json!({"path":"ola.txt","content":"mundo"}),
        );
        assert!(r.success, "{}", r.error.unwrap_or_default());
        let r2 = engine.execute(&ctx, "read_file", &json!({"path":"ola.txt"}));
        assert!(r2.success);
        assert!(r2.output.contains("mundo"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn undo_restores_backup() {
        let dir = std::env::temp_dir().join("aoryu-tool-undo-test");
        fs::create_dir_all(&dir).unwrap();
        let mut ctx = ToolContext::new(dir.clone());
        ctx.approver = Some(std::sync::Arc::new(|_| true));
        let engine = ToolEngine;
        assert!(
            engine
                .execute(&ctx, "write_file", &json!({"path":"a.txt","content":"v1"}))
                .success
        );
        assert!(
            engine
                .execute(&ctx, "write_file", &json!({"path":"a.txt","content":"v2"}))
                .success
        );
        let r = engine.execute(&ctx, "undo_file", &json!({"path":"a.txt"}));
        assert!(r.success, "{}", r.error.unwrap_or_default());
        let back = engine.execute(&ctx, "read_file", &json!({"path":"a.txt"}));
        assert!(
            back.output.contains("v1"),
            "undo não restaurou: {}",
            back.output
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_get_blocked_without_network_flag() {
        let ctx = ToolContext::new(PathBuf::from("/tmp"));
        let r = ToolEngine.execute(&ctx, "http_get", &json!({"url":"https://example.com"}));
        assert!(!r.success);
    }

    #[test]
    fn destructive_without_approval_is_denied() {
        let ctx = ToolContext::new(PathBuf::from("/tmp"));
        let engine = ToolEngine;
        let r = engine.execute(&ctx, "write_file", &json!({"path":"x.txt","content":"y"}));
        assert!(!r.success);
    }
}
