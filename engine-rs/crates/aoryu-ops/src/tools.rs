//! Ferramentas do sistema/usuário acessíveis ao agente — Windows, Linux e macOS.
//!
//! Filosofia de segurança:
//! - Tudo roda via comandos do SO (`open`, `xdg-open`, `start`, `osascript`...)
//!   ou via CLIs externas configuráveis por variável de ambiente
//!   (`AORYU_SPOTIFY_CMD`, `AORYU_MAIL_CMD`, `AORYU_LINKEDIN_CMD`, ...).
//! - Ações externas irreversíveis (publicar, enviar e-mail) exigem
//!   `confirm=true` explícito do chamador; sem confirmação, retornam
//!   `NeedsConfirmation` e nada é executado.
//! - `dry_run` global: registra a intenção sem executar (ideal para testes).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool: String,
    pub ok: bool,
    pub output: String,
    /// true quando nada foi executado porque faltou confirmação explícita.
    pub needs_confirmation: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ToolError {
    NotConfigured(String),
    NeedsConfirmation(String),
    CommandFailed(String),
    InvalidInput(String),
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolError::NotConfigured(m) => write!(f, "não configurado: {m}"),
            ToolError::NeedsConfirmation(m) => write!(f, "confirmação necessária: {m}"),
            ToolError::CommandFailed(m) => write!(f, "comando falhou: {m}"),
            ToolError::InvalidInput(m) => write!(f, "entrada inválida: {m}"),
        }
    }
}
impl std::error::Error for ToolError {}

/// Executa um comando externo simples (sem shell) com timeout aproximado via espera.
/// Retorna stdout+stderr combinados (limitados a 8 KiB para não inflar contexto).
fn run_cmd(program: &str, args: &[&str], stdin_data: Option<&str>, envs: &[(&str, &str)]) -> Result<String, ToolError> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if stdin_data.is_some() { Stdio::piped() } else { Stdio::null() });
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| ToolError::CommandFailed(format!("não consegui iniciar '{program}': {e}")))?;
    if let Some(data) = stdin_data {
        use std::io::Write;
        if let Some(mut si) = child.stdin.take() {
            let _ = si.write_all(data.as_bytes());
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| ToolError::CommandFailed(format!("'{program}' falhou: {e}")))?;
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).to_string();
        if !err.trim().is_empty() {
            text.push_str(&err);
        }
        return Err(ToolError::CommandFailed(format!("{program} saiu com erro: {}", text.trim())));
    }
    if text.len() > 8192 {
        text.truncate(8192);
        text.push_str("\n…[truncado]");
    }
    Ok(text)
}

/// Roda um comando externo configurado por env (ex.: AORYU_SPOTIFY_CMD),
/// com o payload em stdin. Suporta placeholder `{}` no comando.
fn run_external(var: &str, payload: &str, placeholder: Option<&str>, envs: &[(&str, &str)]) -> Result<String, ToolError> {
    let cmd_line = std::env::var(var).map_err(|_| ToolError::NotConfigured(format!("defina {var}")))?;
    if cmd_line.trim().is_empty() {
        return Err(ToolError::NotConfigured(format!("{var} está vazia")));
    }
    let line = match placeholder {
        Some(p) => cmd_line.replace("{}", p),
        None => cmd_line.clone(),
    };
    #[cfg(windows)]
    let (prog, pre_args): (&str, Vec<&str>) = ("cmd", vec!["/C"]);
    #[cfg(not(windows))]
    let (prog, pre_args): (&str, Vec<&str>) = ("sh", vec!["-c"]);
    let mut args: Vec<&str> = pre_args;
    let line_ref = line.clone();
    args.push(&line_ref);
    run_cmd(prog, &args, Some(payload), envs)
}

pub trait Tool {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn run(&self, args: &HashMap<String, String>) -> Result<ToolResult, ToolError>;
}

#[derive(Debug, Clone, Default)]
pub struct ToolRegistry {
    pub dry_run: bool,
}

impl ToolRegistry {
    pub fn new(dry_run: bool) -> Self {
        ToolRegistry { dry_run }
    }

    fn ok(&self, tool: &str, output: String) -> Result<ToolResult, ToolError> {
        Ok(ToolResult {
            tool: tool.to_string(),
            ok: true,
            output,
            needs_confirmation: false,
            dry_run: self.dry_run,
        })
    }

    /// Exige confirmação explícita para ações externas (postar/enviar).
    fn gate(&self, tool: &str, args: &HashMap<String, String>, what: &str) -> Result<Option<ToolResult>, ToolError> {
        let confirmed = args.get("confirm").map(|v| v == "true" || v == "1" || v == "yes").unwrap_or(false);
        if self.dry_run {
            return Ok(Some(ToolResult {
                tool: tool.to_string(),
                ok: true,
                output: format!("[dry-run] nada foi executado: {what}"),
                needs_confirmation: false,
                dry_run: true,
            }));
        }
        if !confirmed {
            return Err(ToolError::NeedsConfirmation(format!(
                "{what}. Passe confirm=true para executar."
            )));
        }
        Ok(None)
    }

    // ---------- Navegador / busca ----------
    pub fn open_url(&self, url: &str) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("open_url", format!("[dry-run] abriria {url}"));
        }
        let out = open_with_os(url)?;
        self.ok("open_url", format!("aberto: {url}\n{out}"))
    }

    pub fn web_search(&self, query: &str) -> Result<ToolResult, ToolError> {
        if query.trim().is_empty() {
            return Err(ToolError::InvalidInput("query vazia".into()));
        }
        // Se houver AORYU_SEARCH_CMD, usa-o; senão abre a busca no navegador padrão.
        if std::env::var("AORYU_SEARCH_CMD").is_ok() {
            let out = run_external("AORYU_SEARCH_CMD", query, Some(query), &[])?;
            return self.ok("web_search", out);
        }
        let url = format!("https://duckduckgo.com/html/?q={}", urlencode(query));
        if self.dry_run {
            return self.ok("web_search", format!("[dry-run] buscaria: {url}"));
        }
        let out = open_with_os(&url)?;
        self.ok("web_search", format!("busca aberta no navegador: {url}\n{out}"))
    }

    // ---------- Apps ----------
    pub fn open_app(&self, app: &str) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("open_app", format!("[dry-run] abriria o app '{app}'"));
        }
        let out = launch_app(app)?;
        self.ok("open_app", format!("app iniciado: {app}\n{out}"))
    }

    // ---------- Spotify ----------
    pub fn spotify(&self, action: &str, query: &str) -> Result<ToolResult, ToolError> {
        let payload = format!("{action}\n{query}");
        if self.dry_run {
            return self.ok("spotify", format!("[dry-run] spotify {action} {query}"));
        }
        match run_external("AORYU_SPOTIFY_CMD", &payload, Some(query), &[("AORYU_SPOTIFY_ACTION", action)]) {
            Ok(out) => self.ok("spotify", out),
            Err(ToolError::NotConfigured(_)) => {
                // Fallback: abre o Spotify Web já com a busca/ação.
                let url = if query.is_empty() {
                    "https://open.spotify.com/".to_string()
                } else {
                    format!("https://open.spotify.com/search/{}", urlencode(query))
                };
                let out = open_with_os(&url)?;
                self.ok("spotify", format!("Spotify Web aberto ({action}): {url}\n{out}"))
            }
            Err(e) => Err(e),
        }
    }

    // ---------- E-mail ----------
    pub fn read_email(&self, folder: &str, limit: usize) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("read_email", format!("[dry-run] leria {limit} e-mails de '{folder}'"));
        }
        let payload = format!("{folder}\n{limit}");
        let out = run_external("AORYU_MAIL_CMD", &payload, None, &[("AORYU_MAIL_ACTION", "list")])?;
        self.ok("read_email", out)
    }

    pub fn send_email(&self, to: &str, subject: &str, body: &str, args: &HashMap<String, String>) -> Result<ToolResult, ToolError> {
        if let Some(r) = self.gate("send_email", args, format!("enviar e-mail para {to} com assunto '{subject}'").as_str())? {
            return Ok(r);
        }
        let payload = format!("to={to}\nsubject={subject}\n\n{body}");
        let out = run_external("AORYU_MAIL_CMD", &payload, None, &[("AORYU_MAIL_ACTION", "send")])?;
        self.ok("send_email", format!("e-mail enviado para {to}\n{out}"))
    }

    // ---------- LinkedIn ----------
    pub fn linkedin_post(&self, text: &str, args: &HashMap<String, String>) -> Result<ToolResult, ToolError> {
        if let Some(r) = self.gate("linkedin_post", args, "publicar post no LinkedIn")? {
            return Ok(r);
        }
        let out = run_external("AORYU_LINKEDIN_CMD", text, None, &[])?;
        self.ok("linkedin_post", format!("post publicado\n{out}"))
    }

    pub fn linkedin_open(&self) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("linkedin_open", "[dry-run] abriria o LinkedIn".into());
        }
        let out = open_with_os("https://www.linkedin.com/feed/")?;
        self.ok("linkedin_open", format!("LinkedIn aberto\n{out}"))
    }

    // ---------- Áudio / vídeo ----------
    pub fn media_edit(&self, operation: &str, input: &str, output: &str, extra_args: &str) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("media_edit", format!("[dry-run] ffmpeg {operation} {input} -> {output} {extra_args}"));
        }
        // Usa ffmpeg do PATH quando disponível.
        let mut args: Vec<String> = Vec::new();
        match operation {
            "trim" => args.extend(["-ss".into(), extra_args.into(), "-i".into(), input.into(), "-t".into(), "60".into(), "-c".into(), "copy".into(), output.into()]),
            "extract_audio" => args.extend(["-i".into(), input.into(), "-vn".into(), "-codec:a".into(), "libmp3lame".into(), "-q:a".into(), "2".into(), output.into()]),
            "convert" => args.extend(["-i".into(), input.into(), output.into()]),
            "thumbnail" => args.extend(["-ss".into(), extra_args.into(), "-i".into(), input.into(), "-frames:v".into(), "1".into(), output.into()]),
            "compress" => args.extend(["-i".into(), input.into(), "-crf".into(), "28".into(), "-preset".into(), "fast".into(), output.into()]),
            other => return Err(ToolError::InvalidInput(format!("operação de mídia desconhecida: {other}"))),
        }
        let arg_refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let out = run_cmd("ffmpeg", &arg_refs, None, &[])?;
        self.ok("media_edit", format!("ok: {output}\n{out}"))
    }

    pub fn tts(&self, text: &str, out: &str) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("tts", format!("[dry-run] TTS de {} caracteres -> {out}", text.chars().count()));
        }
        let bytes_out = run_external("AORYU_TTS_CMD", text, None, &[])?;
        std::fs::write(out, bytes_out.as_bytes()).map_err(|e| ToolError::CommandFailed(format!("não consegui escrever {out}: {e}")))?;
        self.ok("tts", format!("áudio escrito em {out}"))
    }

    pub fn transcribe(&self, file: &str, lang: &str) -> Result<ToolResult, ToolError> {
        if self.dry_run {
            return self.ok("transcribe", format!("[dry-run] transcreveria {file} (lang={lang})"));
        }
        let out = run_external("AORYU_WHISPER_CMD", file, Some(file), &[("AORYU_LANG", lang)])?;
        self.ok("transcribe", out)
    }

    // ---------- Detecção de navegador/apps + serviços logados ----------
    /// Detecta navegadores instalados/abertos e apps conhecidos (JSON no output).
    pub fn detect_env(&self) -> Result<ToolResult, ToolError> {
        let report = crate::browser::env_report();
        let json = serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string());
        self.ok("detect_env", json)
    }

    /// Abre um serviço (gmail/youtube/onedrive/outlook/spotify/linkedin/github/drive)
    /// no navegador já aberto/logado, com busca opcional dentro do serviço.
    pub fn open_service(&self, service: &str, query: &str) -> Result<ToolResult, ToolError> {
        match crate::browser::open_service(service, query, self.dry_run) {
            Ok((url, browser)) => {
                let b = browser.unwrap_or_else(|| "navegador padrão".to_string());
                if self.dry_run {
                    self.ok("open_service", format!("[dry-run] abriria {url} em {b} (sessão logada do navegador)"))
                } else {
                    self.ok("open_service", format!("aberto: {url} em {b} (sessão logada do navegador)"))
                }
            }
            Err(e) => Err(ToolError::InvalidInput(e)),
        }
    }

    /// Atalho OneDrive/SkyDrive (o usuário chamou de SkyDrive).
    pub fn open_onedrive(&self, query: &str) -> Result<ToolResult, ToolError> {
        self.open_service("onedrive", query)
    }

    /// Atalho Gmail com busca na caixa de entrada já logada.
    pub fn open_gmail(&self, query: &str) -> Result<ToolResult, ToolError> {
        self.open_service("gmail", query)
    }

    /// Atalho YouTube com busca.
    pub fn open_youtube(&self, query: &str) -> Result<ToolResult, ToolError> {
        self.open_service("youtube", query)
    }

    /// Despacho genérico por nome (útil para o loop de agentes).
    pub fn dispatch(&self, tool: &str, args: &HashMap<String, String>) -> Result<ToolResult, ToolError> {
        let get = |k: &str| args.get(k).cloned().unwrap_or_default();
        match tool {
            "open_url" => self.open_url(&get("url")),
            "web_search" => self.web_search(&get("query")),
            "open_app" => self.open_app(&get("app")),
            "spotify" => self.spotify(&get("action"), &get("query")),
            "read_email" => self.read_email(&get("folder"), get("limit").parse().unwrap_or(10)),
            "send_email" => self.send_email(&get("to"), &get("subject"), &get("body"), args),
            "linkedin_post" => self.linkedin_post(&get("text"), args),
            "linkedin_open" => self.linkedin_open(),
            "media_edit" => self.media_edit(&get("operation"), &get("input"), &get("output"), &get("extra_args")),
            "tts" => self.tts(&get("text"), &get("output")),
            "transcribe" => self.transcribe(&get("file"), &get("lang")),
            "detect_env" => self.detect_env(),
            "open_service" => self.open_service(&get("service"), &get("query")),
            "open_onedrive" | "open_skydrive" => self.open_onedrive(&get("query")),
            "open_gmail" => self.open_gmail(&get("query")),
            "open_youtube" => self.open_youtube(&get("query")),
            other => Err(ToolError::InvalidInput(format!("ferramenta desconhecida: {other}"))),
        }
    }

    pub fn tool_names(&self) -> Vec<&'static str> {
        vec![
            "open_url", "web_search", "open_app", "spotify", "read_email", "send_email",
            "linkedin_post", "linkedin_open", "media_edit", "tts", "transcribe",
            "detect_env", "open_service", "open_onedrive", "open_skydrive", "open_gmail", "open_youtube",
        ]
    }
}

pub fn default_registry() -> ToolRegistry {
    ToolRegistry::new(false)
}

/// Abre uma URL com o navegador padrão do SO (Windows: cmd start, macOS: open, Linux: xdg-open).
pub fn open_url_with_os(target: &str) -> Result<String, ToolError> {
    open_with_os(target)
}

fn open_with_os(target: &str) -> Result<String, ToolError> {
    #[cfg(target_os = "windows")]
    {
        run_cmd("cmd", &["/C", "start", "", target], None, &[])
    }
    #[cfg(target_os = "macos")]
    {
        run_cmd("open", &[target], None, &[])
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        run_cmd("xdg-open", &[target], None, &[])
    }
}

fn launch_app(app: &str) -> Result<String, ToolError> {
    if app.trim().is_empty() {
        return Err(ToolError::InvalidInput("app vazio".into()));
    }
    #[cfg(target_os = "windows")]
    {
        run_cmd("cmd", &["/C", "start", "", app], None, &[])
    }
    #[cfg(target_os = "macos")]
    {
        run_cmd("open", &["-a", app], None, &[])
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        run_cmd(app, &[], None, &[])
    }
}

pub fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dry_run_never_executes() {
        let reg = ToolRegistry::new(true);
        let mut args = HashMap::new();
        args.insert("to".to_string(), "alguem@exemplo.com".to_string());
        args.insert("subject".to_string(), "oi".to_string());
        args.insert("body".to_string(), "teste".to_string());
        let r = reg.send_email("alguem@exemplo.com", "oi", "teste", &args).unwrap();
        assert!(r.dry_run);
        assert!(r.output.contains("dry-run"));
    }
    #[test]
    fn needs_confirmation_without_confirm() {
        let reg = ToolRegistry::new(false);
        let args: HashMap<String, String> = HashMap::new();
        let r = reg.linkedin_post("olá mundo", &args);
        assert!(matches!(r, Err(ToolError::NeedsConfirmation(_))));
    }
    #[test]
    fn urlencode_works() {
        assert_eq!(urlencode("a b&c"), "a%20b%26c");
    }
}
