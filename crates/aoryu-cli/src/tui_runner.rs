//! Worker de tasks da TUI — sobre o **loop único** do agente.
//!
//! Roda em thread própria com runtime Tokio. Recebe `UiCommand` (submit,
//! steer, cancel, aprovação, shutdown) e publica `TuiEvent` (streaming de
//! pensamento e texto, ferramentas, pedidos de permissão, diffs/git, uso,
//! fim da task).
//!
//! Desde a unificação (Fase 0/1 do plano fundido), a TUI usa o mesmo
//! `run_agent_loop` da CLI/daemon — correções de comportamento valem para
//! os três. Diferenças específicas da TUI ficam aqui:
//! - **Aprovação inline**: ferramentas destrutivas pedem permissão ao usuário
//!   (`ApprovalRequested` → caixa y/n/always na tela). O callback do
//!   `ToolContext` bloqueia a thread do loop até a resposta — seguro porque
//!   o loop roda no worker, nunca na thread da UI.
//! - **Steer**: interrompe a geração atual (cancel cooperativo do stream) e
//!   reinicia o turno com a instrução nova prependida ao prompt.
//! - **Streaming real**: o executor usa `chat_stream_cb` do gateway e publica
//!   `Thinking`/`Text` em tempo real; adaptadores sem SSE caem para `chat`.

use crate::{
    auto_start_runtime, endpoint_healthy, parse_host_from_base_url, parse_port_from_base_url,
};
use aoryu_agent::agents::AgentRegistry;
use aoryu_agent::r#loop::{run_agent_loop, tool_detail, AgentMode, ChatExecutor};
use aoryu_agent::tools::ToolContext;
use aoryu_core::{
    AoryuConfig, AoryuError, ChatMessage, ChatRequest, ChatResponse, ProviderInstance, StreamEvent,
};
use aoryu_providers::catalog::ModelCatalog;
use aoryu_providers::credentials::CredentialManager;
use aoryu_providers::gateway::ApiGateway;
use aoryu_tui::{AgentRunView, ApprovalDecision, McpToolView, SubmitRequest, TuiEvent, UiCommand};
use std::collections::{HashMap, HashSet};
use std::io::Read as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_TOOL_OUTPUT_CHARS: usize = 20_000;
const MAX_DIFF_CHARS: usize = 120_000;
/// Memória da conversa da TUI: teto de mensagens e de caracteres.
const MAX_CONV_MESSAGES: usize = 40;
const MAX_CONV_CHARS: usize = 48_000;
fn detect_model_from_base_url(base: &str) -> Option<String> {
    let (host, port) = if let Some(p) = parse_port_from_base_url(base) {
        (parse_host_from_base_url(base), p)
    } else {
        return None;
    };
    let addr: std::net::SocketAddr = format!("{}:{}", host, port).parse().ok()?;
    let mut stream =
        std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(800)).ok()?;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(800)));
    use std::io::{Read, Write};
    let req = format!("GET /v1/models HTTP/1.0\r\nHost: {}\r\n\r\n", host);
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = [0u8; 8192];
    let n = stream.read(&mut buf).ok()?;
    let body = String::from_utf8_lossy(&buf[..n]);
    for marker in ["\"id\":\"", "\"id\": \""] {
        if let Some(i) = body.find(marker) {
            let rest = &body[i + marker.len()..];
            if let Some(j) = rest.find('"') {
                let id = rest[..j].trim().to_string();
                if !id.is_empty() {
                    return Some(id);
                }
            }
        }
    }
    None
}

/// Tempo máximo esperando a decisão de permissão do usuário.
const APPROVAL_TIMEOUT: Duration = Duration::from_secs(300);

struct Control {
    task_id: u64,
    /// Cancelamento definitivo da task (comando Cancel / Ctrl+C na TUI).
    cancel: Arc<AtomicBool>,
    /// Interrompe a chamada de streaming atual (cancel ou steer).
    abort: Arc<AtomicBool>,
    /// Novo direcionamento pendente (sobrescreve a instrução anterior).
    steer: Mutex<Option<String>>,
    /// Canal de respostas de permissão: id → decisão.
    approvals: Arc<Mutex<std::collections::HashMap<u64, ApprovalDecision>>>,
    next_approval_id: AtomicU64,
    /// Ferramentas liberadas com "sempre permitir" nesta sessão.
    always_allowed: Arc<Mutex<HashSet<String>>>,
}

impl Control {
    fn new(task_id: u64) -> Self {
        Self {
            task_id,
            cancel: Arc::new(AtomicBool::new(false)),
            abort: Arc::new(AtomicBool::new(false)),
            steer: Mutex::new(None),
            approvals: Arc::new(Mutex::new(std::collections::HashMap::new())),
            next_approval_id: AtomicU64::new(1),
            always_allowed: Arc::new(Mutex::new(HashSet::new())),
        }
    }
    fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    fn take_steer(&self) -> Option<String> {
        self.steer.lock().ok().and_then(|mut g| g.take())
    }
    fn answer_approval(&self, id: u64, decision: ApprovalDecision) {
        if let Ok(mut g) = self.approvals.lock() {
            g.insert(id, decision);
        }
    }
}

/// Executor do loop único com streaming real via gateway.
/// Publica thinking/texto em tempo real como `TuiEvent` e respeita o
/// cancelamento cooperativo (`abort`) durante a geração.
struct StreamingExecutor {
    gateway: ApiGateway,
    instance: ProviderInstance,
    task_id: u64,
    events: Sender<TuiEvent>,
    abort: Arc<AtomicBool>,
    text_started: AtomicBool,
}

#[async_trait::async_trait]
impl ChatExecutor for StreamingExecutor {
    async fn chat(&self, req: &ChatRequest) -> aoryu_core::Result<ChatResponse> {
        // Fallback não-streaming (também usado se o adaptador não suporta SSE).
        let resp = self.gateway.chat(&self.instance, req).await?;
        if !resp.text.is_empty() {
            let _ = self.events.send(TuiEvent::Text {
                task_id: self.task_id,
                text: resp.text.clone(),
            });
        }
        Ok(resp)
    }

    async fn chat_stream(
        &self,
        req: &ChatRequest,
        _cancel: &AtomicBool,
        on_delta: &(dyn Fn(StreamEvent) -> bool + Send + Sync),
    ) -> aoryu_core::Result<ChatResponse> {
        let events = self.events.clone();
        let task_id = self.task_id;
        let abort = self.abort.clone();
        let started = &self.text_started;
        let forward = move |ev: StreamEvent| -> bool {
            if abort.load(Ordering::Relaxed) {
                return false;
            }
            match &ev {
                StreamEvent::ThinkingDelta { text } if !text.is_empty() => {
                    let _ = events.send(TuiEvent::Thinking {
                        task_id,
                        text: text.clone(),
                    });
                }
                StreamEvent::TextDelta { text } if !text.is_empty() => {
                    if !started.swap(true, Ordering::Relaxed) {
                        let _ = events.send(TuiEvent::Stage {
                            task_id,
                            stage: "Gerando".into(),
                        });
                    }
                    let _ = events.send(TuiEvent::Text {
                        task_id,
                        text: text.clone(),
                    });
                }
                StreamEvent::Error { message } => {
                    let _ = events.send(TuiEvent::Stage {
                        task_id,
                        stage: format!("Erro: {message}"),
                    });
                }
                _ => {}
            }
            on_delta(ev)
        };
        match self
            .gateway
            .chat_stream_cb(&self.instance, req, &self.abort, &forward)
            .await
        {
            Ok(resp) => Ok(resp),
            Err(AoryuError::UnsupportedCapability(_)) => self.chat(req).await,
            Err(e) => Err(e),
        }
    }
}

/// Inicia a thread do worker. Devolve o handle para encerrar no shutdown.
pub fn spawn_worker(
    cfg: AoryuConfig,
    commands: Receiver<UiCommand>,
    events: Sender<TuiEvent>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                let _ = events.send(TuiEvent::TaskDone {
                    task_id: 0,
                    ok: false,
                    text: String::new(),
                    error: Some(format!("falha ao iniciar runtime: {e}")),
                    steps: 0,
                });
                return;
            }
        };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<u64>();
        let mut active: Option<Arc<Control>> = None;
        // Skill .md ativa (definida por /skills <nome> na TUI).
        let mut active_skill: Option<String> = None;
        // Modelo ativo trocado na TUI (/model, /use).
        let mut active_model: Option<String> = None;
        // Memória multi-turno da sessão TUI (sem a mensagem de system).
        let conversation: Arc<Mutex<Vec<ChatMessage>>> = Arc::new(Mutex::new(Vec::new()));
        // Cancelamento de subagentes/times da TUI: run_id -> flag; team_id -> flags.
        let agent_cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let team_cancels: Arc<Mutex<HashMap<u64, Vec<Arc<AtomicBool>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        loop {
            while let Ok(done_id) = done_rx.try_recv() {
                if active.as_ref().map(|c| c.task_id) == Some(done_id) {
                    active = None;
                }
            }
            let cmd = if active.is_some() {
                match commands.recv_timeout(Duration::from_millis(25)) {
                    Ok(c) => c,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match commands.recv() {
                    Ok(c) => c,
                    Err(_) => break,
                }
            };
            match cmd {
                UiCommand::SetSkill(name) => {
                    active_skill = name;
                }
                UiCommand::SetModel(model) => {
                    active_model = model;
                }
                UiCommand::Submit(req) => {
                    if active.is_some() {
                        let _ = events.send(TuiEvent::TaskDone {
                            task_id: req.task_id,
                            ok: false,
                            text: String::new(),
                            error: Some("worker já está executando outra task".into()),
                            steps: 0,
                        });
                        continue;
                    }
                    let ctrl = Arc::new(Control::new(req.task_id));
                    active = Some(ctrl.clone());
                    let cfg2 = cfg.clone();
                    let ev = events.clone();
                    let dt = done_tx.clone();
                    let tid = req.task_id;
                    let conv = conversation.clone();
                    let skill = active_skill.clone();
                    let model = active_model.clone();
                    rt.spawn(async move {
                        run_task(cfg2, req, ctrl, ev, conv, skill, model).await;
                        let _ = dt.send(tid);
                    });
                }
                UiCommand::Steer { task_id, text } => {
                    let accepted = match &active {
                        Some(c) if c.task_id == task_id => {
                            if let Ok(mut g) = c.steer.lock() {
                                *g = Some(text);
                            }
                            c.abort.store(true, Ordering::Relaxed);
                            true
                        }
                        _ => false,
                    };
                    let _ = events.send(TuiEvent::Steered { task_id, accepted });
                }
                UiCommand::Cancel { task_id } => {
                    if let Some(c) = &active {
                        if c.task_id == task_id {
                            c.cancel.store(true, Ordering::Relaxed);
                            c.abort.store(true, Ordering::Relaxed);
                        }
                    }
                }
                UiCommand::ApprovalDecision { id, decision } => {
                    if let Some(c) = &active {
                        c.answer_approval(id, decision);
                    }
                }
                UiCommand::ClearHistory | UiCommand::NewSession => {
                    if let Ok(mut conv) = conversation.lock() {
                        conv.clear();
                    }
                }
                UiCommand::ResetSession => {
                    if let Ok(mut conv) = conversation.lock() {
                        conv.clear();
                    }
                    active_skill = None;
                }
                UiCommand::CompactContext => {
                    if let Ok(mut conv) = conversation.lock() {
                        const MAX_COMPACT: usize = 10;
                        if conv.len() > MAX_COMPACT {
                            let start = conv.len() - MAX_COMPACT;
                            conv.drain(0..start);
                        }
                    }
                }
                UiCommand::Shell { command } => {
                    let ev = events.clone();
                    rt.spawn_blocking(move || {
                        let started = std::time::Instant::now();
                        let (output, ok) = run_user_shell(&command);
                        let _ = ev.send(TuiEvent::ShellOutput {
                            command,
                            output,
                            ok,
                            duration_ms: started.elapsed().as_millis() as u64,
                        });
                    });
                }
                UiCommand::SwitchSession { id } => match aoryu_core::session::load(&id) {
                    Ok(sess) => {
                        let msgs: Vec<(String, String)> = sess
                            .messages
                            .iter()
                            .map(|m| {
                                let role = match m.role {
                                    aoryu_core::Role::User => "user".to_string(),
                                    aoryu_core::Role::Assistant => "agent".to_string(),
                                    aoryu_core::Role::System => "system".to_string(),
                                    _ => "system".to_string(),
                                };
                                (role, m.content.clone())
                            })
                            .collect();
                        if let Ok(mut conv) = conversation.lock() {
                            *conv = sess.messages.clone();
                            trim_conversation(&mut conv);
                        }
                        let _ = events.send(TuiEvent::SessionSwitched {
                            id: sess.id.clone(),
                            title: sess.title.clone(),
                            messages: msgs,
                        });
                    }
                    Err(e) => {
                        let _ = events.send(TuiEvent::Stage {
                            task_id: 0,
                            stage: format!("Falha ao trocar de sessão: {e}"),
                        });
                    }
                },
                UiCommand::RunTeam {
                    team_id,
                    prompt,
                    agents,
                    mode,
                } => {
                    let cfg2 = cfg.clone();
                    let ev = events.clone();
                    let ac = agent_cancels.clone();
                    let tc = team_cancels.clone();
                    let mdl = active_model.clone();
                    rt.spawn(async move {
                        run_team_task(cfg2, team_id, prompt, agents, mode, ev, ac, tc, mdl).await;
                    });
                }
                UiCommand::RunAgent {
                    team_id,
                    agent_id,
                    prompt,
                    mode,
                } => {
                    let cfg2 = cfg.clone();
                    let ev = events.clone();
                    let ac = agent_cancels.clone();
                    let tc = team_cancels.clone();
                    let mdl = active_model.clone();
                    rt.spawn(async move {
                        run_team_task(cfg2, team_id, prompt, vec![agent_id], mode, ev, ac, tc, mdl)
                            .await;
                    });
                }
                UiCommand::CancelAgent { run_id } => {
                    let mut hit = false;
                    if let Ok(g) = agent_cancels.lock() {
                        for (rid, flag) in g.iter() {
                            if rid == &run_id || rid.starts_with(&run_id) {
                                flag.store(true, Ordering::Relaxed);
                                hit = true;
                            }
                        }
                    }
                    let _ = aoryu_core::agent_runs::request_cancel(&run_id);
                    let _ = events.send(TuiEvent::Stage {
                        task_id: 0,
                        stage: format!(
                            "Cancelamento do agente {run_id}: {}",
                            if hit { "solicitado" } else { "registrado" }
                        ),
                    });
                }
                UiCommand::CancelTeam { team_id } => {
                    if let Ok(g) = team_cancels.lock() {
                        if let Some(flags) = g.get(&team_id) {
                            for f in flags {
                                f.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    let _ = events.send(TuiEvent::Stage {
                        task_id: 0,
                        stage: format!("Cancelamento do time #{team_id} solicitado"),
                    });
                }
                UiCommand::McpListTools { server, command } => {
                    let ev = events.clone();
                    rt.spawn_blocking(move || {
                        let (tools, error) = match aoryu_agent::mcp::McpClient::start(&command) {
                            Ok((mut client, _init)) => match client.list_tools() {
                                Ok(v) => {
                                    let mut out = Vec::new();
                                    if let Some(arr) = v.get("tools").and_then(|t| t.as_array()) {
                                        for t in arr {
                                            out.push(McpToolView {
                                                name: t
                                                    .get("name")
                                                    .and_then(|x| x.as_str())
                                                    .unwrap_or("")
                                                    .to_string(),
                                                description: t
                                                    .get("description")
                                                    .and_then(|x| x.as_str())
                                                    .unwrap_or("")
                                                    .to_string(),
                                            });
                                        }
                                    }
                                    (out, None)
                                }
                                Err(e) => (Vec::new(), Some(e.to_string())),
                            },
                            Err(e) => (Vec::new(), Some(e.to_string())),
                        };
                        let _ = ev.send(TuiEvent::McpTools {
                            server,
                            tools,
                            error,
                        });
                    });
                }
                UiCommand::PersistLastSession { id } => {
                    let mut c = cfg.clone();
                    c.interface.last_session_id = id;
                    let _ = c.save();
                }
                UiCommand::SetTheme { .. } => {
                    // Tema e puramente visual: vive na thread da UI (TuiState).
                }
                UiCommand::EditInEditor { .. } => {
                    // Editor externo roda na thread da UI (alternate screen).
                }
                UiCommand::Shutdown => break,
            }
        }
        drop(rt);
    })
}

/// Executa um shell pedido explicitamente pelo usuário (`!cmd` / `/shell`)
/// com timeout de 30 s e saída limitada. Nunca é chamado automaticamente.
fn run_user_shell(command: &str) -> (String, bool) {
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", command]);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "sh".to_string());
        let mut c = Command::new(shell);
        c.args(["-lc", command]);
        c
    };
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (format!("falha ao iniciar o shell: {e}"), false),
    };
    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    let tx2 = tx.clone();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = out_pipe.as_mut() {
            let _ = p.read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = err_pipe.as_mut() {
            let _ = p.read_to_end(&mut buf);
        }
        let _ = tx2.send(buf);
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = Vec::new();
                let mut err = Vec::new();
                if let Ok(v) = rx.recv_timeout(Duration::from_millis(200)) {
                    out = v;
                }
                // Segunda thread manda na mesma fila; drena o que houver.
                while let Ok(v) = rx.try_recv() {
                    if out.is_empty() {
                        out = v;
                    } else {
                        err = v;
                    }
                }
                let mut text = String::from_utf8_lossy(&out).to_string();
                if !err.is_empty() {
                    if !text.is_empty() && !text.ends_with('\n') {
                        text.push('\n');
                    }
                    text.push_str(&String::from_utf8_lossy(&err));
                }
                if text.trim().is_empty() {
                    text = format!(
                        "(sem saída; exit={})",
                        status
                            .code()
                            .map(|c| c.to_string())
                            .unwrap_or_else(|| "?".into())
                    );
                }
                return (truncate_chars(&text, 8000), status.success());
            }
            Ok(None) => {
                if std::time::Instant::now() > deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return ("timeout de 30 s — processo encerrado".to_string(), false);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return (format!("erro ao aguardar o shell: {e}"), false),
        }
    }
}

fn trim_conversation(conv: &mut Vec<ChatMessage>) {
    while conv.len() > MAX_CONV_MESSAGES {
        conv.remove(0);
    }
    loop {
        let chars: usize = conv.iter().map(|m| m.content.chars().count() + 16).sum();
        if chars <= MAX_CONV_CHARS || conv.len() <= 2 {
            break;
        }
        conv.remove(0);
        while conv
            .first()
            .map(|m| m.role == aoryu_core::Role::Tool)
            .unwrap_or(false)
        {
            conv.remove(0);
        }
    }
}

/// Monta o aprovador inline: publica `ApprovalRequested`, bloqueia a thread
/// do loop até a decisão da TUI (ou timeout/cancelamento) e registra o
/// "sempre permitir" por ferramenta na sessão.
fn make_tui_approver(
    ctrl: Arc<Control>,
    events: Sender<TuiEvent>,
    task_id: u64,
    require_approval: bool,
) -> Arc<dyn Fn(&str) -> bool + Send + Sync> {
    Arc::new(move |desc: &str| {
        if !require_approval {
            return true;
        }
        // O ToolEngine chama approve("<tool> <args-json>"); extraímos a ferramenta.
        let tool = desc.split_whitespace().next().unwrap_or("").to_string();
        if !tool.is_empty() {
            if let Ok(g) = ctrl.always_allowed.lock() {
                if g.contains(&tool) {
                    return true;
                }
            }
        }
        if ctrl.is_cancelled() {
            return false;
        }
        let id = ctrl.next_approval_id.fetch_add(1, Ordering::Relaxed);
        let preview = approval_preview(&tool, desc);
        let _ = events.send(TuiEvent::ApprovalRequested {
            id,
            task_id,
            tool: tool.clone(),
            description: desc.to_string(),
            preview,
        });
        let deadline = std::time::Instant::now() + APPROVAL_TIMEOUT;
        loop {
            if ctrl.is_cancelled() {
                return false;
            }
            if let Ok(mut g) = ctrl.approvals.lock() {
                if let Some(decision) = g.remove(&id) {
                    return match decision {
                        ApprovalDecision::Once => true,
                        ApprovalDecision::Deny => false,
                        ApprovalDecision::Always => {
                            if let Ok(mut a) = ctrl.always_allowed.lock() {
                                a.insert(tool.clone());
                            }
                            true
                        }
                    };
                }
            }
            if std::time::Instant::now() > deadline {
                let _ = events.send(TuiEvent::Stage {
                    task_id,
                    stage: "Aprovação expirou (5 min) — ação negada por segurança".into(),
                });
                return false;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    })
}

/// Preview legível para a caixa de permissão: comando ou diff resumido.
fn approval_preview(tool: &str, desc: &str) -> String {
    // desc = "<tool> <args-json>"; tentamos extrair comando/caminho legível.
    let rest = desc.strip_prefix(tool).unwrap_or(desc).trim();
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(rest) {
        let pick = |keys: &[&str]| -> Option<String> {
            keys.iter()
                .find_map(|k| v.get(*k).and_then(|x| x.as_str()).map(|s| s.to_string()))
        };
        match tool {
            "run_command" => {
                let cmd = pick(&["command"]).unwrap_or_default();
                return format!("Comando: {cmd}");
            }
            "write_file" | "apply_patch" | "undo_file" | "delete_file" | "rename_file"
            | "copy_file" | "mkdir" => {
                let path = pick(&["path", "dest", "destination"]).unwrap_or_default();
                let content = pick(&["content", "patch", "new_text"]).unwrap_or_default();
                if !content.is_empty() {
                    let first: String = content.chars().take(600).collect();
                    return format!("Arquivo: {path}\n---\n{first}");
                }
                return format!("Arquivo: {path}");
            }
            _ => {}
        }
    }
    let cleaned: String = desc.chars().take(400).collect();
    cleaned
}

/// Executor simples (sem streaming) para subagentes do time da TUI.
struct TeamExecutor {
    gateway: ApiGateway,
    instance: ProviderInstance,
    cancel: Arc<AtomicBool>,
}

#[async_trait::async_trait]
impl ChatExecutor for TeamExecutor {
    async fn chat(&self, req: &ChatRequest) -> aoryu_core::Result<ChatResponse> {
        self.gateway.chat(&self.instance, req).await
    }
    async fn chat_stream(
        &self,
        req: &ChatRequest,
        _cancel: &AtomicBool,
        _on_delta: &(dyn Fn(StreamEvent) -> bool + Send + Sync),
    ) -> aoryu_core::Result<ChatResponse> {
        self.chat(req).await
    }
}

fn team_view(
    run_id: &str,
    team_id: u64,
    profile: &aoryu_agent::agents::AgentProfile,
    status: &str,
    stage: &str,
    tool: &str,
    steps: u32,
    tools: Vec<String>,
    summary: &str,
    error: Option<String>,
    model: &str,
    task: &str,
    started: Option<std::time::Instant>,
) -> AgentRunView {
    AgentRunView {
        run_id: run_id.to_string(),
        team_id,
        agent_id: profile.id.clone(),
        agent_name: profile.name.clone(),
        role: profile.role.clone(),
        status: status.to_string(),
        task: task.to_string(),
        model: model.to_string(),
        stage: stage.to_string(),
        current_tool: tool.to_string(),
        steps,
        tool_calls: tools,
        summary: summary.to_string(),
        error,
        started_at: started,
    }
}

fn agent_mission(profile_id: &str) -> &'static str {
    match profile_id {
        "architect" => "Analise a arquitetura/estrutura e proponha o plano tecnico (arquivos, riscos, decisoes). Nao implemente; entregue o plano.",
        "developer" => "Implemente a solucao no codigo (mudancas pequenas e testaveis). Mostre o que mudou.",
        "code-reviewer" => "Revise o codigo/mudancas em busca de bugs, regressoes e riscos. Nao edite; entregue achados priorizados.",
        "debugger" => "Reproduza/diagnostique falhas e proponha correcao minima com validacao.",
        "tester" => "Defina e/ou execute testes para validar o objetivo. Reporte falhas e cobertura.",
        "researcher" => "Pesquise no codigo/contexto e traga evidencias (arquivos, funcoes, linhas) relevantes para o objetivo.",
        "optimizer" => "Identifique gargalos e proponha/aplique otimizacoes seguras com justificativa.",
        "documenter" => "Documente o que foi feito: como usar, limites e proximos passos.",
        "master-orchestrator" => "Coordene o time: decomponha o objetivo, identifique dependencias e sintetize um plano de execucao.",
        _ => "Atue conforme seu papel e entregue um resultado concreto para o objetivo.",
    }
}

/// Time de agentes ao vivo na TUI: perfis reais em paralelo (JoinSet),
/// cada um com sessão própria, AgentRun persistido e `AgentUpdate` em
/// tempo real (queued → running/waiting_tool → completed/failed/cancelled).
#[allow(clippy::too_many_arguments)]
async fn run_team_task(
    cfg: AoryuConfig,
    team_id: u64,
    prompt: String,
    agents: Vec<String>,
    mode_str: String,
    events: Sender<TuiEvent>,
    agent_cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    team_cancels: Arc<Mutex<HashMap<u64, Vec<Arc<AtomicBool>>>>>,
    active_model: Option<String>,
) {
    let reg = AgentRegistry::load_effective();
    let wanted: Vec<String> = if agents.is_empty() {
        vec!["architect".into(), "developer".into(), "tester".into()]
    } else {
        agents.clone()
    };
    let mut profiles: Vec<aoryu_agent::agents::AgentProfile> = Vec::new();
    for id in &wanted {
        match reg.get(id.trim()) {
            Some(p) => profiles.push(p.clone()),
            None => {
                let _ = events.send(TuiEvent::Stage {
                    task_id: 0,
                    stage: format!("Perfil '{id}' não encontrado — ignorado"),
                });
            }
        }
    }
    if profiles.is_empty() {
        let _ = events.send(TuiEvent::TeamDone {
            team_id,
            ok_count: 0,
            fail_count: 0,
            summary:
                "Nenhum agente válido. Use /team --agents architect,developer,tester <tarefa>."
                    .into(),
        });
        return;
    }
    let total = profiles.len();
    let mode = AgentMode::from_str(&mode_str).unwrap_or(AgentMode::Build);
    let mode = if matches!(mode, AgentMode::Full) {
        AgentMode::Build
    } else {
        mode
    };
    let model_id = active_model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| cfg.models.default_model.clone());
    let provider_id = cfg.models.default_provider.clone();
    let workspace = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));

    // Flags de cancelamento do time (registradas antes de spawnar).
    let mut team_flags: Vec<Arc<AtomicBool>> = Vec::new();
    let mut specs: Vec<(aoryu_agent::agents::AgentProfile, String, Arc<AtomicBool>)> = Vec::new();
    for profile in &profiles {
        let mut run = aoryu_core::agent_runs::AgentRun::new(
            profile.id.clone(),
            profile.name.clone(),
            prompt.clone(),
            mode.as_str().to_string(),
            provider_id.clone(),
            model_id.clone(),
        );
        // Sessão própria por agente (estilo OpenCode).
        let mut sess = aoryu_core::session::Session::new(
            format!(
                "[team:{team_id}] {} - {}",
                profile.id,
                prompt.chars().take(60).collect::<String>()
            ),
            provider_id.clone(),
            model_id.clone(),
        );
        sess.push(ChatMessage::system(format!(
            "Agente: {} ({})\nPapel: {}\nObjetivo do time #{}: {}",
            profile.id, profile.name, profile.role, team_id, prompt
        )));
        let _ = aoryu_core::session::save(&sess);
        run.session_id = Some(sess.id.clone());
        let _ = aoryu_core::agent_runs::save(&run);
        let _ = aoryu_core::agent_runs::append_event(
            &run.run_id,
            "created",
            format!("agent {} queued", profile.id),
            serde_json::json!({"session_id": sess.id}),
        );
        let flag = Arc::new(AtomicBool::new(false));
        team_flags.push(flag.clone());
        specs.push((profile.clone(), run.run_id.clone(), flag));
        let _ = events.send(TuiEvent::AgentUpdate {
            run: team_view(
                &run.run_id,
                team_id,
                profile,
                "queued",
                "Na fila",
                "",
                0,
                vec![],
                "",
                None,
                &model_id,
                &prompt,
                None,
            ),
        });
    }
    if let Ok(mut g) = team_cancels.lock() {
        g.insert(team_id, team_flags.clone());
    }

    let sem = Arc::new(tokio::sync::Semaphore::new(total.clamp(1, 8)));
    let mut join_set = tokio::task::JoinSet::new();
    for (idx, (profile, run_id, flag)) in specs.iter().cloned().enumerate() {
        let cfg2 = cfg.clone();
        let ev = events.clone();
        let sem2 = sem.clone();
        let ac = agent_cancels.clone();
        let prompt2 = prompt.clone();
        let model2 = model_id.clone();
        let provider2 = provider_id.clone();
        let ws2 = workspace.clone();
        let agent_num = idx + 1;
        join_set.spawn(async move {
            let _permit = sem2.acquire().await.ok();
            if let Ok(mut g) = ac.lock() {
                g.insert(run_id.clone(), flag.clone());
            }
            let started = std::time::Instant::now();
            let send_view = |status: &str, stage: &str, tool: &str, steps: u32, tools: Vec<String>, summary: &str, error: Option<String>| {
                let _ = ev.send(TuiEvent::AgentUpdate {
                    run: team_view(&run_id, team_id, &profile, status, stage, tool, steps, tools, summary, error, &model2, &prompt2, Some(started)),
                });
            };
            send_view("running", "Pensando", "", 0, vec![], "", None);
            let _ = aoryu_core::agent_runs::update_status(&run_id, aoryu_core::agent_runs::AgentRunStatus::Running, None, None);
            let _ = aoryu_core::agent_runs::append_event(&run_id, "started", format!("agent {} started", profile.id), serde_json::json!({"agent": profile.id}));
            // Vigia: cancelamento persistido (CLI/outra UI) vira flag local.
            let watch_flag = flag.clone();
            let watch_run = run_id.clone();
            tokio::spawn(async move {
                loop {
                    if aoryu_core::agent_runs::is_cancel_requested(&watch_run) {
                        watch_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            });

            let task_prompt = format!(
                "Voce e o agente '{}' ({}) - membro {}/{} de um time AORYU trabalhando em PARALELO.\n\nOBJETIVO DO TIME:\n{}\n\nSEU PAPEL: {}\nSUA MISSAO NESTA RODADA: {}\n\nRegras: seja objetivo, nao invente resultados de ferramentas nao executadas, e termine com um RESUMO CURTO (bullets) do que voce fez/encontrou/decidiu.",
                profile.id, profile.name, agent_num, total, prompt2, profile.role, agent_mission(&profile.id)
            );

            let result: Result<(String, u32, Vec<String>), String> = async {
                let instance = cfg2.default_instance().cloned()
                    .ok_or_else(|| "Nenhuma conta configurada. Rode `aoryu accounts add <provedor>`.".to_string())?;
                if model2.trim().is_empty() {
                    return Err("Nenhum modelo padrão definido. Rode `aoryu models use <provedor/modelo>`.".into());
                }
                let creds = CredentialManager::new().map_err(|e| format!("Erro de credenciais: {e}"))?;
                let mut catalog = ModelCatalog::new();
                let _ = catalog.load_cache();
                let gateway = ApiGateway::new(cfg2.clone(), creds)
                    .with_catalog(Arc::new(tokio::sync::Mutex::new(catalog)));
                let mut tool_ctx = ToolContext::new(ws2.clone());
                tool_ctx.approval_required = false;
                tool_ctx.allow_external_network = cfg2.security.allow_external_network;
                // Sem aprovador inline no time: ferramentas destrutivas seguem a
                // política do config via ToolEngine (padrão da CLI team --yes=false
                // usa aprovação do terminal; na TUI o time roda com as regras do
                // perfil/modo e o usuário acompanha/cancela ao vivo).
                let executor = TeamExecutor { gateway, instance, cancel: flag.clone() };
                let ev_hook = ev.clone();
                let run_id_hook = run_id.clone();
                let profile_hook = profile.clone();
                let model_hook = model2.clone();
                let prompt_hook = prompt2.clone();
                let started_hook = started;
                let tools_hook: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
                let tools_hook2 = tools_hook.clone();
                let on_event = move |msg: &str| {
                    if let Some(rest) = msg.strip_prefix("start:") {
                        let (tool, _detail) = match rest.split_once(':') {
                            Some((t, d)) => (t.to_string(), d.to_string()),
                            None => (rest.to_string(), String::new()),
                        };
                        if let Ok(mut g) = tools_hook2.lock() {
                            if !g.contains(&tool) { g.push(tool.clone()); }
                        }
                        let _ = aoryu_core::agent_runs::append_event(&run_id_hook, "tool_start", format!("{tool}"), serde_json::json!({"tool": tool}));
                        let tools_now = tools_hook2.lock().map(|g| g.clone()).unwrap_or_default();
                        let _ = ev_hook.send(TuiEvent::AgentUpdate {
                            run: team_view(&run_id_hook, team_id, &profile_hook, "waiting_tool", "Executando ferramenta", &tool, 0, tools_now, "", None, &model_hook, &prompt_hook, Some(started_hook)),
                        });
                    } else if msg.starts_with("end:") {
                        let _ = aoryu_core::agent_runs::append_event(&run_id_hook, "tool_end", msg.to_string(), serde_json::json!({}));
                    }
                };
                match run_agent_loop(&executor, &profile, &model2, &tool_ctx, mode, task_prompt, None, Vec::new(), Some(&on_event), Some(flag.clone())).await {
                    Ok(run) => {
                        let tools = tools_hook.lock().map(|g| g.clone()).unwrap_or_else(|_| run.tool_calls_made.clone());
                        Ok((run.final_text, run.steps, tools))
                    }
                    Err(AoryuError::Cancelled) => Err("cancelled".into()),
                    Err(e) => Err(e.to_string()),
                }
            }.await;

            match result {
                Ok((text, steps, tools)) => {
                    let summary: String = text.chars().take(4000).collect();
                    let _ = aoryu_core::agent_runs::update_status(&run_id, aoryu_core::agent_runs::AgentRunStatus::Completed, Some(summary.clone()), None);
                    if let Ok(mut rr) = aoryu_core::agent_runs::load(&run_id) {
                        rr.steps = steps;
                        rr.tool_calls = tools.clone();
                        let _ = aoryu_core::agent_runs::save(&rr);
                    }
                    let _ = aoryu_core::agent_runs::append_event(&run_id, "completed", "agent completed", serde_json::json!({"steps": steps, "tools": tools}));
                    send_view("completed", "Concluído", "", steps, tools, &summary, None);
                    (profile.id.clone(), profile.name.clone(), run_id, text, true)
                }
                Err(e) => {
                    let is_cancel = e == "cancelled" || e.to_lowercase().contains("cancel");
                    let st = if is_cancel { aoryu_core::agent_runs::AgentRunStatus::Cancelled } else { aoryu_core::agent_runs::AgentRunStatus::Failed };
                    let _ = aoryu_core::agent_runs::update_status(&run_id, st, None, Some(e.clone()));
                    let _ = aoryu_core::agent_runs::append_event(&run_id, if is_cancel { "cancelled" } else { "failed" }, e.clone(), serde_json::json!({}));
                    let tools_now = Vec::new();
                    send_view(if is_cancel { "cancelled" } else { "failed" }, if is_cancel { "Cancelado" } else { "Falhou" }, "", 0, tools_now, "", Some(e.clone()));
                    (profile.id.clone(), profile.name.clone(), run_id, format!("ERRO: {e}"), false)
                }
            }
        });
    }

    let mut reports: Vec<(String, String, String, String, bool)> = Vec::new();
    while let Some(joined) = join_set.join_next().await {
        match joined {
            Ok(rep) => reports.push(rep),
            Err(e) => {
                let _ = events.send(TuiEvent::Stage {
                    task_id: 0,
                    stage: format!("Agente do time falhou ao executar: {e}"),
                });
            }
        }
    }
    if let Ok(mut g) = team_cancels.lock() {
        g.remove(&team_id);
    }
    let ok_count = reports.iter().filter(|r| r.4).count();
    let fail_count = reports.len().saturating_sub(ok_count);
    let mut summary = String::new();
    for (id, name, run_id, text, ok) in &reports {
        let short: String = text
            .chars()
            .take(220)
            .collect::<String>()
            .replace('\n', " ");
        summary.push_str(&format!(
            "{} {} ({}): {}\n",
            if *ok { "✓" } else { "✗" },
            name,
            id,
            short
        ));
        let _ = run_id;
    }
    let _ = events.send(TuiEvent::TeamDone {
        team_id,
        ok_count,
        fail_count,
        summary,
    });
}

async fn run_task(
    cfg: AoryuConfig,
    req: SubmitRequest,
    ctrl: Arc<Control>,
    events: Sender<TuiEvent>,
    conversation: Arc<Mutex<Vec<ChatMessage>>>,
    active_skill: Option<String>,
    active_model: Option<String>,
) {
    let task_id = req.task_id;
    let _ = events.send(TuiEvent::TaskStarted { task_id });

    // Steer: se chegar durante a execução, aborta o stream e reinicia o
    // turno com a nova instrução. O loop único não conhece steer, então o
    // restart acontece aqui (mesmo contrato visual de antes).
    let mut prompt = req.prompt.clone();
    let mode_str = req.mode.clone();
    loop {
        match run_task_once(
            &cfg,
            &prompt,
            &mode_str,
            &ctrl,
            &events,
            &conversation,
            active_skill.as_deref(),
            active_model.as_deref(),
        )
        .await
        {
            Ok((text, steps)) => {
                let _ = events.send(TuiEvent::TaskDone {
                    task_id,
                    ok: true,
                    text,
                    error: None,
                    steps,
                });
                return;
            }
            Err(TaskFailure::Cancelled) => {
                if let Some(steer_text) = ctrl.take_steer() {
                    if ctrl.is_cancelled() {
                        let _ = events.send(TuiEvent::TaskDone {
                            task_id,
                            ok: false,
                            text: String::new(),
                            error: Some("task cancelada pelo usuário".into()),
                            steps: 0,
                        });
                        return;
                    }
                    ctrl.abort.store(false, Ordering::Relaxed);
                    prompt = format!(
                        "DIRECIONAMENTO DO USUÁRIO (sobrescreve as instruções anteriores): {steer_text}\n\nTarefa original:\n{prompt}"
                    );
                    let _ = events.send(TuiEvent::Stage {
                        task_id,
                        stage: "Direcionado pelo usuário".into(),
                    });
                    continue;
                }
                let _ = events.send(TuiEvent::TaskDone {
                    task_id,
                    ok: false,
                    text: String::new(),
                    error: Some("task cancelada pelo usuário".into()),
                    steps: 0,
                });
                return;
            }
            Err(TaskFailure::Error(e)) => {
                if let Some(steer_text) = ctrl.take_steer() {
                    ctrl.abort.store(false, Ordering::Relaxed);
                    prompt = format!(
                        "DIRECIONAMENTO DO USUÁRIO (sobrescreve as instruções anteriores): {steer_text}\n\nTarefa original:\n{prompt}"
                    );
                    continue;
                }
                let _ = events.send(TuiEvent::TaskDone {
                    task_id,
                    ok: false,
                    text: String::new(),
                    error: Some(aoryu_core::sanitize(&e, 400)),
                    steps: 0,
                });
                return;
            }
        }
    }
}

enum TaskFailure {
    Cancelled,
    Error(String),
}

async fn run_task_once(
    cfg: &AoryuConfig,
    prompt: &str,
    mode_str: &str,
    ctrl: &Arc<Control>,
    events: &Sender<TuiEvent>,
    conversation: &Arc<Mutex<Vec<ChatMessage>>>,
    active_skill: Option<&str>,
    active_model: Option<&str>,
) -> Result<(String, u32), TaskFailure> {
    let task_id = ctrl.task_id;

    let instance = cfg.default_instance().cloned().ok_or_else(|| {
        TaskFailure::Error(
            "Nenhuma conta configurada. Rode `aoryu accounts add <provedor>`.".into(),
        )
    })?;
    let model_id = if let Some(m) = active_model.filter(|m| !m.trim().is_empty()) {
        m.trim().to_string()
    } else if !cfg.models.default_model.is_empty() {
        cfg.models.default_model.clone()
    } else if let Ok(m) = std::env::var("AORYU_MODEL") {
        let m = m.trim().to_string();
        if m.is_empty() {
            String::new()
        } else {
            m
        }
    } else {
        String::new()
    };
    let model_id = if !model_id.is_empty() {
        model_id
    } else {
        let base = instance.base_url.clone().unwrap_or_default();
        detect_model_from_base_url(&base).unwrap_or_default()
    };
    if model_id.is_empty() {
        return Err(TaskFailure::Error(
            "Nenhum modelo padrão definido. Rode `aoryu models use <provedor/modelo>` ou inicie o runtime com modelo.".into(),
        ));
    }
    let base_url_str = instance.base_url.clone().unwrap_or_default();
    if !base_url_str.is_empty() {
        if let Some(port) = parse_port_from_base_url(&base_url_str) {
            let host = parse_host_from_base_url(&base_url_str);
            if !endpoint_healthy(&host, port) {
                let _ = events.send(TuiEvent::Stage {
                    task_id,
                    stage: format!(
                        "Runtime local não detectado em {host}:{port}; iniciando motor próprio."
                    ),
                });
                match auto_start_runtime(&model_id, port, cfg).await {
                    Ok(()) => {
                        let _ = events.send(TuiEvent::Stage {
                            task_id,
                            stage: format!("Runtime pronto em {host}:{port}"),
                        });
                    }
                    Err(e) => {
                        let _ = events.send(TuiEvent::Stage {
                            task_id,
                            stage: format!("Falha ao iniciar runtime local: {e}. Rode `aoryu models load \"{model_id}\" --port {port}` ou configure um provedor remoto."),
                        });
                        return Err(TaskFailure::Error(format!("runtime local indisponível: {e}")));
                    }
                }
            }
        }
    }
    let creds = CredentialManager::new()
        .map_err(|e| TaskFailure::Error(format!("Erro de credenciais: {e}")))?;
    let mut catalog = ModelCatalog::new();
    let _ = catalog.load_cache();
    let catalog = Arc::new(tokio::sync::Mutex::new(catalog));
    let context_window = catalog
        .try_lock()
        .ok()
        .and_then(|c| c.get(&model_id).and_then(|m| m.context_window));
    let gateway = ApiGateway::new(cfg.clone(), creds).with_catalog(catalog);

    let mut profile = AgentRegistry::builtin()
        .get("developer")
        .cloned()
        .ok_or_else(|| TaskFailure::Error("perfil developer ausente".into()))?;
    // Skill ativa entra como nota de contexto (o loop único monta o system).
    let skill_note = active_skill
        .and_then(|n| aoryu_core::skills::prompt_section(n).ok())
        .filter(|s| !s.trim().is_empty());
    if let Some(note) = skill_note {
        profile.system_prompt = format!("{}\n\n## Skill ativa\n{note}", profile.system_prompt);
    }
    let mode = AgentMode::from_str(mode_str).unwrap_or(AgentMode::Build);
    let mode = if matches!(mode, AgentMode::Full) {
        AgentMode::Build
    } else {
        mode
    };

    let workspace = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let mut tool_ctx = ToolContext::new(workspace.clone());
    // F0: aprovações LIGADAS na TUI (respeita [security] do config; o modo
    // `full` da TUI também passa pelo prompt — nenhum modo executa ação
    // destrutiva sem confirmação, igual à CLI interativa).
    let require_approval = cfg.security.require_approval_for_destructive_tools;
    tool_ctx.approval_required = require_approval;
    tool_ctx.allow_external_network = cfg.security.allow_external_network;
    tool_ctx.approver = Some(make_tui_approver(
        ctrl.clone(),
        events.clone(),
        task_id,
        require_approval,
    ));

    let prior: Vec<ChatMessage> = conversation.lock().map(|g| g.clone()).unwrap_or_default();

    let executor = StreamingExecutor {
        gateway,
        instance: instance.clone(),
        task_id,
        events: events.clone(),
        abort: ctrl.abort.clone(),
        text_started: AtomicBool::new(false),
    };

    // Ponte de eventos do loop único → TuiEvent (cartões de ferramenta).
    let ev_sink_events = events.clone();
    let on_event = move |msg: &str| {
        if let Some(rest) = msg.strip_prefix("start:") {
            let (tool, detail) = match rest.split_once(':') {
                Some((t, d)) => (t.to_string(), d.to_string()),
                None => (rest.to_string(), String::new()),
            };
            let detail = detail
                .strip_suffix(" (bloqueada por perfil/modo)")
                .unwrap_or(&detail)
                .to_string();
            let _ = ev_sink_events.send(TuiEvent::ToolStart {
                task_id,
                tool,
                detail,
            });
        } else if let Some(rest) = msg.strip_prefix("end:") {
            let (tool, status) = match rest.split_once(':') {
                Some((t, s)) => (t.to_string(), s.to_string()),
                None => (rest.to_string(), String::new()),
            };
            let ok = status == "ok";
            let _ = ev_sink_events.send(TuiEvent::ToolEnd {
                task_id,
                tool,
                ok,
                duration_ms: 0,
                summary: if ok { "ok".into() } else { "erro".into() },
                output: String::new(),
            });
        } else if msg.starts_with("thinking:") || msg.starts_with("text:") {
            // Deltas já publicados pelo executor de streaming.
        } else if msg == "continue:auto_no_tool_call" {
            let _ = ev_sink_events.send(TuiEvent::Stage {
                task_id,
                stage: "Continuando".into(),
            });
        }
    };

    let _ = events.send(TuiEvent::Stage {
        task_id,
        stage: "Pensando".into(),
    });
    let result = run_agent_loop(
        &executor,
        &profile,
        &model_id,
        &tool_ctx,
        mode,
        prompt.to_string(),
        None,
        prior,
        Some(&on_event),
        Some(ctrl.cancel.clone()),
    )
    .await;

    match result {
        Ok(run) => {
            let _ = events.send(TuiEvent::Usage {
                task_id,
                input_tokens: run.last_input_tokens.or(run.usage.input_tokens),
                output_tokens: run.total_output_tokens.or(run.usage.output_tokens),
                context_window,
            });
            emit_changes(events, task_id, &workspace);
            if let Ok(mut conv) = conversation.lock() {
                // run.history = [system, tarefa, ...]; guarda sem o system.
                let mut saved: Vec<ChatMessage> = run.history.iter().skip(1).cloned().collect();
                trim_conversation(&mut saved);
                *conv = saved;
            }
            // Arquivos tocados pelas ferramentas (cartões já mostram o detalhe;
            // o painel de mudanças vem do snapshot git em emit_changes).
            let _ = tool_detail; // (mantido para compatibilidade de import)
            Ok((run.final_text, run.steps))
        }
        Err(AoryuError::Cancelled) => Err(TaskFailure::Cancelled),
        Err(e) => Err(TaskFailure::Error(format!("Erro do provedor: {e}"))),
    }
}

/// Snapshot git (status + stat + diff) para o painel de diffs da TUI.
fn emit_changes(events: &Sender<TuiEvent>, task_id: u64, ws: &Path) {
    let git = |args: &[&str]| -> String {
        match std::process::Command::new("git")
            .args(args)
            .current_dir(ws)
            .output()
        {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
            _ => String::new(),
        }
    };
    let status: Vec<String> = git(&["status", "--porcelain"])
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(300)
        .map(|l| l.to_string())
        .collect();
    let stat = git(&["diff", "--stat"]);
    let diff = truncate_chars(&git(&["diff"]), MAX_DIFF_CHARS);
    if status.is_empty() && stat.trim().is_empty() && diff.trim().is_empty() {
        return;
    }
    let _ = events.send(TuiEvent::Changes {
        task_id,
        git_status: status,
        diff_stat: stat,
        diff,
    });
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!(
            "{}\n...[truncado em {max} caracteres]",
            s.chars().take(max).collect::<String>()
        )
    }
}
