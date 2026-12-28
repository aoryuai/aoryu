//! Worker de tasks da TUI.
//!
//! Roda em thread propria com runtime Tokio. Recebe `UiCommand` (submit,
//! steer, cancel, shutdown) e publica `TuiEvent` (streaming de pensamento e
//! texto, ferramentas, diffs/git, uso de contexto, fim da task).
//!
//! Regras de memoria: historico de cada task e descartado ao terminar; saida
//! de ferramentas e truncada; eventos sao pequenos e a UI drena com teto.

use aoryu_agent::agents::AgentRegistry;
use aoryu_agent::r#loop::{parse_tool_calls, tool_detail, AgentMode};
use aoryu_agent::tools::{ToolContext, ToolEngine};
use aoryu_core::{AoryuConfig, AoryuError, ChatMessage, ChatRequest, ChatResponse, StreamEvent};
use aoryu_providers::catalog::ModelCatalog;
use aoryu_providers::credentials::CredentialManager;
use aoryu_providers::gateway::ApiGateway;
use aoryu_tui::{FileChangeKind, SubmitRequest, TuiEvent, UiCommand};
use crate::{parse_port_from_base_url, parse_host_from_base_url, endpoint_healthy, auto_start_runtime};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_STEPS: u32 = 20;
const MAX_TOOL_OUTPUT_CHARS: usize = 20_000;
const MAX_DIFF_CHARS: usize = 120_000;
/// Memoria da conversa da TUI: teto de mensagens e de caracteres.
const MAX_CONV_MESSAGES: usize = 40;
const MAX_CONV_CHARS: usize = 48_000;
fn detect_model_from_base_url(base: &str) -> Option<String> {
    let (host, port) = if let Some(p) = parse_port_from_base_url(base) {
        (parse_host_from_base_url(base), p)
    } else {
        return None;
    };
    let addr: std::net::SocketAddr = format!("{}:{}", host, port).parse().ok()?;
    let mut stream = std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(800)).ok()?;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(800)));
    use std::io::{Read, Write};
    let req = format!("GET /v1/models HTTP/1.0\r\nHost: {}\r\n\r\n", host);
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = [0u8; 8192];
    let n = stream.read(&mut buf).ok()?;
    let body = String::from_utf8_lossy(&buf[..n]);
    // crude JSON pick: "id":"..."
    for marker in ["\"id\":\"", "\"id\": \""] {
        if let Some(i) = body.find(marker) {
            let rest = &body[i+marker.len()..];
            if let Some(j) = rest.find('"') {
                let id = rest[..j].trim().to_string();
                if !id.is_empty() { return Some(id); }
            }
        }
    }
    None
}


struct Control {
    task_id: u64,
    /// Cancelamento definitivo da task (comando Cancel).
    cancel: AtomicBool,
    /// Interrompe a chamada de streaming atual (cancel ou steer).
    abort: AtomicBool,
    /// Novo direcionamento pendente (sobrescreve a instrucao anterior).
    steer: Mutex<Option<String>>,
}

impl Control {
    fn new(task_id: u64) -> Self {
        Self {
            task_id,
            cancel: AtomicBool::new(false),
            abort: AtomicBool::new(false),
            steer: Mutex::new(None),
        }
    }
    fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    fn should_abort(&self) -> bool {
        self.abort.load(Ordering::Relaxed) || self.is_cancelled()
    }
    fn take_steer(&self) -> Option<String> {
        self.steer.lock().ok().and_then(|mut g| g.take())
    }
}

enum TaskFailure {
    Cancelled,
    Error(String),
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
        // Memoria multi-turno da sessao TUI (sem a mensagem de system).
        let conversation: Arc<Mutex<Vec<ChatMessage>>> = Arc::new(Mutex::new(Vec::new()));

        loop {
            while let Ok(done_id) = done_rx.try_recv() {
                if active.as_ref().map(|c| c.task_id) == Some(done_id) {
                    active = None;
                }
            }
            let cmd = if active.is_some() {
                match commands.recv_timeout(Duration::from_millis(25)) {
                    Ok(c) => c,
                    // Timeout so significa "nada novo enquanto a task roda".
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
                            error: Some("worker ja esta executando outra task".into()),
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
                UiCommand::ClearHistory => {
                    if let Ok(mut conv) = conversation.lock() {
                        conv.clear();
                    }
                }
                UiCommand::NewSession => {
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
                    // Compacta: mantem apenas as ultimas N mensagens.
                    if let Ok(mut conv) = conversation.lock() {
                        const MAX_COMPACT: usize = 10;
                        if conv.len() > MAX_COMPACT {
                            let start = conv.len() - MAX_COMPACT;
                            conv.drain(0..start);
                        }
                    }
                }
                UiCommand::Shutdown => break,
            }
        }
        // Runtime e descartado: tarefas pendentes sao interrompidas e liberadas.
        drop(rt);
    })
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
        while conv.first().map(|m| m.role == aoryu_core::Role::Tool).unwrap_or(false) {
            conv.remove(0);
        }
    }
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
    let result = run_task_inner(&cfg, &req, &ctrl, &events, &conversation, active_skill.as_deref(), active_model.as_deref()).await;
    match result {
        Ok((text, steps)) => {
            let _ = events.send(TuiEvent::TaskDone {
                task_id,
                ok: true,
                text,
                error: None,
                steps,
            });
        }
        Err(TaskFailure::Cancelled) => {
            let _ = events.send(TuiEvent::TaskDone {
                task_id,
                ok: false,
                text: String::new(),
                error: Some("task cancelada pelo usuario".into()),
                steps: 0,
            });
        }
        Err(TaskFailure::Error(e)) => {
            let _ = events.send(TuiEvent::TaskDone {
                task_id,
                ok: false,
                text: String::new(),
                error: Some(aoryu_core::sanitize(&e, 400)),
                steps: 0,
            });
        }
    }
}

async fn run_task_inner(
    cfg: &AoryuConfig,
    req: &SubmitRequest,
    ctrl: &Arc<Control>,
    events: &Sender<TuiEvent>,
    conversation: &Arc<Mutex<Vec<ChatMessage>>>,
    active_skill: Option<&str>,
    active_model: Option<&str>,
) -> std::result::Result<(String, u32), TaskFailure> {
    let task_id = req.task_id;
    let send = |ev: TuiEvent| {
        let _ = events.send(ev);
    };

    // Garante que um runtime local esteja servindo o modelo antes de tentar
    // a requisicao: detecta se o endpoint responde e, se nao, sobe o motor próprio
    // automaticamente (sem exigir `aoryu models load` manual).
    let instance = cfg
        .default_instance()
        .cloned()
        .ok_or_else(|| TaskFailure::Error("Nenhuma conta configurada. Rode `aoryu accounts add <provedor>`.".into()))?;
    let model_id = if let Some(m) = active_model.filter(|m| !m.trim().is_empty()) {
        m.trim().to_string()
    } else if !cfg.models.default_model.is_empty() {
        cfg.models.default_model.clone()
    } else if let Ok(m) = std::env::var("AORYU_MODEL") {
        let m = m.trim().to_string(); if m.is_empty() { String::new() } else { m }
    } else {
        String::new()
    };
    let model_id = if !model_id.is_empty() { model_id } else {
        let base = instance.base_url.clone().unwrap_or_default();
        detect_model_from_base_url(&base).unwrap_or_default()
    };
    if model_id.is_empty() {
        return Err(TaskFailure::Error(
            "Nenhum modelo padrão definido. Rode `aoryu models use <provedor/modelo>` ou inicie o runtime com modelo.".into(),
        ));
    };
    let base_url_str = instance.base_url.clone().unwrap_or_default();
    if !base_url_str.is_empty() {
        if let Some(port) = parse_port_from_base_url(&base_url_str) {
            let host = parse_host_from_base_url(&base_url_str);
            // Verifica se o endpoint esta saudavel; se nao, inicia motor próprio automaticamente
            if !endpoint_healthy(&host, port) {
                eprintln!("[runtime local nao detectado em {host}:{port}; iniciando motor próprio automaticamente…]");
            }
            match auto_start_runtime(&model_id, port, cfg).await {
                Ok(()) => {
                    eprintln!("[runtime pronto em {host}:{port}]");
                }
                Err(e) => {
                    eprintln!("[falha ao iniciar runtime local: {e}]");
                    eprintln!("[dica: rode `aoryu models load \"{model_id}\" --port {port}` manualmente ou configure um provedor remoto]");
                }
            }
        }
    }
    let creds = CredentialManager::new().map_err(|e| TaskFailure::Error(format!("Erro de credenciais: {e}")))?;
    let mut catalog = ModelCatalog::new();
    let _ = catalog.load_cache();
    let catalog = Arc::new(tokio::sync::Mutex::new(catalog));
    let context_window = catalog
        .try_lock()
        .ok()
        .and_then(|c| c.get(&model_id).and_then(|m| m.context_window));
    let gateway = ApiGateway::new(cfg.clone(), creds).with_catalog(catalog);

    let profile = AgentRegistry::builtin()
        .get("developer")
        .cloned()
        .ok_or_else(|| TaskFailure::Error("perfil developer ausente".into()))?;
    let mode = AgentMode::from_str(&req.mode).unwrap_or(AgentMode::Build);
    // Contexto interno (aoryo.json) + memoria persistente (MEMORY.md) + skill ativa.
    let internal_context = aoryu_core::aoryo_context::prompt_section();
    let memory_section = aoryu_core::memory_md::prompt_section();
    let skill_section = active_skill
        .and_then(|n| aoryu_core::skills::prompt_section(n).ok())
        .unwrap_or_default();
    let system = format!(
        "{}\n\n{}\n\n{}\n\n{}\n{}\nUse as ferramentas disponiveis quando precisar inspecionar ou agir; \
         nao invente resultados de ferramentas que voce nao chamou. \
         REGRA OBRIGATORIA: Se o usuario pedir para criar, escrever, salvar ou modificar um arquivo, \
         voce DEVE chamar a ferramenta write_file com o caminho do arquivo e o conteudo. \
         NUNCA responda apenas com texto mostrando o codigo - sempre use write_file para criar o arquivo de verdade. \
         Exemplo: se o usuario pedir criar index.html, chame write_file com path=index.html e content=... . \
         Se o usuario pedir codigo HTML sem nome de arquivo, use index.html. Se pedir codigo Python, use main.py. \
         Ferramentas destrutivas rodam dentro do sandbox do workspace da TUI. \
         Voce tem memoria da conversa desta sessao: as mensagens anteriores estao no historico; \
         use-as e nao diga que nao lembra do que foi falado aqui. \
         Quando o usuario pedir para guardar ou lembrar de algo, chame a ferramenta `remember` \
         com o fato: ele fica gravado em MEMORY.md e e carregado em todas as sessoes.",
        internal_context,
        profile.system_prompt,
        mode.instruction(),
        memory_section,
        skill_section,
    );
    let allowed: Vec<String> = profile.allowed_tools.iter().filter(|t| mode.allows(t)).cloned().collect();
    let tools = ToolEngine::tool_definitions(&allowed);

    let workspace = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let mut tool_ctx = ToolContext::new(workspace.clone());
    // Sessao interativa iniciada pelo proprio usuario: ferramentas do perfil
    // rodam dentro do sandbox do workspace sem prompt no stdin (a TUI e dona
    // do terminal). O isolamento de caminhos continua ativo.
    tool_ctx.approval_required = false;
    tool_ctx.allow_external_network = cfg.security.allow_external_network;

    let prior: Vec<ChatMessage> = conversation.lock().map(|g| g.clone()).unwrap_or_default();
    let mut history: Vec<ChatMessage> = vec![ChatMessage::system(system)];
    history.extend(prior);
    history.push(ChatMessage::user(req.prompt.clone()));
    let engine = ToolEngine;

    for step in 1..=MAX_STEPS {
        // Chama o modelo com streaming; steer/cancel interrompem e reiniciam a etapa.
        let resp: ChatResponse = loop {
            if ctrl.is_cancelled() {
                return Err(TaskFailure::Cancelled);
            }
            if let Some(steer_text) = ctrl.take_steer() {
                ctrl.abort.store(false, Ordering::Relaxed);
                history.push(ChatMessage::user(format!(
                    "DIRECIONAMENTO DO USUARIO (sobrescreve as instrucoes anteriores): {steer_text}"
                )));
                send(TuiEvent::Stage { task_id, stage: "Direcionado pelo usuario".into() });
                continue;
            }
            let mut chat_req = ChatRequest::new(&model_id, history.clone());
            chat_req.tools = tools.clone();
            send(TuiEvent::Stage { task_id, stage: "Pensando".into() });

            let streamed = call_model(&gateway, &instance, &chat_req, ctrl, task_id, events).await;
            match streamed {
                Ok(r) => {
                    // Steer pode ter chegado durante o fallback nao-streaming.
                    if let Some(steer_text) = ctrl.take_steer() {
                        if ctrl.is_cancelled() {
                            return Err(TaskFailure::Cancelled);
                        }
                        ctrl.abort.store(false, Ordering::Relaxed);
                        history.push(ChatMessage::user(format!(
                            "DIRECIONAMENTO DO USUARIO (sobrescreve as instrucoes anteriores): {steer_text}"
                        )));
                        send(TuiEvent::Stage { task_id, stage: "Direcionado pelo usuario".into() });
                        continue;
                    }
                    break r;
                }
                Err(AoryuError::Cancelled) => {
                    if ctrl.is_cancelled() {
                        return Err(TaskFailure::Cancelled);
                    }
                    if let Some(steer_text) = ctrl.take_steer() {
                        ctrl.abort.store(false, Ordering::Relaxed);
                        history.push(ChatMessage::user(format!(
                            "DIRECIONAMENTO DO USUARIO (sobrescreve as instrucoes anteriores): {steer_text}"
                        )));
                        send(TuiEvent::Stage { task_id, stage: "Direcionado pelo usuario".into() });
                    }
                    continue;
                }
                Err(e) => return Err(TaskFailure::Error(format!("Erro do provedor: {e}"))),
            }
        };

        send(TuiEvent::Usage {
            task_id,
            input_tokens: resp.usage.input_tokens,
            output_tokens: resp.usage.output_tokens,
            context_window,
        });

        let calls = parse_tool_calls(&resp);
        if calls.is_empty() {
            history.push(ChatMessage::assistant(resp.text.clone()));
            emit_changes(events, task_id, &workspace);
            // Guarda a conversa (sem o system) para os proximos turnos da TUI.
            if let Ok(mut conv) = conversation.lock() {
                let mut saved: Vec<ChatMessage> = history.iter().skip(1).cloned().collect();
                trim_conversation(&mut saved);
                *conv = saved;
            }
            return Ok((resp.text, step));
        }

        let mut assistant = ChatMessage::assistant(resp.text.clone());
        assistant.tool_calls = resp.tool_calls.clone();
        history.push(assistant);

        for call in &calls {
            if ctrl.is_cancelled() {
                return Err(TaskFailure::Cancelled);
            }
            let permitted = profile.allows_tool(&call.name) && mode.allows(&call.name);
            let detail = tool_detail(&call.name, &call.args);
            send(TuiEvent::ToolStart {
                task_id,
                tool: call.name.clone(),
                detail: detail.clone(),
            });
            let content = if !permitted {
                let msg = format!(
                    "FERRAMENTA NAO PERMITIDA: '{}' fora das permissoes do agente {} ou do modo {}.",
                    call.name,
                    profile.id,
                    mode.as_str()
                );
                send(TuiEvent::ToolEnd {
                    task_id,
                    tool: call.name.clone(),
                    ok: false,
                    duration_ms: 0,
                    summary: "bloqueada por perfil/modo".into(),
                    output: String::new(),
                });
                msg
            } else {
                let rel_path = call.args.get("path").and_then(|v| v.as_str()).map(|s| s.to_string());
                let existed_before = rel_path
                    .as_deref()
                    .and_then(|p| tool_ctx.resolve_in_workspace(p).ok())
                    .map(|p| p.exists())
                    .unwrap_or(false);
                let r = engine.execute(&tool_ctx, &call.name, &call.args);
                let summary = if r.success {
                    first_line(&r.output, 140)
                } else {
                    first_line(r.error.as_deref().unwrap_or("falha desconhecida"), 140)
                };
                let tool_output = if r.success {
                    truncate_chars(&r.output, 8000)
                } else {
                    truncate_chars(r.error.as_deref().unwrap_or("falha desconhecida"), 8000)
                };
                send(TuiEvent::ToolEnd {
                    task_id,
                    tool: call.name.clone(),
                    ok: r.success,
                    duration_ms: r.duration_ms,
                    summary,
                    output: tool_output,
                });
                if r.success {
                    if let Some(rel) = rel_path {
                        let kind = match call.name.as_str() {
                            "write_file" => {
                                if existed_before {
                                    FileChangeKind::Modified
                                } else {
                                    FileChangeKind::Created
                                }
                            }
                            "apply_patch" | "undo_file" => FileChangeKind::Modified,
                            _ => FileChangeKind::Modified,
                        };
                        if matches!(call.name.as_str(), "write_file" | "apply_patch" | "undo_file") {
                            send(TuiEvent::FileChanged { task_id, path: rel, kind });
                        }
                    }
                    truncate_chars(&r.output, MAX_TOOL_OUTPUT_CHARS)
                } else {
                    format!(
                        "erro da ferramenta {}: {}",
                        call.name,
                        r.error.unwrap_or_else(|| "falha desconhecida".into())
                    )
                }
            };
            let msg = ChatMessage {
                role: aoryu_core::Role::Tool,
                content,
                tool_call_id: call.id.clone(),
                tool_calls: None,
                parts: None,
                images: Vec::new(),
            };
            history.push(msg);
        }
        emit_changes(events, task_id, &workspace);
        // Historico limitado por task: mantem apenas o system + ultimas 60 mensagens.
        if history.len() > 64 {
            let system = history.remove(0);
            let skip = history.len().saturating_sub(60);
            history.drain(..skip);
            history.insert(0, system);
        }
    }

    let text = format!("[limite de {MAX_STEPS} etapas atingido; interrompendo o loop.]");
    emit_changes(events, task_id, &workspace);
    Ok((text, MAX_STEPS))
}

/// Chama o modelo com streaming e entrega thinking/texto em tempo real.
/// Fallback nao-streaming para adaptadores sem suporte a SSE.
async fn call_model(
    gateway: &ApiGateway,
    instance: &aoryu_core::ProviderInstance,
    req: &ChatRequest,
    ctrl: &Arc<Control>,
    task_id: u64,
    events: &Sender<TuiEvent>,
) -> aoryu_core::Result<ChatResponse> {
    let text_started = AtomicBool::new(false);
    let ev_think = events.clone();
    let ev_text = events.clone();
    let ev_stage = events.clone();
    let on = move |ev: StreamEvent| -> bool {
        if ctrl.should_abort() {
            return false;
        }
        match ev {
            StreamEvent::ThinkingDelta { text } => {
                if !text.is_empty() {
                    let _ = ev_think.send(TuiEvent::Thinking { task_id, text });
                }
            }
            StreamEvent::TextDelta { text } => {
                if !text.is_empty() {
                    if !text_started.swap(true, Ordering::Relaxed) {
                        let _ = ev_stage.send(TuiEvent::Stage { task_id, stage: "Gerando".into() });
                    }
                    let _ = ev_text.send(TuiEvent::Text { task_id, text });
                }
            }
            StreamEvent::Error { message } => {
                let _ = ev_text.send(TuiEvent::Stage { task_id, stage: format!("Erro: {message}") });
            }
            _ => {}
        }
        true
    };
    let abort_ref = &ctrl.abort;
    let res = gateway.chat_stream_cb(instance, req, abort_ref, &on).await;
    match res {
        Ok(resp) => Ok(resp),
        Err(AoryuError::UnsupportedCapability(_)) => {
            // Adaptador sem streaming: usa chat normal e publica o texto de uma vez.
            if ctrl.is_cancelled() {
                return Err(AoryuError::Cancelled);
            }
            let resp = gateway.chat(instance, req).await?;
            if !resp.text.is_empty() {
                let _ = events.send(TuiEvent::Stage { task_id, stage: "Gerando".into() });
                let _ = events.send(TuiEvent::Text { task_id, text: resp.text.clone() });
            }
            Ok(resp)
        }
        Err(e) => Err(e),
    }
}

/// Snapshot git (status + stat + diff) para o painel de diffs da TUI.
fn emit_changes(events: &Sender<TuiEvent>, task_id: u64, ws: &Path) {
    let git = |args: &[&str]| -> String {
        match std::process::Command::new("git").args(args).current_dir(ws).output() {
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
    let _ = events.send(TuiEvent::Changes { task_id, git_status: status, diff_stat: stat, diff });
}

fn first_line(s: &str, max: usize) -> String {
    let line = s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
    truncate_chars(&aoryu_core::sanitize(line, max), max)
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}\n...[truncado em {max} caracteres]", s.chars().take(max).collect::<String>())
    }
}
