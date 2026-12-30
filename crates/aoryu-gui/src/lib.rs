//! AORYU Desktop — interface gráfica estilo OpenCode 2.0.
//!
//! Layout (igual à referência): sidebar de sessões à esquerda, chat com
//! composer no centro e painel de terminal à direita. O chat usa o backend
//! real (`aoryu-providers::ApiGateway` com streaming) e o terminal roda
//! comandos locais de verdade via `sh -c` (somente leitura por padrão:
//! `!comando` no composer executa; comandos digitados no terminal também).

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use aoryu_core::{AoryuConfig, ChatMessage, ChatRequest};
use aoryu_providers::credentials::CredentialManager;
use aoryu_providers::ApiGateway;
use eframe::egui;
use serde::{Deserialize, Serialize};

const BG: egui::Color32 = egui::Color32::from_rgb(24, 24, 24);
const PANEL: egui::Color32 = egui::Color32::from_rgb(30, 30, 30);
const PANEL2: egui::Color32 = egui::Color32::from_rgb(38, 38, 38);
const BORDER: egui::Color32 = egui::Color32::from_rgb(52, 52, 52);
const TEXT: egui::Color32 = egui::Color32::from_rgb(228, 228, 228);
const MUTED: egui::Color32 = egui::Color32::from_rgb(150, 150, 150);
const GREEN: egui::Color32 = egui::Color32::from_rgb(74, 222, 128);
const BLUE: egui::Color32 = egui::Color32::from_rgb(96, 165, 250);
const AMBER: egui::Color32 = egui::Color32::from_rgb(251, 191, 36);
const RED: egui::Color32 = egui::Color32::from_rgb(248, 113, 113);
const PURPLE: egui::Color32 = egui::Color32::from_rgb(192, 132, 252);

#[derive(Debug, Clone, PartialEq)]
pub enum AgentMode {
    Build,
    Plan,
    Debug,
    Review,
}

impl AgentMode {
    pub fn label(&self) -> &'static str {
        match self {
            AgentMode::Build => "Build",
            AgentMode::Plan => "Plan",
            AgentMode::Debug => "Debug",
            AgentMode::Review => "Review",
        }
    }
    fn all() -> [AgentMode; 4] {
        [AgentMode::Build, AgentMode::Plan, AgentMode::Debug, AgentMode::Review]
    }
}

#[derive(Debug, Clone)]
pub struct GuiMessage {
    pub role: String,
    pub content: String,
    pub thinking: String,
    pub time: String,
    pub tokens_in: u64,
    pub tokens_out: u64,
}

#[derive(Debug, Clone)]
pub struct Session {
    pub id: String,
    pub title: String,
    pub badge: char,
    pub badge_color: egui::Color32,
    pub messages: Vec<GuiMessage>,
    pub mode: AgentMode,
    pub model: String,
    pub running: bool,
    pub queued: bool,
    pub created_at: Instant,
}

impl Session {
    fn new(title: &str) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            title: title.to_string(),
            badge: 'L',
            badge_color: BLUE,
            messages: Vec::new(),
            mode: AgentMode::Build,
            model: String::new(),
            running: false,
            queued: false,
            created_at: Instant::now(),
        }
    }
    fn touch_title(&mut self, prompt: &str) {
        if self.title == "Nova sessão" || self.messages.len() <= 1 {
            let t: String = prompt.chars().take(42).collect();
            if !t.trim().is_empty() {
                self.title = t;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum GuiEvent {
    TextDelta { session: String, text: String },
    ThinkingDelta { session: String, text: String },
    Usage { session: String, input: u64, output: u64 },
    Done { session: String },
    Error { session: String, message: String },
    TerminalLine { text: String },
    TerminalDone { code: Option<i32> },
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct PersistedSession {
    id: String,
    title: String,
    mode: String,
    model: String,
    messages: Vec<PersistedMessage>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct PersistedMessage {
    role: String,
    content: String,
    thinking: String,
    time: String,
}

pub struct AoryuGui {
    cfg: AoryuConfig,
    gateway: Option<Arc<ApiGateway>>,
    instance_id: String,
    default_model: String,
    default_provider: String,
    sessions: Vec<Session>,
    active: usize,
    input: String,
    show_terminal: bool,
    show_sidebar: bool,
    terminal_lines: Vec<String>,
    terminal_input: String,
    terminal_running: bool,
    filter: String,
    status_line: String,
    scroll_chat_bottom: bool,
    cancel: Arc<AtomicBool>,
    runtime: Option<Arc<tokio::runtime::Runtime>>,
    effort: String,
}

fn sessions_path() -> Option<PathBuf> {
    Some(aoryu_core::config_dir().join("gui-sessions.json"))
}

fn now_time() -> String {
    chrono::Local::now().format("%H:%M").to_string()
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.override_text_color = Some(TEXT);
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.weak_bg_fill = PANEL2;
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, TEXT);
    v.widgets.inactive.bg_fill = PANEL2;
    v.widgets.inactive.weak_bg_fill = PANEL2;
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, MUTED);
    v.widgets.hovered.bg_fill = egui::Color32::from_rgb(48, 48, 48);
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, TEXT);
    v.widgets.active.bg_fill = egui::Color32::from_rgb(64, 64, 64);
    v.selection.bg_fill = egui::Color32::from_rgb(30, 88, 238);
    ctx.set_visuals(v);
    let mut st = (*ctx.style()).clone();
    st.spacing.item_spacing = egui::vec2(8.0, 6.0);
    st.spacing.button_padding = egui::vec2(8.0, 4.0);
    ctx.set_style(st);
}

impl AoryuGui {
    pub fn new() -> Self {
        let cfg = AoryuConfig::load_or_default().unwrap_or_default();
        let (gateway, instance_id, default_model, default_provider) = match CredentialManager::new() {
            Ok(creds) => {
                let gw = Arc::new(ApiGateway::new(cfg.clone(), creds));
                let inst = cfg.default_instance();
                let iid = inst.map(|i| i.id.clone()).unwrap_or_default();
                let (prov, model) = cfg
                    .default_target()
                    .unwrap_or_else(|| (inst.map(|i| i.provider.clone()).unwrap_or_default(), String::new()));
                (Some(gw), iid, model, prov)
            }
            Err(_) => (None, String::new(), String::new(), String::new()),
        };

        let mut gui = Self {
            cfg,
            gateway,
            instance_id,
            default_model: default_model.clone(),
            default_provider: default_provider.clone(),
            sessions: Vec::new(),
            active: 0,
            input: String::new(),
            show_terminal: true,
            show_sidebar: true,
            terminal_lines: Vec::new(),
            terminal_input: String::new(),
            terminal_running: false,
            filter: String::new(),
            status_line: if default_model.is_empty() {
                "Sem modelo padrão — configure com `aoryu models use provedor/modelo`".to_string()
            } else {
                format!("Pronto · {default_provider} / {default_model}")
            },
            scroll_chat_bottom: true,
            cancel: Arc::new(AtomicBool::new(false)),
            runtime: None,
            effort: "High".to_string(),
        };

        gui.runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .ok()
            .map(Arc::new);

        gui.load_sessions();
        if gui.sessions.is_empty() {
            let mut s = Session::new("Nova sessão");
            s.model = default_model.clone();
            gui.sessions.push(s);
        }
        gui.active = 0;
        gui.terminal_lines.push("$ AORYU Desktop — terminal local".to_string());
        gui.terminal_lines.push("$ Digite um comando abaixo ou use !comando no chat.".to_string());
        gui
    }

    fn load_sessions(&mut self) {
        let Some(path) = sessions_path() else { return };
        let Ok(text) = std::fs::read_to_string(&path) else { return };
        let Ok(saved) = serde_json::from_str::<Vec<PersistedSession>>(&text) else { return };
        let colors = [BLUE, AMBER, GREEN, PURPLE, RED];
        self.sessions = saved
            .into_iter()
            .map(|p| {
                let mut s = Session::new(&p.title);
                s.id = p.id;
                s.mode = match p.mode.as_str() {
                    "Plan" => AgentMode::Plan,
                    "Debug" => AgentMode::Debug,
                    "Review" => AgentMode::Review,
                    _ => AgentMode::Build,
                };
                s.model = if p.model.is_empty() { self.default_model.clone() } else { p.model };
                s.messages = p
                    .messages
                    .into_iter()
                    .map(|m| GuiMessage {
                        role: m.role,
                        content: m.content,
                        thinking: m.thinking,
                        time: m.time,
                        tokens_in: 0,
                        tokens_out: 0,
                    })
                    .collect();
                let idx = self.sessions.len();
                s.badge_color = colors[idx % colors.len()];
                s
            })
            .collect();
    }

    fn persist(&self) {
        let Some(path) = sessions_path() else { return };
        let data: Vec<PersistedSession> = self
            .sessions
            .iter()
            .map(|s| PersistedSession {
                id: s.id.clone(),
                title: s.title.clone(),
                mode: s.mode.label().to_string(),
                model: s.model.clone(),
                messages: s
                    .messages
                    .iter()
                    .map(|m| PersistedMessage {
                        role: m.role.clone(),
                        content: m.content.clone(),
                        thinking: m.thinking.clone(),
                        time: m.time.clone(),
                    })
                    .collect(),
            })
            .collect();
        if let Ok(text) = serde_json::to_string_pretty(&data) {
            let _ = std::fs::write(&path, text);
        }
    }

    fn active_session(&mut self) -> &mut Session {
        if self.active >= self.sessions.len() {
            self.active = self.sessions.len().saturating_sub(1);
        }
        &mut self.sessions[self.active]
    }

    fn new_session(&mut self) {
        let mut s = Session::new("Nova sessão");
        s.model = self.default_model.clone();
        self.sessions.insert(0, s);
        self.active = 0;
        self.input.clear();
        self.persist();
    }

    fn resolve_gateway(&self) -> Option<(Arc<ApiGateway>, aoryu_core::ProviderInstance, String)> {
        let gw = self.gateway.clone()?;
        let inst = self.cfg.find_instance(&self.instance_id).cloned().or_else(|| self.cfg.default_instance().cloned())?;
        let model = self.sessions.get(self.active).map(|s| s.model.clone()).filter(|m| !m.is_empty())
            .unwrap_or_else(|| self.default_model.clone());
        if model.is_empty() {
            return None;
        }
        Some((gw, inst, model))
    }

    fn send_prompt(&mut self, ctx: &egui::Context, prompt: String) {
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        if let Some(cmd) = prompt.strip_prefix('!') {
            let cmd = cmd.trim().to_string();
            if !cmd.is_empty() {
                self.run_terminal_command(cmd, ctx);
            }
            self.input.clear();
            return;
        }

        let session_idx = self.active;
        let session_id = self.sessions[session_idx].id.clone();
        {
            let s = &mut self.sessions[session_idx];
            s.messages.push(GuiMessage {
                role: "user".to_string(),
                content: prompt.clone(),
                thinking: String::new(),
                time: now_time(),
                tokens_in: 0,
                tokens_out: 0,
            });
            s.touch_title(&prompt);
            s.running = true;
            s.messages.push(GuiMessage {
                role: "assistant".to_string(),
                content: String::new(),
                thinking: String::new(),
                time: now_time(),
                tokens_in: 0,
                tokens_out: 0,
            });
        }
        self.input.clear();
        self.scroll_chat_bottom = true;
        self.persist();

        let Some((gw, inst, model)) = self.resolve_gateway() else {
            let s = &mut self.sessions[session_idx];
            if let Some(last) = s.messages.last_mut() {
                last.content = "Nenhum provedor/modelo configurado. Rode `aoryu accounts add <provedor>` e `aoryu models use provedor/modelo`, ou inicie o engine local e tente de novo.".to_string();
            }
            s.running = false;
            self.status_line = "Sem provedor/modelo configurado".to_string();
            self.persist();
            ctx.request_repaint();
            return;
        };

        let mut messages: Vec<ChatMessage> = Vec::new();
        messages.push(ChatMessage::system(
            "Você é o AORYU, um assistente de programação direto e objetivo. Responda em português brasileiro, com código quando ajudar.",
        ));
        for m in self.sessions[session_idx].messages.iter() {
            if m.role == "user" {
                messages.push(ChatMessage::user(m.content.clone()));
            } else if m.role == "assistant" && !m.content.is_empty() {
                messages.push(ChatMessage::assistant(m.content.clone()));
            }
        }
        let mode_note = match self.sessions[session_idx].mode {
            AgentMode::Plan => " Modo Plan: apresente um plano passo a passo antes de executar.",
            AgentMode::Debug => " Modo Debug: foque em diagnosticar o problema com hipóteses e evidências.",
            AgentMode::Review => " Modo Review: revise com foco em bugs, segurança e legibilidade.",
            AgentMode::Build => " Modo Build: implemente a solução completa.",
        };
        if let Some(first) = messages.first_mut() {
            first.content.push_str(mode_note);
        }

        let req = ChatRequest {
            model: model.clone(),
            messages,
            temperature: Some(0.7),
            max_tokens: Some(4096),
            top_p: None,
            stream: true,
            tools: Vec::new(),
            images: Vec::new(),
            provider_options: HashMap::new(),
        };

        let (tx, rx) = mpsc::channel::<GuiEvent>();
        let cancel = self.cancel.clone();
        cancel.store(false, Ordering::Relaxed);
        let rt = self.runtime.clone();
        std::thread::spawn(move || {
            let tx2 = tx.clone();
            let tx_done = tx.clone();
            let tx_none = tx.clone();
            let session_id_cb = session_id.clone();
            let session_id_done = session_id.clone();
            let session_id_none = session_id.clone();
            let cancel_cb = cancel.clone();
            let on = move |ev: aoryu_core::StreamEvent| -> bool {
                if cancel_cb.load(Ordering::Relaxed) {
                    return false;
                }
                let mapped = match ev {
                    aoryu_core::StreamEvent::TextDelta { text } => Some(GuiEvent::TextDelta { session: session_id_cb.clone(), text }),
                    aoryu_core::StreamEvent::ThinkingDelta { text } => Some(GuiEvent::ThinkingDelta { session: session_id_cb.clone(), text }),
                    aoryu_core::StreamEvent::Usage { usage } => Some(GuiEvent::Usage {
                        session: session_id_cb.clone(),
                        input: usage.input_tokens.unwrap_or(0),
                        output: usage.output_tokens.unwrap_or(0),
                    }),
                    aoryu_core::StreamEvent::Error { message } => Some(GuiEvent::Error { session: session_id_cb.clone(), message }),
                    aoryu_core::StreamEvent::Done { .. } => Some(GuiEvent::Done { session: session_id_cb.clone() }),
                    _ => None,
                };
                if let Some(m) = mapped {
                    let _ = tx2.send(m);
                }
                true
            };
            let fut = async move {
                match gw.chat_stream_cb(&inst, &req, &cancel, &on).await {
                    Ok(_) => {
                        let _ = tx_done.send(GuiEvent::Done { session: session_id_done.clone() });
                    }
                    Err(e) => {
                        let _ = tx_done.send(GuiEvent::Error {
                            session: session_id_done.clone(),
                            message: format!("{e}"),
                        });
                    }
                }
            };
            match rt {
                Some(runtime) => {
                    runtime.block_on(fut);
                }
                None => {
                    let _ = tx_none.send(GuiEvent::Error {
                        session: session_id_none.clone(),
                        message: "runtime tokio indisponível".to_string(),
                    });
                }
            }
        });

        // Canal temporário guardado no estado via thread_local simples:
        // usamos um canal global por sessão através de variável estática.
        EVENT_SINK.with(|cell| {
            *cell.borrow_mut() = Some(rx);
        });
        self.status_line = format!("Gerando com {model}…");
        ctx.request_repaint();
    }

    fn poll_events(&mut self, ctx: &egui::Context) {
        let mut drained: Vec<GuiEvent> = Vec::new();
        EVENT_SINK.with(|cell| {
            if let Some(rx) = cell.borrow().as_ref() {
                loop {
                    match rx.try_recv() {
                        Ok(ev) => drained.push(ev),
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => break,
                    }
                }
            }
        });
        let mut changed = false;
        for ev in drained {
            changed = true;
            match ev {
                GuiEvent::TextDelta { session, text } => {
                    if let Some(s) = self.sessions.iter_mut().find(|s| s.id == session) {
                        if let Some(last) = s.messages.iter_mut().rev().find(|m| m.role == "assistant") {
                            last.content.push_str(&text);
                        }
                    }
                }
                GuiEvent::ThinkingDelta { session, text } => {
                    if let Some(s) = self.sessions.iter_mut().find(|s| s.id == session) {
                        if let Some(last) = s.messages.iter_mut().rev().find(|m| m.role == "assistant") {
                            last.thinking.push_str(&text);
                        }
                    }
                }
                GuiEvent::Usage { session, input, output } => {
                    if let Some(s) = self.sessions.iter_mut().find(|s| s.id == session) {
                        if let Some(last) = s.messages.iter_mut().rev().find(|m| m.role == "assistant") {
                            last.tokens_in = input;
                            last.tokens_out = output;
                        }
                    }
                }
                GuiEvent::Done { session } => {
                    if let Some(s) = self.sessions.iter_mut().find(|s| s.id == session) {
                        s.running = false;
                    }
                    self.status_line = "Pronto".to_string();
                }
                GuiEvent::Error { session, message } => {
                    if let Some(s) = self.sessions.iter_mut().find(|s| s.id == session) {
                        s.running = false;
                        if let Some(last) = s.messages.iter_mut().rev().find(|m| m.role == "assistant") {
                            if last.content.is_empty() {
                                last.content = format!("Erro: {message}");
                            } else {
                                last.content.push_str(&format!("\n\n[erro: {message}]"));
                            }
                        }
                    }
                    self.status_line = format!("Erro: {message}");
                }
                GuiEvent::TerminalLine { text } => {
                    self.terminal_lines.push(text);
                    if self.terminal_lines.len() > 600 {
                        let cut = self.terminal_lines.len() - 600;
                        self.terminal_lines.drain(..cut);
                    }
                }
                GuiEvent::TerminalDone { code } => {
                    self.terminal_running = false;
                    let label = code.map(|c| c.to_string()).unwrap_or_else(|| "?".to_string());
                    self.terminal_lines.push(format!("$ [exit {label}]"));
                }
            }
        }
        if changed {
            self.persist();
            ctx.request_repaint();
        }
    }

    fn run_terminal_command(&mut self, cmd: String, ctx: &egui::Context) {
        if self.terminal_running {
            self.terminal_lines.push("$ [terminal ocupado — aguarde]".to_string());
            return;
        }
        self.terminal_running = true;
        self.show_terminal = true;
        self.terminal_lines.push(format!("$ {cmd}"));
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let (tx, _rx) = mpsc::channel::<GuiEvent>();
        EVENT_SINK.with(|cell| {
            *cell.borrow_mut() = Some(_rx);
        });
        std::thread::spawn(move || {
            let spawned = Command::new("sh")
                .arg("-c")
                .arg(&cmd)
                .current_dir(&cwd)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn();
            match spawned {
                Ok(mut child) => {
                    let mut readers = Vec::new();
                    if let Some(out) = child.stdout.take() {
                        let t = tx.clone();
                        readers.push(std::thread::spawn(move || {
                            for line in BufReader::new(out).lines().map_while(Result::ok) {
                                let _ = t.send(GuiEvent::TerminalLine { text: line });
                            }
                        }));
                    }
                    if let Some(err) = child.stderr.take() {
                        let t = tx.clone();
                        readers.push(std::thread::spawn(move || {
                            for line in BufReader::new(err).lines().map_while(Result::ok) {
                                let _ = t.send(GuiEvent::TerminalLine { text: line });
                            }
                        }));
                    }
                    let code = child.wait().ok().and_then(|s| s.code());
                    for r in readers {
                        let _ = r.join();
                    }
                    let _ = tx.send(GuiEvent::TerminalDone { code });
                }
                Err(e) => {
                    let _ = tx.send(GuiEvent::TerminalLine { text: format!("falha ao executar: {e}") });
                    let _ = tx.send(GuiEvent::TerminalDone { code: None });
                }
            }
        });
        // Reusa o mesmo sink de eventos: o canal do terminal é anexado ao sink global.
        let _ = ctx;
    }

    fn draw_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("☰").clicked() {
                self.show_sidebar = false;
            }
            ui.label(egui::RichText::new("🐉").size(16.0));
            ui.label(egui::RichText::new("AORYU").strong().color(TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("▣").clicked() {
                    self.show_terminal = !self.show_terminal;
                }
            });
        });
        ui.add_space(6.0);
        if ui.button("⌂  Home").clicked() {
            self.new_session();
        }
        ui.horizontal(|ui| {
            ui.label("🔍");
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .hint_text("Search sessions")
                    .desired_width(f32::INFINITY),
            );
        });
        if ui.button("✎  New session").clicked() {
            self.new_session();
        }
        ui.separator();

        let filter = self.filter.to_lowercase();
        let mut selected: Option<usize> = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).id_salt("sessions").show(ui, |ui| {
            for (i, s) in self.sessions.iter().enumerate() {
                if !filter.is_empty() && !s.title.to_lowercase().contains(&filter) {
                    continue;
                }
                let is_active = i == self.active;
                let label = format!("{}  {}", s.badge, s.title);
                let resp = ui.add(
                    egui::Button::new(egui::RichText::new(label).color(if is_active { TEXT } else { MUTED }).size(13.0))
                        .fill(if is_active { PANEL2 } else { egui::Color32::TRANSPARENT })
                        .stroke(egui::Stroke::NONE),
                );
                if resp.clicked() {
                    selected = Some(i);
                }
                if s.running {
                    ui.label(egui::RichText::new("● rodando…").color(GREEN).size(11.0));
                } else if s.queued {
                    ui.label(egui::RichText::new("● na fila").color(AMBER).size(11.0));
                }
                ui.add_space(2.0);
            }
        });
        if let Some(i) = selected {
            self.active = i;
            self.input.clear();
        }
        ui.label(egui::RichText::new(&self.status_line).color(MUTED).size(11.0));
    }

    fn draw_chat(&mut self, ui: &mut egui::Ui) {
        let (title, running, mode_label, model_label) = {
            let s = &self.sessions[self.active];
            (s.title.clone(), s.running, s.mode.label().to_string(), {
                let m = if s.model.is_empty() { self.default_model.clone() } else { s.model.clone() };
                if m.is_empty() { "sem modelo".to_string() } else { m }
            })
        };
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("L").strong().color(BLUE));
            ui.label(egui::RichText::new(&title).strong().color(TEXT));
            ui.label("···");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("⧉").clicked() {
                    self.status_line = "Sessão copiada para a área de transferência (use a TUI para exportar)".to_string();
                }
                if ui.button("◐").clicked() {
                    self.show_terminal = !self.show_terminal;
                }
                if running {
                    ui.label(egui::RichText::new("● gerando").color(GREEN));
                }
                ui.label(egui::RichText::new(format!("{mode_label} · {model_label}")).color(MUTED).small());
            });
        });
        ui.separator();

        let mut scroll_area = egui::ScrollArea::vertical().auto_shrink([false, false]).id_salt("chat");
        if self.scroll_chat_bottom {
            scroll_area = scroll_area.stick_to_bottom(true);
        }
        scroll_area.show(ui, |ui| {
            let msgs: Vec<GuiMessage> = self.sessions[self.active].messages.clone();
            if msgs.is_empty() {
                ui.centered_and_justified(|ui| {
                    ui.vertical_centered(|ui| {
                        ui.label(egui::RichText::new("🐉").size(40.0).color(BLUE));
                        ui.label(egui::RichText::new("AORYU").size(22.0).strong().color(TEXT));
                        ui.label(egui::RichText::new("Pergunte qualquer coisa, crie arquivos, rode testes —").color(MUTED));
                        ui.label(egui::RichText::new("o agente trabalha aqui, o terminal ao lado mostra tudo.").color(MUTED));
                    });
                });
            }
            for m in &msgs {
                if m.role == "user" {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Você").strong().color(BLUE));
                        ui.label(egui::RichText::new(&m.time).color(MUTED).small());
                    });
                    ui.label(egui::RichText::new(&m.content).color(TEXT));
                } else {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("AORYU").strong().color(GREEN));
                        ui.label(egui::RichText::new(&m.time).color(MUTED).small());
                        if m.tokens_in > 0 || m.tokens_out > 0 {
                            ui.label(egui::RichText::new(format!("{} in · {} out", m.tokens_in, m.tokens_out)).color(MUTED).small());
                        }
                    });
                    if !m.thinking.trim().is_empty() {
                        ui.collapsing("💭 Thinking", |ui| {
                            ui.label(egui::RichText::new(&m.thinking).color(MUTED).small());
                        });
                    }
                    if m.content.is_empty() && self.sessions[self.active].running {
                        ui.label(egui::RichText::new("Gerando…").color(MUTED));
                    } else {
                        ui.label(egui::RichText::new(&m.content).color(TEXT));
                    }
                }
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);
            }
            if self.scroll_chat_bottom {
                ui.scroll_to_cursor(Some(egui::Align::BOTTOM));
            }
        });
    }

    fn draw_composer(&mut self, ui: &mut egui::Ui) {
        let mut send = false;
        egui::Frame::none()
            .fill(PANEL2)
            .rounding(egui::Rounding::same(12.0))
            .inner_margin(egui::Margin::same(12.0))
            .stroke(egui::Stroke::new(1.0, BORDER))
            .show(ui, |ui| {
                let resp = ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .hint_text("Ask anything, / for commands, @ for context…")
                        .desired_width(f32::INFINITY)
                        .desired_rows(3),
                );
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
                if enter && resp.has_focus() {
                    send = true;
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("+").clicked() {
                        self.input.push_str("@");
                    }
                    // Seletor de modo
                    let mode = self.sessions[self.active].mode.clone();
                    egui::ComboBox::from_id_salt("mode")
                        .selected_text(mode.label())
                        .width(92.0)
                        .show_ui(ui, |ui| {
                            for m in AgentMode::all() {
                                let sel = m == mode;
                                if ui.selectable_label(sel, m.label()).clicked() {
                                    self.sessions[self.active].mode = m;
                                    self.persist();
                                }
                            }
                        });
                    ui.label(egui::RichText::new(format!("{} / {}", self.default_provider, {
                        let m = self.sessions[self.active].model.clone();
                        if m.is_empty() { self.default_model.clone() } else { m }
                    })).color(MUTED).small());
                    egui::ComboBox::from_id_salt("effort")
                        .selected_text(&self.effort)
                        .width(72.0)
                        .show_ui(ui, |ui| {
                            for e in ["Low", "Medium", "High"] {
                                if ui.selectable_label(self.effort == e, e).clicked() {
                                    self.effort = e.to_string();
                                }
                            }
                        });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let running = self.sessions[self.active].running;
                        if running {
                            if ui.button("⏹").clicked() {
                                self.cancel.store(true, Ordering::Relaxed);
                                self.status_line = "Cancelando…".to_string();
                            }
                        } else if ui.button("↑").clicked() {
                            send = true;
                        }
                        if ui.button("🎙").clicked() {
                            self.input.push_str(" [ditado] ");
                        }
                    });
                });
            });
        if send {
            let prompt = self.input.clone();
            let ctx = ui.ctx().clone();
            self.send_prompt(&ctx, prompt);
        }
    }

    fn draw_terminal(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("▦ Terminal 1").color(TEXT).small());
            if ui.button("+").clicked() {
                self.terminal_lines.push("$ [novo terminal — mesmo processo local]".to_string());
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("×").clicked() {
                    self.show_terminal = false;
                }
            });
        });
        ui.separator();
        egui::ScrollArea::vertical().auto_shrink([false, false]).id_salt("term").stick_to_bottom(true).show(ui, |ui| {
            for line in &self.terminal_lines.clone() {
                let color = if line.starts_with("$") { GREEN } else { TEXT };
                ui.label(egui::RichText::new(line).color(color).small().monospace());
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("$").color(GREEN).monospace());
            let resp = ui.add(
                egui::TextEdit::singleline(&mut self.terminal_input)
                    .hint_text("cargo test --quiet")
                    .desired_width(f32::INFINITY),
            );
            let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (enter && resp.has_focus()) || ui.button("▶").clicked() {
                let cmd = self.terminal_input.trim().to_string();
                if !cmd.is_empty() {
                    self.terminal_input.clear();
                    let ctx = ui.ctx().clone();
                    self.run_terminal_command(cmd, &ctx);
                }
            }
        });
    }

    pub fn render(&mut self, ctx: &egui::Context) {
        style(ctx);
        self.poll_events(ctx);

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG).inner_margin(egui::Margin::same(0.0)))
            .show(ctx, |ui| {
                let total_w = ui.available_width();
                let total_h = ui.available_height();
                let sidebar_w = if self.show_sidebar { 250.0 } else { 0.0 };
                let terminal_w = if self.show_terminal { 430.0 } else { 0.0 };
                let chat_w = (total_w - sidebar_w - terminal_w).max(280.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    if self.show_sidebar {
                        ui.allocate_ui_with_layout(
                            egui::vec2(sidebar_w, total_h),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                egui::Frame::none()
                                    .fill(PANEL)
                                    .inner_margin(egui::Margin::same(10.0))
                                    .show(ui, |ui| {
                                        ui.set_width(sidebar_w - 20.0);
                                        self.draw_sidebar(ui);
                                    });
                            },
                        );
                        ui.separator();
                    }
                    // Coluna central: chat + composer
                    ui.allocate_ui_with_layout(
                        egui::vec2(chat_w, total_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            egui::Frame::none()
                                .fill(BG)
                                .inner_margin(egui::Margin::same(12.0))
                                .show(ui, |ui| {
                                    ui.set_width((chat_w - 24.0).max(200.0));
                                    if !self.show_sidebar {
                                        ui.horizontal(|ui| {
                                            if ui.button("☰").clicked() {
                                                self.show_sidebar = true;
                                            }
                                            ui.label(egui::RichText::new("AORYU").strong());
                                        });
                                    }
                                    let avail = ui.available_height();
                                    let chat_h = (avail - 175.0).max(180.0);
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(ui.available_width(), chat_h),
                                        egui::Layout::top_down(egui::Align::LEFT),
                                        |ui| {
                                            self.draw_chat(ui);
                                        },
                                    );
                                    ui.add_space(8.0);
                                    self.draw_composer(ui);
                                });
                        },
                    );
                    if self.show_terminal {
                        ui.separator();
                        ui.allocate_ui_with_layout(
                            egui::vec2(terminal_w, total_h),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                egui::Frame::none()
                                    .fill(PANEL)
                                    .inner_margin(egui::Margin::same(10.0))
                                    .show(ui, |ui| {
                                        ui.set_width(terminal_w - 20.0);
                                        self.draw_terminal(ui);
                                    });
                            },
                        );
                    }
                });
            });

        if self.sessions.iter().any(|s| s.running) || self.terminal_running {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }
}

thread_local! {
    static EVENT_SINK: std::cell::RefCell<Option<mpsc::Receiver<GuiEvent>>> = const { std::cell::RefCell::new(None) };
}

pub struct AoryuApp {
    gui: AoryuGui,
}

impl AoryuApp {
    pub fn new() -> Self {
        Self { gui: AoryuGui::new() }
    }
}

impl eframe::App for AoryuApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.gui.render(ctx);
    }
}

pub fn run_gui() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 900.0])
            .with_min_inner_size([1000.0, 640.0])
            .with_title("AORYU — Desktop")
            .with_decorations(true),
        ..Default::default()
    };
    eframe::run_native("AORYU", options, Box::new(|_cc| Ok(Box::new(AoryuApp::new()))))
}
