//! AORYU TUI — THE BLUE DRAGON
//!
//! Interface terminal com Ratatui + Crossterm:
//! - Autocompletar de comandos slash (popup com Tab/Enter/setas/clique e rolagem).
//! - Abas clicáveis no cabeçalho e botões clicáveis (Direcionar/Cancelar).
//! - Fila de tasks: mensagem enviada com task ativa entra na fila.
//! - Steer: `/steer <texto>` ou botão "Direcionar" sobrescreve a task ativa.
//! - Input com cursor editável (←/→/Home/End/Delete), histórico (↑/↓) e
//!   rolagem horizontal quando o texto é maior que a caixa.
//! - Thinking e texto em tempo real, status do motor, ferramentas em execução.
//! - Contexto do modelo, diffs e arquivos gerados/modificados (estilo git).
//! - Todos os buffers são limitados para não crescer a memória sem limite.

pub mod commands;
pub mod dragon;
pub mod theme;

use anyhow::Result;
use aoryu_core::{sysinfo, AoryuConfig};
use commands::{complete_command, filter_commands, split_command, SLASH_COMMANDS};
use crossterm::{
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind,
        KeyModifiers, MouseButton, MouseEventKind,
    },
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use dragon::{current_frame, unicode_supported, DragonState};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph, Wrap},
    Frame, Terminal,
};
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, Stdout};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

// Limites fixos (regra de produção: memória limitada).
const MAX_MESSAGES: usize = 300;
const MAX_LOGS: usize = 500;
const MAX_LIVE_TEXT: usize = 24_000;
const MAX_THINKING: usize = 12_000;
const MAX_TOOL_ACTIVITIES: usize = 60;
const MAX_DIFF_CHARS: usize = 120_000;
const MAX_GIT_LINES: usize = 300;
const MAX_HISTORY: usize = 100;
const POPUP_MAX_ROWS: usize = 8;

/// Pedido de task enviado à thread do motor (nunca bloqueia a UI).
#[derive(Debug, Clone)]
pub struct SubmitRequest {
    pub task_id: u64,
    pub prompt: String,
    /// plan | build | debug | review
    pub mode: String,
}

/// Resultado executado pelo agente (retornado do worker)
#[derive(Debug, Clone)]
pub struct AgentResult {
    pub final_text: String,
    pub steps: u32,
    pub tool_calls_made: Vec<String>,
    pub changed_files: BTreeMap<String, FileChangeKind>,
    pub git_diff: Option<String>,
}

/// Comandos da UI para o worker do motor.
#[derive(Debug, Clone)]
pub enum UiCommand {
    Submit(SubmitRequest),
    Steer { task_id: u64, text: String },
    Cancel { task_id: u64 },
    /// Limpa a memória da conversa no worker (/clear).
    ClearHistory,
    /// Define a skill ativa no worker (/skills <nome> | /skills off).
    SetSkill(Option<String>),
    /// Inicia uma nova sessão (limpa conversa e contexto).
    NewSession,
    /// Reseta a task ativa e contexto.
    ResetSession,
    /// Compacta o contexto da sessão atual.
    CompactContext,
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileChangeKind {
    Created,
    Modified,
    Deleted,
}

impl FileChangeKind {
    pub fn label(&self) -> &'static str {
        match self {
            FileChangeKind::Created => "novo",
            FileChangeKind::Modified => "modificado",
            FileChangeKind::Deleted => "removido",
        }
    }
    pub fn mark(&self) -> &'static str {
        match self {
            FileChangeKind::Created => "+",
            FileChangeKind::Modified => "~",
            FileChangeKind::Deleted => "-",
        }
    }
}

/// Eventos do motor para a UI (streaming, ferramentas, diffs, uso).
#[derive(Debug, Clone)]
pub enum TuiEvent {
    TaskStarted { task_id: u64 },
    Stage { task_id: u64, stage: String },
    Thinking { task_id: u64, text: String },
    Text { task_id: u64, text: String },
    ToolStart { task_id: u64, tool: String, detail: String },
    ToolEnd { task_id: u64, tool: String, ok: bool, duration_ms: u64, summary: String },
    FileChanged { task_id: u64, path: String, kind: FileChangeKind },
    Changes { task_id: u64, git_status: Vec<String>, diff_stat: String, diff: String },
    Usage { task_id: u64, input_tokens: Option<u64>, output_tokens: Option<u64>, context_window: Option<u64> },
    Steered { task_id: u64, accepted: bool },
    TaskDone { task_id: u64, ok: bool, text: String, error: Option<String>, steps: u32 },
}

/// Ponte bidirecional entre a TUI e o worker do motor.
pub struct TuiBridge {
    pub commands: Sender<UiCommand>,
    pub events: Receiver<TuiEvent>,
    pub model: String,
    pub context_window: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Chat,
    Providers,
    Models,
    Agents,
    System,
    Logs,
    Changes,
}

impl Panel {
    pub fn label(&self) -> &'static str {
        match self {
            Panel::Chat => "Chat",
            Panel::Providers => "Providers",
            Panel::Models => "Models",
            Panel::Agents => "Agents",
            Panel::System => "System",
            Panel::Logs => "Logs",
            Panel::Changes => "Diffs",
        }
    }
    pub fn all() -> [Panel; 7] {
        [
            Panel::Chat,
            Panel::Providers,
            Panel::Models,
            Panel::Agents,
            Panel::System,
            Panel::Logs,
            Panel::Changes,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Author {
    User,
    Agent,
    System,
    Alert,
}

#[derive(Debug, Clone)]
struct ChatEntry {
    author: Author,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolStatus {
    Running,
    Ok,
    Err,
}

#[derive(Debug, Clone)]
struct ToolActivity {
    tool: String,
    detail: String,
    status: ToolStatus,
    duration_ms: u64,
    summary: String,
}

struct ActiveTask {
    task_id: u64,
    prompt: String,
    stage: String,
    thinking: String,
    streaming: String,
    tools: Vec<ToolActivity>,
    started: Instant,
}

pub struct TuiState {
    pub panel: Panel,
    pub dragon_state: DragonState,
    pub input: String,
    /// Posição do cursor no input (índice em chars, 0..=len).
    input_cursor: usize,
    /// Deslocamento horizontal (em chars) para manter o cursor visível.
    input_scroll: usize,
    /// Histórico de prompts enviados (↑/↓ quando o popup está fechado).
    history: Vec<String>,
    history_pos: Option<usize>,
    messages: Vec<ChatEntry>,
    logs: Vec<String>,
    boot_tick: u64,
    boot_started: Instant,
    show_boot: bool,
    config: AoryuConfig,
    sysinfo: sysinfo::SystemInfo,
    providers_count: usize,
    accounts_count: usize,
    models_count: usize,
    // Rolagem do chat: `follow` gruda no fim; `scroll_back` sobe linhas.
    follow: bool,
    scroll_back: usize,
    // Fila e task ativa.
    queue: VecDeque<String>,
    active: Option<ActiveTask>,
    next_task_id: u64,
    mode: String,
    /// Skill .md ativa (injetada no prompt do agente pelo worker).
    active_skill: Option<String>,
    steering_focus: bool,
    quit: bool,
    commands_tx: Option<Sender<UiCommand>>,
    // Contexto/uso reportado pelo modelo.
    model_label: String,
    context_window: Option<u64>,
    last_input_tokens: Option<u64>,
    last_output_tokens: Option<u64>,
    // Mudanças no workspace (estilo git).
    changed_files: BTreeMap<String, FileChangeKind>,
    git_status: Vec<String>,
    diff_stat: String,
    diff_text: String,
    // Popup de comandos slash e regiões clicáveis.
    popup_dismissed: bool,
    /// Mouse capturado para cliques na UI; F8 alterna para modo seleção (mouse livre).
    mouse_capture: bool,
    popup_selected: usize,
    popup_rect: Option<Rect>,
    popup_indices: Vec<usize>,
    steer_btn_rect: Option<Rect>,
    cancel_btn_rect: Option<Rect>,
    input_rect: Option<Rect>,
    tab_rects: Vec<(Panel, Rect)>,
}

impl TuiState {
    pub fn new(config: AoryuConfig) -> Self {
        Self {
            panel: Panel::Chat,
            dragon_state: DragonState::Awakening,
            input: String::new(),
            input_cursor: 0,
            input_scroll: 0,
            history: Vec::new(),
            history_pos: None,
            messages: vec![ChatEntry {
                author: Author::Agent,
                text: "Dragão desperto. Descreva sua tarefa, use / para comandos (Tab completa) ou F1-F7 / clique nas abas para painéis. Ctrl+C sai.".to_string(),
            }],
            logs: Vec::new(),
            boot_tick: 0,
            boot_started: Instant::now(),
            show_boot: true,
            config,
            sysinfo: sysinfo::collect(),
            providers_count: 0,
            accounts_count: 0,
            models_count: 0,
            follow: true,
            scroll_back: 0,
            queue: VecDeque::new(),
            active: None,
            next_task_id: 1,
            mode: "build".to_string(),
            active_skill: None,
            steering_focus: false,
            quit: false,
            commands_tx: None,
            model_label: "—".to_string(),
            context_window: None,
            last_input_tokens: None,
            last_output_tokens: None,
            changed_files: BTreeMap::new(),
            git_status: Vec::new(),
            diff_stat: String::new(),
            diff_text: String::new(),
            popup_dismissed: false,
            mouse_capture: false,
            popup_selected: 0,
            popup_rect: None,
            popup_indices: Vec::new(),
            steer_btn_rect: None,
            cancel_btn_rect: None,
            input_rect: None,
            tab_rects: Vec::new(),
        }
    }

    pub fn log(&mut self, line: impl Into<String>) {
        self.logs.push(line.into());
        if self.logs.len() > MAX_LOGS {
            let n = self.logs.len() - MAX_LOGS;
            self.logs.drain(..n);
        }
    }

    fn push_message(&mut self, author: Author, text: impl Into<String>) {
        self.messages.push(ChatEntry { author, text: text.into() });
        if self.messages.len() > MAX_MESSAGES {
            let n = self.messages.len() - MAX_MESSAGES;
            self.messages.drain(..n);
        }
        if self.follow {
            self.scroll_back = 0;
        }
    }

    // ---- Edição do input com cursor ----

    fn char_to_byte(&self, char_idx: usize) -> usize {
        self.input.char_indices().nth(char_idx).map(|(i, _)| i).unwrap_or(self.input.len())
    }

    fn set_input(&mut self, text: String) {
        self.input = text;
        self.input_cursor = self.input.chars().count();
        self.input_scroll = 0;
        self.popup_dismissed = false;
        self.popup_selected = 0;
    }

    fn input_insert_char(&mut self, c: char) {
        let byte = self.char_to_byte(self.input_cursor);
        self.input.insert(byte, c);
        self.input_cursor += 1;
        self.popup_dismissed = false;
        self.popup_selected = 0;
        self.history_pos = None;
    }

    fn input_backspace(&mut self) {
        if self.input_cursor == 0 {
            return;
        }
        let end = self.char_to_byte(self.input_cursor);
        let start = self.char_to_byte(self.input_cursor - 1);
        self.input.replace_range(start..end, "");
        self.input_cursor -= 1;
        self.popup_dismissed = false;
        self.popup_selected = 0;
        self.history_pos = None;
    }

    fn input_delete(&mut self) {
        let len = self.input.chars().count();
        if self.input_cursor >= len {
            return;
        }
        let start = self.char_to_byte(self.input_cursor);
        let end = self.char_to_byte(self.input_cursor + 1);
        self.input.replace_range(start..end, "");
        self.history_pos = None;
    }

    fn input_move_left(&mut self) {
        self.input_cursor = self.input_cursor.saturating_sub(1);
    }

    fn input_move_right(&mut self) {
        let len = self.input.chars().count();
        self.input_cursor = (self.input_cursor + 1).min(len);
    }

    fn input_home(&mut self) {
        self.input_cursor = 0;
    }

    fn input_end(&mut self) {
        self.input_cursor = self.input.chars().count();
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let pos = match self.history_pos {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(p) => p - 1,
        };
        self.history_pos = Some(pos);
        let text = self.history[pos].clone();
        self.set_input(text);
        self.popup_dismissed = true;
    }

    fn history_next(&mut self) {
        match self.history_pos {
            None => {}
            Some(p) if p + 1 < self.history.len() => {
                self.history_pos = Some(p + 1);
                let text = self.history[p + 1].clone();
                self.set_input(text);
                self.popup_dismissed = true;
            }
            Some(_) => {
                self.history_pos = None;
                self.set_input(String::new());
                self.popup_dismissed = true;
            }
        }
    }

    fn remember_history(&mut self, text: &str) {
        if self.history.last().map(|h| h.as_str()) != Some(text) {
            self.history.push(text.to_string());
            if self.history.len() > MAX_HISTORY {
                let n = self.history.len() - MAX_HISTORY;
                self.history.drain(..n);
            }
        }
        self.history_pos = None;
    }

    /// Envia um prompt: roda agora se ocioso, ou entra na fila (como no GPT).
    fn submit_prompt(&mut self, prompt: String) {
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        self.remember_history(&prompt);
        self.push_message(Author::User, prompt.clone());
        self.log(format!("usuário: {}", preview(&prompt, 120)));
        if self.active.is_some() {
            self.queue.push_back(prompt.clone());
            self.log(format!("task em fila (posição {}): {}", self.queue.len(), preview(&prompt, 80)));
            self.push_message(
                Author::System,
                format!("Task em fila (#{}). Ela começa quando a atual terminar. Use /steer <texto> para direcionar a atual.", self.queue.len()),
            );
            return;
        }
        self.dispatch(prompt);
    }

    fn dispatch(&mut self, prompt: String) {
        let task_id = self.next_task_id;
        self.next_task_id = self.next_task_id.wrapping_add(1);
        let started = self.commands_tx.as_ref().map(|tx| {
            tx.send(UiCommand::Submit(SubmitRequest {
                task_id,
                prompt: prompt.clone(),
                mode: self.mode.clone(),
            }))
            .is_ok()
        });
        match started {
            Some(true) => {
                self.active = Some(ActiveTask {
                    task_id,
                    prompt,
                    stage: "Iniciando".to_string(),
                    thinking: String::new(),
                    streaming: String::new(),
                    tools: Vec::new(),
                    started: Instant::now(),
                });
                self.dragon_state = DragonState::Thinking;
                self.follow = true;
                self.scroll_back = 0;
            }
            _ => {
                self.dragon_state = DragonState::Alert;
                self.push_message(
                    Author::Alert,
                    "Motor da TUI indisponível. Use `aoryu chat` ou reinicie a TUI.",
                );
                self.dispatch_next();
            }
        }
    }

    fn dispatch_next(&mut self) {
        if self.active.is_some() {
            return;
        }
        if let Some(next) = self.queue.pop_front() {
            self.log(format!("iniciando próxima task da fila: {}", preview(&next, 80)));
            self.dispatch(next);
        }
    }

    fn cancel_active(&mut self) {
        if let Some(active) = &self.active {
            if let Some(tx) = &self.commands_tx {
                let _ = tx.send(UiCommand::Cancel { task_id: active.task_id });
                self.log(format!("cancelamento solicitado (task #{})", active.task_id));
            }
        } else {
            self.push_message(Author::System, "Nenhuma task ativa para cancelar.");
        }
    }

    fn steer(&mut self, text: String) {
        let text = text.trim().to_string();
        if text.is_empty() {
            self.push_message(Author::System, "Uso: /steer <texto> — direciona a task ativa.");
            return;
        }
        if let Some(active) = &self.active {
            if let Some(tx) = &self.commands_tx {
                let _ = tx.send(UiCommand::Steer { task_id: active.task_id, text: text.clone() });
                self.log(format!("steer enviado: {}", preview(&text, 100)));
                self.push_message(Author::System, format!("Direcionando a task ativa: {text}"));
            }
        } else if let Some(last) = self.queue.back_mut() {
            *last = text.clone();
            self.push_message(Author::System, format!("Última task em fila substituída por: {text}"));
        } else {
            self.log("steer sem task ativa; iniciando nova task".to_string());
            self.push_message(Author::User, text.clone());
            self.dispatch(text);
        }
    }

    fn execute_slash(&mut self, input: &str) {
        let (name, args) = split_command(input);
        match name {
            "/help" => {
                let list: Vec<String> = SLASH_COMMANDS
                    .iter()
                    .map(|c| {
                        if c.args.is_empty() {
                            format!("  {:<10} {}", c.name, c.description)
                        } else {
                            format!("  {:<10} {:<24} {}", c.name, c.args, c.description)
                        }
                    })
                    .collect();
                self.push_message(Author::System, format!("Comandos:\n{}", list.join("\n")));
            }
            "/clear" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::ClearHistory);
                }
                self.messages.clear();
                self.push_message(Author::Agent, "Conversa e memória do motor limpas. Descreva a próxima task.");
            }
            "/steer" => self.steer(args.to_string()),
            "/cancel" => self.cancel_active(),
            "/queue" => {
                if args.eq_ignore_ascii_case("clear") {
                    let n = self.queue.len();
                    self.queue.clear();
                    self.push_message(Author::System, format!("Fila limpa ({n} task(s) removida(s))."));
                } else if self.queue.is_empty() {
                    self.push_message(Author::System, "Fila vazia.");
                } else {
                    let items: Vec<String> = self
                        .queue
                        .iter()
                        .enumerate()
                        .map(|(i, q)| format!("  {}. {}", i + 1, preview(q, 100)))
                        .collect();
                    self.push_message(Author::System, format!("Fila ({}):\n{}", self.queue.len(), items.join("\n")));
                }
            }
            "/status" => {
                let active = match &self.active {
                    Some(a) => format!(
                        "#{} {} · {} · {:.1}s · {} ferramenta(s)",
                        a.task_id,
                        a.stage,
                        preview(&a.prompt, 60),
                        a.started.elapsed().as_secs_f32(),
                        a.tools.len()
                    ),
                    None => "ocioso".to_string(),
                };
                let msg = format!(
                    "Motor: {}\nModelo: {}\nModo: {}\nSkill ativa: {}\nTask ativa: {}\nFila: {}\nContexto: {}\nArquivos alterados: {}",
                    self.dragon_state.label(),
                    self.model_label,
                    self.mode,
                    self.active_skill.as_deref().unwrap_or("nenhuma"),
                    active,
                    self.queue.len(),
                    self.context_label(),
                    self.changed_files.len()
                );
                self.push_message(Author::System, msg);
            }
            "/context" => {
                let msg = self.context_detail();
                self.push_message(Author::System, msg);
            }
            "/diff" | "/files" => {
                self.panel = Panel::Changes;
                self.scroll_back = 0;
            }
            "/mode" => {
                let m = args.to_ascii_lowercase();
                if matches!(m.as_str(), "plan" | "build" | "debug" | "review") {
                    self.mode = m.clone();
                    self.push_message(Author::System, format!("Modo do agente: {m}"));
                } else {
                    self.push_message(Author::System, "Uso: /mode plan|build|debug|review");
                }
            }
            "/model" => {
                let m = self.model_label.clone();
                let ctx = self.context_label();
                self.push_message(Author::System, format!("Modelo ativo: {m} · contexto {ctx}"));
            },
            "/new" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::NewSession);
                }
                self.push_message(Author::System, "Nova sessão iniciada. Use /reset para voltar ao contexto anterior.");
            },
            "/reset" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::ResetSession);
                }
                self.active_skill = None;
                self.messages.clear();
                self.push_message(Author::Agent, "Sessão resetada. Contexto limpo. Descreva a próxima task.");
            },
            "/compact" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::CompactContext);
                }
                self.push_message(Author::System, "Contexto compactado. Apenas o essencial permanece.");
            }
            "/skills" => match args.trim() {
                "" => {
                    let list = aoryu_core::skills::list_skills();
                    if list.is_empty() {
                        self.push_message(Author::System, aoryu_core::skills::usage_hint());
                    } else {
                        let mut lines = vec![format!("Skills disponíveis ({}):", list.len())];
                        for s in &list {
                            lines.push(format!(
                                "  {:<16} [{}] {} — {}",
                                s.name,
                                s.source,
                                s.summary,
                                s.path.display()
                            ));
                        }
                        if let Some(active) = &self.active_skill {
                            lines.push(format!("Skill ativa: {active}"));
                        }
                        lines.push("Use /skills <nome> para ativar e /skills off para desativar.".into());
                        self.push_message(Author::System, lines.join("\n"));
                    }
                }
                "off" | "none" => {
                    self.active_skill = None;
                    if let Some(tx) = &self.commands_tx {
                        let _ = tx.send(UiCommand::SetSkill(None));
                    }
                    self.push_message(Author::System, "Skill desativada.");
                }
                name => match aoryu_core::skills::load_skill(name) {
                    Ok((path, _)) => {
                        let n = name.trim().trim_end_matches(".md").to_string();
                        self.active_skill = Some(n.clone());
                        if let Some(tx) = &self.commands_tx {
                            let _ = tx.send(UiCommand::SetSkill(Some(n.clone())));
                        }
                        self.push_message(
                            Author::System,
                            format!("Skill ativada: {n} ({}) — vale para as próximas mensagens.", path.display()),
                        );
                    }
                    Err(e) => {
                        let mut msg = e.to_string();
                        let list = aoryu_core::skills::list_skills();
                        if list.is_empty() {
                            msg.push_str(&format!("\n{}", aoryu_core::skills::usage_hint()));
                        } else {
                            msg.push_str(&format!(
                                "\nDisponíveis: {}",
                                list.iter().map(|s| s.name.clone()).collect::<Vec<_>>().join(", ")
                            ));
                        }
                        self.push_message(Author::Alert, msg);
                    }
                },
            },
            "/remember" => {
                let text = args.trim();
                if text.is_empty() {
                    self.push_message(
                        Author::System,
                        "Uso: /remember <texto> — guarda o fato em MEMORY.md para todas as sessões.",
                    );
                } else {
                    match aoryu_core::memory_md::append_memory(text) {
                        Ok(path) => self.push_message(
                            Author::System,
                            format!("Memória gravada em {}. O agente vai lembrar em todas as sessões.", path.display()),
                        ),
                        Err(e) => self.push_message(Author::Alert, format!("Falha ao gravar memória: {e}")),
                    }
                }
            }
            "/memory" => self.push_message(Author::System, aoryu_core::memory_md::for_display()),
            "/quit" => {
                self.quit = true;
            }
            other => {
                self.push_message(Author::Alert, format!("Comando desconhecido: {other} (use /help)"));
            }
        }
    }

    fn context_label(&self) -> String {
        match self.context_window {
            Some(win) if win > 0 => {
                let used = self.estimated_context_tokens();
                format!("~{} / {} tok ({:.0}%)", compact_num(used), compact_num(win), (used as f64 / win as f64) * 100.0)
            }
            _ => format!("~{} tok (janela desconhecida)", compact_num(self.estimated_context_tokens())),
        }
    }

    fn context_detail(&self) -> String {
        let used = self.estimated_context_tokens();
        let mut out = format!("Contexto estimado: {} tokens", compact_num(used));
        match self.context_window {
            Some(w) if w > 0 => out.push_str(&format!(" de {} ({:.1}%)", compact_num(w), used as f64 / w as f64 * 100.0)),
            _ => out.push_str(" (janela do modelo desconhecida no catálogo)"),
        }
        if let Some(i) = self.last_input_tokens {
            out.push_str(&format!("\nÚltimo reportado pelo provedor: {} entrada", compact_num(i)));
        }
        if let Some(o) = self.last_output_tokens {
            out.push_str(&format!(" · {} saída", compact_num(o)));
        }
        out
    }

    /// Estimativa honesta: ~4 caracteres por token (não é contagem exata).
    fn estimated_context_tokens(&self) -> u64 {
        let mut chars = 0usize;
        for m in &self.messages {
            chars += m.text.chars().count() + 16;
        }
        if let Some(a) = &self.active {
            chars += a.thinking.chars().count() + a.streaming.chars().count() + a.prompt.chars().count();
        }
        (chars / 4) as u64
    }

    fn handle_event(&mut self, ev: TuiEvent) {
        match ev {
            TuiEvent::TaskStarted { task_id } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        a.stage = "Pensando".to_string();
                    }
                }
                self.dragon_state = DragonState::Thinking;
            }
            TuiEvent::Stage { task_id, stage } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        a.stage = stage.clone();
                    }
                }
                self.dragon_state = dragon_for_stage(&stage);
                self.log(format!("motor: {stage}"));
            }
            TuiEvent::Thinking { task_id, text } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        if a.thinking.is_empty() {
                            a.stage = "Pensando".to_string();
                        }
                        push_bounded(&mut a.thinking, &text, MAX_THINKING);
                    }
                }
                if self.active.is_some() {
                    self.dragon_state = DragonState::Thinking;
                }
            }
            TuiEvent::Text { task_id, text } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        if a.streaming.is_empty() {
                            a.stage = "Gerando".to_string();
                        }
                        push_bounded(&mut a.streaming, &text, MAX_LIVE_TEXT);
                    }
                }
                if self.active.is_some() {
                    self.dragon_state = DragonState::Working;
                }
                if self.follow {
                    self.scroll_back = 0;
                }
            }
            TuiEvent::ToolStart { task_id, tool, detail } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        a.stage = stage_for_tool(&tool, &detail);
                        a.tools.push(ToolActivity {
                            tool: tool.clone(),
                            detail: detail.clone(),
                            status: ToolStatus::Running,
                            duration_ms: 0,
                            summary: String::new(),
                        });
                        if a.tools.len() > MAX_TOOL_ACTIVITIES {
                            let n = a.tools.len() - MAX_TOOL_ACTIVITIES;
                            a.tools.drain(..n);
                        }
                    }
                }
                self.dragon_state = DragonState::Working;
                self.log(format!("ferramenta: {tool} {detail}"));
            }
            TuiEvent::ToolEnd { task_id, tool, ok, duration_ms, summary } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        if let Some(t) = a.tools.iter_mut().rev().find(|t| t.tool == tool && t.status == ToolStatus::Running) {
                            t.status = if ok { ToolStatus::Ok } else { ToolStatus::Err };
                            t.duration_ms = duration_ms;
                            t.summary = sanitize_line(&summary, 160);
                        }
                    }
                }
                self.log(format!(
                    "ferramenta {} {} ({} ms){}",
                    tool,
                    if ok { "ok" } else { "erro" },
                    duration_ms,
                    if summary.is_empty() { String::new() } else { format!(": {}", sanitize_line(&summary, 100)) }
                ));
            }
            TuiEvent::FileChanged { task_id: _, path, kind } => {
                self.changed_files.insert(path.clone(), kind);
                self.log(format!("arquivo {}: {path}", kind.label()));
            }
            TuiEvent::Changes { task_id: _, git_status, diff_stat, diff } => {
                self.git_status = git_status.into_iter().take(MAX_GIT_LINES).collect();
                self.diff_stat = truncate_chars(&diff_stat, 20_000);
                self.diff_text = truncate_chars(&diff, MAX_DIFF_CHARS);
                if self.changed_files.is_empty() {
                    for line in &self.git_status {
                        if let Some((mark, path)) = parse_git_status_line(line) {
                            self.changed_files.insert(path, mark);
                        }
                    }
                }
            }
            TuiEvent::Usage { task_id: _, input_tokens, output_tokens, context_window } => {
                if let Some(w) = context_window {
                    if w > 0 {
                        self.context_window = Some(w);
                    }
                }
                if let Some(i) = input_tokens {
                    self.last_input_tokens = Some(i);
                }
                if let Some(o) = output_tokens {
                    self.last_output_tokens = Some(o);
                }
            }
            TuiEvent::Steered { task_id, accepted } => {
                self.log(format!(
                    "steer task #{}: {}",
                    task_id,
                    if accepted { "aceito" } else { "recusado (sem task ativa)" }
                ));
                if accepted {
                    self.push_message(Author::System, "Direcionamento aplicado à task ativa.");
                }
            }
            TuiEvent::TaskDone { task_id, ok, text, error, steps } => {
                let matches = self.active.as_ref().map(|a| a.task_id == task_id).unwrap_or(false);
                if matches {
                    self.active = None;
                    if ok {
                        let display = if text.trim().is_empty() { "(sem texto final)".to_string() } else { text };
                        self.push_message(Author::Agent, format!("{display}\n\n[{} etapa(s)]", steps));
                        self.dragon_state = DragonState::Done;
                    } else {
                        let msg = error.unwrap_or_else(|| "falha desconhecida".to_string());
                        self.push_message(Author::Alert, format!("Task falhou: {msg}"));
                        self.dragon_state = DragonState::Alert;
                    }
                    self.log(format!("task #{task_id} {} em {} etapa(s)", if ok { "concluída" } else { "falhou" }, steps));
                }
                self.dispatch_next();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers de texto/estado
// ---------------------------------------------------------------------------

fn preview(s: &str, max: usize) -> String {
    let one: String = s.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect();
    truncate_chars(one.trim(), max)
}

fn sanitize_line(s: &str, max: usize) -> String {
    preview(&aoryu_core::sanitize(s, max), max)
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

/// Mantém a cauda limitada (streaming longo não cresce a memória sem limite).
fn push_bounded(buf: &mut String, delta: &str, max_chars: usize) {
    buf.push_str(delta);
    let len = buf.chars().count();
    if len > max_chars {
        let drop_n = len - max_chars;
        let cut = buf.char_indices().nth(drop_n).map(|(i, _)| i).unwrap_or(0);
        buf.drain(..cut);
    }
}

fn compact_num(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn dragon_for_stage(stage: &str) -> DragonState {
    let s = stage.to_ascii_lowercase();
    if s.contains("pens") || s.contains("racioc") {
        DragonState::Thinking
    } else if s.contains("carreg") {
        DragonState::Charging
    } else if s.contains("erro") || s.contains("falha") {
        DragonState::Alert
    } else if s.contains("ocios") {
        DragonState::Watching
    } else {
        DragonState::Working
    }
}

fn stage_for_tool(tool: &str, detail: &str) -> String {
    let verb = match tool {
        "read_file" => "Lendo",
        "write_file" => "Criando/gravando",
        "apply_patch" => "Editando",
        "undo_file" => "Restaurando",
        "list_dir" => "Listando",
        "search_files" | "search_text" => "Pesquisando",
        "run_command" => "Executando",
        "git_status" | "git_diff" => "Verificando git",
        "read_logs" => "Lendo logs",
        "http_get" => "Consultando HTTP",
        _ => "Ferramenta",
    };
    if detail.is_empty() {
        verb.to_string()
    } else {
        format!("{verb} {detail}")
    }
}

fn parse_git_status_line(line: &str) -> Option<(FileChangeKind, String)> {
    let codes = line.get(0..2).unwrap_or("");
    let path = line.get(3..).unwrap_or("").trim();
    if path.is_empty() {
        return None;
    }
    let kind = if codes.contains('D') {
        FileChangeKind::Deleted
    } else if codes.trim() == "??" || codes.contains('A') {
        FileChangeKind::Created
    } else {
        FileChangeKind::Modified
    };
    Some((kind, path.to_string()))
}

fn spinner_frame(tick: u64, unicode: bool, reduced: bool) -> &'static str {
    if reduced {
        return "*";
    }
    if unicode {
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        FRAMES[(tick as usize) % FRAMES.len()]
    } else {
        const FRAMES: [&str; 4] = ["|", "/", "-", "\\"];
        FRAMES[(tick as usize) % FRAMES.len()]
    }
}

// ---------------------------------------------------------------------------
// Loop principal
// ---------------------------------------------------------------------------

/// Abre a TUI. `bridge` (opcional) é a ponte com o worker do motor:
/// prompts são enviados sem bloquear e eventos chegam de forma assíncrona.
pub async fn run_tui(
    config: AoryuConfig,
    providers_count: usize,
    models_count: usize,
    bridge: Option<TuiBridge>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    // Mouse capture desabilitado por padrão: permite seleção nativa de texto
    // no terminal (click-drag). A UI continua navegável por teclado.
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut state = TuiState::new(config);
    state.providers_count = providers_count;
    state.models_count = models_count;
    state.accounts_count = state.config.providers.instances.len();
    let (mut ev_rx, boot_dur) = match bridge {
        Some(b) => {
            state.model_label = if b.model.is_empty() { "—".to_string() } else { b.model };
            state.context_window = b.context_window;
            state.commands_tx = Some(b.commands);
            (Some(b.events), Duration::from_millis(1600))
        }
        None => (None, Duration::from_millis(1200)),
    };

    let res = run_loop(&mut terminal, &mut state, boot_dur, ev_rx.as_mut()).await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen, DisableMouseCapture)?;
    terminal.show_cursor()?;
    res
}

async fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TuiState,
    boot_dur: Duration,
    ev_rx: Option<&mut Receiver<TuiEvent>>,
) -> Result<()> {
    let fps = state.config.interface.animation_fps.max(1) as u64;
    let tick_dur = Duration::from_millis(1000 / fps.max(1));
    let mut ev_rx = ev_rx;
    loop {
        if state.show_boot && state.boot_started.elapsed() > boot_dur {
            state.show_boot = false;
            state.dragon_state = DragonState::Watching;
        }
        // Drena eventos do motor sem bloquear; teto por tick evita starvation da UI.
        if let Some(rx) = ev_rx.as_mut() {
            for _ in 0..2000 {
                match rx.try_recv() {
                    Ok(ev) => state.handle_event(ev),
                    Err(_) => break,
                }
            }
        }
        if state.quit {
            break;
        }
        terminal.draw(|f| draw(f, state))?;

        if event::poll(tick_dur)? {
            match event::read()? {
                Event::Key(key) => {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                        break;
                    }
                    let before = state.mouse_capture;
                    handle_key(state, key.code, key.modifiers);
                    if state.mouse_capture != before {
                        // F8: libera o mouse para o terminal selecionar texto,
                        // ou volta a capturar para cliques na UI.
                        if state.mouse_capture {
                            let _ = execute!(terminal.backend_mut(), EnableMouseCapture);
                        } else {
                            let _ = execute!(terminal.backend_mut(), DisableMouseCapture);
                        }
                    }
                }
                Event::Mouse(mouse) if state.mouse_capture => match mouse.kind {
                    MouseEventKind::Down(MouseButton::Left) => handle_click(state, mouse.column, mouse.row),
                    MouseEventKind::ScrollUp => {
                        state.follow = false;
                        state.scroll_back = (state.scroll_back + 3).min(2000);
                    }
                    MouseEventKind::ScrollDown => {
                        state.scroll_back = state.scroll_back.saturating_sub(3);
                        if state.scroll_back == 0 && state.panel == Panel::Chat {
                            state.follow = true;
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        state.boot_tick = state.boot_tick.wrapping_add(1);
    }
    Ok(())
}

fn popup_items(state: &TuiState) -> Vec<usize> {
    if state.popup_dismissed {
        return Vec::new();
    }
    filter_commands(&state.input)
}

fn handle_key(state: &mut TuiState, code: KeyCode, modifiers: KeyModifiers) {
    let items = popup_items(state);
    match code {
        KeyCode::Esc => {
            if state.show_boot {
                state.show_boot = false;
            } else if !items.is_empty() {
                state.popup_dismissed = true;
            } else if state.steering_focus {
                state.steering_focus = false;
                if state.input.trim() == "/steer" {
                    state.set_input(String::new());
                }
            }
        }
        KeyCode::F(1) => state.panel = Panel::Chat,
        KeyCode::F(2) => state.panel = Panel::Providers,
        KeyCode::F(3) => state.panel = Panel::Models,
        KeyCode::F(4) => state.panel = Panel::Agents,
        KeyCode::F(5) => state.panel = Panel::System,
        KeyCode::F(6) => state.panel = Panel::Logs,
        KeyCode::F(7) => state.panel = Panel::Changes,
        KeyCode::F(8) => {
            state.mouse_capture = !state.mouse_capture;
            let msg = if state.mouse_capture {
                "Modo clique ativado (mouse capturado pela UI).".to_string()
            } else {
                "Modo seleção ativado: arraste o mouse sobre o chat para selecionar e copie com Ctrl+Shift+C (ou botão direito no terminal). F8 volta ao modo clique.".to_string()
            };
            state.log(msg.clone());
            state.push_message(Author::System, msg);
        }
        KeyCode::Left => {
            if modifiers.contains(KeyModifiers::CONTROL) {
                // Ctrl+←/→ trocam de painel (alternativa às abas clicáveis).
                let all = Panel::all();
                let idx = all.iter().position(|p| *p == state.panel).unwrap_or(0);
                state.panel = all[(idx + all.len() - 1) % all.len()];
                state.scroll_back = 0;
            } else {
                state.input_move_left();
            }
        }
        KeyCode::Right => {
            if modifiers.contains(KeyModifiers::CONTROL) {
                let all = Panel::all();
                let idx = all.iter().position(|p| *p == state.panel).unwrap_or(0);
                state.panel = all[(idx + 1) % all.len()];
                state.scroll_back = 0;
            } else {
                state.input_move_right();
            }
        }
        KeyCode::Home => state.input_home(),
        KeyCode::End => state.input_end(),
        KeyCode::Delete => state.input_delete(),
        KeyCode::Tab => {
            if !items.is_empty() {
                let idx = items[state.popup_selected.min(items.len() - 1)];
                let takes_args = !SLASH_COMMANDS[idx].args.is_empty();
                state.set_input(complete_command(idx, takes_args));
            } else {
                // Cycle through agent modes when no command completion
                let modes = ["plan", "build", "debug", "review", "full", "ask"];
                let idx = modes.iter().position(|m| *m == state.mode).unwrap_or(0);
                state.mode = modes[(idx + 1) % modes.len()].to_string();
                // Update status message
                let _ = state.push_message(Author::System, format!("Modo do agente alterado para: {}", state.mode));
            }
        }
        KeyCode::Up => {
            if !items.is_empty() {
                // Seta para cima navega a lista de comandos (com rolagem na renderização).
                state.popup_selected = state.popup_selected.saturating_sub(1);
            } else {
                state.history_prev();
            }
        }
        KeyCode::Down => {
            if !items.is_empty() {
                let max_idx = items.len().saturating_sub(1);
                state.popup_selected = (state.popup_selected + 1).min(max_idx);
            } else {
                state.history_next();
            }
        }
        KeyCode::Backspace => state.input_backspace(),
        KeyCode::Char(c) => state.input_insert_char(c),
        KeyCode::Enter => {
            let text = state.input.trim().to_string();
            if text.is_empty() {
                return;
            }
            let (name, _args) = split_command(&text);
            let is_exact_cmd = SLASH_COMMANDS.iter().any(|c| c.name == name);
            if text.starts_with('/') && !is_exact_cmd && !items.is_empty() {
                // Enter com comando parcial: completa o item selecionado.
                let idx = items[state.popup_selected.min(items.len() - 1)];
                state.set_input(complete_command(idx, !SLASH_COMMANDS[idx].args.is_empty()));
                return;
            }
            state.set_input(String::new());
            state.steering_focus = false;
            if text.starts_with('/') && is_exact_cmd {
                if text == "/steer" && state.active.is_some() {
                    // /steer sem texto: entra em foco de direcionamento.
                    state.input = "/steer ".to_string();
                    state.input_cursor = state.input.chars().count();
                    state.steering_focus = true;
                    return;
                }
                state.execute_slash(&text);
            } else {
                state.submit_prompt(text);
            }
        }
        KeyCode::PageUp => {
            state.follow = false;
            state.scroll_back = (state.scroll_back + 10).min(2000);
        }
        KeyCode::PageDown => {
            state.scroll_back = state.scroll_back.saturating_sub(10);
            if state.scroll_back == 0 && state.panel == Panel::Chat {
                state.follow = true;
            }
        }
        _ => {}
    }
}

fn handle_click(state: &mut TuiState, col: u16, row: u16) {
    let inside = |r: Option<Rect>| -> bool {
        match r {
            Some(rect) => col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height,
            None => false,
        }
    };
    // Abas do cabeçalho (navegação por clique).
    for (panel, rect) in &state.tab_rects {
        if col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height {
            state.panel = *panel;
            state.scroll_back = 0;
            return;
        }
    }
    // Popup de comandos: clique completa o item clicado.
    if let Some(rect) = state.popup_rect {
        if col >= rect.x && col < rect.x + rect.width && row > rect.y && row + 1 < rect.y + rect.height {
            let idx_in_list = (row - rect.y - 1) as usize;
            if let Some(&cmd_idx) = state.popup_indices.get(idx_in_list) {
                state.set_input(complete_command(cmd_idx, !SLASH_COMMANDS[cmd_idx].args.is_empty()));
                return;
            }
        }
    }
    if inside(state.steer_btn_rect) {
        if state.active.is_some() {
            state.set_input("/steer ".to_string());
            state.steering_focus = true;
            state.popup_dismissed = true;
            state.log("botão Direcionar: digite o direcionamento e Enter".to_string());
        }
        return;
    }
    if inside(state.cancel_btn_rect) {
        state.cancel_active();
        return;
    }
    // Clique dentro do input: posiciona o cursor no texto.
    if let Some(rect) = state.input_rect {
        if col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height {
            let total = state.input.chars().count();
            // "-2" porque o prefixo "> " ocupa 2 colunas dentro do bloco.
            let rel = col.saturating_sub(rect.x + 2) as usize;
            state.input_cursor = (state.input_scroll + rel).min(total);
            state.history_pos = None;
        }
    }
}

// ---------------------------------------------------------------------------
// Renderização
// ---------------------------------------------------------------------------

fn draw(f: &mut Frame, state: &mut TuiState) {
    let size = f.area();
    state.popup_rect = None;
    state.steer_btn_rect = None;
    state.cancel_btn_rect = None;
    state.input_rect = None;
    state.tab_rects.clear();
    state.popup_indices.clear();
    if state.show_boot {
        draw_boot(f, state, size);
        return;
    }

    // Layout adaptativo por largura.
    let (main_chunks, side) = if size.width >= 120 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(60), Constraint::Length(38)])
            .split(size);
        (cols[0], Some(cols[1]))
    } else if size.width >= 80 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(40), Constraint::Length(30)])
            .split(size);
        (cols[0], Some(cols[1]))
    } else {
        (size, None)
    };

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(3)])
        .split(main_chunks);

    // Header com abas clicáveis + status resumido.
    let mut header_line: Vec<Span> = vec![Span::styled(
        " AORYU AI ",
        Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD),
    )];
    let mut col = rows[0].x + 1 + 10; // borda + " AORYU AI "
    for p in Panel::all() {
        let label = format!(" {} ", p.label());
        let w = label.chars().count() as u16;
        if col + w <= rows[0].x + rows[0].width.saturating_sub(1) {
            state.tab_rects.push((p, Rect { x: col, y: rows[0].y + 1, width: w, height: 1 }));
        }
        col += w;
        let span = if p == state.panel {
            Span::styled(label, Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))
        } else {
            Span::styled(label, Style::default().fg(theme::DIM))
        };
        header_line.push(span);
    }
    let queue_txt = if state.queue.is_empty() { String::new() } else { format!(" · fila {}", state.queue.len()) };
    header_line.push(Span::styled(
        format!("  [{}]{queue_txt}", state.dragon_state.label()),
        Style::default().fg(theme::ICE),
    ));
    let header = Paragraph::new(Line::from(header_line))
        .block(Block::default().borders(Borders::ALL).border_style(Style::default().fg(theme::DEEP)));
    f.render_widget(header, rows[0]);

    // Painel principal por aba.
    let inner_w = rows[1].width.saturating_sub(2) as usize;
    match state.panel {
        Panel::Chat => {
            let (lines, total) = chat_lines(state, inner_w.max(10));
            let inner_h = rows[1].height.saturating_sub(2) as usize;
            let scroll = if state.follow {
                total.saturating_sub(inner_h)
            } else {
                total.saturating_sub(inner_h).saturating_sub(state.scroll_back)
            } as u16;
            let body = Paragraph::new(lines)
                .block(Block::default().title(" Chat ").borders(Borders::ALL).border_style(Style::default().fg(theme::DEEP)))
                .wrap(Wrap { trim: false })
                .scroll((scroll, 0));
            f.render_widget(body, rows[1]);
        }
        _ => {
            let lines = match state.panel {
                Panel::Providers => providers_lines(state),
                Panel::Models => models_lines(state),
                Panel::Agents => agents_lines(),
                Panel::System => system_lines(state),
                Panel::Logs => logs_lines(state),
                Panel::Changes => changes_lines(state),
                Panel::Chat => unreachable!(),
            };
            let title = format!(" {} ", state.panel.label());
            let body = Paragraph::new(lines)
                .block(Block::default().title(title).borders(Borders::ALL).border_style(Style::default().fg(theme::DEEP)))
                .wrap(Wrap { trim: false })
                .scroll((state.scroll_back.min(2000) as u16, 0));
            f.render_widget(body, rows[1]);
        }
    }

    // Popup de comandos slash (acima do input, clicável e com rolagem).
    let items = popup_items(state);
    if !items.is_empty() {
        let list_h = items.len().min(POPUP_MAX_ROWS);
        let selected = state.popup_selected.min(items.len() - 1);
        // Janela de rolagem: mantém o item selecionado sempre visível.
        let start = if selected >= list_h { selected + 1 - list_h } else { 0 };
        let height = (list_h + 2) as u16;
        let width = rows[2].width.min(74).max(20);
        let x = rows[2].x;
        let y = rows[2].y.saturating_sub(height).max(rows[1].y);
        let avail = rows[2].y.saturating_sub(y);
        let area = Rect { x, y, width, height: height.min(avail) };
        if area.height >= 3 {
            f.render_widget(Clear, area);
            let mut plines: Vec<Line> = Vec::new();
            let shown = (area.height as usize).saturating_sub(2).min(list_h);
            for (vi, &idx) in items.iter().skip(start).take(shown).enumerate() {
                let c = &SLASH_COMMANDS[idx];
                let style = if start + vi == selected {
                    Style::default().fg(theme::INK).bg(theme::CYAN).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(theme::ICE)
                };
                let text = if c.args.is_empty() {
                    format!(" {:<10} {}", c.name, c.description)
                } else {
                    format!(" {:<10} {:<22} {}", c.name, c.args, c.description)
                };
                plines.push(Line::from(Span::styled(text, style)));
            }
            let title = if items.len() > shown {
                format!(" Comandos {}-{}/{} (Tab/clique · ↑↓ rola) ", start + 1, start + shown, items.len())
            } else {
                " Comandos (Tab/clique completa · ↑↓ seleciona) ".to_string()
            };
            let popup = Paragraph::new(plines).block(
                Block::default()
                    .title(title)
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(theme::ELECTRIC))
                    .style(Style::default().bg(theme::INK)),
            );
            f.render_widget(popup, area);
            state.popup_rect = Some(area);
            state.popup_indices = items[start..(start + shown).min(items.len())].to_vec();
        } else {
            state.popup_indices = items;
        }
    } else {
        state.popup_indices = items;
    }

    // Input com cursor editável e rolagem horizontal.
    let input_title = if !state.mouse_capture {
        " SELEÇÃO DE TEXTO: arraste o mouse e copie · F8 volta ao modo clique "
    } else if state.steering_focus {
        " Direcionar task (digite e Enter · Esc cancela) "
    } else {
        " Prompt (Enter envia · / comandos · Tab completa · ←→ cursor · ↑↓ histórico · F8 seleciona) "
    };
    let inner = Block::default()
        .title(input_title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if state.steering_focus { theme::CYAN } else { theme::ELECTRIC }))
        .inner(rows[2]);
    let text_w = (inner.width as usize).saturating_sub(2).max(1); // "> " + cursor
    let chars: Vec<char> = state.input.chars().collect();
    let total = chars.len();
    let cursor = state.input_cursor.min(total);
    state.input_cursor = cursor;
    if cursor < state.input_scroll {
        state.input_scroll = cursor;
    }
    if cursor >= state.input_scroll + text_w {
        state.input_scroll = cursor + 1 - text_w;
    }
    let view_end = (state.input_scroll + text_w).min(total);
    let mut spans: Vec<Span> = vec![Span::styled("> ", Style::default().fg(theme::CYAN))];
    for i in state.input_scroll..view_end {
        if i == cursor {
            spans.push(Span::styled(
                chars[i].to_string(),
                Style::default().fg(theme::INK).bg(theme::CYAN).add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(chars[i].to_string(), Style::default().fg(theme::ICE)));
        }
    }
    if cursor >= view_end {
        spans.push(Span::styled(" ", Style::default().fg(theme::INK).bg(theme::CYAN)));
    }
    let input_widget = Paragraph::new(Line::from(spans)).block(
        Block::default()
            .title(input_title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(if state.steering_focus { theme::CYAN } else { theme::ELECTRIC })),
    );
    f.render_widget(input_widget, rows[2]);
    state.input_rect = Some(inner);

    // Lateral: dragão + motor + pensamento + contexto + arquivos.
    if let Some(side_rect) = side {
        let side_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(9),
                Constraint::Length(9),
                Constraint::Length(6),
                Constraint::Length(3),
                Constraint::Min(3),
            ])
            .split(side_rect);
        draw_dragon_box(f, state, side_rows[0]);
        draw_engine_box(f, state, side_rows[1]);
        draw_thinking_box(f, state, side_rows[2]);
        draw_context_box(f, state, side_rows[3]);
        draw_changes_box(f, state, side_rows[4]);
    }
}

fn draw_dragon_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let unicode = unicode_supported();
    let reduced = state.config.interface.reduced_motion || !state.config.interface.animations;
    let frame_lines = current_frame(state.dragon_state, unicode, state.boot_tick, reduced);
    let mut dragon_lines: Vec<Line> = frame_lines
        .iter()
        .map(|l| Line::from(Span::styled(*l, Style::default().fg(theme::ELECTRIC))))
        .collect();
    dragon_lines.push(Line::from(Span::styled(
        format!("  {}", state.dragon_state.label()),
        Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD),
    )));
    let dragon = Paragraph::new(dragon_lines)
        .block(Block::default().title(" AORYU ").borders(Borders::ALL).border_style(Style::default().fg(theme::DEEP)));
    f.render_widget(dragon, area);
}

fn draw_engine_box(f: &mut Frame, state: &mut TuiState, area: Rect) {
    let reduced = state.config.interface.reduced_motion || !state.config.interface.animations;
    let unicode = unicode_supported();
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        format!(" Modelo: {}", sanitize_line(&state.model_label, 28)),
        Style::default().fg(theme::ICE),
    )));
    if let Some(a) = &state.active {
        let spin = spinner_frame(state.boot_tick, unicode, reduced);
        lines.push(Line::from(vec![
            Span::styled(format!(" {spin} "), Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD)),
            Span::styled(sanitize_line(&a.stage, 30), Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD)),
        ]));
        let secs = a.started.elapsed().as_secs_f32();
        let out_tokens = a.streaming.chars().count() / 4;
        lines.push(Line::from(Span::styled(
            format!(" {secs:.1}s · ~{out_tokens} tok · modo {}", state.mode),
            Style::default().fg(theme::DIM),
        )));
        if let Some(t) = a.tools.last() {
            let (mark, color) = match t.status {
                ToolStatus::Running => ("⟳", theme::CYAN),
                ToolStatus::Ok => ("✓", theme::ELECTRIC),
                ToolStatus::Err => ("✗", theme::VIOLET),
            };
            lines.push(Line::from(vec![
                Span::styled(format!(" {mark} "), Style::default().fg(color)),
                Span::styled(
                    format!("{} {}", t.tool, sanitize_line(&t.detail, 18)),
                    Style::default().fg(theme::ICE),
                ),
            ]));
        }
        if !state.queue.is_empty() {
            lines.push(Line::from(Span::styled(
                format!(" fila: {} task(s)", state.queue.len()),
                Style::default().fg(theme::VIOLET),
            )));
        }
    } else {
        let idle = if state.queue.is_empty() { " Ocioso — aguardando task" } else { " Próxima task da fila" };
        lines.push(Line::from(Span::styled(idle, Style::default().fg(theme::DIM))));
        if !state.queue.is_empty() {
            lines.push(Line::from(Span::styled(
                format!(" fila: {} task(s)", state.queue.len()),
                Style::default().fg(theme::VIOLET),
            )));
        }
    }
    let block = Block::default()
        .title(" Motor ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(theme::DEEP));
    let inner = block.inner(area);
    let p = Paragraph::new(lines).block(block);
    f.render_widget(p, area);
    // Botões clicáveis (quando há task ativa e espaço).
    if state.active.is_some() && inner.height >= 2 && inner.width >= 22 {
        let btn_y = inner.y + inner.height - 1;
        let half = inner.width / 2;
        let steer_rect = Rect { x: inner.x, y: btn_y, width: half, height: 1 };
        let cancel_rect = Rect { x: inner.x + half, y: btn_y, width: inner.width - half, height: 1 };
        let steer = Paragraph::new(Line::from(Span::styled(
            "[ Direcionar ]",
            Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD),
        )));
        let cancel = Paragraph::new(Line::from(Span::styled(
            " [ Cancelar ]",
            Style::default().fg(theme::VIOLET).add_modifier(Modifier::BOLD),
        )));
        f.render_widget(steer, steer_rect);
        f.render_widget(cancel, cancel_rect);
        state.steer_btn_rect = Some(steer_rect);
        state.cancel_btn_rect = Some(cancel_rect);
    }
}

fn draw_thinking_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let mut lines: Vec<Line> = Vec::new();
    match &state.active {
        Some(a) if !a.thinking.trim().is_empty() => {
            let chars: Vec<char> = a.thinking.chars().collect();
            let max_chars = 240usize;
            let start = chars.len().saturating_sub(max_chars);
            let tail: String = chars[start..].iter().collect();
            for l in tail.lines().rev().take(4).collect::<Vec<_>>().into_iter().rev() {
                lines.push(Line::from(Span::styled(
                    sanitize_line(l, 40),
                    Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
                )));
            }
        }
        Some(_) => {
            lines.push(Line::from(Span::styled(
                " aguardando raciocínio…",
                Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
            )));
        }
        None => {
            lines.push(Line::from(Span::styled(" —", Style::default().fg(theme::DIM))));
        }
    }
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(" Pensamento ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme::DEEP)),
    );
    f.render_widget(p, area);
}

fn draw_context_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let used = state.estimated_context_tokens();
    let text = match state.context_window {
        Some(w) if w > 0 => {
            let pct = (used as f64 / w as f64 * 100.0).clamp(0.0, 100.0);
            let bar_w = 10usize;
            let filled = ((pct / 100.0) * bar_w as f64).round() as usize;
            let bar = format!("{}{}", "█".repeat(filled.min(bar_w)), "░".repeat(bar_w.saturating_sub(filled)));
            format!(" ctx {bar} {pct:.0}%\n {} / {}", compact_num(used), compact_num(w))
        }
        _ => format!(" ctx {} tok (janela ?)", compact_num(used)),
    };
    let p = Paragraph::new(text).block(
        Block::default()
            .title(" Contexto ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme::DEEP)),
    );
    f.render_widget(p, area);
}

fn draw_changes_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let mut lines: Vec<Line> = Vec::new();
    if state.changed_files.is_empty() {
        lines.push(Line::from(Span::styled(
            " nenhum arquivo alterado ainda\n /diff abre o painel",
            Style::default().fg(theme::DIM),
        )));
    } else {
        let total = state.changed_files.len();
        for (i, (path, kind)) in state.changed_files.iter().enumerate() {
            if i >= area.height.saturating_sub(3) as usize {
                lines.push(Line::from(Span::styled(
                    format!(" … +{} arquivo(s)", total - i),
                    Style::default().fg(theme::DIM),
                )));
                break;
            }
            let color = match kind {
                FileChangeKind::Created => theme::CYAN,
                FileChangeKind::Modified => theme::ELECTRIC,
                FileChangeKind::Deleted => theme::VIOLET,
            };
            lines.push(Line::from(vec![
                Span::styled(format!(" {} ", kind.mark()), Style::default().fg(color).add_modifier(Modifier::BOLD)),
                Span::styled(sanitize_line(path, 30), Style::default().fg(theme::ICE)),
            ]));
        }
    }
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(" Arquivos (estilo git) ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme::DEEP)),
    );
    f.render_widget(p, area);
}

fn draw_boot(f: &mut Frame, state: &TuiState, area: Rect) {
    f.render_widget(Clear, area);
    let unicode = unicode_supported();
    let reduced = state.config.interface.reduced_motion || !state.config.interface.animations;
    let frame_lines = current_frame(DragonState::Awakening, unicode, state.boot_tick, reduced);

    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        "                    A O R Y U   A I",
        Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled("             THE BLUE DRAGON ENGINE", Style::default().fg(theme::CYAN))));
    lines.push(Line::from(""));
    for l in &frame_lines {
        lines.push(Line::from(Span::styled(format!("          {l}"), Style::default().fg(theme::ELECTRIC))));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "              THE DRAGON IS AWAKE",
        Style::default().fg(theme::ICE).add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(format!("  ENGINE         ONLINE  (v{})", aoryu_core::VERSION)));
    lines.push(Line::from(format!("  PROVIDERS      {} REGISTRADOS · {} CONTAS", state.providers_count, state.accounts_count)));
    lines.push(Line::from(format!("  MODELS         {} NO CATÁLOGO", state.models_count)));
    lines.push(Line::from(format!("  LOCAL RUNTIME  {}:{}", state.config.daemon.host, state.config.daemon.port)));
    lines.push(Line::from(format!("  GPU            {}", state.sysinfo.gpu_name.clone().unwrap_or_else(|| "—".to_string()))));
    lines.push(Line::from(format!("  CPU            {}", state.sysinfo.cpu_name)));
    lines.push(Line::from(format!("  RAM            {}", state.sysinfo.ram_label())));
    lines.push(Line::from(format!("  VRAM           {}", state.sysinfo.vram_label())));
    lines.push(Line::from("  AGENTS         10 PERFIS"));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  [AORYU] Selecione um modelo ou descreva sua tarefa.",
        Style::default().fg(theme::CYAN),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled("  > _", Style::default().fg(theme::ICE))));

    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

// ---------------------------------------------------------------------------
// Conteúdo dos painéis
// ---------------------------------------------------------------------------

fn push_wrapped_lines(lines: &mut Vec<Line<'static>>, text: &str, style: Style, width: usize) -> usize {
    let width = width.max(10);
    let mut visual = 0usize;
    for raw in text.split('\n') {
        let chars = raw.chars().count();
        let n = ((chars + width - 1) / width).max(1);
        visual += n;
        lines.push(Line::from(Span::styled(raw.to_string(), style)));
    }
    visual
}

/// Linhas do chat + total estimado de linhas visuais (para rolagem).
fn chat_lines(state: &TuiState, width: usize) -> (Vec<Line<'static>>, usize) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut total = 0usize;
    for m in &state.messages {
        let (label, color) = match m.author {
            Author::User => ("Você", theme::CYAN),
            Author::Agent => ("AORYU", theme::ELECTRIC),
            Author::System => ("Sistema", theme::DIM),
            Author::Alert => ("Alerta", theme::VIOLET),
        };
        lines.push(Line::from(Span::styled(
            format!("[{label}]"),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        )));
        total += 1;
        total += push_wrapped_lines(&mut lines, &m.text, Style::default().fg(theme::ICE), width);
        lines.push(Line::from(""));
        total += 1;
    }
    if let Some(a) = &state.active {
        let spin = spinner_frame(
            state.boot_tick,
            unicode_supported(),
            state.config.interface.reduced_motion || !state.config.interface.animations,
        );
        lines.push(Line::from(vec![
            Span::styled(format!("[{spin} AORYU] "), Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD)),
            Span::styled(sanitize_line(&a.stage, 50), Style::default().fg(theme::ELECTRIC)),
        ]));
        total += 1;
        if !a.thinking.trim().is_empty() {
            let tail: String = a.thinking.chars().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect();
            total += push_wrapped_lines(
                &mut lines,
                &format!("pensando: {tail}"),
                Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
                width,
            );
        }
        for t in &a.tools {
            let (mark, color) = match t.status {
                ToolStatus::Running => ("⟳", theme::CYAN),
                ToolStatus::Ok => ("✓", theme::ELECTRIC),
                ToolStatus::Err => ("✗", theme::VIOLET),
            };
            let extra = if t.status == ToolStatus::Running {
                String::new()
            } else if t.summary.is_empty() {
                format!(" ({} ms)", t.duration_ms)
            } else {
                format!(" ({} ms) — {}", t.duration_ms, t.summary)
            };
            let line = format!("  {mark} {} {}{extra}", t.tool, t.detail);
            lines.push(Line::from(Span::styled(sanitize_line(&line, 220), Style::default().fg(color))));
            total += 1;
        }
        if !a.streaming.is_empty() {
            lines.push(Line::from(""));
            total += 1;
            total += push_wrapped_lines(&mut lines, &a.streaming, Style::default().fg(theme::WHITE), width);
        }
    }
    (lines, total)
}

fn providers_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    out.push(Line::from(Span::styled("PROVIDER CONTROL CENTER", Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))));
    out.push(Line::from(""));
    out.push(Line::from(format!("Contas configuradas: {}", state.config.providers.instances.len())));
    out.push(Line::from(format!("Provedores no registry: {}", state.providers_count)));
    out.push(Line::from(""));
    if state.config.providers.instances.is_empty() {
        out.push(Line::from("Nenhuma conta configurada ainda."));
        out.push(Line::from("Use: aoryu providers add <provedor>  ·  aoryu accounts add <provedor>"));
        out.push(Line::from("Ex.: aoryu accounts add openai"));
    } else {
        for inst in &state.config.providers.instances {
            out.push(Line::from(format!(
                "- {} ({}) conta='{}' base_url={} cred={}",
                inst.id,
                inst.provider,
                inst.account_name,
                inst.base_url.clone().unwrap_or_else(|| "(padrão do provedor)".to_string()),
                inst.credential_ref.clone().unwrap_or_else(|| "—".to_string())
            )));
        }
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "Categorias: Model Providers · Cloud · Gateways · Inference · Local Runtimes · Imagem · Áudio · Vídeo · Embeddings · Custom",
        Style::default().fg(theme::DIM),
    )));
    out
}

fn models_lines(state: &TuiState) -> Vec<Line<'static>> {
    vec![
        Line::from(Span::styled("MODEL CATALOG", Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(format!("Modelos no catálogo local: {}", state.models_count)),
        Line::from(format!("Ativo: {}", state.model_label)),
        Line::from(format!("Padrão config: {} / {}", state.config.models.default_provider, state.config.models.default_model)),
        Line::from(format!("Contexto: {}", state.context_label())),
        Line::from(""),
        Line::from("Comandos:"),
        Line::from("  aoryu catalog refresh --all"),
        Line::from("  aoryu models search <termo>"),
        Line::from("  aoryu models list --local"),
        Line::from("  aoryu models use <provedor/modelo>"),
        Line::from("  aoryu models load <arquivo.gguf> --engine llama|strata"),
    ]
}

fn agents_lines() -> Vec<Line<'static>> {
    [
        "AGENTES (10 perfis)",
        "",
        "- Master Orchestrator — coordenação",
        "- Architect — arquitetura",
        "- Developer — implementação",
        "- Code Reviewer — revisão (somente leitura)",
        "- Debugger — diagnóstico",
        "- Researcher — pesquisa",
        "- Tester — testes",
        "- Optimizer — desempenho",
        "- Documentation Agent — documentação",
        "- Security Agent — segurança",
        "",
        "A TUI usa o perfil Developer no modo atual (troque com /mode).",
        "Configure modelo por agente: aoryu agent config <id> <provedor/modelo>",
    ]
    .iter()
    .map(|s| Line::from(*s))
    .collect()
}

fn system_lines(state: &TuiState) -> Vec<Line<'static>> {
    let s = &state.sysinfo;
    let res = &state.config.resources;
    let ram_cap = res.ram_budget_mb(s.ram_total_mb);
    let vram_cap = res.vram_budget_mb(s.vram_total_mb);
    let rows = vec![
        format!("SO: {}", s.os),
        format!("Arquitetura: {}", s.arch),
        format!("CPU: {} ({} núcleos)", s.cpu_name, s.cpu_cores),
        format!("RAM: {} · teto de inferência: {} MB", s.ram_label(), ram_cap),
        format!("GPU: {}", s.gpu_name.clone().unwrap_or_else(|| "—".to_string())),
        format!("VRAM: {} · teto de inferência: {:?} MB", s.vram_label(), vram_cap),
        format!("Host: {}", s.hostname),
        String::new(),
        format!("Daemon: {}:{}", state.config.daemon.host, state.config.daemon.port),
        format!("Tema: {}", state.config.application.theme),
        format!(
            "Animações: {} (FPS {}, movimento reduzido: {})",
            state.config.interface.animations,
            state.config.interface.animation_fps,
            state.config.interface.reduced_motion
        ),
        format!(
            "Recursos: RAM máx {}% · reserva VRAM {} MB · KV {} · cache de prompt {} MB · load mode {}",
            res.max_ram_percent,
            res.vram_reserve_mb,
            res.kv_cache_type,
            res.prompt_cache_ram_mb,
            res.load_mode
        ),
    ];
    rows.into_iter()
        .map(|r| Line::from(Span::styled(r, Style::default().fg(theme::ICE))))
        .collect()
}

fn logs_lines(state: &TuiState) -> Vec<Line<'static>> {
    if state.logs.is_empty() {
        return vec![Line::from("Sem logs nesta sessão ainda.\nLogs persistentes: aoryu logs")];
    }
    state
        .logs
        .iter()
        .map(|l| Line::from(Span::styled(sanitize_line(l, 300), Style::default().fg(theme::ICE))))
        .collect()
}

fn changes_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::from(Span::styled(
        "ARQUIVOS GERADOS/MODIFICADOS (estilo git)",
        Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(""));
    if state.changed_files.is_empty() && state.git_status.is_empty() && state.diff_text.is_empty() {
        out.push(Line::from("Nenhuma alteração registrada ainda nesta sessão."));
        return out;
    }
    if !state.changed_files.is_empty() {
        out.push(Line::from(Span::styled("Arquivos:", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))));
        for (path, kind) in &state.changed_files {
            let color = match kind {
                FileChangeKind::Created => theme::CYAN,
                FileChangeKind::Modified => theme::ELECTRIC,
                FileChangeKind::Deleted => theme::VIOLET,
            };
            out.push(Line::from(vec![
                Span::styled(format!(" {} ", kind.mark()), Style::default().fg(color).add_modifier(Modifier::BOLD)),
                Span::styled(format!("{path}  ({})", kind.label()), Style::default().fg(theme::ICE)),
            ]));
        }
        out.push(Line::from(""));
    }
    if !state.git_status.is_empty() {
        out.push(Line::from(Span::styled("git status --porcelain:", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))));
        for l in &state.git_status {
            out.push(Line::from(Span::styled(format!("  {}", sanitize_line(l, 200)), Style::default().fg(theme::ICE))));
        }
        out.push(Line::from(""));
    }
    if !state.diff_stat.trim().is_empty() {
        out.push(Line::from(Span::styled("git diff --stat:", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))));
        for l in state.diff_stat.lines().take(60) {
            out.push(Line::from(Span::styled(l.to_string(), Style::default().fg(theme::ICE))));
        }
        out.push(Line::from(""));
    }
    if !state.diff_text.trim().is_empty() {
        out.push(Line::from(Span::styled("git diff:", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))));
        for l in state.diff_text.lines().take(2000) {
            let color = if l.starts_with('+') && !l.starts_with("+++") {
                theme::CYAN
            } else if l.starts_with('-') && !l.starts_with("---") {
                theme::VIOLET
            } else if l.starts_with("@@") {
                theme::ELECTRIC
            } else {
                theme::ICE
            };
            out.push(Line::from(Span::styled(sanitize_line(l, 220), Style::default().fg(color))));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> TuiState {
        let mut s = TuiState::new(AoryuConfig::default());
        s.show_boot = false;
        s
    }

    #[test]
    fn queue_when_task_active() {
        let mut s = state();
        let (tx, _rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.submit_prompt("primeira".into());
        assert!(s.active.is_some());
        assert!(s.queue.is_empty());
        s.submit_prompt("segunda".into());
        assert_eq!(s.queue.len(), 1);
        assert_eq!(s.queue[0], "segunda");
    }

    #[test]
    fn task_done_dispatches_next_from_queue() {
        let mut s = state();
        let (tx, rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.submit_prompt("a".into());
        s.submit_prompt("b".into());
        let id = s.active.as_ref().unwrap().task_id;
        s.handle_event(TuiEvent::TaskDone { task_id: id, ok: true, text: "ok".into(), error: None, steps: 1 });
        assert!(s.active.is_some());
        assert_eq!(s.active.as_ref().unwrap().prompt, "b");
        assert!(s.queue.is_empty());
        let _ = rx.try_recv().unwrap();
        let _ = rx.try_recv().unwrap();
    }

    #[test]
    fn steer_replaces_last_queued_when_idle() {
        let mut s = state();
        s.queue.push_back("antiga".into());
        s.steer("nova".into());
        assert_eq!(s.queue.back().map(|x| x.as_str()), Some("nova"));
    }

    #[test]
    fn steer_sends_command_when_active() {
        let mut s = state();
        let (tx, rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.submit_prompt("tarefa".into());
        let id = s.active.as_ref().unwrap().task_id;
        let _ = rx.try_recv().unwrap();
        s.steer("mude o foco".into());
        match rx.try_recv().unwrap() {
            UiCommand::Steer { task_id, text } => {
                assert_eq!(task_id, id);
                assert_eq!(text, "mude o foco");
            }
            other => panic!("esperado Steer, veio {other:?}"),
        }
    }

    #[test]
    fn bounded_streaming_keeps_tail() {
        let mut buf = String::new();
        for _ in 0..100 {
            push_bounded(&mut buf, "0123456789", 25);
        }
        assert_eq!(buf.chars().count(), 25);
        assert!(buf.ends_with("0123456789"));
    }

    #[test]
    fn thinking_and_text_update_active_task() {
        let mut s = state();
        let (tx, _rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.submit_prompt("t".into());
        let id = s.active.as_ref().unwrap().task_id;
        s.handle_event(TuiEvent::Thinking { task_id: id, text: "hmm ".into() });
        s.handle_event(TuiEvent::Text { task_id: id, text: "olá".into() });
        let a = s.active.as_ref().unwrap();
        assert_eq!(a.thinking, "hmm ");
        assert_eq!(a.streaming, "olá");
    }

    #[test]
    fn input_cursor_moves_and_edits() {
        let mut s = state();
        s.set_input("abc".into());
        assert_eq!(s.input_cursor, 3);
        s.input_move_left();
        s.input_insert_char('X');
        assert_eq!(s.input, "abXc");
        assert_eq!(s.input_cursor, 3);
        s.input_backspace();
        assert_eq!(s.input, "abc");
        s.input_home();
        s.input_delete();
        assert_eq!(s.input, "bc");
        s.input_end();
        assert_eq!(s.input_cursor, 2);
    }

    #[test]
    fn popup_down_scrolls_selection() {
        let mut s = state();
        s.set_input("/".into());
        assert!(SLASH_COMMANDS.len() > POPUP_MAX_ROWS);
        for _ in 0..SLASH_COMMANDS.len() {
            handle_key(&mut s, KeyCode::Down, KeyModifiers::NONE);
        }
        assert_eq!(s.popup_selected, SLASH_COMMANDS.len() - 1);
    }

    #[test]
    fn history_prev_and_next() {
        let mut s = state();
        s.remember_history("um");
        s.remember_history("dois");
        s.history_prev();
        assert_eq!(s.input, "dois");
        s.history_prev();
        assert_eq!(s.input, "um");
        s.history_next();
        assert_eq!(s.input, "dois");
        s.history_next();
        assert_eq!(s.input, "");
    }

    #[test]
    fn skills_remember_commands_registered() {
        for name in ["/skills", "/remember", "/memory"] {
            assert!(SLASH_COMMANDS.iter().any(|c| c.name == name), "comando {name} não registrado");
        }
        let mut s = state();
        let (tx, rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.active_skill = Some("rust".into());
        s.execute_slash("/skills off");
        assert!(s.active_skill.is_none());
        assert!(matches!(rx.try_recv(), Ok(UiCommand::SetSkill(None))));
        // /remember vazio orienta o uso; /memory sempre responde algo.
        s.execute_slash("/remember");
        s.execute_slash("/memory");
        assert!(s.messages.iter().any(|m| m.text.contains("MEMORY.md")));
    }

    #[test]
    fn f8_toggles_mouse_capture_for_text_selection() {
        let mut s = state();
        // Padrao: captura do mouse desligada, para selecao nativa de texto no chat.
        assert!(!s.mouse_capture);
        handle_key(&mut s, KeyCode::F(8), KeyModifiers::NONE);
        assert!(s.mouse_capture);
        handle_key(&mut s, KeyCode::F(8), KeyModifiers::NONE);
        assert!(!s.mouse_capture);
    }

    #[test]
    fn git_status_line_parsing() {
        assert_eq!(parse_git_status_line("?? novos/arq.rs").unwrap().0, FileChangeKind::Created);
        assert_eq!(parse_git_status_line(" M src/a.rs").unwrap().0, FileChangeKind::Modified);
        assert_eq!(parse_git_status_line(" D velho.txt").unwrap().0, FileChangeKind::Deleted);
    }
}
