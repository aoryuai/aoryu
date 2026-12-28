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
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste,
        EnableMouseCapture, Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton,
        MouseEventKind,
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
use std::path::{Path, PathBuf};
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
/// Anexos de arquivo: teto por arquivo, total e quantidade.
const MAX_ATTACH_FILE_BYTES: usize = 256 * 1024;
const MAX_ATTACH_TOTAL_BYTES: usize = 512 * 1024;
const MAX_ATTACHMENTS: usize = 20;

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
    /// Troca o modelo ativo no worker (/model <id> | /use <provider/model>).
    SetModel(Option<String>),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotifyLevel { Info, Success, Warn, Error }

#[derive(Debug, Clone)]
pub struct Notification {
    pub level: NotifyLevel,
    pub text: String,
    pub created_at: Instant,
    pub ttl: Duration,
}

#[derive(Debug, Clone)]
pub struct Modal {
    pub title: String,
    pub body: String,
    pub kind: NotifyLevel,
}

/// Eventos do motor para a UI (streaming, ferramentas, diffs, uso).
#[derive(Debug, Clone)]
pub enum TuiEvent {
    TaskStarted { task_id: u64 },
    Stage { task_id: u64, stage: String },
    Thinking { task_id: u64, text: String },
    Text { task_id: u64, text: String },
    ToolStart { task_id: u64, tool: String, detail: String },
    ToolEnd { task_id: u64, tool: String, ok: bool, duration_ms: u64, summary: String, output: String },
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
    Runs,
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
            Panel::Runs => "Runs",
            Panel::System => "System",
            Panel::Logs => "Logs",
            Panel::Changes => "Diffs",
        }
    }
    pub fn all() -> [Panel; 8] {
        [
            Panel::Chat,
            Panel::Providers,
            Panel::Models,
            Panel::Agents,
            Panel::Runs,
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
    /// Sa?da completa (truncada) para visualizacao expandida.
    output: String,
    /// Se o bloco da ferramenta esta expandido na UI.
    expanded: bool,
}

#[derive(Debug, Clone)]
struct Attachment {
    /// Caminho exibido (absoluto quando resolvido).
    path: String,
    /// Nome curto para a interface.
    name: String,
    chars: usize,
    content: String,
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
    /// Arquivos anexados ao próximo prompt (@caminho, arrastar/colar ou /attach).
    attachments: Vec<Attachment>,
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
    jump_last_rect: Option<Rect>,
    input_rect: Option<Rect>,
    tab_rects: Vec<(Panel, Rect)>,
    /// Hitboxes das ferramentas no chat (rect, indice da tool na task ativa).
    tool_hitboxes: Vec<(Rect, usize)>,
    /// Indice da tool sob o mouse (hover), quando mouse capture esta ativo.
    hover_tool: Option<usize>,
    /// Ctrl+O: mostra/esconde pensamento em tempo real.
    show_thinking: bool,
    notifications: Vec<Notification>,
    modal: Option<Modal>,
    show_sidebar: bool,
    compact_mode: bool,
    /// ID da sessão persistente atual (data_dir/sessions).
    current_session_id: Option<String>,
    palette_open: bool,
    palette_query: String,
    palette_selected: usize,
    history_search: bool,
    history_search_query: String,
    history_search_selected: usize,
    last_cancelled_prompt: Option<String>,
    last_changed_file: Option<String>,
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
            attachments: Vec::new(),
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
            jump_last_rect: None,
            input_rect: None,
            tab_rects: Vec::new(),
            tool_hitboxes: Vec::new(),
            hover_tool: None,
            show_thinking: false,
            notifications: Vec::new(),
            modal: None,
            show_sidebar: true,
            compact_mode: false,
            current_session_id: None,
            palette_open: false,
            palette_query: String::new(),
            palette_selected: 0,
            history_search: false,
            history_search_query: String::new(),
            history_search_selected: 0,
            last_cancelled_prompt: None,
            last_changed_file: None,
        }
    }

    pub fn notify(&mut self, level: NotifyLevel, text: impl Into<String>) {
        let text = text.into();
        self.logs.push(format!("[{:?}] {}", level, text));
        if self.logs.len() > MAX_LOGS { let drain = self.logs.len() - MAX_LOGS; self.logs.drain(0..drain); }
        self.notifications.push(Notification { level, text, created_at: Instant::now(), ttl: Duration::from_secs(4) });
        if self.notifications.len() > 4 { let drain = self.notifications.len() - 4; self.notifications.drain(0..drain); }
    }

    pub fn open_modal(&mut self, title: impl Into<String>, body: impl Into<String>, kind: NotifyLevel) {
        self.modal = Some(Modal { title: title.into(), body: body.into(), kind });
    }

    pub fn close_modal(&mut self) { self.modal = None; }

    fn prune_notifications(&mut self) {
        let now = Instant::now();
        self.notifications.retain(|n| now.duration_since(n.created_at) < n.ttl);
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

    /// Insere um texto colado inteiro no input, preservando quebras de linha.
    fn input_insert_str(&mut self, text: &str) {
        let clean: String = text
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .chars()
            .map(|c| if c == '\t' { ' ' } else { c })
            .filter(|c| *c == '\n' || !c.is_control())
            .collect();
        if clean.is_empty() {
            return;
        }
        let byte = self.char_to_byte(self.input_cursor);
        let added = clean.chars().count();
        self.input.insert_str(byte, &clean);
        self.input_cursor += added;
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
        if self.input_cursor > 0 {
            self.input_cursor -= 1;
        }
    }

    fn input_move_right(&mut self) {
        let len = self.input.chars().count();
        self.input_cursor = (self.input_cursor + 1).min(len);
    }

    /// Move cursor left by one word (stops at word boundaries).
    fn input_move_left_word(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let mut pos = self.input_cursor;
        while pos > 0 {
            pos -= 1;
            // Skip whitespace
            if chars[pos].is_whitespace() {
                // Skip consecutive whitespace
                while pos > 0 && chars[pos - 1].is_whitespace() {
                    pos -= 1;
                }
                // Skip the word before the whitespace
                while pos > 0 && !chars[pos - 1].is_whitespace() {
                    pos -= 1;
                }
            }
        }
        self.input_cursor = pos;
    }

    /// Move cursor right by one word (stops at word boundaries).
    fn input_move_right_word(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let len = chars.len();
        let mut pos = self.input_cursor;
        while pos < len {
            // Skip whitespace
            if chars[pos].is_whitespace() {
                // Skip consecutive whitespace
                while pos < len && chars[pos].is_whitespace() {
                    pos += 1;
                }
                // Skip to the next word
                while pos < len && !chars[pos].is_whitespace() {
                    pos += 1;
                }
            } else {
                pos += 1;
            }
        }
        self.input_cursor = pos.min(len);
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
        // @caminho no texto anexa o arquivo e sai do prompt.
        let prompt = self.extract_attachments_from_prompt(&prompt);
        let prompt = if prompt.is_empty() {
            "Analise o(s) arquivo(s) anexado(s).".to_string()
        } else {
            prompt
        };
        let full = self.compose_prompt_with_attachments(&prompt);
        let names: Vec<String> = self.attachments.iter().map(|a| a.name.clone()).collect();
        self.attachments.clear();
        let shown = if names.is_empty() {
            prompt.clone()
        } else {
            format!("{}\n[anexos: {}]", prompt, names.join(", "))
        };
        self.remember_history(&prompt);
        self.push_message(Author::User, shown);
        self.log(format!("usuário: {}", preview(&prompt, 120)));
        if self.active.is_some() {
            self.queue.push_back(full.clone());
            self.log(format!("task em fila (posição {}): {}", self.queue.len(), preview(&prompt, 80)));
            self.push_message(
                Author::System,
                format!("Task em fila (#{}). Ela começa quando a atual terminar. Use /steer <texto> para direcionar a atual.", self.queue.len()),
            );
            return;
        }
        self.dispatch(full);
    }

    /// Resolve caminho colado/digitado (aspas, file://, ~ e relativo ao cwd).
    fn resolve_attach_path(raw: &str) -> Option<PathBuf> {
        let t = raw.trim().trim_matches('"').trim_matches('\'').trim();
        if t.is_empty() {
            return None;
        }
        let t = t.strip_prefix("file://").unwrap_or(t);
        let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).ok();
        let candidate = if let Some(rest) = t.strip_prefix("~/").or_else(|| t.strip_prefix("~\\")) {
            match home {
                Some(h) => PathBuf::from(h).join(rest),
                None => PathBuf::from(t),
            }
        } else {
            PathBuf::from(t)
        };
        let abs = if candidate.is_absolute() {
            candidate
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join(candidate)
        };
        if abs.is_file() {
            Some(abs)
        } else {
            None
        }
    }

    /// Le e anexa um arquivo de texto ao proximo prompt.
    fn attach_file(&mut self, abs: &Path) -> std::result::Result<(), String> {
        let path = abs.to_string_lossy().to_string();
        if self.attachments.iter().any(|a| a.path == path) {
            return Ok(());
        }
        if self.attachments.len() >= MAX_ATTACHMENTS {
            return Err(format!("limite de {MAX_ATTACHMENTS} arquivos anexados atingido"));
        }
        let meta = std::fs::metadata(abs).map_err(|e| format!("nao consegui abrir {path}: {e}"))?;
        if meta.len() > MAX_ATTACH_FILE_BYTES as u64 {
            return Err(format!(
                "{} e grande demais ({} KB; limite {} KB)",
                path,
                meta.len() / 1024,
                MAX_ATTACH_FILE_BYTES / 1024
            ));
        }
        let bytes = std::fs::read(abs).map_err(|e| format!("falha ao ler {path}: {e}"))?;
        if bytes.iter().take(8192).any(|b| *b == 0) {
            return Err(format!("{path} parece binario; so arquivos de texto sao aceitos"));
        }
        let content = String::from_utf8_lossy(&bytes).to_string();
        let used: usize = self.attachments.iter().map(|a| a.content.len()).sum();
        if used + content.len() > MAX_ATTACH_TOTAL_BYTES {
            return Err(format!(
                "anexos passam do limite total de {} KB",
                MAX_ATTACH_TOTAL_BYTES / 1024
            ));
        }
        let chars = content.chars().count();
        let name = abs.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.clone());
        self.attachments.push(Attachment { path: path.clone(), name: name.clone(), chars, content });
        self.push_message(
            Author::System,
            format!("Anexado: {name} ({chars} chars) — envie o prompt ou use /attach clear para remover."),
        );
        self.log(format!("anexado: {path} ({chars} chars)"));
        Ok(())
    }

    /// Trata uma colagem: se o texto for um ou mais caminhos de arquivo
    /// existentes (arrastar arquivo para o terminal), anexa em vez de colar.
    fn handle_paste(&mut self, text: &str) -> bool {
        let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        if !lines.is_empty() {
            let mut resolved: Vec<PathBuf> = Vec::new();
            let mut all_paths = true;
            for l in &lines {
                match Self::resolve_attach_path(l) {
                    Some(p) => resolved.push(p),
                    None => {
                        all_paths = false;
                        break;
                    }
                }
            }
            if all_paths && !resolved.is_empty() {
                for p in resolved {
                    if let Err(e) = self.attach_file(&p) {
                        self.push_message(Author::Alert, e);
                    }
                }
                return true;
            }
        }
        self.input_insert_str(text);
        false
    }

    /// Remove tokens `@caminho` (ou `@"caminho com espaco"`) do prompt e
    /// anexa os arquivos que existirem.
    fn extract_attachments_from_prompt(&mut self, prompt: &str) -> String {
        let chars: Vec<char> = prompt.chars().collect();
        let mut out = String::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            let at_boundary = c == '@' && (i == 0 || chars[i - 1].is_whitespace());
            if at_boundary {
                let mut j = i + 1;
                let mut raw = String::new();
                if j < chars.len() && chars[j] == '"' {
                    j += 1;
                    while j < chars.len() && chars[j] != '"' {
                        raw.push(chars[j]);
                        j += 1;
                    }
                    if j < chars.len() {
                        j += 1;
                    }
                } else {
                    while j < chars.len() && !chars[j].is_whitespace() {
                        raw.push(chars[j]);
                        j += 1;
                    }
                }
                if let Some(abs) = Self::resolve_attach_path(&raw) {
                    if self.attach_file(&abs).is_ok() {
                        i = j;
                        continue;
                    }
                }
            }
            out.push(c);
            i += 1;
        }
        out.trim().to_string()
    }

    /// Monta o prompt final com o conteudo dos anexos.
    fn compose_prompt_with_attachments(&self, prompt: &str) -> String {
        if self.attachments.is_empty() {
            return prompt.to_string();
        }
        let mut out = prompt.to_string();
        out.push_str("\n\n[ARQUIVOS ANEXADOS PELO USUARIO]\n");
        for a in &self.attachments {
            out.push_str(&format!("\n--- arquivo: {} ({} chars) ---\n", a.path, a.chars));
            out.push_str(&a.content);
            if !a.content.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("--- fim do arquivo ---\n");
        }
        out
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
            self.last_cancelled_prompt = Some(active.prompt.clone());
            if let Some(tx) = &self.commands_tx {
                let _ = tx.send(UiCommand::Cancel { task_id: active.task_id });
                self.log(format!("cancelamento solicitado (task #{})", active.task_id));
            }
        } else {
            self.push_message(Author::System, "Nenhuma task ativa para cancelar.");
        }
    }

    fn reopen_cancelled_task(&mut self) {
        if let Some(prompt) = self.last_cancelled_prompt.take() {
            self.push_message(Author::System, format!("Reabrindo task cancelada: {}", preview(&prompt, 80)));
            self.submit_prompt(prompt);
        } else {
            self.push_message(Author::System, "Nenhuma task cancelada para reabrir.");
        }
    }

    fn undo_last_file_change(&mut self) {
        if let Some(path) = self.last_changed_file.clone() {
            let out = std::process::Command::new("git")
                .args(["checkout", "--", &path])
                .output();
            match out {
                Ok(o) if o.status.success() => {
                    self.changed_files.remove(&path);
                    self.last_changed_file = None;
                    self.push_message(Author::System, format!("Desfeito: {path}"));
                    self.log(format!("undo: {path}"));
                }
                Ok(o) => {
                    let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
                    self.push_message(Author::Alert, format!("Falha ao desfazer {path}: {err}"));
                }
                Err(e) => self.push_message(Author::Alert, format!("git indisponível: {e}")),
            }
        } else {
            self.push_message(Author::System, "Nenhum arquivo alterado para desfazer.");
        }
    }

    fn history_search_matches(&self) -> Vec<String> {
        let q = self.history_search_query.to_lowercase();
        let mut out: Vec<String> = self.history.iter()
            .rev()
            .filter(|h| q.is_empty() || h.to_lowercase().contains(&q))
            .cloned()
            .collect();
        out.dedup();
        out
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
                self.attachments.clear();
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
            "/tasks" => {
                let active = match &self.active {
                    Some(a) => format!(
                        "#{} - {} - {:.1}s - {} ferramenta(s)",
                        a.task_id,
                        preview(&a.prompt, 50),
                        a.started.elapsed().as_secs_f32(),
                        a.tools.len()
                    ),
                    None => "ocioso".to_string(),
                };
                let items: Vec<String> = self
                    .queue
                    .iter()
                    .enumerate()
                    .map(|(i, q)| format!("{}. {}", i + 1, preview(q, 80)))
                    .collect();
                self.push_message(Author::System, format!(
                    "Task ativa:\n{}\nFila ({}):\n{}\n\nPersistentes: use `aoryu task list` (CLI) ou /api/autonomous/tasks (daemon).",
                    active,
                    self.queue.len(),
                    items.join("\n")
                ));
            }
            "/task" => {
                let a = args.trim();
                if a.is_empty() || a == "list" {
                    match aoryu_agent::autonomous::task_store::list() {
                        Ok(list) if !list.is_empty() => {
                            let mut out = vec![format!("Tasks persistentes ({}):", list.len())];
                            for t in list.iter().take(20) {
                                let short = t.id.get(..8).unwrap_or(&t.id);
                                out.push(format!("- {}  {:<10}  attempts={}  {}", short, t.state.as_str(), t.attempts, preview(&t.mission, 70)));
                            }
                            out.push("Use /task <id> para detalhes.".into());
                            self.push_message(Author::System, out.join("\n"));
                        }
                        Ok(_) => self.push_message(Author::System, "Nenhuma task persistente. Use `aoryu task create ...`.".to_string()),
                        Err(e) => self.push_message(Author::Alert, format!("Erro: {e}")),
                    }
                } else {
                    match aoryu_agent::autonomous::task_store::load(a) {
                        Ok(t) => {
                            let mut out = vec![format!("Task {}", t.id)];
                            out.push(format!("state: {}", t.state.as_str()));
                            out.push(format!("mission: {}", t.mission));
                            out.push(format!("mode/agent/model: {}/{}/{}", t.mode, t.agent_id, t.model_id));
                            out.push(format!("attempts: {}/{}", t.attempts, t.max_attempts));
                            out.push(format!("subtasks: {}", t.subtasks.len()));
                            for s in &t.subtasks { out.push(format!("  - [{}] {} {}", match s.status { aoryu_agent::autonomous::SubtaskStatus::Pending=>" ", aoryu_agent::autonomous::SubtaskStatus::InProgress=>">", aoryu_agent::autonomous::SubtaskStatus::Done=>"x", aoryu_agent::autonomous::SubtaskStatus::Failed=>"!", aoryu_agent::autonomous::SubtaskStatus::Skipped=>"-" }, s.title, if s.notes.is_empty(){String::new()} else {format!("({})", s.notes)})); }
                            out.push(format!("criteria: {}", t.acceptance_criteria.len()));
                            for c in &t.acceptance_criteria { out.push(format!("  - {:?}: {}", c.status, c.description)); }
                            if !t.verification_summary.is_empty() { out.push(format!("verification: {}", t.verification_summary)); }
                            if let Some(err)=&t.last_error { out.push(format!("last_error: {err}")); }
                            let tail: Vec<String> = t.events.iter().rev().take(8).rev().map(|e| format!("  * {} {} {}", e.ts, e.kind, e.message)).collect();
                            if !tail.is_empty() { out.push("events:".into()); out.extend(tail); }
                            self.push_message(Author::System, out.join("\n"));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("Task não encontrada: {e}")),
                    }
                }
            }
            "/workflow" => {
                let mut p = args.splitn(2, char::is_whitespace);
                let sub = p.next().unwrap_or("");
                let rest = p.next().unwrap_or("").trim();
                match sub {
                    "undo" => match aoryu_core::workflows::undo_delete() {
                        Ok(n) => self.push_message(Author::System, format!("Workflow desfeito ({n} workflow(s) restaurado(s)).")),
                        Err(e) => self.push_message(Author::Alert, format!("Erro: {e}")),
                    },
                    "list" | "" => match aoryu_core::workflows::list() {
                        Ok(items) if items.is_empty() => self.push_message(Author::System, "Nenhum workflow salvo.".to_string()),
                        Ok(items) => {
                            let mut out = String::from("Workflows:\n");
                            for w in items { out.push_str(&format!("  {} ({} passos)\n", w.name, w.steps.len())); }
                            self.push_message(Author::System, out.trim_end().to_string());
                        }
                        Err(e) => self.push_message(Author::Alert, format!("Erro: {e}")),
                    },
                    _ => self.push_message(Author::System, "Uso: /workflow list|undo".to_string()),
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
            "/thinking" => {
                let a = args.trim().to_ascii_lowercase();
                self.show_thinking = match a.as_str() {
                    "on" | "1" | "true" | "show" => true,
                    "off" | "0" | "false" | "hide" => false,
                    _ => !self.show_thinking,
                };
                let msg = if self.show_thinking {
                    "Pensamento em tempo real: ATIVADO (Ctrl+O para ocultar)."
                } else {
                    "Pensamento em tempo real: OCULTO (Ctrl+O para mostrar)."
                };
                self.push_message(Author::System, msg.to_string());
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
                let a = args.trim();
                if a.is_empty() {
                    let m = self.model_label.clone();
                    let ctx = self.context_label();
                    self.push_message(Author::System, format!("Modelo ativo: {m} · contexto {ctx}\nUse /model <id> ou /use <provider/model> para trocar."));
                } else {
                    self.change_model(a);
                }
            },
            "/new" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::NewSession);
                }
                self.current_session_id = None;
                self.push_message(Author::System, "Nova sessao iniciada. Use /save [titulo] para persistir.");
            },
            "/reset" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::ResetSession);
                }
                self.active_skill = None;
                self.attachments.clear();
                self.messages.clear();
                self.current_session_id = None;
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
            "/attach" | "/file" => {
                let a = args.trim();
                if a.is_empty() {
                    if self.attachments.is_empty() {
                        self.push_message(
                            Author::System,
                            "Nenhum arquivo anexado. Use @caminho no prompt, arraste/cole o caminho do arquivo ou /attach <caminho>.",
                        );
                    } else {
                        let list: Vec<String> = self
                            .attachments
                            .iter()
                            .map(|x| format!("  {} ({} chars) — {}", x.name, x.chars, x.path))
                            .collect();
                        self.push_message(Author::System, format!("Anexos ({}):\n{}", self.attachments.len(), list.join("\n")));
                    }
                } else if a.eq_ignore_ascii_case("clear") {
                    let n = self.attachments.len();
                    self.attachments.clear();
                    self.push_message(Author::System, format!("Anexos removidos ({n})."));
                } else {
                    let (raw, question) = parse_file_command_args(a);
                    match Self::resolve_attach_path(&raw) {
                        Some(abs) => match self.attach_file(&abs) {
                            Ok(()) => {
                                if !question.is_empty() {
                                    self.submit_prompt(question);
                                }
                            }
                            Err(e) => self.push_message(Author::Alert, e),
                        },
                        None => self.push_message(Author::Alert, format!("Arquivo nao encontrado: {raw}")),
                    }
                }
            }
            "/notify" => {
                let (lvl, msg) = parse_notify_args(args);
                self.notify(lvl, if msg.is_empty() { "Notificação de teste do AORYU.".to_string() } else { msg });
            }
            "/modal" => {
                let (lvl, msg) = parse_notify_args(args);
                self.open_modal("AORYU", if msg.is_empty() { "Este é um modal de teste no terminal.

Enter/Esc para fechar.".to_string() } else { msg }, lvl);
            }
            "/doctor" => {
                let cfg = aoryu_core::config::AoryuConfig::config_path();
                let data = aoryu_core::config_dir();
                let model = self.model_label.clone();
                let provider = if self.config.models.default_provider.is_empty() { "(nenhum)".to_string() } else { self.config.models.default_provider.clone() };
                let mut lines = vec![
                    "AORYU doctor".to_string(),
                    format!("- config: {}{}", cfg.display(), if cfg.exists(){" (ok)"} else {" (ausente)"}),
                    format!("- data_dir: {}{}", data.display(), if data.exists(){" (ok)"} else {" (ausente)"}),
                    format!("- default_provider: {provider}"),
                    format!("- default_model: {}", if self.config.models.default_model.is_empty() { "(nenhum)".to_string() } else { self.config.models.default_model.clone() }),
                    format!("- modelo ativo: {model}"),
                    format!("- providers configurados: {}", self.providers_count),
                    format!("- modelos no cat?logo: {}", self.models_count),
                    format!("- modo: {}", self.mode),
                ];
                // checks r?pidos
                let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| "?".into());
                lines.push(format!("- cwd: {cwd}"));
                if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
                    let aoryu = std::path::PathBuf::from(&home).join(".config").join("aoryu");
                    lines.push(format!("- ~/.config/aoryu: {}{}", aoryu.display(), if aoryu.exists(){" (ok)"} else {" (ausente)"}));
                }
                self.push_message(Author::System, lines.join("\n"));
            }
            "/models" => {
                let mut lines = vec!["Modelos (config/cat?logo local):".to_string()];
                if !self.config.models.default_model.is_empty() { let dm = &self.config.models.default_model;
                    lines.push(format!("- default: {dm}"));
                }
                // tenta listar modelos conhecidos pelo config do runtime local
                let models_dir = aoryu_core::config_dir().join("models");
                if models_dir.exists() {
                    if let Ok(rd) = std::fs::read_dir(&models_dir) {
                        let mut n = 0;
                        for e in rd.flatten() {
                            let p = e.path();
                            if p.is_file() {
                                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                                    lines.push(format!("- {name}"));
                                    n += 1;
                                    if n >= 50 { lines.push("- ... (limite 50)".into()); break; }
                                }
                            }
                        }
                        if n == 0 { lines.push("- (nenhum arquivo em data_dir/models)".into()); }
                    }
                } else {
                    lines.push(format!("- pasta local n?o encontrada: {}", models_dir.display()));
                }
                lines.push("Dica: use `aoryu models list` / `aoryu models load <gguf>` no CLI.".into());
                self.push_message(Author::System, lines.join("\n"));
            }
            "/provider" | "/providers" => {
                let mut lines = vec!["Providers configurados:".to_string()];
                // AoryuConfig stores provider config in providers map; we show what we can.
                let default = if self.config.models.default_provider.is_empty() { "(nenhum)".to_string() } else { self.config.models.default_provider.clone() };
                lines.push(format!("- default: {default}"));
                // try to show known providers from config serialization
                if let Ok(v) = serde_json::to_value(&self.config) {
                    if let Some(providers) = v.get("providers").and_then(|x| x.as_object()) {
                        if providers.is_empty() { lines.push("- (nenhum provider no config)".into()); }
                        for (name, cfg) in providers.iter() {
                            let model = cfg.get("default_model").and_then(|x| x.as_str()).unwrap_or("-");
                            let base = cfg.get("base_url").and_then(|x| x.as_str()).unwrap_or("-");
                            let enabled = cfg.get("enabled").and_then(|x| x.as_bool()).unwrap_or(true);
                            lines.push(format!("- {name}  enabled={enabled}  model={model}  base={base}"));
                        }
                    } else {
                        lines.push("- (config.providers indispon?vel)".into());
                    }
                }
                lines.push("Dica: `aoryu providers list` / `aoryu providers add ...`".into());
                self.push_message(Author::System, lines.join("\n"));
            }
            "/agent" => {
                let name = args.trim();
                if name.is_empty() {
                    self.push_message(Author::System, format!("Agente/persona ativa: {}", self.active_skill.as_deref().unwrap_or("(nenhuma skill/persona)")));
                } else {
                    // reuse skill mechanism as lightweight persona/agent selection
                    match aoryu_core::skills::load_skill(name) {
                        Ok((path, _)) => {
                            let n = name.trim_end_matches(".md").to_string();
                            self.active_skill = Some(n.clone());
                            if let Some(tx) = &self.commands_tx { let _ = tx.send(UiCommand::SetSkill(Some(n.clone()))); }
                            self.push_message(Author::System, format!("Agente/persona ativa: {n} ({})", path.display()));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("Agente/persona n?o encontrada: {e}")),
                    }
                }
            }
            "/agents" => {
                let list = aoryu_core::skills::list_skills();
                if list.is_empty() {
                    self.push_message(Author::System, "Nenhum agente/persona/skill encontrado. Use ~/.config/aoryu/agents ou skills/.".to_string());
                } else {
                    let mut lines = vec![format!("Agentes/personas/skills ({}):", list.len())];
                    for s in &list {
                        let mark = if self.active_skill.as_deref() == Some(&s.name) { "*" } else { " " };
                        lines.push(format!(" {mark} {:<18} [{}] {}", s.name, s.source, s.summary));
                    }
                    lines.push("Use /agent <nome> para ativar.".into());
                    self.push_message(Author::System, lines.join("\n"));
                }
            }
            "/tools" => {
                // TUI doesn't own tool registry directly; show known built-ins.
                let tools = [
                    "shell", "read_file", "write_file", "edit_file", "list_files", "grep", "glob",
                    "web_fetch", "git_status", "git_diff", "apply_patch", "memory_read", "memory_write",
                    "agent_run", "agent_team (CLI)", "skydive (CLI/desktop)",
                ];
                let mut lines = vec!["Ferramentas disponíveis (built-ins/CLI):".to_string()];
                for t in tools { lines.push(format!("- {t}")); }
                lines.push("Dica: no daemon/web veja também /agent/runs e skills.".into());
                self.push_message(Author::System, lines.join("\n"));
            }
            "/plugins" => {
                let manifests = aoryu_core::plugins::list_manifests();
                let discovered = aoryu_core::plugins::discover_external_plugins();
                if manifests.is_empty() && discovered.is_empty() {
                    self.push_message(Author::System, "Nenhum plugin encontrado. Suporta: AORYU (plugin.toml), Claude (.claude-plugin/plugin.json), OpenCode (opencode.json plugins/dirs).".to_string());
                } else {
                    let mut lines = vec![format!("Plugins ({} manifestos, {} descobertos):", manifests.len(), discovered.len())];
                    for (p, m) in &manifests {
                        lines.push(format!("  - {} v{} [{}] {}", m.plugin.name, m.plugin.version, m.plugin.kind, p.display()));
                    }
                    for d in &discovered {
                        lines.push(format!("  - {} [{}] {}", d.name, d.kind, d.path.display()));
                    }
                    self.push_message(Author::System, lines.join("\n"));
                }
            }
            "/sessions" => {
                match aoryu_core::session::list() {
                    Ok(list) if list.is_empty() => {
                        self.push_message(Author::System, "Nenhuma sessão salva. Use /save [titulo] para salvar a conversa atual.".to_string());
                    }
                    Ok(list) => {
                        let mut lines = vec![format!("Sessões salvas ({}):", list.len())];
                        for s in list.iter().take(40) {
                            let mark = if self.current_session_id.as_deref() == Some(&s.id) { "*" } else { " " };
                            lines.push(format!(" {mark} {}  msgs={}  modelo={}/{}  (id: {})", s.title, s.messages, s.provider_id, s.model_id, &s.id[..8.min(s.id.len())]));
                        }
                        lines.push("Use /session <id|titulo> para carregar. /save [titulo] para salvar. /session new para nova.".into());
                        self.push_message(Author::System, lines.join("\n"));
                    }
                    Err(e) => self.push_message(Author::Alert, format!("Falha ao listar sessões: {e}")),
                }
            }
            "/session" => {
                let a = args.trim();
                if a.is_empty() || a == "current" {
                    match &self.current_session_id {
                        Some(id) => self.push_message(Author::System, format!("Sessão atual: {}\nUse /sessions para listar ou /session <id> para carregar outra.", id)),
                        None => self.push_message(Author::System, "Nenhuma sessão carregada. Use /session <id|titulo> ou /save [titulo].".to_string()),
                    }
                } else if a == "new" {
                    self.current_session_id = None;
                    self.messages.clear();
                    self.push_message(Author::Agent, "Nova sessão. Descreva sua tarefa.");
                } else {
                    match aoryu_core::session::load(a) {
                        Ok(s) => {
                            self.messages.clear();
                            for m in &s.messages {
                                let author = match m.role {
                                    aoryu_core::types::Role::User => Author::User,
                                    aoryu_core::types::Role::Assistant => Author::Agent,
                                    _ => Author::System,
                                };
                                self.messages.push(ChatEntry { author, text: m.content.clone() });
                            }
                            if !s.provider_id.is_empty() && !s.model_id.is_empty() {
                                self.model_label = format!("{}/{}", s.provider_id, s.model_id);
                            } else if !s.model_id.is_empty() {
                                self.model_label = s.model_id.clone();
                            }
                            self.current_session_id = Some(s.id.clone());
                            self.push_message(Author::System, format!("Sessão carregada: {} ({} msgs).", s.title, s.messages.len()));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("Falha ao carregar sessão: {e}")),
                    }
                }
            }
            "/save" => {
                let title = if args.trim().is_empty() {
                    format!("Sessao {}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))
                } else {
                    args.trim().to_string()
                };
                let provider_id = self.config.models.default_provider.clone();
                let model_id = if self.model_label.contains('/') {
                    self.model_label.splitn(2, '/').nth(1).unwrap_or(&self.model_label).to_string()
                } else if !self.config.models.default_model.is_empty() {
                    self.config.models.default_model.clone()
                } else {
                    self.model_label.clone()
                };
                let mut session = if let Some(id) = &self.current_session_id {
                    aoryu_core::session::load(id).unwrap_or_else(|_| aoryu_core::session::Session::new(title.clone(), provider_id.clone(), model_id.clone()))
                } else {
                    aoryu_core::session::Session::new(title.clone(), provider_id.clone(), model_id.clone())
                };
                session.title = title.clone();
                session.provider_id = provider_id;
                session.model_id = model_id;
                session.messages = self.messages.iter().map(|m| {
                    let role = match m.author {
                        Author::User => aoryu_core::types::Role::User,
                        Author::Agent => aoryu_core::types::Role::Assistant,
                        _ => aoryu_core::types::Role::System,
                    };
                    aoryu_core::types::ChatMessage {
                        role,
                        content: m.text.clone(),
                        tool_call_id: None,
                        tool_calls: None,
                        parts: None,
                        images: Vec::new(),
                    }
                }).collect();
                match aoryu_core::session::save(&session) {
                    Ok(_) => {
                        self.current_session_id = Some(session.id.clone());
                        self.push_message(Author::System, format!("Sessão salva: {} (id: {}, {} msgs).", session.title, &session.id[..8.min(session.id.len())], session.messages.len()));
                    }
                    Err(e) => self.push_message(Author::Alert, format!("Falha ao salvar sessão: {e}")),
                }
            }
            "/runs" => {
                self.panel = Panel::Runs;
                let n = aoryu_core::agent_runs::list(100).map(|v| v.len()).unwrap_or(0);
                self.push_message(Author::System, format!("Runs locais: {n}. Painel Runs aberto. Monitor web: http://127.0.0.1:8089/strata/web/agent-runs.html"));
            }
            "/logs" => { self.panel = Panel::Logs; self.scroll_back = 0; }
            "/chat" => { self.panel = Panel::Chat; self.scroll_back = 0; }
            "/panel" => {
                let p = args.trim().to_ascii_lowercase();
                self.panel = match p.as_str() {
                    "chat" => Panel::Chat,
                    "providers"|"provider" => Panel::Providers,
                    "models"|"model" => Panel::Models,
                    "agents"|"agent" => Panel::Agents,
                    "runs"|"run" => Panel::Runs,
                    "system"|"sys" => Panel::System,
                    "logs"|"log" => Panel::Logs,
                    "changes"|"diff"|"diffs" => Panel::Changes,
                    _ => { self.push_message(Author::Alert, "Uso: /panel chat|providers|models|agents|runs|system|logs|changes".to_string()); self.panel }
                };
                self.scroll_back = 0;
            }
            "/sidebar" => { self.show_sidebar = !self.show_sidebar; self.push_message(Author::System, format!("Sidebar: {}", if self.show_sidebar {"on"} else {"off"})); }
            "/compact-ui" => { self.compact_mode = !self.compact_mode; self.push_message(Author::System, format!("Modo compacto: {}", if self.compact_mode {"on"} else {"off"})); }
            "/config" => {
                match serde_json::to_string_pretty(&self.config) {
                    Ok(s) => {
                        let max = 6000;
                        let out = if s.len() > max { format!("{}...

(truncado)", &s[..max]) } else { s };
                        self.push_message(Author::System, format!("Config efetiva:\n{out}"));
                    }
                    Err(e) => self.push_message(Author::Alert, format!("Falha ao serializar config: {e}")),
                }
            }
            "/theme" => {
                self.push_message(Author::System, "Tema: AORYU Blue Dragon (azul/ciano/branco). Personaliza??o de tema: em roadmap (edite crates/aoryu-tui/src/theme.rs).".to_string());
            }
            "/keys" => {
                let msg = "Atalhos TUI:\n- Enter: enviar\n- Ctrl+J: nova linha\n- Tab: completar comando / navegar popup\n- ?/?: hist?rico ou popup\n- Ctrl+O: mostrar/ocultar thinking\n- Ctrl+L: limpar input e focar chat\n- Ctrl+R: busca reversa no histórico\n- Ctrl+Shift+T: reabrir task cancelada\n- Ctrl+Shift+Z: desfazer última alteração de arquivo\n- Ctrl+C: cancelar/quit\n- Esc: fechar popup/modal ou cancelar task ativa\n- PgUp/PgDn: rolar\n- /help: comandos";
                self.push_message(Author::System, msg.to_string());
            }
            "/pwd" => {
                let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| "?".into());
                self.push_message(Author::System, format!("cwd: {cwd}"));
            }
            "/cd" => {
                let p = args.trim();
                if p.is_empty() { self.push_message(Author::Alert, "Uso: /cd <path>".to_string()); }
                else {
                    let target = if p == "~" {
                        std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from(p))
                    } else { std::path::PathBuf::from(p) };
                    match std::env::set_current_dir(&target) {
                        Ok(_) => {
                            let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| target.display().to_string());
                            self.push_message(Author::System, format!("cwd: {cwd}"));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("cd falhou: {e}")),
                    }
                }
            }
            "/ls" => {
                let p = args.trim();
                let dir = if p.is_empty() { std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")) } else { std::path::PathBuf::from(p) };
                match std::fs::read_dir(&dir) {
                    Ok(rd) => {
                        let mut items: Vec<String> = rd.flatten().map(|e| {
                            let p=e.path();
                            let name=p.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
                            if p.is_dir() { format!("{name}/") } else { name }
                        }).collect();
                        items.sort();
                        if items.len() > 200 { items.truncate(200); items.push("... (limite 200)".into()); }
                        self.push_message(Author::System, format!("{}:\n{}", dir.display(), items.join("\n")));
                    }
                    Err(e) => self.push_message(Author::Alert, format!("ls falhou: {e}")),
                }
            }
            "/cat" => {
                let p = args.trim();
                if p.is_empty() { self.push_message(Author::Alert, "Uso: /cat <path>".to_string()); }
                else {
                    match std::fs::read_to_string(p) {
                        Ok(s) => {
                            let max=8000;
                            let out = if s.len()>max { format!("{}...

(truncado)", &s[..max]) } else { s };
                            self.push_message(Author::System, format!("{p}:\n{out}"));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("cat falhou: {e}")),
                    }
                }
            }
            "/use" => {
                let name = args.trim();
                if name.is_empty() {
                    self.push_message(Author::Alert, "Uso: /use <provider/model> (ex: openai/gpt-4o ou local/arquivo.gguf)".to_string());
                } else {
                    self.change_model(name);
                }
            }
            "/load" => {
                let name = args.trim();
                if name.is_empty() {
                    self.push_message(Author::Alert, "Uso: /load <arquivo.gguf|caminho> [--threads N --ctx-size N --gpu-layers N]".to_string());
                } else {
                    // resolve caminho: se n?o for caminho absoluto/existente, tenta ~/.config/aoryu/models
                    let raw = name.split_whitespace().next().unwrap_or(name);
                    let mut path = std::path::PathBuf::from(raw);
                    if !path.exists() {
                        let candidate = aoryu_core::config_dir().join("models").join(raw);
                        if candidate.exists() { path = candidate; }
                    }
                    if !path.exists() {
                        self.push_message(Author::Alert, format!("Modelo n?o encontrado: {}", path.display()));
                    } else {
                        let extra: Vec<String> = name.split_whitespace().skip(1).map(|s| s.to_string()).collect();
                        let exe = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("aoryu"));
                        let mut cmd = std::process::Command::new(exe);
                        cmd.arg("models").arg("load").arg("--engine").arg("aoryu").arg(&path).arg("--auto-fit");
                        for a in &extra { cmd.arg(a); }
                        cmd.stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
                        match cmd.spawn() {
                            Ok(_) => self.push_message(Author::System, format!("Carregando modelo em background: {} (auto-fit). Use /models ou `aoryu models status`.", path.display())),
                            Err(e) => self.push_message(Author::Alert, format!("Falha ao iniciar carregamento: {e}")),
                        }
                    }
                }
            }
            "/export" => {
                let raw = args.trim();
                let want_json = raw.to_ascii_lowercase().ends_with(".json");
                let path = if raw.is_empty() {
                    let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                    std::path::PathBuf::from(format!("aoryu-chat-{ts}.md"))
                } else { std::path::PathBuf::from(raw) };
                let content = if want_json {
                    let msgs: Vec<serde_json::Value> = self.messages.iter().map(|m| {
                        let who = match m.author { Author::User=>"user", Author::Agent=>"aoryu", Author::System=>"system", Author::Alert=>"alert" };
                        serde_json::json!({ "role": who, "text": m.text })
                    }).collect();
                    serde_json::to_string_pretty(&serde_json::json!({
                        "format": "aoryu-chat-v1",
                        "model": self.model_label,
                        "messages": msgs
                    })).unwrap_or_else(|_| "{}".to_string())
                } else {
                    let mut md = String::from("# AORYU Chat Export\n\n");
                    for m in &self.messages {
                        let who = match m.author { Author::User=>"User", Author::Agent=>"AORYU", Author::System=>"System", Author::Alert=>"Alert" };
                        md.push_str(&format!("## {who}\n\n{}\n\n", m.text));
                    }
                    md
                };
                match std::fs::write(&path, content) {
                    Ok(_) => self.push_message(Author::System, format!("Conversa exportada ({}): {}", if want_json {"JSON"} else {"Markdown"}, path.display())),
                    Err(e) => self.push_message(Author::Alert, format!("Export falhou: {e}")),
                }
            }
            "/copy" => {
                if let Some(last) = self.messages.iter().rev().find(|m| m.author == Author::Agent) {
                    // best-effort clipboard via Windows clip / pbcopy not guaranteed; show fallback
                    #[cfg(windows)]
                    {
                        use std::process::{Command, Stdio};
                        use std::io::Write;
                        let mut child = Command::new("cmd").args(["/C","clip"]).stdin(Stdio::piped()).spawn();
                        if let Ok(ref mut c) = child {
                            if let Some(stdin) = c.stdin.as_mut() { let _ = stdin.write_all(last.text.as_bytes()); }
                            let _ = c.wait();
                            self.push_message(Author::System, "?ltima resposta copiada para a ?rea de transfer?ncia.".to_string());
                        } else {
                            self.push_message(Author::Alert, "N?o foi poss?vel acessar o clipboard.".to_string());
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        self.push_message(Author::System, format!("(clipboard n?o integrado neste SO) ?ltima resposta:\n{}", last.text));
                    }
                } else {
                    self.push_message(Author::Alert, "Nenhuma resposta do agente para copiar.".to_string());
                }
            }
            "/retry" => {
                if let Some(last_user) = self.messages.iter().rev().find(|m| m.author == Author::User).map(|m| m.text.clone()) {
                    self.push_message(Author::System, format!("Reenviando: {}", preview(&last_user, 120)));
                    self.dispatch(last_user);
                } else {
                    self.push_message(Author::Alert, "Nenhuma mensagem do usu?rio para reenviar.".to_string());
                }
            }
            "/quit" => {
                self.quit = true;
            }
            other => {
                self.push_message(Author::Alert, format!("Comando desconhecido: {other} (use /help)"));
            }
        }
    }

    /// Troca o modelo ativo: atualiza config, avisa o worker e persiste.
    fn change_model(&mut self, name: &str) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        self.model_label = name.to_string();
        let model_id = if let Some((provider, model)) = name.split_once('/') {
            if !provider.is_empty() {
                self.config.models.default_provider = provider.to_string();
            }
            if !model.is_empty() {
                self.config.models.default_model = model.to_string();
                model.to_string()
            } else {
                name.to_string()
            }
        } else {
            self.config.models.default_model = name.to_string();
            name.to_string()
        };
        if let Some(tx) = &self.commands_tx {
            let _ = tx.send(UiCommand::SetModel(Some(model_id)));
        }
        if let Err(e) = self.config.save() {
            self.push_message(Author::Alert, format!("Modelo ativo: {name} (nao salvou config: {e}; vale nesta sessao)"));
        } else {
            self.push_message(Author::System, format!("Modelo ativo definido: {name} (config salva)."));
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
                            output: String::new(),
                            expanded: false,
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
            TuiEvent::ToolEnd { task_id, tool, ok, duration_ms, summary, output } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        if let Some(t) = a.tools.iter_mut().rev().find(|t| t.tool == tool && t.status == ToolStatus::Running) {
                            t.status = if ok { ToolStatus::Ok } else { ToolStatus::Err };
                            t.duration_ms = duration_ms;
                            t.summary = sanitize_line(&summary, 160);
                            t.output = truncate_chars(&output, 8000);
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
                self.last_changed_file = Some(path.clone());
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
                    // Preserva o texto já transmitido em streaming: alguns provedores/modelos
                    // entregam o conteúdo em deltas mas o texto final agregado vem vazio.
                    let streamed = self
                        .active
                        .as_ref()
                        .map(|a| a.streaming.clone())
                        .unwrap_or_default();
                    let thought = self
                        .active
                        .as_ref()
                        .map(|a| a.thinking.clone())
                        .unwrap_or_default();
                    self.active = None;
                    if ok {
                        let final_text = if !text.trim().is_empty() {
                            text
                        } else if !streamed.trim().is_empty() {
                            streamed
                        } else if !thought.trim().is_empty() {
                            // Último recurso: modelo colocou a resposta inteira no canal de
                            // raciocínio (ex.: <think> sem fechamento). Melhor mostrar do que
                            // perder a resposta.
                            thought
                        } else {
                            "(sem texto final)".to_string()
                        };
                        self.push_message(Author::Agent, format!("{final_text}\n\n[{} etapa(s)]", steps));
                        self.dragon_state = DragonState::Done;
                        self.notify(NotifyLevel::Success, format!("Task #{} concluída ({} etapa(s))", task_id, steps));
                    } else {
                        let msg = error.unwrap_or_else(|| "falha desconhecida".to_string());
                        self.push_message(Author::Alert, format!("Task falhou: {msg}"));
                        self.notify(NotifyLevel::Error, format!("Task #{} falhou", task_id));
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

/// Separa `/file <caminho> [pergunta]` (aceita caminho entre aspas).
fn parse_file_command_args(args: &str) -> (String, String) {
    let t = args.trim();
    if let Some(rest) = t.strip_prefix('"') {
        if let Some(end) = rest.find('"') {
            let path = rest[..end].to_string();
            let question = rest[end + 1..].trim().to_string();
            return (path, question);
        }
    }
    match t.split_once(char::is_whitespace) {
        Some((p, q)) => (p.to_string(), q.trim().to_string()),
        None => (t.to_string(), String::new()),
    }
}

/// Estiliza uma linha de diff (unified diff) com cores tipo OpenCode.
fn diff_style_line(line: &str) -> Span<'static> {
    let s = line.to_string();
    if line.starts_with("+++") || line.starts_with("---") {
        Span::styled(s, Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))
    } else if line.starts_with("@@") {
        Span::styled(s, Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))
    } else if line.starts_with('+') {
        Span::styled(s, Style::default().fg(theme::EMERALD))
    } else if line.starts_with('-') {
        Span::styled(s, Style::default().fg(theme::VIOLET))
    } else if line.starts_with("diff --git") || line.starts_with("index ") {
        Span::styled(s, Style::default().fg(theme::DIM).add_modifier(Modifier::BOLD))
    } else {
        Span::styled(s, Style::default().fg(theme::ICE))
    }
}

/// Renderiza um bloco de diff como linhas coloridas (com prefixo opcional).
fn push_diff_block(lines: &mut Vec<Line<'static>>, diff_text: &str, max_lines: usize, prefix: &str) {
    let mut shown = 0usize;
    for l in diff_text.lines() {
        if shown >= max_lines { break; }
        let span = diff_style_line(l);
        if prefix.is_empty() {
            lines.push(Line::from(span));
        } else {
            lines.push(Line::from(vec![Span::styled(prefix.to_string(), Style::default()), span]));
        }
        shown += 1;
    }
    let remaining = diff_text.lines().count().saturating_sub(shown);
    if remaining > 0 {
        lines.push(Line::from(Span::styled(format!("{prefix}? +{remaining} linhas"), Style::default().fg(theme::DIM))));
    }
}



/// Extrai a seção de diff unificado pertencente a um arquivo (por caminho).
fn extract_file_diff(diff_text: &str, path: &str) -> Option<String> {
    if diff_text.trim().is_empty() || path.trim().is_empty() {
        return None;
    }
    let needle_a = format!("a/{path}");
    let needle_b = format!("b/{path}");
    let mut out = String::new();
    let mut capturing = false;
    for line in diff_text.lines() {
        if line.starts_with("diff --git ") {
            if capturing {
                break;
            }
            if line.contains(&needle_a) || line.contains(&needle_b) || line.contains(path) {
                capturing = true;
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        if capturing {
            out.push_str(line);
            out.push('\n');
        }
    }
    if out.trim().is_empty() { None } else { Some(out) }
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

fn parse_notify_args(args: &str) -> (NotifyLevel, String) {
    let t = args.trim();
    if t.is_empty() { return (NotifyLevel::Info, String::new()); }
    let mut parts = t.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("").to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim().to_string();
    let level = match first.as_str() {
        "ok" | "success" | "sucesso" => NotifyLevel::Success,
        "warn" | "aviso" => NotifyLevel::Warn,
        "erro" | "error" | "err" => NotifyLevel::Error,
        "info" => NotifyLevel::Info,
        _ => return (NotifyLevel::Info, t.to_string()),
    };
    (level, rest)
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
    // Bracketed paste: o terminal entrega a colagem como um texto unico
    // (Event::Paste), sem virar Enter/teclas soltas no meio do prompt.
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture, EnableBracketedPaste)?;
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
    execute!(terminal.backend_mut(), LeaveAlternateScreen, DisableMouseCapture, DisableBracketedPaste)?;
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
            // Drena a rajada de eventos que chegou junta. Uma colagem sem
            // bracketed paste (conhost antigo) chega como varias teclas
            // seguidas; ela precisa virar um texto unico, nao varios envios.
            let mut batch: Vec<Event> = vec![event::read()?];
            while batch.len() < 8192 && event::poll(Duration::from_millis(8)).unwrap_or(false) {
                batch.push(event::read()?);
            }
            if let Some(text) = burst_paste_text(&batch) {
                state.handle_paste(&text);
            } else {
            for ev in batch {
            match ev {
                Event::Paste(text) => {
                    state.handle_paste(&text);
                }
                Event::Key(key) => {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                        state.quit = true;
                        break;
                    }
                    if key.modifiers.contains(KeyModifiers::CONTROL) && (key.code == KeyCode::Char('o') || key.code == KeyCode::Char('O')) {
                        state.show_thinking = !state.show_thinking;
                        let msg = if state.show_thinking {
                            "Pensamento em tempo real: ATIVADO (Ctrl+O para ocultar)."
                        } else {
                            "Pensamento em tempo real: OCULTO (Ctrl+O para mostrar)."
                        };
                        state.log(msg.to_string());
                        state.push_message(Author::System, msg.to_string());
                        continue;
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
                    MouseEventKind::Moved => {
                        state.hover_tool = state
                            .tool_hitboxes
                            .iter()
                            .find(|(r, _)| {
                                mouse.column >= r.x
                                    && mouse.column < r.x + r.width
                                    && mouse.row >= r.y
                                    && mouse.row < r.y + r.height
                            })
                            .map(|(_, i)| *i);
                    }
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
            }
        }
        state.boot_tick = state.boot_tick.wrapping_add(1);
    }
    Ok(())
}

/// Detecta uma colagem que chegou como varias teclas soltas (sem bracketed
/// paste): se houver um Enter no meio de texto digitado na mesma rajada,
/// devolve o texto colado. Assim o Enter colado vira quebra de linha e nao
/// submete o prompt.
fn burst_paste_text(batch: &[Event]) -> Option<String> {
    let mut out = String::new();
    let mut newlines = 0usize;
    let mut chars_after_newline = 0usize;
    let mut seen_newline = false;
    for ev in batch {
        match ev {
            Event::Key(k) => {
                if k.kind != KeyEventKind::Press {
                    continue;
                }
                if k.modifiers.contains(KeyModifiers::CONTROL) || k.modifiers.contains(KeyModifiers::ALT) {
                    return None;
                }
                match k.code {
                    KeyCode::Char(c) => {
                        out.push(c);
                        if seen_newline {
                            chars_after_newline += 1;
                        }
                    }
                    KeyCode::Enter => {
                        out.push('\n');
                        newlines += 1;
                        seen_newline = true;
                    }
                    _ => return None,
                }
            }
            Event::Paste(_) | Event::Mouse(_) | Event::Resize(_, _) | Event::FocusGained | Event::FocusLost => return None,
        }
    }
    // Colagem em rajada: texto+Enter no mesmo batch N?O deve submeter.
    // Heur?stica: Enter sozinho = submit normal; texto+newline em batch de rajada = paste.
    let has_text = out.chars().any(|c| c != '\n' && c != '\r');
    let char_count = out.chars().filter(|c| *c != '\n' && *c != '\r').count();
    let looks_like_paste = newlines >= 2 || chars_after_newline > 0 || (newlines >= 1 && char_count > 2);
    if looks_like_paste && has_text {
        Some(out)
    } else {
        None
    }
}

fn popup_items(state: &TuiState) -> Vec<usize> {
    if state.popup_dismissed {
        return Vec::new();
    }
    filter_commands(&state.input)
}

fn palette_actions() -> Vec<(&'static str, &'static str, &'static str)> {
    let mut items: Vec<(&'static str, &'static str, &'static str)> = vec![
        ("Chat", "Abrir chat", "/chat"),
        ("Models", "Abrir modelos", "/panel models"),
        ("Providers", "Abrir providers", "/panel providers"),
        ("Agents", "Abrir agentes", "/panel agents"),
        ("Runs", "Abrir runs", "/panel runs"),
        ("System", "Abrir sistema", "/panel system"),
        ("Logs", "Abrir logs", "/panel logs"),
        ("Diffs", "Abrir diffs", "/panel changes"),
        ("New Session", "Nova sess?o", "/new"),
        ("Model Status", "Status de modelos", "/models"),
        ("Load Qwen3.5 GGUF", "Carregar modelo local padr?o", "/load Qwen3.5-9B-Q4_K_M.gguf"),
        ("Doctor", "Diagn?stico", "/doctor"),
        ("Export Chat", "Exportar conversa", "/export"),
        ("Toggle Sidebar", "Mostrar/ocultar sidebar", "/sidebar"),
        ("Toggle Compact", "Modo compacto", "/compact-ui"),
        ("Help", "Ajuda", "/help"),
        ("Quit", "Sair", "/quit"),
    ];
    for c in SLASH_COMMANDS {
        items.push((c.name, c.description, c.name));
    }
    items
}

/// Busca fuzzy: todos os caracteres da consulta aparecem em ordem no texto.
fn fuzzy_match(query: &str, text: &str) -> bool {
    if query.is_empty() {
        return true;
    }
    let mut q = query.chars().flat_map(|c| c.to_lowercase());
    let mut cur = q.next();
    for ch in text.chars().flat_map(|c| c.to_lowercase()) {
        if cur == Some(ch) {
            cur = q.next();
            if cur.is_none() {
                return true;
            }
        }
    }
    cur.is_none()
}

fn palette_filtered(query: &str) -> Vec<(String,String,String)> {
    let q = query.trim().to_lowercase();
    palette_actions().into_iter().filter(|(name, desc, _)| {
        q.is_empty() || fuzzy_match(&q, &name.to_lowercase()) || fuzzy_match(&q, &desc.to_lowercase())
    }).map(|(a,b,c)|(a.to_string(),b.to_string(),c.to_string())).collect()
}

fn handle_key(state: &mut TuiState, code: KeyCode, modifiers: KeyModifiers) {
    // Command palette
    if state.palette_open {
        match code {
            KeyCode::Esc => { state.palette_open = false; state.palette_query.clear(); state.palette_selected = 0; return; }
            KeyCode::Up => { state.palette_selected = state.palette_selected.saturating_sub(1); return; }
            KeyCode::Down => {
                let n = palette_filtered(&state.palette_query).len();
                if n>0 { state.palette_selected = (state.palette_selected + 1).min(n-1); }
                return;
            }
            KeyCode::Backspace => { state.palette_query.pop(); state.palette_selected = 0; return; }
            KeyCode::Enter => {
                let items = palette_filtered(&state.palette_query);
                if let Some((_,_,cmd)) = items.get(state.palette_selected) {
                    let cmd = cmd.clone();
                    state.palette_open = false; state.palette_query.clear(); state.palette_selected = 0;
                    // execute
                    if cmd.starts_with('/') { state.execute_slash(&cmd); }
                    else { state.submit_prompt(cmd); }
                }
                return;
            }
            KeyCode::Char(c) => {
                if modifiers.contains(KeyModifiers::CONTROL) {
                    // allow ctrl combos below
                } else {
                    state.palette_query.push(c); state.palette_selected = 0; return;
                }
            }
            _ => {}
        }
    }
    // History reverse search (Ctrl+R)
    if state.history_search {
        match code {
            KeyCode::Esc => { state.history_search = false; state.history_search_query.clear(); state.history_search_selected = 0; return; }
            KeyCode::Enter => {
                let matches = state.history_search_matches();
                if let Some(entry) = matches.get(state.history_search_selected) {
                    state.set_input(entry.clone());
                }
                state.history_search = false;
                state.history_search_query.clear();
                state.history_search_selected = 0;
                return;
            }
            KeyCode::Up => {
                let n = state.history_search_matches().len();
                if n > 0 { state.history_search_selected = (state.history_search_selected + 1).min(n - 1); }
                return;
            }
            KeyCode::Down => {
                state.history_search_selected = state.history_search_selected.saturating_sub(1);
                return;
            }
            KeyCode::Backspace => { state.history_search_query.pop(); state.history_search_selected = 0; return; }
            KeyCode::Char(c) => {
                if modifiers.contains(KeyModifiers::CONTROL) {
                    // allow ctrl combos
                } else {
                    state.history_search_query.push(c); state.history_search_selected = 0; return;
                }
            }
            _ => {}
        }
    }

    // Global shortcuts
    if modifiers.contains(KeyModifiers::CONTROL) {
        match code {
            KeyCode::Char('k') | KeyCode::Char('K') | KeyCode::Char('p') | KeyCode::Char('P') => { state.palette_open = !state.palette_open; state.palette_query.clear(); state.palette_selected = 0; return; }
            KeyCode::Char('b') => { state.show_sidebar = !state.show_sidebar; return; }
            KeyCode::Char('l') => {
                state.panel = Panel::Chat;
                state.set_input(String::new());
                return;
            }
            KeyCode::Char('n') => { state.execute_slash("/new"); return; }
            KeyCode::Char('y') => { state.execute_slash("/copy"); return; }
            KeyCode::Char('z') => { state.undo_last_file_change(); return; }
            KeyCode::Char('r') => {
                state.history_search = !state.history_search;
                if state.history_search { state.history_search_query.clear(); state.history_search_selected = 0; state.push_message(Author::System, "Busca no histórico: digite para filtrar, Enter seleciona, Esc cancela."); }
                else { state.history_search_selected = 0; }
                return;
            }
            _ => {}
        }
    }
    // Ctrl+Shift shortcuts
    if modifiers.contains(KeyModifiers::CONTROL) && modifiers.contains(KeyModifiers::SHIFT) {
        match code {
            KeyCode::Char('t') => { state.reopen_cancelled_task(); return; }
            KeyCode::Char('z') => { state.undo_last_file_change(); return; }
            _ => {}
        }
    }
    if code == KeyCode::F(1) && !modifiers.contains(KeyModifiers::CONTROL) {
        // F1 handled below too, but keep help
    }

    let items = popup_items(state);
    match code {
        KeyCode::Esc => {
            if state.modal.is_some() {
                state.close_modal();
            } else if state.show_boot {
                state.show_boot = false;
            } else if !items.is_empty() {
                state.popup_dismissed = true;
            } else if state.steering_focus {
                state.steering_focus = false;
                if state.input.trim() == "/steer" {
                    state.set_input(String::new());
                }
            } else if state.active.is_some() {
                state.cancel_active();
            } else if !state.input.is_empty() {
                state.set_input(String::new());
            }
        }
        KeyCode::F(1) => state.panel = Panel::Chat,
        KeyCode::F(2) => state.panel = Panel::Providers,
        KeyCode::F(3) => state.panel = Panel::Models,
        KeyCode::F(4) => state.panel = Panel::Agents,
        KeyCode::F(5) => state.panel = Panel::Runs,
        KeyCode::F(6) => state.panel = Panel::System,
        KeyCode::F(7) => state.panel = Panel::Logs,
        KeyCode::F(9) => state.panel = Panel::Changes,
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
                // Ctrl+← pula palavra anterior no input.
                state.input_move_left_word();
            } else {
                state.input_move_left();
            }
        }
        KeyCode::Right => {
            if modifiers.contains(KeyModifiers::CONTROL) {
                // Ctrl+→ pula próxima palavra no input.
                state.input_move_right_word();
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
            if state.modal.is_some() {
                state.close_modal();
                return;
            }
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
    // Clique em tool no chat: expande/recolhe para ver detalhes em tempo real.
    for (rect, tool_idx) in &state.tool_hitboxes {
        if col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height {
            if let Some(a) = &mut state.active {
                if let Some(t) = a.tools.get_mut(*tool_idx) {
                    t.expanded = !t.expanded;
                }
            }
            return;
        }
    }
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
    if inside(state.jump_last_rect) {
        state.scroll_back = 0;
        state.follow = true;
        return;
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
    state.jump_last_rect = None;
    state.input_rect = None;
    state.tab_rects.clear();
    state.popup_indices.clear();
    if state.show_boot {
        draw_boot(f, state, size);
        return;
    }

    // Layout adaptativo (sidebar opcional + status bar).
    let show_side = state.show_sidebar && size.width >= 90 && !state.compact_mode;
    let (main_chunks, side) = if show_side && size.width >= 120 {
        let cols = Layout::default().direction(Direction::Horizontal)
            .constraints([Constraint::Min(60), Constraint::Length(38)]).split(size);
        (cols[0], Some(cols[1]))
    } else if show_side {
        let cols = Layout::default().direction(Direction::Horizontal)
            .constraints([Constraint::Min(40), Constraint::Length(30)]).split(size);
        (cols[0], Some(cols[1]))
    } else {
        (size, None)
    };

    let rows = Layout::default().direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(3), Constraint::Length(1)])
        .split(main_chunks);

    // Header com abas clic?veis + breadcrumbs.
    let mut header_line: Vec<Span> = vec![
        Span::styled(" AORYU ", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD)),
        Span::styled(format!("> {} ", state.panel.label()), Style::default().fg(theme::DIM)),
    ];
    let mut col = rows[0].x + 1 + 7 + (state.panel.label().chars().count() as u16 + 2);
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
            let (lines, total, tool_map) = chat_lines(state, inner_w.max(10));
            let inner_h = rows[1].height.saturating_sub(2) as usize;
            let scroll = if state.follow {
                total.saturating_sub(inner_h)
            } else {
                total.saturating_sub(inner_h).saturating_sub(state.scroll_back)
            };
            let chat_inner = Rect {
                x: rows[1].x + 1,
                y: rows[1].y + 1,
                width: rows[1].width.saturating_sub(2),
                height: rows[1].height.saturating_sub(2),
            };
            for (line_idx, tool_idx) in tool_map {
                if line_idx >= scroll && line_idx < scroll + inner_h {
                    let screen_y = chat_inner.y + (line_idx - scroll) as u16;
                    if screen_y < chat_inner.y + chat_inner.height {
                        state.tool_hitboxes.push((Rect { x: chat_inner.x, y: screen_y, width: chat_inner.width, height: 1 }, tool_idx));
                    }
                }
            }
            let title = if state.show_thinking { " Chat (Ctrl+O oculta pensamento) " } else { " Chat (clique tool p/ expandir • Ctrl+O pensamento) " };
            let body = Paragraph::new(lines)
                .block(Block::default().title(title).borders(Borders::ALL).border_style(Style::default().fg(theme::DEEP)))
                .wrap(Wrap { trim: false })
                .scroll((scroll as u16, 0));
            f.render_widget(body, rows[1]);
        }
        _ => {
            let lines = match state.panel {
                Panel::Providers => providers_lines(state),
                Panel::Models => models_lines(state),
                Panel::Agents => agents_lines(),
                Panel::Runs => runs_lines(),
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

    // Status bar inferior (Fase 1).
    let cwd = std::env::current_dir().ok().and_then(|p| p.file_name().map(|s| s.to_string_lossy().to_string())).unwrap_or_else(|| ".".into());
    let sess = state.current_session_id.as_deref().map(|id| &id[..8.min(id.len())]).unwrap_or("nova");
    let tools_info = if let Some(a) = &state.active {
        if a.tools.is_empty() { String::new() } else {
            let names: Vec<&str> = a.tools.iter().map(|t| t.tool.as_str()).collect();
            format!(" | tools:{}", names.join(","))
        }
    } else {
        String::new()
    };
    let status = format!(" {} | {} | sess:{} | {} | ctx:{} | {}{} | Ctrl+K palette  Ctrl+B sidebar  F1 help ",
        state.mode, state.model_label, sess, cwd, state.context_label(), if state.show_sidebar {"sidebar:on"} else {"sidebar:off"}, tools_info);
    let status_widget = Paragraph::new(Line::from(Span::styled(status, Style::default().fg(theme::ICE).bg(theme::INK))))
        .style(Style::default().bg(theme::INK));
    f.render_widget(status_widget, rows[3]);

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
    let input_title: String = if !state.mouse_capture {
        " SELEÇÃO DE TEXTO: arraste o mouse e copie · F8 volta ao modo clique ".to_string()
    } else if state.steering_focus {
        " Direcionar task (digite e Enter · Esc cancela) ".to_string()
    } else if !state.attachments.is_empty() {
        let names: Vec<String> = state.attachments.iter().map(|a| a.name.clone()).collect();
        format!(
            " Prompt · {} anexo(s): {} · Enter envia · /attach clear remove ",
            state.attachments.len(),
            names.join(", ")
        )
    } else {
        " Prompt (Enter envia · Ctrl+V cola · @arquivo anexa · / comandos · Tab completa · ←→ cursor · ↑↓ histórico · F8 seleciona) ".to_string()
    };
    let inner = Block::default()
        .title(input_title.clone())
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
    let show_nl = unicode_supported();
    for i in state.input_scroll..view_end {
        // Quebra de linha colada aparece como ↵ para o prompt continuar em uma linha.
        let shown = match chars[i] {
            '\n' => {
                if show_nl { '↵' } else { ' ' }
            }
            c => c,
        };
        if i == cursor {
            spans.push(Span::styled(
                shown.to_string(),
                Style::default().fg(theme::INK).bg(theme::CYAN).add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(shown.to_string(), Style::default().fg(theme::ICE)));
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

    draw_palette(f, state);
    draw_notifications(f, state);
    draw_modal(f, state);
}

fn notify_style(level: NotifyLevel) -> (ratatui::style::Color, &'static str) {
    match level {
        NotifyLevel::Info => (theme::CYAN, "INFO"),
        NotifyLevel::Success => (ratatui::style::Color::Green, "OK"),
        NotifyLevel::Warn => (ratatui::style::Color::Yellow, "AVISO"),
        NotifyLevel::Error => (ratatui::style::Color::Red, "ERRO"),
    }
}


fn draw_palette(f: &mut Frame, state: &TuiState) {
    if !state.palette_open { return; }
    let area = f.area();
    let w = area.width.saturating_sub(10).min(80);
    let h = area.height.saturating_sub(6).min(18);
    let x = area.x + (area.width.saturating_sub(w))/2;
    let y = area.y + 2;
    let rect = Rect { x, y, width: w, height: h };
    f.render_widget(Clear, rect);
    let items = palette_filtered(&state.palette_query);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(format!("> {}", state.palette_query), Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))));
    lines.push(Line::from(Span::styled("?".repeat(w.saturating_sub(2) as usize), Style::default().fg(theme::DEEP))));
    let max = (h as usize).saturating_sub(4);
    for (i,(name,desc,_cmd)) in items.iter().take(max).enumerate() {
        let style = if i == state.palette_selected { Style::default().fg(theme::INK).bg(theme::CYAN).add_modifier(Modifier::BOLD) } else { Style::default().fg(theme::ICE) };
        lines.push(Line::from(Span::styled(format!(" {:<24} {}", name, desc), style)));
    }
    if items.is_empty() { lines.push(Line::from(Span::styled("  (sem resultados)", Style::default().fg(theme::DIM)))); }
    let block = Block::default().title(" Command Palette (Ctrl+K / Esc) ").borders(Borders::ALL)
        .border_style(Style::default().fg(theme::ELECTRIC)).style(Style::default().bg(theme::INK));
    f.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), rect);
}
fn draw_notifications(f: &mut Frame, state: &mut TuiState) {
    state.prune_notifications();
    if state.notifications.is_empty() { return; }
    let width = 52u16.min(f.area().width.saturating_sub(2));
    let mut y: u16 = 1;
    // render newest last, top stack
    let items: Vec<Notification> = state.notifications.iter().cloned().collect();
    for n in items.iter().rev().take(4) {
        let (color, label) = notify_style(n.level);
        let msg = format!("[{}] {}", label, n.text);
        let lines = (msg.chars().count() as u16 / width.saturating_sub(4).max(1)) + 1;
        let h = (lines + 2).clamp(3, 6);
        if y + h >= f.area().height.saturating_sub(2) { break; }
        let area = Rect { x: f.area().width.saturating_sub(width + 1), y, width, height: h };
        f.render_widget(Clear, area);
        let p = Paragraph::new(msg)
            .wrap(Wrap { trim: true })
            .block(Block::default().borders(Borders::ALL).border_style(Style::default().fg(color)).style(Style::default().bg(theme::INK)));
        f.render_widget(p, area);
        y += h;
    }
}

fn draw_modal(f: &mut Frame, state: &TuiState) {
    let Some(modal) = &state.modal else { return; };
    let (color, label) = notify_style(modal.kind);
    let area = f.area();
    let w = area.width.saturating_sub(10).min(80).max(30);
    let h = 10u16.min(area.height.saturating_sub(4)).max(7);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    let rect = Rect { x, y, width: w, height: h };
    f.render_widget(Clear, rect);
    let body = format!("{}\n\n[Enter/Esc] fechar", modal.body);
    let p = Paragraph::new(body)
        .wrap(Wrap { trim: true })
        .block(Block::default()
            .title(format!(" {} — {} ", label, modal.title))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(color).add_modifier(Modifier::BOLD))
            .style(Style::default().bg(theme::INK).fg(theme::ICE)));
    f.render_widget(p, rect);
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
    if !state.show_thinking {
        lines.push(Line::from(Span::styled(
            " (oculto) Ctrl+O mostra",
            Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
        )));
        if let Some(a) = &state.active {
            if !a.thinking.trim().is_empty() {
                let n = a.thinking.chars().count();
                lines.push(Line::from(Span::styled(
                    format!(" {n} chars recebidos"),
                    Style::default().fg(theme::DIM),
                )));
            }
        }
    } else {
        match &state.active {
            Some(a) if !a.thinking.trim().is_empty() => {
                let chars: Vec<char> = a.thinking.chars().collect();
                let max_chars = 600usize;
                let start = chars.len().saturating_sub(max_chars);
                let tail: String = chars[start..].iter().collect();
                for l in tail.lines().rev().take(8).collect::<Vec<_>>().into_iter().rev() {
                    lines.push(Line::from(Span::styled(
                        sanitize_line(l, 44),
                        Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
                    )));
                }
            }
            Some(_) => {
                lines.push(Line::from(Span::styled(
                    " aguardando racioc?nio...",
                    Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
                )));
            }
            None => {
                lines.push(Line::from(Span::styled(" ?", Style::default().fg(theme::DIM))));
            }
        }
    }
    let title = if state.show_thinking { " Pensamento (Ctrl+O oculta) " } else { " Pensamento " };
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(if state.show_thinking { theme::CYAN } else { theme::DEEP })),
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

/// Renderiza um bloco de Markdown simples em uma linha (ou mais spans).
fn render_markdown_block(line: &str) -> Vec<Span<'static>> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return vec![Span::styled(String::new(), Style::default())];
    }
    // Titulos
    if let Some(rest) = trimmed.strip_prefix("### ") {
        let mut s = parse_inline(rest);
        for sp in &mut s { sp.style = sp.style.fg(theme::CYAN).add_modifier(Modifier::BOLD); }
        return s;
    }
    if let Some(rest) = trimmed.strip_prefix("## ") {
        let mut s = parse_inline(rest);
        for sp in &mut s { sp.style = sp.style.fg(theme::ELECTRIC).add_modifier(Modifier::BOLD); }
        return s;
    }
    if let Some(rest) = trimmed.strip_prefix("# ") {
        let mut s = parse_inline(rest);
        for sp in &mut s { sp.style = sp.style.fg(theme::CYAN).add_modifier(Modifier::BOLD | Modifier::UNDERLINED); }
        return s;
    }
    // Regua horizontal
    if trimmed == "---" || trimmed == "***" || trimmed == "___" {
        return vec![Span::styled("─".repeat(24), Style::default().fg(theme::DIM))];
    }
    // Citacao
    if let Some(rest) = trimmed.strip_prefix("> ") {
        let mut out = vec![Span::styled("│ ".to_string(), Style::default().fg(theme::VIOLET))];
        out.extend(parse_inline(rest));
        for sp in out.iter_mut().skip(1) { sp.style = sp.style.add_modifier(Modifier::ITALIC).fg(theme::DIM); }
        return out;
    }
    // Lista com marcador
    if let Some(rest) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")).or_else(|| trimmed.strip_prefix("+ ")) {
        let mut out = vec![Span::styled("• ".to_string(), Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))];
        out.extend(parse_inline(rest));
        return out;
    }
    // Lista numerada (1. texto)
    if let Some(dot) = trimmed.find(". ") {
        let (num, rest) = trimmed.split_at(dot);
        if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
            let rest = rest.trim_start_matches(". ");
            let mut out = vec![Span::styled(format!("{num}. "), Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))];
            out.extend(parse_inline(rest));
            return out;
        }
    }
    parse_inline(line)
}

/// Parser inline de Markdown: negrito, italico, codigo inline e links.
fn parse_inline(text: &str) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let mut i = 0usize;
    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(buf.clone(), Style::default().fg(theme::ICE)));
            buf.clear();
        }
    };
    while i < chars.len() {
        // codigo inline `...`
        if chars[i] == '`' {
            if let Some(rel) = chars[i + 1..].iter().position(|&c| c == '`') {
                let j = i + 1 + rel;
                flush(&mut buf, &mut spans);
                let code: String = chars[i + 1..j].iter().collect();
                spans.push(Span::styled(code, Style::default().fg(theme::CYAN).bg(theme::INK)));
                i = j + 1;
                continue;
            }
        }
        // negrito **...**
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(j) = find_subseq(&chars, i + 2, "**") {
                flush(&mut buf, &mut spans);
                let inner: String = chars[i + 2..j].iter().collect();
                spans.push(Span::styled(inner, Style::default().fg(theme::ICE).add_modifier(Modifier::BOLD)));
                i = j + 2;
                continue;
            }
        }
        // italico *...*
        if chars[i] == '*' {
            if let Some(rel) = chars[i + 1..].iter().position(|&c| c == '*') {
                let j = i + 1 + rel;
                if j > i + 1 {
                    flush(&mut buf, &mut spans);
                    let inner: String = chars[i + 1..j].iter().collect();
                    spans.push(Span::styled(inner, Style::default().fg(theme::ICE).add_modifier(Modifier::ITALIC)));
                    i = j + 1;
                    continue;
                }
            }
        }
        // link [texto](url)
        if chars[i] == '[' {
            // procura ](
            if let Some(close_bracket) = chars[i + 1..].iter().position(|&c| c == ']') {
                let cb = i + 1 + close_bracket;
                if cb + 1 < chars.len() && chars[cb + 1] == '(' {
                    if let Some(close_paren) = chars[cb + 2..].iter().position(|&c| c == ')') {
                        let cp = cb + 2 + close_paren;
                        flush(&mut buf, &mut spans);
                        let label: String = chars[i + 1..cb].iter().collect();
                        let url: String = chars[cb + 2..cp].iter().collect();
                        spans.push(Span::styled(label, Style::default().fg(theme::CYAN).add_modifier(Modifier::UNDERLINED)));
                        spans.push(Span::styled(format!(" ({url})"), Style::default().fg(theme::DIM)));
                        i = cp + 1;
                        continue;
                    }
                }
            }
        }
        buf.push(chars[i]);
        i += 1;
    }
    flush(&mut buf, &mut spans);
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), Style::default()));
    }
    spans
}

fn find_subseq(chars: &[char], start: usize, needle: &str) -> Option<usize> {
    let n: Vec<char> = needle.chars().collect();
    if n.is_empty() { return Some(start); }
    let mut i = start;
    while i + n.len() <= chars.len() {
        if chars[i..i + n.len()] == n[..] {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Syntax highlighting simples por linguagem para blocos de codigo.
fn highlight_code(line: &str, lang: &str) -> Vec<Span<'static>> {
    let l = lang.to_lowercase();
    // comentario de linha inteira
    if let Some(idx) = comment_start(line, &l) {
        if idx == 0 || line[..idx].trim().is_empty() {
            // linha so comentario
            let (code_part, comment_part) = line.split_at(idx);
            let mut out = highlight_code(code_part, &l);
            out.push(Span::styled(comment_part.to_string(), Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC)));
            // evita duplicar se code_part vazio
            return out;
        }
    }
    // divide em parte de codigo e comentario (se houver)
    let (code_part, comment_part) = if let Some(idx) = comment_start(line, &l) {
        if idx > 0 { (&line[..idx], Some(&line[idx..])) } else { (line, None) }
    } else { (line, None) };

    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = code_part.chars().collect();
    let mut i = 0usize;
    let flush_buf = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(buf.clone(), Style::default().fg(theme::ICE)));
            buf.clear();
        }
    };
    while i < chars.len() {
        let c = chars[i];
        // string
        if c == '"' || c == '\'' {
            flush_buf(&mut buf, &mut spans);
            let quote = c;
            let mut s = String::new();
            s.push(quote);
            i += 1;
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    s.push(chars[i]);
                    s.push(chars[i + 1]);
                    i += 2;
                    continue;
                }
                s.push(chars[i]);
                i += 1;
            }
            if i < chars.len() {
                s.push(chars[i]);
                i += 1;
            }
            spans.push(Span::styled(s, Style::default().fg(theme::EMERALD)));
            continue;
        }
        // numero
        if c.is_ascii_digit() && (i == 0 || !(chars[i.saturating_sub(1)].is_alphanumeric() || chars[i.saturating_sub(1)] == '_')) {
            flush_buf(&mut buf, &mut spans);
            let mut s = String::new();
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_') {
                s.push(chars[i]);
                i += 1;
            }
            spans.push(Span::styled(s, Style::default().fg(theme::AMBER)));
            continue;
        }
        // identificador / keyword
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            flush_buf(&mut buf, &mut spans);
            let style = if is_keyword(&word, &l) {
                Style::default().fg(theme::VIOLET).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme::ICE)
            };
            spans.push(Span::styled(word, style));
            continue;
        }
        buf.push(c);
        i += 1;
    }
    flush_buf(&mut buf, &mut spans);
    if let Some(c) = comment_part {
        spans.push(Span::styled(c.to_string(), Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC)));
    }
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), Style::default()));
    }
    spans
}

fn comment_start(line: &str, lang: &str) -> Option<usize> {
    let markers: &[&str] = if lang.contains("py") || lang == "sh" || lang == "bash" || lang == "yaml" || lang == "yml" || lang == "toml" || lang == "rb" {
        &["#"]
    } else if lang == "sql" || lang == "lua" {
        &["--"]
    } else {
        &["//"]
    };
    markers.iter().filter_map(|m| line.find(m)).min()
}

fn is_keyword(word: &str, lang: &str) -> bool {
    let rust_kw = ["fn","let","mut","pub","struct","enum","impl","trait","use","mod","crate","self","super","if","else","match","for","while","loop","return","async","await","true","false","Some","None","Ok","Err","where","in","as","const","static","type","unsafe","extern","dyn","move","ref","break","continue"];
    let py_kw = ["def","class","if","elif","else","for","while","return","import","from","as","try","except","finally","with","yield","lambda","None","True","False","and","or","not","in","is","pass","break","continue","async","await"];
    let js_kw = ["function","const","let","var","if","else","for","while","return","class","new","this","true","false","null","undefined","import","export","from","async","await","try","catch","finally","throw","switch","case","break","default","typeof","instanceof"];
    let go_kw = ["func","package","import","var","const","type","struct","interface","if","else","for","range","return","go","defer","chan","select","case","default","true","false","nil"];
    let c_kw = ["int","void","char","float","double","bool","if","else","for","while","return","class","struct","public","private","protected","namespace","using","include","new","delete","true","false","nullptr","auto","const","static","template","typename"];
    let set: &[&str] = if lang.contains("rust") || lang == "rs" { &rust_kw }
        else if lang.contains("py") { &py_kw }
        else if lang.contains("js") || lang.contains("ts") || lang.contains("jsx") || lang.contains("tsx") { &js_kw }
        else if lang == "go" { &go_kw }
        else if lang.contains("c") || lang.contains("cpp") || lang.contains("h") { &c_kw }
        else { &[] };
    set.contains(&word)
}

/// Linhas do chat + total estimado de linhas visuais (para rolagem).
/// Metadado de hitbox de tool no chat: (indice de linha visual, indice da tool).
type ToolLineMap = Vec<(usize, usize)>;

/// Linhas do chat + total estimado de linhas visuais + mapa de ferramentas clic?veis.
fn chat_lines(state: &TuiState, width: usize) -> (Vec<Line<'static>>, usize, ToolLineMap) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut total = 0usize;
    let mut tool_map: ToolLineMap = Vec::new();
    for m in &state.messages {
        let (label, color) = match m.author {
            Author::User => ("Voc?", theme::CYAN),
            Author::Agent => ("AORYU", theme::ELECTRIC),
            Author::System => ("Sistema", theme::DIM),
            Author::Alert => ("Alerta", theme::VIOLET),
        };
        lines.push(Line::from(vec![
            Span::styled(format!("[{label}]"), Style::default().fg(color).add_modifier(Modifier::BOLD)),
            Span::styled(" ?".to_string(), Style::default().fg(theme::DEEP)),
        ]));
        total += 1;
        let mut in_code = false;
        let mut code_lang = String::new();
        for raw in m.text.lines() {
            let line = raw.trim_end_matches('\r');
            if line.trim_start().starts_with("```") {
                in_code = !in_code;
                let lang = line.trim_start().trim_start_matches("```").trim().to_string();
                if in_code { code_lang = lang.clone(); }
                let txt = if in_code {
                    if lang.is_empty() { "▸ code".to_string() } else { format!("▸ {lang}") }
                } else {
                    "◂".to_string()
                };
                lines.push(Line::from(Span::styled(txt, Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))));
                total += 1;
                continue;
            }
            if in_code {
                let mut spans = highlight_code(line, &code_lang);
                let mut prefixed: Vec<Span<'static>> = Vec::with_capacity(spans.len() + 1);
                prefixed.push(Span::styled("  ".to_string(), Style::default()));
                prefixed.append(&mut spans);
                lines.push(Line::from(prefixed));
                total += 1;
            } else {
                let spans = render_markdown_block(line);
                lines.push(Line::from(spans));
                total += 1;
            }
        }
        if m.text.is_empty() { total += push_wrapped_lines(&mut lines, "", Style::default().fg(theme::ICE), width); }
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
            if state.show_thinking {
                let tail: String = a.thinking.chars().rev().take(800).collect::<Vec<_>>().into_iter().rev().collect();
                total += push_wrapped_lines(
                    &mut lines,
                    &format!("pensando: {tail}"),
                    Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
                    width,
                );
            } else {
                lines.push(Line::from(Span::styled(
                    format!("  ?? pensando... ({} chars) ? Ctrl+O para ver", a.thinking.chars().count()),
                    Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC),
                )));
                total += 1;
            }
        }
        for (idx, t) in a.tools.iter().enumerate() {
            let (mark, color) = match t.status {
                ToolStatus::Running => ("?", theme::CYAN),
                ToolStatus::Ok => ("?", theme::ELECTRIC),
                ToolStatus::Err => ("?", theme::VIOLET),
            };
            let arrow = if t.expanded { "▾" } else { "▸" };
            let extra = if t.status == ToolStatus::Running {
                " (rodando...)".to_string()
            } else if t.summary.is_empty() {
                format!(" ({} ms)", t.duration_ms)
            } else {
                format!(" ({} ms) ? {}", t.duration_ms, t.summary)
            };
            let hovered = state.hover_tool == Some(idx);
            let mut style = Style::default().fg(color);
            if hovered {
                style = style.add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
            }
            let line = format!("  {arrow} {mark} {} {}{extra}", t.tool, t.detail);
            // registra hitbox na linha visual atual
            tool_map.push((total, idx));
            lines.push(Line::from(Span::styled(sanitize_line(&line, width.saturating_sub(2).max(20)), style)));
            total += 1;

            if t.expanded {
                // detalhes expandidos
                let meta = format!("     status: {:?} | duracao: {} ms | tool: {}", t.status, t.duration_ms, t.tool);
                lines.push(Line::from(Span::styled(meta, Style::default().fg(theme::DIM))));
                total += 1;
                if !t.detail.is_empty() {
                    lines.push(Line::from(Span::styled(format!("     args: {}", sanitize_line(&t.detail, width.saturating_sub(10).max(20))), Style::default().fg(theme::DIM))));
                    total += 1;
                }
                if !t.summary.is_empty() {
                    lines.push(Line::from(Span::styled(format!("     resumo: {}", sanitize_line(&t.summary, width.saturating_sub(12).max(20))), Style::default().fg(theme::ICE))));
                    total += 1;
                }
                // Mostra diff do arquivo (quando houver) para ferramentas de edicao.
                if matches!(t.tool.as_str(), "write_file" | "apply_patch" | "undo_file") {
                    if let Some(fd) = extract_file_diff(&state.diff_text, &t.detail) {
                        lines.push(Line::from(Span::styled("     diff:", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))));
                        total += 1;
                        let mut shown = 0usize;
                        for dl in fd.lines().take(60) {
                            lines.push(Line::from(vec![Span::styled("     ".to_string(), Style::default()), diff_style_line(dl)]));
                            total += 1;
                            shown += 1;
                        }
                        let rem = fd.lines().count().saturating_sub(shown);
                        if rem > 0 {
                            lines.push(Line::from(Span::styled(format!("     … +{rem} linhas"), Style::default().fg(theme::DIM))));
                            total += 1;
                        }
                    }
                }
                if !t.output.trim().is_empty() {
                    lines.push(Line::from(Span::styled("     saida:", Style::default().fg(theme::DIM))));
                    total += 1;
                    let max_lines = 40usize;
                    let out_lines: Vec<&str> = t.output.lines().take(max_lines).collect();
                    for ol in &out_lines {
                        let dl = diff_style_line(ol);
                        lines.push(Line::from(vec![Span::styled("     ".to_string(), Style::default()), dl]));
                        total += 1;
                    }
                    let remaining = t.output.lines().count().saturating_sub(out_lines.len());
                    if remaining > 0 {
                        lines.push(Line::from(Span::styled(format!("     … +{remaining} linhas (saida truncada)"), Style::default().fg(theme::DIM))));
                        total += 1;
                    }
                } else if t.status == ToolStatus::Running {
                    lines.push(Line::from(Span::styled("     (executando... aguardando saida)", Style::default().fg(theme::DIM).add_modifier(Modifier::ITALIC))));
                    total += 1;
                }
            }
        }
        if !a.streaming.is_empty() {
            lines.push(Line::from(""));
            total += 1;
            total += push_wrapped_lines(&mut lines, &a.streaming, Style::default().fg(theme::WHITE), width);
        }
    }
    (lines, total, tool_map)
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
    let mut out = vec![
        Line::from(Span::styled("MODEL CATALOG / RUNTIME", Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))),
        Line::from(""),
        Line::from(format!("Ativo: {}", state.model_label)),
        Line::from(format!("Padr?o config: {} / {}", state.config.models.default_provider, state.config.models.default_model)),
        Line::from(format!("Contexto: {}", state.context_label())),
        Line::from(""),
        Line::from(Span::styled("Modelos locais (~/.config/aoryu/models):", Style::default().fg(theme::ICE).add_modifier(Modifier::BOLD))),
    ];
    let models_dir = aoryu_core::config_dir().join("models");
    if let Ok(rd) = std::fs::read_dir(&models_dir) {
        let mut files: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        files.sort();
        let mut n = 0;
        for p in files {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
            let size = p.metadata().map(|m| m.len()).unwrap_or(0);
            let gb = (size as f64) / (1024.0*1024.0*1024.0);
            let mark = if state.model_label.contains(&name) || state.config.models.default_model.contains(&name) { "*" } else { " " };
            out.push(Line::from(format!(" {mark} {name}  ({gb:.2} GB)")));
            n += 1;
            if n >= 40 { out.push(Line::from("   ... (limite 40)".to_string())); break; }
        }
        if n == 0 { out.push(Line::from("  (nenhum arquivo encontrado)".to_string())); }
    } else {
        out.push(Line::from(format!("  (pasta n?o encontrada: {})", models_dir.display())));
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled("Comandos:", Style::default().fg(theme::ICE).add_modifier(Modifier::BOLD))));
    out.push(Line::from("  /models                 listar"));
    out.push(Line::from("  /use <provider/model>   selecionar modelo"));
    out.push(Line::from("  /load <arquivo.gguf>    carregar GGUF local (aoryu)"));
    out.push(Line::from("  /load <arquivo.gguf> --threads 9 --ctx-size 8192 --gpu-layers 32"));
    out.push(Line::from("  aoryu models status     status do runtime"));
    out.push(Line::from("  aoryu models stop-all   parar runtimes"));
    out
}

fn runs_lines() -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::from(Span::styled("AGENT RUNS / CONTROL CENTER", Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))));
    out.push(Line::from(Span::styled("Inst?ncias reais de agentes (run + sess?o + estado).", Style::default().fg(theme::DIM))));
    out.push(Line::from(""));
    match aoryu_core::agent_runs::list(30) {
        Ok(runs) if runs.is_empty() => {
            out.push(Line::from(Span::styled("Nenhum run ainda. Use: aoryu agent team \"...\" --agents developer,tester", Style::default().fg(theme::DIM))));
        }
        Ok(runs) => {
            for r in runs {
                let (icon, color) = match r.status.as_str() {
                    "running" | "waiting_tool" => ("?", theme::CYAN),
                    "completed" => ("?", theme::ELECTRIC),
                    "failed" => ("?", theme::VIOLET),
                    "cancelled" => ("?", theme::DIM),
                    _ => ("?", theme::ICE),
                };
                let sid = r.session_id.clone().unwrap_or_else(|| "-".into());
                let short: String = r.task.chars().take(70).collect::<String>().replace('\n', " ");
                out.push(Line::from(vec![
                    Span::styled(format!(" {icon} "), Style::default().fg(color).add_modifier(Modifier::BOLD)),
                    Span::styled(format!("{} ", r.status.as_str()), Style::default().fg(color)),
                    Span::styled(format!("{} ", r.agent_id), Style::default().fg(theme::ICE).add_modifier(Modifier::BOLD)),
                    Span::styled(format!("run={} ", &r.run_id[..8.min(r.run_id.len())]), Style::default().fg(theme::DIM)),
                    Span::styled(format!("sess={}", &sid[..8.min(sid.len())]), Style::default().fg(theme::DIM)),
                ]));
                out.push(Line::from(Span::styled(format!("    {short}"), Style::default().fg(theme::ICE))));
                if let Ok(ev) = aoryu_core::agent_runs::read_events(&r.run_id, 1) {
                    if let Some(last) = ev.last() {
                        out.push(Line::from(Span::styled(format!("    ? {} {}", last.kind, last.message), Style::default().fg(theme::DIM))));
                    }
                }
            }
        }
        Err(e) => out.push(Line::from(Span::styled(format!("Erro ao ler runs: {e}"), Style::default().fg(theme::VIOLET)))),
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled("CLI: aoryu agent runs | aoryu agent run-info <id> | aoryu agent cancel-run <id>", Style::default().fg(theme::DIM))));
    out
}

fn agents_lines() -> Vec<Line<'static>> {
    let mut out = vec![
        Line::from(Span::styled("AGENT CONTROL CENTER", Style::default().fg(theme::CYAN).add_modifier(Modifier::BOLD))),
        Line::from(""),
    ];
    // Personas/skills
    let skills = aoryu_core::skills::list_skills();
    out.push(Line::from(Span::styled(format!("Personas/skills: {}", skills.len()), Style::default().fg(theme::ICE))));
    for s in skills.iter().take(20) {
        out.push(Line::from(format!(" - {} [{}] {}", s.name, s.source, s.summary)));
    }
    if skills.is_empty() { out.push(Line::from(" - (nenhuma encontrada)")); }
    out.push(Line::from(""));
    // Agent config files
    let agents_dir = aoryu_core::config_dir().join("agents");
    out.push(Line::from(Span::styled(format!("Agents dir: {}", agents_dir.display()), Style::default().fg(theme::ICE))));
    if let Ok(rd) = std::fs::read_dir(&agents_dir) {
        let mut n=0;
        for e in rd.flatten() {
            let p=e.path(); if p.is_file() {
                out.push(Line::from(format!(" - {}", p.file_name().and_then(|s| s.to_str()).unwrap_or("?"))));
                n+=1; if n>=20 { out.push(Line::from(" - ...".to_string())); break; }
            }
        }
        if n==0 { out.push(Line::from(" - (vazio)".to_string())); }
    } else {
        out.push(Line::from(" - (pasta n?o encontrada)".to_string()));
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled("Comandos:", Style::default().fg(theme::ICE).add_modifier(Modifier::BOLD))));
    out.push(Line::from("  aoryu agent list"));
    out.push(Line::from("  aoryu agent run developer \"tarefa\""));
    out.push(Line::from("  aoryu agent team \"tarefa\" --agents architect,developer,tester"));
    out.push(Line::from("  aoryu agent runs / aoryu monitor"));
    out.push(Line::from("  /runs  (painel de runs)"));
    out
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
        out.push(Line::from(Span::styled("git diff (unificado):", Style::default().fg(theme::ELECTRIC).add_modifier(Modifier::BOLD))));
        let mut shown = 0usize;
        for l in state.diff_text.lines().take(2000) {
            out.push(Line::from(diff_style_line(&sanitize_line(l, 220))));
            shown += 1;
        }
        let remaining = state.diff_text.lines().count().saturating_sub(shown);
        if remaining > 0 {
            out.push(Line::from(Span::styled(format!("? +{remaining} linhas"), Style::default().fg(theme::DIM))));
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

    #[test]
    fn paste_inserts_whole_text_with_newlines() {
        let mut s = state();
        s.set_input("inicio ".into());
        s.input_insert_str("linha 1\r\nlinha 2\nlinha 3\t");
        assert_eq!(s.input, "inicio linha 1\nlinha 2\nlinha 3 ");
        assert_eq!(s.input_cursor, s.input.chars().count());
    }

    fn temp_text_file(name: &str, content: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("aoryu-tui-test-{}-{}", std::process::id(), name));
        std::fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn paste_file_path_attaches_instead_of_inserting() {
        let path = temp_text_file("pasta.txt", "conteudo colado");
        let mut s = state();
        assert!(s.handle_paste(&path.to_string_lossy()));
        assert_eq!(s.attachments.len(), 1);
        assert_eq!(s.attachments[0].content, "conteudo colado");
        assert!(s.input.is_empty());
        // Texto comum continua sendo colado no prompt.
        assert!(!s.handle_paste("texto comum"));
        assert_eq!(s.input, "texto comum");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn at_mention_attaches_file_and_question_is_sent() {
        let path = temp_text_file("mention.txt", "linha A\nlinha B");
        let mut s = state();
        let (tx, rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.submit_prompt(format!("resuma @{} por favor", path.display()));
        assert!(s.attachments.is_empty(), "anexos sao consumidos no envio");
        match rx.try_recv().unwrap() {
            UiCommand::Submit(req) => {
                assert!(req.prompt.contains("resuma"));
                assert!(req.prompt.contains("linha A\nlinha B"));
                assert!(req.prompt.contains("ARQUIVOS ANEXADOS"));
            }
            other => panic!("esperado Submit, veio {other:?}"),
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn burst_with_newline_is_pasted_not_submitted() {
        let key = |code: KeyCode| Event::Key(crossterm::event::KeyEvent::new(code, KeyModifiers::NONE));
        let mut batch = vec![key(KeyCode::Char('a')), key(KeyCode::Enter), key(KeyCode::Char('b'))];
        assert_eq!(burst_paste_text(&batch).as_deref(), Some("a\nb"));
        // Uma linha unica seguida de Enter nao e colagem: deve submeter.
        batch = vec![key(KeyCode::Char('o')), key(KeyCode::Char('i')), key(KeyCode::Enter)];
        assert!(burst_paste_text(&batch).is_none());
    }
}
