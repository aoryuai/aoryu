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

/// Cor final de um span: constante legada resolvida no tema ativo
/// (`resolve`) e desligada para `Reset` quando `NO_COLOR` está ativo.
fn th(state: &TuiState, color: ratatui::style::Color) -> ratatui::style::Color {
    state.theme.themed(color, state.no_color)
}

use anyhow::Result;
use aoryu_core::{sysinfo, AoryuConfig};
use commands::{complete_command, filter_commands, split_command, SLASH_COMMANDS};
use crossterm::{
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEventKind,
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
    Steer {
        task_id: u64,
        text: String,
    },
    Cancel {
        task_id: u64,
    },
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
    /// Resposta à caixa de permissão inline (`ApprovalRequested`).
    ApprovalDecision {
        id: u64,
        decision: ApprovalDecision,
    },
    /// Executa um comando de shell pedido pelo usuário (`!cmd` / `/shell`):
    /// o worker roda com timeout e devolve a saída como evento `ShellOutput`.
    /// Nunca roda sem o usuário digitar explicitamente.
    Shell {
        command: String,
    },
    /// Abre o `$EDITOR` (ou fallback) sobre um arquivo temporário com o
    /// texto do composer; o resultado volta como `EditorResult`.
    EditInEditor {
        text: String,
    },
    /// Troca para a sessão persistente indicada (carrega o histórico).
    SwitchSession {
        id: String,
    },
    /// Define o tema visual da TUI (persistido em `UiCommand::SetTheme`).
    SetTheme {
        name: String,
    },
    /// Roda um time de agentes em paralelo sobre o objetivo (time/swarm).
    RunTeam {
        team_id: u64,
        prompt: String,
        /// Perfis pedidos; vazio = time padrão (architect, developer, tester).
        agents: Vec<String>,
        mode: String,
    },
    /// Roda um único perfil como subagente (`/agent <perfil> <tarefa>`).
    RunAgent {
        team_id: u64,
        agent_id: String,
        prompt: String,
        mode: String,
    },
    /// Cancela um agente do time pelo run_id (ou prefixo dele).
    CancelAgent {
        run_id: String,
    },
    /// Cancela todo o time em execução.
    CancelTeam {
        team_id: u64,
    },
    /// Lista as ferramentas de um servidor MCP (stdio) no worker.
    McpListTools {
        server: String,
        command: String,
    },
    /// Persiste a última sessão usada (retomada automática ao abrir).
    PersistLastSession {
        id: Option<String>,
    },
    Shutdown,
}

/// Decisão do usuário na caixa de permissão inline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    /// Permitir esta execução.
    Once,
    /// Permitir e lembrar para esta ferramenta nesta sessão.
    Always,
    /// Negar a execução.
    Deny,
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
pub enum NotifyLevel {
    Info,
    Success,
    Warn,
    Error,
}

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
    TaskStarted {
        task_id: u64,
    },
    Stage {
        task_id: u64,
        stage: String,
    },
    Thinking {
        task_id: u64,
        text: String,
    },
    Text {
        task_id: u64,
        text: String,
    },
    ToolStart {
        task_id: u64,
        tool: String,
        detail: String,
    },
    ToolEnd {
        task_id: u64,
        tool: String,
        ok: bool,
        duration_ms: u64,
        summary: String,
        output: String,
    },
    FileChanged {
        task_id: u64,
        path: String,
        kind: FileChangeKind,
    },
    Changes {
        task_id: u64,
        git_status: Vec<String>,
        diff_stat: String,
        diff: String,
    },
    Usage {
        task_id: u64,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
        context_window: Option<u64>,
    },
    Steered {
        task_id: u64,
        accepted: bool,
    },
    /// Pedido de permissão: a TUI mostra a caixa inline e responde com
    /// `UiCommand::ApprovalDecision`. `preview` traz diff/comando legível.
    ApprovalRequested {
        id: u64,
        task_id: u64,
        tool: String,
        description: String,
        preview: String,
    },
    /// Saída de um comando `!shell` executado pelo worker.
    ShellOutput {
        command: String,
        output: String,
        ok: bool,
        duration_ms: u64,
    },
    /// Texto editado no editor externo, pronto para virar o composer.
    EditorResult {
        text: String,
    },
    /// Sessão persistente trocada (histórico carregado na TUI).
    SessionSwitched {
        id: String,
        title: String,
        messages: Vec<(String, String)>,
    },
    /// Snapshot de um agente do time (upsert por run_id na TUI).
    AgentUpdate {
        run: AgentRunView,
    },
    /// Fim de um time de agentes (contadores + resumo para o chat).
    TeamDone {
        team_id: u64,
        ok_count: usize,
        fail_count: usize,
        summary: String,
    },
    /// Resultado de `tools/list` de um servidor MCP.
    McpTools {
        server: String,
        tools: Vec<McpToolView>,
        error: Option<String>,
    },
    TaskDone {
        task_id: u64,
        ok: bool,
        text: String,
        error: Option<String>,
        steps: u32,
    },
}

/// Visão de um agente em execução/concluído para a TUI (espelho de
/// `aoryu_core::agent_runs::AgentRun` + etapa/ferramenta atuais).
#[derive(Debug, Clone)]
pub struct AgentRunView {
    pub run_id: String,
    pub team_id: u64,
    pub agent_id: String,
    pub agent_name: String,
    pub role: String,
    /// created|queued|running|waiting_tool|completed|failed|cancelled
    pub status: String,
    pub task: String,
    pub model: String,
    /// Etapa atual legível ("Pensando", "Executando ferramenta"...).
    pub stage: String,
    /// Ferramenta atual, quando houver.
    pub current_tool: String,
    pub steps: u32,
    pub tool_calls: Vec<String>,
    pub summary: String,
    pub error: Option<String>,
    pub started_at: Option<Instant>,
}

impl AgentRunView {
    pub fn is_running(&self) -> bool {
        matches!(self.status.as_str(), "running" | "waiting_tool" | "created")
    }
    pub fn is_queued(&self) -> bool {
        self.status == "queued"
    }
    pub fn is_terminal(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }
    pub fn status_mark(&self) -> &'static str {
        match self.status.as_str() {
            "running" | "waiting_tool" => "\u{25CF}",
            "queued" | "created" => "\u{25CB}",
            "completed" => "\u{2713}",
            "failed" => "\u{2717}",
            "cancelled" => "\u{2298}",
            _ => "?",
        }
    }
    pub fn status_label(&self) -> &'static str {
        match self.status.as_str() {
            "running" => "rodando",
            "waiting_tool" => "ferramenta",
            "queued" => "na fila",
            "created" => "criado",
            "completed" => "concluído",
            "failed" => "falhou",
            "cancelled" => "cancelado",
            _ => "—",
        }
    }
}

/// Ferramenta descoberta de um servidor MCP (para o painel MCP).
#[derive(Debug, Clone)]
pub struct McpToolView {
    pub name: String,
    pub description: String,
}

/// Servidor MCP conhecido (config + tools já descobertas na sessão).
#[derive(Debug, Clone)]
pub struct McpServerView {
    pub name: String,
    pub command: String,
    pub enabled: bool,
    pub tools: Vec<McpToolView>,
    pub error: Option<String>,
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
    Mcp,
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
            Panel::Mcp => "MCP",
        }
    }
    pub fn all() -> [Panel; 9] {
        [
            Panel::Chat,
            Panel::Providers,
            Panel::Models,
            Panel::Agents,
            Panel::Runs,
            Panel::System,
            Panel::Logs,
            Panel::Changes,
            Panel::Mcp,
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
    /// Tokens acumulados na sessão (soma das requisições concluídas).
    session_input_tokens: u64,
    session_output_tokens: u64,
    /// Quantidade de requisições com uso reportado nesta sessão.
    usage_requests: u64,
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
    /// Retângulos clicáveis das abas de sessão do header (usize::MAX = botão +).
    session_tab_rects: Vec<(usize, Rect)>,
    /// Faixa ao vivo dos agentes sob o header (clique abre o painel Agents).
    agents_strip_rect: Option<Rect>,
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
    /// Permissão inline pendente (caixa y/n/always sobre o composer).
    pending_approval: Option<PendingApproval>,
    /// Janela do 1º Ctrl+C ("pressione de novo para sair") quando ocioso.
    exit_armed_at: Option<Instant>,
    // --- Rodada F3-F6: tema, busca, kill-ring, sessões e shell ---
    /// Tema visual ativo (runtime, `/theme <nome>`).
    pub theme: theme::ThemePalette,
    /// `NO_COLOR` ativo (desliga cores; `/theme` explícito restaura).
    pub no_color: bool,
    /// Busca na conversa (Ctrl+F): query + índice da ocorrência atual.
    pub find_open: bool,
    pub find_query: String,
    pub find_current: usize,
    /// Kill-ring do composer: último texto cortado (Ctrl+K/U/W) para yank.
    kill_ring: Vec<String>,
    /// Última ação foi kill (sequência de kills acumula na ring).
    last_was_kill: bool,
    /// Sessões persistentes conhecidas (abas Ctrl+Tab / `/sessions`).
    pub known_sessions: Vec<SessionInfo>,
    pub active_session_tab: usize,
    /// Shell inline pendente (`!cmd` aguardando saída do worker).
    shell_pending: Option<String>,
    /// Editor externo aguardando retorno.
    editor_pending: bool,
    /// Dica de atalho exibida no rodapé quando a busca está aberta.
    pub find_status: String,
    /// Agentes do time/swarm (ao vivo + recentes), por ordem de chegada.
    pub agent_runs: Vec<AgentRunView>,
    /// Índice selecionado no painel Agents (↑↓ navega, Enter expande).
    pub agent_selected: usize,
    /// run_id do agente expandido no painel Agents/chat.
    pub agent_expanded: Option<String>,
    /// Time em execução (id) para o header/sidebar.
    pub active_team_id: Option<u64>,
    /// Próximo id de time.
    pub next_team_id: u64,
    /// Servidores MCP conhecidos (config + tools descobertas).
    pub mcp_servers: Vec<McpServerView>,
    /// Última sessão retomada automaticamente no boot.
    pub resumed_session: bool,
}

/// Resumo de uma sessão persistente para abas/picker.
#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub id: String,
    pub title: String,
    pub updated_at: String,
}

/// Pedido de permissão aguardando decisão do usuário.
#[derive(Debug, Clone)]
struct PendingApproval {
    id: u64,
    task_id: u64,
    tool: String,
    description: String,
    preview: String,
    requested_at: Instant,
}

impl TuiState {
    pub fn new(config: AoryuConfig) -> Self {
        let boot_theme =
            theme::theme_by_name(&config.application.theme).unwrap_or(theme::BLUE_DRAGON);
        let boot_sidebar = config.interface.show_sidebar;
        let boot_compact = config.interface.compact_mode;
        let mut state = Self {
            panel: Panel::Chat,
            dragon_state: DragonState::Awakening,
            input: String::new(),
            input_cursor: 0,
            input_scroll: 0,
            history: Vec::new(),
            history_pos: None,
            messages: vec![ChatEntry {
                author: Author::Agent,
                text: "Dragão desperto. Descreva sua tarefa, use / para comandos (Tab completa) ou F1-F7 / clique nas abas para painéis. Ctrl+C cancela a task; de novo, sai.".to_string(),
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
            session_input_tokens: 0,
            session_output_tokens: 0,
            usage_requests: 0,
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
            session_tab_rects: Vec::new(),
            agents_strip_rect: None,
            tool_hitboxes: Vec::new(),
            hover_tool: None,
            show_thinking: false,
            notifications: Vec::new(),
            modal: None,
            show_sidebar: boot_sidebar,
            compact_mode: boot_compact,
            current_session_id: None,
            palette_open: false,
            palette_query: String::new(),
            palette_selected: 0,
            history_search: false,
            history_search_query: String::new(),
            history_search_selected: 0,
            last_cancelled_prompt: None,
            last_changed_file: None,
            pending_approval: None,
            exit_armed_at: None,
            theme: boot_theme,
            no_color: theme::no_color_active(),
            find_open: false,
            find_query: String::new(),
            find_current: 0,
            kill_ring: Vec::new(),
            last_was_kill: false,
            known_sessions: Vec::new(),
            active_session_tab: 0,
            shell_pending: None,
            editor_pending: false,
            find_status: String::new(),
            agent_runs: Vec::new(),
            agent_selected: 0,
            agent_expanded: None,
            active_team_id: None,
            next_team_id: 1,
            mcp_servers: Vec::new(),
            resumed_session: false,
        };
        // Abas do header nascem já populadas com as sessões persistidas.
        state.refresh_sessions();
        state
    }

    /// Persiste a última sessão no config.toml (retomada no próximo boot).
    fn persist_last_session(&self) {
        let mut cfg = self.config.clone();
        cfg.interface.last_session_id = self.current_session_id.clone();
        let _ = cfg.save();
    }

    /// Persiste um toggle de interface no config.toml (best-effort).
    fn persist_interface(&mut self) {
        self.config.interface.show_sidebar = self.show_sidebar;
        self.config.interface.compact_mode = self.compact_mode;
        let _ = self.config.save();
    }

    /// Sincroniza a lista visível de servidores MCP com o config.
    fn refresh_mcp_servers(&mut self) {
        let mut next: Vec<McpServerView> = self
            .config
            .mcp
            .servers
            .iter()
            .map(|sv| {
                let known = self.mcp_servers.iter().find(|v| v.name == sv.name);
                McpServerView {
                    name: sv.name.clone(),
                    command: sv.command.clone(),
                    enabled: sv.enabled,
                    tools: known.map(|v| v.tools.clone()).unwrap_or_default(),
                    error: known.and_then(|v| v.error.clone()),
                }
            })
            .collect();
        // Mantém servidores descobertos que não estão mais no config (erro de listagem).
        for v in &self.mcp_servers {
            if !next.iter().any(|n| n.name == v.name) && v.error.is_some() {
                next.push(v.clone());
            }
        }
        self.mcp_servers = next;
    }

    /// Contadores do time para header/sidebar.
    pub fn agents_summary(&self) -> (usize, usize, usize, usize) {
        let running = self.agent_runs.iter().filter(|r| r.is_running()).count();
        let queued = self.agent_runs.iter().filter(|r| r.is_queued()).count();
        let done = self
            .agent_runs
            .iter()
            .filter(|r| r.status == "completed")
            .count();
        let failed = self
            .agent_runs
            .iter()
            .filter(|r| matches!(r.status.as_str(), "failed" | "cancelled"))
            .count();
        (running, queued, done, failed)
    }

    /// Upsert de um agente pelo run_id (mantém ordem de chegada; recentes
    /// terminais ficam no fim). Teto de 60 para não crescer sem limite.
    pub fn upsert_agent(&mut self, view: AgentRunView) {
        if let Some(existing) = self.agent_runs.iter_mut().find(|r| r.run_id == view.run_id) {
            *existing = view;
        } else {
            self.agent_runs.push(view);
            if self.agent_runs.len() > 60 {
                let terminal_pos = self.agent_runs.iter().position(|r| r.is_terminal());
                if let Some(pos) = terminal_pos {
                    self.agent_runs.remove(pos);
                }
            }
        }
        if self.agent_selected >= self.agent_runs.len() && !self.agent_runs.is_empty() {
            self.agent_selected = self.agent_runs.len() - 1;
        }
    }

    pub fn notify(&mut self, level: NotifyLevel, text: impl Into<String>) {
        let text = text.into();
        self.logs.push(format!("[{:?}] {}", level, text));
        if self.logs.len() > MAX_LOGS {
            let drain = self.logs.len() - MAX_LOGS;
            self.logs.drain(0..drain);
        }
        self.notifications.push(Notification {
            level,
            text,
            created_at: Instant::now(),
            ttl: Duration::from_secs(4),
        });
        if self.notifications.len() > 4 {
            let drain = self.notifications.len() - 4;
            self.notifications.drain(0..drain);
        }
    }

    pub fn open_modal(
        &mut self,
        title: impl Into<String>,
        body: impl Into<String>,
        kind: NotifyLevel,
    ) {
        self.modal = Some(Modal {
            title: title.into(),
            body: body.into(),
            kind,
        });
    }

    pub fn close_modal(&mut self) {
        self.modal = None;
    }

    /// Responde à caixa de permissão inline e volta ao fluxo normal.
    fn answer_approval(&mut self, decision: ApprovalDecision) {
        let Some(p) = self.pending_approval.take() else {
            return;
        };
        if let Some(tx) = &self.commands_tx {
            let _ = tx.send(UiCommand::ApprovalDecision { id: p.id, decision });
        }
        let label = match decision {
            ApprovalDecision::Once => "permitido uma vez",
            ApprovalDecision::Always => "permitido sempre (sessão)",
            ApprovalDecision::Deny => "negado",
        };
        self.push_message(
            Author::System,
            format!("Permissão para {}: {}.", p.tool, label),
        );
        self.log(format!("permissão {}: {}", p.tool, label));
        if self.active.is_some() {
            self.dragon_state = DragonState::Working;
        }
    }

    fn prune_notifications(&mut self) {
        let now = Instant::now();
        self.notifications
            .retain(|n| now.duration_since(n.created_at) < n.ttl);
    }

    pub fn log(&mut self, line: impl Into<String>) {
        self.logs.push(line.into());
        if self.logs.len() > MAX_LOGS {
            let n = self.logs.len() - MAX_LOGS;
            self.logs.drain(..n);
        }
    }

    fn push_message(&mut self, author: Author, text: impl Into<String>) {
        self.messages.push(ChatEntry {
            author,
            text: text.into(),
        });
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
        self.input
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.input.len())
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

    // ---- Kill-ring (emacs): Ctrl+K/U/W cortam, Ctrl+Y cola (yank) ----

    fn kill_push(&mut self, text: String, prepend: bool) {
        if text.is_empty() {
            return;
        }
        if self.last_was_kill {
            if let Some(last) = self.kill_ring.last_mut() {
                if prepend {
                    *last = format!("{text}{last}");
                } else {
                    last.push_str(&text);
                }
                return;
            }
        }
        self.kill_ring.push(text);
        if self.kill_ring.len() > 32 {
            let n = self.kill_ring.len() - 32;
            self.kill_ring.drain(..n);
        }
    }

    /// Ctrl+K: corta do cursor até o fim da linha (ou até o fim do texto).
    fn input_kill_to_end(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        if self.input_cursor >= chars.len() {
            return;
        }
        let mut end = self.input_cursor;
        while end < chars.len() && chars[end] != '\n' {
            end += 1;
        }
        if end == self.input_cursor && end < chars.len() {
            end += 1; // corta o próprio \n
        }
        let killed: String = chars[self.input_cursor..end].iter().collect();
        self.kill_push(killed, false);
        self.last_was_kill = true;
        let start = self.char_to_byte(self.input_cursor);
        let stop = self.char_to_byte(end);
        self.input.replace_range(start..stop, "");
        self.history_pos = None;
    }

    /// Ctrl+U: corta do início da linha até o cursor.
    fn input_kill_to_start(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        if self.input_cursor == 0 {
            return;
        }
        let mut start = self.input_cursor;
        while start > 0 && chars[start - 1] != '\n' {
            start -= 1;
        }
        let killed: String = chars[start..self.input_cursor].iter().collect();
        self.kill_push(killed, true);
        self.last_was_kill = true;
        let s = self.char_to_byte(start);
        let e = self.char_to_byte(self.input_cursor);
        self.input.replace_range(s..e, "");
        self.input_cursor = start;
        self.history_pos = None;
    }

    /// Ctrl+W: corta a palavra anterior (espaços + palavra).
    fn input_kill_word_back(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        if self.input_cursor == 0 {
            return;
        }
        let mut start = self.input_cursor;
        while start > 0 && chars[start - 1].is_whitespace() {
            start -= 1;
        }
        while start > 0 && !chars[start - 1].is_whitespace() {
            start -= 1;
        }
        let killed: String = chars[start..self.input_cursor].iter().collect();
        self.kill_push(killed, true);
        self.last_was_kill = true;
        let s = self.char_to_byte(start);
        let e = self.char_to_byte(self.input_cursor);
        self.input.replace_range(s..e, "");
        self.input_cursor = start;
        self.history_pos = None;
    }

    /// Ctrl+Y: cola (yank) o último item da kill-ring.
    fn input_yank(&mut self) {
        if let Some(text) = self.kill_ring.last().cloned() {
            self.last_was_kill = false;
            self.input_insert_str(&text);
        }
    }

    /// Insere uma quebra de linha no composer (Ctrl+J / Shift+Enter / Alt+Enter).
    fn input_newline(&mut self) {
        self.input_insert_char('\n');
    }

    /// Move o cursor uma linha acima/abaixo no composer multilinha.
    fn input_move_up_line(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let mut start = self.input_cursor.min(chars.len());
        while start > 0 && chars[start - 1] != '\n' {
            start -= 1;
        }
        if start == 0 {
            self.input_home();
            return;
        }
        let col = self.input_cursor - start;
        let mut prev_end = start - 1; // posição do \n anterior
        let mut prev_start = prev_end;
        while prev_start > 0 && chars[prev_start - 1] != '\n' {
            prev_start -= 1;
        }
        let _ = &mut prev_end;
        self.input_cursor = (prev_start + col).min(start - 1);
    }

    fn input_move_down_line(&mut self) {
        let chars: Vec<char> = self.input.chars().collect();
        let len = chars.len();
        let mut start = self.input_cursor.min(len);
        while start > 0 && chars[start - 1] != '\n' {
            start -= 1;
        }
        let col = self.input_cursor - start;
        let mut nl = self.input_cursor;
        while nl < len && chars[nl] != '\n' {
            nl += 1;
        }
        if nl >= len {
            self.input_end();
            return;
        }
        let next_start = nl + 1;
        let mut next_end = next_start;
        while next_end < len && chars[next_end] != '\n' {
            next_end += 1;
        }
        self.input_cursor = (next_start + col).min(next_end);
    }

    // ---- Busca na conversa (Ctrl+F) ----

    /// Ocorrências da query de busca: (índice da mensagem, char offset).
    pub fn find_matches(&self) -> Vec<(usize, usize)> {
        let q = self.find_query.trim().to_lowercase();
        if q.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (mi, m) in self.messages.iter().enumerate() {
            let low = m.text.to_lowercase();
            let mut from = 0usize;
            while let Some(pos) = low[from..].find(&q) {
                let byte_pos = from + pos;
                let char_pos = low[..byte_pos].chars().count();
                out.push((mi, char_pos));
                from = byte_pos + q.len().max(1);
                if from >= low.len() {
                    break;
                }
            }
        }
        if let Some(a) = &self.active {
            if !a.streaming.is_empty() {
                let low = a.streaming.to_lowercase();
                let mut from = 0usize;
                while let Some(pos) = low[from..].find(&q) {
                    let byte_pos = from + pos;
                    out.push((usize::MAX, low[..byte_pos].chars().count()));
                    from = byte_pos + q.len().max(1);
                    if from >= low.len() {
                        break;
                    }
                }
            }
        }
        out
    }

    fn find_next(&mut self) {
        let m = self.find_matches();
        if m.is_empty() {
            self.find_status = "sem ocorrências".to_string();
            return;
        }
        self.find_current = (self.find_current + 1) % m.len();
        self.find_status = format!("{}/{}", self.find_current + 1, m.len());
    }

    fn find_prev(&mut self) {
        let m = self.find_matches();
        if m.is_empty() {
            self.find_status = "sem ocorrências".to_string();
            return;
        }
        self.find_current = if self.find_current == 0 {
            m.len() - 1
        } else {
            self.find_current - 1
        };
        self.find_status = format!("{}/{}", self.find_current + 1, m.len());
    }

    /// Rola o chat para mostrar a ocorrência atual (aproximação por mensagens).
    fn find_scroll_to_current(&mut self) {
        let m = self.find_matches();
        if let Some(&(mi, _)) = m.get(self.find_current) {
            if mi != usize::MAX {
                let after: usize = self.messages[mi..]
                    .iter()
                    .map(|x| x.text.lines().count() + 2)
                    .sum();
                self.follow = false;
                self.scroll_back = after.saturating_sub(6).min(2000);
            }
        }
    }

    // ---- Shell inline, editor externo, temas e sessões ----

    /// `!cmd` ou `/shell cmd`: pede ao worker para executar (com timeout).
    fn run_shell(&mut self, command: &str) {
        let command = command.trim().to_string();
        if command.is_empty() {
            self.push_message(
                Author::System,
                "Uso: !<comando> ou /shell <comando> — ex.: !git status",
            );
            return;
        }
        self.push_message(Author::User, format!("!{command}"));
        self.shell_pending = Some(command.clone());
        match &self.commands_tx {
            Some(tx) => {
                let _ = tx.send(UiCommand::Shell { command });
            }
            None => {
                self.shell_pending = None;
                self.push_message(
                    Author::Alert,
                    "Motor da TUI indisponível para executar shell.",
                );
            }
        }
    }

    /// Abre o composer no editor externo (`/editor`, Ctrl+G).
    /// O editor roda na thread da UI: o `run_loop` detecta `editor_pending`,
    /// suspende a alternate screen, abre `$VISUAL`/`$EDITOR` num arquivo
    /// temporário e restaura a TUI com o texto de volta no composer.
    fn open_external_editor(&mut self) {
        if self.editor_pending {
            return;
        }
        self.editor_pending = true;
        self.log("editor externo solicitado (Ctrl+G / /editor)".to_string());
    }

    /// Aplica um tema pelo nome (`/theme <nome>`); restaura cores se NO_COLOR.
    fn apply_theme(&mut self, name: &str) {
        match theme::theme_by_name(name) {
            Some(t) => {
                self.theme = t;
                self.config.application.theme = t.name.to_string();
                let _ = self.config.save();
                self.no_color = false;
                theme::set_no_color(false);
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::SetTheme {
                        name: t.name.to_string(),
                    });
                }
                self.push_message(
                    Author::System,
                    format!("Tema ativo: {} (cores restauradas).", t.name),
                );
                self.log(format!("tema: {}", t.name));
            }
            None => {
                let names: Vec<&str> = theme::ALL_THEMES.iter().map(|t| t.name).collect();
                self.push_message(
                    Author::Alert,
                    format!(
                        "Tema '{}' não encontrado. Disponíveis: {}.",
                        name,
                        names.join(", ")
                    ),
                );
            }
        }
    }

    /// Título exibido na aba da sessão corrente (antes de /save).
    fn current_tab_title(&self) -> String {
        if let Some(id) = &self.current_session_id {
            if let Some(info) = self.known_sessions.iter().find(|x| &x.id == id) {
                return info.title.clone();
            }
            return format!("sessão {}", &id[..8.min(id.len())]);
        }
        "Nova sessão".to_string()
    }

    /// Abre uma aba nova (sessão limpa), estilo OpenCode: botão + do header.
    fn open_new_tab(&mut self) {
        if let Some(tx) = &self.commands_tx {
            let _ = tx.send(UiCommand::NewSession);
        }
        self.current_session_id = None;
        self.messages.clear();
        self.active = None;
        self.queue.clear();
        self.follow = true;
        self.scroll_back = 0;
        self.panel = Panel::Chat;
        self.push_message(Author::Agent, "Nova sessão. Descreva sua tarefa.");
    }

    /// Recarrega a lista de sessões persistentes conhecidas (abas).
    pub fn refresh_sessions(&mut self) {
        self.known_sessions = list_known_sessions();
        // Aba da sessão corrente sempre presente (mesmo recém-salva).
        if let Some(id) = &self.current_session_id {
            if !self.known_sessions.iter().any(|x| &x.id == id) {
                self.known_sessions.insert(
                    0,
                    SessionInfo {
                        id: id.clone(),
                        title: "Nova sessão".to_string(),
                        updated_at: String::new(),
                    },
                );
            }
        }
        if let Some(id) = &self.current_session_id {
            if let Some(pos) = self.known_sessions.iter().position(|x| &x.id == id) {
                self.active_session_tab = pos;
            }
        } else if self.active_session_tab >= self.known_sessions.len()
            && !self.known_sessions.is_empty()
        {
            self.active_session_tab = self.known_sessions.len() - 1;
        }
    }

    /// Troca direto para a sessão do índice (clique na aba do header).
    fn switch_to_session_index(&mut self, idx: usize) {
        if idx >= self.known_sessions.len() {
            return;
        }
        self.active_session_tab = idx;
        let info = self.known_sessions[idx].clone();
        self.current_session_id = Some(info.id.clone());
        if let Some(tx) = &self.commands_tx {
            let _ = tx.send(UiCommand::SwitchSession {
                id: info.id.clone(),
            });
        }
        self.panel = Panel::Chat;
        self.scroll_back = 0;
        self.follow = true;
    }

    /// Troca para a próxima/anterior sessão conhecida (Ctrl+Tab / Ctrl+Shift+Tab).
    fn switch_session_tab(&mut self, forward: bool) {
        if self.known_sessions.is_empty() {
            self.refresh_sessions();
        }
        if self.known_sessions.is_empty() {
            self.push_message(
                Author::System,
                "Nenhuma sessão salva. Use /save [titulo] para criar uma.",
            );
            return;
        }
        let n = self.known_sessions.len();
        self.active_session_tab = if forward {
            (self.active_session_tab + 1) % n
        } else if self.active_session_tab == 0 {
            n - 1
        } else {
            self.active_session_tab - 1
        };
        let info = self.known_sessions[self.active_session_tab].clone();
        self.current_session_id = Some(info.id.clone());
        if let Some(tx) = &self.commands_tx {
            let _ = tx.send(UiCommand::SwitchSession {
                id: info.id.clone(),
            });
        }
        self.push_message(
            Author::System,
            format!(
                "Sessão: {} ({})",
                info.title,
                &info.id[..8.min(info.id.len())]
            ),
        );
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
            self.log(format!(
                "task em fila (posição {}): {}",
                self.queue.len(),
                preview(&prompt, 80)
            ));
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
        let home = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .ok();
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
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(candidate)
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
            return Err(format!(
                "limite de {MAX_ATTACHMENTS} arquivos anexados atingido"
            ));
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
            return Err(format!(
                "{path} parece binario; so arquivos de texto sao aceitos"
            ));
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
        let name = abs
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| path.clone());
        self.attachments.push(Attachment {
            path: path.clone(),
            name: name.clone(),
            chars,
            content,
        });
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
        let lines: Vec<&str> = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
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
                        // Suporte a @arquivo#inicio-fim (ex.: @src/main.rs#10-40):
                        // recorta o conteúdo anexado para o intervalo pedido.
                        if let Some(hash) = raw.rfind('#') {
                            let spec = &raw[hash + 1..];
                            if let Some((a, b)) = spec.split_once('-') {
                                if let (Ok(start), Ok(end)) =
                                    (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                                {
                                    if start >= 1 && end >= start {
                                        if let Some(att) = self.attachments.last_mut() {
                                            let kept: Vec<&str> = att
                                                .content
                                                .lines()
                                                .skip(start - 1)
                                                .take(end - start + 1)
                                                .collect();
                                            att.content = kept.join("\n");
                                            att.chars = att.content.chars().count();
                                        }
                                    }
                                }
                            }
                        }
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
            out.push_str(&format!(
                "\n--- arquivo: {} ({} chars) ---\n",
                a.path, a.chars
            ));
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
            self.log(format!(
                "iniciando próxima task da fila: {}",
                preview(&next, 80)
            ));
            self.dispatch(next);
        }
    }

    fn cancel_active(&mut self) {
        if let Some(active) = &self.active {
            self.last_cancelled_prompt = Some(active.prompt.clone());
            if let Some(tx) = &self.commands_tx {
                let _ = tx.send(UiCommand::Cancel {
                    task_id: active.task_id,
                });
                self.log(format!(
                    "cancelamento solicitado (task #{})",
                    active.task_id
                ));
            }
        } else {
            self.push_message(Author::System, "Nenhuma task ativa para cancelar.");
        }
    }

    fn reopen_cancelled_task(&mut self) {
        if let Some(prompt) = self.last_cancelled_prompt.take() {
            self.push_message(
                Author::System,
                format!("Reabrindo task cancelada: {}", preview(&prompt, 80)),
            );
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
        let mut out: Vec<String> = self
            .history
            .iter()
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
            self.push_message(
                Author::System,
                "Uso: /steer <texto> — direciona a task ativa.",
            );
            return;
        }
        if let Some(active) = &self.active {
            if let Some(tx) = &self.commands_tx {
                let _ = tx.send(UiCommand::Steer {
                    task_id: active.task_id,
                    text: text.clone(),
                });
                self.log(format!("steer enviado: {}", preview(&text, 100)));
                self.push_message(Author::System, format!("Direcionando a task ativa: {text}"));
            }
        } else if let Some(last) = self.queue.back_mut() {
            *last = text.clone();
            self.push_message(
                Author::System,
                format!("Última task em fila substituída por: {text}"),
            );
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
                self.push_message(
                    Author::Agent,
                    "Conversa e memória do motor limpas. Descreva a próxima task.",
                );
            }
            "/steer" => self.steer(args.to_string()),
            "/cancel" => self.cancel_active(),
            "/queue" => {
                if args.eq_ignore_ascii_case("clear") {
                    let n = self.queue.len();
                    self.queue.clear();
                    self.push_message(
                        Author::System,
                        format!("Fila limpa ({n} task(s) removida(s))."),
                    );
                } else if self.queue.is_empty() {
                    self.push_message(Author::System, "Fila vazia.");
                } else {
                    let items: Vec<String> = self
                        .queue
                        .iter()
                        .enumerate()
                        .map(|(i, q)| format!("  {}. {}", i + 1, preview(q, 100)))
                        .collect();
                    self.push_message(
                        Author::System,
                        format!("Fila ({}):\n{}", self.queue.len(), items.join("\n")),
                    );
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
                                out.push(format!(
                                    "- {}  {:<10}  attempts={}  {}",
                                    short,
                                    t.state.as_str(),
                                    t.attempts,
                                    preview(&t.mission, 70)
                                ));
                            }
                            out.push("Use /task <id> para detalhes.".into());
                            self.push_message(Author::System, out.join("\n"));
                        }
                        Ok(_) => self.push_message(
                            Author::System,
                            "Nenhuma task persistente. Use `aoryu task create ...`.".to_string(),
                        ),
                        Err(e) => self.push_message(Author::Alert, format!("Erro: {e}")),
                    }
                } else {
                    match aoryu_agent::autonomous::task_store::load(a) {
                        Ok(t) => {
                            let mut out = vec![format!("Task {}", t.id)];
                            out.push(format!("state: {}", t.state.as_str()));
                            out.push(format!("mission: {}", t.mission));
                            out.push(format!(
                                "mode/agent/model: {}/{}/{}",
                                t.mode, t.agent_id, t.model_id
                            ));
                            out.push(format!("attempts: {}/{}", t.attempts, t.max_attempts));
                            out.push(format!("subtasks: {}", t.subtasks.len()));
                            for s in &t.subtasks {
                                out.push(format!(
                                    "  - [{}] {} {}",
                                    match s.status {
                                        aoryu_agent::autonomous::SubtaskStatus::Pending => " ",
                                        aoryu_agent::autonomous::SubtaskStatus::InProgress => ">",
                                        aoryu_agent::autonomous::SubtaskStatus::Done => "x",
                                        aoryu_agent::autonomous::SubtaskStatus::Failed => "!",
                                        aoryu_agent::autonomous::SubtaskStatus::Skipped => "-",
                                    },
                                    s.title,
                                    if s.notes.is_empty() {
                                        String::new()
                                    } else {
                                        format!("({})", s.notes)
                                    }
                                ));
                            }
                            out.push(format!("criteria: {}", t.acceptance_criteria.len()));
                            for c in &t.acceptance_criteria {
                                out.push(format!("  - {:?}: {}", c.status, c.description));
                            }
                            if !t.verification_summary.is_empty() {
                                out.push(format!("verification: {}", t.verification_summary));
                            }
                            if let Some(err) = &t.last_error {
                                out.push(format!("last_error: {err}"));
                            }
                            let tail: Vec<String> = t
                                .events
                                .iter()
                                .rev()
                                .take(8)
                                .rev()
                                .map(|e| format!("  * {} {} {}", e.ts, e.kind, e.message))
                                .collect();
                            if !tail.is_empty() {
                                out.push("events:".into());
                                out.extend(tail);
                            }
                            self.push_message(Author::System, out.join("\n"));
                        }
                        Err(e) => {
                            self.push_message(Author::Alert, format!("Task não encontrada: {e}"))
                        }
                    }
                }
            }
            "/workflow" => {
                let mut p = args.splitn(2, char::is_whitespace);
                let sub = p.next().unwrap_or("");
                let rest = p.next().unwrap_or("").trim();
                match sub {
                    "undo" => match aoryu_core::workflows::undo_delete() {
                        Ok(n) => self.push_message(
                            Author::System,
                            format!("Workflow desfeito ({n} workflow(s) restaurado(s))."),
                        ),
                        Err(e) => self.push_message(Author::Alert, format!("Erro: {e}")),
                    },
                    "list" | "" => match aoryu_core::workflows::list() {
                        Ok(items) if items.is_empty() => {
                            self.push_message(Author::System, "Nenhum workflow salvo.".to_string())
                        }
                        Ok(items) => {
                            let mut out = String::from("Workflows:\n");
                            for w in items {
                                out.push_str(&format!("  {} ({} passos)\n", w.name, w.steps.len()));
                            }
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
            "/usage" => {
                let msg = self.usage_detail();
                self.push_message(Author::System, msg);
            }
            "/todos" | "/todo" => {
                let msg = self.todos_detail();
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
            }
            "/new" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::NewSession);
                }
                self.current_session_id = None;
                self.push_message(
                    Author::System,
                    "Nova sessao iniciada. Use /save [titulo] para persistir.",
                );
            }
            "/reset" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::ResetSession);
                }
                self.active_skill = None;
                self.attachments.clear();
                self.messages.clear();
                self.current_session_id = None;
                self.last_input_tokens = None;
                self.last_output_tokens = None;
                self.session_input_tokens = 0;
                self.session_output_tokens = 0;
                self.usage_requests = 0;
                self.push_message(
                    Author::Agent,
                    "Sessão resetada. Contexto limpo. Descreva a próxima task.",
                );
            }
            "/compact" => {
                if let Some(tx) = &self.commands_tx {
                    let _ = tx.send(UiCommand::CompactContext);
                }
                self.push_message(
                    Author::System,
                    "Contexto compactado. Apenas o essencial permanece.",
                );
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
                        lines.push(
                            "Use /skills <nome> para ativar e /skills off para desativar.".into(),
                        );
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
                            format!(
                                "Skill ativada: {n} ({}) — vale para as próximas mensagens.",
                                path.display()
                            ),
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
                                list.iter()
                                    .map(|s| s.name.clone())
                                    .collect::<Vec<_>>()
                                    .join(", ")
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
                            format!(
                                "Memória gravada em {}. O agente vai lembrar em todas as sessões.",
                                path.display()
                            ),
                        ),
                        Err(e) => self
                            .push_message(Author::Alert, format!("Falha ao gravar memória: {e}")),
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
                        self.push_message(
                            Author::System,
                            format!("Anexos ({}):\n{}", self.attachments.len(), list.join("\n")),
                        );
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
                        None => self
                            .push_message(Author::Alert, format!("Arquivo nao encontrado: {raw}")),
                    }
                }
            }
            "/notify" => {
                let (lvl, msg) = parse_notify_args(args);
                self.notify(
                    lvl,
                    if msg.is_empty() {
                        "Notificação de teste do AORYU.".to_string()
                    } else {
                        msg
                    },
                );
            }
            "/modal" => {
                let (lvl, msg) = parse_notify_args(args);
                self.open_modal(
                    "AORYU",
                    if msg.is_empty() {
                        "Este é um modal de teste no terminal.

Enter/Esc para fechar."
                            .to_string()
                    } else {
                        msg
                    },
                    lvl,
                );
            }
            "/doctor" => {
                let cfg = aoryu_core::config::AoryuConfig::config_path();
                let data = aoryu_core::config_dir();
                let model = self.model_label.clone();
                let provider = if self.config.models.default_provider.is_empty() {
                    "(nenhum)".to_string()
                } else {
                    self.config.models.default_provider.clone()
                };
                let mut lines = vec![
                    "AORYU doctor".to_string(),
                    format!(
                        "- config: {}{}",
                        cfg.display(),
                        if cfg.exists() { " (ok)" } else { " (ausente)" }
                    ),
                    format!(
                        "- data_dir: {}{}",
                        data.display(),
                        if data.exists() { " (ok)" } else { " (ausente)" }
                    ),
                    format!("- default_provider: {provider}"),
                    format!(
                        "- default_model: {}",
                        if self.config.models.default_model.is_empty() {
                            "(nenhum)".to_string()
                        } else {
                            self.config.models.default_model.clone()
                        }
                    ),
                    format!("- modelo ativo: {model}"),
                    format!("- providers configurados: {}", self.providers_count),
                    format!("- modelos no cat?logo: {}", self.models_count),
                    format!("- modo: {}", self.mode),
                ];
                // checks r?pidos
                let cwd = std::env::current_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| "?".into());
                lines.push(format!("- cwd: {cwd}"));
                if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
                    let aoryu = std::path::PathBuf::from(&home)
                        .join(".config")
                        .join("aoryu");
                    lines.push(format!(
                        "- ~/.config/aoryu: {}{}",
                        aoryu.display(),
                        if aoryu.exists() {
                            " (ok)"
                        } else {
                            " (ausente)"
                        }
                    ));
                }
                self.push_message(Author::System, lines.join("\n"));
            }
            "/models" => {
                let mut lines = vec!["Modelos (config/cat?logo local):".to_string()];
                if !self.config.models.default_model.is_empty() {
                    let dm = &self.config.models.default_model;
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
                                    if n >= 50 {
                                        lines.push("- ... (limite 50)".into());
                                        break;
                                    }
                                }
                            }
                        }
                        if n == 0 {
                            lines.push("- (nenhum arquivo em data_dir/models)".into());
                        }
                    }
                } else {
                    lines.push(format!(
                        "- pasta local não encontrada: {}",
                        models_dir.display()
                    ));
                }
                lines.push(
                    "Dica: use `aoryu models list` / `aoryu models load <gguf>` no CLI.".into(),
                );
                self.push_message(Author::System, lines.join("\n"));
            }
            "/provider" | "/providers" => {
                let mut lines = vec!["Providers configurados:".to_string()];
                // AoryuConfig stores provider config in providers map; we show what we can.
                let default = if self.config.models.default_provider.is_empty() {
                    "(nenhum)".to_string()
                } else {
                    self.config.models.default_provider.clone()
                };
                lines.push(format!("- default: {default}"));
                // try to show known providers from config serialization
                if let Ok(v) = serde_json::to_value(&self.config) {
                    if let Some(providers) = v.get("providers").and_then(|x| x.as_object()) {
                        if providers.is_empty() {
                            lines.push("- (nenhum provider no config)".into());
                        }
                        for (name, cfg) in providers.iter() {
                            let model = cfg
                                .get("default_model")
                                .and_then(|x| x.as_str())
                                .unwrap_or("-");
                            let base = cfg.get("base_url").and_then(|x| x.as_str()).unwrap_or("-");
                            let enabled =
                                cfg.get("enabled").and_then(|x| x.as_bool()).unwrap_or(true);
                            lines.push(format!(
                                "- {name}  enabled={enabled}  model={model}  base={base}"
                            ));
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
                    self.push_message(
                        Author::System,
                        format!(
                            "Agente/persona ativa: {}",
                            self.active_skill
                                .as_deref()
                                .unwrap_or("(nenhuma skill/persona)")
                        ),
                    );
                } else {
                    // reuse skill mechanism as lightweight persona/agent selection
                    match aoryu_core::skills::load_skill(name) {
                        Ok((path, _)) => {
                            let n = name.trim_end_matches(".md").to_string();
                            self.active_skill = Some(n.clone());
                            if let Some(tx) = &self.commands_tx {
                                let _ = tx.send(UiCommand::SetSkill(Some(n.clone())));
                            }
                            self.push_message(
                                Author::System,
                                format!("Agente/persona ativa: {n} ({})", path.display()),
                            );
                        }
                        Err(e) => self.push_message(
                            Author::Alert,
                            format!("Agente/persona não encontrada: {e}"),
                        ),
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
                        let mark = if self.active_skill.as_deref() == Some(&s.name) {
                            "*"
                        } else {
                            " "
                        };
                        lines.push(format!(
                            " {mark} {:<18} [{}] {}",
                            s.name, s.source, s.summary
                        ));
                    }
                    lines.push("Use /agent <nome> para ativar.".into());
                    self.push_message(Author::System, lines.join("\n"));
                }
            }
            "/tools" => {
                // TUI doesn't own tool registry directly; show known built-ins.
                let tools = [
                    "shell",
                    "read_file",
                    "write_file",
                    "edit_file",
                    "list_files",
                    "grep",
                    "glob",
                    "web_fetch",
                    "git_status",
                    "git_diff",
                    "apply_patch",
                    "memory_read",
                    "memory_write",
                    "agent_run",
                    "agent_team (CLI)",
                    "skydive (CLI/desktop)",
                ];
                let mut lines = vec!["Ferramentas disponíveis (built-ins/CLI):".to_string()];
                for t in tools {
                    lines.push(format!("- {t}"));
                }
                lines.push("Dica: no daemon/web veja também /agent/runs e skills.".into());
                self.push_message(Author::System, lines.join("\n"));
            }
            "/plugins" => {
                let manifests = aoryu_core::plugins::list_manifests();
                let discovered = aoryu_core::plugins::discover_external_plugins();
                if manifests.is_empty() && discovered.is_empty() {
                    self.push_message(Author::System, "Nenhum plugin encontrado. Suporta: AORYU (plugin.toml), Claude (.claude-plugin/plugin.json), OpenCode (opencode.json plugins/dirs).".to_string());
                } else {
                    let mut lines = vec![format!(
                        "Plugins ({} manifestos, {} descobertos):",
                        manifests.len(),
                        discovered.len()
                    )];
                    for (p, m) in &manifests {
                        lines.push(format!(
                            "  - {} v{} [{}] {}",
                            m.plugin.name,
                            m.plugin.version,
                            m.plugin.kind,
                            p.display()
                        ));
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
                            let mark = if self.current_session_id.as_deref() == Some(&s.id) {
                                "*"
                            } else {
                                " "
                            };
                            lines.push(format!(
                                " {mark} {}  msgs={}  modelo={}/{}  (id: {})",
                                s.title,
                                s.messages,
                                s.provider_id,
                                s.model_id,
                                &s.id[..8.min(s.id.len())]
                            ));
                        }
                        lines.push("Use /session <id|titulo> para carregar. /save [titulo] para salvar. /session new para nova. Ctrl+Tab alterna entre sessões.".into());
                        self.push_message(Author::System, lines.join("\n"));
                    }
                    Err(e) => {
                        self.push_message(Author::Alert, format!("Falha ao listar sessões: {e}"))
                    }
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
                                self.messages.push(ChatEntry {
                                    author,
                                    text: m.content.clone(),
                                });
                            }
                            if !s.provider_id.is_empty() && !s.model_id.is_empty() {
                                self.model_label = format!("{}/{}", s.provider_id, s.model_id);
                            } else if !s.model_id.is_empty() {
                                self.model_label = s.model_id.clone();
                            }
                            self.current_session_id = Some(s.id.clone());
                            self.push_message(
                                Author::System,
                                format!(
                                    "Sessão carregada: {} ({} msgs).",
                                    s.title,
                                    s.messages.len()
                                ),
                            );
                        }
                        Err(e) => self
                            .push_message(Author::Alert, format!("Falha ao carregar sessão: {e}")),
                    }
                }
            }
            "/save" => {
                let title = if args.trim().is_empty() {
                    format!(
                        "Sessao {}",
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0)
                    )
                } else {
                    args.trim().to_string()
                };
                let provider_id = self.config.models.default_provider.clone();
                let model_id = if self.model_label.contains('/') {
                    self.model_label
                        .splitn(2, '/')
                        .nth(1)
                        .unwrap_or(&self.model_label)
                        .to_string()
                } else if !self.config.models.default_model.is_empty() {
                    self.config.models.default_model.clone()
                } else {
                    self.model_label.clone()
                };
                let mut session = if let Some(id) = &self.current_session_id {
                    aoryu_core::session::load(id).unwrap_or_else(|_| {
                        aoryu_core::session::Session::new(
                            title.clone(),
                            provider_id.clone(),
                            model_id.clone(),
                        )
                    })
                } else {
                    aoryu_core::session::Session::new(
                        title.clone(),
                        provider_id.clone(),
                        model_id.clone(),
                    )
                };
                session.title = title.clone();
                session.provider_id = provider_id;
                session.model_id = model_id;
                session.messages = self
                    .messages
                    .iter()
                    .map(|m| {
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
                    })
                    .collect();
                match aoryu_core::session::save(&session) {
                    Ok(_) => {
                        self.current_session_id = Some(session.id.clone());
                        self.push_message(
                            Author::System,
                            format!(
                                "Sessão salva: {} (id: {}, {} msgs).",
                                session.title,
                                &session.id[..8.min(session.id.len())],
                                session.messages.len()
                            ),
                        );
                    }
                    Err(e) => {
                        self.push_message(Author::Alert, format!("Falha ao salvar sessão: {e}"))
                    }
                }
            }
            "/runs" => {
                self.panel = Panel::Runs;
                let n = aoryu_core::agent_runs::list(100)
                    .map(|v| v.len())
                    .unwrap_or(0);
                self.push_message(Author::System, format!("Runs locais: {n}. Painel Runs aberto. Monitor web: http://127.0.0.1:8089/strata/web/agent-runs.html"));
            }
            "/logs" => {
                self.panel = Panel::Logs;
                self.scroll_back = 0;
            }
            "/chat" => {
                self.panel = Panel::Chat;
                self.scroll_back = 0;
            }
            "/panel" => {
                let p = args.trim().to_ascii_lowercase();
                self.panel = match p.as_str() {
                    "chat" => Panel::Chat,
                    "providers" | "provider" => Panel::Providers,
                    "models" | "model" => Panel::Models,
                    "agents" | "agent" => Panel::Agents,
                    "runs" | "run" => Panel::Runs,
                    "system" | "sys" => Panel::System,
                    "logs" | "log" => Panel::Logs,
                    "changes" | "diff" | "diffs" => Panel::Changes,
                    "mcp" => Panel::Mcp,
                    _ => {
                        self.push_message(
                            Author::Alert,
                            "Uso: /panel chat|providers|models|agents|runs|system|logs|changes|mcp"
                                .to_string(),
                        );
                        self.panel
                    }
                };
                self.scroll_back = 0;
            }
            "/sidebar" => {
                self.show_sidebar = !self.show_sidebar;
                self.persist_interface();
                self.push_message(
                    Author::System,
                    format!("Sidebar: {}", if self.show_sidebar { "on" } else { "off" }),
                );
            }
            "/compact-ui" => {
                self.compact_mode = !self.compact_mode;
                self.persist_interface();
                self.push_message(
                    Author::System,
                    format!(
                        "Modo compacto: {}",
                        if self.compact_mode { "on" } else { "off" }
                    ),
                );
            }
            "/config" => match serde_json::to_string_pretty(&self.config) {
                Ok(s) => {
                    let max = 6000;
                    let out = if s.len() > max {
                        format!(
                            "{}...

(truncado)",
                            &s[..max]
                        )
                    } else {
                        s
                    };
                    self.push_message(Author::System, format!("Config efetiva:\n{out}"));
                }
                Err(e) => {
                    self.push_message(Author::Alert, format!("Falha ao serializar config: {e}"))
                }
            },
            "/team" | "/swarm" => {
                let a = args.trim();
                if a.is_empty() {
                    self.push_message(
                        Author::Alert,
                        "Uso: /team <objetivo> [--agents architect,developer,tester]".to_string(),
                    );
                } else {
                    // Formato: /team [--agents a,b,c] <objetivo>
                    let (agents, prompt) = if let Some(rest) = a.strip_prefix("--agents") {
                        let rest = rest.trim_start();
                        let (list, tail) = match rest.split_once(char::is_whitespace) {
                            Some((l, t)) => (l.to_string(), t.trim().to_string()),
                            None => (rest.to_string(), String::new()),
                        };
                        (
                            list.split(',')
                                .map(|x| x.trim().to_string())
                                .filter(|x| !x.is_empty())
                                .collect::<Vec<_>>(),
                            tail,
                        )
                    } else {
                        (Vec::new(), a.to_string())
                    };
                    if prompt.trim().is_empty() {
                        self.push_message(
                            Author::Alert,
                            "Uso: /team [--agents a,b,c] <objetivo>".to_string(),
                        );
                    } else {
                        let team_id = self.next_team_id;
                        self.next_team_id += 1;
                        self.active_team_id = Some(team_id);
                        self.dragon_state = DragonState::Working;
                        self.panel = Panel::Agents;
                        self.push_message(Author::User, format!("/team {prompt}"));
                        self.push_message(Author::System, format!("Time #{team_id} iniciado ({} agente(s)) — painel Agents ao vivo. /cancel-agent cancela.", if agents.is_empty() { 3 } else { agents.len() }));
                        if let Some(tx) = &self.commands_tx {
                            let _ = tx.send(UiCommand::RunTeam {
                                team_id,
                                prompt,
                                agents,
                                mode: self.mode.clone(),
                            });
                        } else {
                            self.push_message(Author::Alert, "Sem worker conectado (modo demo): rode pela CLI `aoryu agent team \"...\"`.".to_string());
                        }
                    }
                }
            }
            "/agent-run" => {
                let a = args.trim();
                let mut parts = a.splitn(2, char::is_whitespace);
                let profile_id = parts.next().unwrap_or("").trim().to_string();
                let task = parts.next().unwrap_or("").trim().to_string();
                if profile_id.is_empty() || task.is_empty() {
                    self.push_message(
                        Author::Alert,
                        "Uso: /agent-run <perfil> <tarefa>  (ex.: /agent-run tester validar login)"
                            .to_string(),
                    );
                } else {
                    let team_id = self.next_team_id;
                    self.next_team_id += 1;
                    self.active_team_id = Some(team_id);
                    self.dragon_state = DragonState::Working;
                    self.panel = Panel::Agents;
                    self.push_message(Author::User, format!("/agent-run {profile_id} {task}"));
                    if let Some(tx) = &self.commands_tx {
                        let _ = tx.send(UiCommand::RunAgent {
                            team_id,
                            agent_id: profile_id,
                            prompt: task,
                            mode: self.mode.clone(),
                        });
                    } else {
                        self.push_message(
                            Author::Alert,
                            "Sem worker conectado (modo demo).".to_string(),
                        );
                    }
                }
            }
            "/cancel-agent" => {
                let a = args.trim();
                if !a.is_empty() {
                    if let Some(tx) = &self.commands_tx {
                        let _ = tx.send(UiCommand::CancelAgent {
                            run_id: a.to_string(),
                        });
                    }
                    self.push_message(
                        Author::System,
                        format!("Cancelamento solicitado para o agente {a}."),
                    );
                } else if let Some(team_id) = self.active_team_id {
                    if let Some(tx) = &self.commands_tx {
                        let _ = tx.send(UiCommand::CancelTeam { team_id });
                    }
                    self.push_message(
                        Author::System,
                        format!("Cancelamento solicitado para o time #{team_id}."),
                    );
                } else if let Some(r) = self.agent_runs.get(self.agent_selected) {
                    let rid = r.run_id.clone();
                    if let Some(tx) = &self.commands_tx {
                        let _ = tx.send(UiCommand::CancelAgent {
                            run_id: rid.clone(),
                        });
                    }
                    self.push_message(
                        Author::System,
                        format!("Cancelamento solicitado para {rid}."),
                    );
                } else {
                    self.push_message(
                        Author::System,
                        "Nenhum agente ativo para cancelar.".to_string(),
                    );
                }
            }
            "/mcp" => {
                let a = args.trim();
                let parts: Vec<&str> = a.split_whitespace().collect();
                match parts.first().copied().unwrap_or("") {
                    "" | "list" => {
                        self.panel = Panel::Mcp;
                        self.refresh_mcp_servers();
                        self.push_message(Author::System, format!("Servidores MCP: {}. Painel MCP aberto — /mcp tools <nome> descobre ferramentas.", self.config.mcp.servers.len()));
                    }
                    "tools" => {
                        let name = parts.get(1).copied().unwrap_or("");
                        let srv = self
                            .config
                            .mcp
                            .servers
                            .iter()
                            .find(|sv| sv.name == name)
                            .cloned();
                        match srv {
                            Some(sv) => {
                                self.panel = Panel::Mcp;
                                if let Some(tx) = &self.commands_tx {
                                    let _ = tx.send(UiCommand::McpListTools { server: sv.name.clone(), command: sv.command.clone() });
                                }
                                self.push_message(Author::System, format!("Descobrindo ferramentas de {} ({} )…", sv.name, sv.command));
                            }
                            None => self.push_message(Author::Alert, format!("Servidor MCP '{name}' não encontrado. Uso: /mcp tools <nome> (veja /mcp list).")),
                        }
                    }
                    "add" => {
                        if parts.len() >= 3 {
                            let name = parts[1].to_string();
                            let command = parts[2..].join(" ");
                            if self.config.mcp.servers.iter().any(|sv| sv.name == name) {
                                self.push_message(
                                    Author::Alert,
                                    format!("Servidor MCP '{name}' já existe."),
                                );
                            } else {
                                self.config
                                    .mcp
                                    .servers
                                    .push(aoryu_core::config::McpServerConfig {
                                        name: name.clone(),
                                        command: command.clone(),
                                        enabled: true,
                                    });
                                let _ = self.config.save();
                                self.refresh_mcp_servers();
                                self.panel = Panel::Mcp;
                                self.push_message(Author::System, format!("MCP '{name}' adicionado ({command}) e persistido. /mcp tools {name} para descobrir."));
                            }
                        } else {
                            self.push_message(
                                Author::Alert,
                                "Uso: /mcp add <nome> <comando...>".to_string(),
                            );
                        }
                    }
                    "remove" | "enable" | "disable" => {
                        let sub = parts[0];
                        let name = parts.get(1).copied().unwrap_or("");
                        if name.is_empty() {
                            self.push_message(Author::Alert, format!("Uso: /mcp {sub} <nome>"));
                        } else if self.config.mcp.servers.iter().any(|x| x.name == name) {
                            if sub == "remove" {
                                self.config.mcp.servers.retain(|x| x.name != name);
                                let _ = self.config.save();
                                self.refresh_mcp_servers();
                                self.push_message(
                                    Author::System,
                                    format!("MCP '{name}' removido e persistido."),
                                );
                            } else {
                                let enabled = sub == "enable";
                                if let Some(sv) =
                                    self.config.mcp.servers.iter_mut().find(|x| x.name == name)
                                {
                                    sv.enabled = enabled;
                                }
                                let _ = self.config.save();
                                self.refresh_mcp_servers();
                                self.push_message(
                                    Author::System,
                                    format!(
                                        "MCP '{}' {}.",
                                        name,
                                        if enabled {
                                            "habilitado"
                                        } else {
                                            "desabilitado"
                                        }
                                    ),
                                );
                            }
                            self.panel = Panel::Mcp;
                        } else {
                            self.push_message(
                                Author::Alert,
                                format!("Servidor MCP '{name}' não encontrado."),
                            );
                        }
                    }
                    other => {
                        self.push_message(Author::Alert, format!("Subcomando MCP desconhecido: {other}. Use: /mcp [list|tools <nome>|add <nome> <cmd>|remove|enable|disable <nome>]"));
                    }
                }
            }
            "/theme" => {
                let a = args.trim();
                if a.is_empty() {
                    let names: Vec<&str> = theme::ALL_THEMES.iter().map(|t| t.name).collect();
                    self.push_message(
                        Author::System,
                        format!(
                            "Tema ativo: {} (NO_COLOR: {}). Disponíveis: {}. Uso: /theme <nome>",
                            self.theme.name,
                            if self.no_color { "on" } else { "off" },
                            names.join(", ")
                        ),
                    );
                } else {
                    self.apply_theme(a);
                }
            }
            "/themes" => {
                let names: Vec<&str> = theme::ALL_THEMES.iter().map(|t| t.name).collect();
                self.push_message(Author::System, format!(
                    "Temas: {}. Ativo: {}. Uso: /theme <nome> (aliases: dragon/azul, roxo, verde, cinza).",
                    names.join(", "),
                    self.theme.name
                ));
            }
            "/shell" => {
                self.run_shell(args);
            }
            "/editor" => {
                self.open_external_editor();
            }
            "/find" => {
                self.find_open = true;
                self.panel = Panel::Chat;
                let q = args.trim();
                if !q.is_empty() {
                    self.find_query = q.to_string();
                }
                self.find_current = 0;
                let n = self.find_matches().len();
                self.find_status = if n == 0 {
                    "sem ocorrências".to_string()
                } else {
                    format!("1/{n}")
                };
                self.find_scroll_to_current();
                self.push_message(
                    Author::System,
                    format!(
                    "Busca na conversa: '{}' — Enter/F3 próximo · Shift+F3 anterior · Esc fecha.",
                    self.find_query
                ),
                );
            }
            "/undo" => {
                self.undo_last_file_change();
            }
            "/redo" => {
                self.reopen_cancelled_task();
            }
            "/keys" => {
                let msg = "Atalhos TUI:\n- Enter: enviar (com task ativa: direciona/steer) · Alt+Enter: enfileirar\n- Ctrl+J / Shift+Enter: nova linha no composer (multilinha; Alt+Enter enfileira com task ativa)\n- Ctrl+F: busca na conversa (Enter/F3 próximo · Shift+F3 anterior · Esc fecha)\n- Ctrl+G ou /editor: editar prompt no editor externo\n- !comando ou /shell <cmd>: shell explícito com timeout\n- @arquivo#10-40: anexa recorte de linhas do arquivo\n- Ctrl+U/W: cortar início/palavra · Ctrl+Y: colar (yank) · Alt+K: cortar até o fim\n- Ctrl+Tab / Ctrl+Shift+Tab: alternar sessão salva\n- Tab: completar comando / navegar popup · ↑/↓: histórico ou linhas do composer\n- Ctrl+K/Ctrl+P: command palette · Ctrl+O: pensamento · Ctrl+R: busca no histórico\n- Ctrl+L: limpar input · Ctrl+B: sidebar · Ctrl+N: nova sessão · Ctrl+Shift+T: reabrir cancelada\n- Ctrl+Shift+Z ou /undo: desfazer arquivo · /redo: reabrir task cancelada\n- Ctrl+C: cancelar task (de novo em 2s: sair) · Esc: fechar popup/modal/busca ou cancelar\n- PgUp/PgDn: rolar · F1-F7/F9 painéis · F10 MCP · F8 seleção de texto · F4 agentes (↑↓/Enter/c no painel)\n- /help: comandos · /theme <nome>: trocar tema";
                self.push_message(Author::System, msg.to_string());
            }
            "/pwd" => {
                let cwd = std::env::current_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| "?".into());
                self.push_message(Author::System, format!("cwd: {cwd}"));
            }
            "/cd" => {
                let p = args.trim();
                if p.is_empty() {
                    self.push_message(Author::Alert, "Uso: /cd <path>".to_string());
                } else {
                    let target = if p == "~" {
                        std::env::var("USERPROFILE")
                            .or_else(|_| std::env::var("HOME"))
                            .map(std::path::PathBuf::from)
                            .unwrap_or_else(|_| std::path::PathBuf::from(p))
                    } else {
                        std::path::PathBuf::from(p)
                    };
                    match std::env::set_current_dir(&target) {
                        Ok(_) => {
                            let cwd = std::env::current_dir()
                                .map(|p| p.display().to_string())
                                .unwrap_or_else(|_| target.display().to_string());
                            self.push_message(Author::System, format!("cwd: {cwd}"));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("cd falhou: {e}")),
                    }
                }
            }
            "/ls" => {
                let p = args.trim();
                let dir = if p.is_empty() {
                    std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
                } else {
                    std::path::PathBuf::from(p)
                };
                match std::fs::read_dir(&dir) {
                    Ok(rd) => {
                        let mut items: Vec<String> = rd
                            .flatten()
                            .map(|e| {
                                let p = e.path();
                                let name = p
                                    .file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("?")
                                    .to_string();
                                if p.is_dir() {
                                    format!("{name}/")
                                } else {
                                    name
                                }
                            })
                            .collect();
                        items.sort();
                        if items.len() > 200 {
                            items.truncate(200);
                            items.push("... (limite 200)".into());
                        }
                        self.push_message(
                            Author::System,
                            format!("{}:\n{}", dir.display(), items.join("\n")),
                        );
                    }
                    Err(e) => self.push_message(Author::Alert, format!("ls falhou: {e}")),
                }
            }
            "/cat" => {
                let p = args.trim();
                if p.is_empty() {
                    self.push_message(Author::Alert, "Uso: /cat <path>".to_string());
                } else {
                    match std::fs::read_to_string(p) {
                        Ok(s) => {
                            let max = 8000;
                            let out = if s.len() > max {
                                format!(
                                    "{}...

(truncado)",
                                    &s[..max]
                                )
                            } else {
                                s
                            };
                            self.push_message(Author::System, format!("{p}:\n{out}"));
                        }
                        Err(e) => self.push_message(Author::Alert, format!("cat falhou: {e}")),
                    }
                }
            }
            "/use" => {
                let name = args.trim();
                if name.is_empty() {
                    self.push_message(
                        Author::Alert,
                        "Uso: /use <provider/model> (ex: openai/gpt-4o ou local/arquivo.gguf)"
                            .to_string(),
                    );
                } else {
                    self.change_model(name);
                }
            }
            "/load" => {
                let name = args.trim();
                if name.is_empty() {
                    self.push_message(Author::Alert, "Uso: /load <arquivo.gguf|caminho> [--threads N --ctx-size N --gpu-layers N]".to_string());
                } else {
                    // resolve caminho: se não for caminho absoluto/existente, tenta ~/.config/aoryu/models
                    let raw = name.split_whitespace().next().unwrap_or(name);
                    let mut path = std::path::PathBuf::from(raw);
                    if !path.exists() {
                        let candidate = aoryu_core::config_dir().join("models").join(raw);
                        if candidate.exists() {
                            path = candidate;
                        }
                    }
                    if !path.exists() {
                        self.push_message(
                            Author::Alert,
                            format!("Modelo não encontrado: {}", path.display()),
                        );
                    } else {
                        let extra: Vec<String> = name
                            .split_whitespace()
                            .skip(1)
                            .map(|s| s.to_string())
                            .collect();
                        let exe = std::env::current_exe()
                            .unwrap_or_else(|_| std::path::PathBuf::from("aoryu"));
                        let mut cmd = std::process::Command::new(exe);
                        cmd.arg("models")
                            .arg("load")
                            .arg("--engine")
                            .arg("aoryu")
                            .arg(&path)
                            .arg("--auto-fit");
                        for a in &extra {
                            cmd.arg(a);
                        }
                        cmd.stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null());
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
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    std::path::PathBuf::from(format!("aoryu-chat-{ts}.md"))
                } else {
                    std::path::PathBuf::from(raw)
                };
                let content = if want_json {
                    let msgs: Vec<serde_json::Value> = self
                        .messages
                        .iter()
                        .map(|m| {
                            let who = match m.author {
                                Author::User => "user",
                                Author::Agent => "aoryu",
                                Author::System => "system",
                                Author::Alert => "alert",
                            };
                            serde_json::json!({ "role": who, "text": m.text })
                        })
                        .collect();
                    serde_json::to_string_pretty(&serde_json::json!({
                        "format": "aoryu-chat-v1",
                        "model": self.model_label,
                        "messages": msgs
                    }))
                    .unwrap_or_else(|_| "{}".to_string())
                } else {
                    let mut md = String::from("# AORYU Chat Export\n\n");
                    for m in &self.messages {
                        let who = match m.author {
                            Author::User => "User",
                            Author::Agent => "AORYU",
                            Author::System => "System",
                            Author::Alert => "Alert",
                        };
                        md.push_str(&format!("## {who}\n\n{}\n\n", m.text));
                    }
                    md
                };
                match std::fs::write(&path, content) {
                    Ok(_) => self.push_message(
                        Author::System,
                        format!(
                            "Conversa exportada ({}): {}",
                            if want_json { "JSON" } else { "Markdown" },
                            path.display()
                        ),
                    ),
                    Err(e) => self.push_message(Author::Alert, format!("Export falhou: {e}")),
                }
            }
            "/copy" => {
                if let Some(last) = self
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.author == Author::Agent)
                {
                    // best-effort clipboard via Windows clip / pbcopy not guaranteed; show fallback
                    #[cfg(windows)]
                    {
                        use std::io::Write;
                        use std::process::{Command, Stdio};
                        let mut child = Command::new("cmd")
                            .args(["/C", "clip"])
                            .stdin(Stdio::piped())
                            .spawn();
                        if let Ok(ref mut c) = child {
                            if let Some(stdin) = c.stdin.as_mut() {
                                let _ = stdin.write_all(last.text.as_bytes());
                            }
                            let _ = c.wait();
                            self.push_message(
                                Author::System,
                                "Última resposta copiada para a ?rea de transfer?ncia.".to_string(),
                            );
                        } else {
                            self.push_message(
                                Author::Alert,
                                "N?o foi poss?vel acessar o clipboard.".to_string(),
                            );
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        self.push_message(
                            Author::System,
                            format!(
                                "(clipboard não integrado neste SO) Última resposta:\n{}",
                                last.text
                            ),
                        );
                    }
                } else {
                    self.push_message(
                        Author::Alert,
                        "Nenhuma resposta do agente para copiar.".to_string(),
                    );
                }
            }
            "/retry" => {
                if let Some(last_user) = self
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.author == Author::User)
                    .map(|m| m.text.clone())
                {
                    self.push_message(
                        Author::System,
                        format!("Reenviando: {}", preview(&last_user, 120)),
                    );
                    self.dispatch(last_user);
                } else {
                    self.push_message(
                        Author::Alert,
                        "Nenhuma mensagem do usu?rio para reenviar.".to_string(),
                    );
                }
            }
            "/quit" => {
                self.quit = true;
            }
            other => {
                self.push_message(
                    Author::Alert,
                    format!("Comando desconhecido: {other} (use /help)"),
                );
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
            self.push_message(
                Author::Alert,
                format!("Modelo ativo: {name} (nao salvou config: {e}; vale nesta sessao)"),
            );
        } else {
            self.push_message(
                Author::System,
                format!("Modelo ativo definido: {name} (config salva)."),
            );
        }
    }

    fn context_label(&self) -> String {
        let used = self.context_used_tokens();
        match self.context_window {
            Some(win) if win > 0 => format!(
                "{}% · {} / {} tok{}",
                context_percent(used, win),
                compact_num(used),
                compact_num(win),
                if self.last_input_tokens.is_some() {
                    ""
                } else {
                    " (est.)"
                }
            ),
            _ => format!(
                "{} tok (janela ?){}",
                compact_num(used),
                if self.last_input_tokens.is_some() {
                    ""
                } else {
                    " (est.)"
                }
            ),
        }
    }

    /// Tokens ocupados agora: o real da última requisição quando o provedor
    /// reporta; senão a estimativa honesta (chars/4), rotulada como tal.
    fn context_used_tokens(&self) -> u64 {
        self.last_input_tokens
            .unwrap_or_else(|| self.estimated_context_tokens())
    }

    /// Percentual de ocupação da janela (0–100, inteiro arredondado).
    fn context_percent(&self) -> u64 {
        match self.context_window {
            Some(w) if w > 0 => context_percent(self.context_used_tokens(), w),
            _ => 0,
        }
    }

    /// Breakdown estimado por categoria (chars/4): conversa, ferramentas da
    /// task ativa e pensamento em andamento.
    fn context_breakdown(&self) -> (u64, u64, u64) {
        let mut convo = 0usize;
        for m in &self.messages {
            convo += m.text.chars().count() + 16;
        }
        let (mut tools, mut thinking) = (0usize, 0usize);
        if let Some(a) = &self.active {
            thinking = a.thinking.chars().count() + a.streaming.chars().count();
            for t in &a.tools {
                tools += t.detail.chars().count()
                    + t.summary.chars().count()
                    + t.output.chars().count()
                    + 24;
            }
            tools += a.prompt.chars().count();
        }
        (
            (convo / 4) as u64,
            (tools / 4) as u64,
            (thinking / 4) as u64,
        )
    }

    fn context_detail(&self) -> String {
        let used = self.context_used_tokens();
        let real = self.last_input_tokens.is_some();
        let mut out = format!(
            "Contexto: {} tokens{}",
            compact_num(used),
            if real {
                " (reportado pelo provedor)"
            } else {
                " (estimado ~4 chars/token)"
            }
        );
        match self.context_window {
            Some(w) if w > 0 => out.push_str(&format!(
                " de {} · {}% da janela",
                compact_num(w),
                self.context_percent()
            )),
            _ => out.push_str(" (janela do modelo desconhecida no catálogo)"),
        }
        let (convo, tools, thinking) = self.context_breakdown();
        out.push_str(&format!(
            "\nO que ocupa (estimativa): conversa {} · ferramentas {} · pensamento {}",
            compact_num(convo),
            compact_num(tools),
            compact_num(thinking)
        ));
        if let Some(o) = self.last_output_tokens {
            out.push_str(&format!(
                "\nÚltima requisição: {} entrada · {} saída",
                compact_num(self.last_input_tokens.unwrap_or(used)),
                compact_num(o)
            ));
        }
        if self.usage_requests > 0 {
            out.push_str(&format!(
                "\nSessão ({} req): {} entrada · {} saída · {} total",
                self.usage_requests,
                compact_num(self.session_input_tokens),
                compact_num(self.session_output_tokens),
                compact_num(self.session_input_tokens + self.session_output_tokens)
            ));
        }
        let pct = self.context_percent();
        if pct >= 80 {
            out.push_str("\nDica: rode /compact para resumir a conversa e liberar espaço.");
        } else if pct >= 50 {
            out.push_str(
                "\nDica: metade da janela ocupada — considere /compact antes de tasks longas.",
            );
        }
        out
    }

    /// Resumo de tokens para `/usage`: última requisição + acumulado.
    fn usage_detail(&self) -> String {
        let mut out = String::from("Uso de tokens nesta sessão");
        match (self.last_input_tokens, self.last_output_tokens) {
            (Some(i), Some(o)) => out.push_str(&format!(
                "\nÚltima requisição: {} entrada · {} saída · {} total",
                compact_num(i),
                compact_num(o),
                compact_num(i + o)
            )),
            (Some(i), None) => out.push_str(&format!(
                "\nÚltima requisição: {} entrada (saída não reportada)",
                compact_num(i)
            )),
            _ => out.push_str("\nÚltima requisição: provedor ainda não reportou tokens."),
        }
        if self.usage_requests > 0 {
            out.push_str(&format!(
                "\nAcumulado ({} requisições): {} entrada · {} saída · {} total",
                self.usage_requests,
                compact_num(self.session_input_tokens),
                compact_num(self.session_output_tokens),
                compact_num(self.session_input_tokens + self.session_output_tokens)
            ));
        } else {
            out.push_str(
                "\nAcumulado: nenhum uso reportado ainda (valores aparecem ao fim de cada task).",
            );
        }
        out.push_str(&format!("\nContexto agora: {}", self.context_label()));
        out
    }

    /// Lista de tarefas estilo Claude (`/todos`): pedidos do usuário,
    /// task ativa, fila e agentes — leitura derivada do estado atual.
    fn todos_detail(&self) -> String {
        let mut out: Vec<String> = Vec::new();
        let mut n = 0usize;
        if let Some(a) = &self.active {
            n += 1;
            out.push(format!(
                "  [>] {} · {} · {:.0}s · {} ferramenta(s)",
                preview(&a.prompt, 64),
                sanitize_line(&a.stage, 28),
                a.started.elapsed().as_secs_f32(),
                a.tools.len()
            ));
        }
        for (i, q) in self.queue.iter().enumerate() {
            out.push(format!("  [ ] {}. {}", i + 1, preview(q, 64)));
        }
        let mut asked: Vec<String> = self
            .messages
            .iter()
            .filter(|m| m.author == Author::User)
            .map(|m| preview(&m.text, 64))
            .filter(|t| !t.is_empty())
            .collect();
        asked.dedup();
        for t in asked.iter().rev().take(6).rev() {
            out.push(format!("  [x] {t}"));
        }
        if !self.agent_runs.is_empty() {
            let (run, queue, _done, _fail) = self.agents_summary();
            out.push(format!(
                "  [~] time: {run} rodando · {queue} na fila (F4 detalhes)"
            ));
        }
        if out.is_empty() {
            "Nenhuma tarefa ainda. Descreva o que você quer fazer.".to_string()
        } else {
            format!(
                "Tarefas ({}) — [>] atual · [ ] na fila · [x] pedidas:\n{}",
                out.len(),
                out.join("\n")
            )
        }
    }

    /// Estimativa honesta: ~4 caracteres por token (não é contagem exata).
    fn estimated_context_tokens(&self) -> u64 {
        let mut chars = 0usize;
        for m in &self.messages {
            chars += m.text.chars().count() + 16;
        }
        if let Some(a) = &self.active {
            chars +=
                a.thinking.chars().count() + a.streaming.chars().count() + a.prompt.chars().count();
        }
        (chars / 4) as u64
    }

    fn handle_event(&mut self, ev: TuiEvent) {
        match ev {
            TuiEvent::ShellOutput {
                command,
                output,
                ok,
                duration_ms,
            } => {
                self.shell_pending = None;
                let mark = if ok { "ok" } else { "erro" };
                let body = truncate_chars(&output, 6000);
                self.push_message(
                    if ok { Author::Agent } else { Author::Alert },
                    format!("$ {command}\n[{mark} · {duration_ms} ms]\n{body}"),
                );
                self.log(format!("shell {mark}: {command}"));
                self.notify(
                    if ok {
                        NotifyLevel::Success
                    } else {
                        NotifyLevel::Error
                    },
                    format!("Shell: {command}"),
                );
            }
            TuiEvent::EditorResult { text } => {
                self.editor_pending = false;
                if text.trim().is_empty() {
                    self.push_message(
                        Author::System,
                        "Editor externo: texto vazio mantido no composer.",
                    );
                } else {
                    self.set_input(text);
                    self.push_message(
                        Author::System,
                        "Texto do editor externo aplicado ao composer (Enter envia).",
                    );
                }
            }
            TuiEvent::SessionSwitched {
                id,
                title,
                messages,
            } => {
                self.messages.clear();
                for (role, text) in &messages {
                    let author = match role.as_str() {
                        "user" => Author::User,
                        "agent" | "aoryu" | "assistant" => Author::Agent,
                        _ => Author::System,
                    };
                    self.messages.push(ChatEntry {
                        author,
                        text: text.clone(),
                    });
                }
                self.current_session_id = Some(id.clone());
                self.refresh_sessions();
                if !self.resumed_session {
                    self.persist_last_session();
                }
                self.push_message(
                    Author::System,
                    format!("Sessão carregada: {title} ({} msgs).", messages.len()),
                );
                self.follow = true;
                self.scroll_back = 0;
                self.refresh_sessions();
            }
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
            TuiEvent::ToolStart {
                task_id,
                tool,
                detail,
            } => {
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
            TuiEvent::ToolEnd {
                task_id,
                tool,
                ok,
                duration_ms,
                summary,
                output,
            } => {
                if let Some(a) = &mut self.active {
                    if a.task_id == task_id {
                        if let Some(t) = a
                            .tools
                            .iter_mut()
                            .rev()
                            .find(|t| t.tool == tool && t.status == ToolStatus::Running)
                        {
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
                    if summary.is_empty() {
                        String::new()
                    } else {
                        format!(": {}", sanitize_line(&summary, 100))
                    }
                ));
            }
            TuiEvent::FileChanged {
                task_id: _,
                path,
                kind,
            } => {
                self.changed_files.insert(path.clone(), kind);
                self.last_changed_file = Some(path.clone());
                self.log(format!("arquivo {}: {path}", kind.label()));
            }
            TuiEvent::Changes {
                task_id: _,
                git_status,
                diff_stat,
                diff,
            } => {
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
            TuiEvent::Usage {
                task_id: _,
                input_tokens,
                output_tokens,
                context_window,
            } => {
                if let Some(w) = context_window {
                    if w > 0 {
                        self.context_window = Some(w);
                    }
                }
                // input_tokens aqui é o total de ENTRADA da requisição
                // (última chamada) quando vem do loop; output é o acumulado
                // de saída do run. Para o acumulado da sessão usamos o
                // output reportado e incrementamos o contador de reqs.
                if let Some(i) = input_tokens {
                    self.last_input_tokens = Some(i);
                }
                if let Some(o) = output_tokens {
                    self.last_output_tokens = Some(o);
                    self.session_output_tokens = self.session_output_tokens.saturating_add(o);
                }
                if input_tokens.is_some() || output_tokens.is_some() {
                    if let Some(i) = input_tokens {
                        self.session_input_tokens = self.session_input_tokens.saturating_add(i);
                    }
                    self.usage_requests = self.usage_requests.saturating_add(1);
                }
            }
            TuiEvent::Steered { task_id, accepted } => {
                self.log(format!(
                    "steer task #{}: {}",
                    task_id,
                    if accepted {
                        "aceito"
                    } else {
                        "recusado (sem task ativa)"
                    }
                ));
                if accepted {
                    self.push_message(Author::System, "Direcionamento aplicado à task ativa.");
                }
            }
            TuiEvent::ApprovalRequested {
                id,
                task_id,
                tool,
                description,
                preview,
            } => {
                self.pending_approval = Some(PendingApproval {
                    id,
                    task_id,
                    tool: tool.clone(),
                    description,
                    preview,
                    requested_at: Instant::now(),
                });
                self.dragon_state = DragonState::Alert;
                self.log(format!("permissão solicitada: {tool}"));
            }
            TuiEvent::AgentUpdate { run } => {
                let first = !self.agent_runs.iter().any(|r| r.run_id == run.run_id);
                let label = format!(
                    "{} {} · {}",
                    run.status_mark(),
                    run.agent_name,
                    run.status_label()
                );
                self.upsert_agent(run);
                if first {
                    self.log(format!("agente {label}"));
                }
            }
            TuiEvent::TeamDone {
                team_id,
                ok_count,
                fail_count,
                summary,
            } => {
                if self.active_team_id == Some(team_id) {
                    self.active_team_id = None;
                }
                self.dragon_state = DragonState::Watching;
                self.push_message(
                    Author::System,
                    format!("Time concluído: {ok_count} ok · {fail_count} falha(s).\n{summary}"),
                );
                self.notify(
                    if fail_count == 0 {
                        NotifyLevel::Success
                    } else {
                        NotifyLevel::Warn
                    },
                    format!("Time: {ok_count} ok · {fail_count} falha(s)"),
                );
            }
            TuiEvent::McpTools {
                server,
                tools,
                error,
            } => {
                if let Some(v) = self.mcp_servers.iter_mut().find(|v| v.name == server) {
                    v.tools = tools;
                    v.error = error.clone();
                } else {
                    self.mcp_servers.push(McpServerView {
                        name: server.clone(),
                        command: String::new(),
                        enabled: true,
                        tools,
                        error: error.clone(),
                    });
                }
                match error {
                    Some(e) => self.push_message(
                        Author::Alert,
                        format!("MCP {server}: erro ao listar ferramentas — {e}"),
                    ),
                    None => self.push_message(
                        Author::System,
                        format!("MCP {server}: ferramentas descobertas (veja o painel MCP/F10)."),
                    ),
                }
            }
            TuiEvent::TaskDone {
                task_id,
                ok,
                text,
                error,
                steps,
            } => {
                let matches = self
                    .active
                    .as_ref()
                    .map(|a| a.task_id == task_id)
                    .unwrap_or(false);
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
                        self.push_message(
                            Author::Agent,
                            format!("{final_text}\n\n[{} etapa(s)]", steps),
                        );
                        self.dragon_state = DragonState::Done;
                        self.notify(
                            NotifyLevel::Success,
                            format!("Task #{} concluída ({} etapa(s))", task_id, steps),
                        );
                    } else {
                        let msg = error.unwrap_or_else(|| "falha desconhecida".to_string());
                        self.push_message(Author::Alert, format!("Task falhou: {msg}"));
                        self.notify(NotifyLevel::Error, format!("Task #{} falhou", task_id));
                        self.dragon_state = DragonState::Alert;
                    }
                    self.log(format!(
                        "task #{task_id} {} em {} etapa(s)",
                        if ok { "concluída" } else { "falhou" },
                        steps
                    ));
                }
                self.dispatch_next();
            }
        }
    }
}

/// Lista as sessões persistentes conhecidas (mais recentes primeiro, teto 20)
/// a partir da API real de `aoryu_core::session::list()`.
fn list_known_sessions() -> Vec<SessionInfo> {
    match aoryu_core::session::list() {
        Ok(list) => list
            .into_iter()
            .take(20)
            .map(|s| SessionInfo {
                id: s.id,
                title: s.title,
                updated_at: s.updated_at,
            })
            .collect(),
        Err(_) => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Helpers de texto/estado
// ---------------------------------------------------------------------------

fn preview(s: &str, max: usize) -> String {
    let one: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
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

/// Estiliza uma linha de diff (unified diff) com cores do tema ativo:
/// adicionadas/removidas ganham fundo próprio (estilo OpenCode).
fn diff_style_line_t(line: &str, th: &theme::ThemePalette, no_color: bool) -> Span<'static> {
    let s = line.to_string();
    let fg = |c: ratatui::style::Color| theme::c(c, no_color);
    if line.starts_with("+++") || line.starts_with("---") {
        Span::styled(
            s,
            Style::default()
                .fg(fg(th.electric))
                .add_modifier(Modifier::BOLD),
        )
    } else if line.starts_with("@@") {
        Span::styled(
            s,
            Style::default()
                .fg(fg(th.cyan))
                .add_modifier(Modifier::BOLD),
        )
    } else if line.starts_with('+') {
        Span::styled(
            s,
            Style::default().fg(fg(th.emerald)).bg(fg(th.diff_add_bg)),
        )
    } else if line.starts_with('-') {
        Span::styled(s, Style::default().fg(fg(th.violet)).bg(fg(th.diff_del_bg)))
    } else if line.starts_with("diff --git") || line.starts_with("index ") {
        Span::styled(
            s,
            Style::default().fg(fg(th.dim)).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(s, Style::default().fg(fg(th.ice)))
    }
}

/// Compat: diff com a paleta Blue Dragon (chamadas legadas).
fn diff_style_line(line: &str) -> Span<'static> {
    diff_style_line_t(line, &theme::BLUE_DRAGON, false)
}

/// Destaca ocorrências da busca (Ctrl+F) dentro dos spans de uma linha.
/// A ocorrência atual (índice global) usa fundo ciano; as demais, o fundo
/// de busca do tema. Retorna spans novos (ou os mesmos se a query é vazia).
fn highlight_find_in_spans(
    spans: Vec<Span<'static>>,
    query: &str,
    th: &theme::ThemePalette,
    no_color: bool,
    counter: &mut usize,
    current: usize,
) -> Vec<Span<'static>> {
    let q = query.trim();
    if q.is_empty() || no_color {
        // Sem cor: conta ocorrências para manter o índice global consistente.
        let ql = q.to_lowercase();
        if !ql.is_empty() {
            for sp in &spans {
                *counter += sp.content.to_lowercase().matches(&ql).count();
            }
        }
        return spans;
    }
    let ql = q.to_lowercase();
    let mut out: Vec<Span<'static>> = Vec::new();
    for sp in spans {
        let text = sp.content.to_string();
        let low = text.to_lowercase();
        if !low.contains(&ql) {
            out.push(sp);
            continue;
        }
        let base = sp.style;
        let mut rest = text.as_str();
        let mut rest_low = low.as_str();
        loop {
            match rest_low.find(&ql) {
                Some(pos) => {
                    if pos > 0 {
                        out.push(Span::styled(rest[..pos].to_string(), base));
                    }
                    let seg = &rest[pos..pos + ql.len()];
                    let is_current = *counter == current;
                    *counter += 1;
                    let st = if is_current {
                        Style::default()
                            .fg(theme::c(th.ink, no_color))
                            .bg(theme::c(th.cyan, no_color))
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default()
                            .fg(theme::c(th.ink, no_color))
                            .bg(theme::c(th.search_bg, no_color))
                            .add_modifier(Modifier::BOLD)
                    };
                    out.push(Span::styled(seg.to_string(), st));
                    rest = &rest[pos + ql.len()..];
                    rest_low = &rest_low[pos + ql.len()..];
                    if rest.is_empty() {
                        break;
                    }
                }
                None => {
                    if !rest.is_empty() {
                        out.push(Span::styled(rest.to_string(), base));
                    }
                    break;
                }
            }
        }
    }
    out
}

/// Renderiza um bloco de diff como linhas coloridas (com prefixo opcional).
fn push_diff_block(
    lines: &mut Vec<Line<'static>>,
    diff_text: &str,
    max_lines: usize,
    prefix: &str,
) {
    let mut shown = 0usize;
    for l in diff_text.lines() {
        if shown >= max_lines {
            break;
        }
        let span = diff_style_line(l);
        if prefix.is_empty() {
            lines.push(Line::from(span));
        } else {
            lines.push(Line::from(vec![
                Span::styled(prefix.to_string(), Style::default()),
                span,
            ]));
        }
        shown += 1;
    }
    let remaining = diff_text.lines().count().saturating_sub(shown);
    if remaining > 0 {
        lines.push(Line::from(Span::styled(
            format!("{prefix}? +{remaining} linhas"),
            Style::default().fg(theme::DIM),
        )));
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
    if out.trim().is_empty() {
        None
    } else {
        Some(out)
    }
}

fn sanitize_line(s: &str, max: usize) -> String {
    preview(&aoryu_core::sanitize(s, max), max)
}

/// Texto de uma aba do header: título limpo, no máximo `max` colunas visíveis.
fn session_tab_label(title: &str, max: usize) -> String {
    sanitize_line(title, max.max(1))
}

/// Trunca `title` para caber em `max` colunas, marcando o corte com `…`.
fn ellipsize(title: &str, max: usize) -> String {
    let clean = sanitize_line(title, usize::MAX);
    if max == 0 {
        return String::new();
    }
    if clean.chars().count() <= max {
        return clean;
    }
    if max == 1 {
        return "…".to_string();
    }
    let mut out: String = clean.chars().take(max - 1).collect();
    out.push('…');
    out
}

/// Larguras das abas do header: todas visíveis; a ativa fica inteira e as
/// demais são truncadas proporcionalmente quando o espaço aperta.
fn session_tab_widths(titles: &[String], active: usize, avail: usize) -> Vec<usize> {
    let n = titles.len();
    if n == 0 || avail == 0 {
        return Vec::new();
    }
    let gap = n - 1;
    let room = avail.saturating_sub(gap);
    let full: Vec<usize> = titles
        .iter()
        .map(|t| sanitize_line(t, 34).chars().count() + 2)
        .collect();
    if full.iter().sum::<usize>() <= room {
        return full;
    }
    let active = active.min(n - 1);
    let active_w = full[active].min(room).max(1);
    let mut widths = vec![0usize; n];
    widths[active] = active_w;
    let rest_room = room.saturating_sub(active_w);
    let rest_idx: Vec<usize> = (0..n).filter(|&i| i != active).collect();
    let rest_total: usize = rest_idx.iter().map(|&i| full[i]).sum();
    let mut leftover = rest_room;
    for (pos, &i) in rest_idx.iter().enumerate() {
        let remaining = rest_idx.len() - pos - 1;
        let share = if rest_total == 0 {
            0
        } else {
            ((rest_room as f64) * (full[i] as f64) / (rest_total as f64)).ceil() as usize
        };
        let mut w = share.min(full[i]).min(leftover);
        if remaining > 0 {
            let min_reserve = remaining * 4;
            if leftover.saturating_sub(w) < min_reserve {
                w = leftover.saturating_sub(min_reserve);
            }
        }
        w = w.max(1).min(leftover.max(1));
        widths[i] = w;
        leftover = leftover.saturating_sub(w);
    }
    widths
}

/// Conta agentes por grupo para o resumo da faixa ao vivo.
fn agent_status_counts(runs: &[AgentRunView]) -> (usize, usize, usize, usize) {
    let mut running = 0;
    let mut queued = 0;
    let mut done = 0;
    let mut failed = 0;
    for r in runs {
        match r.status.as_str() {
            "running" | "waiting_tool" => running += 1,
            "queued" | "created" => queued += 1,
            "failed" | "cancelled" => failed += 1,
            _ => done += 1,
        }
    }
    (running, queued, done, failed)
}

/// Monta a faixa ao vivo dos agentes respeitando `width` colunas.
fn agents_strip_line(state: &TuiState, width: usize) -> Line<'static> {
    let ink = th(state, theme::INK);
    let dim = th(state, theme::DIM);
    let cyan = th(state, theme::CYAN);
    let (running, queued, done, failed) = agent_status_counts(&state.agent_runs);
    let any_running = state.agent_runs.iter().any(|r| r.is_running());
    let spin = spinner_frame(
        state.boot_tick,
        unicode_supported(),
        state.config.interface.reduced_motion || !state.config.interface.animations,
    );
    let mark = if any_running { spin } else { "●" };
    let mut spans: Vec<Span> = vec![
        Span::styled(
            format!(" {mark} Agentes "),
            Style::default()
                .fg(cyan)
                .add_modifier(Modifier::BOLD)
                .bg(ink),
        ),
        Span::styled(
            format!("{running} rodando"),
            Style::default().fg(th(state, theme::EMERALD)).bg(ink),
        ),
    ];
    let mut used: usize = spans.iter().map(|s| s.content.chars().count()).sum();
    if queued > 0 {
        let text = " · ".to_string();
        used += text.chars().count();
        spans.push(Span::styled(text, Style::default().fg(dim).bg(ink)));
        let text = format!("{queued} na fila");
        used += text.chars().count();
        spans.push(Span::styled(
            text,
            Style::default().fg(th(state, theme::AMBER)).bg(ink),
        ));
    }
    if done > 0 {
        let text = " · ".to_string();
        used += text.chars().count();
        spans.push(Span::styled(text, Style::default().fg(dim).bg(ink)));
        let text = format!("{done} ok");
        used += text.chars().count();
        spans.push(Span::styled(
            text,
            Style::default().fg(th(state, theme::ICE)).bg(ink),
        ));
    }
    if failed > 0 {
        let text = " · ".to_string();
        used += text.chars().count();
        spans.push(Span::styled(text, Style::default().fg(dim).bg(ink)));
        let text = format!("{failed} falha(s)");
        used += text.chars().count();
        spans.push(Span::styled(
            text,
            Style::default().fg(th(state, theme::AMBER)).bg(ink),
        ));
    }
    let mut ordered: Vec<&AgentRunView> = state.agent_runs.iter().collect();
    ordered.sort_by_key(|r| match r.status.as_str() {
        "running" | "waiting_tool" => 0,
        "queued" | "created" => 1,
        _ => 2,
    });
    for r in ordered.iter().take(4) {
        let color = agent_status_color(state, &r.status);
        let rmark = if r.is_running() {
            spin
        } else {
            r.status_mark()
        };
        let tool_txt = if r.current_tool.is_empty() {
            String::new()
        } else {
            let (tn, td) = match r.current_tool.split_once(':') {
                Some((a, b)) => (a.trim(), b.trim()),
                None => (r.current_tool.trim(), ""),
            };
            format!(" {}", sanitize_line(&tool_human_label(tn, td), 26))
        };
        let seg = format!(
            " · {rmark} {}:{} · e{}{tool_txt}",
            sanitize_line(&r.agent_id, 18),
            r.status_label(),
            r.steps,
        );
        let seg_len = seg.chars().count();
        let tail = " · F4 detalhes";
        if width.saturating_sub(used + tail.chars().count()) < seg_len + 2 {
            break;
        }
        used += seg_len;
        spans.push(Span::styled(seg, Style::default().fg(color).bg(ink)));
    }
    let tail = " · F4 detalhes";
    if used + tail.chars().count() <= width {
        spans.push(Span::styled(
            tail.to_string(),
            Style::default().fg(dim).bg(ink),
        ));
    }
    Line::from(spans)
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
    if t.is_empty() {
        return (NotifyLevel::Info, String::new());
    }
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

/// Percentual inteiro (0–100) de ocupação da janela de contexto.
fn context_percent(used: u64, window: u64) -> u64 {
    if window == 0 {
        return 0;
    }
    ((used as f64 / window as f64) * 100.0)
        .round()
        .clamp(0.0, 100.0) as u64
}

/// Barra segmentada de contexto (largura adaptável).
fn context_bar(used: u64, window: u64, width: usize) -> String {
    if window == 0 || width == 0 {
        return String::new();
    }
    let filled = ((used as f64 / window as f64) * width as f64)
        .round()
        .clamp(0.0, width as f64) as usize;
    format!(
        "{}{}",
        "█".repeat(filled),
        "░".repeat(width.saturating_sub(filled))
    )
}

/// Frase humana para uma ferramenta — o chat NUNCA mostra o ID técnico
/// (`write_file`, `web_search`…) na linha principal. O ID fica só no
/// detalhe expandido / Logs.
fn tool_human_label(tool: &str, detail: &str) -> String {
    let d = sanitize_line(detail.trim(), 72);
    let with = |verb: &str| {
        if d.is_empty() {
            verb.to_string()
        } else {
            format!("{verb} {d}")
        }
    };
    match tool {
        "web_search" | "websearch" | "search_web" => {
            if d.is_empty() {
                "Pesquisando na web".to_string()
            } else {
                format!("Pesquisando na web: \"{d}\"")
            }
        }
        "read_file" => with("Lendo arquivo:"),
        "write_file" => with("Escrevendo arquivo:"),
        "apply_patch" | "edit_file" => with("Aplicando alteração em:"),
        "undo_file" => with("Restaurando arquivo:"),
        "run_command" | "run_shell" | "shell" => with("Executando comando:"),
        "list_dir" => with("Listando pasta:"),
        "search_files" | "search_text" | "grep" => with("Procurando:"),
        "git_status" => "Verificando o git".to_string(),
        "git_diff" => with("Vendo diferenças em:"),
        "read_logs" => with("Lendo logs de:"),
        "http_get" | "fetch_url" => with("Consultando a web:"),
        _ if tool.starts_with("mcp__") => {
            let parts: Vec<&str> = tool.split("__").filter(|x| !x.is_empty()).collect();
            let server = parts.get(1).copied().unwrap_or("MCP");
            let func = parts.get(2).copied().unwrap_or("ferramenta");
            let func_h = func.replace('_', " ");
            if d.is_empty() {
                format!("Consultando MCP {server}: {func_h}")
            } else {
                format!("Consultando MCP {server}: {func_h} — {d}")
            }
        }
        _ => {
            let pretty = tool.replace('_', " ");
            if d.is_empty() {
                format!("Usando {pretty}")
            } else {
                format!("Usando {pretty}: {d}")
            }
        }
    }
}

/// Resumo humano curto do resultado de uma ferramenta.
fn tool_human_result(t: &ToolActivity) -> String {
    if t.status == ToolStatus::Running {
        return "rodando…".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    if t.duration_ms > 0 {
        parts.push(format!("{} ms", t.duration_ms));
    }
    if !t.summary.trim().is_empty() {
        parts.push(sanitize_line(t.summary.trim(), 64));
    }
    if parts.is_empty() {
        "concluído".to_string()
    } else {
        parts.join(" · ")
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
    tool_human_label(tool, detail)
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
    execute!(
        stdout,
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut state = TuiState::new(config);
    state.providers_count = providers_count;
    state.models_count = models_count;
    state.accounts_count = state.config.providers.instances.len();
    let (mut ev_rx, boot_dur) = match bridge {
        Some(b) => {
            state.model_label = if b.model.is_empty() {
                "—".to_string()
            } else {
                b.model
            };
            state.context_window = b.context_window;
            state.commands_tx = Some(b.commands);
            (Some(b.events), Duration::from_millis(1600))
        }
        None => (None, Duration::from_millis(1200)),
    };
    // Retomada automática: abre a última sessão salva, se houver.
    if state.commands_tx.is_some() && state.current_session_id.is_none() {
        if let Some(last) = state.config.interface.last_session_id.clone() {
            if !last.trim().is_empty() {
                state.resumed_session = true;
                if let Some(tx) = &state.commands_tx {
                    let _ = tx.send(UiCommand::SwitchSession { id: last });
                }
            }
        }
    }

    // Demo visual (capturas/docs): `AORYU_TUI_DEMO=chat|approval|boot` popula
    // a tela com conversa realista sem precisar de provedor/modelo.
    if let Ok(demo) = std::env::var("AORYU_TUI_DEMO") {
        seed_demo(&mut state, &demo);
    }

    let res = run_loop(&mut terminal, &mut state, boot_dur, ev_rx.as_mut()).await;

    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    )?;
    terminal.show_cursor()?;
    res
}

/// Popula a tela com um cenário realista para capturas e documentação.
/// Ativado por `AORYU_TUI_DEMO=chat|approval|boot`. Não afeta o uso normal.
fn seed_demo(state: &mut TuiState, kind: &str) {
    state.show_boot = kind == "boot";
    state.model_label = "qwen3.5-9b".to_string();
    state.context_window = Some(131_072);
    state.last_input_tokens = Some(48_210);
    state.last_output_tokens = Some(1_284);
    state.show_sidebar = true;
    state.known_sessions = vec![
        SessionInfo {
            id: "demo-sess-1".into(),
            title: "Saudação rápida".into(),
            updated_at: String::new(),
        },
        SessionInfo {
            id: "demo-sess-2".into(),
            title: "Funcionamento do graphify".into(),
            updated_at: String::new(),
        },
        SessionInfo {
            id: "demo-sess-3".into(),
            title: "Publicar no GitHub exceto segredos".into(),
            updated_at: String::new(),
        },
        SessionInfo {
            id: "demo-sess-4".into(),
            title: "Revisar o projeto AORYU".into(),
            updated_at: String::new(),
        },
    ];
    state.current_session_id = Some("demo-sess-4".into());
    state.active_session_tab = 3;
    if kind == "boot" {
        return;
    }
    state.push_message(
        Author::User,
        "crie a tela de login em login.html e rode os testes",
    );
    state.push_message(
        Author::Agent,
        "Vou criar `login.html` com o formulário e validar com a suíte. Primeiro, confiro a estrutura do workspace:",
    );
    state.active = Some(ActiveTask {
        task_id: 1,
        prompt: "crie a tela de login em login.html e rode os testes".to_string(),
        stage: "Executando ferramenta".to_string(),
        thinking: "O usuário quer uma tela de login. Vou verificar se já existe login.html, depois criar o arquivo com write_file e rodar cargo test para validar.".to_string(),
        streaming: String::new(),
        tools: vec![
            ToolActivity {
                tool: "list_dir".to_string(),
                detail: ".".to_string(),
                status: ToolStatus::Ok,
                duration_ms: 12,
                summary: "14 itens no workspace".to_string(),
                output: "crates/  docs/  Cargo.toml  README.md".to_string(),
                expanded: false,
            },
            ToolActivity {
                tool: "write_file".to_string(),
                detail: "login.html".to_string(),
                status: ToolStatus::Running,
                duration_ms: 0,
                summary: String::new(),
                output: String::new(),
                expanded: true,
            },
            ToolActivity {
                tool: "web_search".to_string(),
                detail: "ratatui 0.29 layout constraints".to_string(),
                status: ToolStatus::Ok,
                duration_ms: 842,
                summary: "6 resultados".to_string(),
                output: "docs.rs/ratatui — Layout e Constraints\nExemplo de dashboard com sidebar".to_string(),
                expanded: false,
            },
        ],
        started: Instant::now(),
    });
    // Tokens reais da demo (provedor reportou): última req + acumulado.
    state.context_window = Some(131_072);
    state.last_input_tokens = Some(12_480);
    state.last_output_tokens = Some(1_842);
    state.session_input_tokens = 38_210;
    state.session_output_tokens = 5_914;
    state.usage_requests = 4;
    state.dragon_state = DragonState::Working;
    state.show_thinking = true;
    if kind == "approval" {
        state.pending_approval = Some(PendingApproval {
            id: 1,
            task_id: 1,
            tool: "write_file".to_string(),
            description: "write_file login.html".to_string(),
            preview: "Arquivo: login.html\n---\n<!DOCTYPE html>\n<html lang=\"pt-BR\">\n<head><title>AORYU — Login</title>…".to_string(),
            requested_at: Instant::now(),
        });
        state.dragon_state = DragonState::Alert;
    }
    if kind == "find" {
        state.find_open = true;
        state.find_query = "login".to_string();
        state.find_current = 1;
        state.find_status = "2/4".to_string();
        state.find_scroll_to_current();
    }
    if kind == "multiline" {
        state.set_input(
            "crie a tela de login em login.html\nvalide com @src/main.rs#10-40\ne rode os testes"
                .to_string(),
        );
        // Cursor no meio da segunda linha.
        state.input_cursor = state
            .input
            .chars()
            .position(|c| c == 'v')
            .map(|i| i + 3)
            .unwrap_or(0);
        state.push_message(Author::System, "Composer multilinha: Ctrl+J nova linha · ↑/↓ movem entre linhas · Alt+Enter enfileira.");
    }
    if kind == "diff" {
        state.diff_text = "diff --git a/login.html b/login.html\n--- a/login.html\n+++ b/login.html\n@@ -1,3 +1,5 @@\n <!DOCTYPE html>\n-<html>\n+<html lang=\"pt-BR\">\n+<head><title>AORYU — Login</title></head>\n </html>".to_string();
        state
            .changed_files
            .insert("login.html".to_string(), FileChangeKind::Created);
        state.git_status = vec!["?? login.html".to_string()];
        state.diff_stat = " login.html | 5 +++++".to_string();
        if let Some(a) = &mut state.active {
            if let Some(t) = a.tools.iter_mut().find(|t| t.tool == "write_file") {
                t.expanded = true;
            }
        }
    }
    if kind == "shell" {
        state.push_message(Author::User, "!cargo test -p aoryu-tui");
        state.push_message(
            Author::Agent,
            "$ cargo test -p aoryu-tui\n[ok · 1820 ms]\nrunning 26 tests ... test result: ok. 26 passed; 0 failed",
        );
        state.push_message(
            Author::System,
            "Shell explícito (!cmd / /shell): roda no worker com timeout de 30 s.",
        );
    }
    if kind == "forest" {
        state.theme = theme::FOREST;
        state.no_color = false;
        state.push_message(
            Author::System,
            "Tema forest ativo (/theme <nome> troca na hora e persiste no config.toml).",
        );
    }
    if kind == "mcp" {
        state.panel = Panel::Mcp;
        state.mcp_servers = vec![
            McpServerView {
                name: "filesystem".into(),
                command: "npx -y @modelcontextprotocol/server-filesystem /home/ubuntu/projects"
                    .into(),
                enabled: true,
                tools: vec![
                    McpToolView {
                        name: "read_file".into(),
                        description: "Lê um arquivo do workspace".into(),
                    },
                    McpToolView {
                        name: "list_directory".into(),
                        description: "Lista arquivos de um diretório".into(),
                    },
                    McpToolView {
                        name: "write_file".into(),
                        description: "Escreve um arquivo".into(),
                    },
                ],
                error: None,
            },
            McpServerView {
                name: "github".into(),
                command: "npx -y @modelcontextprotocol/server-github".into(),
                enabled: true,
                tools: vec![
                    McpToolView {
                        name: "search_repositories".into(),
                        description: "Busca repositórios".into(),
                    },
                    McpToolView {
                        name: "get_file_contents".into(),
                        description: "Lê arquivo de um repo".into(),
                    },
                ],
                error: None,
            },
            McpServerView {
                name: "sqlite".into(),
                command: "uvx mcp-server-sqlite --db-path app.db".into(),
                enabled: false,
                tools: vec![],
                error: None,
            },
        ];
        state.push_message(Author::System, "MCP filesystem: 3 ferramentas descobertas (mcp__filesystem__read_file…). /mcp add|remove|enable|disable persiste no config.");
    }
    if kind == "team" || kind == "teamchat" {
        state.active_team_id = Some(1);
        state.next_team_id = 2;
        state.dragon_state = DragonState::Working;
        let now = Instant::now();
        let mk = |run_id: &str,
                  agent_id: &str,
                  agent_name: &str,
                  role: &str,
                  status: &str,
                  stage: &str,
                  tool: &str,
                  steps: u32,
                  tools: &[&str],
                  summary: &str| AgentRunView {
            run_id: run_id.into(),
            team_id: 1,
            agent_id: agent_id.into(),
            agent_name: agent_name.into(),
            role: role.into(),
            status: status.into(),
            task: "revisar o projeto AORYU e corrigir o login".into(),
            model: "qwen3.5-9b".into(),
            stage: stage.into(),
            current_tool: tool.into(),
            steps,
            tool_calls: tools.iter().map(|t| t.to_string()).collect(),
            summary: summary.into(),
            error: None,
            started_at: Some(now),
        };
        state.agent_runs = vec![
            mk(
                "run-arch01",
                "architect",
                "Architect",
                "Arquitetura e plano técnico",
                "completed",
                "Concluído",
                "",
                6,
                &["list_dir", "read_file"],
                "- Plano: separar auth em crates/aoryu-auth\n- Risco: sessão sem expiração",
            ),
            mk(
                "run-dev0001",
                "developer",
                "Developer",
                "Implementação no código",
                "running",
                "Executando ferramenta",
                "write_file",
                9,
                &["read_file", "write_file", "run_command"],
                "Criando login.html e ligando a rota /login…",
            ),
            mk(
                "run-test001",
                "tester",
                "Tester",
                "Testes e validação",
                "waiting_tool",
                "Executando ferramenta",
                "run_command",
                4,
                &["run_command"],
                "Rodando cargo test -p aoryu-tui…",
            ),
            mk(
                "run-rev0001",
                "code-reviewer",
                "Code Reviewer",
                "Revisão de código",
                "queued",
                "Na fila",
                "",
                0,
                &[],
                "",
            ),
        ];
        state.agent_selected = 1;
        state.agent_expanded = Some("run-dev0001".into());
        if kind == "team" {
            state.panel = Panel::Agents;
            state.push_message(Author::System, "Time #1 ao vivo: 1 rodando · 1 em ferramenta · 1 na fila · 1 concluído. ↑↓ seleciona · Enter expande · c cancela.");
        } else {
            state.panel = Panel::Chat;
            state.push_message(
                Author::User,
                "/team revisar o projeto AORYU e corrigir o login",
            );
            state.push_message(Author::Agent, "Time #1 iniciado: architect ✓, developer e tester trabalhando, code-reviewer na fila. Acompanhe em F4 (Agentes) — cartões ao vivo aqui no chat.");
        }
    }
    if kind == "theme" {
        state.theme = theme::MIDNIGHT;
        state.no_color = false;
        state.push_message(Author::System, "Tema midnight ativo (/theme <nome> troca na hora). Diff e busca usam a paleta do tema.");
    }
}

/// Abre `$VISUAL`/`$EDITOR` (fallback `vi`/`notepad`) num arquivo temporário
/// com o texto do composer. Suspende raw mode + alternate screen enquanto o
/// editor roda e restaura tudo ao sair.
fn run_external_editor(original: &str) -> std::result::Result<String, String> {
    let editor = std::env::var("VISUAL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("EDITOR")
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "notepad".to_string()
            } else {
                "vi".to_string()
            }
        });
    let mut tmp = std::env::temp_dir();
    tmp.push(format!("aoryu-prompt-{}.txt", std::process::id()));
    std::fs::write(&tmp, original).map_err(|e| format!("nao consegui escrever temporario: {e}"))?;
    let _ = disable_raw_mode();
    let mut out = io::stdout();
    let _ = execute!(
        out,
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    );
    let parts: Vec<&str> = editor.split_whitespace().collect();
    let (prog, pre_args) = if parts.is_empty() {
        ("vi", Vec::new())
    } else {
        (parts[0], parts[1..].to_vec())
    };
    let status = std::process::Command::new(prog)
        .args(&pre_args)
        .arg(&tmp)
        .status();
    let _ = execute!(
        out,
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    );
    let _ = enable_raw_mode();
    let result = match status {
        Ok(st) if st.success() => std::fs::read_to_string(&tmp)
            .map(|t| t.trim_end_matches(['\n', '\r']).to_string())
            .map_err(|e| format!("nao consegui ler o temporario: {e}")),
        Ok(st) => Err(format!("editor {prog} saiu com codigo {st}")),
        Err(e) => Err(format!("nao consegui abrir o editor '{prog}': {e}")),
    };
    let _ = std::fs::remove_file(&tmp);
    result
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
    // Redraw sob demanda (F2): só redesenha quando algo muda ou a animação
    // está ativa (boot, task rodando, notificações vivas). Parado = 0 draws/s.
    let mut dirty = true;
    let mut last_draw = Instant::now();
    loop {
        if state.show_boot && state.boot_started.elapsed() > boot_dur {
            state.show_boot = false;
            state.dragon_state = DragonState::Watching;
            dirty = true;
        }
        // Drena eventos do motor sem bloquear; teto por tick evita starvation da UI.
        if let Some(rx) = ev_rx.as_mut() {
            for _ in 0..2000 {
                match rx.try_recv() {
                    Ok(ev) => {
                        state.handle_event(ev);
                        dirty = true;
                    }
                    Err(_) => break,
                }
            }
        }
        // Editor externo (Ctrl+G / /editor): roda na thread da UI com a
        // alternate screen suspensa; o texto volta para o composer.
        if state.editor_pending {
            state.editor_pending = false;
            let original = state.input.clone();
            match run_external_editor(&original) {
                Ok(text) => {
                    if text.trim().is_empty() {
                        state.push_message(
                            Author::System,
                            "Editor externo: texto vazio mantido no composer.",
                        );
                    } else {
                        state.set_input(text);
                        state.push_message(
                            Author::System,
                            "Texto do editor externo aplicado ao composer (Enter envia).",
                        );
                    }
                }
                Err(e) => {
                    state.push_message(Author::Alert, format!("Editor externo falhou: {e}"));
                }
            }
            dirty = true;
        }
        if state.quit {
            break;
        }
        let animating = state.config.interface.animations
            && !state.config.interface.reduced_motion
            && (state.show_boot
                || state.active.is_some()
                || !state.notifications.is_empty()
                || state.agent_runs.iter().any(|r| !r.is_terminal()));
        let frame_due = animating && last_draw.elapsed() >= tick_dur;
        if dirty || frame_due {
            terminal.draw(|f| draw(f, state))?;
            dirty = false;
            last_draw = Instant::now();
        }

        if event::poll(tick_dur)? {
            // Drena a rajada de eventos que chegou junta. Uma colagem sem
            // bracketed paste (conhost antigo) chega como varias teclas
            // seguidas; ela precisa virar um texto unico, nao varios envios.
            let mut batch: Vec<Event> = vec![event::read()?];
            while batch.len() < 8192 && event::poll(Duration::from_millis(8)).unwrap_or(false) {
                batch.push(event::read()?);
            }
            dirty = true;
            // Qualquer tecla pula a tela de abertura (não espera o tempo fixo).
            if state.show_boot && batch.iter().any(|e| matches!(e, Event::Key(_))) {
                state.show_boot = false;
                state.dragon_state = DragonState::Watching;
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
                            if key.modifiers.contains(KeyModifiers::CONTROL)
                                && key.code == KeyCode::Char('c')
                            {
                                // Ctrl+C seguro: com task rodando, cancela a task
                                // (não sai). Ocioso: 1º toque arma a saída por 2 s,
                                // 2º toque dentro da janela sai. Nunca perde trabalho
                                // por um toque acidental.
                                if state.active.is_some() {
                                    state.cancel_active();
                                    state.push_message(
                                        Author::System,
                                        "Task cancelada (Ctrl+C). Ctrl+C de novo para sair.",
                                    );
                                    state.exit_armed_at = Some(Instant::now());
                                } else if state
                                    .exit_armed_at
                                    .map(|t| t.elapsed() < Duration::from_secs(2))
                                    .unwrap_or(false)
                                {
                                    state.quit = true;
                                    break;
                                } else {
                                    state.exit_armed_at = Some(Instant::now());
                                    state.push_message(
                                        Author::System,
                                        "Ctrl+C de novo em 2 s para sair (ou /quit).",
                                    );
                                }
                                continue;
                            }
                            if key.modifiers.contains(KeyModifiers::CONTROL)
                                && (key.code == KeyCode::Char('o')
                                    || key.code == KeyCode::Char('O'))
                            {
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
                            MouseEventKind::Down(MouseButton::Left) => {
                                handle_click(state, mouse.column, mouse.row)
                            }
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
                if k.modifiers.contains(KeyModifiers::CONTROL)
                    || k.modifiers.contains(KeyModifiers::ALT)
                {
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
            Event::Paste(_)
            | Event::Mouse(_)
            | Event::Resize(_, _)
            | Event::FocusGained
            | Event::FocusLost => return None,
        }
    }
    // Colagem em rajada: texto+Enter no mesmo batch N?O deve submeter.
    // Heur?stica: Enter sozinho = submit normal; texto+newline em batch de rajada = paste.
    let has_text = out.chars().any(|c| c != '\n' && c != '\r');
    let char_count = out.chars().filter(|c| *c != '\n' && *c != '\r').count();
    let looks_like_paste =
        newlines >= 2 || chars_after_newline > 0 || (newlines >= 1 && char_count > 2);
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
        ("New Session", "Nova sessão", "/new"),
        ("Model Status", "Status de modelos", "/models"),
        (
            "Load Qwen3.5 GGUF",
            "Carregar modelo local padrão",
            "/load Qwen3.5-9B-Q4_K_M.gguf",
        ),
        ("Doctor", "Diagnóstico", "/doctor"),
        ("Export Chat", "Exportar conversa", "/export"),
        ("Toggle Sidebar", "Mostrar/ocultar sidebar", "/sidebar"),
        ("Toggle Compact", "Modo compacto", "/compact-ui"),
        ("MCP Servers", "Painel MCP (F10)", "/mcp"),
        ("Run Team", "Time de agentes em paralelo", "/team "),
        ("Agents Live", "Agentes ao vivo", "/panel agents"),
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

fn palette_filtered(query: &str) -> Vec<(String, String, String)> {
    let q = query.trim().to_lowercase();
    palette_actions()
        .into_iter()
        .filter(|(name, desc, _)| {
            q.is_empty()
                || fuzzy_match(&q, &name.to_lowercase())
                || fuzzy_match(&q, &desc.to_lowercase())
        })
        .map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string()))
        .collect()
}

fn handle_key(state: &mut TuiState, code: KeyCode, modifiers: KeyModifiers) {
    // Caixa de permissão inline tem prioridade total sobre o input:
    // y/Enter = permitir uma vez · a = sempre permitir · n/Esc = negar.
    if state.pending_approval.is_some() {
        match code {
            KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                state.answer_approval(ApprovalDecision::Once);
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                state.answer_approval(ApprovalDecision::Always);
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                state.answer_approval(ApprovalDecision::Deny);
            }
            _ => {}
        }
        return;
    }
    // Command palette
    if state.palette_open {
        match code {
            KeyCode::Esc => {
                state.palette_open = false;
                state.palette_query.clear();
                state.palette_selected = 0;
                return;
            }
            KeyCode::Up => {
                state.palette_selected = state.palette_selected.saturating_sub(1);
                return;
            }
            KeyCode::Down => {
                let n = palette_filtered(&state.palette_query).len();
                if n > 0 {
                    state.palette_selected = (state.palette_selected + 1).min(n - 1);
                }
                return;
            }
            KeyCode::Backspace => {
                state.palette_query.pop();
                state.palette_selected = 0;
                return;
            }
            KeyCode::Enter => {
                let items = palette_filtered(&state.palette_query);
                if let Some((_, _, cmd)) = items.get(state.palette_selected) {
                    let cmd = cmd.clone();
                    state.palette_open = false;
                    state.palette_query.clear();
                    state.palette_selected = 0;
                    // execute
                    if cmd.starts_with('/') {
                        state.execute_slash(&cmd);
                    } else {
                        state.submit_prompt(cmd);
                    }
                }
                return;
            }
            KeyCode::Char(c) => {
                if modifiers.contains(KeyModifiers::CONTROL) {
                    // allow ctrl combos below
                } else {
                    state.palette_query.push(c);
                    state.palette_selected = 0;
                    return;
                }
            }
            _ => {}
        }
    }
    // History reverse search (Ctrl+R)
    if state.history_search {
        match code {
            KeyCode::Esc => {
                state.history_search = false;
                state.history_search_query.clear();
                state.history_search_selected = 0;
                return;
            }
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
                if n > 0 {
                    state.history_search_selected = (state.history_search_selected + 1).min(n - 1);
                }
                return;
            }
            KeyCode::Down => {
                state.history_search_selected = state.history_search_selected.saturating_sub(1);
                return;
            }
            KeyCode::Backspace => {
                state.history_search_query.pop();
                state.history_search_selected = 0;
                return;
            }
            KeyCode::Char(c) => {
                if modifiers.contains(KeyModifiers::CONTROL) {
                    // allow ctrl combos
                } else {
                    state.history_search_query.push(c);
                    state.history_search_selected = 0;
                    return;
                }
            }
            _ => {}
        }
    }

    // Busca na conversa (Ctrl+F): query + Enter/F3 próximo, Shift+F3 anterior.
    if state.find_open {
        let is_ctrl = modifiers.contains(KeyModifiers::CONTROL);
        match code {
            KeyCode::Esc => {
                state.find_open = false;
                state.find_status.clear();
                return;
            }
            KeyCode::Enter => {
                if is_ctrl {
                    state.input_newline();
                } else {
                    state.find_next();
                    state.find_scroll_to_current();
                }
                return;
            }
            KeyCode::F(3) => {
                if modifiers.contains(KeyModifiers::SHIFT) {
                    state.find_prev();
                } else {
                    state.find_next();
                }
                state.find_scroll_to_current();
                return;
            }
            KeyCode::Backspace => {
                state.find_query.pop();
                state.find_current = 0;
                let n = state.find_matches().len();
                state.find_status = if n == 0 {
                    "sem ocorrências".to_string()
                } else {
                    format!("1/{n}")
                };
                state.find_scroll_to_current();
                return;
            }
            KeyCode::Char(c) if !is_ctrl && !modifiers.contains(KeyModifiers::ALT) => {
                state.find_query.push(c);
                state.find_current = 0;
                let n = state.find_matches().len();
                state.find_status = if n == 0 {
                    "sem ocorrências".to_string()
                } else {
                    format!("1/{n}")
                };
                state.find_scroll_to_current();
                return;
            }
            _ => {
                if !is_ctrl {
                    return;
                }
            }
        }
    }

    // Global shortcuts
    if modifiers.contains(KeyModifiers::CONTROL) {
        match code {
            KeyCode::Char('k') | KeyCode::Char('K') | KeyCode::Char('p') | KeyCode::Char('P') => {
                state.palette_open = !state.palette_open;
                state.palette_query.clear();
                state.palette_selected = 0;
                return;
            }
            KeyCode::Char('b') => {
                state.show_sidebar = !state.show_sidebar;
                state.persist_interface();
                return;
            }
            KeyCode::Char('l') => {
                state.panel = Panel::Chat;
                state.set_input(String::new());
                return;
            }
            KeyCode::Char('n') => {
                state.execute_slash("/new");
                return;
            }
            KeyCode::Char('f') | KeyCode::Char('F') => {
                state.find_open = !state.find_open;
                state.panel = Panel::Chat;
                if state.find_open {
                    state.find_current = 0;
                    let n = state.find_matches().len();
                    state.find_status = if state.find_query.trim().is_empty() {
                        "digite para buscar na conversa".to_string()
                    } else if n == 0 {
                        "sem ocorrências".to_string()
                    } else {
                        format!("1/{n}")
                    };
                    state.find_scroll_to_current();
                } else {
                    state.find_status.clear();
                }
                return;
            }
            KeyCode::Char('g') | KeyCode::Char('G') => {
                state.open_external_editor();
                return;
            }
            KeyCode::Char('j') | KeyCode::Char('J') => {
                state.input_newline();
                state.last_was_kill = false;
                return;
            }
            KeyCode::Char('u') | KeyCode::Char('U') => {
                state.input_kill_to_start();
                return;
            }
            KeyCode::Char('w') | KeyCode::Char('W') => {
                state.input_kill_word_back();
                return;
            }
            KeyCode::Char('y') => {
                state.input_yank();
                return;
            }
            KeyCode::Tab => {
                state.switch_session_tab(true);
                return;
            }
            KeyCode::BackTab => {
                state.switch_session_tab(false);
                return;
            }
            KeyCode::Char('z') => {
                state.undo_last_file_change();
                return;
            }
            KeyCode::Char('r') => {
                state.history_search = !state.history_search;
                if state.history_search {
                    state.history_search_query.clear();
                    state.history_search_selected = 0;
                    state.push_message(
                        Author::System,
                        "Busca no histórico: digite para filtrar, Enter seleciona, Esc cancela.",
                    );
                } else {
                    state.history_search_selected = 0;
                }
                return;
            }
            _ => {}
        }
    }
    // Ctrl+Shift shortcuts
    if modifiers.contains(KeyModifiers::CONTROL) && modifiers.contains(KeyModifiers::SHIFT) {
        match code {
            KeyCode::Char('t') => {
                state.reopen_cancelled_task();
                return;
            }
            KeyCode::Char('z') => {
                state.undo_last_file_change();
                return;
            }
            _ => {}
        }
    }
    if code == KeyCode::F(1) && !modifiers.contains(KeyModifiers::CONTROL) {
        // F1 handled below too, but keep help
    }

    // Alt+K: corta do cursor até o fim da linha (kill-ring). Ctrl+K segue palette.
    if modifiers.contains(KeyModifiers::ALT) {
        match code {
            KeyCode::Char('k') | KeyCode::Char('K') => {
                state.input_kill_to_end();
                return;
            }
            KeyCode::Char('y') | KeyCode::Char('Y') => {
                state.input_yank();
                return;
            }
            _ => {}
        }
    }
    // Ctrl+Shift+Tab chega como BackTab com SHIFT|CONTROL (tratado no global acima);
    // Shift+Tab isolado volta uma sessão quando não há popup.
    if code == KeyCode::BackTab
        && modifiers.contains(KeyModifiers::SHIFT)
        && !modifiers.contains(KeyModifiers::CONTROL)
    {
        state.switch_session_tab(false);
        return;
    }

    // Painel Agents: ↑/↓ seleciona · Enter expande · c cancela o selecionado.
    if state.panel == Panel::Agents && state.pending_approval.is_none() {
        match code {
            KeyCode::Up => {
                state.agent_selected = state.agent_selected.saturating_sub(1);
                return;
            }
            KeyCode::Down => {
                if !state.agent_runs.is_empty() {
                    state.agent_selected =
                        (state.agent_selected + 1).min(state.agent_runs.len() - 1);
                }
                return;
            }
            KeyCode::Enter => {
                if let Some(r) = state.agent_runs.get(state.agent_selected) {
                    let rid = r.run_id.clone();
                    state.agent_expanded = if state.agent_expanded.as_deref() == Some(rid.as_str())
                    {
                        None
                    } else {
                        Some(rid)
                    };
                }
                return;
            }
            KeyCode::Char('c') | KeyCode::Char('C') => {
                if let Some(r) = state.agent_runs.get(state.agent_selected) {
                    let rid = r.run_id.clone();
                    if let Some(tx) = &state.commands_tx {
                        let _ = tx.send(UiCommand::CancelAgent {
                            run_id: rid.clone(),
                        });
                    }
                    state.push_message(
                        Author::System,
                        format!("Cancelamento solicitado para {rid}."),
                    );
                }
                return;
            }
            _ => {}
        }
    }
    let items = popup_items(state);
    match code {
        KeyCode::Esc => {
            if state.find_open {
                state.find_open = false;
                state.find_status.clear();
            } else if state.modal.is_some() {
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
        KeyCode::F(10) => state.panel = Panel::Mcp,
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
                let _ = state.push_message(
                    Author::System,
                    format!("Modo do agente alterado para: {}", state.mode),
                );
            }
        }
        KeyCode::Up => {
            if !items.is_empty() {
                // Seta para cima navega a lista de comandos (com rolagem na renderização).
                state.popup_selected = state.popup_selected.saturating_sub(1);
            } else if state.input.contains('\n') {
                state.input_move_up_line();
            } else {
                state.history_prev();
            }
        }
        KeyCode::Down => {
            if !items.is_empty() {
                let max_idx = items.len().saturating_sub(1);
                state.popup_selected = (state.popup_selected + 1).min(max_idx);
            } else if state.input.contains('\n') {
                state.input_move_down_line();
            } else {
                state.history_next();
            }
        }
        KeyCode::Backspace => state.input_backspace(),
        KeyCode::Char(c) => {
            state.last_was_kill = false;
            state.input_insert_char(c);
        }
        KeyCode::Enter => {
            if state.modal.is_some() {
                state.close_modal();
                return;
            }
            // Ctrl+Enter / Shift+Enter = nova linha no composer (não envia).
            if modifiers.contains(KeyModifiers::CONTROL) || modifiers.contains(KeyModifiers::SHIFT)
            {
                state.input_newline();
                state.last_was_kill = false;
                return;
            }
            let alt_enter = modifiers.contains(KeyModifiers::ALT);
            let text = state.input.trim().to_string();
            if text.is_empty() {
                return;
            }
            // !cmd explícito: shell imediato (nunca vira prompt do agente).
            if let Some(cmd) = text.strip_prefix('!') {
                if !cmd.trim().is_empty() {
                    state.set_input(String::new());
                    state.steering_focus = false;
                    state.run_shell(cmd);
                    return;
                }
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
            } else if alt_enter && state.active.is_some() {
                // Alt+Enter com task ativa: enfileira sem interromper.
                state.submit_prompt(text);
            } else if state.active.is_some() && state.steering_focus {
                state.steer(text);
            } else if state.active.is_some() {
                // Enter com task ativa direciona (steer) em vez de enfileirar.
                state.steer(text);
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
            Some(rect) => {
                col >= rect.x
                    && col < rect.x + rect.width
                    && row >= rect.y
                    && row < rect.y + rect.height
            }
            None => false,
        }
    };
    // Clique em tool no chat: expande/recolhe para ver detalhes em tempo real.
    for (rect, tool_idx) in &state.tool_hitboxes {
        if col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height
        {
            if let Some(a) = &mut state.active {
                if let Some(t) = a.tools.get_mut(*tool_idx) {
                    t.expanded = !t.expanded;
                }
            }
            return;
        }
    }
    // Faixa ao vivo dos agentes: clique abre o painel Agents.
    if inside(state.agents_strip_rect) {
        state.panel = Panel::Agents;
        state.scroll_back = 0;
        return;
    }
    // Abas de sessão do header (clique troca; botão + abre sessão nova).
    let mut clicked_tab: Option<usize> = None;
    for (idx, rect) in &state.session_tab_rects {
        if col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height
        {
            clicked_tab = Some(*idx);
            break;
        }
    }
    if let Some(idx) = clicked_tab {
        if idx == usize::MAX {
            state.open_new_tab();
        } else {
            state.switch_to_session_index(idx);
        }
        return;
    }
    // Popup de comandos: clique completa o item clicado.
    if let Some(rect) = state.popup_rect {
        if col >= rect.x
            && col < rect.x + rect.width
            && row > rect.y
            && row + 1 < rect.y + rect.height
        {
            let idx_in_list = (row - rect.y - 1) as usize;
            if let Some(&cmd_idx) = state.popup_indices.get(idx_in_list) {
                state.set_input(complete_command(
                    cmd_idx,
                    !SLASH_COMMANDS[cmd_idx].args.is_empty(),
                ));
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
        if col >= rect.x && col < rect.x + rect.width && row >= rect.y && row < rect.y + rect.height
        {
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
    state.session_tab_rects.clear();
    state.agents_strip_rect = None;
    state.popup_indices.clear();
    if state.show_boot {
        draw_boot(f, state, size);
        return;
    }

    // Layout adaptativo (sidebar opcional + status bar).
    let show_side = state.show_sidebar && size.width >= 90 && !state.compact_mode;
    let (main_chunks, side) = if show_side && size.width >= 120 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(60), Constraint::Length(38)])
            .split(size);
        (cols[0], Some(cols[1]))
    } else if show_side {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(40), Constraint::Length(30)])
            .split(size);
        (cols[0], Some(cols[1]))
    } else {
        (size, None)
    };

    // Altura do composer: cresce com as linhas do prompt (multilinha), teto 7.
    let input_lines = state.input.matches('\n').count() + 1;
    let input_h = (input_lines as u16 + 2).min(7).max(3);
    let has_agents = !state.agent_runs.is_empty();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(if has_agents { 1 } else { 0 }),
            Constraint::Min(5),
            Constraint::Length(input_h),
            Constraint::Length(1),
        ])
        .split(main_chunks);
    let (header_row, agents_row, body_row, input_row, status_row) =
        (rows[0], rows[1], rows[2], rows[3], rows[4]);

    // Header: abas das sessões abertas (estilo OpenCode) + botão + à direita.
    // Os painéis NÃO ficam mais aqui: F1-F10, /panel e Ctrl+K abrem cada um.
    {
        let width = header_row.width as usize;
        let plus_w = 3usize;
        let avail = width.saturating_sub(plus_w);
        let current_id = state.current_session_id.clone();
        let mut tabs: Vec<(Option<usize>, String, bool)> = Vec::new();
        if state.known_sessions.is_empty() {
            tabs.push((None, state.current_tab_title(), true));
        } else {
            for (idx, info) in state.known_sessions.iter().enumerate() {
                let active = match &current_id {
                    Some(id) => &info.id == id,
                    None => idx == state.active_session_tab,
                };
                tabs.push((Some(idx), info.title.clone(), active));
            }
            if current_id.is_none() && !tabs.iter().any(|t| t.2) {
                tabs.insert(0, (None, "Nova sessão".to_string(), true));
            }
        }
        // Garante a aba ativa visível: quando o espaço acaba, as inativas
        // mais antigas somem primeiro (a ativa nunca é cortada no meio).
        // Todas as abas ficam visíveis: a ativa inteira, as outras com
        // truncamento justo proporcional ao espaço disponível.
        let active_pos = tabs.iter().position(|t| t.2).unwrap_or(0);
        let titles: Vec<String> = tabs.iter().map(|t| t.1.clone()).collect();
        let widths = session_tab_widths(&titles, active_pos, avail);
        let mut spans: Vec<Span> = Vec::new();
        let mut used = 0usize;
        for (ti, (idx, title, active)) in tabs.iter().enumerate() {
            let w = widths.get(ti).copied().unwrap_or(0);
            if w == 0 {
                continue;
            }
            let inner = w.saturating_sub(2);
            let t = ellipsize(title, inner);
            let style = if *active {
                Style::default()
                    .fg(th(state, theme::EMERALD))
                    .bg(theme::c(state.theme.diff_add_bg, state.no_color))
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
                    .fg(th(state, theme::WARM_GRAY))
                    .bg(th(state, theme::INK))
            };
            let pad = w.saturating_sub(t.chars().count() + 2);
            spans.push(Span::styled(format!(" {t}{} ", " ".repeat(pad)), style));
            if let Some(i) = idx {
                state.session_tab_rects.push((
                    *i,
                    Rect {
                        x: header_row.x + used as u16,
                        y: header_row.y,
                        width: w as u16,
                        height: 1,
                    },
                ));
            }
            used += w;
            if used < avail {
                spans.push(Span::styled(
                    " ".to_string(),
                    Style::default().bg(th(state, theme::INK)),
                ));
                used += 1;
            }
        }
        if used < avail {
            spans.push(Span::styled(
                " ".repeat(avail - used),
                Style::default().bg(th(state, theme::INK)),
            ));
        }
        spans.push(Span::styled(
            " + ",
            Style::default()
                .fg(th(state, theme::ICE))
                .bg(th(state, theme::INK))
                .add_modifier(Modifier::BOLD),
        ));
        state.session_tab_rects.push((
            usize::MAX,
            Rect {
                x: header_row.x + width.saturating_sub(plus_w) as u16,
                y: header_row.y,
                width: plus_w as u16,
                height: 1,
            },
        ));
        let header =
            Paragraph::new(Line::from(spans)).style(Style::default().bg(th(state, theme::INK)));
        f.render_widget(header, header_row);
    }

    // Faixa ao vivo dos agentes (sempre visível quando o time já rodou):
    // spinner + quem está rodando, em que etapa e com qual ferramenta.
    if has_agents {
        state.agents_strip_rect = Some(agents_row);
        let strip = Paragraph::new(agents_strip_line(state, agents_row.width as usize))
            .style(Style::default().bg(th(state, theme::INK)));
        f.render_widget(strip, agents_row);
    }

    // Painel principal por aba.
    let inner_w = body_row.width.saturating_sub(2) as usize;
    match state.panel {
        Panel::Chat => {
            let (lines, total, tool_map) = chat_lines(state, inner_w.max(10));
            let inner_h = body_row.height.saturating_sub(2) as usize;
            let scroll = if state.follow {
                total.saturating_sub(inner_h)
            } else {
                total
                    .saturating_sub(inner_h)
                    .saturating_sub(state.scroll_back)
            };
            let chat_inner = Rect {
                x: body_row.x + 1,
                y: body_row.y + 1,
                width: body_row.width.saturating_sub(2),
                height: body_row.height.saturating_sub(2),
            };
            for (line_idx, tool_idx) in tool_map {
                if line_idx >= scroll && line_idx < scroll + inner_h {
                    let screen_y = chat_inner.y + (line_idx - scroll) as u16;
                    if screen_y < chat_inner.y + chat_inner.height {
                        state.tool_hitboxes.push((
                            Rect {
                                x: chat_inner.x,
                                y: screen_y,
                                width: chat_inner.width,
                                height: 1,
                            },
                            tool_idx,
                        ));
                    }
                }
            }
            let title = if state.find_open {
                format!(
                    " Chat · busca: '{}' {} (Enter/F3 próximo · Esc fecha) ",
                    state.find_query, state.find_status
                )
            } else if state.show_thinking {
                " Chat (Ctrl+O oculta pensamento) ".to_string()
            } else {
                " Chat (clique tool p/ expandir • Ctrl+O pensamento) ".to_string()
            };
            let body = Paragraph::new(lines)
                .block(
                    Block::default()
                        .title(title)
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(th(state, theme::DEEP))),
                )
                .wrap(Wrap { trim: false })
                .scroll((scroll as u16, 0));
            f.render_widget(body, body_row);
        }
        _ => {
            let lines = match state.panel {
                Panel::Providers => providers_lines(state),
                Panel::Models => models_lines(state),
                Panel::Agents => agents_lines(state),
                Panel::Runs => runs_lines(state),
                Panel::System => system_lines(state),
                Panel::Logs => logs_lines(state),
                Panel::Changes => changes_lines(state),
                Panel::Mcp => mcp_lines(state),
                Panel::Chat => unreachable!(),
            };
            let title = format!(" {} ", state.panel.label());
            let body = Paragraph::new(lines)
                .block(
                    Block::default()
                        .title(title)
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(th(state, theme::DEEP))),
                )
                .wrap(Wrap { trim: false })
                .scroll((state.scroll_back.min(2000) as u16, 0));
            f.render_widget(body, body_row);
        }
    }

    // Status bar inferior (Fase 1).
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|p| p.file_name().map(|s| s.to_string_lossy().to_string()))
        .unwrap_or_else(|| ".".into());
    let sess = state
        .current_session_id
        .as_deref()
        .map(|id| &id[..8.min(id.len())])
        .unwrap_or("nova");
    let tools_info = if let Some(a) = &state.active {
        match a.tools.last() {
            Some(t) => format!(
                " | {}",
                sanitize_line(&tool_human_label(&t.tool, &t.detail), 36)
            ),
            None => String::new(),
        }
    } else {
        String::new()
    };
    let req_info = match (state.last_input_tokens, state.last_output_tokens) {
        (Some(i), Some(o)) => format!(" · req {}in+{}out", compact_num(i), compact_num(o)),
        (Some(i), None) => format!(" · req {}in", compact_num(i)),
        _ => String::new(),
    };
    let sidebar = if state.show_sidebar {
        "sidebar:on"
    } else {
        "sidebar:off"
    };
    let status_full = format!(
        " {} [{}] | {} | sess:{} | {} | ctx:{} | {}{} | F1-F10 painéis  Ctrl+K palette  Ctrl+B sidebar ",
        state.mode,
        state.dragon_state.label(),
        state.model_label,
        sess,
        cwd,
        state.context_label(),
        sidebar,
        tools_info
    );
    let status_full = format!("{status_full}{req_info}");
    let status_compact = format!(
        " {} [{}] | {} | sess:{} | ctx:{}{} | {} ",
        state.mode,
        state.dragon_state.label(),
        state.model_label,
        sess,
        state.context_label(),
        req_info,
        sidebar
    );
    let status = if status_row.width as usize >= status_full.chars().count() {
        status_full
    } else {
        status_compact
    };
    let status_widget = Paragraph::new(Line::from(Span::styled(
        status,
        Style::default()
            .fg(th(state, theme::ICE))
            .bg(th(state, theme::INK)),
    )))
    .style(Style::default().bg(th(state, theme::INK)));
    f.render_widget(status_widget, status_row);

    // Popup de comandos slash (acima do input, clicável e com rolagem).
    let items = popup_items(state);
    if !items.is_empty() {
        let list_h = items.len().min(POPUP_MAX_ROWS);
        let selected = state.popup_selected.min(items.len() - 1);
        // Janela de rolagem: mantém o item selecionado sempre visível.
        let start = if selected >= list_h {
            selected + 1 - list_h
        } else {
            0
        };
        let height = (list_h + 2) as u16;
        let width = input_row.width.min(74).max(20);
        let x = input_row.x;
        let y = input_row.y.saturating_sub(height).max(body_row.y);
        let avail = input_row.y.saturating_sub(y);
        let area = Rect {
            x,
            y,
            width,
            height: height.min(avail),
        };
        if area.height >= 3 {
            f.render_widget(Clear, area);
            let mut plines: Vec<Line> = Vec::new();
            let shown = (area.height as usize).saturating_sub(2).min(list_h);
            for (vi, &idx) in items.iter().skip(start).take(shown).enumerate() {
                let c = &SLASH_COMMANDS[idx];
                let style = if start + vi == selected {
                    Style::default()
                        .fg(th(state, theme::INK))
                        .bg(th(state, theme::CYAN))
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(th(state, theme::ICE))
                };
                let text = if c.args.is_empty() {
                    format!(" {:<10} {}", c.name, c.description)
                } else {
                    format!(" {:<10} {:<22} {}", c.name, c.args, c.description)
                };
                plines.push(Line::from(Span::styled(text, style)));
            }
            let title = if items.len() > shown {
                format!(
                    " Comandos {}-{}/{} (Tab/clique · ↑↓ rola) ",
                    start + 1,
                    start + shown,
                    items.len()
                )
            } else {
                " Comandos (Tab/clique completa · ↑↓ seleciona) ".to_string()
            };
            let popup = Paragraph::new(plines).block(
                Block::default()
                    .title(title)
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(th(state, theme::ELECTRIC)))
                    .style(Style::default().bg(th(state, theme::INK))),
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
        " Prompt (Enter envia/steer · Alt+Enter fila · Ctrl+J nova linha · !shell · @arquivo#linhas · Ctrl+F busca · Ctrl+G editor · / comandos) ".to_string()
    };
    let inner = Block::default()
        .title(input_title.clone())
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if state.steering_focus {
            th(state, theme::CYAN)
        } else {
            th(state, theme::ELECTRIC)
        }))
        .inner(input_row);
    let text_w = (inner.width as usize).saturating_sub(2).max(1); // "> " + cursor
    let chars: Vec<char> = state.input.chars().collect();
    let total = chars.len();
    let cursor = state.input_cursor.min(total);
    state.input_cursor = cursor;
    let cur_style = Style::default()
        .fg(theme::c(state.theme.ink, state.no_color))
        .bg(theme::c(state.theme.cyan, state.no_color))
        .add_modifier(Modifier::BOLD);
    let base_style = Style::default().fg(theme::c(state.theme.ice, state.no_color));
    let multi = state.input.contains('\n');
    let input_lines_widget: Vec<Line> = if multi {
        // Multilinha: uma linha visual por linha lógica, cursor no char exato.
        let mut out: Vec<Line> = Vec::new();
        let mut idx = 0usize;
        for (li, logical) in state.input.split('\n').enumerate() {
            let prefix = if li == 0 { "> " } else { "  " };
            let mut spans: Vec<Span> = vec![Span::styled(
                prefix.to_string(),
                Style::default().fg(theme::c(state.theme.cyan, state.no_color)),
            )];
            let lchars: Vec<char> = logical.chars().collect();
            for (ci, ch) in lchars.iter().enumerate() {
                if idx == cursor {
                    spans.push(Span::styled(ch.to_string(), cur_style));
                } else {
                    spans.push(Span::styled(ch.to_string(), base_style));
                }
                idx += 1;
            }
            if idx == cursor {
                spans.push(Span::styled(" ".to_string(), cur_style));
            }
            idx += 1; // consome o '\n'
            out.push(Line::from(spans));
        }
        out
    } else {
        if cursor < state.input_scroll {
            state.input_scroll = cursor;
        }
        if cursor >= state.input_scroll + text_w {
            state.input_scroll = cursor + 1 - text_w;
        }
        let view_end = (state.input_scroll + text_w).min(total);
        let mut spans: Vec<Span> = vec![Span::styled(
            "> ",
            Style::default().fg(theme::c(state.theme.cyan, state.no_color)),
        )];
        for i in state.input_scroll..view_end {
            if i == cursor {
                spans.push(Span::styled(chars[i].to_string(), cur_style));
            } else {
                spans.push(Span::styled(chars[i].to_string(), base_style));
            }
        }
        if cursor >= view_end {
            spans.push(Span::styled(" ".to_string(), cur_style));
        }
        vec![Line::from(spans)]
    };
    let input_widget = Paragraph::new(input_lines_widget).block(
        Block::default()
            .title(input_title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(if state.steering_focus {
                theme::c(state.theme.cyan, state.no_color)
            } else {
                theme::c(state.theme.electric, state.no_color)
            })),
    );
    f.render_widget(input_widget, input_row);
    state.input_rect = Some(inner);

    // Lateral: dragão + motor + pensamento + contexto + arquivos.
    if let Some(side_rect) = side {
        let side_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(8),
                Constraint::Length(9),
                Constraint::Length(6),
                Constraint::Length(6),
                Constraint::Length(5),
                Constraint::Min(3),
            ])
            .split(side_rect);
        draw_dragon_box(f, state, side_rows[0]);
        draw_engine_box(f, state, side_rows[1]);
        draw_thinking_box(f, state, side_rows[2]);
        draw_context_box(f, state, side_rows[3]);
        draw_agents_box(f, state, side_rows[4]);
        draw_changes_box(f, state, side_rows[5]);
    }

    draw_palette(f, state);
    draw_notifications(f, state);
    draw_modal(f, state);
    draw_approval(f, state, input_row);
}

/// Caixa de permissão inline (F0): aparece sobre o composer enquanto uma
/// ferramenta destrutiva aguarda decisão. y/Enter uma vez · a sempre · n negar.
fn draw_approval(f: &mut Frame, state: &TuiState, anchor: Rect) {
    let Some(p) = &state.pending_approval else {
        return;
    };
    let preview_lines: Vec<&str> = p.preview.lines().take(6).collect();
    let body_h = (preview_lines.len() as u16).max(1);
    // Bordas (2) + título/preview + linha em branco + linha de botões.
    let height = body_h + 5;
    let width = anchor.width.min(84).max(30);
    let x = anchor.x;
    let y = anchor.y.saturating_sub(height).max(0);
    let area = Rect {
        x,
        y,
        width,
        height: height.min(anchor.y),
    };
    if area.height < 4 {
        return;
    }
    f.render_widget(Clear, area);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(vec![
        Span::styled(
            " Permissão necessária  ",
            Style::default()
                .fg(th(state, theme::AMBER))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{} ", p.tool),
            Style::default()
                .fg(th(state, theme::CYAN))
                .add_modifier(Modifier::BOLD),
        ),
    ]));
    for l in &preview_lines {
        lines.push(Line::from(Span::styled(
            format!(" {l}"),
            Style::default().fg(th(state, theme::WARM_GRAY)),
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled(
            " [y] ",
            Style::default()
                .fg(th(state, theme::INK))
                .bg(th(state, theme::EMERALD))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            " permitir uma vez   ",
            Style::default().fg(th(state, theme::ICE)),
        ),
        Span::styled(
            " [a] ",
            Style::default()
                .fg(th(state, theme::INK))
                .bg(th(state, theme::CYAN))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            " sempre nesta sessão   ",
            Style::default().fg(th(state, theme::ICE)),
        ),
        Span::styled(
            " [n] ",
            Style::default()
                .fg(th(state, theme::INK))
                .bg(th(state, theme::AMBER))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" negar", Style::default().fg(th(state, theme::ICE))),
    ]));
    let widget = Paragraph::new(lines)
        .block(
            Block::default()
                .title(" Aprovar ação? ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(th(state, theme::AMBER)))
                .style(Style::default().bg(th(state, theme::INK))),
        )
        .wrap(Wrap { trim: false });
    f.render_widget(widget, area);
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
    if !state.palette_open {
        return;
    }
    let area = f.area();
    let w = area.width.saturating_sub(10).min(80);
    let h = area.height.saturating_sub(6).min(18);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + 2;
    let rect = Rect {
        x,
        y,
        width: w,
        height: h,
    };
    f.render_widget(Clear, rect);
    let items = palette_filtered(&state.palette_query);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        format!("> {}", state.palette_query),
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        "─".repeat(w.saturating_sub(2) as usize),
        Style::default().fg(th(state, theme::DEEP)),
    )));
    let max = (h as usize).saturating_sub(4);
    for (i, (name, desc, _cmd)) in items.iter().take(max).enumerate() {
        let style = if i == state.palette_selected {
            Style::default()
                .fg(th(state, theme::INK))
                .bg(th(state, theme::CYAN))
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(th(state, theme::ICE))
        };
        lines.push(Line::from(Span::styled(
            format!(" {:<24} {}", name, desc),
            style,
        )));
    }
    if items.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (sem resultados)",
            Style::default().fg(th(state, theme::DIM)),
        )));
    }
    let block = Block::default()
        .title(" Command Palette (Ctrl+K / Esc) ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(th(state, theme::ELECTRIC)))
        .style(Style::default().bg(th(state, theme::INK)));
    f.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        rect,
    );
}
fn draw_notifications(f: &mut Frame, state: &mut TuiState) {
    state.prune_notifications();
    if state.notifications.is_empty() {
        return;
    }
    let width = 52u16.min(f.area().width.saturating_sub(2));
    let mut y: u16 = 1;
    // render newest last, top stack
    let items: Vec<Notification> = state.notifications.iter().cloned().collect();
    for n in items.iter().rev().take(4) {
        let (color, label) = notify_style(n.level);
        let msg = format!("[{}] {}", label, n.text);
        let lines = (msg.chars().count() as u16 / width.saturating_sub(4).max(1)) + 1;
        let h = (lines + 2).clamp(3, 6);
        if y + h >= f.area().height.saturating_sub(2) {
            break;
        }
        let area = Rect {
            x: f.area().width.saturating_sub(width + 1),
            y,
            width,
            height: h,
        };
        f.render_widget(Clear, area);
        let p = Paragraph::new(msg).wrap(Wrap { trim: true }).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(color))
                .style(Style::default().bg(th(state, theme::INK))),
        );
        f.render_widget(p, area);
        y += h;
    }
}

fn draw_modal(f: &mut Frame, state: &TuiState) {
    let Some(modal) = &state.modal else {
        return;
    };
    let (color, label) = notify_style(modal.kind);
    let area = f.area();
    let w = area.width.saturating_sub(10).min(80).max(30);
    let h = 10u16.min(area.height.saturating_sub(4)).max(7);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    let rect = Rect {
        x,
        y,
        width: w,
        height: h,
    };
    f.render_widget(Clear, rect);
    let body = format!("{}\n\n[Enter/Esc] fechar", modal.body);
    let p = Paragraph::new(body).wrap(Wrap { trim: true }).block(
        Block::default()
            .title(format!(" {} — {} ", label, modal.title))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(color).add_modifier(Modifier::BOLD))
            .style(
                Style::default()
                    .bg(th(state, theme::INK))
                    .fg(th(state, theme::ICE)),
            ),
    );
    f.render_widget(p, rect);
}

fn draw_dragon_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let unicode = unicode_supported();
    let reduced = state.config.interface.reduced_motion || !state.config.interface.animations;
    let frame_lines = current_frame(state.dragon_state, unicode, state.boot_tick, reduced);
    let mut dragon_lines: Vec<Line> = frame_lines
        .iter()
        .map(|l| {
            Line::from(Span::styled(
                *l,
                Style::default().fg(th(state, theme::ELECTRIC)),
            ))
        })
        .collect();
    dragon_lines.push(Line::from(Span::styled(
        format!("  {}", state.dragon_state.label()),
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    let dragon = Paragraph::new(dragon_lines).block(
        Block::default()
            .title(" AORYU ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th(state, theme::DEEP))),
    );
    f.render_widget(dragon, area);
}

fn draw_engine_box(f: &mut Frame, state: &mut TuiState, area: Rect) {
    let reduced = state.config.interface.reduced_motion || !state.config.interface.animations;
    let unicode = unicode_supported();
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        format!(" Modelo: {}", sanitize_line(&state.model_label, 28)),
        Style::default().fg(th(state, theme::ICE)),
    )));
    if let Some(a) = &state.active {
        let spin = spinner_frame(state.boot_tick, unicode, reduced);
        lines.push(Line::from(vec![
            Span::styled(
                format!(" {spin} "),
                Style::default()
                    .fg(th(state, theme::CYAN))
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                sanitize_line(&a.stage, 30),
                Style::default()
                    .fg(th(state, theme::ELECTRIC))
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        let secs = a.started.elapsed().as_secs_f32();
        let out_tokens = a.streaming.chars().count() / 4;
        let tok_txt = match (state.last_input_tokens, state.last_output_tokens) {
            (Some(i), Some(o)) => format!(
                "{secs:.1}s · req {} in + {} out · modo {}",
                compact_num(i),
                compact_num(o),
                state.mode
            ),
            (Some(i), None) => format!(
                "{secs:.1}s · req {} in · modo {}",
                compact_num(i),
                state.mode
            ),
            _ => format!(
                "{secs:.1}s · ~{out_tokens} tok (est.) · modo {}",
                state.mode
            ),
        };
        lines.push(Line::from(Span::styled(
            format!(" {tok_txt}"),
            Style::default().fg(th(state, theme::DIM)),
        )));
        if let Some(t) = a.tools.last() {
            let (mark, color) = match t.status {
                ToolStatus::Running => ("⟳", th(state, theme::CYAN)),
                ToolStatus::Ok => ("✓", th(state, theme::ELECTRIC)),
                ToolStatus::Err => ("✗", th(state, theme::VIOLET)),
            };
            lines.push(Line::from(vec![
                Span::styled(format!(" {mark} "), Style::default().fg(color)),
                Span::styled(
                    sanitize_line(&tool_human_label(&t.tool, &t.detail), 34),
                    Style::default().fg(th(state, theme::ICE)),
                ),
            ]));
        }
        if !state.queue.is_empty() {
            lines.push(Line::from(Span::styled(
                format!(" fila: {} task(s)", state.queue.len()),
                Style::default().fg(th(state, theme::VIOLET)),
            )));
        }
    } else {
        let idle = if state.queue.is_empty() {
            " Ocioso — aguardando task"
        } else {
            " Próxima task da fila"
        };
        lines.push(Line::from(Span::styled(
            idle,
            Style::default().fg(th(state, theme::DIM)),
        )));
        if !state.queue.is_empty() {
            lines.push(Line::from(Span::styled(
                format!(" fila: {} task(s)", state.queue.len()),
                Style::default().fg(th(state, theme::VIOLET)),
            )));
        }
    }
    let block = Block::default()
        .title(" Motor ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(th(state, theme::DEEP)));
    let inner = block.inner(area);
    let p = Paragraph::new(lines).block(block);
    f.render_widget(p, area);
    // Botões clicáveis (quando há task ativa e espaço).
    if state.active.is_some() && inner.height >= 2 && inner.width >= 22 {
        let btn_y = inner.y + inner.height - 1;
        let half = inner.width / 2;
        let steer_rect = Rect {
            x: inner.x,
            y: btn_y,
            width: half,
            height: 1,
        };
        let cancel_rect = Rect {
            x: inner.x + half,
            y: btn_y,
            width: inner.width - half,
            height: 1,
        };
        let steer = Paragraph::new(Line::from(Span::styled(
            "[ Direcionar ]",
            Style::default()
                .fg(th(state, theme::CYAN))
                .add_modifier(Modifier::BOLD),
        )));
        let cancel = Paragraph::new(Line::from(Span::styled(
            " [ Cancelar ]",
            Style::default()
                .fg(th(state, theme::VIOLET))
                .add_modifier(Modifier::BOLD),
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
            Style::default()
                .fg(th(state, theme::DIM))
                .add_modifier(Modifier::ITALIC),
        )));
        if let Some(a) = &state.active {
            if !a.thinking.trim().is_empty() {
                let n = a.thinking.chars().count();
                lines.push(Line::from(Span::styled(
                    format!(" {n} chars recebidos"),
                    Style::default().fg(th(state, theme::DIM)),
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
                for l in tail
                    .lines()
                    .rev()
                    .take(8)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                {
                    lines.push(Line::from(Span::styled(
                        sanitize_line(l, 44),
                        Style::default()
                            .fg(th(state, theme::DIM))
                            .add_modifier(Modifier::ITALIC),
                    )));
                }
            }
            Some(_) => {
                lines.push(Line::from(Span::styled(
                    " aguardando racioc?nio...",
                    Style::default()
                        .fg(th(state, theme::DIM))
                        .add_modifier(Modifier::ITALIC),
                )));
            }
            None => {
                lines.push(Line::from(Span::styled(
                    " ?",
                    Style::default().fg(th(state, theme::DIM)),
                )));
            }
        }
    }
    let title = if state.show_thinking {
        " Pensamento (Ctrl+O oculta) "
    } else {
        " Pensamento "
    };
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(if state.show_thinking {
                th(state, theme::CYAN)
            } else {
                th(state, theme::DEEP)
            })),
    );
    f.render_widget(p, area);
}
fn draw_context_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let used = state.context_used_tokens();
    let real = state.last_input_tokens.is_some();
    let inner_w = area.width.saturating_sub(2) as usize;
    let mut lines: Vec<Line> = Vec::new();
    let pct_color = match state.context_percent() {
        80..=100 => th(state, theme::VIOLET),
        50..=79 => th(state, theme::CYAN),
        _ => th(state, theme::ELECTRIC),
    };
    match state.context_window {
        Some(w) if w > 0 => {
            let pct = state.context_percent();
            // barra larga adaptável (mín 8, máx 24) + percentual grande
            let bar_w = inner_w.saturating_sub(14).clamp(8, 24);
            let bar = context_bar(used, w, bar_w);
            lines.push(Line::from(vec![
                Span::styled(
                    format!(" {pct:>3}% "),
                    Style::default().fg(pct_color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(bar, Style::default().fg(pct_color)),
            ]));
            lines.push(Line::from(Span::styled(
                format!(
                    " {} / {} tok{}",
                    compact_num(used),
                    compact_num(w),
                    if real { "" } else { " (est.)" }
                ),
                Style::default().fg(th(state, theme::ICE)),
            )));
        }
        _ => {
            lines.push(Line::from(vec![
                Span::styled(
                    " ?% ",
                    Style::default()
                        .fg(th(state, theme::DIM))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} tok (janela ?)", compact_num(used)),
                    Style::default().fg(th(state, theme::ICE)),
                ),
            ]));
        }
    }
    // Última requisição (tokens reais) + acumulado da sessão
    match (state.last_input_tokens, state.last_output_tokens) {
        (Some(i), Some(o)) => lines.push(Line::from(Span::styled(
            format!(" req: {} in · {} out", compact_num(i), compact_num(o)),
            Style::default().fg(th(state, theme::DIM)),
        ))),
        (Some(i), None) => lines.push(Line::from(Span::styled(
            format!(" req: {} in · — out", compact_num(i)),
            Style::default().fg(th(state, theme::DIM)),
        ))),
        _ => lines.push(Line::from(Span::styled(
            " req: — (sem uso reportado)".to_string(),
            Style::default().fg(th(state, theme::DIM)),
        ))),
    }
    if state.usage_requests > 0 {
        lines.push(Line::from(Span::styled(
            format!(
                " sessão: {} req · {} tok",
                state.usage_requests,
                compact_num(state.session_input_tokens + state.session_output_tokens)
            ),
            Style::default().fg(th(state, theme::DIM)),
        )));
    }
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(" Contexto ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th(state, theme::DEEP))),
    );
    f.render_widget(p, area);
}

fn draw_changes_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let mut lines: Vec<Line> = Vec::new();
    if state.changed_files.is_empty() {
        lines.push(Line::from(Span::styled(
            " nenhum arquivo alterado ainda\n /diff abre o painel",
            Style::default().fg(th(state, theme::DIM)),
        )));
    } else {
        let total = state.changed_files.len();
        for (i, (path, kind)) in state.changed_files.iter().enumerate() {
            if i >= area.height.saturating_sub(3) as usize {
                lines.push(Line::from(Span::styled(
                    format!(" … +{} arquivo(s)", total - i),
                    Style::default().fg(th(state, theme::DIM)),
                )));
                break;
            }
            let color = match kind {
                FileChangeKind::Created => th(state, theme::CYAN),
                FileChangeKind::Modified => th(state, theme::ELECTRIC),
                FileChangeKind::Deleted => th(state, theme::VIOLET),
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!(" {} ", kind.mark()),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    sanitize_line(path, 30),
                    Style::default().fg(th(state, theme::ICE)),
                ),
            ]));
        }
    }
    let p = Paragraph::new(lines).block(
        Block::default()
            .title(" Arquivos (estilo git) ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th(state, theme::DEEP))),
    );
    f.render_widget(p, area);
}

/// Caixa lateral do time: agentes rodando agora (estilo OpenCode/Claude).
fn draw_agents_box(f: &mut Frame, state: &TuiState, area: Rect) {
    let (running, queued, done, failed) = state.agents_summary();
    let _ = (done, failed);
    let active_n = running + queued;
    let title = if active_n > 0 {
        format!(" Agentes · {active_n} ativos ")
    } else {
        " Agentes ".to_string()
    };
    let mut lines: Vec<Line> = Vec::new();
    if state.agent_runs.is_empty() {
        lines.push(Line::from(Span::styled(
            "  /team <tarefa> roda o time",
            Style::default().fg(th(state, theme::DIM)),
        )));
        lines.push(Line::from(Span::styled(
            "  F4 agentes · /agent-run <perfil> <tarefa>",
            Style::default().fg(th(state, theme::DIM)),
        )));
    } else {
        let spin = spinner_frame(
            state.boot_tick,
            unicode_supported(),
            state.config.interface.reduced_motion || !state.config.interface.animations,
        );
        for r in state.agent_runs.iter().rev().take(3) {
            let color = agent_status_color(state, &r.status);
            let mark = if r.is_running() {
                spin
            } else {
                r.status_mark()
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!(" {mark} "),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} ", sanitize_line(&r.agent_id, 18)),
                    Style::default()
                        .fg(th(state, theme::ICE))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    sanitize_line(&r.stage, 22),
                    Style::default().fg(th(state, theme::DIM)),
                ),
            ]));
        }
    }
    let w = Paragraph::new(lines).block(
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(th(state, theme::ELECTRIC))),
    );
    f.render_widget(w, area);
}

fn draw_boot(f: &mut Frame, state: &TuiState, area: Rect) {
    f.render_widget(Clear, area);
    let unicode = unicode_supported();
    let reduced = state.config.interface.reduced_motion || !state.config.interface.animations;
    let frame_lines = current_frame(DragonState::Awakening, unicode, state.boot_tick, reduced);

    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        "                    A O R Y U   A I",
        Style::default()
            .fg(th(state, theme::ELECTRIC))
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        "             THE BLUE DRAGON ENGINE",
        Style::default().fg(th(state, theme::CYAN)),
    )));
    lines.push(Line::from(""));
    for l in &frame_lines {
        lines.push(Line::from(Span::styled(
            format!("          {l}"),
            Style::default().fg(th(state, theme::ELECTRIC)),
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "              THE DRAGON IS AWAKE",
        Style::default()
            .fg(th(state, theme::ICE))
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(format!(
        "  ENGINE         ONLINE  (v{})",
        aoryu_core::VERSION
    )));
    lines.push(Line::from(format!(
        "  PROVIDERS      {} REGISTRADOS · {} CONTAS",
        state.providers_count, state.accounts_count
    )));
    lines.push(Line::from(format!(
        "  MODELS         {} NO CATÁLOGO",
        state.models_count
    )));
    lines.push(Line::from(format!(
        "  LOCAL RUNTIME  {}:{}",
        state.config.daemon.host, state.config.daemon.port
    )));
    lines.push(Line::from(format!(
        "  GPU            {}",
        state
            .sysinfo
            .gpu_name
            .clone()
            .unwrap_or_else(|| "—".to_string())
    )));
    lines.push(Line::from(format!(
        "  CPU            {}",
        state.sysinfo.cpu_name
    )));
    lines.push(Line::from(format!(
        "  RAM            {}",
        state.sysinfo.ram_label()
    )));
    lines.push(Line::from(format!(
        "  VRAM           {}",
        state.sysinfo.vram_label()
    )));
    lines.push(Line::from("  AGENTS         10 PERFIS"));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  [AORYU] Selecione um modelo ou descreva sua tarefa.",
        Style::default().fg(th(state, theme::CYAN)),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  > _",
        Style::default().fg(th(state, theme::ICE)),
    )));

    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    f.render_widget(p, area);
}

// ---------------------------------------------------------------------------
// Conteúdo dos painéis
// ---------------------------------------------------------------------------

fn push_wrapped_lines(
    lines: &mut Vec<Line<'static>>,
    text: &str,
    style: Style,
    width: usize,
) -> usize {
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
fn render_markdown_block(
    line: &str,
    palette: &theme::ThemePalette,
    no_color: bool,
) -> Vec<Span<'static>> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return vec![Span::styled(String::new(), Style::default())];
    }
    // Titulos
    if let Some(rest) = trimmed.strip_prefix("### ") {
        let mut s = parse_inline(rest, palette, no_color);
        for sp in &mut s {
            sp.style = sp
                .style
                .fg(palette.themed(theme::CYAN, no_color))
                .add_modifier(Modifier::BOLD);
        }
        return s;
    }
    if let Some(rest) = trimmed.strip_prefix("## ") {
        let mut s = parse_inline(rest, palette, no_color);
        for sp in &mut s {
            sp.style = sp
                .style
                .fg(palette.themed(theme::ELECTRIC, no_color))
                .add_modifier(Modifier::BOLD);
        }
        return s;
    }
    if let Some(rest) = trimmed.strip_prefix("# ") {
        let mut s = parse_inline(rest, palette, no_color);
        for sp in &mut s {
            sp.style = sp
                .style
                .fg(palette.themed(theme::CYAN, no_color))
                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
        }
        return s;
    }
    // Regua horizontal
    if trimmed == "---" || trimmed == "***" || trimmed == "___" {
        return vec![Span::styled(
            "─".repeat(24),
            Style::default().fg(palette.themed(theme::DIM, no_color)),
        )];
    }
    // Citacao
    if let Some(rest) = trimmed.strip_prefix("> ") {
        let mut out = vec![Span::styled(
            "│ ".to_string(),
            Style::default().fg(palette.themed(theme::VIOLET, no_color)),
        )];
        out.extend(parse_inline(rest, palette, no_color));
        for sp in out.iter_mut().skip(1) {
            sp.style = sp
                .style
                .add_modifier(Modifier::ITALIC)
                .fg(palette.themed(theme::DIM, no_color));
        }
        return out;
    }
    // Lista com marcador
    if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("+ "))
    {
        let mut out = vec![Span::styled(
            "• ".to_string(),
            Style::default()
                .fg(palette.themed(theme::CYAN, no_color))
                .add_modifier(Modifier::BOLD),
        )];
        out.extend(parse_inline(rest, palette, no_color));
        return out;
    }
    // Lista numerada (1. texto)
    if let Some(dot) = trimmed.find(". ") {
        let (num, rest) = trimmed.split_at(dot);
        if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
            let rest = rest.trim_start_matches(". ");
            let mut out = vec![Span::styled(
                format!("{num}. "),
                Style::default()
                    .fg(palette.themed(theme::CYAN, no_color))
                    .add_modifier(Modifier::BOLD),
            )];
            out.extend(parse_inline(rest, palette, no_color));
            return out;
        }
    }
    parse_inline(line, palette, no_color)
}

/// Parser inline de Markdown: negrito, italico, codigo inline e links.
fn parse_inline(text: &str, palette: &theme::ThemePalette, no_color: bool) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let mut i = 0usize;
    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(
                buf.clone(),
                Style::default().fg(palette.themed(theme::ICE, no_color)),
            ));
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
                spans.push(Span::styled(
                    code,
                    Style::default()
                        .fg(palette.themed(theme::CYAN, no_color))
                        .bg(palette.themed(theme::INK, no_color)),
                ));
                i = j + 1;
                continue;
            }
        }
        // negrito **...**
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(j) = find_subseq(&chars, i + 2, "**") {
                flush(&mut buf, &mut spans);
                let inner: String = chars[i + 2..j].iter().collect();
                spans.push(Span::styled(
                    inner,
                    Style::default()
                        .fg(palette.themed(theme::ICE, no_color))
                        .add_modifier(Modifier::BOLD),
                ));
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
                    spans.push(Span::styled(
                        inner,
                        Style::default()
                            .fg(palette.themed(theme::ICE, no_color))
                            .add_modifier(Modifier::ITALIC),
                    ));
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
                        spans.push(Span::styled(
                            label,
                            Style::default()
                                .fg(palette.themed(theme::CYAN, no_color))
                                .add_modifier(Modifier::UNDERLINED),
                        ));
                        spans.push(Span::styled(
                            format!(" ({url})"),
                            Style::default().fg(palette.themed(theme::DIM, no_color)),
                        ));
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
    if n.is_empty() {
        return Some(start);
    }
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
fn highlight_code(
    line: &str,
    lang: &str,
    palette: &theme::ThemePalette,
    no_color: bool,
) -> Vec<Span<'static>> {
    let l = lang.to_lowercase();
    // comentario de linha inteira
    if let Some(idx) = comment_start(line, &l) {
        if idx == 0 || line[..idx].trim().is_empty() {
            // linha so comentario
            let (code_part, comment_part) = line.split_at(idx);
            let mut out = highlight_code(code_part, &l, palette, no_color);
            out.push(Span::styled(
                comment_part.to_string(),
                Style::default()
                    .fg(palette.themed(theme::DIM, no_color))
                    .add_modifier(Modifier::ITALIC),
            ));
            // evita duplicar se code_part vazio
            return out;
        }
    }
    // divide em parte de codigo e comentario (se houver)
    let (code_part, comment_part) = if let Some(idx) = comment_start(line, &l) {
        if idx > 0 {
            (&line[..idx], Some(&line[idx..]))
        } else {
            (line, None)
        }
    } else {
        (line, None)
    };

    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = code_part.chars().collect();
    let mut i = 0usize;
    let flush_buf = |buf: &mut String, spans: &mut Vec<Span<'static>>| {
        if !buf.is_empty() {
            spans.push(Span::styled(
                buf.clone(),
                Style::default().fg(palette.themed(theme::ICE, no_color)),
            ));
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
            spans.push(Span::styled(
                s,
                Style::default().fg(palette.themed(theme::EMERALD, no_color)),
            ));
            continue;
        }
        // numero
        if c.is_ascii_digit()
            && (i == 0
                || !(chars[i.saturating_sub(1)].is_alphanumeric()
                    || chars[i.saturating_sub(1)] == '_'))
        {
            flush_buf(&mut buf, &mut spans);
            let mut s = String::new();
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '.' || chars[i] == '_')
            {
                s.push(chars[i]);
                i += 1;
            }
            spans.push(Span::styled(
                s,
                Style::default().fg(palette.themed(theme::AMBER, no_color)),
            ));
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
                Style::default()
                    .fg(palette.themed(theme::VIOLET, no_color))
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.themed(theme::ICE, no_color))
            };
            spans.push(Span::styled(word, style));
            continue;
        }
        buf.push(c);
        i += 1;
    }
    flush_buf(&mut buf, &mut spans);
    if let Some(c) = comment_part {
        spans.push(Span::styled(
            c.to_string(),
            Style::default()
                .fg(palette.themed(theme::DIM, no_color))
                .add_modifier(Modifier::ITALIC),
        ));
    }
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), Style::default()));
    }
    spans
}

fn comment_start(line: &str, lang: &str) -> Option<usize> {
    let markers: &[&str] = if lang.contains("py")
        || lang == "sh"
        || lang == "bash"
        || lang == "yaml"
        || lang == "yml"
        || lang == "toml"
        || lang == "rb"
    {
        &["#"]
    } else if lang == "sql" || lang == "lua" {
        &["--"]
    } else {
        &["//"]
    };
    markers.iter().filter_map(|m| line.find(m)).min()
}

fn is_keyword(word: &str, lang: &str) -> bool {
    let rust_kw = [
        "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "use", "mod", "crate",
        "self", "super", "if", "else", "match", "for", "while", "loop", "return", "async", "await",
        "true", "false", "Some", "None", "Ok", "Err", "where", "in", "as", "const", "static",
        "type", "unsafe", "extern", "dyn", "move", "ref", "break", "continue",
    ];
    let py_kw = [
        "def", "class", "if", "elif", "else", "for", "while", "return", "import", "from", "as",
        "try", "except", "finally", "with", "yield", "lambda", "None", "True", "False", "and",
        "or", "not", "in", "is", "pass", "break", "continue", "async", "await",
    ];
    let js_kw = [
        "function",
        "const",
        "let",
        "var",
        "if",
        "else",
        "for",
        "while",
        "return",
        "class",
        "new",
        "this",
        "true",
        "false",
        "null",
        "undefined",
        "import",
        "export",
        "from",
        "async",
        "await",
        "try",
        "catch",
        "finally",
        "throw",
        "switch",
        "case",
        "break",
        "default",
        "typeof",
        "instanceof",
    ];
    let go_kw = [
        "func",
        "package",
        "import",
        "var",
        "const",
        "type",
        "struct",
        "interface",
        "if",
        "else",
        "for",
        "range",
        "return",
        "go",
        "defer",
        "chan",
        "select",
        "case",
        "default",
        "true",
        "false",
        "nil",
    ];
    let c_kw = [
        "int",
        "void",
        "char",
        "float",
        "double",
        "bool",
        "if",
        "else",
        "for",
        "while",
        "return",
        "class",
        "struct",
        "public",
        "private",
        "protected",
        "namespace",
        "using",
        "include",
        "new",
        "delete",
        "true",
        "false",
        "nullptr",
        "auto",
        "const",
        "static",
        "template",
        "typename",
    ];
    let set: &[&str] = if lang.contains("rust") || lang == "rs" {
        &rust_kw
    } else if lang.contains("py") {
        &py_kw
    } else if lang.contains("js")
        || lang.contains("ts")
        || lang.contains("jsx")
        || lang.contains("tsx")
    {
        &js_kw
    } else if lang == "go" {
        &go_kw
    } else if lang.contains("c") || lang.contains("cpp") || lang.contains("h") {
        &c_kw
    } else {
        &[]
    };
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
    let mut find_counter: usize = 0;
    for m in &state.messages {
        let (label, color) = match m.author {
            Author::User => ("Você", th(state, theme::CYAN)),
            Author::Agent => ("AORYU", th(state, theme::ELECTRIC)),
            Author::System => ("Sistema", th(state, theme::DIM)),
            Author::Alert => ("Alerta", th(state, theme::VIOLET)),
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("[{label}]"),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                " ?".to_string(),
                Style::default().fg(th(state, theme::DEEP)),
            ),
        ]));
        total += 1;
        let mut in_code = false;
        let mut code_lang = String::new();
        for raw in m.text.lines() {
            let line = raw.trim_end_matches('\r');
            if line.trim_start().starts_with("```") {
                in_code = !in_code;
                let lang = line
                    .trim_start()
                    .trim_start_matches("```")
                    .trim()
                    .to_string();
                if in_code {
                    code_lang = lang.clone();
                }
                let txt = if in_code {
                    if lang.is_empty() {
                        "▸ code".to_string()
                    } else {
                        format!("▸ {lang}")
                    }
                } else {
                    "◂".to_string()
                };
                lines.push(Line::from(Span::styled(
                    txt,
                    Style::default()
                        .fg(th(state, theme::CYAN))
                        .add_modifier(Modifier::BOLD),
                )));
                total += 1;
                continue;
            }
            if in_code {
                let mut spans = highlight_code(line, &code_lang, &state.theme, state.no_color);
                let mut prefixed: Vec<Span<'static>> = Vec::with_capacity(spans.len() + 1);
                prefixed.push(Span::styled("  ".to_string(), Style::default()));
                prefixed.append(&mut spans);
                lines.push(Line::from(prefixed));
                total += 1;
            } else {
                let mut spans = render_markdown_block(line, &state.theme, state.no_color);
                if state.find_open {
                    let mut counter = find_counter;
                    spans = highlight_find_in_spans(
                        spans,
                        &state.find_query,
                        &state.theme,
                        state.no_color,
                        &mut counter,
                        state.find_current,
                    );
                    find_counter = counter;
                }
                lines.push(Line::from(spans));
                total += 1;
            }
        }
        if m.text.is_empty() {
            total += push_wrapped_lines(
                &mut lines,
                "",
                Style::default().fg(th(state, theme::ICE)),
                width,
            );
        }
        lines.push(Line::from(""));
        total += 1;
    }
    // Cartões compactos do time (estilo OpenCode/Claude): visíveis no chat
    // enquanto agentes rodam; detalhes completos no painel Agents (F4).
    if !state.agent_runs.is_empty() {
        let spin = spinner_frame(
            state.boot_tick,
            unicode_supported(),
            state.config.interface.reduced_motion || !state.config.interface.animations,
        );
        let (running, queued, done, failed) = state.agents_summary();
        lines.push(Line::from(vec![
            Span::styled("Agentes", Style::default().fg(th(state, theme::CYAN)).add_modifier(Modifier::BOLD)),
            Span::styled(format!(" · {running} rodando · {queued} na fila · {done} ok · {failed} falha(s) · F4 detalhes"), Style::default().fg(th(state, theme::DIM))),
        ]));
        total += 1;
        for r in state.agent_runs.iter().rev().take(6) {
            let color = agent_status_color(state, &r.status);
            let mark = if r.is_running() {
                spin
            } else {
                r.status_mark()
            };
            let tool_txt = if r.current_tool.is_empty() {
                String::new()
            } else {
                // current_tool pode ser "tool:detail" ou só o id — humaniza
                let (tn, td) = match r.current_tool.split_once(':') {
                    Some((a, b)) => (a.trim(), b.trim()),
                    None => (r.current_tool.trim(), ""),
                };
                format!(" · {}", sanitize_line(&tool_human_label(tn, td), 52))
            };
            let first_summary = r.summary.lines().next().unwrap_or("").trim();
            let extra = if !first_summary.is_empty() {
                format!(" · {}", sanitize_line(first_summary, 48))
            } else if let Some(e) = &r.error {
                format!(" · {}", sanitize_line(e, 48))
            } else {
                String::new()
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!(" {mark} "),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} ", sanitize_line(&r.agent_id, 18)),
                    Style::default()
                        .fg(th(state, theme::ICE))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "{} · etapa {}{tool_txt}{extra}",
                        sanitize_line(&r.stage, 30),
                        r.steps
                    ),
                    Style::default().fg(th(state, theme::DIM)),
                ),
            ]));
            total += 1;
        }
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
            Span::styled(
                format!("[{spin} AORYU] "),
                Style::default()
                    .fg(th(state, theme::CYAN))
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                sanitize_line(&a.stage, 50),
                Style::default().fg(th(state, theme::ELECTRIC)),
            ),
        ]));
        total += 1;
        if !a.thinking.trim().is_empty() {
            if state.show_thinking {
                let tail: String = a
                    .thinking
                    .chars()
                    .rev()
                    .take(800)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                total += push_wrapped_lines(
                    &mut lines,
                    &format!("pensando: {tail}"),
                    Style::default()
                        .fg(th(state, theme::DIM))
                        .add_modifier(Modifier::ITALIC),
                    width,
                );
            } else {
                lines.push(Line::from(Span::styled(
                    format!(
                        "  ?? pensando... ({} chars) ? Ctrl+O para ver",
                        a.thinking.chars().count()
                    ),
                    Style::default()
                        .fg(th(state, theme::DIM))
                        .add_modifier(Modifier::ITALIC),
                )));
                total += 1;
            }
        }
        for (idx, t) in a.tools.iter().enumerate() {
            let (mark, color) = match t.status {
                ToolStatus::Running => ("⟳", th(state, theme::CYAN)),
                ToolStatus::Ok => ("✓", th(state, theme::ELECTRIC)),
                ToolStatus::Err => ("✗", th(state, theme::VIOLET)),
            };
            let arrow = if t.expanded { "▾" } else { "▸" };
            let _extra_unused = if t.status == ToolStatus::Running {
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
            let human = tool_human_label(&t.tool, &t.detail);
            let result_h = if t.status == ToolStatus::Running {
                "rodando…".to_string()
            } else {
                tool_human_result(t)
            };
            let line = format!("  {arrow} {mark} {human} · {result_h}");
            // registra hitbox na linha visual atual
            tool_map.push((total, idx));
            lines.push(Line::from(Span::styled(
                sanitize_line(&line, width.saturating_sub(2).max(20)),
                style,
            )));
            total += 1;

            if t.expanded {
                // detalhes expandidos
                let meta = format!("     ferramenta: {} · {} ms", t.tool, t.duration_ms);
                lines.push(Line::from(Span::styled(
                    meta,
                    Style::default().fg(th(state, theme::DIM)),
                )));
                total += 1;
                if !t.detail.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!(
                            "     detalhe: {}",
                            sanitize_line(&t.detail, width.saturating_sub(10).max(20))
                        ),
                        Style::default().fg(th(state, theme::DIM)),
                    )));
                    total += 1;
                }
                if !t.summary.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!(
                            "     resumo: {}",
                            sanitize_line(&t.summary, width.saturating_sub(12).max(20))
                        ),
                        Style::default().fg(th(state, theme::ICE)),
                    )));
                    total += 1;
                }
                // Mostra diff do arquivo (quando houver) para ferramentas de edicao.
                if matches!(t.tool.as_str(), "write_file" | "apply_patch" | "undo_file") {
                    if let Some(fd) = extract_file_diff(&state.diff_text, &t.detail) {
                        lines.push(Line::from(Span::styled(
                            "     diff:",
                            Style::default()
                                .fg(th(state, theme::ELECTRIC))
                                .add_modifier(Modifier::BOLD),
                        )));
                        total += 1;
                        let mut shown = 0usize;
                        for dl in fd.lines().take(60) {
                            lines.push(Line::from(vec![
                                Span::styled("     ".to_string(), Style::default()),
                                diff_style_line_t(dl, &state.theme, state.no_color),
                            ]));
                            total += 1;
                            shown += 1;
                        }
                        let rem = fd.lines().count().saturating_sub(shown);
                        if rem > 0 {
                            lines.push(Line::from(Span::styled(
                                format!("     … +{rem} linhas"),
                                Style::default().fg(th(state, theme::DIM)),
                            )));
                            total += 1;
                        }
                    }
                }
                if !t.output.trim().is_empty() {
                    lines.push(Line::from(Span::styled(
                        "     saida:",
                        Style::default().fg(th(state, theme::DIM)),
                    )));
                    total += 1;
                    let max_lines = 40usize;
                    let out_lines: Vec<&str> = t.output.lines().take(max_lines).collect();
                    for ol in &out_lines {
                        let dl = diff_style_line(ol);
                        lines.push(Line::from(vec![
                            Span::styled("     ".to_string(), Style::default()),
                            dl,
                        ]));
                        total += 1;
                    }
                    let remaining = t.output.lines().count().saturating_sub(out_lines.len());
                    if remaining > 0 {
                        lines.push(Line::from(Span::styled(
                            format!("     … +{remaining} linhas (saida truncada)"),
                            Style::default().fg(th(state, theme::DIM)),
                        )));
                        total += 1;
                    }
                } else if t.status == ToolStatus::Running {
                    lines.push(Line::from(Span::styled(
                        "     (executando... aguardando saida)",
                        Style::default()
                            .fg(th(state, theme::DIM))
                            .add_modifier(Modifier::ITALIC),
                    )));
                    total += 1;
                }
            }
        }
        if !a.streaming.is_empty() {
            lines.push(Line::from(""));
            total += 1;
            if state.find_open && !state.find_query.trim().is_empty() {
                let mut counter = find_counter;
                let hl = highlight_find_in_spans(
                    vec![Span::styled(
                        a.streaming.clone(),
                        Style::default().fg(th(state, theme::WHITE)),
                    )],
                    &state.find_query,
                    &state.theme,
                    state.no_color,
                    &mut counter,
                    state.find_current,
                );
                find_counter = counter;
                lines.push(Line::from(hl));
                total += 1;
            } else {
                total += push_wrapped_lines(
                    &mut lines,
                    &a.streaming,
                    Style::default().fg(th(state, theme::WHITE)),
                    width,
                );
            }
        }
    }
    (lines, total, tool_map)
}
fn providers_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    out.push(Line::from(Span::styled(
        "PROVIDER CONTROL CENTER",
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(""));
    out.push(Line::from(format!(
        "Contas configuradas: {}",
        state.config.providers.instances.len()
    )));
    out.push(Line::from(format!(
        "Provedores no registry: {}",
        state.providers_count
    )));
    out.push(Line::from(""));
    if state.config.providers.instances.is_empty() {
        out.push(Line::from("Nenhuma conta configurada ainda."));
        out.push(Line::from(
            "Use: aoryu providers add <provedor>  ·  aoryu accounts add <provedor>",
        ));
        out.push(Line::from("Ex.: aoryu accounts add openai"));
    } else {
        for inst in &state.config.providers.instances {
            out.push(Line::from(format!(
                "- {} ({}) conta='{}' base_url={} cred={}",
                inst.id,
                inst.provider,
                inst.account_name,
                inst.base_url
                    .clone()
                    .unwrap_or_else(|| "(padrão do provedor)".to_string()),
                inst.credential_ref
                    .clone()
                    .unwrap_or_else(|| "—".to_string())
            )));
        }
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "Categorias: Model Providers · Cloud · Gateways · Inference · Local Runtimes · Imagem · Áudio · Vídeo · Embeddings · Custom",
        Style::default().fg(th(state, theme::DIM)),
    )));
    out
}

fn models_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out = vec![
        Line::from(Span::styled(
            "MODEL CATALOG / RUNTIME",
            Style::default()
                .fg(th(state, theme::CYAN))
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(format!("Ativo: {}", state.model_label)),
        Line::from(format!(
            "Padr?o config: {} / {}",
            state.config.models.default_provider, state.config.models.default_model
        )),
        Line::from(format!("Contexto: {}", state.context_label())),
        Line::from(""),
        Line::from(Span::styled(
            "Modelos locais (~/.config/aoryu/models):",
            Style::default()
                .fg(th(state, theme::ICE))
                .add_modifier(Modifier::BOLD),
        )),
    ];
    let models_dir = aoryu_core::config_dir().join("models");
    if let Ok(rd) = std::fs::read_dir(&models_dir) {
        let mut files: Vec<_> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();
        let mut n = 0;
        for p in files {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?")
                .to_string();
            let size = p.metadata().map(|m| m.len()).unwrap_or(0);
            let gb = (size as f64) / (1024.0 * 1024.0 * 1024.0);
            let mark = if state.model_label.contains(&name)
                || state.config.models.default_model.contains(&name)
            {
                "*"
            } else {
                " "
            };
            out.push(Line::from(format!(" {mark} {name}  ({gb:.2} GB)")));
            n += 1;
            if n >= 40 {
                out.push(Line::from("   ... (limite 40)".to_string()));
                break;
            }
        }
        if n == 0 {
            out.push(Line::from("  (nenhum arquivo encontrado)".to_string()));
        }
    } else {
        out.push(Line::from(format!(
            "  (pasta não encontrada: {})",
            models_dir.display()
        )));
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "Comandos:",
        Style::default()
            .fg(th(state, theme::ICE))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from("  /models                 listar"));
    out.push(Line::from("  /use <provider/model>   selecionar modelo"));
    out.push(Line::from(
        "  /load <arquivo.gguf>    carregar GGUF local (aoryu)",
    ));
    out.push(Line::from(
        "  /load <arquivo.gguf> --threads 9 --ctx-size 8192 --gpu-layers 32",
    ));
    out.push(Line::from("  aoryu models status     status do runtime"));
    out.push(Line::from("  aoryu models stop-all   parar runtimes"));
    out
}

fn runs_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::from(Span::styled(
        "AGENT RUNS / CONTROL CENTER",
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(Span::styled(
        "Instâncias reais de agentes (run + sessão + estado).",
        Style::default().fg(th(state, theme::DIM)),
    )));
    out.push(Line::from(""));
    if !state.agent_runs.is_empty() {
        out.push(Line::from(Span::styled(
            "AO VIVO (nesta sessão)",
            Style::default()
                .fg(th(state, theme::ELECTRIC))
                .add_modifier(Modifier::BOLD),
        )));
        for r in state.agent_runs.iter().rev().take(20) {
            let color = agent_status_color(state, &r.status);
            out.push(Line::from(vec![
                Span::styled(
                    format!(" {} ", r.status_mark()),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("{} ", r.status_label()), Style::default().fg(color)),
                Span::styled(
                    format!("{} ", r.agent_id),
                    Style::default()
                        .fg(th(state, theme::ICE))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("run={} ", &r.run_id[..8.min(r.run_id.len())]),
                    Style::default().fg(th(state, theme::DIM)),
                ),
                Span::styled(
                    sanitize_line(&r.stage, 40),
                    Style::default().fg(th(state, theme::DIM)),
                ),
            ]));
        }
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            "PERSISTIDOS (disco)",
            Style::default()
                .fg(th(state, theme::ELECTRIC))
                .add_modifier(Modifier::BOLD),
        )));
    }
    match aoryu_core::agent_runs::list(30) {
        Ok(runs) if runs.is_empty() => {
            out.push(Line::from(Span::styled(
                "Nenhum run ainda. Use: aoryu agent team \"...\" --agents developer,tester",
                Style::default().fg(th(state, theme::DIM)),
            )));
        }
        Ok(runs) => {
            for r in runs {
                let (icon, color) = match r.status.as_str() {
                    "running" | "waiting_tool" => ("?", th(state, theme::CYAN)),
                    "completed" => ("?", th(state, theme::ELECTRIC)),
                    "failed" => ("?", th(state, theme::VIOLET)),
                    "cancelled" => ("?", th(state, theme::DIM)),
                    _ => ("?", th(state, theme::ICE)),
                };
                let sid = r.session_id.clone().unwrap_or_else(|| "-".into());
                let short: String = r
                    .task
                    .chars()
                    .take(70)
                    .collect::<String>()
                    .replace('\n', " ");
                out.push(Line::from(vec![
                    Span::styled(
                        format!(" {icon} "),
                        Style::default().fg(color).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{} ", r.status.as_str()),
                        Style::default().fg(color),
                    ),
                    Span::styled(
                        format!("{} ", r.agent_id),
                        Style::default()
                            .fg(th(state, theme::ICE))
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("run={} ", &r.run_id[..8.min(r.run_id.len())]),
                        Style::default().fg(th(state, theme::DIM)),
                    ),
                    Span::styled(
                        format!("sess={}", &sid[..8.min(sid.len())]),
                        Style::default().fg(th(state, theme::DIM)),
                    ),
                ]));
                out.push(Line::from(Span::styled(
                    format!("    {short}"),
                    Style::default().fg(th(state, theme::ICE)),
                )));
                if let Ok(ev) = aoryu_core::agent_runs::read_events(&r.run_id, 1) {
                    if let Some(last) = ev.last() {
                        out.push(Line::from(Span::styled(
                            format!("    ? {} {}", last.kind, last.message),
                            Style::default().fg(th(state, theme::DIM)),
                        )));
                    }
                }
            }
        }
        Err(e) => out.push(Line::from(Span::styled(
            format!("Erro ao ler runs: {e}"),
            Style::default().fg(th(state, theme::VIOLET)),
        ))),
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "CLI: aoryu agent runs | aoryu agent run-info <id> | aoryu agent cancel-run <id>",
        Style::default().fg(th(state, theme::DIM)),
    )));
    out
}

fn agent_status_color(state: &TuiState, status: &str) -> ratatui::style::Color {
    match status {
        "running" | "waiting_tool" => th(state, theme::CYAN),
        "completed" => th(state, theme::EMERALD),
        "failed" => th(state, theme::VIOLET),
        "cancelled" => th(state, theme::DIM),
        "queued" | "created" => th(state, theme::AMBER),
        _ => th(state, theme::ICE),
    }
}

fn agents_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    let (running, queued, done, failed) = state.agents_summary();
    out.push(Line::from(Span::styled(
        "AGENTES — TIME AO VIVO",
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(Span::styled(
        format!("{running} rodando · {queued} na fila · {done} concluídos · {failed} falha(s)   ·   /team <tarefa> roda o time · ↑↓ seleciona · Enter expande · /cancel-agent cancela"),
        Style::default().fg(th(state, theme::DIM)),
    )));
    out.push(Line::from(""));
    if state.agent_runs.is_empty() {
        out.push(Line::from(Span::styled(
            "Nenhum agente nesta sessão ainda. Rode `/team revisar o projeto` ou `/agent developer corrigir o login`.",
            Style::default().fg(th(state, theme::DIM)),
        )));
    } else {
        let spin = spinner_frame(
            state.boot_tick,
            unicode_supported(),
            state.config.interface.reduced_motion || !state.config.interface.animations,
        );
        for (idx, r) in state.agent_runs.iter().enumerate() {
            let selected = idx == state.agent_selected;
            let color = agent_status_color(state, &r.status);
            let cursor = if selected { "▸" } else { " " };
            let mark = if r.is_running() {
                spin
            } else {
                r.status_mark()
            };
            let elapsed = r
                .started_at
                .map(|t| format!(" · {:.0}s", t.elapsed().as_secs_f32()))
                .unwrap_or_default();
            let tool_txt = if r.current_tool.is_empty() {
                String::new()
            } else {
                format!(" · {}", r.current_tool)
            };
            out.push(Line::from(vec![
                Span::styled(
                    format!("{cursor}{mark} "),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} ", r.agent_name),
                    Style::default()
                        .fg(th(state, theme::ICE))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("({}) ", r.agent_id),
                    Style::default().fg(th(state, theme::DIM)),
                ),
                Span::styled(format!("{} ", r.status_label()), Style::default().fg(color)),
                Span::styled(
                    format!(
                        "{} · etapa {}{tool_txt}{elapsed}",
                        sanitize_line(&r.stage, 34),
                        r.steps
                    ),
                    Style::default().fg(th(state, theme::DIM)),
                ),
            ]));
            let expanded = state.agent_expanded.as_deref() == Some(r.run_id.as_str());
            if selected || expanded {
                out.push(Line::from(Span::styled(
                    format!("    papel: {}", sanitize_line(&r.role, 90)),
                    Style::default().fg(th(state, theme::ICE)),
                )));
                out.push(Line::from(Span::styled(
                    format!("    tarefa: {}", sanitize_line(&r.task, 110)),
                    Style::default().fg(th(state, theme::ICE)),
                )));
                if !r.model.is_empty() {
                    out.push(Line::from(Span::styled(
                        format!("    modelo: {}", sanitize_line(&r.model, 60)),
                        Style::default().fg(th(state, theme::DIM)),
                    )));
                }
                if !r.tool_calls.is_empty() {
                    out.push(Line::from(Span::styled(
                        format!(
                            "    ferramentas ({}): {}",
                            r.tool_calls.len(),
                            sanitize_line(&r.tool_calls.join(", "), 110)
                        ),
                        Style::default().fg(th(state, theme::ICE)),
                    )));
                }
                if !r.summary.trim().is_empty() {
                    for l in r.summary.lines().take(6) {
                        out.push(Line::from(Span::styled(
                            format!("    {}", sanitize_line(l, 110)),
                            Style::default().fg(th(state, theme::WHITE)),
                        )));
                    }
                }
                if let Some(e) = &r.error {
                    out.push(Line::from(Span::styled(
                        format!("    erro: {}", sanitize_line(e, 110)),
                        Style::default().fg(th(state, theme::VIOLET)),
                    )));
                }
                out.push(Line::from(Span::styled(
                    format!(
                        "    run={} · /cancel-agent {}",
                        &r.run_id[..8.min(r.run_id.len())],
                        &r.run_id[..8.min(r.run_id.len())]
                    ),
                    Style::default().fg(th(state, theme::DIM)),
                )));
            }
        }
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "PERFIS E SKILLS",
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(""));
    // Personas/skills
    let skills = aoryu_core::skills::list_skills();
    out.push(Line::from(Span::styled(
        format!("Personas/skills: {}", skills.len()),
        Style::default().fg(th(state, theme::ICE)),
    )));
    for s in skills.iter().take(20) {
        out.push(Line::from(format!(
            " - {} [{}] {}",
            s.name, s.source, s.summary
        )));
    }
    if skills.is_empty() {
        out.push(Line::from(" - (nenhuma encontrada)"));
    }
    out.push(Line::from(""));
    // Agent config files
    let agents_dir = aoryu_core::config_dir().join("agents");
    out.push(Line::from(Span::styled(
        format!("Agents dir: {}", agents_dir.display()),
        Style::default().fg(th(state, theme::ICE)),
    )));
    if let Ok(rd) = std::fs::read_dir(&agents_dir) {
        let mut n = 0;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() {
                out.push(Line::from(format!(
                    " - {}",
                    p.file_name().and_then(|s| s.to_str()).unwrap_or("?")
                )));
                n += 1;
                if n >= 20 {
                    out.push(Line::from(" - ...".to_string()));
                    break;
                }
            }
        }
        if n == 0 {
            out.push(Line::from(" - (vazio)".to_string()));
        }
    } else {
        out.push(Line::from(" - (pasta não encontrada)".to_string()));
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "Comandos:",
        Style::default()
            .fg(th(state, theme::ICE))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from("  aoryu agent list"));
    out.push(Line::from("  aoryu agent run developer \"tarefa\""));
    out.push(Line::from(
        "  aoryu agent team \"tarefa\" --agents architect,developer,tester",
    ));
    out.push(Line::from("  aoryu agent runs / aoryu monitor"));
    out.push(Line::from("  /runs  (painel de runs)"));
    out
}

fn mcp_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::from(Span::styled(
        "MCP — SERVIDORES (stdio)",
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(Span::styled(
        "As ferramentas aparecem para o agente como mcp__<servidor>__<ferramenta> nas próximas tasks.",
        Style::default().fg(th(state, theme::DIM)),
    )));
    out.push(Line::from(""));
    let mut servers: Vec<McpServerView> = state.mcp_servers.clone();
    if servers.is_empty() {
        for srv in &state.config.mcp.servers {
            servers.push(McpServerView {
                name: srv.name.clone(),
                command: srv.command.clone(),
                enabled: srv.enabled,
                tools: Vec::new(),
                error: None,
            });
        }
    }
    if servers.is_empty() {
        out.push(Line::from(Span::styled(
            "Nenhum servidor MCP configurado.",
            Style::default().fg(th(state, theme::DIM)),
        )));
    }
    for srv in &servers {
        let mark = if srv.enabled { "●" } else { "○" };
        let color = if srv.enabled {
            th(state, theme::EMERALD)
        } else {
            th(state, theme::DIM)
        };
        out.push(Line::from(vec![
            Span::styled(
                format!(" {mark} "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{} ", srv.name),
                Style::default()
                    .fg(th(state, theme::ICE))
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "{} · {} tool(s)",
                    sanitize_line(&srv.command, 60),
                    srv.tools.len()
                ),
                Style::default().fg(th(state, theme::DIM)),
            ),
        ]));
        if let Some(e) = &srv.error {
            out.push(Line::from(Span::styled(
                format!("    erro: {}", sanitize_line(e, 110)),
                Style::default().fg(th(state, theme::VIOLET)),
            )));
        }
        for t in srv.tools.iter().take(30) {
            out.push(Line::from(vec![
                Span::styled("    · ", Style::default().fg(th(state, theme::CYAN))),
                Span::styled(
                    format!("mcp__{}__{} ", srv.name, t.name),
                    Style::default().fg(th(state, theme::ICE)),
                ),
                Span::styled(
                    sanitize_line(&t.description, 70),
                    Style::default().fg(th(state, theme::DIM)),
                ),
            ]));
        }
    }
    out.push(Line::from(""));
    out.push(Line::from(Span::styled(
        "Comandos:",
        Style::default()
            .fg(th(state, theme::ICE))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(
        "  /mcp                                  listar servidores",
    ));
    out.push(Line::from(
        "  /mcp tools <servidor>               descobrir ferramentas (stdio)",
    ));
    out.push(Line::from(
        "  /mcp add <nome> <comando...>        adicionar e persistir",
    ));
    out.push(Line::from(
        "  /mcp remove|enable|disable <nome>   gerenciar",
    ));
    out.push(Line::from("  CLI: aoryu mcp tools --server \"<cmd>\""));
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
        String::new(),
        format!("Contexto: {}", state.context_label()),
        format!(
            "Última requisição: {}",
            match (state.last_input_tokens, state.last_output_tokens) {
                (Some(i), Some(o)) => format!("{} entrada · {} saída", compact_num(i), compact_num(o)),
                (Some(i), None) => format!("{} entrada · saída não reportada", compact_num(i)),
                _ => "— (provedor não reportou ainda)".to_string(),
            }
        ),
        format!(
            "Sessão: {} requisições · {} entrada · {} saída{}",
            state.usage_requests,
            compact_num(state.session_input_tokens),
            compact_num(state.session_output_tokens),
            if state.usage_requests == 0 { " — use /usage" } else { "" }
        ),
    ];
    rows.into_iter()
        .map(|r| Line::from(Span::styled(r, Style::default().fg(th(state, theme::ICE)))))
        .collect()
}

fn logs_lines(state: &TuiState) -> Vec<Line<'static>> {
    if state.logs.is_empty() {
        return vec![Line::from(
            "Sem logs nesta sessão ainda.\nLogs persistentes: aoryu logs",
        )];
    }
    state
        .logs
        .iter()
        .map(|l| {
            Line::from(Span::styled(
                sanitize_line(l, 300),
                Style::default().fg(th(state, theme::ICE)),
            ))
        })
        .collect()
}

fn changes_lines(state: &TuiState) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::from(Span::styled(
        "ARQUIVOS GERADOS/MODIFICADOS (estilo git)",
        Style::default()
            .fg(th(state, theme::CYAN))
            .add_modifier(Modifier::BOLD),
    )));
    out.push(Line::from(""));
    if state.changed_files.is_empty() && state.git_status.is_empty() && state.diff_text.is_empty() {
        out.push(Line::from(
            "Nenhuma alteração registrada ainda nesta sessão.",
        ));
        return out;
    }
    if !state.changed_files.is_empty() {
        out.push(Line::from(Span::styled(
            "Arquivos:",
            Style::default()
                .fg(th(state, theme::ELECTRIC))
                .add_modifier(Modifier::BOLD),
        )));
        for (path, kind) in &state.changed_files {
            let color = match kind {
                FileChangeKind::Created => th(state, theme::CYAN),
                FileChangeKind::Modified => th(state, theme::ELECTRIC),
                FileChangeKind::Deleted => th(state, theme::VIOLET),
            };
            out.push(Line::from(vec![
                Span::styled(
                    format!(" {} ", kind.mark()),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{path}  ({})", kind.label()),
                    Style::default().fg(th(state, theme::ICE)),
                ),
            ]));
        }
        out.push(Line::from(""));
    }
    if !state.git_status.is_empty() {
        out.push(Line::from(Span::styled(
            "git status --porcelain:",
            Style::default()
                .fg(th(state, theme::ELECTRIC))
                .add_modifier(Modifier::BOLD),
        )));
        for l in &state.git_status {
            out.push(Line::from(Span::styled(
                format!("  {}", sanitize_line(l, 200)),
                Style::default().fg(th(state, theme::ICE)),
            )));
        }
        out.push(Line::from(""));
    }
    if !state.diff_stat.trim().is_empty() {
        out.push(Line::from(Span::styled(
            "git diff --stat:",
            Style::default()
                .fg(th(state, theme::ELECTRIC))
                .add_modifier(Modifier::BOLD),
        )));
        for l in state.diff_stat.lines().take(60) {
            out.push(Line::from(Span::styled(
                l.to_string(),
                Style::default().fg(th(state, theme::ICE)),
            )));
        }
        out.push(Line::from(""));
    }
    if !state.diff_text.trim().is_empty() {
        out.push(Line::from(Span::styled(
            "git diff (unificado):",
            Style::default()
                .fg(th(state, theme::ELECTRIC))
                .add_modifier(Modifier::BOLD),
        )));
        let mut shown = 0usize;
        for l in state.diff_text.lines().take(2000) {
            out.push(Line::from(diff_style_line_t(
                &sanitize_line(l, 220),
                &state.theme,
                state.no_color,
            )));
            shown += 1;
        }
        let remaining = state.diff_text.lines().count().saturating_sub(shown);
        if remaining > 0 {
            out.push(Line::from(Span::styled(
                format!("? +{remaining} linhas"),
                Style::default().fg(th(state, theme::DIM)),
            )));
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
        s.handle_event(TuiEvent::TaskDone {
            task_id: id,
            ok: true,
            text: "ok".into(),
            error: None,
            steps: 1,
        });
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
        s.handle_event(TuiEvent::Thinking {
            task_id: id,
            text: "hmm ".into(),
        });
        s.handle_event(TuiEvent::Text {
            task_id: id,
            text: "olá".into(),
        });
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
            assert!(
                SLASH_COMMANDS.iter().any(|c| c.name == name),
                "comando {name} não registrado"
            );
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
    fn kill_ring_yank_and_accumulate() {
        let mut s = state();
        s.set_input("hello world".into());
        s.input_cursor = 5;
        s.input_kill_to_end();
        assert_eq!(s.input, "hello");
        s.input_yank();
        assert_eq!(s.input, "hello world");
        // Ctrl+U corta o início da linha (cursor volta para 5 após o yank
        // ficar no fim do texto inserido, então reposicionamos).
        s.input_cursor = 5;
        s.input_kill_to_start();
        assert_eq!(s.input, " world");
        s.input_yank();
        assert_eq!(s.input, "hello world");
        // Após o 2º yank o cursor está em 5 (fim de "hello"); Ctrl+W corta
        // a palavra anterior ("hello") e o yank seguinte a recoloca.
        s.input_kill_word_back();
        assert_eq!(s.input, " world");
        s.input_yank();
        assert_eq!(s.input, "hello world");
    }

    #[test]
    fn multiline_newline_and_line_moves() {
        let mut s = state();
        s.set_input("ab\ncd".into());
        s.input_cursor = 1;
        s.input_newline();
        assert_eq!(s.input, "a\nb\ncd");
        s.input_move_down_line();
        assert_eq!(s.input_cursor, 4); // coluna 2 preservada na linha "b"
        s.input_move_up_line();
        assert_eq!(s.input_cursor, 2); // volta à linha "a" preservando a coluna
    }

    #[test]
    fn find_matches_counts_occurrences() {
        let mut s = state();
        s.push_message(Author::User, "login aqui Login ali");
        s.push_message(Author::Agent, "outro login");
        s.find_query = "login".to_string();
        assert_eq!(s.find_matches().len(), 3);
        s.find_next();
        assert_eq!(s.find_current, 1);
        s.find_prev();
        assert_eq!(s.find_current, 0);
    }

    #[test]
    fn theme_switch_by_name_and_alias() {
        let mut s = state();
        s.apply_theme("midnight");
        assert_eq!(s.theme.name, "midnight");
        assert!(!s.no_color);
        s.apply_theme("verde");
        assert_eq!(s.theme.name, "forest");
        s.apply_theme("inexistente");
        assert_eq!(s.theme.name, "forest"); // mantém o anterior
    }

    #[test]
    fn bang_shell_and_ctrl_f_keys() {
        let mut s = state();
        let (tx, rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.set_input("!git status".into());
        handle_key(&mut s, KeyCode::Enter, KeyModifiers::NONE);
        match rx.try_recv() {
            Ok(UiCommand::Shell { command }) => assert_eq!(command, "git status"),
            other => panic!("esperado Shell, veio {other:?}"),
        }
        // Ctrl+F abre a busca na conversa.
        handle_key(&mut s, KeyCode::Char('f'), KeyModifiers::CONTROL);
        assert!(s.find_open);
        handle_key(&mut s, KeyCode::Char('x'), KeyModifiers::NONE);
        assert_eq!(s.find_query, "x");
        handle_key(&mut s, KeyCode::Esc, KeyModifiers::NONE);
        assert!(!s.find_open);
    }

    #[test]
    fn shell_output_event_appends_message() {
        let mut s = state();
        s.handle_event(TuiEvent::ShellOutput {
            command: "echo oi".into(),
            output: "oi".into(),
            ok: true,
            duration_ms: 12,
        });
        assert!(s
            .messages
            .iter()
            .any(|m| m.text.contains("echo oi") && m.text.contains("oi")));
        assert!(s.shell_pending.is_none());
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
        assert_eq!(
            parse_git_status_line("?? novos/arq.rs").unwrap().0,
            FileChangeKind::Created
        );
        assert_eq!(
            parse_git_status_line(" M src/a.rs").unwrap().0,
            FileChangeKind::Modified
        );
        assert_eq!(
            parse_git_status_line(" D velho.txt").unwrap().0,
            FileChangeKind::Deleted
        );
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
        let path =
            std::env::temp_dir().join(format!("aoryu-tui-test-{}-{}", std::process::id(), name));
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
        let key =
            |code: KeyCode| Event::Key(crossterm::event::KeyEvent::new(code, KeyModifiers::NONE));
        let mut batch = vec![
            key(KeyCode::Char('a')),
            key(KeyCode::Enter),
            key(KeyCode::Char('b')),
        ];
        assert_eq!(burst_paste_text(&batch).as_deref(), Some("a\nb"));
        // Uma linha unica seguida de Enter nao e colagem: deve submeter.
        batch = vec![
            key(KeyCode::Char('o')),
            key(KeyCode::Char('i')),
            key(KeyCode::Enter),
        ];
        assert!(burst_paste_text(&batch).is_none());
    }

    #[test]
    fn tab_title_fallbacks() {
        let mut s = state();
        assert_eq!(s.current_tab_title(), "Nova sessão");
        s.current_session_id = Some("abcdef123456".to_string());
        assert_eq!(s.current_tab_title(), "sessão abcdef12");
        s.known_sessions = vec![SessionInfo {
            id: "abcdef123456".to_string(),
            title: "Revisar o projeto AORYU".to_string(),
            updated_at: String::new(),
        }];
        assert_eq!(s.current_tab_title(), "Revisar o projeto AORYU");
        assert_eq!(
            session_tab_label("  Revisar\n o projeto  ", 10),
            "Revisar o"
        );
        assert_eq!(ellipsize("Funcionamento do graphify", 12), "Funcionamen…");
        assert_eq!(ellipsize("curto", 12), "curto");
        assert_eq!(ellipsize("qualquer", 1), "…");
        let titles = vec![
            "Saudação rápida".to_string(),
            "Funcionamento do graphify".to_string(),
            "Publicar no GitHub exceto segredos".to_string(),
            "Revisar o projeto AORYU".to_string(),
        ];
        let widths = session_tab_widths(&titles, 3, 91);
        assert_eq!(widths.len(), 4);
        assert!(
            widths.iter().sum::<usize>() + 3 <= 91,
            "abas estouraram: {widths:?}"
        );
        assert_eq!(widths[3], "Revisar o projeto AORYU".chars().count() + 2);
        assert!(
            widths.iter().all(|&w| w >= 4),
            "aba miúda demais: {widths:?}"
        );
    }

    #[test]
    fn open_new_tab_resets_conversation() {
        let mut s = state();
        let (tx, rx) = std::sync::mpsc::channel();
        s.commands_tx = Some(tx);
        s.current_session_id = Some("sess-atual".to_string());
        s.messages.push(ChatEntry {
            author: Author::User,
            text: "oi".to_string(),
        });
        s.queue.push_back("pendente".to_string());
        s.open_new_tab();
        assert!(s.current_session_id.is_none());
        assert!(s.queue.is_empty());
        assert_eq!(s.panel, Panel::Chat);
        assert!(matches!(rx.try_recv().unwrap(), UiCommand::NewSession));
    }

    #[test]
    fn refresh_syncs_active_tab_and_counts_agents() {
        let mut s = state();
        s.known_sessions = vec![
            SessionInfo {
                id: "s1".to_string(),
                title: "Um".to_string(),
                updated_at: String::new(),
            },
            SessionInfo {
                id: "s2".to_string(),
                title: "Dois".to_string(),
                updated_at: String::new(),
            },
        ];
        s.current_session_id = Some("s2".to_string());
        s.active_session_tab = 0;
        // list_known_sessions lê o disco real; aqui validamos só a regra de
        // sincronização que não depende de disco via inserção manual:
        // a aba corrente precisa entrar na lista e virar a ativa.
        if !s.known_sessions.iter().any(|x| x.id == "s2") {
            s.known_sessions.insert(
                0,
                SessionInfo {
                    id: "s2".to_string(),
                    title: "Nova sessão".to_string(),
                    updated_at: String::new(),
                },
            );
        }
        if let Some(pos) = s.known_sessions.iter().position(|x| x.id == "s2") {
            s.active_session_tab = pos;
        }
        assert_eq!(s.known_sessions[s.active_session_tab].id, "s2");

        let runs = vec![
            AgentRunView {
                run_id: "r1".to_string(),
                team_id: 1,
                agent_id: "developer".to_string(),
                agent_name: "Developer".to_string(),
                role: "implementation".to_string(),
                status: "running".to_string(),
                stage: "Executando ferramenta".to_string(),
                current_tool: "write_file".to_string(),
                steps: 9,
                model: String::new(),
                task: String::new(),
                tool_calls: Vec::new(),
                summary: String::new(),
                error: None,
                started_at: None,
            },
            AgentRunView {
                run_id: "r2".to_string(),
                team_id: 1,
                agent_id: "tester".to_string(),
                agent_name: "Tester".to_string(),
                role: "validation".to_string(),
                status: "queued".to_string(),
                stage: "Na fila".to_string(),
                current_tool: String::new(),
                steps: 0,
                model: String::new(),
                task: String::new(),
                tool_calls: Vec::new(),
                summary: String::new(),
                error: None,
                started_at: None,
            },
            AgentRunView {
                run_id: "r3".to_string(),
                team_id: 1,
                agent_id: "architect".to_string(),
                agent_name: "Architect".to_string(),
                role: "planning".to_string(),
                status: "completed".to_string(),
                stage: "Concluído".to_string(),
                current_tool: String::new(),
                steps: 6,
                model: String::new(),
                task: String::new(),
                tool_calls: Vec::new(),
                summary: String::new(),
                error: None,
                started_at: None,
            },
        ];
        assert_eq!(agent_status_counts(&runs), (1, 1, 1, 0));
        s.agent_runs = runs;
        let line = agents_strip_line(&s, 40);
        let text: String = line.spans.iter().map(|sp| sp.content.as_ref()).collect();
        assert!(text.chars().count() <= 40, "faixa estourou: {text:?}");
        assert!(text.contains("1 rodando"), "resumo faltou: {text:?}");
        let wide = agents_strip_line(&s, 160);
        let wtext: String = wide.spans.iter().map(|sp| sp.content.as_ref()).collect();
        assert!(wtext.contains("developer"), "agente faltou: {wtext:?}");
        assert!(wtext.contains("F4 detalhes"), "dica faltou: {wtext:?}");
    }
    #[test]
    fn human_tool_labels_hide_ids() {
        assert_eq!(
            tool_human_label("web_search", "ratatui layout"),
            "Pesquisando na web: \"ratatui layout\""
        );
        assert_eq!(
            tool_human_label("write_file", "login.html"),
            "Escrevendo arquivo: login.html"
        );
        assert_eq!(
            tool_human_label("read_file", "src/main.rs"),
            "Lendo arquivo: src/main.rs"
        );
        assert_eq!(
            tool_human_label("run_command", "cargo test"),
            "Executando comando: cargo test"
        );
        assert_eq!(tool_human_label("list_dir", "."), "Listando pasta: .");
        assert_eq!(
            tool_human_label("search_files", "login"),
            "Procurando: login"
        );
        let mcp = tool_human_label("mcp__filesystem__read_file", "a.txt");
        assert!(mcp.starts_with("Consultando MCP filesystem:"), "{mcp}");
        assert!(!mcp.contains("mcp__"), "{mcp}");
        for (t, d) in [
            ("web_search", "x"),
            ("write_file", "y"),
            ("run_command", "z"),
        ] {
            assert!(!tool_human_label(t, d).contains(t), "ID vazou: {t}");
        }
    }

    #[test]
    fn context_percent_and_bar() {
        assert_eq!(context_percent(0, 131_072), 0);
        assert_eq!(context_percent(65_536, 131_072), 50);
        assert_eq!(context_percent(200_000, 131_072), 100);
        assert_eq!(context_percent(10, 0), 0);
        let bar = context_bar(65_536, 131_072, 10);
        assert_eq!(bar.chars().count(), 10);
        assert_eq!(bar.matches('█').count(), 5);
    }

    #[test]
    fn usage_event_accumulates_session() {
        let mut s = state();
        s.handle_event(TuiEvent::Usage {
            task_id: 1,
            input_tokens: Some(1000),
            output_tokens: Some(200),
            context_window: Some(131_072),
        });
        s.handle_event(TuiEvent::Usage {
            task_id: 1,
            input_tokens: Some(1500),
            output_tokens: Some(300),
            context_window: Some(131_072),
        });
        assert_eq!(s.last_input_tokens, Some(1500));
        assert_eq!(s.session_input_tokens, 2500);
        assert_eq!(s.session_output_tokens, 500);
        assert_eq!(s.usage_requests, 2);
        assert_eq!(s.context_used_tokens(), 1500);
        let u = s.usage_detail();
        assert!(u.contains("1.5k entrada"), "{u}");
        assert!(u.contains("2 requisições"), "{u}");
        let c = s.context_detail();
        assert!(c.contains("reportado pelo provedor"), "{c}");
    }

    #[test]
    fn usage_fallback_estimated_labeled() {
        let mut s = state();
        s.push_message(Author::User, "olá mundo");
        assert_eq!(s.last_input_tokens, None);
        assert!(s.context_label().contains("est."), "{}", s.context_label());
        assert!(
            s.usage_detail().contains("não reportou"),
            "{}",
            s.usage_detail()
        );
    }

    #[test]
    fn slash_usage_and_todos_registered() {
        let names: Vec<&str> = SLASH_COMMANDS.iter().map(|c| c.name).collect();
        assert!(names.contains(&"/usage"));
        assert!(names.contains(&"/todos"));
        let mut s = state();
        s.push_message(Author::User, "criar login");
        assert!(s.todos_detail().contains("criar login"));
        assert!(s.todos_detail().contains("[x]"));
    }
}
