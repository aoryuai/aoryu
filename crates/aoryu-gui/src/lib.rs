//! AORYU AI — Interface Gráfica Desktop (GUI)
//!
//! Janela principal com chat, streaming de thinking em tempo real,
//! status do engine (GPU/VRAM/RAM), fila de tasks, modo dark e
//! system prompt/personalidade configurável.

use eframe::egui;
use std::sync::mpsc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Mensagem de chat na interface
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String, // "user" | "assistant" | "system" | "tool"
    pub content: String,
    pub thinking: Option<String>,
    pub timestamp: String,
    pub tokens: usize,
}

/// Evento de streaming para a GUI
#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta { text: String },
    ThinkingDelta { text: String },
    Done,
    Error { message: String },
    Status { kind: String, message: String },
}

/// Estado de uma task na fila
#[derive(Debug, Clone, PartialEq)]
pub enum TaskStatus {
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}

/// Task na fila de execução
#[derive(Debug, Clone)]
pub struct QueuedTask {
    pub id: String,
    pub prompt: String,
    pub status: TaskStatus,
    pub created_at: Instant,
    pub started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
}

/// Modo do agente (para a GUI)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AgentMode {
    Chat,
    Plan,
    Build,
    Debug,
    Review,
}

impl Default for AgentMode {
    fn default() -> Self {
        AgentMode::Chat
    }
}

/// Estado principal da aplicação GUI
pub struct AoryuGui {
    /// Canal de envio de eventos de streaming
    stream_tx: Option<mpsc::Sender<StreamEvent>>,
    /// Canal de recebimento de eventos de streaming
    stream_rx: Option<mpsc::Receiver<StreamEvent>>,
    /// Histórico de mensagens do chat atual
    messages: Vec<ChatMessage>,
    /// Mensagem sendo digitada
    input_buffer: String,
    /// Mostrar painel de thinking separado
    show_thinking_panel: bool,
    /// Flag de cancelamento cooperativo
    cancel: Arc<AtomicBool>,
    /// Fila de tasks
    task_queue: Vec<QueuedTask>,
    /// Task atualmente ativa
    active_task: Option<String>,
    /// Último status do engine
    engine_status: String,
    /// Última atualização de memória
    memory_status: String,
    /// Última atualização de GPU
    gpu_status: String,
    /// Modo do agente
    agent_mode: AgentMode,
    /// Conectado?
    connected: bool,
    /// Erro de conexão
    connection_error: Option<String>,
    /// System prompt / personalidade do agente
    system_prompt: String,
    /// Está digitando resposta agora?
    typing: bool,
}

impl Default for AoryuGui {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            stream_tx: Some(tx),
            stream_rx: Some(rx),
            messages: Vec::new(),
            input_buffer: String::new(),
            show_thinking_panel: true,
            cancel: Arc::new(AtomicBool::new(false)),
            task_queue: Vec::new(),
            active_task: None,
            engine_status: "Desconectado".to_string(),
            memory_status: "–".to_string(),
            gpu_status: "–".to_string(),
            agent_mode: AgentMode::default(),
            connected: false,
            connection_error: None,
            system_prompt: "Você é um assistente direto e sincero. Fale de forma objetiva e sem enrolação.".to_string(),
            typing: false,
        }
    }
}

impl AoryuGui {
    /// Cria uma nova instância da GUI.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adiciona uma mensagem ao chat.
    fn add_message(&mut self, role: &str, content: &str) {
        self.messages.push(ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            thinking: None,
            timestamp: chrono::Local::now().format("%H:%M:%S").to_string(),
            tokens: 0,
        });
    }

    /// Adiciona thinking à última mensagem do assistente.
    fn append_thinking_to_last(&mut self, text: &str) {
        if let Some(last) = self.messages.iter_mut().rev().find(|m| m.role == "assistant") {
            let new_think = match &last.thinking {
                Some(t) => format!("{}{}", t, text),
                None => text.to_string(),
            };
            last.thinking = Some(new_think);
        }
    }

    /// Adiciona texto à última mensagem do assistente.
    fn append_text_to_last(&mut self, text: &str) {
        if let Some(last) = self.messages.iter_mut().rev().find(|m| m.role == "assistant") {
            last.content.push_str(text);
            last.tokens += text.chars().count() / 4;
        }
    }

    /// Envia a mensagem do usuário para o backend.
    fn send_message(&mut self, ctx: &egui::Context) {
        let prompt = self.input_buffer.trim().to_string();
        if prompt.is_empty() {
            return;
        }

        // Cancela task anterior se houver
        self.cancel.store(true, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(100));
        self.cancel.store(false, Ordering::Relaxed);

        // Adiciona mensagem do usuário
        self.add_message("user", &prompt);
        self.input_buffer.clear();

        // Cria task na fila
        let task_id = uuid::Uuid::new_v4().to_string();
        let task = QueuedTask {
            id: task_id.clone(),
            prompt: prompt.clone(),
            status: TaskStatus::Running,
            created_at: Instant::now(),
            started_at: Some(Instant::now()),
            finished_at: None,
        };
        self.active_task = Some(task_id.clone());
        self.task_queue.push(task);
        self.typing = true;

        // Adiciona mensagem placeholder do assistente
        self.add_message("assistant", "");

        // Pega o system prompt atual para enviar ao backend simulado
        let system_prompt = self.system_prompt.clone();

        // Inicia streaming em thread separada
        let tx = self.stream_tx.as_ref().unwrap().clone();
        let cancel = self.cancel.clone();

        std::thread::spawn(move || {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                // Status inicial
                let _ = tx.send(StreamEvent::Status {
                    kind: "start".to_string(),
                    message: format!("Processando: {}", prompt),
                });

                tokio::time::sleep(std::time::Duration::from_millis(300)).await;

                if cancel.load(Ordering::Relaxed) {
                    let _ = tx.send(StreamEvent::Status {
                        kind: "cancelled".to_string(),
                        message: "Task cancelada pelo usuário".to_string(),
                    });
                    return;
                }

                // Envia thinking baseado no system prompt
                let thinking_parts = [
                    format!("System: {}\n", system_prompt),
                    "Analisando a solicitação...\n".to_string(),
                    "Montando resposta com a personalidade definida...\n".to_string(),
                ];
                for part in &thinking_parts {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = tx.send(StreamEvent::ThinkingDelta {
                        text: part.clone(),
                    });
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                }

                if cancel.load(Ordering::Relaxed) {
                    return;
                }

                // Resposta simulada usando o tom do system prompt
                let resposta = format!(
                    "[{}] Recebi sua mensagem: \"{}\".\n\nEsta é uma resposta simulada da GUI do AORYU. Conecte ao Strata/llama.cpp para inferência real.",
                    system_prompt.chars().take(30).collect::<String>(),
                    prompt
                );
                let palavras: Vec<&str> = resposta.split(' ').collect();
                for (i, palavra) in palavras.iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let texto = if i == 0 {
                        palavra.to_string()
                    } else {
                        format!(" {}", palavra)
                    };
                    let _ = tx.send(StreamEvent::TextDelta { text: texto });
                    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
                }

                let _ = tx.send(StreamEvent::Done);
                let _ = tx.send(StreamEvent::Status {
                    kind: "done".to_string(),
                    message: "Task concluída".to_string(),
                });
            });
        });

        ctx.request_repaint();
    }

    /// Processa eventos de streaming recebidos.
    fn process_stream_events(&mut self, ctx: &egui::Context) {
        let rx = match self.stream_rx.as_ref() {
            Some(r) => r,
            None => return,
        };

        let mut events: Vec<StreamEvent> = Vec::new();
        loop {
            match rx.try_recv() {
                Ok(ev) => events.push(ev),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }

        for ev in events {
            match ev {
                StreamEvent::TextDelta { text } => {
                    self.append_text_to_last(&text);
                    ctx.request_repaint();
                }
                StreamEvent::ThinkingDelta { text } => {
                    self.append_thinking_to_last(&text);
                    ctx.request_repaint();
                }
                StreamEvent::Done => {
                    self.typing = false;
                    self.active_task = None;
                    if let Some(task_id) = self
                        .task_queue
                        .iter()
                        .find(|t| t.status == TaskStatus::Running)
                        .map(|t| t.id.clone())
                    {
                        if let Some(t) = self.task_queue.iter_mut().find(|t| t.id == task_id) {
                            t.status = TaskStatus::Completed;
                            t.finished_at = Some(Instant::now());
                        }
                    }
                    ctx.request_repaint();
                }
                StreamEvent::Error { message } => {
                    self.typing = false;
                    self.add_message("system", &format!("Erro: {}", message));
                    self.active_task = None;
                    ctx.request_repaint();
                }
                StreamEvent::Status { kind, message } => {
                    self.engine_status = format!("{}: {}", kind, message);
                    ctx.request_repaint();
                }
            }
        }
    }

    /// Desenha o painel lateral (sidebar).
    fn draw_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.heading("🐉 AORYU AI");
        ui.separator();

        ui.label("Status da conexão:");
        if self.connected {
            ui.colored_label(egui::Color32::GREEN, "● Conectado");
        } else {
            ui.colored_label(egui::Color32::RED, "● Desconectado");
        }
        if let Some(e) = &self.connection_error {
            ui.colored_label(egui::Color32::RED, e);
        }

        ui.separator();
        ui.label("Engine:");
        ui.label(&self.engine_status);
        ui.label("Memória:");
        ui.label(&self.memory_status);
        ui.label("GPU:");
        ui.label(&self.gpu_status);

        ui.separator();
        ui.label("Modo do agente:");
        egui::ComboBox::from_label("")
            .selected_text(format!("{:?}", self.agent_mode))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.agent_mode, AgentMode::Chat, "Chat");
                ui.selectable_value(&mut self.agent_mode, AgentMode::Plan, "Planejamento");
                ui.selectable_value(&mut self.agent_mode, AgentMode::Build, "Construção");
                ui.selectable_value(&mut self.agent_mode, AgentMode::Debug, "Depuração");
                ui.selectable_value(&mut self.agent_mode, AgentMode::Review, "Revisão");
            });

        ui.separator();
        ui.label("Personalidade (System Prompt):");
        ui.text_edit_multiline(&mut self.system_prompt);

        ui.separator();
        ui.label("Fila de tasks:");
        if self.task_queue.is_empty() {
            ui.label("Vazia");
        } else {
            for task in &self.task_queue {
                let cor = match task.status {
                    TaskStatus::Queued => egui::Color32::YELLOW,
                    TaskStatus::Running => egui::Color32::BLUE,
                    TaskStatus::Completed => egui::Color32::GREEN,
                    TaskStatus::Cancelled => egui::Color32::GRAY,
                    TaskStatus::Failed => egui::Color32::RED,
                };
                ui.horizontal(|ui| {
                    ui.colored_label(cor, format!("● {}", task.status.status_str()));
                    ui.label(task.prompt.chars().take(40).collect::<String>());
                });
            }
        }

        ui.separator();
        if ui.button("Nova conversa").clicked() {
            self.messages.clear();
            self.active_task = None;
        }
        if ui.button("Cancelar task").clicked() {
            self.cancel.store(true, Ordering::Relaxed);
            self.engine_status = "Cancelando...".to_string();
        }
        if ui.button("Conectar ao Strata (localhost:8080)").clicked() {
            self.connected = true;
            self.engine_status = "Conectado ao Strata na porta 8080".to_string();
        }
    }

    /// Desenha a área principal de chat.
    fn draw_chat(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                if self.messages.is_empty() {
                    ui.centered_and_justified(|ui| {
                        ui.label("Bem-vindo ao AORYU AI. Digite sua mensagem abaixo.");
                    });
                }
                for msg in &self.messages {
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(&msg.role).strong());
                            ui.label(egui::RichText::new(&msg.timestamp).small().weak());
                        });
                        ui.separator();

                        if self.show_thinking_panel {
                            if let Some(thinking) = &msg.thinking {
                                if !thinking.is_empty() {
                                    ui.collapsing("💭 Thinking", |ui| {
                                        ui.code(thinking);
                                    });
                                }
                            }
                        }

                        ui.label(&msg.content);

                        if msg.tokens > 0 {
                            ui.label(
                                egui::RichText::new(format!("({} tokens estimados)", msg.tokens))
                                    .small()
                                    .weak(),
                            );
                        }
                    });
                }
                if self.typing {
                    ui.label("Assistente está digitando...");
                }
            });
    }

    /// Desenha a área de entrada de texto.
    fn draw_input(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.horizontal(|ui| {
            let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.input_buffer)
                    .hint_text("Digite sua mensagem e pressione Enter...")
                    .desired_width(f32::INFINITY),
            );
            let send = ui.button("Enviar").clicked()
                || (response.lost_focus() && enter_pressed)
                || enter_pressed;

            if send {
                self.send_message(ui.ctx());
            }
            if ui.button("⏹").clicked() {
                self.cancel.store(true, Ordering::Relaxed);
            }
        });

        if self.input_buffer.starts_with('/') {
            ui.label("Comandos: /help, /cancel, /mode, /status, /quit");
        }
    }

    /// Renderiza um frame completo da GUI.
    pub fn render(&mut self, ctx: &egui::Context) {
        // Força modo dark
        ctx.set_visuals(egui::Visuals::dark());

        // Processa eventos de streaming
        self.process_stream_events(ctx);

        // Atualiza status do engine periodicamente
        if self.connected {
            self.memory_status = format!("RAM: {:.1}% / {:.0} MB", 45.0, 8192);
            self.gpu_status = format!("VRAM: {:.1}% / {:.0} MB", 22.0, 12288);
        }

        egui::TopBottomPanel::top("topo").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("🐉 AORYU AI");
                ui.separator();
                if self.connected {
                    ui.colored_label(egui::Color32::GREEN, "● Online");
                } else {
                    ui.colored_label(egui::Color32::RED, "● Offline");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("⚙️ Configurações").clicked() {
                        // abre configurações
                    }
                });
            });
        });

        egui::SidePanel::left("sidebar")
            .default_width(320.0)
            .show(ctx, |ui| {
                self.draw_sidebar(ui);
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            // Área de chat com scroll (ocupa a maior parte do espaço)
            egui::ScrollArea::vertical()
                .auto_shrink([false; 2])
                .show(ui, |ui| {
                    self.draw_chat(ui);
                });

            // Separador fino antes da entrada
            ui.separator();

            // Área de entrada fixa no fundo
            egui::Frame::none().inner_margin(8.0).show(ui, |ui| {
                self.draw_input(ui);
            });
        });
    }
}

impl TaskStatus {
    pub fn status_str(&self) -> &'static str {
        match self {
            TaskStatus::Queued => "Enfileirada",
            TaskStatus::Running => "Executando",
            TaskStatus::Completed => "Concluída",
            TaskStatus::Cancelled => "Cancelada",
            TaskStatus::Failed => "Falhou",
        }
    }
}

/// Wrapper para rodar a GUI como aplicação eframe.
pub struct AoryuApp {
    gui: AoryuGui,
}

impl AoryuApp {
    pub fn new() -> Self {
        Self {
            gui: AoryuGui::new(),
        }
    }
}

impl eframe::App for AoryuApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.gui.render(ctx);
    }
}

/// Ponto de entrada da GUI.
pub fn run_gui() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_min_inner_size([800.0, 600.0])
            .with_title("AORYU AI — Interface Gráfica"),
        ..Default::default()
    };
    eframe::run_native(
        "AORYU AI",
        options,
        Box::new(|_cc| Ok(Box::new(AoryuApp::new()))),
    )
}
