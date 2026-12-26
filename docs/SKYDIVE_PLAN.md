# Skydive-like AI Computer Control â€” Plan de ImplementaÃ§Ã£o para AORYU

## VisÃ£o Geral

Esta funcionalidade permite que o AORYU funcione como um agente de controle de computador (similar ao Skydive da OpenAI), onde o modelo de IA pode:

- Ver a tela do usuÃ¡rio em tempo real (live video feed)
- Controlar mouse, teclado e navegaÃ§Ã£o de aplicativos
- Exibir overlay com anotaÃ§Ãµes, destaques e texto explicativo
- Usar cursor personalizado quando a IA estÃ¡ ativa
- Aceitar comandos por voz ou texto
- Parar a qualquer momento com botÃ£o/tecla de emergÃªncia

## Arquitetura Proposta

### Componentes Principais

```
AORYU-SKYDIVE/
â”œâ”€â”€ crates/
â”‚   â”œâ”€â”€ aoryu-skydive/          # Novo crate para controle de computador
â”‚   â”‚   â”œâ”€â”€ src/
â”‚   â”‚   â”‚   â”œâ”€â”€ lib.rs          # API principal
â”‚   â”‚   â”‚   â”œâ”€â”€ capture.rs      # Captura de tela em tempo real
â”‚   â”‚   â”‚   â”œâ”€â”€ overlay.rs      # Overlay visual (anotaÃ§Ãµes, highlights)
â”‚   â”‚   â”‚   â”œâ”€â”€ cursor.rs       # Cursor personalizado da IA
â”‚   â”‚   â”‚   â”œâ”€â”€ input.rs        # Controle de mouse/teclado
â”‚   â”‚   â”‚   â”œâ”€â”€ voice.rs        # Input por voz (STT)
â”‚   â”‚   â”‚   â”œâ”€â”€ safety.rs       # Controles de seguranÃ§a
â”‚   â”‚   â”‚   â””â”€â”€ main.rs         # Entry point standalone (opcional)
â”‚   â”‚   â””â”€â”€ Cargo.toml
â”‚   â””â”€â”€ aoryu-cli/              # IntegraÃ§Ã£o com CLI
â”‚       â””â”€â”€ src/
â”‚           â””â”€â”€ skydive.rs      # Comando CLI `aoryu skydive`
â”œâ”€â”€ web/                        # Overlay web (Tauri/Electron ou nativo)
â”‚   â””â”€â”€ skydive/
â”‚       â”œâ”€â”€ overlay.html        # Overlay transparente
â”‚       â”œâ”€â”€ overlay.css         # Estilos do overlay
â”‚       â””â”€â”€ overlay.js          # LÃ³gica do overlay
â””â”€â”€ docs/
    â””â”€â”€ SKYDIVE_PLAN.md        # Este documento
```

## Fases de ImplementaÃ§Ã£o

### Fase 1: Captura de Tela em Tempo Real

**Objetivo:** Capturar a tela do usuÃ¡rio continuamente (live video feed) para o modelo de IA.

**Tarefas:**
- [ ] Adicionar dependÃªncias: `screenshots`, `image`, `imageproc`
- [ ] Implementar `capture.rs`:
  - `ScreenCapture::new()` â€” detecta monitores disponÃ­veis
  - `ScreenCapture::capture_frame()` â€” captura um frame (RGBA)
  - `ScreenCapture::start_stream(fps)` â€” inicia stream contÃ­nuo
  - `ScreenCapture::stop_stream()` â€” para o stream
- [ ] Converter frames para base64/PNG para envio ao modelo
- [ ] Implementar throttling para nÃ£o sobrecarregar a CPU/GPU
- [ ] Testar em Windows (screen capture via DXGI ou GDI)

**DependÃªncias:**
```toml
[dependencies]
screenshots = "0.8"
image = "0.25"
imageproc = "0.25"
```

**MÃ³dulo `capture.rs`:**
```rust
pub struct ScreenCapture {
    monitor: Monitor,
    stream_active: bool,
    fps: u32,
}

impl ScreenCapture {
    pub fn new() -> Result<Self, anyhow::Error>;
    pub fn capture_frame(&self) -> Result<Vec<u8>, anyhow::Error>;
    pub fn start_stream(&mut self, fps: u32) -> Result<(), anyhow::Error>;
    pub fn stop_stream(&mut self);
    pub fn is_active(&self) -> bool;
}
```

### Fase 2: Overlay Visual (AnotaÃ§Ãµes e Destaques)

**Objetivo:** Exibir overlay transparente sobre a tela com anotaÃ§Ãµes, destaques e texto explicativo.

**Tarefas:**
- [ ] Implementar overlay transparente (usando `windows` crate ou `tauri`)
- [ ] Criar sistema de anotaÃ§Ãµes:
  - CÃ­rculos de destaque (highlight)
  - Setas indicadoras
  - Texto flutuante
  - RetÃ¢ngulos de seleÃ§Ã£o
- [ ] Implementar `overlay.rs`:
  - `Overlay::new()` â€” cria janela transparente sobre a tela
  - `Overlay::draw_highlight(x, y, w, h)` â€” destaca Ã¡rea
  - `Overlay::draw_arrow(from, to)` â€” desenha seta
  - `Overlay::draw_text(text, x, y)` â€” texto flutuante
  - `Overlay::draw_cursor(x, y)` â€” cursor personalizado da IA
  - `Overlay::clear()` â€” limpa overlay
- [ ] Suporte a mÃºltiplas camadas de overlay
- [ ] AnimaÃ§Ãµes suaves para transiÃ§Ãµes

**DependÃªncias:**
```toml
[dependencies]
windows = { version = "0.58", features = [
    "Win32_Foundation",
    "Win32_Graphics_Gdi",
    "Win32_UI_WindowsAndMessaging",
    "Win32_Graphics_Dwm",
] }
```

**MÃ³dulo `overlay.rs`:**
```rust
pub struct Overlay {
    hwnd: HWND,
    visible: bool,
    annotations: Vec<Annotation>,
}

pub enum Annotation {
    Highlight { x: i32, y: i32, w: i32, h: i32, color: Color },
    Arrow { from: (i32, i32), to: (i32, i32), color: Color },
    Text { text: String, x: i32, y: i32, color: Color },
    Cursor { x: i32, y: i32, style: CursorStyle },
}

impl Overlay {
    pub fn new() -> Result<Self, anyhow::Error>;
    pub fn show(&mut self);
    pub fn hide(&mut self);
    pub fn draw(&mut self, annotations: Vec<Annotation>);
    pub fn clear(&mut self);
    pub fn is_visible(&self) -> bool;
}
```

### Fase 3: Cursor Personalizado da IA

**Objetivo:** Mostrar cursor personalizado quando a IA estÃ¡ controlando o computador.

**Tarefas:**
- [ ] Criar cursor visual (seta azul com animaÃ§Ã£o de "pulsing")
- [ ] Implementar `cursor.rs`:
  - `Cursor::new()` â€” cria cursor personalizado
  - `Cursor::move_to(x, y)` â€” move cursor
  - `Cursor::click()` â€” animaÃ§Ã£o de clique
  - `Cursor::hide()` â€” esconde cursor
  - `Cursor::show()` â€” mostra cursor
- [ ] Suporte a diferentes estilos de cursor (seta, mÃ£o, texto)
- [ ] AnimaÃ§Ã£o de transiÃ§Ã£o suave entre posiÃ§Ãµes

**MÃ³dulo `cursor.rs`:**
```rust
pub struct Cursor {
    x: i32,
    y: i32,
    visible: bool,
    style: CursorStyle,
}

pub enum CursorStyle {
    Arrow,
    Hand,
    Text,
    Loading,
}

impl Cursor {
    pub fn new() -> Self;
    pub fn move_to(&mut self, x: i32, y: i32);
    pub fn click(&mut self);
    pub fn set_style(&mut self, style: CursorStyle);
    pub fn show(&mut self);
    pub fn hide(&mut self);
    pub fn position(&self) -> (i32, i32);
}
```

### Fase 4: Controle de Mouse e Teclado

**Objetivo:** Permitir que a IA controle mouse e teclado do computador.

**Tarefas:**
- [ ] Implementar `input.rs`:
  - `InputController::move_mouse(x, y)` â€” move mouse
  - `InputController::click(button)` â€” clique
  - `InputController::double_click()` â€” duplo clique
  - `InputController::type_text(text)` â€” digita texto
  - `InputController::press_key(key)` â€” pressiona tecla
  - `InputController::scroll(amount)` â€” rola pÃ¡gina
  - `InputController::drag(from, to)` â€” arrasta
- [ ] Usar `windows` crate (SendInput) ou `enigo` crate
- [ ] Adicionar delays configurÃ¡veis entre aÃ§Ãµes
- [ ] Implementar modo "preview" (mostra o que vai fazer antes de fazer)

**DependÃªncias:**
```toml
[dependencies]
enigo = "0.2"
```

**MÃ³dulo `input.rs`:**
```rust
pub struct InputController {
    enigo: enigo::Enigo,
    delay_ms: u64,
    preview_mode: bool,
}

impl InputController {
    pub fn new() -> Result<Self, anyhow::Error>;
    pub fn move_mouse(&mut self, x: i32, y: i32);
    pub fn click(&mut self, button: MouseButton);
    pub fn double_click(&mut self);
    pub fn type_text(&mut self, text: &str);
    pub fn press_key(&mut self, key: Key);
    pub fn scroll(&mut self, amount: i32);
    pub fn drag(&mut self, from: (i32, i32), to: (i32, i32));
    pub fn set_delay(&mut self, ms: u64);
    pub fn set_preview_mode(&mut self, enabled: bool);
}
```

### Fase 5: Controle de SeguranÃ§a

**Objetivo:** Garantir que o usuÃ¡rio sempre tenha controle e possa parar a IA.

**Tarefas:**
- [ ] Implementar `safety.rs`:
  - `SafetyController::new()` â€” inicializa controles de seguranÃ§a
  - `SafetyController::check_permission(action)` â€” verifica se aÃ§Ã£o Ã© permitida
  - `SafetyController::emergency_stop()` â€” para tudo imediatamente
  - `SafetyController::is_stopped()` â€” verifica se foi parado
- [ ] Hotkey global: `Esc` duas vezes ou botÃ£o "Stop"
- [ ] DetecÃ§Ã£o de movimento do mouse do usuÃ¡rio (takeover)
- [ ] ConfirmaÃ§Ã£o antes de aÃ§Ãµes sensÃ­veis (enviar mensagem, deletar arquivo)
- [ ] Log de todas as aÃ§Ãµes realizadas

**MÃ³dulo `safety.rs`:**
```rust
pub struct SafetyController {
    emergency_stop: bool,
    user_moved_mouse: bool,
    allowed_actions: HashSet<ActionType>,
    action_log: Vec<ActionLog>,
}

impl SafetyController {
    pub fn new() -> Self;
    pub fn emergency_stop(&mut self);
    pub fn is_stopped(&self) -> bool;
    pub fn reset(&mut self);
    pub fn check_permission(&self, action: &Action) -> bool;
    pub fn log_action(&mut self, action: ActionLog);
    pub fn user_took_over(&mut self);
}
```

### Fase 6: Input por Voz (STT)

**Objetivo:** Aceitar comandos por voz em tempo real.

**Tarefas:**
- [ ] Integrar com mÃ³dulo de Ã¡udio existente (`audio_lib.rs`)
- [ ] Implementar `voice.rs`:
  - `VoiceInput::new()` â€” inicializa STT
  - `VoiceInput::start_listening()` â€” comeÃ§a a escutar
  - `VoiceInput::stop_listening()` â€” para de escutar
  - `VoiceInput::get_transcript()` â€” retorna texto transcrito
- [ ] Usar Whisper para transcriÃ§Ã£o em tempo real
- [ ] Detectar fim de fala (VAD - Voice Activity Detection)
- [ ] Integrar com o loop do agente AORYU

**MÃ³dulo `voice.rs`:**
```rust
pub struct VoiceInput {
    capture: AudioCapture,
    transcribing: bool,
}

impl VoiceInput {
    pub fn new() -> Result<Self, anyhow::Error>;
    pub fn start_listening(&mut self) -> Result<(), anyhow::Error>;
    pub fn stop_listening(&mut self) -> Result<String, anyhow::Error>;
    pub fn is_listening(&self) -> bool;
}
```

### Fase 7: IntegraÃ§Ã£o com o Agente AORYU

**Objetivo:** Conectar o Skydive ao loop do agente existente.

**Tarefas:**
- [ ] Criar ferramentas (tools) para o agente:
  - `screen_capture` â€” captura tela atual
  - `mouse_move` â€” move mouse para coordenadas
  - `mouse_click` â€” clica em posiÃ§Ã£o
  - `keyboard_type` â€” digita texto
  - `keyboard_press` â€” pressiona tecla
  - `screen_annotate` â€” anota na tela
  - `overlay_show` â€” mostra overlay
  - `overlay_hide` â€” esconde overlay
- [ ] Integrar com `run_agent_loop` existente
- [ ] Adicionar modo "Skydive" ao AgentMode
- [ ] Implementar permissÃµes por aÃ§Ã£o (safety controller)

**Tools para o agente:**
```rust
// tools.rs additions
pub fn skydive_screen_capture() -> Result<String, anyhow::Error>;
pub fn skydive_mouse_move(x: i32, y: i32) -> Result<(), anyhow::Error>;
pub fn skydive_mouse_click(button: &str) -> Result<(), anyhow::Error>;
pub fn skydive_keyboard_type(text: &str) -> Result<(), anyhow::Error>;
pub fn skydive_keyboard_press(key: &str) -> Result<(), anyhow::Error>;
pub fn skydive_annotate(text: &str, x: i32, y: i32) -> Result<(), anyhow::Error>;
pub fn skydive_overlay_show() -> Result<(), anyhow::Error>;
pub fn skydive_overlay_hide() -> Result<(), anyhow::Error>;
```

### Fase 8: CLI e Comandos

**Objetivo:** Adicionar comandos CLI para iniciar o Skydive.

**Tarefas:**
- [ ] Adicionar comando `aoryu skydive` ao CLI
- [ ] Adicionar comando `/skydive` Ã  TUI (se mantida)
- [ ] Implementar flags:
  - `--overlay` â€” habilita overlay
  - `--voice` â€” habilita input por voz
  - `--fps N` â€” FPS de captura de tela
  - `--cursor` â€” habilita cursor personalizado
- [ ] Integrar com configuraÃ§Ã£o existente

**Comando CLI:**
```bash
aoryu skydive [--overlay] [--voice] [--fps 10] [--cursor]
```

### Fase 9: Interface Visual (Overlay Web)

**Objetivo:** Criar interface web para o overlay (opcional, pode ser nativo).

**Tarefas:**
- [ ] Criar `web/skydive/overlay.html` com canvas transparente
- [ ] Implementar desenho de anotaÃ§Ãµes via JavaScript
- [ ] WebSocket para comunicaÃ§Ã£o com o backend Rust
- [ ] AnimaÃ§Ãµes CSS para transiÃ§Ãµes suaves
- [ ] Suporte a dark/light mode

## DependÃªncias Adicionais (Cargo.toml)

```toml
[dependencies]
screenshots = "0.8"       # Captura de tela
image = "0.25"            # Processamento de imagem
imageproc = "0.25"        # Processamento de imagem
enigo = "0.2"             # Controle de mouse/teclado
windows = { version = "0.58", features = [
    "Win32_Foundation",
    "Win32_Graphics_Gdi",
    "Win32_UI_WindowsAndMessaging",
    "Win32_Graphics_Dwm",
] }                       # Overlay transparente (Windows)
```

## SeguranÃ§a e PermissÃµes

### AÃ§Ãµes que requerem confirmaÃ§Ã£o:
- Enviar mensagens (email, chat, etc.)
- Deletar arquivos
- Modificar configuraÃ§Ãµes do sistema
- Instalar software
- Executar comandos de terminal

### AÃ§Ãµes permitidas automaticamente:
- Mover mouse
- Clicar em botÃµes
- Digitar texto em campos
- Rolar pÃ¡ginas
- Abrir/fechar aplicativos

### Controles de emergÃªncia:
- `Esc` duas vezes â†’ para tudo imediatamente
- BotÃ£o "Stop" na tela â†’ para tudo
- Movimento do mouse do usuÃ¡rio â†’ takeover (IA para, usuÃ¡rio assume)
- Timeout de inatividade â†’ para apÃ³s 30s sem aÃ§Ã£o

## Testes e ValidaÃ§Ã£o

### Testes unitÃ¡rios:
- [ ] Captura de tela retorna frame vÃ¡lido
- [ ] Overlay desenha anotaÃ§Ãµes corretamente
- [ ] Cursor move para posiÃ§Ã£o especificada
- [ ] Input controller executa aÃ§Ãµes
- [ ] Safety controller bloqueia aÃ§Ãµes nÃ£o permitidas

### Testes de integraÃ§Ã£o:
- [ ] Skydive inicia sem erros
- [ ] Captura de tela funciona em tempo real
- [ ] Overlay aparece sobre aplicativos
- [ ] Controle de mouse funciona
- [ ] Controle de teclado funciona
- [ ] Voz Ã© transcrita corretamente
- [ ] BotÃ£o de emergÃªncia para execuÃ§Ã£o

### Testes de desempenho:
- [ ] Captura de tela nÃ£o impacta FPS do sistema
- [ ] Overlay nÃ£o causa lag
- [ ] Controle de input tem latÃªncia < 50ms

## Cronograma Estimado

| Fase | DescriÃ§Ã£o | Estimativa |
|------|-----------|------------|
| 1 | Captura de tela | 2-3 dias |
| 2 | Overlay visual | 3-4 dias |
| 3 | Cursor personalizado | 1-2 dias |
| 4 | Controle de mouse/teclado | 2-3 dias |
| 5 | Controles de seguranÃ§a | 2-3 dias |
| 6 | Input por voz | 2-3 dias |
| 7 | IntegraÃ§Ã£o com agente | 3-4 dias |
| 8 | CLI e comandos | 1-2 dias |
| 9 | Interface web overlay | 2-3 dias |

**Total estimado:** 18-27 dias de desenvolvimento

## ReferÃªncias

- [OpenAI Skydive](https://openai.com/index/meet-skydive) â€” ReferÃªncia principal
- [OpenAI Computer Use API](https://platform.openai.com/docs/guides/tools-computer-use) â€” API de computer use
- [enigo crate](https://crates.io/crates/enigo) â€” Controle de mouse/teclado em Rust
- [screenshots crate](https://crates.io/crates/screenshots) â€” Captura de tela em Rust
- [windows crate](https://crates.io/crates/windows) â€” APIs do Windows

## Notas de ImplementaÃ§Ã£o

1. **Cross-platform:** ComeÃ§ar com Windows (via `windows` crate), depois expandir para Linux (X11/Wayland) e macOS (CoreGraphics)
2. **Performance:** Usar threads separadas para captura de tela e processamento de IA
3. **MemÃ³ria:** Limitar buffer de frames para nÃ£o crescer sem limite (mÃ¡ximo 30 frames em memÃ³ria)
4. **SeguranÃ§a:** Sempre verificar permissÃµes antes de aÃ§Ãµes sensÃ­veis
5. **Feedback visual:** Overlay deve ser sempre visÃ­vel quando IA estÃ¡ ativa
6. **Takeover do usuÃ¡rio:** Movimento do mouse do usuÃ¡rio deve pausar a IA imediatamente

---

*Documento criado para o projeto AORYU â€” The Blue Dragon Engine*
*Data: 2026-12-26*
*Status: PLANO â€” aguardando aprovaÃ§Ã£o para implementaÃ§Ã£o*
