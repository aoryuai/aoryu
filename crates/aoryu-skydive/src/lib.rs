//! AORYU Skydive — controle de computador (captura de tela, input, overlay, segurança).
//!
//! Inspirado no conceito "computer use": o agente vê a tela e pode agir (com
//! controles de segurança). Este crate fornece os primitivos; a integração com
//! o agente/CLI/desktop fica nas camadas acima.

pub mod capture;
pub mod cursor;
pub mod input;
pub mod overlay;
pub mod safety;
pub mod voice;

pub use capture::{CaptureFrame, ScreenCapture};
pub use cursor::{CursorState, CursorStyle};
pub use input::{InputController, MouseButtonKind};
pub use overlay::{Annotation, AnnotationKind, OverlayState};
pub use safety::{ActionKind, ActionLog, SafetyController};

use anyhow::Result;
use parking_lot::Mutex;
use std::sync::Arc;

/// Estado compartilhado de uma sessão Skydive.
#[derive(Clone)]
pub struct SkydiveSession {
    inner: Arc<Mutex<SkydiveState>>,
}

struct SkydiveState {
    capture: ScreenCapture,
    input: InputController,
    safety: SafetyController,
    cursor: CursorState,
    overlay: OverlayState,
    running: bool,
}

impl SkydiveSession {
    pub fn new() -> Result<Self> {
        Ok(Self {
            inner: Arc::new(Mutex::new(SkydiveState {
                capture: ScreenCapture::new()?,
                input: InputController::new()?,
                safety: SafetyController::new(),
                cursor: CursorState::default(),
                overlay: OverlayState::default(),
                running: false,
            })),
        })
    }

    pub fn start(&self) {
        let mut s = self.inner.lock();
        s.running = true;
        s.safety.reset();
    }

    pub fn stop(&self) {
        let mut s = self.inner.lock();
        s.running = false;
        s.safety.emergency_stop("stopped by user");
    }

    pub fn is_running(&self) -> bool {
        self.inner.lock().running
    }

    pub fn capture_frame(&self) -> Result<CaptureFrame> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        let frame = s.capture.capture_frame()?;
        s.safety
            .log(ActionKind::ScreenCapture, "captured frame", true, None);
        Ok(frame)
    }

    pub fn move_mouse(&self, x: i32, y: i32) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::MouseMove)?;
        s.input.move_mouse(x, y)?;
        s.cursor.x = x;
        s.cursor.y = y;
        s.safety.log(
            ActionKind::MouseMove,
            &format!("move_to({x},{y})"),
            true,
            None,
        );
        Ok(())
    }

    pub fn click(&self, button: MouseButtonKind) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::MouseClick)?;
        s.input.click(button)?;
        s.safety.log(
            ActionKind::MouseClick,
            &format!("click({button:?})"),
            true,
            None,
        );
        Ok(())
    }

    pub fn double_click(&self) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::MouseClick)?;
        s.input.double_click()?;
        s.safety
            .log(ActionKind::MouseClick, "double_click", true, None);
        Ok(())
    }

    pub fn type_text(&self, text: &str) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::KeyboardType)?;
        s.input.type_text(text)?;
        s.safety.log(
            ActionKind::KeyboardType,
            &format!("type_text({} chars)", text.chars().count()),
            true,
            None,
        );
        Ok(())
    }

    pub fn press_key(&self, key: &str) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::KeyboardPress)?;
        s.input.press_key(key)?;
        s.safety.log(
            ActionKind::KeyboardPress,
            &format!("press_key({key})"),
            true,
            None,
        );
        Ok(())
    }

    pub fn scroll(&self, amount: i32) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::Scroll)?;
        s.input.scroll(amount)?;
        s.safety
            .log(ActionKind::Scroll, &format!("scroll({amount})"), true, None);
        Ok(())
    }

    pub fn drag(&self, from_x: i32, from_y: i32, to_x: i32, to_y: i32) -> Result<()> {
        let mut s = self.inner.lock();
        s.safety.ensure_not_stopped()?;
        s.safety.check_permission(ActionKind::Drag)?;
        s.input.drag((from_x, from_y), (to_x, to_y))?;
        s.cursor.x = to_x;
        s.cursor.y = to_y;
        s.safety.log(
            ActionKind::Drag,
            &format!("drag({from_x},{from_y})->({to_x},{to_y})"),
            true,
            None,
        );
        Ok(())
    }

    pub fn emergency_stop(&self, reason: &str) {
        let mut s = self.inner.lock();
        s.running = false;
        s.safety.emergency_stop(reason);
    }

    pub fn status(&self) -> serde_json::Value {
        let s = self.inner.lock();
        serde_json::json!({
            "running": s.running,
            "stopped": s.safety.is_stopped(),
            "stop_reason": s.safety.stop_reason(),
            "cursor": { "x": s.cursor.x, "y": s.cursor.y, "style": format!("{:?}", s.cursor.style), "visible": s.cursor.visible },
            "overlay_visible": s.overlay.visible,
            "actions_logged": s.safety.action_count(),
            "screen": s.capture.info(),
        })
    }

    pub fn action_log(&self) -> Vec<ActionLog> {
        self.inner.lock().safety.actions().to_vec()
    }

    pub fn overlay_state(&self) -> OverlayState {
        self.inner.lock().overlay.clone()
    }

    pub fn set_overlay(&self, overlay: OverlayState) {
        self.inner.lock().overlay = overlay;
    }

    pub fn add_annotation(&self, ann: Annotation) {
        self.inner.lock().overlay.annotations.push(ann);
    }

    pub fn clear_annotations(&self) {
        self.inner.lock().overlay.annotations.clear();
    }
}
