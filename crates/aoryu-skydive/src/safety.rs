use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    ScreenCapture,
    MouseMove,
    MouseClick,
    KeyboardType,
    KeyboardPress,
    Scroll,
    Drag,
    Annotate,
    OverlayShow,
    OverlayHide,
    SystemCommand,
    FileDelete,
    SendMessage,
    Other,
}

impl ActionKind {
    pub fn is_sensitive(&self) -> bool {
        matches!(
            self,
            Self::SystemCommand | Self::FileDelete | Self::SendMessage
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::ScreenCapture => "captura de tela",
            Self::MouseMove => "mover mouse",
            Self::MouseClick => "clique de mouse",
            Self::KeyboardType => "digitar texto",
            Self::KeyboardPress => "pressionar tecla",
            Self::Scroll => "rolagem",
            Self::Drag => "arrastar",
            Self::Annotate => "anotar",
            Self::OverlayShow => "mostrar overlay",
            Self::OverlayHide => "ocultar overlay",
            Self::SystemCommand => "executar comando do sistema",
            Self::FileDelete => "deletar arquivo",
            Self::SendMessage => "enviar mensagem",
            Self::Other => "outra ação",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionLog {
    pub at: String,
    pub kind: ActionKind,
    pub description: String,
    pub allowed: bool,
    pub error: Option<String>,
}

pub struct SafetyController {
    emergency_stopped: bool,
    stop_reason: Option<String>,
    actions: Vec<ActionLog>,
    max_actions: usize,
    require_confirmation_for_sensitive: bool,
    pub confirm_sensitive: Option<std::sync::Arc<dyn Fn(&str) -> bool + Send + Sync>>,
}

impl SafetyController {
    pub fn new() -> Self {
        Self {
            emergency_stopped: false,
            stop_reason: None,
            actions: Vec::new(),
            max_actions: 5000,
            require_confirmation_for_sensitive: true,
            confirm_sensitive: None,
        }
    }

    pub fn emergency_stop(&mut self, reason: &str) {
        self.emergency_stopped = true;
        self.stop_reason = Some(reason.to_string());
        self.log(
            ActionKind::Other,
            &format!("EMERGENCY_STOP: {reason}"),
            true,
            None,
        );
    }

    pub fn is_stopped(&self) -> bool {
        self.emergency_stopped
    }

    pub fn stop_reason(&self) -> Option<String> {
        self.stop_reason.clone()
    }

    pub fn reset(&mut self) {
        self.emergency_stopped = false;
        self.stop_reason = None;
    }

    pub fn ensure_not_stopped(&self) -> Result<()> {
        if self.emergency_stopped {
            return Err(anyhow!(
                "skydive em parada de emergência: {}",
                self.stop_reason.as_deref().unwrap_or("sem motivo")
            ));
        }
        Ok(())
    }

    pub fn check_permission(&self, kind: ActionKind) -> Result<()> {
        self.ensure_not_stopped()?;
        if kind.is_sensitive() && self.require_confirmation_for_sensitive {
            match &self.confirm_sensitive {
                Some(f) if f(&format!("Permitir ação sensível: {}?", kind.label())) => Ok(()),
                Some(_) => Err(anyhow!("ação sensível não aprovada: {}", kind.label())),
                None => Err(anyhow!(
                    "ação sensível '{}' requer confirmação, mas nenhum confirmador está configurado",
                    kind.label()
                )),
            }
        } else {
            Ok(())
        }
    }

    pub fn log(
        &mut self,
        kind: ActionKind,
        description: &str,
        allowed: bool,
        error: Option<String>,
    ) {
        if self.actions.len() >= self.max_actions {
            let drain = self.actions.len() - self.max_actions + 1;
            self.actions.drain(0..drain);
        }
        self.actions.push(ActionLog {
            at: chrono::Utc::now().to_rfc3339(),
            kind,
            description: description.to_string(),
            allowed,
            error,
        });
    }

    pub fn actions(&self) -> &[ActionLog] {
        &self.actions
    }

    pub fn action_count(&self) -> usize {
        self.actions.len()
    }
}

impl Default for SafetyController {
    fn default() -> Self {
        Self::new()
    }
}
