use anyhow::{anyhow, Result};
use enigo::{Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use serde::{Deserialize, Serialize};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MouseButtonKind {
    Left,
    Right,
    Middle,
}

impl MouseButtonKind {
    pub fn from_str_loose(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "right" | "secondary" => Self::Right,
            "middle" => Self::Middle,
            _ => Self::Left,
        }
    }
}

pub struct InputController {
    enigo: Enigo,
    delay_ms: u64,
}

impl InputController {
    pub fn new() -> Result<Self> {
        let enigo = Enigo::new(&Settings::default())
            .map_err(|e| anyhow!("falha ao iniciar controle de input: {e}"))?;
        Ok(Self {
            enigo,
            delay_ms: 30,
        })
    }

    pub fn set_delay_ms(&mut self, ms: u64) {
        self.delay_ms = ms;
    }

    fn pause(&self) {
        if self.delay_ms > 0 {
            thread::sleep(Duration::from_millis(self.delay_ms));
        }
    }

    pub fn move_mouse(&mut self, x: i32, y: i32) -> Result<()> {
        self.enigo
            .move_mouse(x, y, Coordinate::Abs)
            .map_err(|e| anyhow!("falha ao mover mouse: {e}"))?;
        self.pause();
        Ok(())
    }

    pub fn click(&mut self, button: MouseButtonKind) -> Result<()> {
        let b = match button {
            MouseButtonKind::Left => Button::Left,
            MouseButtonKind::Right => Button::Right,
            MouseButtonKind::Middle => Button::Middle,
        };
        self.enigo
            .button(b, Direction::Click)
            .map_err(|e| anyhow!("falha ao clicar mouse: {e}"))?;
        self.pause();
        Ok(())
    }

    pub fn double_click(&mut self) -> Result<()> {
        self.enigo
            .button(Button::Left, Direction::Click)
            .map_err(|e| anyhow!("falha ao clicar mouse: {e}"))?;
        thread::sleep(Duration::from_millis(50));
        self.enigo
            .button(Button::Left, Direction::Click)
            .map_err(|e| anyhow!("falha ao clicar mouse: {e}"))?;
        self.pause();
        Ok(())
    }

    pub fn type_text(&mut self, text: &str) -> Result<()> {
        self.enigo
            .text(text)
            .map_err(|e| anyhow!("falha ao digitar texto: {e}"))?;
        self.pause();
        Ok(())
    }

    pub fn press_key(&mut self, key: &str) -> Result<()> {
        let k = parse_key(key);
        match k {
            ParsedKey::Key(k) => {
                self.enigo
                    .key(k, Direction::Click)
                    .map_err(|e| anyhow!("falha ao pressionar tecla '{key}': {e}"))?;
            }
            ParsedKey::Text(ch) => {
                self.enigo
                    .text(&ch.to_string())
                    .map_err(|e| anyhow!("falha ao pressionar tecla '{key}': {e}"))?;
            }
        }
        self.pause();
        Ok(())
    }

    pub fn scroll(&mut self, amount: i32) -> Result<()> {
        // enigo 0.2: scroll is signed lines; positive up on some platforms.
        let dir = if amount >= 0 { amount } else { amount };
        self.enigo
            .scroll(dir, enigo::Axis::Vertical)
            .map_err(|e| anyhow!("falha ao rolar: {e}"))?;
        self.pause();
        Ok(())
    }

    pub fn drag(&mut self, from: (i32, i32), to: (i32, i32)) -> Result<()> {
        self.move_mouse(from.0, from.1)?;
        self.enigo
            .button(Button::Left, Direction::Press)
            .map_err(|e| anyhow!("falha ao iniciar drag: {e}"))?;
        self.pause();
        self.move_mouse(to.0, to.1)?;
        self.enigo
            .button(Button::Left, Direction::Release)
            .map_err(|e| anyhow!("falha ao finalizar drag: {e}"))?;
        self.pause();
        Ok(())
    }
}

enum ParsedKey {
    Key(Key),
    Text(char),
}

fn parse_key(name: &str) -> ParsedKey {
    let k = name.trim().to_ascii_lowercase();
    let key = match k.as_str() {
        "enter" | "return" => Key::Return,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "backspace" | "bksp" => Key::Backspace,
        "esc" | "escape" => Key::Escape,
        "up" | "arrowup" => Key::UpArrow,
        "down" | "arrowdown" => Key::DownArrow,
        "left" | "arrowleft" => Key::LeftArrow,
        "right" | "arrowright" => Key::RightArrow,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "delete" | "del" => Key::Delete,
        "ctrl" | "control" => Key::Control,
        "alt" => Key::Alt,
        "shift" => Key::Shift,
        "meta" | "win" | "windows" | "command" => Key::Meta,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        _ => {
            let mut chars = name.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                return ParsedKey::Text(ch);
            }
            // fallback: try as text
            return ParsedKey::Text('\n');
        }
    };
    ParsedKey::Key(key)
}
