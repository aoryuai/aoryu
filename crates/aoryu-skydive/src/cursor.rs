use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CursorStyle {
    Arrow,
    Hand,
    Text,
    Loading,
}

impl Default for CursorStyle {
    fn default() -> Self {
        Self::Arrow
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CursorState {
    pub x: i32,
    pub y: i32,
    pub visible: bool,
    pub style: CursorStyle,
}

impl Default for CursorState {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            visible: false,
            style: CursorStyle::Arrow,
        }
    }
}
