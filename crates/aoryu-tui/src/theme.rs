//! Paleta "Blue Dragon": azul profundo dominante, ciano, azul-gelo,
//! preto azulado e roxo azulado para detalhes especiais.

use ratatui::style::Color;

pub const DEEP: Color = Color::Rgb(0x0A, 0x1E, 0x3C); // azul profundo (bordas)
pub const ELECTRIC: Color = Color::Rgb(0x2E, 0x7C, 0xFF); // azul elétrico (dragão)
pub const CYAN: Color = Color::Rgb(0x22, 0xD3, 0xEE); // ciano (destaques)
pub const ICE: Color = Color::Rgb(0xBF, 0xDB, 0xFE); // azul-gelo (texto suave)
pub const INK: Color = Color::Rgb(0x05, 0x0A, 0x14); // preto azulado (fundo)
pub const VIOLET: Color = Color::Rgb(0x7C, 0x3A, 0xED); // roxo azulado (detalhes)
pub const DIM: Color = Color::Rgb(0x64, 0x74, 0x8B); // cinza-azulado (secundário)
pub const WHITE: Color = Color::Rgb(0xFF, 0xFF, 0xFF);
