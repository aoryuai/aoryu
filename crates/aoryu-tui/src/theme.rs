//! Paleta "Blue Dragon" – cores ricas para terminal colorido
//! Ciano elétrico, verde esmeralda, âmbar e roxo para destaque.

use ratatui::style::Color;

pub const DEEP: Color = Color::Rgb(0x0A, 0x1E, 0x3C);       // fundo profundo (bordas)
pub const ELECTRIC: Color = Color::Rgb(0x1E, 0x88, 0xEE); // ciano elétrico (texto principal)
pub const EMERALD: Color = Color::Rgb(0x00, 0xCD, 0x80); // verde esmeralda (sucesso/positive)
pub const AMBER: Color = Color::Rgb(0xFF, 0xBF, 0x00); // âmbar (aviso/alert)
pub const VIOLET: Color = Color::Rgb(0x7C, 0x3A, 0xED); // roxo (informações)
pub const INK: Color = Color::Rgb(0x05, 0x0A, 0x14); // quase preto (fundo)
pub const ICE: Color = Color::Rgb(0x2A, 0x5B, 0x86); // azul gelado (secundário)
pub const WARM_GRAY: Color = Color::Rgb(0xD0, 0xD0, 0xD0); // cinza quente (texto neutro)
pub const WHITE: Color = Color::Rgb(0xFF, 0xFF, 0xFF);
pub const BLACK: Color = Color::Rgb(0x00, 0x00, 0x00);
// Compatibilidade com usos existentes em lib.rs (nomes da paleta anterior):
pub const CYAN: Color = Color::Rgb(0x22, 0xD3, 0xEE); // ciano (destaques)
pub const DIM: Color = Color::Rgb(0x64, 0x74, 0x8B); // cinza-azulado (secundário)
