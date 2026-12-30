//! Temas da TUI ("Blue Dragon" e variantes) + suporte a `NO_COLOR`.
//!
//! Os temas são valores `Color` do Ratatui resolvidos em runtime a partir
//! do nome (`/theme <nome>`). `NO_COLOR` (https://no-color.org) desliga
//! todas as cores quando presente no ambiente, exceto quando um tema
//! explícito é selecionado pelo usuário.

use ratatui::style::Color;
use std::sync::{Mutex, OnceLock};

/// Paleta resolvida de um tema. Todos os desenhos usam estes campos
/// indiretamente via constantes de compatibilidade na maioria dos pontos;
/// os pontos novos (busca, diff, composer) leem daqui através do estado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub name: &'static str,
    pub deep: Color,
    pub electric: Color,
    pub emerald: Color,
    pub amber: Color,
    pub violet: Color,
    pub ink: Color,
    pub ice: Color,
    pub warm_gray: Color,
    pub white: Color,
    pub cyan: Color,
    pub dim: Color,
    /// Fundo do destaque de busca na conversa.
    pub search_bg: Color,
    /// Fundo de linhas adicionadas em diffs.
    pub diff_add_bg: Color,
    /// Fundo de linhas removidas em diffs.
    pub diff_del_bg: Color,
}

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::Rgb(r, g, b)
}

impl ThemePalette {
    /// Mapeia uma constante legada da paleta Blue Dragon para o campo
    /// equivalente deste tema. Com `blue-dragon` é a identidade; com
    /// qualquer outro tema, todo o desenho legado (que usa as constantes
    /// `DEEP`/`ELECTRIC`/... do módulo) passa a usar a paleta ativa sem
    /// reescrever cada span. Cores fora da paleta passam intactas.
    pub fn resolve(&self, color: Color) -> Color {
        match color {
            DEEP => self.deep,
            ELECTRIC => self.electric,
            EMERALD => self.emerald,
            AMBER => self.amber,
            VIOLET => self.violet,
            INK => self.ink,
            ICE => self.ice,
            WARM_GRAY => self.warm_gray,
            WHITE => self.white,
            CYAN => self.cyan,
            DIM => self.dim,
            other => other,
        }
    }

    /// `resolve` + `NO_COLOR`: cor final para um span quando o modo sem
    /// cores está ativo.
    pub fn themed(&self, color: Color, no_color: bool) -> Color {
        if no_color {
            Color::Reset
        } else {
            self.resolve(color)
        }
    }
}

pub const BLUE_DRAGON: ThemePalette = ThemePalette {
    name: "blue-dragon",
    deep: rgb(0x0A, 0x1E, 0x3C),
    electric: rgb(0x1E, 0x88, 0xEE),
    emerald: rgb(0x00, 0xCD, 0x80),
    amber: rgb(0xFF, 0xBF, 0x00),
    violet: rgb(0x7C, 0x3A, 0xED),
    ink: rgb(0x05, 0x0A, 0x14),
    ice: rgb(0x2A, 0x5B, 0x86),
    warm_gray: rgb(0xD0, 0xD0, 0xD0),
    white: rgb(0xFF, 0xFF, 0xFF),
    cyan: rgb(0x22, 0xD3, 0xEE),
    dim: rgb(0x64, 0x74, 0x8B),
    search_bg: rgb(0xFF, 0xBF, 0x00),
    diff_add_bg: rgb(0x06, 0x2E, 0x1F),
    diff_del_bg: rgb(0x3A, 0x10, 0x18),
};

pub const MIDNIGHT: ThemePalette = ThemePalette {
    name: "midnight",
    deep: rgb(0x12, 0x12, 0x1E),
    electric: rgb(0x8B, 0x5C, 0xF6),
    emerald: rgb(0x34, 0xD3, 0x99),
    amber: rgb(0xFB, 0xBF, 0x24),
    violet: rgb(0xF4, 0x72, 0xB5),
    ink: rgb(0x08, 0x08, 0x12),
    ice: rgb(0x6B, 0x72, 0x80),
    warm_gray: rgb(0xD4, 0xD4, 0xD8),
    white: rgb(0xFF, 0xFF, 0xFF),
    cyan: rgb(0xA7, 0x8B, 0xFA),
    dim: rgb(0x71, 0x71, 0x7A),
    search_bg: rgb(0xFB, 0xBF, 0x24),
    diff_add_bg: rgb(0x06, 0x2E, 0x22),
    diff_del_bg: rgb(0x3B, 0x12, 0x24),
};

pub const FOREST: ThemePalette = ThemePalette {
    name: "forest",
    deep: rgb(0x0B, 0x24, 0x18),
    electric: rgb(0x10, 0xB9, 0x81),
    emerald: rgb(0xA3, 0xE6, 0x35),
    amber: rgb(0xFB, 0x92, 0x3C),
    violet: rgb(0x2D, 0xD4, 0xBF),
    ink: rgb(0x05, 0x12, 0x0C),
    ice: rgb(0x3F, 0x62, 0x4E),
    warm_gray: rgb(0xD1, 0xD5, 0xDB),
    white: rgb(0xFF, 0xFF, 0xFF),
    cyan: rgb(0x6E, 0xE7, 0xB7),
    dim: rgb(0x6B, 0x72, 0x80),
    search_bg: rgb(0xFB, 0x92, 0x3C),
    diff_add_bg: rgb(0x14, 0x3D, 0x14),
    diff_del_bg: rgb(0x3A, 0x10, 0x10),
};

pub const MONO: ThemePalette = ThemePalette {
    name: "mono",
    deep: rgb(0x2E, 0x2E, 0x2E),
    electric: rgb(0xE5, 0xE5, 0xE5),
    emerald: rgb(0xFF, 0xFF, 0xFF),
    amber: rgb(0xD4, 0xD4, 0xD4),
    violet: rgb(0xA3, 0xA3, 0xA3),
    ink: rgb(0x0A, 0x0A, 0x0A),
    ice: rgb(0x8A, 0x8A, 0x8A),
    warm_gray: rgb(0xE5, 0xE5, 0xE5),
    white: rgb(0xFF, 0xFF, 0xFF),
    cyan: rgb(0xFF, 0xFF, 0xFF),
    dim: rgb(0x73, 0x73, 0x73),
    search_bg: rgb(0xFF, 0xFF, 0xFF),
    diff_add_bg: rgb(0x26, 0x26, 0x26),
    diff_del_bg: rgb(0x1A, 0x1A, 0x1A),
};

pub const ALL_THEMES: &[ThemePalette] = &[BLUE_DRAGON, MIDNIGHT, FOREST, MONO];

pub fn theme_by_name(name: &str) -> Option<ThemePalette> {
    let n = name.trim().to_ascii_lowercase().replace('_', "-");
    ALL_THEMES
        .iter()
        .copied()
        .find(|t| t.name == n)
        .or_else(|| match n.as_str() {
            "dragon" | "default" | "azul" => Some(BLUE_DRAGON),
            "roxo" | "violeta" => Some(MIDNIGHT),
            "verde" | "floresta" => Some(FOREST),
            "cinza" | "preto-e-branco" => Some(MONO),
            _ => None,
        })
}

/// `NO_COLOR` presente e não vazio (spec: qualquer valor, inclusive vazio,
/// desliga; aqui tratamos vazio como desligado para não surpreender).
pub fn no_color_requested() -> bool {
    std::env::var_os("NO_COLOR")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
}

static NO_COLOR: OnceLock<Mutex<bool>> = OnceLock::new();

/// Modo sem cores ativo? Avaliado uma vez na inicialização.
/// Temas explícitos via `/theme` sempre restauram cores.
pub fn no_color_active() -> bool {
    let m = NO_COLOR.get_or_init(|| Mutex::new(no_color_requested()));
    *m.lock().unwrap_or_else(|p| p.into_inner())
}

pub fn set_no_color(active: bool) {
    let m = NO_COLOR.get_or_init(|| Mutex::new(no_color_requested()));
    *m.lock().unwrap_or_else(|p| p.into_inner()) = active;
}

/// Converte uma cor do tema para `Reset` quando NO_COLOR está ativo.
pub fn c(color: Color, no_color: bool) -> Color {
    if no_color {
        Color::Reset
    } else {
        color
    }
}

// ---------------------------------------------------------------------------
// Constantes de compatibilidade (paleta Blue Dragon) — usadas em todo o
// desenho existente. Pontos novos leem `ThemePalette` do estado.
// ---------------------------------------------------------------------------
pub const DEEP: Color = Color::Rgb(0x0A, 0x1E, 0x3C);
pub const ELECTRIC: Color = Color::Rgb(0x1E, 0x88, 0xEE);
pub const EMERALD: Color = Color::Rgb(0x00, 0xCD, 0x80);
pub const AMBER: Color = Color::Rgb(0xFF, 0xBF, 0x00);
pub const VIOLET: Color = Color::Rgb(0x7C, 0x3A, 0xED);
pub const INK: Color = Color::Rgb(0x05, 0x0A, 0x14);
pub const ICE: Color = Color::Rgb(0x2A, 0x5B, 0x86);
pub const WARM_GRAY: Color = Color::Rgb(0xD0, 0xD0, 0xD0);
pub const WHITE: Color = Color::Rgb(0xFF, 0xFF, 0xFF);
pub const BLACK: Color = Color::Rgb(0x00, 0x00, 0x00);
pub const CYAN: Color = Color::Rgb(0x22, 0xD3, 0xEE);
pub const DIM: Color = Color::Rgb(0x64, 0x74, 0x8B);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn themes_lookup_and_aliases() {
        assert_eq!(theme_by_name("blue-dragon").unwrap().name, "blue-dragon");
        assert_eq!(theme_by_name("MIDNIGHT").unwrap().name, "midnight");
        assert_eq!(theme_by_name("dragon").unwrap().name, "blue-dragon");
        assert!(theme_by_name("inexistente").is_none());
        assert_eq!(ALL_THEMES.len(), 4);
    }

    #[test]
    fn no_color_maps_to_reset() {
        assert_eq!(c(ELECTRIC, true), Color::Reset);
        assert_eq!(c(ELECTRIC, false), ELECTRIC);
    }

    #[test]
    fn resolve_maps_legacy_constants_to_active_theme() {
        // Identidade no tema padrão.
        assert_eq!(BLUE_DRAGON.resolve(ELECTRIC), ELECTRIC);
        assert_eq!(BLUE_DRAGON.resolve(CYAN), CYAN);
        // Outro tema troca a cor, mas mantém o papel semântico.
        assert_eq!(MIDNIGHT.resolve(ELECTRIC), MIDNIGHT.electric);
        assert_eq!(FOREST.resolve(EMERALD), FOREST.emerald);
        assert_eq!(MONO.resolve(DEEP), MONO.deep);
        // Cor fora da paleta passa intacta; NO_COLOR vira Reset.
        assert_eq!(MIDNIGHT.resolve(Color::Yellow), Color::Yellow);
        assert_eq!(MIDNIGHT.themed(ELECTRIC, true), Color::Reset);
        assert_eq!(MIDNIGHT.themed(ELECTRIC, false), MIDNIGHT.electric);
    }
}
