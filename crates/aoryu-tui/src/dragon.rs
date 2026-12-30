//! AORYU — o dragão japonês tecnológico (arte original).
//!
//! Estados: Dormindo, Despertando, Observando, Pensando, Trabalhando,
//! Carregando Energia, Concluído, Alerta, Furioso.
//! Versões Unicode e ASCII (fallback). Animação econômica: poucos quadros,
//! FPS configurável e modo de movimento reduzido.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragonState {
    Sleeping,
    Awakening,
    Watching,
    Thinking,
    Working,
    Charging,
    Done,
    Alert,
    Furious,
}

impl DragonState {
    pub fn label(&self) -> &'static str {
        match self {
            DragonState::Sleeping => "DORMINDO",
            DragonState::Awakening => "DESPERTANDO",
            DragonState::Watching => "OBSERVANDO",
            DragonState::Thinking => "PENSANDO",
            DragonState::Working => "TRABALHANDO",
            DragonState::Charging => "CARREGANDO ENERGIA",
            DragonState::Done => "CONCLUÍDO",
            DragonState::Alert => "ALERTA",
            DragonState::Furious => "FURIOSO",
        }
    }
}

/// Retorna os quadros de animação para um estado.
/// `unicode=false` usa apenas ASCII (terminais incompatíveis).
pub fn frames(state: DragonState, unicode: bool) -> Vec<Vec<&'static str>> {
    if unicode {
        unicode_frames(state)
    } else {
        ascii_frames(state)
    }
}

/// Quadros animados simples (2 quadros alternados) para estados ativos.
fn unicode_frames(state: DragonState) -> Vec<Vec<&'static str>> {
    match state {
        DragonState::Sleeping => vec![vec![
            "        ╭─⛩─╮        ",
            "      ╱◕‿◕╲  💤     ",
            "     ╱  ▄▄  ╲        ",
            "    ╱  ╲__/  ╲  〜   ",
            "   ╰━━┳━━┳━━╯       ",
            "      ┃  ┃  ｚｚ     ",
        ]],
        DragonState::Awakening => vec![
            vec![
                "        ╭─⛩─╮        ",
                "      ╱◔‿◔╲  ✨     ",
                "     ╱  ▄▄  ╲        ",
                "    ╱  ╲__/  ╲  〜   ",
                "   ╰━━┳━━┳━━╯       ",
                "      ┃  ┃  ⚡      ",
            ],
            vec![
                "        ╭─⛩─╮        ",
                "      ╱◕‿◕╲  ✨✨    ",
                "     ╱  ▄▄  ╲        ",
                "    ╱  ╲__/  ╲  〜   ",
                "   ╰━━┳━━┳━━╯       ",
                "      ┃  ┃  ⚡⚡    ",
            ],
        ],
        DragonState::Watching => vec![vec![
            "        ╭─⛩─╮        ",
            "      ╱◉‿◉╲  👁       ",
            "     ╱  ▄▄  ╲        ",
            "    ╱  ╲__/  ╲  〜   ",
            "   ╰━━┳━━┳━━╯       ",
            "      ┃  ┃          ",
        ]],
        DragonState::Thinking => vec![
            vec![
                "        ╭─⛩─╮  💭    ",
                "      ╱◔‿◔╲       ",
                "     ╱  ▄▄  ╲      ",
                "    ╱  ╲__/  ╲ 〜   ",
                "   ╰━━┳━━┳━━╯      ",
                "      ┃  ┃         ",
            ],
            vec![
                "        ╭─⛩─╮ 💭💭   ",
                "      ╱◔‿◔╲       ",
                "     ╱  ▄▄  ╲      ",
                "    ╱  ╲__/  ╲ 〜   ",
                "   ╰━━┳━━┳━━╯      ",
                "      ┃  ┃         ",
            ],
        ],
        DragonState::Working => vec![
            vec![
                "        ╭─⛩─╮        ",
                "      ╱◕‿◕╲  ⚙️      ",
                "     ╱  ▄▄  ╲        ",
                "    ╱  ╲__/  ╲ 〜〜  ",
                "   ╰━━┳━━┳━━╯       ",
                "      ┃  ┃  ⌨️       ",
            ],
            vec![
                "        ╭─⛩─╮        ",
                "      ╱◕‿◕╲  ⚙️⚙️     ",
                "     ╱  ▄▄  ╲        ",
                "    ╱  ╲__/  ╲ 〜〜  ",
                "   ╰━━┳━━┳━━╯       ",
                "      ┃  ┃  ⌨️⌨️     ",
            ],
        ],
        DragonState::Charging => vec![
            vec![
                "        ╭─⛩─╮  🔋     ",
                "      ╱◕‿◕╲  █▓░    ",
                "     ╱  ▄▄  ╲        ",
                "    ╱  ╲__/  ╲  〜   ",
                "   ╰━━┳━━┳━━╯       ",
                "      ┃  ┃  ⚡      ",
            ],
            vec![
                "        ╭─⛩─╮  🔋     ",
                "      ╱◕‿◕╲  ███    ",
                "     ╱  ▄▄  ╲        ",
                "    ╱  ╲__/  ╲  〜   ",
                "   ╰━━┳━━┳━━╯       ",
                "      ┃  ┃  ⚡⚡    ",
            ],
        ],
        DragonState::Done => vec![vec![
            "        ╭─⛩─╮  ✅      ",
            "      ╱◕‿◕╲  ★       ",
            "     ╱  ▄▄  ╲        ",
            "    ╱  ╲__/  ╲  〜   ",
            "   ╰━━┳━━┳━━╯       ",
            "      ┃  ┃  🎉      ",
        ]],
        DragonState::Alert => vec![vec![
            "        ╭─⛩─╮  ⚠️      ",
            "      ╱◉‿◉╲  !       ",
            "     ╱  ▄▄  ╲        ",
            "    ╱  ╲__/  ╲  〜   ",
            "   ╰━━┳━━┳━━╯       ",
            "      ┃  ┃          ",
        ]],
        DragonState::Furious => vec![vec![
            "        ╭─⛩─╮  🔥🔥    ",
            "      ╱≧‿≦╲  💢      ",
            "     ╱  ▄▄  ╲        ",
            "    ╱  ╲__/  ╲  〜   ",
            "   ╰━━┳━━┳━━╯       ",
            "      ┃  ┃  💥      ",
        ]],
    }
}

fn ascii_frames(state: DragonState) -> Vec<Vec<&'static str>> {
    match state {
        DragonState::Sleeping => vec![vec![
            "        .---.         ",
            "      / o_o \\  zzz   ",
            "     /  ----  \\      ",
            "    /  \\____/  \\ ~   ",
            "   +==#==#==+       ",
            "      #  #   zz     ",
        ]],
        DragonState::Awakening => vec![
            vec![
                "        .---.         ",
                "      / *o* \\  *     ",
                "     /  ----  \\      ",
                "    /  \\____/  \\ ~   ",
                "   +==#==#==+       ",
                "      #  #   !      ",
            ],
            vec![
                "        .---.         ",
                "      / o_o \\  **    ",
                "     /  ----  \\      ",
                "    /  \\____/  \\ ~   ",
                "   +==#==#==+       ",
                "      #  #   !!     ",
            ],
        ],
        DragonState::Watching => vec![vec![
            "        .---.         ",
            "      / @ @ \\       ",
            "     /  ----  \\      ",
            "    /  \\____/  \\ ~   ",
            "   +==#==#==+       ",
            "      #  #          ",
        ]],
        DragonState::Thinking => vec![
            vec![
                "        .---.  ?    ",
                "      / *o* \\       ",
                "     /  ----  \\     ",
                "    /  \\____/  \\ ~  ",
                "   +==#==#==+      ",
                "      #  #        ",
            ],
            vec![
                "        .---. ??    ",
                "      / *o* \\       ",
                "     /  ----  \\     ",
                "    /  \\____/  \\ ~  ",
                "   +==#==#==+      ",
                "      #  #        ",
            ],
        ],
        DragonState::Working => vec![
            vec![
                "        .---.       ",
                "      / o_o \\  *    ",
                "     /  ----  \\     ",
                "    /  \\____/  \\ ~~ ",
                "   +==#==#==+      ",
                "      #  #  *      ",
            ],
            vec![
                "        .---.       ",
                "      / o_o \\  **   ",
                "     /  ----  \\     ",
                "    /  \\____/  \\ ~~ ",
                "   +==#==#==+      ",
                "      #  #  **     ",
            ],
        ],
        DragonState::Charging => vec![
            vec![
                "        .---.       ",
                "      / o_o \\  [#_] ",
                "     /  ----  \\     ",
                "    /  \\____/  \\ ~  ",
                "   +==#==#==+      ",
                "      #  #   !     ",
            ],
            vec![
                "        .---.       ",
                "      / o_o \\  [##] ",
                "     /  ----  \\     ",
                "    /  \\____/  \\ ~  ",
                "   +==#==#==+      ",
                "      #  #   !!    ",
            ],
        ],
        DragonState::Done => vec![vec![
            "        .---.  OK     ",
            "      / o_o \\  *     ",
            "     /  ----  \\      ",
            "    /  \\____/  \\ ~   ",
            "   +==#==#==+       ",
            "      #  #  *       ",
        ]],
        DragonState::Alert => vec![vec![
            "        .---.  [!]    ",
            "      / @ @ \\       ",
            "     /  ----  \\      ",
            "    /  \\____/  \\ ~   ",
            "   +==#==#==+       ",
            "      #  #          ",
        ]],
        DragonState::Furious => vec![vec![
            "        .---.  !!!    ",
            "      / >_< \\  **    ",
            "     /  ----  \\      ",
            "    /  \\____/  \\ ~   ",
            "   +==#==#==+       ",
            "      #  #  **      ",
        ]],
    }
}

/// Frame atual respeitando FPS e movimento reduzido.
pub fn current_frame(
    state: DragonState,
    unicode: bool,
    tick: u64,
    reduced_motion: bool,
) -> Vec<&'static str> {
    let all = frames(state, unicode);
    if reduced_motion || all.len() == 1 {
        return all[0].clone();
    }
    all[(tick as usize) % all.len()].clone()
}

/// Detecta suporte a Unicode pelo ambiente (LANG/TERM).
pub fn unicode_supported() -> bool {
    let lang = std::env::var("LANG")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let term = std::env::var("TERM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if lang.contains("utf")
        || term.contains("256")
        || term.contains("xterm")
        || term.contains("screen")
    {
        return true;
    }
    cfg!(windows) // Windows Terminal suporta Unicode moderno
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_states_have_frames() {
        for s in [
            DragonState::Sleeping,
            DragonState::Awakening,
            DragonState::Watching,
            DragonState::Thinking,
            DragonState::Working,
            DragonState::Charging,
            DragonState::Done,
            DragonState::Alert,
            DragonState::Furious,
        ] {
            assert!(!frames(s, true).is_empty());
            assert!(!frames(s, false).is_empty());
            assert!(!s.label().is_empty());
        }
    }

    #[test]
    fn reduced_motion_uses_first_frame() {
        let f = current_frame(DragonState::Thinking, true, 99, true);
        assert_eq!(f, frames(DragonState::Thinking, true)[0]);
    }
}
