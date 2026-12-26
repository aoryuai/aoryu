//! Comandos slash da TUI: registro, filtro e autocompletar.
//!
//! Lógica pura (sem Ratatui) para ser testável sem terminal.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommand {
    pub name: &'static str,
    /// Texto de ajuda dos argumentos (vazio = sem argumentos).
    pub args: &'static str,
    pub description: &'static str,
}

pub const SLASH_COMMANDS: &[SlashCommand] = &[
    SlashCommand { name: "/help", args: "", description: "Mostra a lista de comandos" },
    SlashCommand { name: "/steer", args: "<texto>", description: "Direciona a task ativa e sobrescreve a instrução antiga" },
    SlashCommand { name: "/cancel", args: "", description: "Cancela a task ativa" },
    SlashCommand { name: "/queue", args: "[clear]", description: "Mostra ou limpa a fila de tasks" },
    SlashCommand { name: "/status", args: "", description: "Mostra motor, modelo, fila e contexto" },
    SlashCommand { name: "/context", args: "", description: "Mostra o uso de contexto do modelo" },
    SlashCommand { name: "/diff", args: "", description: "Abre o painel de diffs (arquivos alterados)" },
    SlashCommand { name: "/files", args: "", description: "Abre o painel de arquivos gerados/modificados" },
    SlashCommand { name: "/mode", args: "[plan|build|debug|review]", description: "Define o modo do agente para as próximas tasks" },
    SlashCommand { name: "/model", args: "", description: "Mostra o modelo ativo" },
    SlashCommand { name: "/skills", args: "[nome|off]", description: "Lista skills .md e ativa uma no prompt do agente" },
    SlashCommand { name: "/remember", args: "<texto>", description: "Guarda um fato na memória persistente (MEMORY.md) para todas as sessões" },
    SlashCommand { name: "/memory", args: "", description: "Mostra a memória persistente (MEMORY.md)" },
    SlashCommand { name: "/clear", args: "", description: "Limpa a conversa da sessão" },
    SlashCommand { name: "/new", args: "", description: "Inicia uma nova task/sessão" },
    SlashCommand { name: "/reset", args: "", description: "Reset a task ativa e contexto" },
    SlashCommand { name: "/compact", args: "", description: "Compacta o contexto da sessão atual" },
    SlashCommand { name: "/quit", args: "", description: "Sai da TUI" },
];

/// Índices de comandos que casam com o prefixo digitado.
/// Só sugere enquanto o usuário digita o nome do comando (sem espaço ainda).
pub fn filter_commands(input: &str) -> Vec<usize> {
    let t = input.trim_start();
    if !t.starts_with('/') || t.contains(' ') || t.contains('\t') {
        return Vec::new();
    }
    let prefix = t.to_ascii_lowercase();
    SLASH_COMMANDS
        .iter()
        .enumerate()
        .filter(|(_, c)| c.name.starts_with(&prefix))
        .map(|(i, _)| i)
        .collect()
}

/// Completa o comando selecionado (Tab/Enter): devolve `/nome ` (com espaço
/// quando o comando aceita argumentos).
pub fn complete_command(index: usize, takes_args: bool) -> String {
    let name = SLASH_COMMANDS.get(index).map(|c| c.name).unwrap_or("");
    if name.is_empty() {
        return String::new();
    }
    if takes_args {
        format!("{name} ")
    } else {
        format!("{name} ")
    }
}

/// Divide `/cmd resto dos args` em (nome, args).
pub fn split_command(input: &str) -> (&str, &str) {
    let t = input.trim();
    match t.split_once(char::is_whitespace) {
        Some((name, rest)) => (name, rest.trim()),
        None => (t, ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_by_prefix() {
        assert!(!filter_commands("/ste").is_empty());
        let names: Vec<&str> = filter_commands("/st")
            .iter()
            .map(|i| SLASH_COMMANDS[*i].name)
            .collect();
        assert!(names.contains(&"/steer"));
        assert!(names.contains(&"/status"));
        assert!(filter_commands("ola").is_empty());
        // Depois do espaço, já não sugere comando.
        assert!(filter_commands("/steer algo").is_empty());
    }

    #[test]
    fn completes_selected() {
        let idx = SLASH_COMMANDS.iter().position(|c| c.name == "/diff").unwrap();
        assert_eq!(complete_command(idx, false), "/diff ");
    }

    #[test]
    fn splits_command_and_args() {
        assert_eq!(split_command("/steer faça X"), ("/steer", "faça X"));
        assert_eq!(split_command("/help"), ("/help", ""));
    }

    #[test]
    fn all_commands_are_unique() {
        let mut names: Vec<&str> = SLASH_COMMANDS.iter().map(|c| c.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), SLASH_COMMANDS.len());
    }
}
