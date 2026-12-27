//! Comandos slash da TUI: registro, filtro e autocompletar.
//!
//! L?gica pura (sem Ratatui) para ser test?vel sem terminal.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommand {
    pub name: &'static str,
    /// Texto de ajuda dos argumentos (vazio = sem argumentos).
    pub args: &'static str,
    pub description: &'static str,
}

pub const SLASH_COMMANDS: &[SlashCommand] = &[
    SlashCommand { name: "/help", args: "[comando]", description: "Mostra ajuda/comandos" },
    SlashCommand { name: "/status", args: "", description: "Mostra motor, modelo, fila e contexto" },
    SlashCommand { name: "/doctor", args: "", description: "Diagn?stico r?pido do ambiente AORYU" },
    SlashCommand { name: "/model", args: "[nome]", description: "Mostra ou define o modelo ativo" },
    SlashCommand { name: "/models", args: "", description: "Lista modelos do cat?logo/config local" },
    SlashCommand { name: "/use", args: "<provider/model>", description: "Define modelo ativo (config local)" },
    SlashCommand { name: "/load", args: "<arquivo.gguf>", description: "Carrega modelo GGUF local (llama.cpp)" },
    SlashCommand { name: "/provider", args: "[nome]", description: "Mostra/filtra providers configurados" },
    SlashCommand { name: "/providers", args: "", description: "Lista providers configurados" },
    SlashCommand { name: "/agent", args: "[nome]", description: "Mostra ou define agente ativo (persona)" },
    SlashCommand { name: "/agents", args: "", description: "Lista agentes/personas dispon?veis" },
    SlashCommand { name: "/tools", args: "", description: "Lista ferramentas do agente" },
    SlashCommand { name: "/skills", args: "[nome|off]", description: "Lista/ativa skills (.md)" },
    SlashCommand { name: "/plugins", args: "", description: "Lista plugins (AORYU/OpenCode/Claude)" },
    SlashCommand { name: "/sessions", args: "", description: "Lista sessões salvas" },
    SlashCommand { name: "/session", args: "[id|new]", description: "Mostra/carrega/cria sessão persistente" },
    SlashCommand { name: "/save", args: "[titulo]", description: "Salva a conversa atual em data_dir/sessions" },

    SlashCommand { name: "/mode", args: "[plan|build|debug|review]", description: "Define modo do agente" },
    SlashCommand { name: "/thinking", args: "[on|off]", description: "Mostra/oculta pensamento (Ctrl+O)" },
    SlashCommand { name: "/context", args: "", description: "Mostra uso de contexto" },
    SlashCommand { name: "/diff", args: "", description: "Abre painel de diffs" },
    SlashCommand { name: "/files", args: "", description: "Abre painel de arquivos alterados" },
    SlashCommand { name: "/runs", args: "", description: "Mostra runs/monitor (daemon)" },
    SlashCommand { name: "/monitor", args: "", description: "Info do monitor web/CLI" },
    SlashCommand { name: "/logs", args: "", description: "Abre painel de logs" },
    SlashCommand { name: "/config", args: "", description: "Mostra config efetiva" },
    SlashCommand { name: "/theme", args: "", description: "Mostra tema/cores da TUI" },
    SlashCommand { name: "/keys", args: "", description: "Mostra atalhos de teclado" },
    SlashCommand { name: "/pwd", args: "", description: "Mostra diret?rio de trabalho" },
    SlashCommand { name: "/cd", args: "<path>", description: "Muda diret?rio de trabalho" },
    SlashCommand { name: "/ls", args: "[path]", description: "Lista arquivos do diret?rio" },
    SlashCommand { name: "/cat", args: "<path>", description: "Mostra arquivo (texto)" },
    SlashCommand { name: "/export", args: "[path]", description: "Exporta conversa para Markdown" },
    SlashCommand { name: "/copy", args: "", description: "Copia ?ltima resposta do agente" },
    SlashCommand { name: "/retry", args: "", description: "Reenvia ?ltima mensagem do usu?rio" },
    SlashCommand { name: "/steer", args: "<texto>", description: "Direciona a task ativa" },
    SlashCommand { name: "/cancel", args: "", description: "Cancela task ativa" },
    SlashCommand { name: "/queue", args: "[clear]", description: "Mostra/limpa fila" },
    SlashCommand { name: "/tasks", args: "", description: "Mostra task ativa + fila com detalhes" },
    SlashCommand { name: "/task", args: "<id|list>", description: "Mostra task persistente (autonomous engine)" },
    SlashCommand { name: "/workflow", args: "<list|undo>", description: "Workflows salvos (sequencias de passos)" },
    SlashCommand { name: "/remember", args: "<texto>", description: "Grava fato na mem?ria (MEMORY.md)" },
    SlashCommand { name: "/attach", args: "[caminho|clear]", description: "Anexa arquivo de texto ao pr?ximo prompt (tamb?m @caminho ou arrastar/colar o caminho)" },
    SlashCommand { name: "/file", args: "<caminho> [pergunta]", description: "Anexa um arquivo de texto e, se houver pergunta, envia junto" },
    SlashCommand { name: "/memory", args: "", description: "Mostra mem?ria persistente" },
    SlashCommand { name: "/clear", args: "", description: "Limpa conversa da sess?o" },
    SlashCommand { name: "/new", args: "", description: "Nova sess?o" },
    SlashCommand { name: "/reset", args: "", description: "Reseta sess?o/contexto" },
    SlashCommand { name: "/compact", args: "", description: "Compacta contexto" },
    SlashCommand { name: "/notify", args: "[info|ok|warn|erro] <texto>", description: "Notifica??o de teste" },
    SlashCommand { name: "/modal", args: "[info|ok|warn|erro] <texto>", description: "Modal de teste" },
    SlashCommand { name: "/appconnect", args: "[ferramenta]", description: "Setup app externo (CLI)" },
    SlashCommand { name: "/quit", args: "", description: "Sai da TUI" },
];

/// ?ndices de comandos que casam com o prefixo digitado.
/// S? sugere enquanto o usu?rio digita o nome do comando (sem espa?o ainda).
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

/// Completa o comando selecionado: devolve `/nome `.
pub fn complete_command(_index: usize, _takes_args: bool) -> String {
    let name = SLASH_COMMANDS.get(_index).map(|c| c.name).unwrap_or("");
    if name.is_empty() {
        return String::new();
    }
    format!("{name} ")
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
        assert!(filter_commands("/steer algo").is_empty());
    }

    #[test]
    fn completes_selected() {
        let idx = SLASH_COMMANDS.iter().position(|c| c.name == "/diff").unwrap();
        assert_eq!(complete_command(idx, false), "/diff ");
    }

    #[test]
    fn splits_command_and_args() {
        assert_eq!(split_command("/steer fa?a X"), ("/steer", "fa?a X"));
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
