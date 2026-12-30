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
    SlashCommand {
        name: "/help",
        args: "[comando]",
        description: "Mostra ajuda/comandos",
    },
    SlashCommand {
        name: "/status",
        args: "",
        description: "Mostra motor, modelo, fila e contexto",
    },
    SlashCommand {
        name: "/doctor",
        args: "",
        description: "Diagnóstico rápido do ambiente AORYU",
    },
    SlashCommand {
        name: "/model",
        args: "[nome]",
        description: "Mostra ou define o modelo ativo",
    },
    SlashCommand {
        name: "/models",
        args: "",
        description: "Lista modelos do catálogo/config local",
    },
    SlashCommand {
        name: "/use",
        args: "<provider/model>",
        description: "Define modelo ativo (config local)",
    },
    SlashCommand {
        name: "/load",
        args: "<arquivo.gguf>",
        description: "Carrega modelo GGUF local (aoryu)",
    },
    SlashCommand {
        name: "/provider",
        args: "[nome]",
        description: "Mostra/filtra providers configurados",
    },
    SlashCommand {
        name: "/providers",
        args: "",
        description: "Lista providers configurados",
    },
    SlashCommand {
        name: "/agent",
        args: "[nome]",
        description: "Mostra ou define agente ativo (persona)",
    },
    SlashCommand {
        name: "/team",
        args: "[--agents a,b] <tarefa>",
        description: "Time de agentes em paralelo (painel Agents ao vivo)",
    },
    SlashCommand {
        name: "/swarm",
        args: "[--agents a,b] <tarefa>",
        description: "Alias de /team (enxame de agentes)",
    },
    SlashCommand {
        name: "/agent-run",
        args: "<perfil> <tarefa>",
        description: "Roda um subagente (ex.: tester) e mostra ao vivo",
    },
    SlashCommand {
        name: "/cancel-agent",
        args: "[run-id]",
        description: "Cancela agente selecionado/time ativo",
    },
    SlashCommand {
        name: "/mcp",
        args: "[list|tools|add|remove|enable|disable]",
        description: "Servidores MCP pela UI (persistido no config)",
    },
    SlashCommand {
        name: "/agents",
        args: "",
        description: "Lista agentes/personas disponíveis",
    },
    SlashCommand {
        name: "/tools",
        args: "",
        description: "Lista ferramentas do agente",
    },
    SlashCommand {
        name: "/skills",
        args: "[nome|off]",
        description: "Lista/ativa skills (.md)",
    },
    SlashCommand {
        name: "/plugins",
        args: "",
        description: "Lista plugins (AORYU/OpenCode/Claude)",
    },
    SlashCommand {
        name: "/sessions",
        args: "",
        description: "Lista sessões salvas (Ctrl+Tab alterna)",
    },
    SlashCommand {
        name: "/session",
        args: "[id|new]",
        description: "Mostra/carrega/cria sessão persistente",
    },
    SlashCommand {
        name: "/save",
        args: "[titulo]",
        description: "Salva a conversa atual em data_dir/sessions",
    },
    SlashCommand {
        name: "/shell",
        args: "<comando>",
        description: "Executa shell explícito (!cmd) com timeout",
    },
    SlashCommand {
        name: "/editor",
        args: "",
        description: "Edita o prompt no editor externo (Ctrl+G)",
    },
    SlashCommand {
        name: "/find",
        args: "[texto]",
        description: "Busca na conversa (Ctrl+F; F3 próximo)",
    },
    SlashCommand {
        name: "/mode",
        args: "[plan|build|debug|review]",
        description: "Define modo do agente",
    },
    SlashCommand {
        name: "/thinking",
        args: "[on|off]",
        description: "Mostra/oculta pensamento (Ctrl+O)",
    },
    SlashCommand {
        name: "/context",
        args: "",
        description: "Mostra uso de contexto (% janela, tokens, breakdown)",
    },
    SlashCommand {
        name: "/usage",
        args: "",
        description: "Tokens da última requisição e acumulado da sessão",
    },
    SlashCommand {
        name: "/todos",
        args: "",
        description: "Lista tarefas: atual, fila e pedidos",
    },
    SlashCommand {
        name: "/diff",
        args: "",
        description: "Abre painel de diffs",
    },
    SlashCommand {
        name: "/files",
        args: "",
        description: "Abre painel de arquivos alterados",
    },
    SlashCommand {
        name: "/runs",
        args: "",
        description: "Mostra runs/monitor (daemon)",
    },
    SlashCommand {
        name: "/monitor",
        args: "",
        description: "Info do monitor web/CLI",
    },
    SlashCommand {
        name: "/logs",
        args: "",
        description: "Abre painel de logs",
    },
    SlashCommand {
        name: "/config",
        args: "",
        description: "Mostra config efetiva",
    },
    SlashCommand {
        name: "/theme",
        args: "[nome]",
        description: "Mostra ou troca o tema visual",
    },
    SlashCommand {
        name: "/themes",
        args: "",
        description: "Lista temas disponíveis",
    },
    SlashCommand {
        name: "/keys",
        args: "",
        description: "Mostra atalhos de teclado",
    },
    SlashCommand {
        name: "/pwd",
        args: "",
        description: "Mostra diretório de trabalho",
    },
    SlashCommand {
        name: "/cd",
        args: "<path>",
        description: "Muda diretório de trabalho",
    },
    SlashCommand {
        name: "/ls",
        args: "[path]",
        description: "Lista arquivos do diretório",
    },
    SlashCommand {
        name: "/cat",
        args: "<path>",
        description: "Mostra arquivo (texto)",
    },
    SlashCommand {
        name: "/export",
        args: "[path]",
        description: "Exporta conversa para Markdown",
    },
    SlashCommand {
        name: "/copy",
        args: "",
        description: "Copia última resposta do agente",
    },
    SlashCommand {
        name: "/retry",
        args: "",
        description: "Reenvia última mensagem do usuário",
    },
    SlashCommand {
        name: "/undo",
        args: "",
        description: "Desfaz a última alteração de arquivo (git)",
    },
    SlashCommand {
        name: "/redo",
        args: "",
        description: "Reabre a última task cancelada",
    },
    SlashCommand {
        name: "/steer",
        args: "<texto>",
        description: "Direciona a task ativa",
    },
    SlashCommand {
        name: "/cancel",
        args: "",
        description: "Cancela task ativa",
    },
    SlashCommand {
        name: "/queue",
        args: "[clear]",
        description: "Mostra/limpa fila",
    },
    SlashCommand {
        name: "/tasks",
        args: "",
        description: "Mostra task ativa + fila com detalhes",
    },
    SlashCommand {
        name: "/task",
        args: "<id|list>",
        description: "Mostra task persistente (autonomous engine)",
    },
    SlashCommand {
        name: "/workflow",
        args: "<list|undo>",
        description: "Workflows salvos (sequências de passos)",
    },
    SlashCommand {
        name: "/remember",
        args: "<texto>",
        description: "Grava fato na memória (MEMORY.md)",
    },
    SlashCommand {
        name: "/attach",
        args: "[caminho|clear]",
        description:
            "Anexa arquivo de texto ao próximo prompt (também @caminho ou arrastar/colar o caminho)",
    },
    SlashCommand {
        name: "/file",
        args: "<caminho> [pergunta]",
        description: "Anexa um arquivo de texto e, se houver pergunta, envia junto",
    },
    SlashCommand {
        name: "/memory",
        args: "",
        description: "Mostra memória persistente",
    },
    SlashCommand {
        name: "/clear",
        args: "",
        description: "Limpa conversa da sessão",
    },
    SlashCommand {
        name: "/new",
        args: "",
        description: "Nova sessão",
    },
    SlashCommand {
        name: "/reset",
        args: "",
        description: "Reseta sessão/contexto",
    },
    SlashCommand {
        name: "/compact",
        args: "",
        description: "Compacta contexto",
    },
    SlashCommand {
        name: "/notify",
        args: "[info|ok|warn|erro] <texto>",
        description: "Notificação de teste",
    },
    SlashCommand {
        name: "/modal",
        args: "[info|ok|warn|erro] <texto>",
        description: "Modal de teste",
    },
    SlashCommand {
        name: "/appconnect",
        args: "[ferramenta]",
        description: "Setup app externo (CLI)",
    },
    SlashCommand {
        name: "/quit",
        args: "",
        description: "Sai da TUI",
    },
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
        let idx = SLASH_COMMANDS
            .iter()
            .position(|c| c.name == "/diff")
            .unwrap();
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

    #[test]
    fn round3_commands_registered() {
        for name in ["/team", "/swarm", "/agent-run", "/cancel-agent", "/mcp"] {
            assert!(
                SLASH_COMMANDS.iter().any(|c| c.name == name),
                "comando {name} não registrado"
            );
        }
    }

    #[test]
    fn round2_commands_registered() {
        for name in ["/shell", "/editor", "/find", "/themes", "/undo", "/redo"] {
            assert!(
                SLASH_COMMANDS.iter().any(|c| c.name == name),
                "comando {name} não registrado"
            );
        }
    }
}
