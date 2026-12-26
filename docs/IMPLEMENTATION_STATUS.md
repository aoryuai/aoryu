## 2026-12-26 - TUI: barra de status inferior + breadcrumbs
- Barra de status inferior (1 linha) com modo, modelo, sessão atual (id curto ou `nova`), diretório, contexto, sidebar e atalhos.
- Breadcrumbs no cabeçalho: `AORYU > <painel>` seguido das abas navegáveis.
- Validação: `cargo check -p aoryu-tui` OK; `cargo test -p aoryu-tui --lib` → 22 passam.

## 2026-12-26 - TUI: sessões persistentes (salvar/listar/carregar)
- `/save [titulo]` grava a conversa atual em `data_dir/sessions` via `aoryu_core::session`.
- `/sessions` lista sessões salvas; `/session <id|titulo>` carrega; `/session new` limpa.
- `/new` e `/reset` desvinculam a sessão atual.
- Validação: `cargo check -p aoryu-tui` OK; `cargo test -p aoryu-tui --lib` → 21 passam, 1 falha preexistente (F8 default mouse capture).

## 2026-12-26 - TUI: Markdown + syntax highlighting no chat
- Render de Markdown no chat e syntax highlighting básico em blocos de código.
- Validação: `cargo check -p aoryu-tui` OK.

## 2026-12-26 - TUI: troca de modelo na sessão e export JSON + Command Palette fuzzy
- `/model <id>` e `/use <provider/model>` trocam o modelo no worker; `/export [caminho.json]` exporta Markdown ou JSON; Command Palette com busca fuzzy.
- Validação: `cargo check -p aoryu-tui -p aoryu-cli` OK.

## 2026-12-26 - TUI Fase 2 (parcial, chat)
- Render do chat com cabeçalho de role + separador e suporte básico a code fences.
- Atalho `Ctrl+Y` copia última resposta do agente.
- Validação: `cargo check -p aoryu-tui` OK.
