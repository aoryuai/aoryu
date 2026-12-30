# AORYU TUI — Plano fundido (v1 + v2) e registro de implementação

> Fusão do plano "10 fases" (análise do commit `4a9937c`) com o plano de 7 fases do Danilo (commit `0901c86`).
> Verificado no código em 28/12/2026. A ordem abaixo respeita as dependências reais.

## Diagnóstico confirmado no código

| Sev | Achado | Onde |
|---|---|---|
| Crítica | `approval_required = false` na TUI: write_file/run_command/skydive executam sem confirmação | `crates/aoryu-cli/src/tui_runner.rs:358` |
| Alta | TUI tem loop próprio duplicado (streaming+steer) em vez de `run_agent_loop` | `tui_runner.rs` vs `aoryu-agent/src/loop.rs:324` |
| Alta | Monolito: `aoryu-tui/src/lib.rs` 4.245 linhas; CLI 5.369 | — |
| Alta | `run_loop` redesenha tudo a cada tick (12 FPS fixo), remonta o chat inteiro | `run_loop`, `chat_lines` |
| Média | Altura estimada por contagem de chars, quebra por palavras → rolagem imprecisa | `push_wrapped_lines` |
| Média | Acentos viraram `?` ("Voc?", "mem?ria", "sess?o") | `aoryu-tui`, `aoryu-cli` |
| Média | Ctrl+C sai imediatamente mesmo com task rodando | `run_loop:2252` |
| Baixa | Boot bloqueia input por 1,2–1,6 s fixos | `run_tui` |

## O que já funciona (não regredir)

Worker em thread própria com `TuiBridge { UiCommand/TuiEvent }`; ~45 slash commands com popup;
fila + steer com abort cooperativo; painéis F1–F7 + sidebar + compacto; streaming
thinking/texto/tools; dragão animado com estados e reduced motion; input com cursor,
histórico, Ctrl+R, palette Ctrl+K/P, bracketed paste + detecção de rajada (conhost);
anexos `@`/ `/attach` com tetos; MEMORY.md/skills/sessões integrados; 16 testes na TUI.

## Plano fundido — fases

- **F0 Base segura:** aprovações ligadas (callback `approver` → evento `ApprovalRequested` →
  caixa inline y/n/always na TUI); Ctrl+C cancela a task (2º Ctrl+C sai, Esc cancela);
  corrigir acentos; boot sai no 1º input. *Pronto:* nada destrutivo sem permissão.
- **F1 Arquitetura:** loop único — a TUI passa a usar `run_agent_loop` via executor de
  streaming (`ChatExecutor` com `chat_stream_cb`, cancel = `ctrl.abort`, steer = injeta
  mensagem e reinicia a chamada via cancelamento do stream); protocolo
  `UiCommand`/`TuiEvent` estendido (aditivo); `lib.rs` dividido em módulos
  (`app/input/transcript/render/widgets/overlays/theme/anim`) sem mudar a aparência.
- **F2 Fluidez:** redraw sob demanda (dirty flag; relógio de animação separado do input;
  parado = 0 draws/s); cache de wrap por (mensagem, largura); quebra de linha por palavras
  com altura exata; botão "voltar ao fim"; synchronized output quando suportado.
  Metas: tecla→tela <16 ms (p95); frame <8 ms (120×40, 300 msgs); idle ~0% CPU; abrir <200 ms.
- **F3 Conversa e ferramentas:** Markdown completo em cache (blocos de código, tabelas,
  links; syntax highlight opcional atrás de feature); cartões de ferramenta expansíveis;
  diff na conversa; permissão com preview (diff/comando) + allowlist "sempre".
- **F4 Entrada e navegação:** composer multilinha (Shift+Enter/Ctrl+J = nova linha;
  Enter envia; com task: Enter=steer, Ctrl+Enter=enfileira); Ctrl+←/→ palavra já existe →
  adicionar kill-ring (Ctrl+K/U/W) e Ctrl+Z no texto; `$EDITOR` externo; `@arquivo#linhas`
  com picker fuzzy; `!shell` inline; busca na conversa (Ctrl+F) além de Ctrl+R no histórico.
- **F5 Sessões e identidade:** abas de sessão (Ctrl+Tab), picker de sessões, `/undo`/`/redo`/
  `/rewind` sobre checkpoints (`undo_file` + backups `.aoryu-bak`); seletor de modelo/provider
  com custo/contexto; temas configuráveis (`/themes`, 256 cores, NO_COLOR); dragão final.
- **F6 Avançado:** subagentes/background visíveis (fila de tasks já existe → tornar visível),
  MCP/hooks/plugins pela UI, keybindings configuráveis + leader Ctrl+X, notificações.

## Decisões (defaults do plano v2, mantidos)

Base = código atual do repo · Rust+Ratatui · conversa no centro, painéis sob demanda ·
modo padrão = perguntar antes de alterar/executar · primeira entrega = F0.

## Registro

- F0+F1 iniciadas em 28/12/2026 (aprovação inline, loop unificado com streaming,
  Ctrl+C seguro, acentos, dirty redraw). Demais fases seguem a ordem acima.
- F3–F6 (rodada "visual + mecânico máximo") implementadas em 28/12/2026:
  temas runtime + NO_COLOR, diffs com fundo do tema, busca na conversa com
  highlight, composer multilinha adaptativo, kill-ring/yank, `!shell`/`/shell`
  com timeout no worker, `@arquivo#linhas`, editor externo na thread da UI,
  abas de sessão com Ctrl+Tab (histórico via `aoryu_core::session`), `/theme`,
  `/themes`, `/find`, `/undo`, `/redo` e `/keys` completo. Capturas reais em
  `/home/ubuntu/tui-screens/` (9 telas). Pendências restantes: refactor global
  de cores para o tema (legado usa constantes), persistência de tema entre
  reinícios, MCP/hooks/plugins pela UI e keybindings configuráveis (F6).

- **R3 (28/12/2026) concluída:** refactor global de cores (`th()` + `ThemePalette::resolve` em toda a UI, `NO_COLOR` global), persistência de tema/sidebar/compacto/última sessão no `config.toml` com retomada no boot, agentes ao vivo de verdade (`/team`, `/swarm`, `/agent-run`, `/cancel-agent`; painel Agents com ↑↓/Enter/c, cartões no chat, caixa na sidebar e `[TRABALHANDO · N]` no header) e MCP pela UI (painel F10, `/mcp list|tools|add|remove|enable|disable` persistido, descoberta via `McpClient`). Capturas reais 10–13 em `/home/ubuntu/tui-screens/`. Restam no plano: aprovador inline por subagente, hooks/plugins pela UI e keybindings configuráveis.

- **R4 (28/12/2026) concluída:** header vira lista de sessões abertas estilo OpenCode (abas com título, ativa em destaque, `+` para nova sessão, clique troca, `Ctrl+Tab` alterna; painéis saem do header e ficam em `F1`–`F10`/`/panel`/`Ctrl+K`). Distribuição justa via `session_tab_widths()`/`ellipsize()` (ativa inteira, demais truncadas com `…`), `refresh_sessions()` no boot e sincronia de `active_session_tab`. Faixa ao vivo de agentes sob as abas (spinner + resumo + agentes priorizados com etapa/ferramenta, clique abre Agents/F4) e redraw contínuo enquanto houver agente não-terminal. Status bar com versão compacta automática. Capturas reais recarregadas: `02`, `10`, `11`, `12` em `/home/ubuntu/tui-screens/`. Restam: aprovador inline por subagente, fechar aba individual, hooks/plugins pela UI e keybindings configuráveis.

- **R5 (28/12/2026) concluída:** comparação com a interface do Claude Code e implementação do que faltava na leitura: tokens reais da requisição (loop acumula `Usage` do provedor → runner → `TuiEvent::Usage` → sessão acumulada), contexto com % grande + barra + usado/janela + req/sessão, `/context` com breakdown e dicas, `/usage`, `/todos`, chat sem IDs técnicos (`tool_human_label` em chat/motor/faixa/cartões/status; ID só no expandido) e seção de uso no painel System. Capturas reais `02`, `04`, `10`, `11`, `12` recarregadas. Restam no plano: aprovador inline por subagente, fechar aba individual, hooks/plugins pela UI e keybindings configuráveis.
