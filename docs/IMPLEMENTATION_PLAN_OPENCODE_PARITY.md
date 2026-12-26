# Plano de Implementação — Paridade AORYU x OpenCode

## Estado atual (confirmado no código)
- Agent loop com tool calling real: `crates/aoryu-agent/src/loop.rs` (parse tool calls OpenAI/Anthropic/Gemini, execução, limite de passos).
- Tool engine: `crates/aoryu-agent/src/tools.rs` (list/read/write/search/apply_patch/undo/run_command/git/http_get/remember/lsp stubs).
- Sessões persistidas: `crates/aoryu-core/src/session.rs` (save/load/list/delete/compact).
- Memória global: `crates/aoryu-core/src/memory_md.rs` (MEMORY.md carregado no prompt em todas as sessões; /memory /remember /memory clear).
- CLI/REPL: /connect /models /model /providers /agent /mode /tools /session /status /yes /new /reset /compact /sessions /use /history /rename /diff /init /memory /remember /skills /thinking /copy /last.
- Config global: `~/.config/aoryu` (agents, skills, plugins, sessions, memory, config).
- Config local de projeto: `.aoryu/` criado por `/init`.
- Thinking mode: config `models.thinking` + env `AORYU_THINKING_MODE` aplicado no loop.

## Fase B — Tool calling & MCP robusto
- [ ] Cache de discovery MCP por sessão/run (não spawn a cada iteração).
- [ ] MCP resources/prompts e HTTP transport.
- [ ] Parallel tool calls + streaming de tool deltas.
- [ ] Testes e2e: modelo mock com tool_call OpenAI/Anthropic/Gemini.

## Fase C — Sessões/Contexto
- [ ] Fork/export/import de sessão.
- [ ] Token counting real por provider/model.
- [ ] Sumarização com modelo pequeno/local.
- [ ] Context budget por context window real do modelo.

## Fase D — Permissões/Segurança
- [x] Modos Plan/Build/Debug/Review (já no loop) + aprovação destrutiva.
- [x] Sandbox workspace/path traversal bloqueado.
- [ ] Allowlist/denylist por comando/path configurável.
- [ ] Auditoria estruturada de tool calls (arquivo/jsonl).

## Fase E — Server/API/SDK
- [ ] Endpoint `/agent/run` SSE com progresso de tool calls.
- [ ] Sessions CRUD no daemon.
- [ ] Approvals remotas.
- [ ] SDK Rust client.

## Fase F — TUI/Desktop/Web
- [ ] TUI chat usando mesmo loop de agente (tools/approvals/streaming).
- [ ] GUI/Web sobre daemon API.

## Fase G — Code intelligence/Git/LSP
- [x] Git status/diff/log no tool engine.
- [ ] LSP client real (diagnostics/definition/references) integrado.
- [ ] Git commit/branch/stash seguro com aprovação no TUI.

## Próximas entregas práticas (ordem)
1. Corrigir /status para mostrar thinking e modelo efetivo; garantir config TOML paths Windows.
2. MCP cache + timeout + melhor erro.
3. Agent run SSE no daemon.
4. TUI usar run_agent_loop.
5. Testes e2e de tool calling.
