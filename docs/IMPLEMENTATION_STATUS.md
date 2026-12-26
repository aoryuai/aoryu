# IMPLEMENTATION STATUS

## 2026-12-25 — REPL/Contexto/Memória/Thinking (sessão atual)
- Adicionado `/thinking <off|default|low|high|max>` no REPL; persiste em `config.models.thinking` e aplica `AORYU_THINKING_MODE` (loop já suportava).
- Confirmado `/memory clear` (limpa `MEMORY.md` global) e memória global injetada no prompt do agente via `aoryu_core::memory_md::prompt_section()`.
- `memory_md.rs`: `clear_memory()`, caminho alinhado a `~/.config/aoryu/MEMORY.md` (global_dir) com fallback legado.
- `config.rs`: campo `models.thinking`.
- Estrutura global criada/populada: `~/.config/aoryu/{agents,skills,plugins,sessions,memory,...}` com agentes/skill/plugin de exemplo.
- Modelo padrão configurado para GGUF local: `C:\Users\Admin\Downloads\lab-ia\modelos\Qwen3.5-9B-Q4_K_M.gguf` (provider llama-cpp). `models load` foi disparado; pode levar tempo conforme runtime/VRAM.
- Plano criado: `docs/IMPLEMENTATION_PLAN_OPENCODE_PARITY.md`.
- Validação: `cargo build -p aoryu-cli` (debug) OK; smoke REPL testado (`/thinking high`, `/memory clear`).
- Limitações: carregamento do GGUF depende de llama.cpp/llama-server detectado; paridade OpenCode completa (MCP cache/HTTP/resources, SSE agent run, TUI agent loop, LSP real, SDK) ainda pendente (ver plano).


Atualizado: 2026-12-25

## Fase A — Base de agente (aplicada)

### Encontrado
- Agent loop com tool calling (OpenAI/Anthropic/Gemini) já existia (`aoryu-agent/src/loop.rs`).
- Tool engine com sandbox + aprovação já existia (`aoryu-agent/src/tools.rs`).
- MCP stdio client já existia (`aoryu-agent/src/mcp.rs`) e CLI `aoryu mcp`.
- Memória global em `MEMORY.md` já existia (`aoryu-core/src/memory_md.rs`) + tool `remember`, mas não estava injetada no prompt do loop.
- `aoryu chat` era one-shot sem ferramentas por padrão.

### Implementado
- REPL interativo: `aoryu chat` sem mensagem entra no modo agente de código (build+tools on).
- Comandos REPL: `/connect`, `/models` (seleção numerada), `/model`, `/providers`, `/agent`, `/mode`, `/tools`, `/yes`, `/session`, `/status`, `/new`, `/reset`, `/compact`, `/sessions`, `/use`, `/history`, `/rename`, `/diff`, `/init`, `/memory`, `/remember`, `/skills`, `/mcp`, `/copy`, `/last`, `/help`, `/quit`.
- Memória global injetada no prompt do agente em toda execução (`memory_md::prompt_section()`).
- Config MCP: `[mcp.servers]` com `name/command/enabled` (`aoryu-core/src/config.rs`).
- MCP bridge no agent loop: servidores MCP habilitados expostos como `mcp__<server>__<tool>` (Build/Debug), execução via MCP stdio, aprovação obrigatória.
- REPL `/mcp` para listar/config/tools/call.

### Arquivos modificados
- `crates/aoryu-cli/src/main.rs` (chat flags, REPL, comandos).
- `crates/aoryu-agent/src/loop.rs` (memória global no prompt, MCP tool defs, permissão mcp__).
- `crates/aoryu-agent/src/tools.rs` (dispatch mcp__* com aprovação).
- `crates/aoryu-core/src/config.rs` (McpConfig/McpServerConfig).
- `docs/IMPLEMENTATION_PLAN_OPENCODE_PARITY.md` (plano).
- `docs/IMPLEMENTATION_STATUS.md` (este arquivo).

### Testes/validação
- `cargo build -p aoryu-cli` (debug): OK.
- Smoke REPL: `/help`, `/status`, `/providers openai`, `/models qwen` (seleção), `/remember ...`, `/memory`, `/skills`, `/new`, `/sessions` — OK.

### Limitações conhecidas
- MCP discovery roda ao montar o loop (sem cache).
- TUI não usa o mesmo loop de ferramentas ainda.
- Tool calling depende do modelo suportar tools (GGUF local pequeno pode falhar).
- `/compact` requer sessão já salva no disco.

## Fase B (parcial, aplicada)
- Daemon API expandida: `/sessions /memory /config /chat/stream (SSE) /agent/run /agent/run/stream (SSE com eventos de tool)`.
- Web UI (Bun+Vite+React, `web/`) buildada: dashboard, chat/agente (SSE), sessões, modelos, providers, agentes, memória, MCP, config.
- `/skill <nome>` no REPL.

### Validação
- `cargo check -p aoryu-daemon` OK.
- `bun run build` em `web/` OK.

## Fase C (parcial)
- Daemon serve `web/dist` (SPA fallback) via tower-http.
- Endpoints: sessões CRUD + `export/fork/import`, `PUT/DELETE /memory`, SSE agent/chat.
- Web: sessões reais (criar/abrir/excluir), modo plan/build/debug/review, criação de agente.
- REPL: colagem grande detectada automaticamente (burst Ctrl+V) salva temp em `data_dir/pastes/` e envia como mensagem única; `/paste` e `/file` como fallback.
- Contexto dinâmico do agente enriquecido (OS, paths, modelo, modo, tools, comandos, endpoints, regra de atualização de docs/contexto).
- Comando de limpeza de memória: `/memory clear` (REPL), `DELETE /memory` (daemon API), botão "Limpar memória" (web). Core: `memory_md::clear_memory()`.
- MCP: cache de discovery em disco TTL 300s (`mcp::list_tools_cached`) para não spawnar servidor por iteração.
- Sessões: `fork/export/import` no core+daemon+REPL (`/fork`, `/export`, `/import`).
- Estrutura global/local: `~/.config/aoryu/` como base global (skills/agents/plugins/sessions/logs/catalog); `/init` cria `.aoryu/` no projeto (agents,skills,plugins,sessions,prompts). load de agentes/skills procura local `.aoryu/` + global.
- `/thinking [off|default|low|high|max|on]` no REPL; aplica `reasoning_effort/thinking` em provider_options (CLI/agent loop).

## Regra permanente
- `AGENTS.md` na raiz: toda IA deve atualizar docs + contexto interno + help/REPL ao implementar algo.

### Validação
- `cargo check -p aoryu-cli` OK (link do exe pode falhar se `aoryu.exe` estiver em uso; fechar processo e rebuildar).

### Próximo
- Cache MCP + resources/prompts/HTTP.
- TUI integrada ao mesmo loop.
- GUI Rust (egui) conectada ao daemon.
- Sessão fork/export/import.
- Testes e2e tool calling mock.
- Auth/CORS hardening para web.

## Fase D (iniciada) — LLM própria / motor próprio (2026-03)
### Implementado
- Providers locais conectados no config (`~/.config/aoryu/config.toml`): `llama-local` (llama.cpp) em `http://127.0.0.1:8081/v1` e `strata-local` (Strata) em `http://127.0.0.1:8082/v1` (portas diferentes).
- Tool `web_search` adicionada ao `aoryu-agent` (busca web via DuckDuckGo HTML ou endpoint custom `AORYU_WEB_SEARCH_URL`; exige `[security] allow_external_network=true`).
- Documento de roadmap: `docs/TODO_AORYU_OWN_LLM.md`.
- Spec inicial do modelo: `docs/AORYU_MODEL_SPEC.md` (chat, tool calling, thinking, web search, visão, dataset).
- Esqueleto do crate `crates/aoryu-train` (Model Studio): leitura de dataset JSONL (`TrainingSample`).

### Arquivos modificados/criados
- `crates/aoryu-agent/src/tools.rs` (tool `web_search` + schema + handler).
- `crates/aoryu-train/` (novo crate).
- `Cargo.toml` (workspace member `aoryu-train`).
- `docs/TODO_AORYU_OWN_LLM.md` (novo).
- `docs/AORYU_MODEL_SPEC.md` (novo).
- `docs/IMPLEMENTATION_STATUS.md` (este arquivo).

### Validação
- `cargo check -p aoryu-train -p aoryu-agent`: OK (warnings pré-existentes em outros crates; sem erros).

### Limitações / próximo
- `web_search` é básico (DDG HTML); falta providers configuráveis (SearxNG/Brave/SerpAPI), cache e extração melhor.
- Treino ainda é esqueleto (sem loop de treino/GPU/export GGUF).
- Motor Aoryu ainda sem visão, sem parser nativo de tool-call/thinking dedicado, sem GPU.
- Falta CLI `aoryu train` e integração no REPL/daemon/web.

