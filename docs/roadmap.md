# AORYU AI — Roadmap e estado real

## FASE 1 — FUNDAÇÃO ✅ concluída

- Workspace Rust (7 crates), CLI (Clap), TUI (Ratatui+Crossterm), identidade Blue Dragon, logs (tracing), configuração TOML, sysinfo real.
- Resultado: `cargo build --release` gera `aoryu` funcional.

## FASE 2 — PROVIDER HUB CORE ✅ concluída (núcleo)

- Registry central com 80+ provedores, Credential Manager com múltiplas contas, endpoint personalizado (`providers add custom`), teste de conexão, tela Provider Control Center na TUI (F2).
- Estados honestos por provedor (`catalog_only` até `fully_tested`).

## FASE 3 — MULTI-PROTOCOL ENGINE ✅ parcial avançada

- ✅ OpenAI (Chat/Responses via completions, streaming SSE, tools, embeddings, listagem de modelos)
- ✅ Anthropic (Messages, system separado, tools, usage/cache)
- ✅ Gemini (generateContent, systemInstruction, usageMetadata)
- ✅ OpenAI-compatible (OpenRouter e genéricos com base_url)
- ⏳ Nativos pendentes: Bedrock (SigV4), Azure OpenAI (deployment), Vertex (ADC) — catalogados com `requires_deployment=true`.

## FASE 4 — MODEL CATALOG ✅ concluída (fontes principais)

- ✅ models.dev (`api.json?type=all`), ✅ OpenRouter (`/api/v1/models`), ✅ descoberta direta por conta, ✅ cache, busca/filtros/comparação, preços com origem/data, distinção público vs acessível.
- ⏳ LiteLLM como fonte complementar de metadados (referência para descoberta de novos provedores).

## FASE 5 — RUNTIME MANAGER ✅ base operacional

- ✅ Detecção Ollama/llama.cpp/LM Studio/vLLM/SGLang/LocalAI (dedupe por URL), listagem de modelos, scan de diretórios, load/unload/restart/stop-all via llama-server gerenciado (PID/porta/logs/background, flags `-ngl/-c/-t/-np`, estimativa de VRAM prévia). Registry persistido é recarregado em toda invocação — unload/restart funcionam entre sessões.
- ✅ Validado ao vivo: GGUF do Hugging Face (Qwen2.5-1.5B-Instruct Q4_K_M) baixado, carregado na RTX 3060 (Vulkan), chat/stream/agente/daemon/paralelo (2 slots) e unload pelo próprio AORYU.
- ⏳ Strata: adaptador honesto aguardando API/CLI documentada da versão instalada (sem endpoints inventados).
- ⏳ Reattach de handles `Child` após reboot (o encerramento usa o PID persistido, suficiente para unload/restart).

## FASE 6 — MODEL ROUTER ✅ base

- ✅ Políticas (manual, cheapest, highest-context, local/cloud/privacy-first, best-coding/reasoning), regras por tarefa, fallback registrado com flag de confirmação, telemetria de uso/custo/latência.
- ⏳ Orçamentos por conta e balanceamento multi-conta.

## FASE 7 — AGENT ENGINE ✅ concluída (núcleo)

- ✅ 10 perfis com prompt/permissões, Tool Engine (filesystem/search/git/terminal/logs/http), sandbox + aprovações, orquestrador com validação de conflitos e ordem topológica.
- ✅ Loop autônomo multi-step com tool-calling iterativo (`agent run --tools --mode plan|build|debug|review`): normaliza OpenAI/Anthropic/Gemini, respeita `allowed_tools ∩ modo`, aprovação interativa ou `--yes`, sessões persistidas. Validado ponta a ponta contra servidor OpenAI-compatible local (mock) e em testes unitários com executor fake.

## FASE 8 — CODING AGENT ✅ quase concluída

- ✅ Inspeção/leitura/busca/edição com backup, diff via git, execução de comandos aprovados.
- ✅ Undo por arquivo (`undo_file` restaura o `.aoryu-bak`); modos Plan/Build/Debug/Review como política de permissão do loop.
- ⏳ Checkpoints nomeados de workspace completo (além do backup por arquivo) — git continua sendo a rede de segurança oficial.

## FASE 9 — MULTI-AGENT ⏳ parcial avançada

- ✅ Orquestrador, delegação executável sequencial por dependências (`agent run-plan` com contexto entre etapas), detecção de conflitos de arquivo, limite de concorrência configurável.
- ⏳ Paralelismo real entre subtarefas independentes, Git worktree automático por subtarefa e comunicação entre agentes em runtime.

## FASE 10 — EXPANSÃO ⏳ parcial avançada

- ✅ Manifesto de plugins validado (`aoryu plugins list|validate`) e exemplo em `plugins/`; registry extensível por TOML sem recompilar (`provider-registry/custom/`).
- ✅ Cliente MCP mínimo funcional via stdio (`initialize` → `tools/list`/`tools/call`), validado contra servidor fake local.
- ✅ Sessões/memória (`aoryu sessions`, `--session` no chat/agente, compactação de contexto), telemetria persistida (`aoryu usage`, `/usage`), daemon com inferência real (`POST /chat`), TUI com inferência via canal sem bloquear a UI.
- ⏳ Plugins WASM/processo com carregamento, transporte MCP HTTP/SSE, adaptadores nativos (Bedrock/Azure/Vertex), instaladores Windows.

## FASE 11 — TUI avançada + motor híbrido ✅ nova entrega

- ✅ TUI: autocompletar slash (`/` com popup, Tab/Enter/setas/clique), fila de tasks, `/steer` + botão Direcionar (sobrescreve a task ativa), `/cancel`, thinking e texto em tempo real via streaming, ferramentas em execução com duração/resumo, status do motor, contexto estimado/reportado, painel de diffs/arquivos (git status/diff/stat + arquivos criados/modificados), spinner animado e dragão por estado, mouse habilitado.
- ✅ Worker de tasks da TUI em thread própria com runtime Tokio, streaming de tool calls no adaptador OpenAI-compatible e fallback não-streaming para adaptadores sem SSE.
- ✅ Motor local: backend automático (CUDA em RTX 2060+/Turing+, Vulkan nas demais GPUs, CPU sem GPU), auto-fit de camadas por padrão, MoE no CPU/RAM (`--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib`), threads padrão no offload parcial, opções completas do Strata (`--backend`, `--device`, `--threads`, `--ctx`, `--kv`, `--parallel`, `--vram-margin`, `--ram-margin`/`--max-ram`, `--cache-ram`, `--auto-unload`).
- ✅ Regras de produção de memória e anti-vazamento documentadas em `docs/engine-and-resources.md` (tetos obrigatórios, recusa de carga acima do orçamento, buffers limitados).
- ⏳ OpenGL e DLSS não são backends de inferência no llama.cpp/Strata — documentado de forma honesta (CUDA/Vulkan/HIP são os caminhos reais).
- ⏳ Aprovação destrutiva dentro da TUI (modal) — hoje a TUI roda no sandbox do workspace sem prompt no stdin.

## Critérios de aceitação (seção 29 do prompt)

Atendidos nesta entrega: catálogo de provedores visualizável, múltiplas contas, credenciais protegidas, teste de conexão, endpoints personalizados, consulta a catálogos externos, descoberta direta, busca/filtros/comparação de modelos, modelo padrão, requisições reais multi-protocolo, streaming, erros normalizados, roteamento por capacidade/política, telemetria, detecção de runtime local, listagem/carregamento de modelos locais, dragão original, TUI responsiva e comandos CLI funcionais. Itens restantes estão marcados ⏳ acima — sem declarações de superioridade sem testes comparativos reproduzíveis.
