# AORYU AI — THE BLUE DRAGON ENGINE
**One engine. Every model. Every provider. Total control.**

Plataforma autônoma de IA multi-provider e multi-modelo em Rust: Provider Hub universal, catálogo dinâmico de modelos, gerenciador de runtimes locais, sistema multiagente, coding agent com ferramentas e uma TUI animada com o dragão japonês **AORYU**.

> Prioridade: Windows 11 x64 (RTX 3060 12GB · Ryzen 5 5600G · 24GB RAM), mas compila e roda em Linux/macOS.

## Início rápido

```powershell
cargo build --release
.\target\release\aoryu.exe init
.\target\release\aoryu.exe doctor
.\target\release\aoryu.exe catalog refresh --all
.\target\release\aoryu.exe accounts add openrouter
.\target\release\aoryu.exe models use openrouter/<modelo>
.\target\release\aoryu.exe chat "Olá, Aoryu!"
.\target\release\aoryu.exe          # abre a TUI
```

## O que já funciona (Fases 1–3 + base das demais)

- **CLI completa** (`aoryu init|doctor|status|config|logs|chat|providers|accounts|models|catalog|agent|daemon|tools`)
- **Provider Hub**: registry com 80+ provedores catalogados (OpenAI, Anthropic, Google, Azure, Bedrock, Mistral, xAI, DeepSeek, Groq, Together, Fireworks, OpenRouter, LiteLLM, runtimes locais, especializados multimodais…). Estados honestos: `catalog_only · planned · experimental · partial · fully_tested`.
- **Adaptadores reais**: OpenAI, Anthropic (Messages), Google Gemini (generateContent) e OpenAI-compatible (OpenRouter, Groq, Together, locais…) com streaming SSE, tool calling e embeddings onde a API suporta.
- **Múltiplas contas** por provedor, com segredos fora do `config.toml` (keyring do SO quando disponível; fallback em arquivo restrito 0600 — no Windows, DPAPI/keyring é o caminho recomendado).
- **Model Catalog**: sincronização real com [models.dev](https://models.dev/api.json?type=all) e [OpenRouter](https://openrouter.ai/api/v1/models), cache local, busca/filtros/comparação, preços com origem e data. Modelos públicos ≠ acessíveis pela conta — o catálogo distingue os dois.
- **Runtimes locais**: detecção de Ollama, llama.cpp, LM Studio, vLLM, SGLang, LocalAI; scan de `.gguf/.safetensors`; load/unload via `llama-server` como processo gerenciado com PID/porta/logs.
- **API Gateway + Model Router**: políticas (manual, cheapest, local-first, privacy-first, highest-context…), fallback registrado, telemetria de tokens/latência/custo estimado.
- **Agentes**: 10 perfis (Orchestrator, Architect, Developer, Reviewer, Debugger, Researcher, Tester, Optimizer, Documentation, Security) com modelo/provedor por agente e Tool Engine com sandbox de workspace, aprovação para ações destrutivas e backups `.aoryu-bak`.
- **Daemon local** (`127.0.0.1:8089`): `/health`, `/status`, `/providers`, `/models`, `/runtimes`, `/agents`, `/system` com autenticação por token opcional.
- **Compatível com Aoryu/OpenAI/Anthropic** (port do Aoryu, MIT — ver `docs/AORYU_PORT.md`): o daemon também serve `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/models`, `/metrics`, `/props`, `/slots`…; UI web própria AORYU em `/` (app React completo baseado no host do Aoryu, marca AORYU: Chat, Modelos, Monitor, Tarefas, Skills, API/Serving, Ajustes; estáticos em `web/dist` ou ao lado do exe) e web clássica estilo Aoryu em `/aoryu/`; terminal `aoryu connect` (OpenCode/Codex/Claude Code/omp/pi/Hermes/OpenClaw), `aoryu launch` e `aoryu monitor`; app desktop Tauri em `apps/aoryu-desktop/`.
- **TUI Ratatui** com memória persistente em Markdown (`MEMORY.md`, carregada em todas as sessões; `/remember <texto>` grava, `/memory` mostra, e a ferramenta `remember` permite ao agente guardar quando você pedir), skills em `.md` (`/skills` lista, `/skills <nome>` ativa, `/skills off` desativa; pastas `%LOCALAPPDATA%\aoryu\skills` e `.aoryu/skills`), seleção nativa de texto com o mouse (F8 alterna a captura), e dragão AORYU animado (estados: dormindo → furioso), layout adaptativo, painéis F1–F7, autocompletar de comandos slash (`/` com popup, Tab/setas/clique), fila de tasks, `/steer` (direciona e sobrescreve a task ativa) + botão Direcionar, thinking e texto em tempo real, status do motor e ferramentas em execução, contexto do modelo, painel de diffs/arquivos (git status/diff) e informações reais do sistema (CPU/RAM/GPU/VRAM via `nvidia-smi` quando disponível).
- **Motor nativo próprio (`aoryu-engine`)**: inferência em Rust puro, sem llama.cpp — GGUF, quantizações Q4_K/Q6_K/Q8_0/Q4_0/F16/F32, tokenizer BPE, Qwen2/Llama, forward pass com GQA, RoPE, KV cache e amostragem. CPU com kernels AVX2 fundidos (Q4_K/Q6_K) e cache de tensores; GPU **CUDA** (kernel `matvec` próprio via `nvcuda.dll`) com detecção de dispositivo, tetos de RAM/VRAM e fallback automático para CPU (Vulkan detectado, execução ainda não implementada). Bench no Qwen2.5-1.5B Q4_K_M: 3,15 → 10,41 tok/s na CPU (AVX2) e 17,21 tok/s em CUDA na RTX 3060. Use `aoryu engine devices`, `aoryu engine info <modelo.gguf>` e `aoryu engine run <modelo.gguf> -m "..." [--device auto|cpu|cuda|vulkan]` (build release).
- **Gera??o de imagem e ?udio (providers/gateway)**: oryu image generate <prompt> (DALL-E/gpt-image/compat), oryu audio speak <texto> (TTS) e oryu audio transcribe <arquivo> (STT) via provider OpenAI-compatible; daemon exp?e /v1/images/generations, /v1/audio/speech, /v1/audio/transcriptions.
- **Backends externos opcionais**: `aoryu models load ... --engine llama` (llama.cpp) ou `--engine aoryu` (Aoryu) para Vulkan/HIP, MoE ou visão, com auto-fit de camadas, CUDA em RTX 2060+, Vulkan nas demais GPUs, MoE no CPU/RAM, threads de CPU, KV q8_0, cache de prompts limitado e tetos obrigatórios de RAM/VRAM — ver [`docs/engine-and-resources.md`](docs/engine-and-resources.md).

## Arquitetura

Workspace Cargo com crates focados: `aoryu-core` (tipos/config/sysinfo), `aoryu-providers` (registry, adaptadores, catálogo, credenciais, gateway, router), `aoryu-runtime` (locais + processos), `aoryu-engine` (motor de inferência nativo em Rust), `aoryu-agent` (agentes/ferramentas/orquestrador), `aoryu-daemon` (Axum), `aoryu-tui` (Ratatui), `aoryu-cli` (binário `aoryu`).

**Regra fundamental:** adicionar um provedor novo não altera o núcleo — basta uma entrada no registry (ou um TOML em `provider-registry/custom/`) e, para executar, um adaptador de protocolo.



## Autonomous Execution Engine (fase inicial)

- `crates/aoryu-agent/src/autonomous/*`: `MissionTask` (state machine), `task_store` JSON atômico (`~/.config/aoryu/autonomous-tasks/`), completion gate, orchestrator com continuação/retry/resume.
- Loop: guard anti-parada prematura no no-tool-call (build/debug) em `crates/aoryu-agent/src/loop.rs`.
- CLI: `aoryu task create|list|show|pause|cancel|verify [--run-checks]|resume|run`.
- Daemon: `GET/POST /api/autonomous/tasks`, `GET /api/autonomous/tasks/{id}`, `POST /api/autonomous/tasks/{id}/pause|cancel|verify|resume`.
- TUI: `/tasks` mostra fila ativa e aponta tasks persistentes.
## Documentação

- [`docs/architecture.md`](docs/architecture.md) — arquitetura e decisões
- [`docs/roadmap.md`](docs/roadmap.md) — fases 1–10 e estado real
- [`docs/provider-system.md`](docs/provider-system.md) — Provider Hub, protocolos e estados de integração
- [`docs/model-catalog.md`](docs/model-catalog.md) — fontes, normalização e filtros
- [`docs/api-protocols.md`](docs/api-protocols.md) — OpenAI / Anthropic / Gemini / compatible
- [`docs/license-audit.md`](docs/license-audit.md) — auditoria de licenças e reutilização
- [`docs/engine-and-resources.md`](docs/engine-and-resources.md) — regras de produção: split GPU/CPU, memória e anti-vazamento

## Testes

```powershell
cargo test --workspace
```

## Licença

MIT OR Apache-2.0 (ver `LICENSE`). Arte do dragão é original, inspirada em referências visuais sem copiar marcas ou designs proprietários.
