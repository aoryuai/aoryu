# AORYU AI — Arquitetura

## Visão geral

O AORYU é uma plataforma modular em Rust. O princípio estrutural mais importante: **nenhum componente depende de um provedor específico**. Provedores entram por adaptadores de protocolo registrados num catálogo central; agentes falam apenas com o API Gateway; a TUI fala apenas com o estado local e comandos.

```text
aoryu (binário)
├── TUI (Ratatui) ── dragão, painéis, boot com info real
├── CLI (Clap) ───── comandos da seção 22 do prompt mestre
├── Daemon (Axum) ── API HTTP local 127.0.0.1:8089
│
├── Agent Engine ─── 10 perfis + orquestrador + Tool Engine (sandbox)
├── API Gateway ──── retry, timeout, telemetria, custo estimado
├── Model Router ─── políticas e fallback registrado
├── Provider Hub ─── Registry · Adaptadores · Credenciais · Catálogo
└── Runtime Manager─ Ollama/llama.cpp/LM Studio/vLLM + Process Manager
```

## Crates do workspace

| Crate | Responsabilidade |
|---|---|
| `aoryu-core` | Tipos normalizados, `AoryuConfig` (TOML), erros tipados, sysinfo (CPU/RAM/GPU/VRAM — RAM real no Windows via CIM), sessões/memória, manifesto de plugins |
| `aoryu-providers` | Registry de provedores, adaptadores HTTP por protocolo, Credential Manager, Model Catalog (models.dev/OpenRouter), Gateway (retry/custo/telemetria persistida), Router |
| `aoryu-runtime` | Backends locais, detecção, scan de modelos, Process Manager (PID/porta/logs/restart), estimativa de VRAM/RAM |
| `aoryu-agent` | Perfis de agentes, loop autônomo com tool-calling (modos Plan/Build/Debug/Review), orquestrador (dependências/conflitos), Tool Engine com sandbox/aprovações/undo, cliente MCP stdio |
| `aoryu-daemon` | API Axum local com token opcional; recusa bind não-loopback sem token; `POST /chat` real via gateway, `/usage`, `/logs`, `/processes` |
| `aoryu-tui` | Dragão animado (Unicode/ASCII, FPS, movimento reduzido), layout adaptativo, painéis F1–F7, comandos slash com autocompletar (Tab/setas/clique), fila de tasks, steer (/steer + botão), thinking/texto em tempo real, ferramentas em execução, contexto, diffs/arquivos (git), buffers limitados; worker assíncrono em thread própria (`aoryu-cli/src/tui_runner.rs`) — a UI nunca bloqueia |
| `aoryu-cli` | Binário `aoryu`: dispatch de todos os subcomandos (`sessions`, `usage`, `plugins`, `mcp` incluídos) |

## Fluxo de uma requisição

```text
AGENT/CLI → MODEL ROUTER (política/regra) → API GATEWAY (conta+credencial)
  → ADAPTADOR DO PROTOCOLO → HTTP/SSE → RESPOSTA NORMALIZADA
  → (opcional) TOOL EXECUTION → RESULTADO + UsageRecord (tokens/custo/latência)
```

## Decisões técnicas

- **Protocolos, não provedores**: OpenAI, Anthropic, Gemini e OpenAI-compatible cobrem a maioria dos serviços. Provedores com exigências próprias (Bedrock SigV4, Azure deployment, Vertex ADC) entram como adaptadores nativos dedicados quando implementados — nunca forçamos um genérico onde a API exige assinatura/região.
- **Catálogo ≠ disponibilidade**: models.dev/OpenRouter informam o que existe publicamente; apenas a descoberta direta pela conta marca `accessible=true`.
- **Segredos fora do config**: `config.toml` guarda apenas `credential_ref`. O cofre usa keyring do SO quando disponível.
- **Sem crates vazios**: cada crate do workspace tem código real e testes.
- **Windows-first, portátil**: caminhos via `dirs`, processos via `Command` com flags Windows quando aplicável, GPU via `nvidia-smi`.



## Autonomous Execution Engine (fase inicial)

- **State machine**: `queued -> planning -> executing -> verifying -> (completed|recovering|paused|blocked|failed|cancelled)` com transições validadas/persistidas.
- **Persistência**: `aoryu-agent/src/autonomous/task_store.rs` (JSON atômico, `~/.config/aoryu/autonomous-tasks/`).
- **Completion gate**: `completion.rs` bloqueia conclusão com critério pendente/erro/limite de etapas.
- **Orchestrator**: `orchestrator.rs` continua/retry/resume e grava eventos/checkpoints.
- **Integrações**: CLI `aoryu task ...`, daemon `/api/autonomous/tasks/*`, TUI `/tasks` (ponte), loop guard anti-parada prematura.
## Segurança (resumo)

Workspace sandbox com proteção anti-traversal (componentes `..`/absolutos e canonicalização do pai), aprovação para ferramentas destrutivas, bloqueio de comandos óbvios de destruição em massa, sanitização de logs/erros, daemon loopback-only por padrão e telemetria sem segredos. Detalhes em `docs/provider-system.md` e no código de `aoryu-agent/src/tools.rs`.
