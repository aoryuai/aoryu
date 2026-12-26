# Port do Strata para o AORYU

Clonado de https://github.com/Niko1221/Strata (MIT, v0.2.44) em
`%TEMP%\opencode\Strata` e comparado com o AORYU. Este documento registra o
que o Strata tinha que o AORYU **não** tinha, o que foi portado agora, o que
já existia equivalente, e o que ficou de fora (com o porquê).

## Resposta rápida

- **O AORYU já tinha página web?** Sim — `web/` (React+Vite, servida pelo
  daemon em `/`) com dashboard, chat/agente SSE, sessões, modelos, providers,
  agentes, memória, MCP e config. Mas era um único arquivo básico (sem
  Monitor, sem markdown, sem tema/i18n, sem imagens).
- **Terminal personalizado?** Sim, e avançado: TUI Ratatui própria
  (dragão animado, abas, fila/steer) + REPL no CLI. O que faltava era o
  *fluxo* estilo Strata (`launch`/`connect`/`monitor`) e a API compatível.
- **App completo do Strata adaptado?** A parte portável dele, sim: prefixed
  web vanilla completa (`terminal/serve/web`) servida pelo daemon, API
  `/v1/*` idêntica no daemon, comandos de terminal equivalentes e shell
  desktop Tauri mínimo. O engine C++/CUDA, o app-host Node e o terminal
  Python não foram copiados (ver "Fora do port").

## O que o Strata tem × AORYU (antes → depois)

| Área (Strata) | AORYU antes | AORYU agora |
|---|---|---|
| Web vanilla leve (`terminal/serve/web`: Chat c/ sidebar+busca+import/export .md, anexos drag-drop, drawer de sampling, tema claro/escuro, i18n 10 línguas, math KaTeX, preview de código, Monitor c/ séries GPU/VRAM/temp/potência/PCIe, experts heatmap, share snapshot, sessões em localStorage) | Web React básica 1 arquivo, sem Monitor/math/tema/i18n | **Copiada e adaptada** p/ `crates/aoryu-daemon/strata-web/` (marca AORYU, ver NOTICE.md lá), servida em **`/strata/`**; página de monitor em `/strata/web/monitor.html` |
| API do servidor: `POST /v1/chat/completions` (stream+tools), `/v1/completions`, `/v1/responses`, `/v1/messages` (Anthropic), `GET /v1/models[/{id}]`, `/props`, `/slots`, `/metrics` (JSON+Prometheus), `/mcp`, `/api-monitor`, `/api/requests`, `/load`, `/unload`, `/health` | Só API própria do daemon (`/chat`, `/agent/run`…); nenhum `/v1/*` | **Implementado** em `crates/aoryu-daemon/src/compat.rs`, na raiz e aninhado em `/strata/` (a UI usa URLs relativas). Inferência via providers já configurados no AORYU |
| `strata connect <app>` (OpenCode, Codex, Claude Code, Cline, omp, pi, Hermes, OpenClaw, DeepSeek Harness) c/ `--write` (backup+merge), `--check` (prompt+tool call), `--output json`, mascaramento de chave | Nada (só conectar provider/conta no `providers/accounts add`) | **`aoryu connect`** portado de `strata_cli/launch/harness.py` (mesmos arquivos/ambientes/limites, provedor `aoryu`, env `AORYU_API_KEY`): lista, imprime, `--write` c/ backup `.aoryu-bak-*`, `--check` c/ exit code, `--output json` |
| `strata launch` (wizard: modelo c/ fits/não-cabe, contexto, visão, paralelo, tuning, acesso/túnel, preset; `--plan/--yes/--no-tui/--status/--stop`, erro c/ nome mais próximo) | `daemon start` cru + `models load` separado | **`aoryu launch`**: `--plan`, `--status`, `--stop`, `--yes` (grava `--model` como padrão), `--no-tui`, `--open`, sugestão por proximidade quando o modelo não está no catálogo. Sem wizard interativo/tuning (ver fora) |
| `strata monitor` (dashboard Rich: atividade, tok/s, memória, requisições recentes; `--once`, `--json`) + web Monitor | TUI mostrava as próprias tasks; sem cliente de monitor de servidor | **`aoryu monitor`** (texto) sobre `/metrics` + view **Monitor** na web React (auto-refresh, hardware/totais, tabela de requisições, links p/ monitor do Strata) |
| `strata status --url --json` | `aoryu status` só local | `aoryu status --url URL [--json]` lê daemon AORYU ou servidor Strata |
| Desktop app Tauri (`app/desktop`: shell + supervisor + updater + instaladores Win/Linux/Mac; engine baixado na 1ª partida) | GUI egui básica (`aoryu-gui`), sem instalador/updater | **`apps/aoryu-desktop/`**: shell Tauri adaptado (sobe `aoryu daemon start` se preciso, abre `/strata/`). Compila (`cargo check`); instalador via `cargo tauri build`. Sem updater/supervisor de engine |
| Downloads retomáveis em background (`strata downloads`, painel do app: progresso/velocidade/ETA, pause/resume/cancel) | `models download`/engines install one-shot | **NÃO portado ainda** (próximo passo sugerido; ver abaixo) |
| Catálogo c/ veredito fits/tight/não-cabe por GPU+VRAM (`strata launch`/app) | Catálogo rico, `models load --auto-fit` calcula -ngl, mas sem veredito visual no launch | Parcial: `launch --plan` mostra modelo/provider; veredito VRAM por modelo **não** portado |
| Perfis de serve, `tune/calibrate/bench/timeskip`, `scan` por conteúdo c/ SHA, `connection create/list/set` (endpoint nomeado, só nome da env da chave), `complete` (tab completion gerada) | `engine inspect` (GGUF, qualquer arch) cobre parte do `scan`; sem perfis/tune/bench/timeskip/complete | **NÃO portados** (engine-específicos; priorizar downloads+complete+connections depois) |
| App React completo (`app/host`: 10 telas Setup/Models/Monitor/Tasks/Skills/Tuning/Serving/ModelRun, 115 componentes, host Node c/ 128+ módulos: downloads, catálogo por GPU, browser visual, voice, tarefas, túneis…) | Web React própria (9 views) + agentes/skills/MCP/sessões no core | **Frontend copiado e adaptado** para `web/` (marca AORYU, servido em `/` a partir de `web/dist`); rotas `/api/*` reimplementadas em `crates/aoryu-daemon/src/web_ui.rs` (chat NDJSON, chats, tarefas, skills, workspaces, runtime, serving, monitor, setup). **Host Node NÃO copiado** (128+ módulos acoplados ao engine Python do Strata). Motor nativo do Strata (instâncias/downloads, timeskip, visual-browser, LoRA/projetores) não existe no AORYU: rotas respondem vazio/501/`available:false`. Chat da UI ainda sem tools/agente e sem usage de tokens. |
| Engine próprio C++/CUDA/Metal/SYCL (`engine/`, 3.7k arquivos, ~100MB: GGML-free, offload SSD, n-gram, drafter DFlash, vision reader) | Engine nativo Rust (`aoryu-engine`, só qwen2/llama densos) + llama.cpp/Strata externos via runtime (`aoryu engines install strata` já existia) | **NÃO copiado** (substituiria o engine inteiro; o AORYU já consome o engine do Strata como provider externo `strata-local` quando instalado) |

## Como usar o que entrou

```powershell
# 1) Subir (daemon + URLs) ou só ver o plano:
aoryu launch --plan
aoryu launch                 # sobe o daemon se estiver fora do ar
aoryu launch --status        # o que está servindo
aoryu launch --stop

# 2) Monitor:
aoryu monitor                # terminal, ao vivo
aoryu monitor --once --json
# web: aba Monitor (React, /) ou /strata/ (aba Monitor da web do Strata)
#      detalhe por requisição: /strata/web/monitor.html

# 3) Conectar apps externos ao AORYU (OpenAI/Anthropic-compatível):
aoryu connect                # lista os apps
aoryu connect opencode       # imprime o arquivo (chave mascarada)
aoryu connect opencode --write
aoryu connect codex --check  # prompt + tool call reais (exit 1 se falhar)
aoryu connect claude-code --output json

# 4) Status de servidor remoto (AORYU ou Strata):
aoryu status --url http://127.0.0.1:8089 --json

# 5) Desktop:
cd apps\aoryu-desktop\src-tauri ; cargo build --release
```

Endpoints novos do daemon (além dos `/health /status /chat /agent/run …`):
`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, `/v1/completions`,
`/v1/responses`, `/v1/messages`, `/v1/images/generations` (501 — sem backend
de imagem), `/v1/status`, `/props`, `/slots`, `/metrics` (+`?format=prometheus`,
`GET /metrics/prometheus`), `/mcp`, `/api/requests`, `/api-monitor`,
`/api/expert-heat` (`configured:false` — sem MoE/experts no AORYU), `/load`,
`/unload`, `/settings`, `/shutdown`. Web do Strata: `/strata/`.

Limitações honestas do port:

- `/v1/images/generations` e `/slots?action=save|restore`: 501 explicando.
- `/config` (edição pela web do Strata): `keys: []` na UI aninhada (cartão
  some sozinho); a config real continua em `aoryu config` / `GET /config`.
- `/mcp`: lista os servidores configurados; tools são descobertas pelo agent
  loop (`aoryu mcp`), não por esta rota.
- Métricas de hardware: GPU util/mem/temps/potência = `null` (o `sysinfo` do
  AORYU só tem nome/VRAM total); tok/s vem das requisições `/v1` registradas
  pelo daemon (anel de 500).
- `connect --check` de tool call exige modelo com function calling real;
  modelo local pequeno tende a responder em texto (check falha com exit 1,
  mostrando a resposta).

## Próximos passos sugeridos (ordem)

1. Downloads retomáveis (`aoryu downloads` + painel web) reaproveitando o
   `models download` existente com arquivo `.part` + Range/resume.
2. `aoryu complete --shell bash|zsh|fish|powershell` gerando completion a
   partir do Clap (como `strata complete`).
3. `aoryu connection create/list/show/set` (endpoint nomeado + nome da env da
   chave, sem segredo em disco) para `monitor/status --connection`.
4. Veredito fits/tight por modelo no `launch --plan` (VRAM detectada × peso
   do GGUF/quantização do catálogo).
5. Wizard interativo de `launch` (telas) se o fluxo sem telas provar pouco.
