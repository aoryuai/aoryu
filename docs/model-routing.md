# API Gateway, Model Router e telemetria (§12)

## Fluxo

```text
CLI / TUI / Daemon / Agente
  → Model Router (política/regra por tarefa)   [decisão registrada]
  → API Gateway (conta + credencial, retry, timeout 120s)
  → Adaptador de protocolo (OpenAI / Anthropic / Gemini / compatible)
  → Resposta normalizada + UsageRecord
```

Nenhum agente fala HTTP direto com provedor: tudo passa pelo gateway
(`aoryu_providers::gateway::ApiGateway`).

## Políticas

`manual` (padrão configurado), `cheapest_available`, `lowest_latency`,
`highest_context`, `local_first`, `cloud_first`, `privacy_first`,
`best_coding`, `best_reasoning`, `specific_provider` — via
`[routing] default_strategy` no `config.toml`. Regras por tarefa em
`[routing.rules]` (ex.: `coding = "local/qwen"`). A decisão expõe
`fallbacks` ordenados e `requires_confirmation` (trocar de provedor nunca é
silencioso quando a política exige). Retry: 3 tentativas com backoff apenas
para erros retryable (429/5xx/rede/timeout).

## Telemetria e custo

Cada chamada grava um `UsageRecord` (tokens de entrada/saída/raciocínio/
cache quando reportados, latência, sucesso/erro sanitizado) persistido em
`data_dir()/usage.jsonl` — sobrevive ao encerramento do CLI:

```powershell
aoryu usage            # resumo + últimas chamadas
GET /usage             # mesmo resumo via daemon
```

Custo estimado = tokens × preço/1M **do catálogo** (com fonte/data);
sem preço confiável o campo é `null`, nunca um chute. Diferencie sempre
"estimado localmente" de "faturado pelo provedor".
