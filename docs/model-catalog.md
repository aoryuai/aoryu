# Model Catalog Engine

## Fontes (complementares)

1. **models.dev** — `GET https://models.dev/api.json?type=all` (mapa provedor → modelos com `limit.context/output`, `cost`, `modalities`, `attachment`, `reasoning`, `tool_call`). Confiança: `community_reported`.
2. **OpenRouter** — `GET https://openrouter.ai/api/v1/models` (público; preço por token convertido para USD/1M; `architecture.modality/input_modalities`; `supported_parameters` → tools/structured). Confiança: `provider_reported`.
3. **Descoberta direta** — endpoint real de listagem da conta conectada (`/models` OpenAI-compat, `/models` Anthropic/Gemini, `/api/tags` Ollama). Marca `accessible=true`.
4. **Cadastro manual / runtimes locais** — modelos locais descobertos por scan ou listagem do runtime.

Nenhuma fonte é verdade absoluta: o catálogo externo pode afirmar que um modelo existe, mas somente a conexão verificada confirma acesso pela conta.

## Normalização

`ModelInfo` unificado: ID original + canonical ID, provedor que expõe (gateway ≠ criador), criador/família quando conhecidos, modalidades de entrada/saída, contexto/saída máxima, capacidades (reasoning/tools/streaming/vision/json/structured), quantização, preços por 1M (entrada/saída/cache) **com fonte e data**, limites quando informados, região/deployment, `is_local`, `is_free`, confiança (`known/unknown/not_applicable/provider_reported/community_reported/user_configured`) e flag `accessible`.

Dados ausentes permanecem `None`/`Unknown` — nunca inventamos contexto, preço ou capacidade.

## Uso

```powershell
aoryu catalog refresh --all
aoryu catalog refresh --provider openai   # descoberta direta pela conta
aoryu models search qwen --tools
aoryu models search --vision --context-min 128000
aoryu models search --local --free
aoryu models inspect <id>
aoryu models compare <a> <b>
aoryu models use openrouter/<modelo>
```

Cache local em `<data>/catalog/models-cache.json`; refresh manual ou agendável por `refresh_interval_hours` (a automação completa entra com o daemon scheduler). Nada é apagado automaticamente: atualizar o catálogo nunca remove contas ou credenciais.
