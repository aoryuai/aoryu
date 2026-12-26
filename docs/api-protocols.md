# API Protocols

## Matriz de suporte (Fases 2–3)

| Capacidade | OpenAI | Anthropic | Gemini | OpenAI-compatible |
|---|---|---|---|---|
| Listar modelos | ✅ `GET /models` | ✅ `GET /models` (quando disponível) | ✅ `GET /models` | ✅ `GET /models` |
| Chat | ✅ `/chat/completions` | ✅ `/messages` | ✅ `:generateContent` | ✅ `/chat/completions` |
| Streaming | ✅ SSE `data:` | ⏳ (contrato prevê; requer parser de eventos Anthropic) | ⏳ (`streamGenerateContent`) | ✅ SSE |
| Tool calling | ✅ `tools[]` | ✅ `tools[]` (input_schema) | ✅ `functionDeclarations` | ✅ conforme endpoint |
| Embeddings | ✅ `/embeddings` | — (sem endpoint oficial equivalente) | via `embedContent` (pendente) | ✅ conforme endpoint |
| System prompt | mensagem `system` | campo `system` | `systemInstruction` | mensagem `system` |
| Usage | `prompt/completion_tokens` (+reasoning/cache quando presentes) | `input/output_tokens`, cache_read | `usageMetadata` (prompt/candidates/thoughts/cached) | igual OpenAI |
| Auth | Bearer | `x-api-key` + `anthropic-version: 2023-06-01` | `x-goog-api-key` | Bearer/custom headers |

## Normalização com preservação

Internamente usamos `ChatRequest`/`ChatResponse`/`StreamEvent` normalizados. Campos específicos do provedor viajam em `provider_options` e são **preservados** no payload final do adaptador correspondente — nunca removidos silenciosamente. O usuário pode usar recursos nativos (ex.: `reasoning_effort`, `thinking`, `generationConfig`) quando o adaptador os repassa.

## Erros

HTTP de provedores é classificado em `AoryuError` (BadRequest, InvalidCredential, ModelNotFound, RateLimited, ServiceUnavailable, Timeout, Network…) com corpo sanitizado (redação de tokens/chaves) e truncado. Retry apenas para erros retryable, com backoff curto.

## Nativos planejados

- **AWS Bedrock**: SigV4 + regiões + `InvokeModel`/`Converse`.
- **Azure OpenAI**: deployment no path + `api-version`; listagem via Azure management quando autorizado.
- **Vertex AI**: ADC/OAuth2 + projeto/região no path.
- **Realtime/WebSocket, Batch, Files, imagens/áudio/vídeo**: contratos por capacidade previstos nas traits; serão anunciados apenas quando implementados de fato.
