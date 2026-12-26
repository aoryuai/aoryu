# Provider Hub — sistema de provedores

## Registro central

`ProviderRegistry` mantém descritores com: ID, nome, categoria, website/docs, endpoint padrão, protocolos, métodos de auth, regiões, modalidades, modo de descoberta, estado de integração, versão do adaptador e data da última verificação. Provedores customizados podem ser adicionados por TOML em `<config>/providers/` ou via `aoryu providers add custom` — **sem recompilar e sem tocar o núcleo**.

## Estados de integração (honestos)

| Estado | Significado |
|---|---|
| `catalog_only` | Nome/metadados no catálogo; sem adaptador executando inferência |
| `planned` | Adaptador planejado |
| `experimental` | Adaptador funcional sem suíte completa contra a conta real |
| `partial` | Núcleo do protocolo implementado (chat/streaming/tools conforme API) |
| `fully_tested` | Validado ponta a ponta com conta real |
| `deprecated` | API descontinuada |

Na Fase 2/3: OpenAI, Anthropic, Gemini e OpenAI-compatible estão `partial`; Ollama/llama.cpp/LM Studio/vLLM estão `experimental` (via runtime manager). Todo o restante está `catalog_only` — **não declaramos implementado o que é apenas um nome no catálogo**.

## Protocolos e adaptadores

Cada adaptador implementa `ProviderAdapter` (validate, discover, chat, health) com capacidades especializadas opcionais (streaming, embeddings). Operação não suportada retorna `UnsupportedCapability` explícito.

- **OpenAI**: `GET /models`, `POST /chat/completions` (+SSE), `POST /embeddings`. Bearer auth.
- **Anthropic**: `POST /messages` com `x-api-key` + `anthropic-version`; system separado; blocos `text`/`tool_use`.
- **Gemini**: `GET /models`, `POST /models/{modelo}:generateContent` com `x-goog-api-key`; `systemInstruction`; `usageMetadata`.
- **OpenAI-compatible**: mesmo contrato do OpenAI com `base_url` por instância — cobre OpenRouter, Groq, Together, Fireworks, DeepInfra, locais (Ollama OpenAI-compat, LM Studio, vLLM…) quando o usuário configura a URL correta.

Nativos futuros (Bedrock SigV4, Azure deployment+api-version, Vertex ADC/OAuth) terão adaptadores dedicados; o campo `requires_deployment` já sinaliza esses provedores.

## Credenciais e contas

Múltiplas instâncias por provedor (`openai-main`, `openai-dev`…). O `config.toml` guarda apenas `credential_ref = "credential:<instance>"`. Segredos vivem no Credential Manager: keyring do SO quando disponível (macOS Keychain / Linux Secret Service via CLI do sistema); fallback em arquivo com permissão 0600 (Unix). No Windows, o Credential Manager/DPAPI é o caminho recomendado e está documentado como pendência de endurecimento. Chaves nunca aparecem na TUI, em logs ou em exportações; erros de provedores passam por `sanitize()`.

Métodos suportados hoje: `api_key`, `bearer` (header), `env_var` (referência a variável de ambiente) e headers customizados por instância. OAuth2/cloud creds entram com os adaptadores nativos correspondentes — sempre via interfaces oficiais, sem engenharia reversa de cookies/assinaturas.

## Isolamento

Timeout por requisição, retry com backoff apenas para erros retryable (429/5xx/rede/timeout), erros normalizados (`AoryuError::from_http_status`) e telemetria por requisição (`UsageRecord`). Um provedor falhando não derruba os demais: o gateway registra a falha e o router só troca de provedor dentro das políticas autorizadas, sinalizando quando confirmação é exigida.

## Plugins (desenho)

Manifest TOML com `[plugin] id/name/version/kind`, `[capabilities]` e `[permissions]` (network/filesystem/process). Preferência por WASM/WASI ou processos isolados para plugins externos; nada de ABI dinâmica instável entre bibliotecas Rust.
