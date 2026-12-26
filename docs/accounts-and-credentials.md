# Contas e credenciais (§10)

## Modelo

Múltiplas contas por provedor, cada uma com identidade própria:

```text
openai (Main)        → instance: openai,            credential: credential:openai
openai (Dev)         → instance: openai-dev,        credential: credential:openai-dev
openrouter (Pessoal) → instance: openrouter,        credential: credential:openrouter
```

O `config.toml` guarda **apenas** `credential_ref` — nunca o segredo.
Metadados (sem segredo) ficam em `data_dir()/credentials.toml`.

## Comandos

```powershell
aoryu accounts add openai --name Dev --instance openai-dev   # interativo ou env
aoryu accounts add openrouter --env-var OPENROUTER_API_KEY   # sem digitar a chave
aoryu providers connect groq --env-var GROQ_API_KEY          # add + teste de conexão
aoryu accounts list                                          # fingerprint truncado, nunca a chave
aoryu accounts test openai-dev
aoryu accounts set-default openai-dev
aoryu accounts remove openai-dev                             # apaga também do cofre
aoryu providers disconnect openai-dev                        # só desabilita (preserva a credencial)
```

Ordem de obtenção da chave em `accounts add`: `--api-key` > `--env-var` >
variável `<PROVIDER>_API_KEY` > prompt interativo.

## Backend de segredos (honesto por plataforma)

- **macOS**: Keychain via `security` · **Linux**: Secret Service via `secret-tool`.
- **Windows**: backend `dpapi-file` — o segredo é cifrado com DPAPI
  (escopo CurrentUser, via `ProtectedData` do PowerShell, segredo por stdin)
  e gravado como `dpapi:<base64>` em `data_dir()/secrets.enc`. Verificado:
  o arquivo não contém o texto claro. Valores legados em claro (anteriores
  ao DPAPI) continuam legíveis e são re-gravados cifrados na próxima
  escrita daquela credencial. A cifra só decifra na mesma conta Windows.
- Sem keyring/DPAPI: arquivo protegido `secrets.enc` (0600 no Unix).
- Nunca exibimos a chave na TUI/CLI/logs: apenas fingerprint SHA-256
  truncado (8 hex) para conferência.
- `env_var`: a chave nem é copiada — é lida do ambiente a cada uso.

Métodos suportados hoje: `api_key`, `bearer` (implícito nos adaptadores),
`env_var` e headers customizados por instância. OAuth2/cloud creds
(Bedrock SigV4, Vertex ADC, Entra ID) seguem como desenho de adaptadores
nativos futuros — não simulamos autenticação proprietária.
