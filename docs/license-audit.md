# License Audit — reutilização de projetos

Regras aplicadas (seção 23.1 do prompt mestre): ler a licença antes de reutilizar, avaliar compatibilidade e dependências transitivas, registrar procedência e preferir integração via API/protocolo quando copiar código não for adequado.

## Dependências diretas do workspace

| Crate | Licença | Uso |
|---|---|---|
| serde / serde_json / toml | MIT OR Apache-2.0 | serialização/config |
| tokio | MIT | runtime async |
| reqwest (rustls) | MIT OR Apache-2.0 | HTTP/SSE |
| async-trait | MIT OR Apache-2.0 | traits async de adaptadores |
| clap | MIT OR Apache-2.0 | CLI |
| ratatui / crossterm | MIT | TUI |
| axum | MIT | daemon HTTP local |
| tracing / tracing-subscriber | MIT | logs estruturados |
| anyhow / thiserror | MIT OR Apache-2.0 | erros |
| chrono / uuid / dirs / sha2 / hex / url / futures-util | MIT OR Apache-2.0 | utilitários |

Todas são permissivas e compatíveis com a licença do projeto (**MIT OR Apache-2.0**). Nenhuma dependência copyleft (GPL/AGPL) é incorporada ao núcleo.

## Projetos de referência (análise sem cópia indiscriminada)

| Projeto | Licença conhecida | Como o AORYU se relaciona |
|---|---|---|
| OpenCode (anomalyco/opencode) | MIT | Referência de arquitetura de providers/TUI; nenhuma cópia de código nesta fase |
| LiteLLM (BerriAI) | MIT | Referência de catálogo de provedores e como fonte complementar de metadados |
| models.dev | dados públicos com atribuição | Consumido via API pública (`api.json`), com fonte registrada por modelo |
| llama.cpp (ggml-org) | MIT | Integração por processo/API (`llama-server`), sem fork do código de inferência |
| Ollama | MIT | Integração via API HTTP documentada (`/api/tags`, `/api/version`) |
| Ratatui | MIT | Dependência direta (crates.io) |
| OpenRouter | serviço comercial | Consumo via API pública documentada |

## Arte e identidade

O dragão AORYU (ASCII/Unicode, estados e animações) é **arte original** criada para este projeto, inspirada em referências visuais genéricas de interfaces de terminal — sem copiar marcas, personagens, logotipos ou designs proprietários.

## Processo para novas dependências

1. Verificar licença e patentes (Apache-2.0 é preferível quando houver escolha).
2. Checar manutenção, versões e compatibilidade com Windows 11 x64.
3. Registrar procedência neste arquivo antes do merge.
4. Se um projeto for incorporado como código, preservar avisos de copyright e documentar alterações.
