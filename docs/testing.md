# Testes (§28)

```powershell
cargo test --workspace
cargo build --release
```

## Camadas

- **Unitários por crate** (`#[cfg(test)]` nos módulos):
  - `aoryu-core`: config roundtrip, sanitização de segredos, classificação
    HTTP, sessões (compactação/ids), manifestos de plugin.
  - `aoryu-providers`: registry (busca/estados honestos), parsing
    OpenAI/Anthropic/Gemini, fingerprint sem vazar segredo, roteador
    (manual/cheapest/regra por tarefa), catálogo (ingest models.dev +
    OpenRouter, dedup, filtros), fórmula de custo.
  - `aoryu-runtime`: portas padrão, Strata honesto, estimativa de VRAM/RAM.
  - `aoryu-agent`: 10 perfis/permissões, conflitos de arquivo e ordem
    topológica do orquestrador, sandbox/approval/undo do Tool Engine,
    loop com executor fake (executa ferramenta, Plan bloqueia escrita,
    parsing dos 3 protocolos), cliente MCP (helpers).
  - `aoryu-tui`: estados do dragão e modo de movimento reduzido.
- **Integração do binário** (`crates/aoryu-cli/tests/smoke_cli.rs`):
  `--version/--help`, `init/status/agent list/tools list/providers list/
  usage`, ciclo completo de sessões (new/list/show/delete) e falha limpa de
  `chat` sem conta — tudo com `AORYU_DATA_DIR`/`AORYU_CONFIG_DIR`
  temporários, sem rede e sem chaves.

## O que NÃO é testado automaticamente

Chamadas reais a provedores (exigem conta do usuário) e runtimes locais
reais. Validações manuais reproduzíveis já feitas: `catalog refresh --all`
(models.dev + OpenRouter), agente com loop contra servidor
OpenAI-compatible local (mock), daemon `/chat` real via gateway e cliente
MCP contra servidor stdio fake. Nenhuma API key real fica em teste ou repo.
