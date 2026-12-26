# Tool Engine e MCP (§17)

## Ferramentas builtin

`aoryu tools list` mostra todas; destrutivas são marcadas com ◆.

| Ferramenta | Tipo | Notas |
|---|---|---|
| `list_dir`, `read_file` | leitura | sandbox do workspace, truncagem segura |
| `write_file` ◆ | destrutiva | backup `.aoryu-bak` antes de sobrescrever |
| `apply_patch` ◆ | destrutiva | substitui trecho exato; backup prévio |
| `undo_file` ◆ | destrutiva | restaura o `.aoryu-bak` (checkpoint por arquivo) |
| `search_files`, `search_text` | leitura | ignora `target/`, `.git/`, `node_modules/` |
| `run_command` ◆ | destrutiva | shell do SO no workspace; bloqueia destruição óbvia em massa |
| `git_status`, `git_diff` | leitura | via git local |
| `read_logs` | leitura | últimas N linhas |
| `http_get` | rede | GET texto via `curl` (20s); exige `allow_external_network` |

Uso direto pela CLI (respeita as mesmas permissões):

```powershell
aoryu tools list-dir .
aoryu tools read README.md
aoryu tools search "ProviderAdapter"
aoryu tools git-status
aoryu tools undo crates/aoryu-core/src/config.rs
aoryu tools http-get https://example.com   # invocação direta libera a rede só aqui
```

Toda ferramenta declara nome/descrição/schema (`tool_schemas()`), timeout
implícito onde aplicável e resultado normalizado (`ToolResult`). O loop do
agente só anuncia ao modelo a interseção `allowed_tools ∩ modo`.

## MCP (cliente stdio mínimo)

`aoryu mcp` implementa o handshake documentado do Model Context Protocol
sobre JSON-RPC 2.0 por stdio: `initialize` → `notifications/initialized` →
`tools/list` / `tools/call`. O servidor roda como processo filho local e é
encerrado ao fim do comando.

```powershell
aoryu mcp tools --server "npx -y <servidor-mcp>"
aoryu mcp call --server "npx -y <servidor-mcp>" --tool meu_tool --args '{"chave":"valor"}'
```

Limitações honestas desta fase: comando dividido por espaços (sem aspas
aninhadas), sem timeout de leitura configurável e sem transporte HTTP/SSE —
apenas stdio. Em PowerShell 5.1, aspas em `--args` podem ser removidas ao
passar para executivos nativos; use `cmd /c` ou outra forma de passagem
íntegra do JSON.
