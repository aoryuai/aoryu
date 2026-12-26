# Plugins (§24)

## Manifesto

Plugins são declarados por TOML (validado por `aoryu plugins validate`):

```toml
[plugin]
id = "custom-provider"
name = "Custom AI Provider"
version = "1.0.0"
kind = "provider"            # provider | model | tool | agent | interface

[capabilities]
model_discovery = true
chat = true
streaming = true
tools = false

[permissions]
network = true
filesystem = false
process_execution = false
```

```powershell
aoryu plugins list                       # config_dir/plugins + ./plugins
aoryu plugins validate plugins/exemplo-provider-plugin.toml
```

Regras: `id`/`name`/`version` obrigatórios, `id` só `[a-z0-9-_]`, `kind`
precisa ser um dos cinco tipos.

## Modelo de execução (honesto)

Nesta fase o AORYU **valida e registra** manifestos; não carrega código de
plugin em processo. Plugins externos devem rodar como processos isolados
(como servidores MCP via stdio — cliente já implementado) ou em
WASM/WASI quando o runtime for incorporado. Não dependemos de ABI dinâmica
Rust porque ela é instável entre versões do compilador.

Provedores customizados sem plugin já funcionam hoje via registry TOML
(`provider-registry/custom/*.toml` ou `config_dir/providers/*.toml`) +
`accounts add --base-url`, sem recompilar — ver
`provider-registry/custom/exemplo-provider.toml`.
