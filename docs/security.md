# Segurança (§25)

## O que está implementado

- **Segredos fora do config** e nunca em logs/TUI/exportações
  (`sanitize()` remove bearer/api-key de mensagens de erro).
- **Workspace sandbox**: ferramentas só acessam caminhos dentro da raiz;
  `..`, absolutos e prefixos são rejeitados, com canonicalização do pai
  contra symlinks que escapam (`ToolContext::resolve_in_workspace`).
- **Aprovação para destrutivas** (`write_file`, `apply_patch`, `undo_file`,
  `run_command`): prompt `[s/N]` na CLI; sem aprovador configurado, nega.
  `--yes` é consentimento explícito e auditável no histórico da sessão.
- **Comandos destrutivos óbvios bloqueados** (`rm -rf /`, `format c:`,
  `del /s /q c:`, fork-bomb, `mkfs`, `dd if=`).
- **Modos somente leitura**: Plan/Review do agente não executam destrutivas
  mesmo com aprovação; o perfil pode restringir ainda mais.
- **Rede externa de ferramentas desligada por padrão**
  (`[security] allow_external_network`); `http_get` só com flag ativa ou
  invocação direta `aoryu tools http-get`.
- **Daemon loopback-only**: bind fora de `127.0.0.1` exige token; rotas
  protegidas por `Authorization: Bearer`/`x-aoryu-token`.
- **Sessões**: ids validados contra path traversal (`../`, `/`, `\`
  rejeitados); escrita atômica (tmp + rename).
- **Telemetria/erros sanitizados** antes de persistir ou exibir.

## Limites honestos (não prometer o que não há)

- No Windows, segredos usam DPAPI CurrentUser (`dpapi-file`): protegem contra
  leitura por outras contas/processos sem acesso ao perfil, mas **não**
  contra código rodando já como o usuário (mesma limitação de qualquer
  cofre local). Ver `accounts-and-credentials.md`.
- O bloqueio de comandos é por lista de padrões conhecidos — não é sandbox
  de SO. Rode o agente apenas em workspaces que você aceita modificar.
- O daemon não tem TLS: proteja pela rede/token locais.
- Backups `.aoryu-bak` são por arquivo (um nível); não substituem git.
