# Agentes e loop autônomo (§15–§17)

## Perfis (10 builtin)

| Agente | Papel | Ferramentas |
|---|---|---|
| `master-orchestrator` | Coordenação/delegação | plan, delegate |
| `architect` | Arquitetura (planejamento) | leitura/busca |
| `developer` | Implementação | leitura + write/patch/run_command |
| `code-reviewer` | Revisão sem modificar | leitura + git |
| `debugger` | Diagnóstico/correção | leitura + run_command/logs |
| `researcher` | Pesquisa | leitura + http_get |
| `tester` | Testes | leitura/write/run_command |
| `optimizer` | Desempenho | leitura/run_command |
| `documentation` | Documentação | leitura/write_file |
| `security` | Auditoria | leitura/busca |

Cada perfil (`aoryu_agent::agents::AgentProfile`) tem `provider_id`,
`model_id`, `account_id`, `allowed_tools`, `approval_required` e
`max_steps` configuráveis — nada fica fixo no núcleo além do prompt e das
permissões padrão. Configure por agente:

```powershell
aoryu agent config developer openrouter/<modelo>   # persiste override TOML
aoryu agent create --id meu-agente --name "Meu Agente" --prompt "..."
```

## Loop autônomo com ferramentas

```powershell
aoryu agent run developer "Adicione validação ao parser" --tools --mode build
aoryu agent run code-reviewer "Revise as mudanças" --mode review
aoryu agent run master-orchestrator "..." --session minha-sessao --yes
```

- O loop (`aoryu_agent::loop::run_agent_loop`) chama o executor (API Gateway),
  normaliza tool calls dos três protocolos (OpenAI, Anthropic `tool_use`,
  Gemini `functionCall`) e executa via Tool Engine até resposta final ou
  `max_steps`. Sem `--tools`/`--mode`, roda um único turno (legado).
- **Modos** (§16.1): `plan` (leitura), `review` (leitura local), `debug`
  (perfil completo) e `build` (perfil completo). Plan/Review bloqueiam
  ferramentas destrutivas mesmo se o perfil as permitir.
- Ações destrutivas pedem aprovação interativa `[s/N]`, salvo `--yes`
  (consentimento explícito). `--workspace <dir>` muda a raiz do sandbox.
- `--session <nome>` retoma/salva o histórico da sessão (ver `sessions`).

## Multi-agente (`run-plan`)

```powershell
aoryu agent run-plan "Implemente suporte a embeddings" --mode build
```

Valida o plano (`Orchestrator::validate_plan`: agentes, dependências e
conflitos de arquivos entre subtarefas independentes), ordena por
dependências e executa **sequencialmente** (explore → implement →
review/test → docs), injetando os resultados anteriores como contexto.
Paralelismo e Git worktree por subtarefa seguem no roadmap (Fase 9).
