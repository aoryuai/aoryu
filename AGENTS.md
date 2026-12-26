# AGENTS.md — Regras para IAs no projeto AORYU

## Regra obrigatória (sempre)

Toda IA/agente que construir, implementar, corrigir ou alterar qualquer funcionalidade no AORYU **deve** atualizar o contexto e a documentação no mesmo trabalho:

1. **Documentação**: atualizar `docs/IMPLEMENTATION_STATUS.md` (o que mudou, arquivos, validação, limitações) e, quando aplicável, `docs/IMPLEMENTATION_PLAN_OPENCODE_PARITY.md`, `README.md` e docs específicos (`docs/*.md`).
2. **Contexto interno**: atualizar `crates/aoryu-core/src/aoryo_context.rs` (`default_context()`) e/ou o contexto dinâmico em `crates/aoryu-agent/src/loop.rs` quando houver novos comandos, endpoints, ferramentas, fluxos ou comportamentos.
3. **Skills/REPL help**: atualizar help/comandos no CLI/REPL (`crates/aoryu-cli/src/main.rs`) e listagens de tools quando houver novas capacidades.
4. **Memória do projeto**: registrar decisão importante no `MEMORY.md` global quando o usuário pedir para lembrar.

Objetivo: o AORYU deve sempre "se conhecer" — qualquer nova capacidade precisa ficar refletida em contexto + docs para as próximas sessões/IAs não perderem estado.
