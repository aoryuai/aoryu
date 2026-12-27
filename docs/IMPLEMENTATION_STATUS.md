## 2026-12-27 - WebSocket eventos em tempo real (agentes/tasks)

- `crates/aoryu-daemon/src/lib.rs`: `events_tx` broadcast no `DaemonState`.
- `crates/aoryu-daemon/src/web_ui.rs`: `GET /ws` e `GET /api/ws` (WebSocket) + `emit_agent_event()`; worker daemon de task autônoma emite `task.started`, `agent.event` (on_event do loop), `task.finished/failed` com `task_id/agent_id/model/session_id/message/state`.
- `crates/aoryu-daemon/Cargo.toml`: axum feature `ws`.
- Validação: `cargo check -p aoryu-daemon` OK.

## 2026-12-27 - Autonomous Execution Engine (fase inicial, + guard loop + self-healing + matriz 14 testes + E2E restart + TUI/daemon)
- `crates/aoryu-agent/src/loop.rs`: guard anti-parada prematura (quando modelo responde sem tool calls mas só plano/descrição/vazio em modo build/debug, injeta continuação e segue).

- `crates/aoryu-agent/src/autonomous/*`: novo subsistema (task state machine, task_store JSON atômico, completion gate, orchestrator com continuação/retry/resume básico).
- `crates/aoryu-agent/src/loop.rs`: corrigido bloco corrompido (dynamic_context/req) que quebrava compilação; loop permanece base de execução.
- CLI: `aoryu task create|list|show|pause|cancel|verify|resume` (persistência em `~/.config/aoryu/autonomous-tasks/`).
- Verificação: `cargo check -p aoryu-agent -p aoryu-cli` OK; `cargo test -p aoryu-agent autonomous --lib` => 5 passed.
- Limitações: integração TUI/dashboard/daemon events e execução autônoma completa no `task resume` CLI ainda parcial; recovery/verification avançados (build/test runner automático por critério) e scheduler multi-agent ainda não completos.

## 2026-12-27 - engine-rs: stepwise decode + round-robin token batching (básico)
- crates/aoryu-runtime: InferenceSession (prefill + step() decode por token) adicionado.
- crates/aoryu-serve: worker faz round-robin de tokens entre sessões ativas (interleaving/token batching básico entre requests), mantendo API OpenAI.
- Validação: cargo check -p aoryu-serve OK.
- Limitações: não é batched matmul/GPU; cada sessão ainda tem seu KV/forward separado; sem paged KV real no forward; sem cancel/preemption avançada.

## 2026-12-27 - engine-rs: estabilização após scaffolds (compila)
- Removido bloco quebrado de generate_batch parcialmente inserido (não compilava; não era token-batching real).
- Mantidos scaffolds compiláveis: paged_kv (tipos/allocator/scheduler) e oryu-cuda (API/feature).
- Runtime/serve/cli voltaram a compilar.
- Validação: cargo check -p aoryu-cuda -p aoryu-runtime -p aoryu-serve -p aoryu-cli OK.
- Estado honesto: Qwen35 parity real, CUDA kernels reais, paged KV em forward, token-level batching real, MoE/Mamba/vision e cobertura ampla **ainda não entregues**.

## 2026-12-27 - engine-rs: serve worker queue (base p/ batching)
- crates/aoryu-serve: requests entram em fila (mpsc) e worker dedicado roda inferência sequencialmente (base para batching contínuo/token batching futuro); API OpenAI mantida.
- Corrigido uso do chat_template no handler.
- Validação: cargo check -p aoryu-serve OK.
- Limitações: sem batching real de tokens entre requisições; sem paged KV em uso; sem cancelamento.

## 2026-12-27 - engine-rs: scaffolds (paged KV / CUDA / batching) — sem paridade real
- crates/aoryu-runtime/src/paged_kv.rs: estruturas BlockAllocator, PagedKv, SeqState, BatchScheduler (scaffold; não integrado ao forward).
- Runtime mantém cache linear funcional; integração paged KV foi deixada como fallback seguro para não quebrar inferência.
- Novo crate crates/aoryu-cuda: scaffold de backend CUDA (feature cuda, sem kernels/FFI reais).
- Validação: cargo check -p aoryu-cuda -p aoryu-runtime -p aoryu-serve -p aoryu-cli OK.
- Limitações explícitas (não implementado): kernels CUDA reais, batching/token scheduler integrado, KV paginado em uso real, MoE routing, Mamba/SSM-DeltaNet Qwen35/Kimi, vision/mmproj, cobertura ampla de arquiteturas.

## 2026-12-27 - Skills/plugins compat OpenCode + Claude Code (TUI/CLI/core)

- `crates/aoryu-core/src/skills.rs`: loader compatível com formatos AORYU (`<nome>.md`), OpenCode/Claude (`<nome>/SKILL.md` com frontmatter name/description) e comandos `.md`; descoberta em `.aoryu/.opencode/.claude/skills|commands`, `skills/` do projeto e globais `~/.config/aoryu`, `~/.config/opencode`, `~/.claude`, `~/.agents/skills`; `install_from_path()` para instalar skill local (arquivo/dir).
- `crates/aoryu-core/src/plugins.rs`: `discover_external_plugins()` lista plugins Claude (`.claude-plugin/plugin.json`) e OpenCode (`.opencode/plugins`, `opencode.json` plugin entries) além dos manifestos TOML AORYU.
- `crates/aoryu-cli/src/main.rs`: `/skills` e `/skill` no REPL usam o core (lista origem/kind/path, carrega compat, `install <caminho|dir>`).
- `crates/aoryu-tui/src/commands.rs` + `crates/aoryu-tui/src/lib.rs`: comando `/plugins` na TUI; lista manifestos + plugins descobertos.
- `crates/aoryu-core/src/aoryo_context.rs`: contexto atualizado com formatos/locais de skills e plugins.
- Validação: `cargo check -p aoryu-core -p aoryu-tui` OK.
- Limitações: plugins OpenCode JS/TS e plugins Claude são descobertos/listados (compat de formato), não executados dentro do runtime Rust; instalação remota git/npm não automatizada (instalação local por caminho/dir suportada).

## 2026-12-27 - engine-rs: parser tool_call XML/JSON -> OpenAI tool_calls
- crates/aoryu-serve: parse de <tool_call>{...}</tool_call> no texto do modelo para message.tool_calls + inish_reason=tool_calls (resposta não-stream).
- Validação: cargo check -p aoryu-serve OK.
- Limitações: sem streaming de tool_calls; sem parser para formatos nativos Mistral/Qwen/Kimi variados.

## 2026-12-27 - engine-rs: schema OpenAI tools/tool_calls (serve)
- crates/aoryu-serve: request/response aceita 	ools, 	ool_choice, 	ool_calls, 	ool_call_id, 
ame; content aceita string/array; mensagens tool/tool_calls são injetadas no prompt textual; stream mantém delta compatível.
- Validação: cargo check -p aoryu-serve -p aoryu-cli OK.
- Limitações: sem parser real de <tool_call> gerado pelo modelo para 	ool_calls estruturado na resposta; sem Jinja real; sem execução de tools.

## 2026-12-27 - engine-rs: rope scaling + HF config rope
- crates/aoryu-runtime: ModelConfig.rope_scale adicionado; RoPE aplica escala linear (pos/rope_scale); GGUF lê 
ope.scaling.factor; HF config.json lê 
ope_scaling.factor e 
ope_theta.
- Validação: cargo check -p aoryu-runtime -p aoryu-cli OK.
- Limitações: rope scaling linear apenas (sem yarn/ntk completo), sem sliding window, sem mapeamento MoE/MLA/Kimi/GPT-OSS.

## 2026-12-27 - engine-rs: loader HF/safetensors (mínimo) para inferência
- crates/aoryu-runtime: LlamaModel::load detecta diretório/.safetensors e tenta load_hf(...).
- load_hf: lê config.json (llama/mistral-like), 	okenizer.json (vocab/merges/added_tokens), .safetensors (single/sharded index), mapeia pesos HF (model.layers.*, q/k/v/o, gate/up/down, norm) para o runtime existente.
- safetensors parser usado na carga real (F32/F16/BF16).
- Validação: cargo check -p aoryu-runtime -p aoryu-cli OK.
- Limitações: sem mapeamento para MoE/MLA/SSM/GPT-OSS/Kimi; sem safetensors quantizados; tokenizer.json parcial (sem SentencePiece/Unigram completo); chat template ainda heurístico.

## 2026-12-27 - engine-rs: chat template heurístico + safetensors reader/check
- crates/aoryu-runtime: ormat_chat(...) seleciona ChatML ou Mistral [INST] por heurística do 	okenizer.chat_template (GGUF); modelo expõe chat_template().
- crates/aoryu-gguf: novo safetensors.rs (SafetensorsFile mmap + header JSON + tensor lookup/bytes) exportado na lib.
- crates/aoryu-cli: comando safetensors-check <path> [--tensors].
- Servidor usa ormat_chat com template do modelo.
- Validação: cargo check -p aoryu-serve -p aoryu-cli OK.
- Limitações: sem loader de pesos safetensors para inferência (só inspeção), sem Jinja real, sem mapeamento HF config/tokenizer para rodar modelos GPT/Ministral/Kimi de ponta a ponta.

## 2026-12-27 - engine-rs: aoryu-serve (OpenAI compat + SSE) + CLI serve
- Novo crate engine-rs/crates/aoryu-serve: API OpenAI-compat mínima (/health, /v1/health, /v1/models, /v1/chat/completions) com SSE (stream=true) e resposta não-stream; usa generate_stream do runtime.
- crates/aoryu-runtime: helper ormat_chatml(...), ChatMessage, getters rch/n_ctx/bos/eos no modelo.
- crates/aoryu-cli: comando serve --path <model.gguf> --addr 127.0.0.1:8080 --ctx N; wiring tokio+runtime.
- engine-rs/Cargo.toml: workspace inclui oryu-serve e deps axum/tokio/futures/uuid.
- Validação: cargo check -p aoryu-serve -p aoryu-cli em engine-rs/ OK (warnings pré-existentes/unused).
- Limitações: serving single-model/single-request-blocking (CPU), sem auth, sem tool_calls, sem chat template GGUF/Jinja real, sem safetensors/split GGUF, sem batching/paged KV.

## 2026-12-27 - engine-rs: gap map C++->Rust + 1o slice runtime/serve prep
- Mapeado engine/ (C++) vs engine-rs/ (Rust): C++ tem Nemochonk/Inkling2/Hy4Flash/Qwen35 com GGUF/safetensors, tokenizers, chat/tool parsing, OpenAI HTTP+SSE (nemochonk), batching/slots, KV modes, quant, CUDA/HIP/SYCL/Metal; engine-rs tinha só GGUF v3 + runtime CPU referência (llama/qwen2/gemma básico) sem serve/streaming/safetensors/templates.
- Criado engine-rs/PORTING_PLAN.md com gaps/prioridades e slice inicial.
- Criados agentes de trabalho em .opencode/agents/: engine-rs-architect.md, engine-rs-runtime.md, engine-rs-serve.md.
- Runtime (crates/aoryu-runtime/src/lib.rs): GenParams ganhou min_p, 
epeat_penalty, 
epeat_last_n, stop_token_ids; sampling com repeat penalty + min_p; novo generate_stream(...) com callback por token; generate(...) delega para stream.
- CLI (crates/aoryu-cli/src/main.rs): flags --min-p e --repeat-penalty no 
un; wiring para GenParams.
- Validação: cargo check -p aoryu-runtime -p aoryu-cli em engine-rs/ OK (warnings pré-existentes/unused).
- Limitações: sem servidor HTTP/SSE ainda, sem safetensors, sem chat template GGUF/Jinja completo, sem batching/paged KV/MoE/SSM/vision; parity de arquiteturas modernas (Mistral/Ministral/Kimi/Qwen3.5-MoE) pendente.

## 2026-12-26 - TUI: framework tools + agente Jarves
- Adicionados 19 novos slash commands de frameworks/infraestrutura: /react, /django, /flask, /express, /angular, /vue, /spring, /rails, /laravel, /dotnet, /go, /flutter, /kubernetes, /terraform, /ansible, /redis, /postgres, /mysql, /mongodb.
- Criado agente Jarves com system prompt abrangente cobrindo programacao, SO, web, cyberseguranca, pen test, agentes de IA, engenharia de software.
- Atualizado aoryo_context.rs com informacao sobre framework tools.
- Validacao: `cargo build -p aoryu-tui` OK; `cargo build -p aoryu-cli` OK.

## 2026-12-26 - TUI: barra de status inferior + breadcrumbs
- Barra de status inferior (1 linha) com modo, modelo, sessão atual (id curto ou `nova`), diretório, contexto, sidebar e atalhos.
- Breadcrumbs no cabeçalho: `AORYU > <painel>` seguido das abas navegáveis.
- Validação: `cargo check -p aoryu-tui` OK; `cargo test -p aoryu-tui --lib` → 22 passam.

## 2026-12-26 - TUI: sessões persistentes (salvar/listar/carregar)
- `/save [titulo]` grava a conversa atual em `data_dir/sessions` via `aoryu_core::session`.
- `/sessions` lista sessões salvas; `/session <id|titulo>` carrega; `/session new` limpa.
- `/new` e `/reset` desvinculam a sessão atual.
- Validação: `cargo check -p aoryu-tui` OK; `cargo test -p aoryu-tui --lib` → 21 passam, 1 falha preexistente (F8 default mouse capture).

## 2026-12-26 - TUI: Markdown + syntax highlighting no chat
- Render de Markdown no chat e syntax highlighting básico em blocos de código.
- Validação: `cargo check -p aoryu-tui` OK.

## 2026-12-26 - TUI: troca de modelo na sessão e export JSON + Command Palette fuzzy
- `/model <id>` e `/use <provider/model>` trocam o modelo no worker; `/export [caminho.json]` exporta Markdown ou JSON; Command Palette com busca fuzzy.
- Validação: `cargo check -p aoryu-tui -p aoryu-cli` OK.

## 2026-12-26 - TUI Fase 2 (parcial, chat)
- Render do chat com cabeçalho de role + separador e suporte básico a code fences.
- Atalho `Ctrl+Y` copia última resposta do agente.
- Validação: `cargo check -p aoryu-tui` OK.



## 2026-12-26 - Engine: bootstrap da reescrita Rust (engine-rs/)
- Criada pasta separada engine-rs/ (workspace Rust) com plano de reescrita incremental do engine/ C++.
- Entregues: engine-rs/REWRITE_PLAN.md (inventário, fases, mapeamento C++->Rust, estratégia de kernels/FFI, critérios de paridade), engine-rs/README.md, crates oryu-types, oryu-gguf (leitor GGUF v3: mmap, metadata KV, tensor dir, bounds), oryu-runtime (stub de sessão/load), oryu-cli (oryu-engine-rs gguf-check|info).
- Validação: cargo test -p aoryu-gguf OK (3 testes passam: parse mínimo, magic inválida, geometria Q2_0).
- Limitações: bootstrap/fase 0 apenas; não reescreve kernels/serving/scheduler/backends CUDA-HIP-SYCL-Metal. Motor C++ (engine/) segue como runtime de produção; paridade deve ser comprovada por fatias.

## 2026-12-26 - TUI: atalhos de tarefa e comandos detalhados
- Adicionados atalhos de teclado: `Esc` cancela task ativa (ou limpa input se ocioso), `Ctrl+L` limpa input e foca Chat, `Ctrl+R` busca reversa no histórico, `Ctrl+Z` desfaz última alteração de arquivo (git checkout), `Ctrl+Shift+T` reabre última task cancelada, `Ctrl+Shift+Z` desfaz última alteração de arquivo.
- Adicionados comandos: `/tasks` (task ativa + fila com detalhes), `/workflow undo` (restaura workflows deletados via backup).
- Status bar agora mostra nomes das ferramentas usadas na task ativa.
- Novo campo de estado: `last_cancelled_prompt`, `last_changed_file`, `history_search*`.
- Atualizado `aoryo_context.rs` com seção de atalhos TUI.
- Validação: `cargo check -p aoryu-tui` OK, `cargo test -p aoryu-tui --lib` → 22 passed; 0 failed.
- Limitações: busca reversa (Ctrl+R) exibe apenas via mensagens do sistema; undo de arquivo depende de git disponível no PATH.

## 2026-12-26 - Runtime: fixed context size exceeded error
- Aumento do contexto do llama-server de 8192 para 32768 tokens em `auto_start_runtime`.
- Verificação de contexto insuficiente em processos registrados: se args contêm `-c N` com N < 32768, o processo é reiniciado automaticamente com novo tamanho.
- Default de compactação alterado de 200_000 para 131_072 chars (32768 × 4) para alinhar ao novo contexto padrão.
- Ajuste no cálculo de `max_context_chars` para usar 131_072 em vez de 200_000 quando catálogo não tem entrada (modelos locais).
- Validação: `cargo check -p aoryu-cli` OK, `cargo test -p aoryu-tui --lib` → 22 passed; 0 failed.
- O erro "request exceeds available context size" agora é evitado automaticamente ao reiniciar o servidor com contexto adequado.

## 2026-12-26 - Runtime: fixed strata context size on port 8080
- O servidor Strata (aoryu) na porta 8080 estava rodando com --ctx 8192, causando o erro "request exceeds context size" no REPL.
- Processos stale (llama-8080 com -c 8192 e strata-8080 com --ctx 8192) foram removidos do registry.
- Novo servidor llama-server iniciado com -c 32768 na porta 8080.
- auto_start_runtime agora verifica e reinicia servidores com contexto insuficiente (< 32768).
- run_one_agent (usado pelo REPL) também verifica e reinicia o runtime com contexto suficiente.
- Validação: `aoryu chat "oi"` → sem erro de contexto (entrada=6020 tokens).

## 2026-12-26 - TUI: fixed context size error on task submission
- Porta 8081 (aoryu-vision) reiniciada com contexto 32768 (estava em 4096).
- auto_start_runtime tornado pub e importado em tui_runner.rs.
- run_task_inner agora verifica e inicia/reinicia o runtime local com contexto suficiente antes de enviar requisicao.
- Funcoes auxiliares (parse_port_from_base_url, parse_host_from_base_url, endpoint_healthy) tornado pub para uso no TUI.
- Validação: `cargo build -p aoryu-cli` OK.
- Corrigido `dequant_q4_0_raw_block_nonzero_scales` em `crates/aoryu-gguf/src/lib.rs` (antes panicava com `index out of bounds: the len is 2 but the index is 2` em `unpack_4bit` ao ler `quants[chunk]`).
- Implementação revisada: bloco de 18 bytes = 2 quants de 2 bytes + 16 escalas de 1 byte; dequantização direta elemento por elemento para o tamanho real do bloco, não assumindo implicitamente 32 elementos.
- Cleanup: remoção de duplicações de corpos de dequant, remoção de `mod dequant_tests` não fechado, conversão de CRLF para LF no arquivo.
- Validação: `cargo test -p aoryu-gguf` → 7 passam; `cargo run -p aoryu-cli -- gguf-check aoryu-train/exports/aoryu-qwen-0_5b-v0.1-f16.gguf` OK; `cargo run -p aoryu-cli -- info aoryu-train/exports/aoryu-qwen-0_5b-v0.1-f16.gguf` OK.
- Limitações: não há ainda kernels de inferência em Rust; gemma4 (alvo final) depende de um GGUF/variant local para prosseguir com mapping de arquitetura/tensor.

## 2026-12-27 - engine-rs: aoryu-gguf dequant Q4_0 raw tests now pass

- Corrigido  em  (antes panicava com  em  ao ler ).
- Implementação revisada: bloco de 18 bytes = 2 quants de 2 bytes + 16 escalas de 1 byte; dequantização direta elemento por elemento para o tamanho real do bloco, não assumindo implicitamente 32 elementos.
- Cleanup: remoção de duplicações de corpos de dequant, remoção de  não fechado, conversão de CRLF para LF no arquivo.
- Validação:  → 7 passam;  OK;  OK.
- Limitações: não há ainda kernels de inferência em Rust; gemma4 (alvo final) depende de um GGUF/variant local para prosseguir com mapping de arquitetura/tensor.


## 2026-12-27 - engine-rs: pipeline CPU end-to-end (Fase 2 bootstrap, mínimo)
- engine-rs agora compila e executa um pipeline mínimo de inferência CPU para GGUF llama/qwen2 (família Qwen2/Qwen2.5): load GGUF + tokenizer BPE básico (vocab/merges do GGUF) + dequant F32/F16/Q8_0/Q4_0/Q4_K/Q6_K + forward transformer (RMSNorm, RoPE NeoX, GQA, SwiGLU, bias q/k/v) + KV cache + sampling (greedy/temp/top-k/top-p) + geração.
- CLI: novo comando oryu-engine-rs run <model.gguf> -p "..." -n N --temp --top-k --top-p --seed --ctx.
- Validação real: cargo run -p aoryu-cli -- run ..\aoryu-train\exports\qwen2.5-0.5b-q4_k_m.gguf -p "Hello" -n 8 --temp 0 --ctx 256 carregou o modelo (qwen2, 24 camadas, 896 embd, 14/2 heads, vocab 151936) e gerou 8 tokens em CPU (pipeline executou de ponta a ponta).
- Limitações (não é "qualquer modelo"/produção): saída ainda incoerente (bugs de corretude a validar: layout/orientação de matmul GGUF, RoPE/params por arquitetura, tokenizer BPE completo/byte-level, dequant Q4_K/Q6_K contra referência, stop/EOS/chat template). Suporta apenas família llama/qwen2 compatível; sem CUDA/HIP/SYCL/Metal, sem batching, sem serving /v1, sem speculative/MTP. Motor C++ (engine/) segue como runtime de produção.
- Próximos passos: golden parity (logits/token) contra llama.cpp/engine C++ no mesmo modelo, corrigir tokenizer BPE, validar matmul/dequant, adicionar chat template, depois backend FFI CUDA (Fase 3).

## 2026-12-27 - engine-rs: tokenizer BPE + chatml + mais modelos validados
- Tokenizer: BPE com merges (GPT-2/Qwen) e decode UTF-8 corrigido (acentos/bytes). Melhora prompts e saída.
- CLI: 
un ganhou --chatml, --system, -i/--interactive e 	okenize.
- Testes adicionais (rodaram): qwen2.5-0.5b-q6_k (OK, "Brasília"), aoryu-text-1b-q4_k_m (OK, executou), aoryu-qwen-1_5b-v0.1-f16 (OK, chatml "capital of France" -> "Paris").
- Ainda faltando para "qualquer modelo": outras arquiteturas (qwen3/gemma/etc), chat template automático por modelo, paridade de logits, backend GPU/serving.

## 2026-12-27 - engine-rs: load+forward qwen35 (híbrido SSM/DeltaNet) mínimo
- engine-rs agora carrega qwen35 (híbrido SSM/DeltaNet + blocos attention full) e executa forward sem panic.
- Modelo testado: C:\Users\Admin\.config\aoryu\models\Qwen3.5-9B-abliterated-Q4_K_M.gguf (arch qwen35, 32 camadas, 4096 embd, 16/4 heads, vocab 248320).
- Resultado: 
un ... -p "Hello" -n 1 --temp 0 --ctx 64 => carregou 32/32 camadas, model loaded. generating..., gerou 1 token (saída não coerente ainda).
- Implementado: loader híbrido (attn_qkv/attn_gate/ssm_* + attn_q/k/v/o), Q5_K dequant, Tensor raw+mmap-friendly, rms_norm tolerante por chunk, forward SSM/DeltaNet mínimo (conv1d+delta rule+gated norm) e atenção full com dims por peso.
- Limitações: forward qwen35 é aproximado (não validado contra referência C++); saída incoerente; lento em CPU; sem CUDA/DLSS (DLSS não se aplica a LLM); sem KV/estado SSM otimizado.

## 2026-12-27 - engine-rs: serve+cuda stub
- oryu-serve já existe: /health, /v1/models, /v1/chat/completions (SSE/stream).
- Adicionado crate engine-rs/crates/aoryu-backend-cuda (stub CUDA 13, is_available=false).
- Pendente real: kernels CUDA, batching/paged KV, paridade qwen35, MoE/Mamba/vision.

## 2026-12-27 - engine-rs: GGUF MoE metadata + compile repair

- engine-rs/crates/aoryu-runtime/src/lib.rs
  - Reparo de compilação: inicializadores ModelConfig/Layer/LlamaModel alinhados com campos Gemma4 existentes no arquivo (defaults seguros).
  - GGUF load: lê expert_count e expert_used_count para ModelConfig.n_experts/n_experts_used (base de metadados MoE; sem forward MoE ainda).
- Validação:
  - cd engine-rs; cargo check -p aoryu-runtime -p aoryu-serve -p aoryu-cli OK (warnings).
- Limitações:
  - Sem forward MoE/Mixtral/Qwen-MoE real; sem Qwen35 SSM/DeltaNet; sem CUDA kernels reais; sem paged-KV integrado no forward; sem batching de kernel real; cobertura de famílias ainda parcial.

## 2026-12-27 (gemma4 parity pass)
- engine-rs: added Gemma4 GGUF support path (loader+forward) for gemma4 arch.
- Config/loader: reads ttention.sliding_window_pattern, ttention.shared_kv_layers, 
ope.freq_base_swa, ttention.key_length_swa, embedding_length_per_layer_input, inal_logit_softcapping; loads per-layer tensors (per_layer_token_embd, per_layer_model_proj, per_layer_proj_norm, inp_gate/proj/post_norm, post_attention_norm/post_ffw_norm, layer_output_scale, 
ope_freqs) and computes KV sharing/SWA flags.
- Forward: Gemma4 branch with PLE projection+injection, per-layer head_dim (SWA/full), SWA sliding window, shared KV source, normal RoPE (base SWA/full) + optional rope_freqs path, V RMSNorm, post-attn/post-ffn norms, layer output scale, attention scale 1.0, final logit softcap.
- Validation: cargo check -p aoryu-runtime --offline ok; cargo build -p aoryu-cli --release --offline ok. Model load confirmed on C:\Users\Admin\.config\aoryu\models\gemma-4-E4B-it-Q4_K_M.gguf (42/42 layers). Coherence not fully validated (CPU very slow, generation test timeout).
- Limits: rope_freqs semantics need reference-confirmation; PLE/V-norm exactness needs llama.cpp parity check; E4B MoE path unused; qwen35 full parity still pending.

## 2026-12-27 - engine-rs: reparo lib.rs + MoE slice compilável

- ngine-rs/crates/aoryu-runtime/src/lib.rs
  - Reconstruído trecho quebrado (forward + APIs faltantes) para estado compilável.
  - Mantido/firmado: GGUF lê xpert_count/xpert_used_count; load tenta fn_gate_inp/ffn_gate_exps/ffn_up_exps/ffn_down_exps.
  - Forward: caminho MoE merged-expert (router top-k + pesos experts) quando tensors MoE existem; fallback denso preservado.
  - InferenceSession restaurado para oryu-serve.
- Validação:
  - cd engine-rs; cargo check -p aoryu-runtime -p aoryu-serve -p aoryu-cli OK.
- Limitações:
  - MoE ainda básico (layout merged GGUF assumido); sem Mixtral/Qwen-MoE/DeepSeek validados em modelo real; sem Qwen35 SSM/DeltaNet; sem paged KV real no forward; sem batching kernel real; sem CUDA real.

## 2026-12-27 - engine-rs: correção compile + base MoE Mixtral-style

- ngine-rs/crates/aoryu-runtime/src/lib.rs
  - Inferência de 
_experts via tensor lk.0.ffn_gate_inp.weight quando metadata GGUF não traz xpert_count.
  - Default 
_experts_used=2 quando MoE detectado e campo ausente.
  - Loader GGUF tenta tensors MoE merged: fn_gate_inp/ffn_gate_exps/ffn_up_exps/ffn_down_exps.
  - Forward: caminho MoE (router top-k + matvec por expert) quando presentes; denso intacto.
- Validação:
  - cd engine-rs; cargo check -p aoryu-runtime -p aoryu-serve -p aoryu-cli OK.
- Limitações:
  - Não validado em Mixtral/Qwen-MoE real; layouts alternativos de experts não cobertos; sem Qwen35/DeltaNet/SSM; sem paged KV no forward; sem CUDA real; sem batching kernel real.
