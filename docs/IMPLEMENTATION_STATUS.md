## 2026-12-30 (seguinte) - engine-rs: bench lento/repetindo + tokenizer UTF-8 corrigidos

Diagnostico do relato do usuario (`bench -p "qual o atual presidente do país?" --pp 8 --tg 64 --temp 1`: repeticao infinita, `tg_tok_s=3.11`, preview `pa???`). Tres causas separadas, todas provadas por isolamento de variavel:
1. **Lentidao = contencao de VRAM/GPU**, nao regressao do decode: o `serve --ctx 32768` (6,8GB) e um `opencode run` em background estavam vivos enquanto o bench carregava a 2a copia do modelo na RTX 3060 12GB. Parando os dois, o mesmo comando foi a ~8-10 tok/s.
2. **Repeticao = desenho do modo raw do bench** (`cmd_bench` repete o prompt `pp` vezes no prefill, sem chat template, `stop=[]`, `repeat_penalty=1.0`): o modelo continua o padrao repetido. Nao e bug de chat — `run --chatml --temp 0` com o mesmo prompt responde sem loop.
3. **Mojibake (`pa...`) = dois bugs de tokenizer** em `aoryu-runtime/src/lib.rs`: (a) `encode` so mapeava espaco/newline para o alfabeto byte-level GPT-2, entao `í` real casava com o token do byte `0xED` (errado) e sumia; (b) `decode` por token com `from_utf8_lossy` por peca partia caracteres multibyte entre tokens.

Correcoes:
- `aoryu-runtime`: `gpt2_byte_char` (bytes UTF-8 -> alfabeto byte-level) aplicado no `encode` (lookup raw apenas para ASCII), fallback `<0xXX>` via `unicode_to_bytes`; `Tokenizer::decode_bytes` + `Utf8StreamDecoder` incremental ligados em `generate_stream` e em `InferenceSession::step` (caminho do serve), com flush do resto em EOS/max_tokens. Testes: 3 novos (roundtrip `país`, bytes `<0xC3><0xAD>`, decoder incremental) — `cargo test -p aoryu-runtime --lib` 16 passed; `aoryu-serve` 9 passed.
- `aoryu-cli` (`main.rs`): `bench --chatml [--system ...]` opt-in — prompt unico ChatML, `stop=<|im_end|>`, `repeat_penalty=1.1`. Modo raw padrao inalterado (medicoes de perf da sessao paralela nao mudam).
- Release reconstruido (`cargo build --release -p aoryu-cli`).

Medicoes isoladas (RTX 3060, ctx 2048, ngl 999, sem serve rodando): comando original do usuario -> `tg_tok_s≈10.3`, `text_preview` com `país?` correto (conferido por codepoints no JSON em arquivo), `prompt_tokens` 82→64 com o encode correto. `bench --chatml --temp 0` -> `tg_tok_s≈10.0`, 43 tokens, para em `<|im_end|>`, sem repeticao.

Operacao/limitacoes:
- **Nunca rodar bench com o serve de pe**: 1 copia do modelo ocupa ~6GB dos 12GB; duas copias disputam VRAM/GPU e o bench cai para ~3 tok/s. Parar o serve antes de medir.
- Serve reiniciado ao final com `--ctx 32768` (PID 19988, porta 9000) e revalidado: curl stream `tool_calls` estruturado OK apos a mudanca de sessao.
- Decode isolado ~10 tok/s fica abaixo dos 13,7/15,5 tok/s registrados antes em outras condicoes; havia sessao paralela de perf editando `aoryu-runtime`/reconstruindo o binario durante os testes ao vivo (derrubou o servidor varias vezes). Re-testar a meta de 30 tok/s quando essa sessao estabilizar.
- E2E `opencode run` com ferramenta real ficou inconclusivo: o processo em background foi encerrado sem saida apos ~15min de prefill sob contencao; o formato SSE/`tool_calls` esta validado via curl. Retestar o E2E sem bench/paralelo rodando.
- O erro `cd engine-rs` do relato e inofensivo: o terminal ja estava em `engine-rs/`; o `;` apenas encadeou o bench mesmo assim.

## 2026-12-30 - engine-rs: tool_calls estruturado OpenAI-compatible (stream + nao-stream)

- Arquivo: `engine-rs/crates/aoryu-serve/src/lib.rs` (unico arquivo de codigo alterado nesta entrega).
- Parser multi-formato (`split_tool_calls`/`parse_tool_call_body`): aceita JSON `{"name":...,"arguments":...}`, formato observado do modelo `nome, {json}`, `nome{json}` e nativo Qwen `<function=nome><parameter=k>valor</parameter></function>` (com conversao de tipo pelo schema da ferramenta). Nome fora da lista `tools` do request e descartado; bloco `<tool_call>` sem fechamento no fim da geracao tambem e parseado.
- Streaming: `ToolStreamAccumulator` segura tudo a partir de `<tool_call>` (inclusive marcador partido entre chunks) e no fim emite chunk `delta.tool_calls` com `index/id/type/function{name,arguments}` + chunk final `finish_reason="tool_calls"` + `data: [DONE]`. Antes, streaming mandava tudo como `content` com `finish_reason="stop"`.
- Prompt/historico uniformizados no mesmo formato `<tool_call>{"name":...,"arguments":{...}}</tool_call>`; historico de `tool` resolve o nome via `tool_call_id`. `tool_choice="none"` nao injeta ferramentas; `required`/funcao especifica viram instrucao obrigatoria. Fallback `max_completion_tokens` quando `max_tokens` ausente.
- Testes: 9 unitarios novos em `aoryu-serve` (`cargo test -p aoryu-serve` -> 9 passed). Validacao ao vivo com curl (temp 0): nao-stream retorna `tool_calls:[{function:{name:"get_weather",arguments:"{\"city\":\"Paris\"}"}}]` e `finish_reason="tool_calls"`; stream SSE retorna `delta.tool_calls` com `index:0`, sem vazar `<tool_call>` em `content`, termina em `[DONE]`; chat simples em stream sem tools segue OK (`content` + `finish_reason="stop"`).
- Release reconstruido: `cargo build --release -p aoryu-cli` em `engine-rs/` (`target/release/aoryu-engine-rs.exe`).
- OpenCode: provedor global **Aoryu** em `~/.config/opencode/opencode.json` (`http://127.0.0.1:9000/v1`, modelo `aoryu/Qwen3.5-9B-abliterated-Q4_K_M`, `limit.context=32768`, `headerTimeout=false` para o prefill lento do prompt do agente). Engine reiniciado com `--ctx 32768`.
- Limitacoes: (1) prefill do prompt completo do OpenCode a ~15-19 tok/s leva minutos ate o primeiro token — E2E `opencode run` com ferramenta real validado separadamente; (2) em temperature 0.7 o modelo pode truncar a chamada (observado 1x, bloco incompleto vira texto); (3) havia sessao paralela de bench editando `aoryu-runtime` e reconstruindo o mesmo binario/porta, o que derrubou o servidor algumas vezes durante os testes ao vivo.

## 2026-12-29 (tarde) - engine-rs CUDA: DLL compilada, bugs Q3_K/GDN corrigidos, Loyal coerente na GPU

- Causa raiz do lag inicial: `engine-rs/cuda/aoryu_cuda.dll` **nao existia** no workspace. Sem ela, `quant_available()=false` e todo matvec CUDA caia em fallback (dequant F32 + upload por chamada ou copias F32 gigantes). DLL compilada com nvcc 12.9 + VS2022 (`vcvars64`, sm_86 p/ RTX 3060) a partir de `engine-rs/cuda/aoryu_cuda.cu`; tambem copiada para `engine-rs/target/release/` e `target/release/` (fallback de busca do loader).
- Bug de compilacao corrigido em `aoryu_cuda.cu`: ponteiros `const` escritos em `gdn_conv_kernel` (`hist`, `hp`) -> quebrava o build da DLL.
- **Bug numerico Q3_K (causa do lixo na GPU)**: `gemv_q3k_kernel` e `dequant_elem<11>` resetavam o bitmask do hmask por metade (`1<<p`); o ggml/CPU acumula entre metades (`1,2,4,8,16,32,64,128`). Corrigido para `1 << (n*4+p)`. Regressao coberta por `matvec_q3k_probe` + `matvec_quant_gpu_bigshape` (CPU vs GPU, shapes reais 5120x64, tipos Q3_K/Q2_K/TQ1_0).
- Bug de corrida GDN: L2-norm da conv lia/escrevia `conv_out` global sem sincronizar threads/blocks. Movido para kernel separado `gdn_l2norm_kernel` (1 bloco/head) lancado apos a conv.
- GDN sem sync por token: estado (conv+ssm ~2MB/camada) agora residente na VRAM entre tokens (`KvCache.gdn_gpu_synced`; download so antes de fallback CPU), GPU tentada antes de qualquer mutacao CPU de `cache.conv`, buffers alpha/beta persistentes (sem cudaMalloc por chamada). Tempo GDN no bench: 4848ms -> ~1000-1200ms.
- CPU: GEMM de prefill com dequant reutilizado entre linhas (`gemm_rows_cpu`, paraleliza por linhas de saida) e prefetch sequencial das paginas mmap no load (page-in sai do primeiro prefill). Prefill CPU 38,1s -> 16,7s (4 tok). Dot fundido TQ/Q3 via `row_dot` testado e **revertido** (decode CPU 4,5x mais lento escalar).
- Instrumentacao: contadores/tempos por caminho sob `AORYU_PROFILE=1` (`[profile] mv_gpuq=... prism_gpu=... t_gdn_ms=...`) e gates de bisect `AORYU_NO_{MV,PRISM,GDN,FA,QGPU,F32GPU}_GPU`.
- Resultados finais (RTX 3060, `bench --pp 32 --tg 32 --device cuda --n-gpu-layers 999`): load 3,3s (850 tensores em VRAM), prefill **7,5 tok/s**, decode **3,7 tok/s**. Antes da DLL: prefill 71,7s/2tok e decode 0 (CPU 0,09 tok/s). Geracao GPU greedy ChatML identica a CPU: `The user just said "oi" which is likely a greeting in Portuguese`.
- Servidor: `aoryu-engine-rs serve D:\AI\Models\loyal-6gb.gguf --addr 127.0.0.1:9000 --ctx 4096 --device cuda --n-gpu-layers 999` validado via `/v1/chat/completions` (presets: chat temp0.7/top_p0.9/repeat1.1 e codigo temp0.2 coerentes; modelo gasta tokens no `<think>`).
- Limitacoes restantes: decode 3,7 tok/s ainda longe do teto teorico (~58 tok/s) por roundtrip host<->GPU por op (~400 chamadas Prism/token com copias e sincronizacao) e eficiencia dos kernels GEMV/GEMM tiled. Proximo passo estrutural: forward residente na GPU (ativacoes sem voltar ao host por op). Testes: `cargo test -p aoryu-runtime` 13 passed.

## 2026-12-29 - Motor perf (meta 30 tok/s, parcial)
- `engine-rs/crates/aoryu-cuda/src/dyn_cuda.rs`: `matvec_quant_into` (sem alloc/copy por matvec), cache de upload `x` (evita H2D repetido quando q/k/v/gate/up compartilham input), FA decode buffers reutilizados (remove malloc/free+memcpy overhead por camada/token).
- Bench Qwen3.5-9B-abliterated Q4_K_M, RTX 3060, CUDA ngl=999, ctx 2048: decode **13.67 tok/s** (era 11.3; Loyal 3.4), prefill ~18.7 tok/s.
- Gargalo restante: 85% em dispatch/cópia host↔GPU por matvec (249 matvecs/token). 30 tok/s exige forward GPU-residente/CUDA graph (refactor maior).

## 2026-12-29 - TUI lento: contexto compacto + timeout + auto-start

### Causa principal da lentidão no TUI
- `crates/aoryu-core/src/aoryo_context.rs` `default_context()` tinha ~27k chars (~7k tokens). Com modelo local, prefill disso sozinho levava minutos.
- Fix: contexto compacto (~1.3k chars) mantendo identidade/regras/paths essenciais. `aoryu.exe` recompilado.

### Timeout cliente
- `crates/aoryu-providers/src/adapter.rs`: `http_client` passou de timeout total 120s para `connect_timeout=10s + read_timeout=7200s` (env `AORYU_HTTP_TIMEOUT_SECS`).

## 2026-12-29 - Fix auto-start TUI/CLI + script start servidor (Loyal/CUDA)

### Causa do "pensando infinitamente" / erro ao enviar no TUI
- `crates/aoryu-cli/src/main.rs` (`auto_start_runtime`): chamava `aoryu-engine-rs serve --model <path> ...` mas o CLI do engine-rs espera PATH posicional (`serve <PATH>`). O motor nunca subia; TUI ficava esperando health por 300s.
- Default antigo: `--device cpu --n-gpu-layers 0` (lento/OOM indevido para Loyal). Agora: detecta NVIDIA (`nvidia-smi -L`) e usa `cuda` + `n_gpu_layers=999` por padrão; env `AORYU_ENGINE_DEVICE/NGL/CTX` sobrescreve.
- `auto_start_runtime` agora não reinicia se `/health` já está `loaded:true` para o mesmo modelo (evita matar servidor em uso). Se modelo diferente estiver carregado, avisa e tenta reiniciar.
- `crates/aoryu-cli/src/tui_runner.rs`: auto-start só roda quando endpoint não está saudável (antes chamava sempre, podendo reiniciar a cada mensagem) e retorna erro claro quando falha.

### Config/scripts
- `%APPDATA%\\aoryu\\config.toml`: `models.default_model` apontado para `D:\\AI\\Models\\loyal-6gb.gguf` (antes Qwen3.5-9B).
- Scripts adicionados: `start-server-loyal.bat` (1 clique, Loyal CUDA) e `start-server.ps1` (menu simples modelo/porta/device/ngl).

### Validação
- `cargo build --release -p aoryu-cli` (aoryu.exe) recompilado com o fix.
- Servidor Loyal confirmado: `GET /health` => `model=loyal-6gb`, `loaded=true`, `n_ctx=4096`.

### Limitação
- `health` do engine-rs ainda reporta campo `device` de forma simples; confirmação real de CUDA é o log de load (`n_gpu_layers`, tensors cached) e o bench.

## 2026-12-29 - engine-rs: modelo Loyal instalado e validado na RTX 3060 (maquina Windows local)

- Modelo instalado: `D:\AI\Models\loyal-6gb.gguf` (fonte Hugging Face `LoyalAI/loyal-6gb`), 6163839520 bytes, SHA256 `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079` (confere com `SHA256SUMS` do repo).
- Binario: `cargo build --release -p aoryu-cli` em `engine-rs/` -> `engine-rs/target/release/aoryu-engine-rs.exe` (o `dist-bin/aoryu-engine-rs` e ELF Linux, nao roda no Windows).
- `info` no Loyal: arch `qwen35`, 65 camadas, embedding 5120, 24 attention heads, 4 KV heads, vocab 248320. `memory-plan` (ctx 4096, VRAM 12 GB): F32 estimado 107583993856 bytes, GPU estimada 7243237365 bytes, `fits_vram=true`, `gpu_layers_that_fit=65`.
- Teste CPU (como prescrito): `run D:\AI\Models\loyal-6gb.gguf --prompt "oi" --max-tokens 16 --ctx 512 --device cpu` -> prefill 34,28s (2 tokens), `gen_tokens=0` (primeiro token amostrado = EOS em prompt cru sem ChatML; mesmo sintoma do sandbox).
- Teste CUDA (como prescrito): `--ctx 4096 --device cuda --n-gpu-layers 999` -> `CUDA weight buffers cached: 452 tensors`, prefill 71,73s, `gen_tokens=0`, wall 183,5s (upload nao contado no relatorio). CUDA host-roundtrip mais lento que CPU hoje.
- Teste CPU com ChatML greedy: `--chatml --temp 0` -> gera texto coerente ("The user just said oi..."), 21 tokens de prompt, prefill 140,30s, decode 124,61s p/ 16 tokens (~0,06 tok/s).
- Limitacoes confirmadas nesta maquina: prompt cru gera 0 tokens (EOS imediato); decode CPU ~0,06 tok/s; CUDA nao acelera (copia host<->GPU por op). Proximos passos em `docs/PLANO-PERFORMANCE-LOYAL-RTX3060.md` e `docs/PLANO-PORT-GPU-COMPLETO.md`.

## 2026-12-27 - engine-rs: restauracao da integracao aoryu-cuda (backend cudarc) no runtime

- `crates/aoryu-runtime/src/lib.rs`: `LlamaModel` ganhou campos `cuda` e `gpu_layers`; `RuntimeConfig` ganhou `device`; `load_with_config` inicializa `CudaBackend` (cudarc/NVRTC) quando `device` e `cuda`/`auto` e `n_gpu_layers > 0`, fazendo upload dos pesos das primeiras `n` camadas (`blk.{l}.*`).
- `forward` padrao chama `forward_layer_gpu` para camadas `l < gpu_layers` quando CUDA disponivel; implementacao host-roundtrip usando KV cache em GPU, matvec/attention em GPU e fallback CPU.
- `crates/aoryu-cli/src/main.rs`: `run`/`serve`/`bench` aceitam `--device` e `--n-gpu-layers` e exibem status CUDA.
- Validacao: `cargo build -p aoryu-runtime --features cuda`, `cargo build -p aoryu-cli`, `cargo build -p aoryu-serve` OK.
- Limitacoes: caminho GPU ainda faz copias host<->GPU por op; MoE/Gemma4 permanecem CPU; matmul quantizado em GPU, KV paginado, batching continuo e paridade por familia ainda nao entregues.
- Nota: `bench --device cuda --n-gpu-layers 99` crashou apos load das camadas (sem tok/s); serve/cli usam caminho CPU pela API de load atual. Contexto 32k bloqueado por KV paginado/GPU-resident path ausente.


## 2026-12-28 - Motor próprio substitui llama-server auto-start
- `crates/aoryu-cli/src/main.rs`: `auto_start_runtime` agora localiza `aoryu-engine-rs.exe` via `find_aoryu_engine_rs()` e usa args `serve <model> --addr 127.0.0.1:<port> --ctx <ctx> --device cpu --n-gpu-layers <ngl>` (env `AORYU_ENGINE_CTX`, `AORYU_ENGINE_DEVICE`, `AORYU_ENGINE_NGL`). Remove registro obsoleto de llama e aoryu-engine antes de iniciar. Aguarda `/health` com body contendo "arch" e "loaded" até 300s.
- `crates/aoryu-cli/src/main.rs`: `ModelsAction::Load` engine default mudou de "llama" para "aoryu".
- `crates/aoryu-cli/src/tui_runner.rs`: /load command agora usa `--engine aoryu`.
- `crates/aoryu-tui/src/lib.rs`: /load command agora usa engine aoryu; descriptions atualizadas.
- `crates/aoryu-runtime/src/manager.rs`: adicionada função `find_aoryu_engine_rs()` para localizar o executável.
- Strings de erro/confirmacao agora referenciam "motor próprio" em vez de "llama-server".
- Validacao: build do aoryu-cli e aoryu-runtime bem-sucedidos.
- Limitacoes: override por env vars (`AORYU_ENGINE_RS`, `AORYU_ENGINE_DEVICE`, `AORYU_ENGINE_CTX`, `AORYU_ENGINE_NGL`).


## 2026-12-27 - engine-rs compat + MCP
- engine-rs serve: adicionadas rotas OpenAI/Anthropic compat (/v1/completions,/v1/responses,/v1/messages stream SSE,/v1/messages/count_tokens,aliases,CORS) e /mcp JSON-RPC com tool chat_complete.
- aoryu-daemon: endpoint MCP `/mcp` (e alias `/api/mcp`) JSON-RPC; tools: `run_command`, `read_file`, `write_file`, `list_dir`, `search_files`, `fetch_url`, `python_eval`, `get_time`, `engine_chat`.
- Validacao: cargo check -p aoryu-serve, cargo build --release -p aoryu-cli (engine-rs), cargo check -p aoryu-daemon; smoke /health,/v1/models,/mcp ping.
- Limites: compat parcial (nao 100% schema/streaming completo), embeddings/audio/image reais ausentes; MCP daemon local sem sandbox forte.
- Nota: daemon restart required para expor `/mcp` e tools novas.


## Update: dyn_cuda matvec offload wired
- RuntimeConfig.device and load_with_config added.
- matvec now offloads to DynCuda when backend initialized.
- CLI/serve use load_with_config.
- Builds: aoryu-runtime --features cuda, aoryu-cli, aoryu-serve OK.

## Update: serving metrics/model_info
- AppState now carries ServeMetrics and model_info.
- Build aoryu-serve OK.

## Update: release build
- cargo build --release -p aoryu-cli OK.

## Update: row-block dequant matvec
- matvec raw path now dequantizes per row via dequant_row.
- Build aoryu-runtime --features cuda OK.

## Update: matvec unit test
- Added tests::matvec_f32_matches_reference; cargo test passed.

## Update: Q8_0 matvec test
- Added tests::matvec_q8_0_row_block; cargo test passed.

## Update: /v1/embeddings endpoint
- Runtime: added `LlamaModel::embed_tokens` (mean-pooled, L2-normalized token embeddings).
- Serve: implemented `POST /v1/embeddings` (string or array input, returns OpenAI-compatible `list` with usage). Base64 output not supported yet.
- Validation: `cargo build -p aoryu-serve` passed.

## Fix: zero-copy GGUF weights (Qwen3.5-9B Q4_K_M)
- `GgufFile` now holds `Arc<Mmap>`; added `tensor_data_shared` (mmap + offset/len).
- Runtime `TensorData::Raw` uses `RawBytes::Mapped`; large quantized tensors no longer copy bytes to RAM.
- Result: Qwen3.5-9B-Q4_K_M loads and generates on 24GB RAM machine (was exiting during load due to memory).
- Note: CPU path is very slow (on-the-fly dequant per row); chat request with chat template did not finish in 400s.
- Validation: `cargo test -p aoryu-runtime` (2 passed), release build to `target-new`.

## Update 2026-12-28: engine-rs CUDA compile fix + GPU gate no eager-upload
- `engine-rs/crates/aoryu-cuda/src/dyn_cuda.rs` (novo, não compilava): adicionados binding `cublasSgemv_v2`, helper `ck()` e init de `scratch_x/scratch_y` no `DynCuda`. Sem isso `cargo check --workspace` (engine-rs) falhava com 12 erros.
- `engine-rs/crates/aoryu-runtime/src/lib.rs`: eager-upload CUDA agora respeita `--n-gpu-layers` (só camadas `< n`, `-1` = todas) e não sobe `tok_embd` (usado só em lookup CPU de embedding; subia ~4GB VRAM à toa no 9B). Antes subia todos os tensores f32 sem gate: estourava os 12GB da RTX 3060 e caía em upload por chamada.
- GPU serve: `serve <path> --addr 127.0.0.1:8095 --device cuda --n-gpu-layers N` (matvec cuBLAS por camada; resto CPU). VRAM f32 limita N em modelo 9B (output ~4GB + ~0,9GB/camada).
- Arquivos novos incluídos no commit: `dyn_cuda.rs`, `cuda_ffi.rs` (ainda órfão, sem `mod` no runtime), `engine-rs/cuda/aoryu_cuda.cu`, `engine-rs/assets/`, `engine-rs/bench/`, `engine-rs/docs/`, `agent_office.rs`, `.opencode/agents/`, `ROADMAP_TOP10.md`. Excluídos: `engine/` (árvore C++ + build), `workspace.zip`, `Cargo.aoryu-bak`, `engine-rs/target-new/`, binários `aoryu_cuda.dll/.exp/.lib`.
- Validação: `cargo check --workspace` OK em engine-rs e na raiz; `cargo test --workspace` engine-rs OK (7 testes). Raiz: 12 testes falhando em `aoryu-agent` (37 passed) — pré-existentes no HEAD 0901c86, confirmados com stash; não é regressão deste WIP.
- Modelo: `Qwen3.5-9B-abliterated-Q4_K_M.gguf` não encontrado no disco; disponível `C:\Users\Admin\.config\aoryu\models\Qwen3.5-9B-Q4_K_M.gguf` (5,29GB).

## Update 2026-12-28 (2): 12 testes aoryu-agent corrigidos na implementação
- Causa autonomous (8 testes): env do usuário tinha `AORYU_HOME=C:\Windows\System32`; `global_dir()` priorizava AORYU_HOME sobre AORYU_CONFIG_DIR → task_store tentava escrever em System32 (PermissionDenied) e o panic segurando `env_lock` envenenava o mutex (cascata PoisonError). Correção: `aoryu-core::global_dir()` agora prioriza AORYU_CONFIG_DIR (específico) sobre AORYU_HOME (geral); variável User `AORYU_HOME` bogus removida do ambiente.
- Causa loop (4 testes): fallback `try_extract_file_from_response` escrevia arquivo via `fs::write` direto, ignorando perfil/modo/aprovação e sobrescrevendo arquivo já criado por ferramenta na resposta de confirmação. Correção: fallback só roda se nenhuma ferramenta destrutiva/mutante executou na rodada e perfil+modo permitem `write_file`; escrita via `ToolEngine::execute` (aprovação/backup/sandbox). Perfil developer ganhou `mkdir`, `delete_file`, `rename_file`, `copy_file` (tools existiam, nenhum perfil as incluía).
- Validação: `cargo test --workspace` (raiz) OK — aoryu-agent 49/49, demais crates OK, exit 0. Nenhum teste apagado/alterado.

## Update 2026-12-28 (3): TUI F0/F1/F2 — aprovação inline, loop único e redraw sob demanda

- Plano fundido (plano inicial + plano anexado, inspirado em OpenCode/Claude Code) em `docs/TUI_MERGED_PLAN.md`: F0 segurança/fluidez básica, F1 arquitetura, F2 performance, F3 Markdown/diffs, F4 composer/palette, F5 sessões/checkpoints, F6 subagentes/MCP/hooks.
- F0 (`crates/aoryu-tui/src/lib.rs`, `crates/aoryu-cli/src/tui_runner.rs`): novos eventos/comandos `ApprovalRequested`/`ApprovalDecision::{Once,Always,Deny}`; aprovação destrutiva religada no worker da TUI via callback síncrono de `ToolContext` (bloqueia a ferramenta até a decisão), com preview de comando/arquivo/diff e opções `[y]` uma vez, `[a]` sempre por ferramenta na sessão e `[n]` negar. Ctrl+C seguro: com task rodando cancela a task; ocioso, 1º toque arma a saída por 2 s e o 2º dentro da janela sai. Qualquer tecla encerra a tela de boot. Acentos quebrados em strings visíveis da TUI/comandos corrigidos.
- F1 (`crates/aoryu-agent/src/loop.rs`, `tui_runner.rs`): `ChatExecutor` ganhou `chat_stream` default (delega para `chat`); `run_agent_loop` usa streaming quando há callback `on_event` e mantém fallback. `tui_runner.rs` reescrito para usar um único `run_agent_loop` com `StreamingExecutor` (via `ApiGateway::chat_stream_cb`), aprovação inline, steer e snapshot git.
- F2 (`lib.rs`): redraw sob demanda com flag `dirty`; animação redesenha conforme o relógio (`animation_fps`), parado = 0 draws/s (sem flicker e sem CPU ociosa).
- Correções visuais validadas em captura PTY real: altura da caixa de aprovação (botões `[y]/[a]/[n]` não eram renderizados) e separador da palette (`?` → `─`).
- Modo demo para capturas/docs: `AORYU_TUI_DEMO=chat|approval|boot` popula telas realistas sem provedor/modelo (não afeta o uso normal).
- Validação: `cargo check -p aoryu-tui -p aoryu-cli -p aoryu-agent` OK; `cargo test -p aoryu-tui -p aoryu-agent` OK (22 testes TUI + 49 do agente); `cargo build --release -p aoryu-cli` OK (`aoryu 0.1.0`, ~13 MB). Dependências Linux de build instaladas no sandbox: `libasound2-dev`, `libclang-dev`, `clang`, `cmake`, `libxdo-dev`.
- Limitações conhecidas: revisão de integração do loop unificado ainda recomendada (possível duplicação de deltas entre `chat_stream` e callback do loop — evitar emitir duas vezes); F3–F6 (Markdown/diffs avançados, `@arquivo`/linhas, `!shell`, sessões ramificáveis, undo/redo/checkpoints, temas, subagentes/MCP/hooks/plugins) permanecem no plano fundido, ainda não implementados.

## Update 2026-12-28 (4): TUI F3–F6 — visual + mecânico máximo
- F3 Visual (`crates/aoryu-tui/src/theme.rs`, `lib.rs`): `ThemePalette` com 4 temas (`blue-dragon`, `midnight`, `forest`, `mono`) + aliases (`dragon/azul`, `roxo`, `verde`, `cinza`) e suporte a `NO_COLOR` (runtime mutável, restaurado por `/theme <nome>`). Diffs unificados com fundo próprio para linhas `+`/`-` (`diff_add_bg`/`diff_del_bg`) no chat expandido e no painel Diffs, usando a paleta do tema ativo.
- F4 Composer (`lib.rs`, `commands.rs`, `tui_runner.rs`): composer multilinha com altura adaptativa (teto 7 linhas) e cursor por linha lógica; `Ctrl+J`/`Shift+Enter`/`Ctrl+Enter` = nova linha, `Enter` envia ou direciona (steer) com task ativa, `Alt+Enter` enfileira; `↑/↓` movem entre linhas do composer antes do histórico. Kill-ring emacs: `Ctrl+U`/`Ctrl+W`/`Alt+K` cortam, `Ctrl+Y` cola (yank) com acumulação em sequência de kills. Busca na conversa `Ctrl+F` (Enter/F3 próximo, Shift+F3 anterior, Esc fecha) com highlight amarelo/ciano e título do Chat mostrando `i/n`. `!cmd` e `/shell <cmd>` executam shell explícito no worker com timeout de 30 s e saída limitada (nunca automático). `@arquivo#inicio-fim` anexa recorte de linhas. Editor externo (`Ctrl+G`/`/editor`): roda na thread da UI suspendendo a alternate screen (`$VISUAL`/`$EDITOR`/fallback `vi`/`notepad`), texto volta ao composer.
- F5 Sessões/temas (`lib.rs`, `tui_runner.rs`): abas de sessão via `list_known_sessions()` sobre `aoryu_core::session::list()`; `Ctrl+Tab`/`Ctrl+Shift+Tab` trocam de sessão (worker carrega histórico via `session::load` e emite `SessionSwitched`). `/theme [nome]`, `/themes`, `/undo` (git checkout do último arquivo), `/redo` (reabre task cancelada), `/find [texto]`; `/keys` atualizado com todos os atalhos. Acentos restantes em `commands.rs` corrigidos (reescrita completa do registro).
- Palette: ações existentes + todos os slash commands (incl. `/shell`, `/editor`, `/find`, `/theme`, `/undo`, `/redo`) entram automaticamente via `SLASH_COMMANDS`.
- Validação: `cargo check -p aoryu-tui -p aoryu-cli -p aoryu-agent` OK; `cargo test -p aoryu-tui` 31 testes OK (kill-ring, multilinha, busca, tema, `!shell`+Ctrl+F, ShellOutput) e `aoryu-agent` 49 OK; `cargo build --release -p aoryu-cli` OK (`aoryu 0.1.0`, ~14 MB). Capturas reais via PTY+pyte em `/home/ubuntu/tui-screens/` (01 boot, 02 chat, 03 aprovação, 04 palette, 05 busca, 06 multilinha, 07 diff, 08 shell, 09 tema midnight), todas conferidas visualmente; cenários demo `find|multiline|diff|shell|theme` em `seed_demo`.
- Limitações honestas: `NO_COLOR` aplica nos elementos novos (busca, diff, composer, cursor) — o restante do desenho legado segue com constantes Blue Dragon (refactor global de spans fica para rodada futura); `/redo` reabre a task cancelada (não reaplica patch de arquivo); editor externo depende de `$EDITOR` funcional no terminal; temas não persistem entre reinícios (valem na sessão). F6 parcial: subagentes/background já visíveis via fila+cards; MCP/hooks/plugins pela UI e keybindings configuráveis permanecem no plano.


## Update 2026-12-28 (5): Rodada R3 — agentes ao vivo, tema global, persistência e MCP pela UI
- **Agentes visíveis em tempo real (como OpenCode/Claude Code):** `/team <tarefa>` e `/swarm` rodam time real em paralelo no worker (`run_team_task` em `crates/aoryu-cli/src/tui_runner.rs`: perfis de `AgentRegistry::load_effective()`, sessão própria por agente, `AgentRun` persistido em `agent_runs` com eventos JSONL, `JoinSet` + semáforo, missão por papel). Cada agente emite `AgentUpdate` (queued → running/waiting_tool → completed/failed/cancelled) com etapa, ferramenta atual, passos e resumo. `/agent-run <perfil> <tarefa>` roda um subagente; `/cancel-agent [run-id]` cancela agente/time (flag local + `request_cancel` persistido, com vigia por run). Na TUI: painel **Agents** (F4) ao vivo com seleção ↑↓, Enter expande, `c` cancela; cartões compactos do time no chat; caixa lateral "Agentes" na sidebar; header `[TRABALHANDO · N]`. Painel Runs funde seção AO VIVO + persistidos.
- **Refactor global de cores:** helper `th(state, cor)` resolve constantes legadas pela paleta ativa (`ThemePalette::resolve/themed` em `theme.rs`, com teste) em ~170 pontos de desenho; `render_markdown_block`/`parse_inline`/`highlight_code` recebem paleta+`no_color`; `NO_COLOR` vale para toda a UI. `/theme` agora persiste `application.theme` no `config.toml`.
- **Persistência de interface:** `InterfaceConfig` ganhou `show_sidebar`, `compact_mode` e `last_session_id` (defaults compatíveis). Ctrl+B/`/sidebar` e `/compact-ui` salvam no config; troca de sessão salva `last_session_id`; no boot a TUI retoma automaticamente a última sessão (`UiCommand::SwitchSession`, com guarda `resumed_session`).
- **MCP pela UI:** painel **MCP** (F10 ou clique na aba), `/mcp list|tools <nome>|add <nome> <cmd>|remove|enable|disable <nome>` com persistência no `config.mcp.servers`; descoberta real via `aoryu_agent::mcp::McpClient` (`initialize` + `tools/list`) no worker (`UiCommand::McpListTools` → `TuiEvent::McpTools`), exibindo `mcp__<servidor>__<ferramenta>`. Comandos registrados em `commands.rs` (`/team`, `/swarm`, `/agent-run`, `/cancel-agent`, `/mcp`) e na command palette.
- Validação: `cargo check -p aoryu-tui -p aoryu-cli -p aoryu-agent -p aoryu-core` OK; testes `aoryu-tui` 33 OK, `aoryu-agent` 49 OK, `aoryu-core` 22 OK; `cargo build --release -p aoryu-cli` OK (`aoryu 0.1.0`, ~14 MB). Capturas PTY reais novas: `10-time-ao-vivo.png`, `11-chat-agentes.png`, `12-mcp-ui.png`, `13-tema-forest.png` (cenários demo `team|teamchat|mcp|forest`), conferidas visualmente.
- Limitações honestas: subagentes do time rodam sem aprovador inline (seguem modo/perfil e a política do `ToolEngine`; acompanhe e cancele ao vivo) — aprovação interativa por agente é evolução futura; `steps` em `waiting_tool` atualiza ao fim de cada turno do loop; MCP usa o split simples por espaços do cliente existente (aspas no comando não são interpretadas); sem commit/push/deploy.

## Update 2026-12-28 (6): Rodada R4 — header de sessões estilo OpenCode + faixa ao vivo de agentes
- **Header sem painéis:** a barra superior com `Chat/Providers/Models/Agents/Runs/System/Logs/Diffs/MCP` foi removida. No lugar, abas das sessões abertas (estilo OpenCode): título da sessão por aba, ativa destacada em verde (fundo do tema + negrito), botão `+` à direita. Clique na aba troca de sessão (`switch_to_session_index`), `+` abre sessão nova (`open_new_tab` → `UiCommand::NewSession`), `Ctrl+Tab`/`Ctrl+Shift+Tab` continuam alternando. Painéis seguem em `F1`–`F10`, `/panel` e `Ctrl+K`.
- **Distribuição justa de espaço:** helper puro `session_tab_widths()` + `ellipsize()` — todas as abas visíveis; a ativa sempre inteira e as demais truncadas com `…` proporcionalmente (nunca somem nem cortam a ativa). `refresh_sessions()` roda já no `TuiState::new()` e mantém `active_session_tab` sincronizado com `current_session_id` (inclusive após `SessionSwitched` e `/save`).
- **Faixa ao vivo dos agentes (2ª linha, sob as abas):** aparece assim que o time roda e some sem runs. Mostra spinner, resumo (`N rodando · N na fila · N ok · N falha(s)`) e até 4 agentes priorizados (rodando → fila → resto) no formato `● developer:rodando · e9 write_file`, com dica `F4 detalhes`. Clique na faixa abre o painel Agents (`agents_strip_rect`). O loop de redraw agora anima enquanto houver agente não-terminal (`!r.is_terminal()`), então o spinner gira mesmo sem task principal ativa.
- **Status bar adaptativa:** versão completa quando cabe; senão cai para a compacta (`build [estado] | modelo | sess:… | ctx:… | sidebar:on`) — nada mais é cortado no meio no tamanho de captura 132×40.
- Validação: `cargo fmt --all`, `cargo check -p aoryu-tui -p aoryu-cli -p aoryu-agent -p aoryu-core` OK; testes `aoryu-tui` **36** OK (novos: `tab_title_fallbacks` com `ellipsize`/`session_tab_widths`, `open_new_tab_resets_conversation`, `refresh_syncs_active_tab_and_counts_agents`), `aoryu-agent` 49 OK, `aoryu-core` 22 OK; `cargo build --release -p aoryu-cli` OK (`aoryu 0.1.0`, ~14 MB). Capturas PTY reais recarregadas e conferidas: `02-chat-ferramentas.png` (4 abas, ativa inteira), `10-time-ao-vivo.png` (faixa com developer rodando), `11-chat-agentes.png`, `12-mcp-ui.png`.
- Limitações honestas: abas mostram as sessões persistidas (até 20) — sessões "abertas" em memória além da lista persistida só aparecem após salvar/carregar; sem fechar aba individual (o `+` cria nova; trocar limpa a conversa atual via worker); sem commit/push/deploy.

## R5 (28/12/2026) — leitura do chat, contexto % e tokens reais

- **Tokens reais por requisição:** o loop de agentes (`crates/aoryu-agent/src/loop.rs`) agora acumula o `Usage` reportado pelo provedor a cada turno (`AgentRunResult.usage`, `last_input_tokens`, `total_output_tokens`) e o runner da TUI emite `TuiEvent::Usage` com valores reais (antes sempre `None`). A TUI soma entrada/saída da sessão e conta requisições.
- **Contexto legível:** caixa lateral com percentual grande, barra segmentada adaptável, `usado / janela tok`, linha `req: X in · Y out` e `sessão: N req · Z tok`; cor muda por faixa (<50% elétrico, 50–79% ciano, ≥80% violeta). Sem janela conhecida mostra `?%`; sem uso reportado usa estimativa chars/4 rotulada `(est.)`.
- **`/context` com breakdown:** tokens reais ou estimados rotulados, ocupação da conversa/ferramentas/pensamento (estimativa), última requisição, acumulado da sessão e dica de `/compact` a partir de 50%/80%.
- **`/usage` e `/todos`:** novos comandos (catálogo + handler). `/usage` mostra última requisição + acumulado; `/todos` lista task ativa, fila e pedidos do usuário.
- **Chat sem IDs de tools:** helper `tool_human_label()` — `Pesquisando na web: "…"`, `Escrevendo arquivo: …`, `Lendo arquivo: …`, `Executando comando: …`, `Listando pasta: …`, `Procurando: …`, `Consultando MCP <servidor>: …`. Aplicado no chat, na caixa do Motor, na faixa de agentes, nos cartões do time e na status bar. O ID técnico (`write_file` etc.) aparece só no detalhe expandido. Glifos ✓/⟳/✗ reais no chat.
- **System (F6):** seção Contexto/Uso com última requisição e acumulado.
- Testes: 41 na TUI (+5 da R5), 49 no agent, 22 no core. Binário release ~14 MB. Capturas reais recarregadas: `02`, `04`, `10`, `11`, `12` em `/home/ubuntu/tui-screens/`.

## 2026-12-28 - engine-rs: prefill batched (GEMM por camada) para Qwen3.5 GPU
- ngine-rs/crates/aoryu-runtime/src/lib.rs: adicionado orward_batch(tokens,start_pos,cache) - embeddings em lote; por camada faz RMSNorm por token, projeções em gemm_rows (GEMM quantizada CUDA quando disponível, fallback CPU paralelo) e mantém sequencial apenas estado GDN/KV/atenção; FFN gate/up/down batched. generate_stream e InferenceSession fazem prefill em chunks de 64 tokens via orward_batch (decode inalterado).
- ngine-rs/crates/aoryu-cuda/src/dyn_cuda.rs / ngine-rs/cuda/aoryu_cuda.cu: kernel oryu_cuda_dequant + gemm_quant/scratch GEMM (prefill GEMM quantizado) adicionados; DLL local recompilada (
vcc -O3 -arch=sm_86).
- Validação: cargo check -p aoryu-runtime -p aoryu-cli; cargo test -p aoryu-runtime (5 passed, inclui matvec_quant_gpu_matches_cpu); cargo build -p aoryu-cli --release.
- Bench (RTX 3060 12GB, Qwen3.5-9B-abliterated-Q4_K_M, --device cuda --n-gpu-layers 99 --ctx 2048 --temp 0):
  - pp64/tg32: prefill 11.74 tok/s (5624ms), decode 7.47 tok/s (antes 8.01/8.06 tok/s, 8240ms prefill).
  - pp512/tg8: prefill 14.14 tok/s (36342ms), decode 7.94 tok/s (antes 7.17/6.28 tok/s, 71717ms prefill). ~2x no prefill grande.
- Paridade: saída greedy CPU==CUDA idêntica em prompt curto (Explain what 2+2 is in one short sentence., max 16, temp 0) => "- **Addition**: Comb".
- Chat real via /v1/chat/completions (serve 8095, cuda/ngl99): prompt 759 toks + 49 gerados em 70.1s (coerente).
- Limitações: atenção ainda O(n^2) por token no loop sequencial (projeções batched, score/softmax por token); gemma4 cai para forward sequencial; MoE pré-decode mantém caminho por token; sem kernel atenção batched/Flash.
- Referência llama.cpp (mesmo modelo/GPU, ngl99, build 5595b906d): pp64 ~1001 tok/s, pp512 ~1459 tok/s, tg32 ~41.35 tok/s. engine-rs ainda bem atrás; gap: atenção/FFN kernels fused, flash attention, KV layout/GEMM batched real.

## 2026-12-28 - engine-rs: continuidade perf/capacidade (kernels + atenção por blocos)
- ngine-rs/crates/aoryu-runtime/src/lib.rs: atenção por blocos KV no forward/forward_batch; reuso buffers score/out; AORYU_PREFILL_CHUNK env.
- ngine-rs/cuda/aoryu_cuda.cu: kernels adicionados (fonte) oryu_cuda_attn_decode, oryu_cuda_rmsnorm, oryu_cuda_rope, oryu_cuda_silu_mul/add/scale já presentes; DLL recompilada localmente (sm_86).
- crates/aoryu-cli/src/tui_runner.rs: fallback de resolução de modelo (default -> AORYU_MODEL -> /v1/models).
- Bench (mesmo setup): pp64 **14.67 tok/s** prefill / **6.60 tok/s** decode; pp512 **13.54 tok/s** / **6.67 tok/s**. Paridade/correção curta ok.
- Pendente real p/ teto llama.cpp: forward GPU-resident (ativação/KV no device), ligar kernels sem roundtrip CPU, KV contíguo/gather p/ atenção CUDA, KV f16/q8, pool scratch completo.

## 2026-12-27 - engine-rs: restauracao da integracao aoryu-cuda (backend cudarc) no runtime

- `crates/aoryu-runtime/src/lib.rs`: `LlamaModel` ganhou campos `cuda` e `gpu_layers`; `RuntimeConfig` ganhou `device`; `load_with_config` inicializa `CudaBackend` (cudarc/NVRTC) quando `device` e `cuda`/`auto` e `n_gpu_layers > 0`, fazendo upload dos pesos das primeiras `n` camadas (`blk.{l}.*`).
- `forward` padrao chama `forward_layer_gpu` para camadas `l < gpu_layers` quando CUDA disponivel; implementacao host-roundtrip usando KV cache em GPU, matvec/attention em GPU e fallback CPU.
- `crates/aoryu-cli/src/main.rs`: `run`/`serve`/`bench` aceitam `--device` e `--n-gpu-layers` e exibem status CUDA.
- Validacao: `cargo build -p aoryu-runtime --features cuda`, `cargo build -p aoryu-cli`, `cargo build -p aoryu-serve` OK.
- Limitacoes: caminho GPU ainda faz copias host<->GPU por op; MoE/Gemma4 permanecem CPU; matmul quantizado em GPU, KV paginado, batching continuo e paridade por familia ainda nao entregues.
- Nota: `bench --device cuda --n-gpu-layers 99` crashou apos load das camadas (sem tok/s); serve/cli usam caminho CPU pela API de load atual. Contexto 32k bloqueado por KV paginado/GPU-resident path ausente.


## 2026-12-28 - Motor próprio substitui llama-server auto-start
- `crates/aoryu-cli/src/main.rs`: `auto_start_runtime` agora localiza `aoryu-engine-rs.exe` via `find_aoryu_engine_rs()` e usa args `serve <model> --addr 127.0.0.1:<port> --ctx <ctx> --device cpu --n-gpu-layers <ngl>` (env `AORYU_ENGINE_CTX`, `AORYU_ENGINE_DEVICE`, `AORYU_ENGINE_NGL`). Remove registro obsoleto de llama e aoryu-engine antes de iniciar. Aguarda `/health` com body contendo "arch" e "loaded" até 300s.
- `crates/aoryu-cli/src/main.rs`: `ModelsAction::Load` engine default mudou de "llama" para "aoryu".
- `crates/aoryu-cli/src/tui_runner.rs`: /load command agora usa `--engine aoryu`.
- `crates/aoryu-tui/src/lib.rs`: /load command agora usa engine aoryu; descriptions atualizadas.
- `crates/aoryu-runtime/src/manager.rs`: adicionada função `find_aoryu_engine_rs()` para localizar o executável.
- Strings de erro/confirmacao agora referenciam "motor próprio" em vez de "llama-server".
- Validacao: build do aoryu-cli e aoryu-runtime bem-sucedidos.
- Limitacoes: override por env vars (`AORYU_ENGINE_RS`, `AORYU_ENGINE_DEVICE`, `AORYU_ENGINE_CTX`, `AORYU_ENGINE_NGL`).


## 2026-12-27 - engine-rs compat + MCP
- engine-rs serve: adicionadas rotas OpenAI/Anthropic compat (/v1/completions,/v1/responses,/v1/messages stream SSE,/v1/messages/count_tokens,aliases,CORS) e /mcp JSON-RPC com tool chat_complete.
- aoryu-daemon: endpoint MCP `/mcp` (e alias `/api/mcp`) JSON-RPC; tools: `run_command`, `read_file`, `write_file`, `list_dir`, `search_files`, `fetch_url`, `python_eval`, `get_time`, `engine_chat`.
- Validacao: cargo check -p aoryu-serve, cargo build --release -p aoryu-cli (engine-rs), cargo check -p aoryu-daemon; smoke /health,/v1/models,/mcp ping.
- Limites: compat parcial (nao 100% schema/streaming completo), embeddings/audio/image reais ausentes; MCP daemon local sem sandbox forte.
- Nota: daemon restart required para expor `/mcp` e tools novas.


## Update: dyn_cuda matvec offload wired
- RuntimeConfig.device and load_with_config added.
- matvec now offloads to DynCuda when backend initialized.
- CLI/serve use load_with_config.
- Builds: aoryu-runtime --features cuda, aoryu-cli, aoryu-serve OK.

## Update: serving metrics/model_info
- AppState now carries ServeMetrics and model_info.
- Build aoryu-serve OK.

## Update: release build
- cargo build --release -p aoryu-cli OK.

## Update: row-block dequant matvec
- matvec raw path now dequantizes per row via dequant_row.
- Build aoryu-runtime --features cuda OK.

## Update: matvec unit test
- Added tests::matvec_f32_matches_reference; cargo test passed.

## Update: Q8_0 matvec test
- Added tests::matvec_q8_0_row_block; cargo test passed.

## Update: /v1/embeddings endpoint
- Runtime: added `LlamaModel::embed_tokens` (mean-pooled, L2-normalized token embeddings).
- Serve: implemented `POST /v1/embeddings` (string or array input, returns OpenAI-compatible `list` with usage). Base64 output not supported yet.
- Validation: `cargo build -p aoryu-serve` passed.

## Fix: zero-copy GGUF weights (Qwen3.5-9B Q4_K_M)
- `GgufFile` now holds `Arc<Mmap>`; added `tensor_data_shared` (mmap + offset/len).
- Runtime `TensorData::Raw` uses `RawBytes::Mapped`; large quantized tensors no longer copy bytes to RAM.
- Result: Qwen3.5-9B-Q4_K_M loads and generates on 24GB RAM machine (was exiting during load due to memory).
- Note: CPU path is very slow (on-the-fly dequant per row); chat request with chat template did not finish in 400s.
- Validation: `cargo test -p aoryu-runtime` (2 passed), release build to `target-new`.

## Update 2026-12-28: engine-rs CUDA compile fix + GPU gate no eager-upload
- `engine-rs/crates/aoryu-cuda/src/dyn_cuda.rs` (novo, não compilava): adicionados binding `cublasSgemv_v2`, helper `ck()` e init de `scratch_x/scratch_y` no `DynCuda`. Sem isso `cargo check --workspace` (engine-rs) falhava com 12 erros.
- `engine-rs/crates/aoryu-runtime/src/lib.rs`: eager-upload CUDA agora respeita `--n-gpu-layers` (só camadas `< n`, `-1` = todas) e não sobe `tok_embd` (usado só em lookup CPU de embedding; subia ~4GB VRAM à toa no 9B). Antes subia todos os tensores f32 sem gate: estourava os 12GB da RTX 3060 e caía em upload por chamada.
- GPU serve: `serve <path> --addr 127.0.0.1:8095 --device cuda --n-gpu-layers N` (matvec cuBLAS por camada; resto CPU). VRAM f32 limita N em modelo 9B (output ~4GB + ~0,9GB/camada).
- Arquivos novos incluídos no commit: `dyn_cuda.rs`, `cuda_ffi.rs` (ainda órfão, sem `mod` no runtime), `engine-rs/cuda/aoryu_cuda.cu`, `engine-rs/assets/`, `engine-rs/bench/`, `engine-rs/docs/`, `agent_office.rs`, `.opencode/agents/`, `ROADMAP_TOP10.md`. Excluídos: `engine/` (árvore C++ + build), `workspace.zip`, `Cargo.aoryu-bak`, `engine-rs/target-new/`, binários `aoryu_cuda.dll/.exp/.lib`.
- Validação: `cargo check --workspace` OK em engine-rs e na raiz; `cargo test --workspace` engine-rs OK (7 testes). Raiz: 12 testes falhando em `aoryu-agent` (37 passed) — pré-existentes no HEAD 0901c86, confirmados com stash; não é regressão deste WIP.
- Modelo: `Qwen3.5-9B-abliterated-Q4_K_M.gguf` não encontrado no disco; disponível `C:\Users\Admin\.config\aoryu\models\Qwen3.5-9B-Q4_K_M.gguf` (5,29GB).

## Update 2026-12-28 (2): 12 testes aoryu-agent corrigidos na implementação
- Causa autonomous (8 testes): env do usuário tinha `AORYU_HOME=C:\Windows\System32`; `global_dir()` priorizava AORYU_HOME sobre AORYU_CONFIG_DIR → task_store tentava escrever em System32 (PermissionDenied) e o panic segurando `env_lock` envenenava o mutex (cascata PoisonError). Correção: `aoryu-core::global_dir()` agora prioriza AORYU_CONFIG_DIR (específico) sobre AORYU_HOME (geral); variável User `AORYU_HOME` bogus removida do ambiente.
- Causa loop (4 testes): fallback `try_extract_file_from_response` escrevia arquivo via `fs::write` direto, ignorando perfil/modo/aprovação e sobrescrevendo arquivo já criado por ferramenta na resposta de confirmação. Correção: fallback só roda se nenhuma ferramenta destrutiva/mutante executou na rodada e perfil+modo permitem `write_file`; escrita via `ToolEngine::execute` (aprovação/backup/sandbox). Perfil developer ganhou `mkdir`, `delete_file`, `rename_file`, `copy_file` (tools existiam, nenhum perfil as incluía).
- Validação: `cargo test --workspace` (raiz) OK — aoryu-agent 49/49, demais crates OK, exit 0. Nenhum teste apagado/alterado.

## Update 2026-12-28 (3): engine-rs gera texto coerente (GPU matvec, dequant Q5, GDN qwen35)
- `dyn_cuda::matvec_dev` usava `cublasSgemv` com `trans=N` sobre pesos row-major GGUF → produto errado (DLinha provada por teste unitário novo `matvec_dev_matches_cpu_reference`). Correção: `trans=T` em `matvec_dev` e `matvec_dev_ptrs`.
- `dequant_block_into` (caminho CPU/embedding) não tinha arms Q5_0/Q5_1 → retornava zeros para todo tensor Q5_0 (embeddings zerados; qwen2.5 gerava lixo). Adicionados arms Q5_0/Q5_1/Q4_1 (+ `dequant_q4_1` no aoryu-gguf e arm em `dequant_bytes_to_f32`), com testes sintéticos `matvec_q5_0_row_block`/`matvec_q4_1_row_block`.
- Qwen3.5 (gated delta net) não tinha forward: camadas GDN (24/32) eram puladas e a atenção full tratava `attn_q` fundido [q|gate] como q puro, com RoPE cheio. Implementado passo GDN recorrente (conv1d causal+SiLU, L2 q/k, decay softplus·A, delta rule, RMSNorm×silu(z), ssm_out) com estado em `KvCache.conv/ssm`, pairing `h % h_k`; atenção full qwen35 com extração [q|gate], gate sigmoid e RoPE NeoX parcial (`rope.dimension_count=64`). Novos campos de config: `ssm_state_size`, `ssm_conv_kernel`, `rope_dimension_count`.
- Validação: `cargo test --workspace` (engine-rs) OK; bench qwen2.5-0.5b CPU coerente (", World! I'm a Python script..."); bench 9B CPU coerente; servidor GPU 8095 chat "Responda apenas: OK" → `<think></think> OK` correto.
- Servidor: `aoryu-engine-rs serve <Qwen3.5-9B-abliterated-Q4_K_M.gguf> --addr 127.0.0.1:8095 --device cuda --n-gpu-layers 6 --ctx 2048` (RTX 3060 12GB; output f32 ~4,1GB + ~1GB/camada limita layers offload; resto CPU com dequant por token → ~14s/token fwd, lento).

## Update 2026-12-28 (4): performance — CPU fused/paralelo + GEMV quantizado na GPU
- CPU: `row_dot` funde dequant+dot sem alocação por linha e `matvec` paraleliza por linhas (scoped threads, ≥1M elementos). Bench 9B CPU: ~20s/token → 2,3s/token (decode 0,43 tok/s), saída idêntica.
- GPU quantizada: kernels warp-per-row em `engine-rs/cuda/aoryu_cuda.cu` (`aoryu_cuda_gemv_quant`, tipos Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K) com dequant on-the-fly; pesos ficam quantizados na VRAM (9B inteiro = 5,6GB) via `DynCuda::upload_bytes`/`matvec_quant` (lib carregada de `cuda/aoryu_cuda.dll`). Teste `matvec_quant_gpu_matches_cpu` valida os 6 tipos vs referência CPU. Bug inicial corrigido: kernel sem offset da linha (`warp`).
- Build da DLL (gitignored, artefato): `vcvars64.bat` + `nvcc -O3 -std=c++17 -shared -Xcompiler /MD -arch=sm_86 -o cuda\aoryu_cuda.dll cuda\aoryu_cuda.cu -lcublas` (CUDA 12.9). Sem DLL, fallback automático para f32/CPU.
- Medição 9B (RTX 3060): GPU `--n-gpu-layers 99` decode 6,2 tok/s, prefill 4,7 tok/s (paridade exata de tokens vs CPU no bench); chat PT-BR 58 tokens em 8,6s (antes 448s). VRAM ~6,9GB total vs 10,4GB com cache f32 parcial.
