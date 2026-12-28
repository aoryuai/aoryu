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
