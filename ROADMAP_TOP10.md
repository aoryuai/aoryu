# ROADMAP TOP 10 — AORYU Engine

Legenda: [x] feito, [~] parcial, [ ] pendente.

## 1) Forward GPU-residente completo (sem roundtrip) [~]
- [~] `GpuKvCache` + buffers persistentes (`x,xb,q,k,v,attn,gate,up,down,logits`) em VRAM (buffers existem no `CudaBackend`, uso residente ainda parcial).
- [ ] Pipeline Gemma4/Qwen/Llama em kernels CUDA (`rmsnorm/rope/matmul/attn/ffn/add`) com cópia só de logits (hoje ainda há `htod/dtoh` por op).
- Meta: eliminar `htod/dtoh` por op.

## 2) Híbrido CPU+GPU com split inteligente [~]
- [x] Split por budget VRAM (`AORYU_CUDA_VRAM_MB` / `AORYU_CUDA_HEADROOM_MB`) + política por camada (auto `n_gpu_layers`).
- [x] Fallback automático CPU para tensores que não cabem / camadas fora da GPU.
- Meta: rodar modelos grandes deixando folga de RAM/VRAM.

## 3) Matmul quantizado em GPU (Q4_K/Q6_K/Q5_K) [~]
- [~] matvec agora dequantiza e offloada via DynCuda (host roundtrip).
- [x] Row-block on-the-fly dequant no matvec CPU (sem alocar matriz inteira).
- [ ] Kernels de vec_dot quantizado em CUDA (sem dequant total).
- Meta: reduzir VRAM e aumentar tok/s (alvo 100+ tok/s em 4B na RTX 3060).

## 4) KV cache em GPU com layout paginado [~]
- [x] KV paginado em CPU no runtime (`engine-rs/crates/aoryu-runtime/src/lib.rs`: `KvCache` com `k_pages/v_pages`, blocos por camada/tokeno, `push/read/write/slices`).
- [ ] KV paginado em VRAM + scheduler/alocador de blocos GPU.
- [ ] Atenção paginada em GPU (block-table/indirection) + reuso por sequência, prefill/decode separados.
- Meta: throughput alto e menor fragmentação.

## 5) Batching real (continuous batching) [~]
- [x] Scheduler base no serve com admissão de jobs e round-robin por token.
- [ ] Prefill/decode mixed batches e token-level batching completo no runtime.
- Meta: servir múltiplas requests sem serializar tudo.

## 6) Paridade Gemma4 100% validada [~]
- [~] Loader/forward Gemma4 implementado (PLE, SWA/full, shared KV, norms).
- [ ] Conferir `rope_freqs` semântica, PLE, normas, KV sharing, SWA vs full contra referência.
- [ ] Comparar logits token-a-token com referência (llama.cpp).
- Meta: saída coerente e estável.

## 7) Paridade Qwen3.5 / Qwen3 / outras arquiteturas [~]
- [~] Qwen3.5 híbrido SSM/DeltaNet carrega e gera (aproximado).
- [ ] Fechar Qwen3.5 (DeltaNet/SSM híbrido) com validação.
- [ ] Expandir cobertura: Qwen3, Gemma2/3, Llama, Mistral, MoE (Qwen3MoE).
- Meta: “carregar e gerar” com validação por família.

## 8) Serving production-grade [~]
- [~] `/v1` compat routes adicionadas (chat/completions, completions, responses, messages, models, tools/mcp, count_tokens) + SSE + tool_calls bǭsicos + CORS (parcial).
- [x] AppState carrega Metrics e ModelInfo; endpoint /metrics com requests/ativos/tokens/erros.
- [~] Continuous batching base e RequestGuard implementados.
- [ ] Cancelamento, timeout, filas/limites e métricas de VRAM/KV.
- Meta: API pronta para uso contínuo.

## 9) Qualidade numérica e testes [ ]
- [~] Testes unitários de matvec F32 e Q8_0 (row-block) adicionados e passando.
- [ ] Testes de regressão por modelo GGUF (golden logits/textos curtos).
- [ ] Testes CPU vs GPU (tolerância), KV/paged/batching.
- Meta: evitar regressão de precisão/perf.

## 10) Performance/packaging [~]
- [~] Build CUDA via cudarc/NVRTC integrado ao runtime.
- [~] Release build validado (`cargo build --release -p aoryu-cli`).
- [~] Release profile otimizado validado (cargo build --release).
- [ ] CUDA graphs/streams, fused kernels, pinned memory.
- [ ] Build/release reproduzível (`engine-rs` + DLL CUDA), perf profiles.
- Meta: startup rápido, menor latência, deploy simples.

## Progress (live)
- [x] P0 bench command added (engine-rs/crates/aoryu-cli bench) with JSON metrics.
- [x] Baseline saved: engine-rs/bench/results/baseline-qwen2.5-0.5b-cpu.json (CPU, tok_s ~0.023).
- [x] P0 parity command added (oryu-cli parity) A/B token-id compare (same model/seed, greedy).
- [x] Gemma4 CPU parity baseline salvo: `engine-rs/bench/results/baseline-gemma4-e4b-cpu.json` (same_tokens=true, 8 tok, ctx 512).
- [x] CUDA hybrid matmul offload active (dyn cuBLAS DLL) + persistent GPU buffer cache per tensor (CudaF32Buffer + lazy upload).
- [x] P2 n_gpu_layers layer-gating (CUDA_CURRENT_LAYER) wired in forward loops; CPU fallback kept.
- [x] Serve metrics/health endpoints (/metrics, enriched /health).
- [x] Agent Office event emission (AORYU agent loop + engine-rs serve).
- [x] P3 paged KV storage slice: KvCache block-paged backing (per-layer blocks, push/read/write/slices) wired in runtime; forward still iterates token positions.
- [x] P0 bench smoke em 3 modelos D:\AI\Models (CPU, tiny pp/tg): qwen2.5-0.5b ok (pp4/tg4), gemma-4-E4B ok (pp1/tg1), Qwen3.5-9B ok load+1tok (pp1/tg1) — qualidade/paridade ainda não validada.
- [ ] P0 parity vs llama.cpp golden + exact pp token count/warmup/CSV.
- [ ] P2 real per-layer VRAM residency policy (all weights), KV/attention/norm/rope GPU kernels, no full-CPU fallback for offloaded layers.
- [ ] P3 real paged attention (block table indirection, allocator reuse, batched decode, per-seq seq_len).
