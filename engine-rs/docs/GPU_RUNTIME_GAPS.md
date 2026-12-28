# GPU Runtime Gaps (engine-rs)

Status: checklist. Scope: CUDA path (`aoryu-runtime` dyn_cuda / gguf loader / serve).

## 1. Real `n_gpu_layers` load
- [ ] Parse/plumb `n_gpu_layers` from CLI/config into runtime load path (not just forward gating).
- [ ] Layer policy: `0..n_gpu_layers` on GPU, rest CPU; clear boundary in model struct.
- [ ] Loader honors policy at load time (skip CPU copy for GPU-resident tensors when safe).
- [ ] Validation: log per-layer residency; fail loud on partial/mismatch.

## 2. Persistent VRAM weights
- [ ] Keep GPU weight buffers alive across requests/tokens (no per-call upload).
- [ ] One-time H2D upload during model load; ownership in model/runtime state.
- [ ] Cover tensors: token_embd, output_norm, output/LM head, per-layer attn/ffn/norm weights.
- [ ] Quantized path: decide dequant-on-load vs on-device dequant; document VRAM cost.
- [ ] Eviction/lifetime rule on unload/reload.

## 3. Paged KV on GPU
- [ ] GPU-backed KV block allocator (block table, free list, ref/seq ids).
- [ ] KV writes/reads use block table (no contiguous per-seq GPU realloc).
- [ ] Paged attention kernel reads K/V by block id + offset.
- [ ] Shared-KV / SWA layers mapped correctly to page scheme.
- [ ] CPU<->GPU page migration or single-residency rule defined.
- [ ] Parity test vs current CPU paged KV (`KvCache` block-backed).

## 4. Fused kernels
- [ ] Fused RMSNorm (+weight) kernel.
- [ ] Fused RoPE apply kernel (Q/K, normal + neox modes).
- [ ] Fused attention kernel consuming paged KV (prefill + decode).
- [ ] Fused FFN path where profitable (gate+up+act+down epilogue).
- [ ] Softcap / scale fused into logits or attention path where safe.
- [ ] Kernel selection/fallback: CUDA available -> fused; else CPU path.

## Cross-cutting
- [ ] VRAM budget/accounting (`--n-gpu-layers`, model size, KV, scratch).
- [ ] Error path: OOM -> explicit message + CPU fallback policy.
- [ ] Bench/proof: pp/tg vs CPU baseline; A/B parity vs llama.cpp.
- [ ] Tests: residency, no-reupload, paged KV correctness, kernel parity.
