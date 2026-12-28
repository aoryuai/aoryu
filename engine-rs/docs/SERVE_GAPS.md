# engine-rs serve gaps (current)

Source: `crates/aoryu-serve/src/lib.rs`, `crates/aoryu-cli/src/main.rs` (serve path). Snapshot: 2026-12-27.

## Current

- [x] HTTP endpoints: `/health`, `/metrics`, `/v1/models`, `/v1/chat/completions` (+compat aliases), `/v1/completions`, `/v1/embeddings`, `/v1/messages`, `/v1/responses`, `/mcp`.
- [x] Basic metrics: `requests_total`, `active_requests`, `generated_tokens_total`, `errors_total`.
- [x] Single-model worker thread + `mpsc` job channel (`64`).
- [x] Token-level round-robin across active jobs (`InferenceSession::step()` loop).
- [x] Streaming SSE for chat completions / Anthropic messages.

## Gaps

### Cancel / disconnect
- [ ] No client-disconnect detection for SSE streams (`chat_completions` stream unfolds recv loop; no `on_disconnect`/drop signal to worker).
- [ ] No request cancellation path into worker/session; dropped HTTP response does not stop generation.
- [ ] Non-stream requests wait on oneshot with no cancel token.
- [ ] No `Abort` / cancel endpoint or request id lifecycle.

### Timeout
- [ ] No per-request timeout (prefill/decode/total).
- [ ] No server-side stream idle timeout.
- [ ] No worker/job deadline; runaway generation bounded only by `max_tokens`/stop.
- [ ] CLI has no timeout flags.

### Queue limits / admission control
- [ ] Queue is fixed `mpsc::channel(64)`; no config.
- [ ] No explicit max active jobs / max queue depth policy.
- [ ] No 429/backpressure response when saturated; `send().await` waits (backpressure hidden from client).
- [ ] No fair scheduling / priority / tenant limits.
- [ ] No rejection metrics (`queue_rejected_total`, queue depth, wait time).

### VRAM / KV metrics
- [ ] `/metrics` has no VRAM used/free/total.
- [ ] No KV cache metrics (tokens used/capacity, blocks/pages, fragmentation, hit/miss).
- [ ] No per-request prompt/decode timing metrics (TTFT, tok/s, prefill/decode ms exposed only internally).
- [ ] `/health` reports static model fields; `device` hardcoded `"cpu"` in serve state.
- [ ] No GPU layer residency / allocator stats.

### Continuous batching / scheduler
- [ ] Not continuous batching: admits jobs opportunistically, but no scheduler policy (FCFS/SJF), no prefill/decode mix control.
- [ ] No batched prefill; each job creates its own `InferenceSession` and steps independently.
- [ ] No shared KV block allocator / paged attention scheduling; KV is per-session (`engine-rs/src/bin/runtime.rs` notes block-paged backing, forward still token-iterates).
- [ ] No max batch size / max batch tokens / chunked prefill knobs.
- [ ] No preemption, swap, or KV eviction.
- [ ] Generation runs in one worker thread; CPU/GPU contention not managed.

## Next slice (minimal)

- [ ] Add cancel: detect SSE disconnect + `CancellationToken` per job; worker checks between steps.
- [ ] Add limits: `--max-queue`, `--max-active`, `--request-timeout-ms`; return 429/503/504.
- [ ] Add metrics: queue depth/wait, TTFT/prefill/decode/tok_s, KV tokens/blocks, VRAM (CUDA path).
- [ ] Define batching target: token-level RR now -> true continuous batching (batch prefill + decode scheduler + paged KV allocator).
