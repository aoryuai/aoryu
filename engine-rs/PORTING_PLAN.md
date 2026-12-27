# engine-rs Porting Plan (from C++ engine)

## Goal
Run modern GGUF models in Rust engine (Llama/Qwen2/Gemma now; Mistral/Ministral/Qwen3.5-MoE/Kimi-family next) with OpenAI-compatible serving.

## C++ engine has (evidence)
- Nemochonk (`engine/src/nemochonk/*`): GGUF/safetensors load, Tekken tokenizer, chat/tool parsing, OpenAI HTTP+SSE `/v1/chat/completions`, sampling (temp/top_p/min_p/top_k/seed/stop), streaming, continuous batching C1..C8, KV q8/q4, MTP/lookup draft, vision mmproj.
- Inkling2 (`engine/src/inkling2/*`): GGUF+split+multi-arch loader, tokenizer metadata, native serve protocol, batching/slots/cache, KV modes/offload, sampling penalties, vision.
- Hy4Flash GGUF (`engine/src/hy4flash_gguf/*`): GGUF model/geometry, serve loop, sampler, KV/conversation cache, MTP/DFLY, vision.
- Qwen35 (`engine/src/qwen35/*`): qwen35moe GGUF path, hybrid CPU/GPU, MTP, KV fp32/fp16/fp8/fp4, serve/generate.

## engine-rs has (current)
- GGUF v3 mmap loader + basic metadata/tensor lookup (`crates/aoryu-gguf`).
- CPU f32 reference runtime: Llama/Qwen2/Gemma-like forward, RoPE/GQA/SwiGLU, basic BPE tokenizer from GGUF, greedy/temp/top_k/top_p, stop strings, CLI `gguf-check/info/run/tokenize` (`crates/aoryu-runtime`, `crates/aoryu-cli`).
- No server, no streaming, no safetensors, no HF tokenizer/chat templates, no tool calling, no batching, no paged KV, no penalties/min_p, no MoE/SSM/vision.

## Gaps to close (priority)
1. **API/serving**: OpenAI-compatible HTTP server (`/v1/models`, `/v1/chat/completions`, SSE streaming), request parsing (messages, max_tokens, temperature, top_p, top_k, min_p, seed, stop, stream, tools/tool_choice basic).
2. **Sampling/parity**: min_p, repetition penalty (last_n), frequency/presence penalty, stop token ids, seedable RNG, logits helpers, max context checks.
3. **Tokenizer/chat**: chat template rendering (ChatML + GGUF `tokenizer.chat_template` basic/Jinja subset + Mistral/ Tekken-aware hooks), special token handling, BOS/EOS from metadata.
4. **Model loading**: safetensors loader; GGUF split-shard support; tensor name mapping by arch.
5. **Architectures**: solid Llama/Mistral/Qwen2/Gemma path; add Mistral rope/sliding-window/kv norms variants as needed; scaffold MoE/Qwen3.5 hybrid interfaces.
6. **Runtime perf/shape**: KV cache typed layout, batched prefill (basic), token streaming callback, cancel.
7. **Tooling/tests**: golden tests for tokenizer/sampler/chat-template; CLI flags aligned; docs.

## First implementation slice (this pass)
- Add `aoryu-server` (axum) crate: `/health`, `/v1/models`, `/v1/chat/completions` (non-stream + SSE).
- Extend runtime: `GenerationOptions` (add min_p, repeat_penalty, repeat_last_n, stop_token_ids), streaming callback, better stop handling.
- Add chat-template module: ChatML default + `chat_template` from GGUF metadata (simple placeholder render for `messages`/`bos/eos`).
- Wire CLI `serve` command.
- Keep CPU/reference behavior; no fake GPU claims.
