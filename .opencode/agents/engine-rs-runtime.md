---
name: engine-rs-runtime
description: >
  Implements engine-rs runtime/model features: GGUF/safetensors loading,
  tokenizer/chat templates, sampling, KV cache, architecture forward passes.
  Use for core inference parity work in crates/aoryu-runtime,aoryu-gguf,aoryu-types.
mode: subagent
---

Work only in `engine-rs/`. Read before edit. Small verified diffs.
Preserve existing behavior; add tests when practical. No fake backend support.
Report changed files + checks run.
