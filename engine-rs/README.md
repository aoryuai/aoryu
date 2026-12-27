# Aoryu Engine (Rust) ? reescrita do `engine/`

Este diret?rio ? o bootstrap da reescrita em Rust do motor de infer?ncia C++ (`../engine`).

> Status: **fase 2 bootstrap (CPU, m?nimo)**. O motor C++ original continua sendo o runtime de produ??o.
> A reescrita ? incremental, por fatias verticais, com paridade validada por testes/golden outputs.

## O que j? existe aqui

- `crates/aoryu-types`: tipos compartilhados (geometria, erros, `GgmlType`).
- `crates/aoryu-gguf`: leitor GGUF v3 (mmap, metadata KV, diret?rio de tensors, guardas b?sicas) + dequant F32/F16/Q8_0/Q4_0/Q4_K/Q6_K.
- `crates/aoryu-runtime`: pipeline CPU m?nimo de infer?ncia (load GGUF, tokenizer BPE b?sico, forward llama/qwen2, KV cache, sampling, gera??o).
- `crates/aoryu-serve`: servidor OpenAI-compat (`/v1/chat/completions`, SSE) com tray do sistema no Windows (status rodando + opção Parar).
- `crates/aoryu-cli`: bin?rio `aoryu-engine-rs`.

## Comandos

```powershell
cd engine-rs
cargo test -p aoryu-gguf
cargo run -p aoryu-cli -- gguf-check "C:\caminho\modelo.gguf"
cargo run -p aoryu-cli -- info "C:\caminho\modelo.gguf"
cargo run -p aoryu-cli -- run "C:\caminho\modelo.gguf" -p "Hello" -n 64 --temp 0.7 --ctx 2048
cargo run -p aoryu-cli -- serve "C:\caminho\modelo.gguf" --addr 127.0.0.1:8080 --ctx 2048
```

## Limita??es atuais

- Infer?ncia CPU de refer?ncia (lenta), single-sequence, sem batching.
- Fam?lia alvo inicial: llama/qwen2 compat?vel (validado em load+gera??o com Qwen2.5 0.5B Q4_K_M; sa?da ainda precisa de corre??o de paridade).
- Sem CUDA/HIP/SYCL/Metal, sem speculative/MTP.
- Serve `/v1` existe (CPU, modelo único); tray no Windows mostra "rodando" e permite parar.
- O motor C++ (`../engine`) continua sendo o runtime de produ??o.

## Documentos

- [REWRITE_PLAN.md](REWRITE_PLAN.md) ? plano completo de reescrita.
