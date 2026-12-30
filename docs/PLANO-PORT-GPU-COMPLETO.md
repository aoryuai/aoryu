# Port GPU completo — Loyal no AORYU (pedido do usuário, 2026-12-29)

## Meta honesta
- Prefill > 1.000 tok/s na RTX 3060 12 GB: plausível com GEMM quantizado por tiles + cuBLAS.
- Decode > 1.000 tok/s: fisicamente impossível (teto ~58 tok/s por banda de memória: 360 GB/s / 6,16 GB). Alvo realista: 35-50 tok/s, perto do llama.cpp; speculative pode passar disso em texto previsível.

## Estado atual verificado no código
- Kernels CUDA existentes em engine-rs/cuda/aoryu_cuda.cu: GEMV quantizado warp-por-linha para Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K (dequant on-the-fly, pesos quantizados na VRAM), dequant p/ scratch f32 + cuBLAS SGEMM no prefill (gemm_quant), rmsnorm/rope/silu_mul/add/scale e attn_decode simples.
- dyn_cuda.rs carrega engine-rs/cuda/aoryu_cuda.dll via libloading; quant_type_id() no runtime só libera os 8 tipos acima.
- matvec_named/gemm_rows_named (Prism, 400 tensores do Loyal) forçam CPU — é o bloqueio principal.
- Sandbox Linux ARM64 sem nvcc e sem GPU: a DLL só compila/valida na máquina Windows do usuário com CUDA Toolkit. Todo kernel novo nasce com referência CPU e teste de paridade.

## Implementação (nesta ordem)
1. **Kernels novos no .cu**: dequant_elem para TQ1_0 (id 34, 54B/256), Q2_K (id 10, 84B/256) e Q3_K (id 11, 110B/256), fiéis às dequants Rust em aoryu-gguf e ao ggml-quants.c upstream; GEMV dedicado por tipo (sub-bloco resolvido 1x por warp, como nos kernels Q4_K/Q5_K/Q6_K existentes) + dispatch genérico; aoryu_cuda_gemv_quant e aoryu_cuda_dequant aceitam os 3 tipos.
2. **GEMM quantizado de prefill por tiles**: novo aoryu_cuda_gemm_quant (bloco de saída x batch de tokens em shared memory, dequant on-the-fly) para não materializar matriz FP32 de 100+ MB por camada; fallback automático para dequant+cuBLAS.
3. **Prism na GPU**: kernel de Hadamard FWHT normalizada em blocos de 1024 com sinais explícitos antes/depois (explicit-post), permutação tiled->grouped do ssm_out aplicada na ativação; expoente novo aoryu_cuda_prism_apply_batch.
4. **dyn_cuda.rs**: wrappers tipados (gemv/gemm com type_id genérico, prism_apply, gdn_step), quant_lib carrega os símbolos novos opcionalmente (DLL antiga continua funcionando).
5. **Runtime**: quant_type_id libera TQ1_0/Q2_K/Q3_K; matvec_named/gemm_rows_named tentam GPU (Prism na GPU + GEMV/GEMM quantizado) quando cuda_enabled_here() e caem para CPU idêntico ao atual em qualquer falha; eager-upload passa a subir os tensores Prism quantizados.
6. **GDN fundido (fase 2)**: conv1d causal + SiLU + L2 q/k + delta rule + RMSNorm gated num kernel só, estado persistente na VRAM.
7. **Validação**: teste Rust de paridade GEMV/GEMM vs CPU para TQ1_0/Q2_K/Q3_K (pula sem GPU, como os existentes), bench pp/tg separado no Windows do usuário, script de build da DLL documentado.

## Arquivos
- engine-rs/cuda/aoryu_cuda.cu (kernels)
- engine-rs/crates/aoryu-cuda/src/dyn_cuda.rs (FFI/wrappers)
- engine-rs/crates/aoryu-runtime/src/lib.rs (quant_type_id, *_named GPU, eager-upload)
- engine-rs/crates/aoryu-gguf/src/lib.rs (referência de dequant; sem mudança)
