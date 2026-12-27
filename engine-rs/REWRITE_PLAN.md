# Plano de reescrita: `engine/` (C++/CUDA/HIP/SYCL) -> `engine-rs/` (Rust)

## 1) Contexto (inventário do motor atual)

O `engine/` atual é um runtime de inferência LLM grande e otimizado para hardware, com:

- **Linguagens/build**: C++20 + CMake (105k linhas de CMake), CUDA/HIP/SYCL/Metal, CPU AVX/NEON.
- **Tamanho**: ~1437 arquivos em `src/` (~55 MB), 60+ headers públicos em `include/AORYU/`.
- **Domínios principais**:
  - `artifact/`: GGUF reader, split GGUF, dequant, layout/pack (`AORYU`/safetensors paths).
  - `core/`: sessão, device, graph/capture, conversation/cache, memory/kv, scheduler, batching, speculative/MTP, placement.
  - `kernels/`: atenção/GDN/QSA, MoE, quant/dot, rope, norms, sampling-adjacent ops.
  - `backends/` + `cuda/metal/sycl`: execução por backend.
  - `prefill/`, `qwen35/`, `hy4flash/`, `inkling2/`, `ling32/`, `dsv41/`: caminhos específicos por família/modelo.
  - `split/` + `tp/` + `mgpu/`: multi-GPU/split/transport.
  - `bridge/`: tradução de cache/formatos.
  - `tools/`/tests: paridade, benches, selftests.

**Conclusão prática**: reescrever "inteiro" é um projeto de longo prazo. O caminho seguro é reescrita incremental por fatias verticais com paridade, mantendo o motor C++ em produção até cada fatia ficar equivalente.

## 2) Objetivos / não-objetivos

### Objetivos
- Novo runtime em Rust em pasta separada (`engine-rs/`), sem quebrar `engine/`.
- Paridade funcional primeiro (correção) e depois paridade de desempenho.
- API estável para o Aoryu: servidor OpenAI-compat local (`/v1`) e CLI.
- Segurança de memória/concorrência onde Rust agrega valor (orquestração, IO, parsing, scheduler).

### Não-objetivos (fase inicial)
- Reescrever todos os kernels CUDA/HIP/SYCL em Rust puro no dia 1.
- Remover o engine C++ antes da paridade.
- Suportar todas as famílias/modelos/especializações na primeira entrega.

## 3) Estratégia de reescrita (a que funciona)

### Regra de ouro
**Não fazer "big bang".** Fazer "strangler rewrite": cada subsistema ganha uma implementação Rust com interface equivalente, validada por golden tests contra o C++.

### Estratégia para kernels (ponto crítico)
Kernels são o maior risco (CUDA/HIP/SYCL/Metal + tuning por arch). Abordagem em camadas:

1. **Fase A (bootstrap)**: kernels via FFI chamando o engine C++ existente (ou bibliotecas isoladas) por trás de traits Rust. Garante comportamento.
2. **Fase B (portabilidade)**: mover kernels "puros" para Rust + `cudarc`/`cuda-sys`/PTX gerenciado onde fizer sentido; CPU kernels em Rust (SIMD via `std::arch` / crates).
3. **Fase C (nativo)**: substituir FFI hot paths por kernels Rust/CUDA próprios, um por um, medindo.

> Isso permite ter um runtime Rust real desde cedo sem bloquear no port de 55MB de kernels.

## 4) Arquitetura alvo (workspace Rust)

```text
engine-rs/
  Cargo.toml (workspace)
  REWRITE_PLAN.md
  crates/
    aoryu-types/      # tipos: Geometry, QuantType, TensorInfo, erros, config
    aoryu-gguf/       # GGUF v3: mmap, metadata, tensors, split, guards
    aoryu-model/      # carregamento de modelo, layout/família, pesos
    aoryu-kv/         # KV cache, paginação, estado de sessão
    aoryu-scheduler/  # batching, filas, admission, prefill/decode
    aoryu-backend/    # traits de backend (CPU/CUDA/HIP/...) + FFI bridge
    aoryu-kernels/    # kernels CPU Rust + bindings CUDA/HIP
    aoryu-runtime/    # sessão, geração, sampling, speculative/MTP
    aoryu-server/     # API OpenAI-compat (/v1/chat/completions etc.)
    aoryu-cli/        # binário (serve, gguf-check, bench, selftest)
```

Mapeamento do C++ -> Rust:

| C++ (`engine/`) | Rust (`engine-rs/`) | Nota |
|---|---|---|
| `include/AORYU/artifact/*`, `src/artifact/*` | `aoryu-gguf`, `aoryu-model` | primeira fatia (IO puro) |
| `core/geometry.hpp`, `core/device.hpp` | `aoryu-types`, `aoryu-backend` | tipos/traits |
| `core/session.*`, `core/graph.cpp` | `aoryu-runtime` | orquestração |
| `core/conversation_*`, `core/*kv*` | `aoryu-kv` | estado/cache |
| `src/kernels/*` | `aoryu-kernels` + FFI | faseado |
| `src/prefill/*` | `aoryu-runtime`/`aoryu-kernels` | após base |
| `split/tp/mgpu` | `aoryu-runtime` (fase 4) | multi-GPU depois |
| `device_main` / server paths | `aoryu-cli` / `aoryu-server` | superfície Aoryu |

## 5) Fases (incrementais, com critério de saída)

### Fase 0 — Bootstrap (este commit)
- [x] Workspace Rust criado em `engine-rs/`.
- [x] `aoryu-gguf`: parser GGUF v3 (magic/version/kv/tensor dir/mmap), tipos básicos.
- [x] `aoryu-cli gguf-check` para inspecionar modelo real.
- [ ] Teste de paridade: comparar contagens/tensores com `engine` C++ no mesmo GGUF.

**Saída:** `cargo test` passa; `gguf-check` lê um GGUF real.

### Fase 1 — Artifact/Model paridade
- Split GGUF (`gguf_split`), guards de arquitetura/geometria, `tensor_payload_bytes`.
- Dequant CPU (Q4_0/Q8_0/Q2_0/...) com golden vectors do C++.
- Loader de modelo (família Qwen/Flash/...) e mapeamento de pesos.
- **Saída:** para um modelo GGUF, Rust lista/valida o mesmo que C++.

### Fase 2 — Runtime mínimo CPU (correção > velocidade)
- KV cache, RoPE, RMSNorm, matmul CPU de referência, sampling.
- Forward de 1 token (single sequence) para uma arquitetura alvo (ex.: uma família).
- **Saída:** logits/token ids iguais (ou dentro de tolerância definida) ao C++ em CPU.

### Fase 3 — Backend trait + FFI CUDA/HIP
- Trait `Backend` (alloc/copy/launch/sync).
- Backend CPU nativo Rust.
- Backend CUDA via FFI para kernels C++ existentes (ponte segura).
- Sessão/grafo/doorbell equivalentes.
- **Saída:** `serve` OpenAI-compat funcional usando backend FFI, paridade com engine C++.

### Fase 4 — Paridade de serving
- Batching contínuo, paged KV, prefill/decode split, speculative/MTP.
- Conversation cache/snapshot, métricas.
- **Saída:** throughput/latência dentro de X% do C++ no mesmo hardware.

### Fase 5 — Kernels nativos Rust/CUDA
- Portar hot kernels por prioridade (dot/quant, attention, MoE).
- Remover FFI por subsistema quando paridade+perf ok.
- **Saída:** binário Rust sem dependência do engine C++.

### Fase 6 — Multi-GPU / famílias avançadas
- split/TP/mgpu, Qwen35/hy4flash/inkling2 paths.
- SYCL/Metal conforme necessidade.

## 6) Paridade e testes (obrigatório por fase)

- **Golden tests**: mesmo GGUF -> mesmo tensor dir/offsets/shapes.
- **Numeric parity**: dequant/kernel outputs comparados com C++ (tolerância por dtype).
- **E2E**: prompt fixo + seed -> mesma sequência (ou divergência explicada).
- **Bench**: tokens/s, TTFT, VRAM, contra `engine/` no mesmo GPU.
- **Harness**: script que roda C++ e Rust e diffa JSON.

## 7) Riscos e mitigação

| Risco | Impacto | Mitigação |
|---|---|---|
| Kernels CUDA/HIP são o grosso do desempenho | reescrita lenta | FFI bridge na Fase 3; portar hot paths por perfil |
| Diferenças numéricas (fp16/bf16/quant) | paridade falsa | tolerâncias explícitas; golden por camada |
| Superfície enorme (famílias/modelos) | escopo explode | uma família-alvo por vez (começar pela usada pelo Aoryu) |
| Build GPU no Windows | fricção | backend CPU primeiro; CUDA via feature flag |
| Duplicação temporária C++/Rust | manutenção | C++ congelado como referência; Rust assume por fatia |

## 8) Definição de "reescrito inteiro" (critério honesto)

O motor só pode ser chamado de "reescrito inteiro" quando:
1. Todas as funcionalidades usadas pelo Aoryu em `engine/` tiverem equivalente em `engine-rs/`;
2. O Aoryu subir e servir modelo real usando apenas `engine-rs`;
3. Testes de paridade E2E e benchmarks passarem;
4. `engine/` puder ser removido sem perda de capacidade suportada.

## 9) Próximos passos imediatos (práticos)

1. Rodar `cargo test -p aoryu-gguf`.
2. Validar `gguf-check` contra o modelo local `Qwen3.5-9B-abliterated-Q4_K_M.gguf`.
3. Comparar saída com o `gguf_reader` do C++ (contagens de tensors/metadata).
4. Implementar `gguf_split` + `check_architecture` em Rust.
5. Definir a "família-alvo" da Fase 2 (a que o Aoryu usa hoje).
