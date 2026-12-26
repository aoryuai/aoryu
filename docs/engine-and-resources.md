# Produção — Motor híbrido GPU/CPU e tetos de memória (REGRAS OBRIGATÓRIAS)

Este documento define as regras de produção do motor local do AORYU:
dividir a carga entre GPU e CPU/RAM sem estourar a memória, usar CUDA em
RTX 2060+ e Vulkan nas demais GPUs, e limitar todos os buffers.

> **Regra nº 1 (inegociável):** nenhum modelo local carrega sem teto de RAM
> e de VRAM. Se o footprint estimado exceder o orçamento combinado
> `RAM_teto + VRAM_teto`, a carga é **recusada**. Só `--force` explícito
> (ciente do risco) ignora o teto, com aviso no stderr.

## 0. Motor nativo do AORYU (`aoryu-engine`) — próprio, sem llama.cpp

O crate `crates/aoryu-engine` é o motor de inferência **escrito no AORYU**,
sem llama.cpp e sem processo externo:

- Lê GGUF v2/v3 direto (metadados, tokenizer, tensores) e mantém os pesos
  quantizados na RAM, sem expandir para f32.
- Desquantiza sob demanda: **F32, F16, Q4_K, Q6_K, Q8_0, Q4_0**.
- Tokenizer BPE byte-level (estilo GPT-2/Qwen2) + template ChatML do Qwen
  quando o GGUF tem `<|im_start|>`/`<|im_end|>` (validado contra o
  tokenizador do llama-server: ids idênticos nos textos testados).
- Forward pass: embedding, RMSNorm, RoPE (NeoX), atenção com GQA e KV
  cache, FFN SwiGLU (gate/up/down), norms e bias opcionais (Qwen2), logits.
- **CPU otimizada:** kernels fundidos de desquantização + produto escalar
  para Q4_K/Q6_K em **AVX2/FMA** (detecção em runtime, fallback escalar
  equivalente), sem buffer intermediário; tensores 1-D F32 (norms/biases)
  ficam em cache; paralelismo por linhas só em matrizes grandes.
- **GPU CUDA:** kernel `matvec` próprio (`cuda/matvec.cu` → `cuda/matvec.ptx`
  embutido no binário) rodando via driver API (`nvcuda.dll`, sem CUDA
  Toolkit em runtime nem llama.cpp). Envia para a VRAM os pesos 2-D
  F32/Q4_K/Q6_K (exceto `token_embd`) **somente se couberem no teto de
  VRAM** (`[resources]`); senão cai para CPU com o motivo impresso em
  `nota GPU`. `--device auto` (padrão) tenta CUDA e faz fallback CPU;
  `--device cpu` força CPU; `--device cuda` erro se não houver CUDA.
- **Vulkan:** apenas **detectado** (`vulkan-1.dll`); a execução GPU Vulkan
  ainda não está implementada no motor nativo — o fallback é CPU e isso é
  informado honestamente. Hoje CUDA cobre NVIDIA; AMD/Intel ficam na CPU.
- **Tetos:** o GGUF é recusado se o tamanho do arquivo exceder o teto de RAM
  (`resources.ram_budget_mb`). O teto de VRAM limita o total de pesos
  enviados à GPU (`resources.vram_budget_mb`).
- Amostragem greedy (`--temperature 0`) ou temperatura + top-p com semente.
- Arquiteturas suportadas hoje: **qwen2** e **llama** (sem MoE, sem visão).
- Comandos:
  - `aoryu engine info <modelo.gguf>` — arquitetura, metadados e tipos de tensor.
  - `aoryu engine devices` — mostra CPU/RAM, CUDA (driver + GPU + VRAM), Vulkan
    e os tetos de RAM/VRAM configurados.
  - `aoryu engine run <modelo.gguf> -m "pergunta" [--system ...] [--max-tokens N]
    [--ctx N] [--temperature T] [--top-p P] [--seed N] [--raw] [--threads N]
    [--device auto|cpu|cuda|vulkan]`
- **Bench (Qwen2.5-1.5B Q4_K_M, 12 threads, ctx 256, 12 tokens gerados +
  35 de prompt, RTX 3060 12 GB, build release):**
  - CPU antes da otimização: `3,15 tok/s` efetivos (14,91 s)
  - CPU com kernels AVX2 + cache de tensores: `10,41 tok/s` efetivos
    (4,51 s) — ≈3,3× mais rápido
  - CUDA (auto): `17,21 tok/s` efetivos (2,73 s) — ≈1,65× sobre a CPU
    otimizada; carga com upload dos pesos ≈3,0 s (vs 1,6 s na CPU)
  - Saída greedy idêntica entre CPU e CUDA no teste ("Lisboa", prompt de
    teste com `--temperature 0`).
  - Reproduza: `cargo run --release -p aoryu-engine --example bench -- <gguf> 12 256 12 auto`.
- Limitações honestas: Vulkan só detectado (sem execução); CUDA só no
  Windows nesta versão; kernel CUDA simples (1 bloco por linha, 128
  threads, sem tensor cores/FlashAttention) — dá para acelerar muito mais;
  sem quantizações IQ*/Q2_K/Q3_K/Q5_K, sem batching. Use build **release**
  para o motor: no debug ele é dezenas de vezes mais lento.

Os motores `--engine llama` (llama.cpp) e `--engine strata` (RustingStrata)
continuam existindo como **backends externos opcionais** (por exemplo para
execução Vulkan/HIP ou MoE/VLM, que o motor próprio ainda não cobre). Eles
não são o motor próprio.

## 1. Tetos de recursos (`[resources]` no `config.toml`)

| Chave | Padrão | Efeito |
|---|---|---|
| `max_ram_percent` | `75` | Teto de RAM para inferência = 75% da RAM total. |
| `max_ram_mb` | — | Teto absoluto de RAM em MB (vence a porcentagem). |
| `vram_reserve_mb` | `1024` | VRAM sempre livre (margem de segurança; também `--fit-target`). |
| `max_vram_mb` | — | Teto absoluto de VRAM em MB (limitado pela reserva). |
| `prompt_cache_ram_mb` | `2048` | Cache de prompts em MiB (`-cram` / `--cache-ram`). **Nunca use `-1`** (sem limite). |
| `kv_cache_type` | `q8_0` | KV cache quantizado (`-ctk/-ctv q8_0` ou `--kv q8`): metade da VRAM com perda desprezível. |
| `flash_attention` | `auto` | `-fa` quando o build anuncia. |
| `load_mode` | `auto` | `mmap` quando possível (não dobra o RSS do modelo). |
| `ubatch_size` | — | `-ub` físico opcional. |

Aplicação prática:

- `aoryu models load` calcula `footprint = tamanho_do_arquivo × 1.25` e
  compara com `RAM_teto + VRAM_teto` **antes** de iniciar o processo.
- Threads de CPU são limitadas ao número de núcleos (padrão: núcleos − 1).
- O Strata recebe `--vram-margin`, `--ram-margin` ou `--max-ram` e
  `--cache-ram`; o llama.cpp recebe `-cram`, `-ctk/-ctv`, `-t` e `-lm`.
- `--auto-unload N` (Strata) libera VRAM/RAM após N segundos ocioso.

## 2. Split GPU × CPU (como llama.cpp e Strata fazem)

Pesquisa feita nas documentações oficiais (llama.cpp `tools/server/README`,
`docs/moe-cache.md`, `docs/multi-gpu.md`; RustingStrata `docs/USAGE.md`,
`docs/HOSTING.md`, README):

### llama.cpp

- `-ngl N` / `-ngl auto` / `--n-gpu-layers`: máximo de camadas na VRAM.
  Camadas que não cabem ficam na RAM e são calculadas na CPU.
- `--fit` / `--fit-target MB`: o llama.cpp ajusta o offload para deixar
  `vram_reserve_mb` livre na VRAM.
- `-dev CUDA0` / `-dev Vulkan0` / `--device none`: qual dispositivo usar.
- `-ot PATTERN=DEVICE`, `-cmoe` (`--cpu-moe`), `--n-cpu-moe N`,
  `--moe-cache-mib N`: mantêm os **experts MoE** (a maior parte dos pesos
  desses modelos) no CPU/RAM e deixam atenção/camadas densas na GPU. É o
  mesmo princípio do Strata ("experts que não cabem na VRAM rodam no CPU").
- `-t N`: threads de CPU para as camadas que ficam fora da GPU.
- `-fa` (flash attention), `-ctk/-ctv q8_0` (KV quantizado), `-lm auto`
  (mmap), `-cram MB` (cache de prompts limitado), `-ub N` (batch físico),
  `--spec-draft-model` (decodificação especulativa quando o build suporta).

**Plano do AORYU (`aoryu models load --engine llama`):**

1. Lê o cabeçalho GGUF (camadas, embedding, heads/KV) sem carregar tensores.
2. Calcula `-ngl` por auto-fit (VRAM_teto − KV estimado − buffers) — por
   padrão quando os metadados existem; `--gpu-layers N` força um valor.
3. Escolhe o dispositivo pelo backend: `auto` → `CUDA0` em RTX 2060+,
   `Vulkan0` nas demais GPUs, `--device none` + `-ngl 0` em CPU.
4. Se sobrar camada fora da GPU, define `-t` (núcleos − 1) e deixa o
   restante em RAM via mmap.
5. Passa `-ctk/-ctv`, `-fa`, `-lm`, `-cram`, `--fit-target` quando o build
   anuncia cada flag (`--help` é sondado).
6. Para modelos MoE grandes: `--cpu-moe`, `--n-cpu-moe N`,
   `--moe-cache-mib N` mantêm experts na RAM e preservam VRAM.

### RustingStrata (`--engine strata`)

O AORYU não copia o código do Strata (licença própria — ver
`docs/license-audit.md`); ele é executado como processo gerenciado
(`rustingstrata serve`) com o contrato OpenAI-compatible em `/v1`.

- `--gpu` roda na GPU e manda para CPU/RAM os experts que não cabem na VRAM.
- `--backend cuda|vulkan|hip` escolhe o backend (auto do AORYU: `cuda` em
  RTX 2060+, `vulkan` nas demais GPUs, `--fast-cpu` sem GPU).
- `--threads N` (threads de CPU para experts), `--ctx N` (KV em tokens),
  `--kv q8` (KV quantizado), `--parallel N` (slots simultâneos).
- `--vram-margin MB`, `--ram-margin MB`, `--max-ram MB`, `--cache-ram MB`.
- `--device LIST` e `--split` para múltiplas GPUs; `--auto-unload S`.

O AORYU repassa automaticamente: backend resolvido, threads, contexto
(padrão 8192), KV mapeado (`q8_0` → `q8`), margem de VRAM (reserva),
margem/teto de RAM derivados de `[resources]` e cache de prompts limitado.

## 3. Backends gráficos, CUDA, OpenGL e DLSS (honestidade)

- **CUDA:** usado em NVIDIA Turing+ (RTX 2060, RTX 20/30/40/50, GTX 16xx,
  T4/A10/A100/H100/L4/L40…). A detecção é pelo nome da GPU (`nvidia-smi`).
- **Vulkan:** backend gráfico de inferência do llama.cpp e do Strata para
  AMD/Intel/outras GPUs. O Strata também aceita **HIP/ROCm**.
- **OpenGL:** **não** é backend de inferência no llama.cpp nem no Strata.
  Não anunciamos OpenGL porque não existe caminho de execução real para ele.
- **DLSS:** é upscaling de imagem para gráficos, **não** se aplica a
  inferência de LLM/tokens. Em RTX 2060+ o ganho real vem de CUDA + KV
  quantizado + flash attention + experts MoE no CPU + decodificação
  especulativa (`--spec-draft-model`), não de DLSS.

## 4. Anti-vazamento e uso excessivo de memória (TUI/CLI)

- **TUI:** até 300 mensagens, 500 linhas de log, 24 000 caracteres de texto
  vivo, 12 000 de pensamento, 60 atividades de ferramenta, diff de até
  120 000 caracteres, 300 linhas de `git status`. Streaming mantém apenas a
  cauda (descarta o excedente).
- **Runner de tasks:** ferramentas truncam saída em 20 000 caracteres;
  histórico da task mantém system + últimas 60 mensagens; máximo de 20
  etapas; histórico é descartado ao terminar a task.
- **Eventos UI:** a TUI drena no máximo 2 000 eventos por frame; a fila de
  tasks é limitada pelo usuário e limpa com `/queue clear`.
- **Processos:** `unload` faz kill + wait; `stop-all` encerra todos; o PID
  persistido permite descarregar após reiniciar o CLI; a thread da TUI
  encerra o runtime no `Shutdown`.
- **Regra para novas features:** todo buffer novo precisa de limite
  explícito e todo recurso (processo, handle, thread) precisa de caminho de
  encerramento.

## 5. Checklist de verificação

- `cargo test -p aoryu-runtime -p aoryu-tui` (detecção GPU/backend, auto-fit,
  mapeamento KV, fila/steer/buffers da TUI).
- `aoryu models load <arquivo.gguf> --engine llama` — o plano impresso mostra
  `backend`, `device`, `ngl`, `threads`, `kv`, `ramTeto`, `vramTeto`.
  Se recusado, ajuste `[resources]` ou use `--force` de forma consciente.
- `aoryu models load <arquivo.gguf> --engine strata --backend auto` — plano
  mostra backend resolvido, threads, ctx, kv, margens e tetos.
