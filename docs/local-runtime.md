# Runtime Manager — modelos locais (§14)

## Detecção e descoberta

```powershell
aoryu models scan      # runtimes respondendo + arquivos .gguf/.safetensors
aoryu models status    # saúde + processos gerenciados
aoryu doctor           # inclui sondagem de runtimes locais
```

Backends com API documentada: Ollama (`/api/tags`, `/api/version`),
llama.cpp/LM Studio/vLLM/SGLang/LocalAI (`/v1/models`). A sondagem é apenas
em localhost nas portas padrão. Diretórios varridos: `[models]
local_model_dirs` do config, `~/.ollama/models`, `~/.lmstudio/models`,
`~/models` e `$AORYU_MODEL_DIRS` — nunca o disco inteiro.

O **Strata** fica como adaptador honesto sem endpoints inventados: sua
`list_models` retorna erro explicando que aguarda API/CLI documentada da
versão instalada (ver `crates/aoryu-runtime/src/backends.rs`).

## Carregar/descarregar

```powershell
aoryu models load C:\modelos\qwen.gguf --port 8080            # background (padrão)
aoryu models load C:\modelos\qwen.gguf --foreground           # acopla ao terminal
aoryu models load C:\modelos\qwen.gguf --gpu-layers 99 --ctx-size 8192 --parallel 2
aoryu models restart llama-8080
aoryu models unload llama-8080
aoryu models stop-all
```

### Pedido de inferência (detalhes completos)

- Split GPU/CPU e regras de produção (tetos de RAM/VRAM, auto-fit, MoE no
  CPU, CUDA/Vulkan, limites da TUI): ver
  [`docs/engine-and-resources.md`](engine-and-resources.md).

Flags de runtime: `--gpu-layers/-ngl`, `--ctx-size/-c`, `--threads/-t`,
`--parallel/-np` (slots concorrentes do llama-server). Antes de carregar, o
CLI imprime a estimativa de cabimento (tamanho ×1.2 vs VRAM utilizável/RAM).

`load` usa `llama-server` como processo gerenciado: registra PID, porta,
endpoint, comando completo (programa+args, para `restart`) e log em
`data/logs/runtimes/<id>.log`. O registro persiste em
`data/processes.json` e é recuperado na próxima sessão
(`ProcessManager::recover`). Encerrar a TUI/CLI **não** mata o runtime em
background. Nenhum serviço do Windows é instalado automaticamente.

Estimativa de cabimento (`estimate_fit`): pesos × 1.2 (overhead/KV) contra
VRAM utilizável (reserva configurável) ou RAM total — nunca assume a VRAM
inteira livre. Hardware de referência: RTX 3060 12GB · Ryzen 5 5600G · 24GB.
