# TODO — AORYU: LLM própria + Motor próprio

> Objetivo: criar e treinar uma LLM própria do Aoryu, rodando no motor próprio (Aoryu Engine), com capacidade de **visão**, **thinking (raciocínio)**, **busca web** e **tools/function calling**.

Status legend: `[ ]` pendente · `[~]` em andamento · `[x]` feito · `[!]` bloqueado

---

## 0. Base atual (inventário)
- [x] Motor nativo `aoryu-engine` (Rust): GGUF, BPE, forward transformer CPU, GQA/RoPE/SwiGLU, KV cache, geração incremental.
- [x] Runtime local `aoryu-runtime`: gerencia llama.cpp/Strata (GPU/backends externos) com API OpenAI-compatible.
- [x] Providers locais conectados (llama.cpp e Strata) em portas diferentes.
- [x] Agent loop com tool calling, permissões, sessões, MCP.
- [x] Tool `web_search` no agente (busca web via DDG/endpoint configurável; requer `allow_external_network=true`).
- [x] Tool `web_search` com provider configurável (`AORYU_WEB_SEARCH_PROVIDER=ddg|searxng|custom`, `AORYU_SEARXNG_URL`, `AORYU_WEB_SEARCH_URL`) + parse JSON (searxng/custom).
- [~] Visão: scaffolding de tipos (`ImageInput`, `ChatMessage.images`) no core (sem inferência multimodal no engine ainda).
- [ ] Motor Aoryu com suporte a tool-calling/thinking/visão nativos.

## 1. Especificação do modelo Aoryu (formato)
- [x] Criar `docs/AORYU_MODEL_SPEC.md` (spec inicial).
- [ ] Definir chat template Aoryu (system/user/assistant/tool).
- [ ] Definir formato de **tool call** (JSON estruturado, tokens especiais, parse robusto).
- [ ] Definir formato de **thinking** (`<think>...</think>` ou canal de reasoning) + política de exibição.
- [ ] Definir formato de **citação/fonte web** (resultado de busca -> contexto -> resposta com fontes).
- [ ] Definir formato multimodal (mensagem com imagem, placeholders `<image>`, metadados).
- [ ] Definir metadados GGUF/custom para capacidades (`aoryu.tools`, `aoryu.thinking`, `aoryu.vision`).
- [ ] Versionar spec (`aoryu-model-spec v0.1`).

## 2. Motor Aoryu (inferência própria)
### 2.1 Núcleo
- [x] Carregar GGUF + tokenizer BPE + forward CPU.
- [ ] Suporte a arquiteturas adicionais (Llama/Qwen/Mistral/Gemma/Phi variantes).
- [ ] Sampler completo (temperature, top-p, top-k, min-p, repetition penalty, stop sequences).
- [ ] Streaming token-by-token (SSE/API local).
- [ ] Batching/concorrência segura.
- [ ] KV cache paginado / gerenciamento de contexto longo.
- [ ] Quantizações no engine (Q4/Q8/K-quants) com desempenho.
- [ ] GPU backend (CUDA primeiro; depois Vulkan/ROCm/Metal conforme viável).

### 2.2 Thinking
- [ ] Modo de reasoning: capturar canal `thinking` separado do `content`.
- [ ] Config `reasoning_effort`/budget (max tokens de pensamento).
- [ ] Parser de `<think>...</think>` no stream.
- [ ] Não vazar thinking para resposta final por padrão (configurável).

### 2.3 Tools / function calling
- [ ] Parser nativo de tool calls no output do modelo (JSON/function schema).
- [ ] Validação de argumentos contra schema da tool.
- [ ] Modo "tool_choice" (auto/none/required).
- [ ] Reparo de JSON malformado (best-effort seguro).
- [ ] Compatibilidade com loop do `aoryu-agent`.

### 2.4 Visão
- [ ] Input de imagem no engine (bytes/path/base64 -> tensor).
- [ ] Encoder de visão (CLIP/SigLIP/ViT) ou integração de projector multimodal.
- [ ] Modelo multimodal: combinar embeddings de imagem + texto.
- [ ] Suporte GGUF/weights para parte visual.
- [ ] Testes com prompt imagem+texto.

## 3. Agente/Runtime (capacidades de produto)
- [x] Tool `web_search` básica (DDG/endpoint custom).
- [x] Tool `web_search` com providers configuráveis: `AORYU_WEB_SEARCH_PROVIDER=ddg|searxng|custom` (`searxng` usa `AORYU_SEARXNG_URL`; `custom` usa `AORYU_WEB_SEARCH_URL`; parse JSON title/url/content).
- [ ] Tool `web_fetch`/leitor de página com extração limpa (já existe `http_get`; melhorar).
- [~] Visão scaffolding: `ImageInput` + `ChatMessage.images`/`ChatRequest.images` (compatível; sem pipeline de visão no runtime/engine).
- [ ] Tool `vision_describe`/input de imagem no chat (anexo imagem fim-a-fim).
- [ ] Política de fontes/citações quando usar web search.
- [ ] "Thinking mode" no REPL/daemon (`/thinking` já existe; integrar fim-a-fim no motor Aoryu).
- [ ] Sandbox e aprovação para tools de rede/risco (já existe base).

## 4. Treino (Aoryu Train / Model Studio)
- [x] Criar crate `crates/aoryu-train` (esqueleto).
- [ ] CLI `aoryu train ...` (init/dataset/tokenizer/sft/lora/eval/export).
- [ ] Formato de dataset JSONL (chat, tool calls, thinking, vision).
- [ ] Pipeline de dados: limpar, deduplicar, split train/eval.
- [ ] Tokenizer: treinar BPE/SentencePiece ou reaproveitar base.
- [ ] Fine-tune LoRA/QLoRA (base open-weight) — caminho mais rápido.
- [ ] SFT para tool calling + thinking + PT-BR.
- [ ] DPO/preference tuning (qualidade/respostas seguras).
- [ ] Avaliação: perplexidade, tool-call accuracy, reasoning, visão, segurança.
- [ ] Exportar para GGUF/safetensors + card do modelo.
- [ ] Registro local de modelos treinados (`~/.config/aoryu/models/`).

## 5. Dados de treino (qualidade)
- [ ] Dataset de instrução PT-BR/EN.
- [ ] Dataset de tool calling (schemas reais do Aoryu).
- [ ] Dataset de web search (pergunta -> busca -> síntese com fontes).
- [ ] Dataset de reasoning/thinking (CoT supervisionado).
- [ ] Dataset multimodal (imagem + pergunta + resposta).
- [ ] Filtros de privacidade/segurança/licença.

## 6. Avaliação e segurança
- [ ] Benchmark interno (tools, reasoning, visão, PT-BR).
- [ ] Testes de prompt injection em tool/web results.
- [ ] Limites de custo/tempo/rede para web search.
- [ ] Red-team básico (conteúdo inseguro, vazamento de segredos).

## 7. Produto/UX
- [ ] Comando `aoryu model create` (wizard).
- [ ] Comando `aoryu train ...` / `aoryu studio`.
- [ ] UI para treinar/avaliar/testar modelo.
- [ ] Selecionar "Aoryu Local Model" no chat.
- [ ] Mostrar thinking separado na UI.

## 8. Próximos passos imediatos (começar agora)
- [x] Criar este TODO.
- [x] Criar spec inicial do modelo.
- [x] Criar esqueleto `aoryu-train`.
- [x] Implementar `web_search` com providers configuráveis (ddg/searxng/custom + parse JSON).
- [~] Scaffolding de visão em tipos (ImageInput/ChatRequest/ChatMessage); falta pipeline real.
- [ ] Implementar parser de tool call/thinking no `aoryu-engine`.
- [ ] Implementar `aoryu train init` + dataset JSONL de exemplo.
- [ ] Definir primeira base open-weight para fine-tune (pequena).
- [ ] Treinar LoRA piloto (tool calling + thinking).
