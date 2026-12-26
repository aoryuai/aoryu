# AORYU Model Spec (v0.1 - rascunho)

Especificação inicial para modelos próprios do Aoryu (treino + inferência no motor Aoryu).

## 1. Objetivos
O modelo Aoryu deve suportar:
- Chat PT-BR/EN
- Tool/function calling
- Thinking (raciocínio controlado)
- Web search (via tool)
- Visão (imagem + texto) — fase multimodal

## 2. Formato de mensagem (chat)

Papéis: `system`, `user`, `assistant`, `tool`.

Exemplo:
```json
[
  {"role":"system","content":"Você é o Aoryu."},
  {"role":"user","content":"Qual a cotação do dólar hoje? Pesquise na web."}
]
```

## 3. Tool calling

### Requisição (para o modelo)
O runtime fornece ferramentas com schema JSON:
```json
{
  "name": "web_search",
  "description": "Busca na web",
  "parameters": {"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}
}
```

### Resposta do modelo (tool call)
Formato preferido (JSON estrito):
```json
{"type":"tool_call","name":"web_search","arguments":{"query":"cotação dólar hoje"}}
```

Também aceitar formato OpenAI-like normalizado pelo runtime:
```json
{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"cotação dólar hoje\"}"}}]}
```

### Resultado da tool (volta ao modelo)
```json
{"role":"tool","name":"web_search","content":"Resultados..."}
```

## 4. Thinking (raciocínio)

O modelo pode emitir raciocínio em canal separado.

Formato interno recomendado:
```text
<think>
...raciocínio...
</think>
...resposta final...
```

Regras:
- O runtime pode ocultar `<think>` do usuário por padrão.
- O `thinking` pode ser limitado por budget/config.
- O runtime registra métricas (tokens de reasoning) sem vazar conteúdo sensível por padrão.

## 5. Web search

Web search é uma **tool**, não fato embutido no peso.
Fluxo:
1. Usuário pede informação atual.
2. Modelo chama `web_search`.
3. Runtime executa busca (DDG/SearxNG/Brave/custom).
4. Modelo recebe resultados.
5. Modelo responde com síntese e fontes.

## 6. Visão (multimodal)

Mensagem com imagem:
```json
{
  "role":"user",
  "content":[
    {"type":"text","text":"O que tem nesta imagem?"},
    {"type":"image","image_url":"file://.../foto.png"}
  ]
}
```

Requisitos de engine:
- carregar imagem
- encoder/projetor visual
- injetar embeddings visuais no contexto

## 7. Treino (dataset)

JSONL por linha:
```json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}],"tools":[],"thinking":"...","images":[]}
```

Tipos de amostras:
- SFT chat
- Tool calling (com tool result)
- Thinking supervisionado
- Web search com fontes
- Visão (imagem+texto)

## 8. Exportação

- Pesos: safetensors (treino) -> GGUF (inferência local) quando possível.
- Metadados: nome, versão, capacidades, template, licença/dados.
- Compatibilidade alvo: Aoryu Engine, llama.cpp, Strata (quando formato suportar).
