#!/usr/bin/env python3
"""Expande prompts de destilacao PT (Fase 2) de forma deterministica.

Gera datasets/distill-prompts-pt-v2.jsonl (~160 prompts): matematica com
numeros variados, tarefas de codigo (Python/Rust), explicacoes de conceitos
de ML/quantizacao/hardware, traducao EN->PT e perguntas gerais em PT.
O teacher Qwen3.5-9B responde cada um (distill_teacher.py, retomavel).
"""
import json, random
from pathlib import Path

rng = random.Random(1234)
OUT = Path(__file__).parent / "datasets" / "distill-prompts-pt-v2.jsonl"
rows = []

def add(prompt, cat):
    rows.append({"prompt": prompt, "cat": cat})

# matematica (numeros gerados)
for _ in range(36):
    a, b = rng.randint(12, 980), rng.randint(3, 240)
    kind = rng.choice(["mul", "pct", "vel", "area", "regra"])
    if kind == "mul":
        add(f"Calcule {a} x {b} mostrando o raciocinio em 2 linhas e o resultado final.", "math")
    elif kind == "pct":
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 75])
        add(f"Um produto custa R$ {a} e recebe desconto de {p}%. Qual e o preco final? Mostre a conta.", "math")
    elif kind == "vel":
        t = rng.randint(2, 9)
        add(f"Um carro percorre {a} km em {t} horas. Qual a velocidade media? E quanto percorre em {t+3} horas a essa velocidade?", "math")
    elif kind == "area":
        w, h = rng.randint(3, 40), rng.randint(3, 40)
        add(f"Calcule a area e o perimetro de um retangulo de {w} m por {h} m.", "math")
    else:
        add(f"Resolva: se 5 workers produzem {a} pecas por dia, quantas pecas {5+rng.randint(1,8)} workers produzem por dia no mesmo ritmo? Explique a regra de tres.", "math")

# codigo Python
py_topics = [
    "ler um JSONL linha a linha e contar quantas linhas validas existem",
    "implementar busca binaria em uma lista ordenada",
    "calcular o fatorial com memoizacao",
    "mesclar dois dicionarios somando valores de chaves iguais",
    "validar se uma string e palindromo ignorando maiusculas e espacos",
    "agrupar uma lista de tuplas (chave, valor) somando os valores por chave",
    "gerar os n primeiros numeros primos com o Crivo de Eratosthenes",
    "implementar uma fila com duas pilhas",
    "converter graus Celsius para Fahrenheit para uma lista",
    "encontrar o maior subarray de soma continua (Kadane)",
    "remover duplicatas de uma lista preservando a ordem",
    "calcular a mediana de uma lista sem usar estatisticas prontas",
    "intercalar duas listas alternando elementos",
    "contar ocorrencias de cada palavra em um texto",
    "implementar quicksort recursivo com pivot mediano",
]
for t in py_topics:
    add(f"Escreva uma funcao Python curta e correta para {t}. Inclua apenas codigo e um comentario de uma linha.", "codigo-py")

# codigo Rust
rs_topics = [
    "somar todos os elementos de um Vec<i32> e retornar i32",
    "contar linhas de um arquivo texto usando std::fs",
    "implementar uma struct Contador com metodos incrementar e valor",
    "mapear um Vec<String> para maiusculas com iteradores",
    "encontrar o maximo em um slice &[f32] tratando vazio",
    "ler um arquivo linha a linha e imprimir as 10 primeiras linhas",
]
for t in rs_topics:
    add(f"Escreva codigo Rust (edition 2021) curto para {t}.", "codigo-rust")

# conceitos ML / quantizacao / hardware
concepts = [
    "o que e um tensor e como ele se difere de um vetor e de uma matriz em modelos de linguagem",
    "por que a inferencia de LLMs e limitada por largura de banda de memoria e nao por FLOPs",
    "a diferenca entre FP32, BF16, FP16 e INT8 para pesos de redes neurais",
    "como o escalonamento por bloco (block scale) funciona em quantizacao como Q8_0",
    "o que e o RoPE e por que ele permite extrapolar contexto",
    "a diferenca entre atencao com softmax e atencao linear recorrente (GatedDeltaNet)",
    "o que e uma funcao de roteamento (router) em Mixture of Experts e o problema do balanceamento de carga",
    "por que embeddings de vocabulario grande (248k tokens) pesam tanto em um modelo de 9B",
    "o que e perplexidade e como comparar quantizacoes com ela",
    "a diferenca entre destilacao de conhecimento e fine-tuning supervisionado comum",
    "por que LoRA congela os pesos base e treina adaptadores de baixo posto",
    "o que e gradient checkpointing e quanto de memoria ele economiza",
    "como o KV cache cresce com o tamanho do contexto e por que ele e F32 nesta implementacao",
    "o que e um GGUF por dentro: magic, metadados KV,-descritores de tensor e dados alinhados",
    "por que Q6_K e quase sem perda enquanto Q2_K degrada muito a qualidade",
    "o que significa 'bits por peso' (bpw) e como converter bpw em tamanho de arquivo",
    "a diferenca entre modelo denso e MoE em bytes lidos por token de geracao",
    "o que e MTP (multi-token prediction) e para que serve em inferencia",
    "por que a temperatura zero (greedy) e usada em benchmarks de consistencia",
    "como imatriz (calibracao) melhora quantizacao de baixo bit",
]
for c in concepts:
    add(f"Explique em portugues, de forma precisa e com no maximo 6 frases: {c}.", "conceitos")

# traducao EN->PT
sents = [
    "The weights never leave quantized form; each block is decoded on the fly.",
    "A constant-size recurrent state replaces the growing KV cache.",
    "Only eight experts are active for each token.",
    "Memory bandwidth, not compute, bounds token generation speed.",
    "The student model must fit entirely in two gigabytes of VRAM.",
    "Quantization aware scoring picks the scale that minimizes reconstruction error.",
    "Distillation transfers behavior without copying the teacher architecture.",
    "Low rank adapters keep training affordable on a single GPU.",
]
for s in sents:
    add(f"Traduza para o portugues brasileiro e explique em uma frase: \"{s}\"", "traducao")

# perguntas gerais PT
general = [
    "Quais sao as vantagens e desvantagens de rodar um LLM localmente versus uma API na nuvem?",
    "Como voce explicaria um token para alguem que nunca programou?",
    "Escreva um email curto e profissional pedindo revisao de um pull request em ate amanha.",
    "Resuma a diferenca entre compilacao AOT e JIT usando um exemplo de jogos.",
    "Liste 5 criterios para escolher entre dois modelos locais de linguagem para programacao.",
    "Explique o que faz um sistema de agentes com ferramentas (tool calling) passo a passo.",
    "Como voce depuraria um erro de 'tensor ausente' em um arquivo GGUF? Liste os passos.",
    "Descreva um plano de testes para validar um quantizador novo de GGUF.",
]
for g in general:
    add(g, "geral")

# dedup mantendo ordem
seen, uniq = set(), []
for r in rows:
    if r["prompt"] not in seen:
        seen.add(r["prompt"]); uniq.append(r)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    for r in uniq:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"OK {len(uniq)} prompts -> {OUT}")
