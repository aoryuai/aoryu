# Plano de performance — Loyal 6 GB no AORYU + RTX 3060 12 GB

## Resposta curta sobre “mais de 1.000 tok/s”

É preciso separar duas coisas que costumam ser misturadas sob o mesmo nome “tok/s”:

- **Prefill** é processar o prompt já escrito. Isso roda em lote, como matriz grande, e pode passar de 1.000 tok/s numa RTX 3060 com kernels bem otimizados.
- **Decode** é gerar token por token. A cada token o processador precisa reler praticamente todos os pesos do modelo na VRAM. Esse limite é físico e não depende de código.

O Loyal tem 6.163.839.520 bytes de pesos. A RTX 3060 de 12 GB tem cerca de 360 GB/s de banda de memória. Logo, o teto teórico de decode é 360 ÷ 6,16 ≈ **58 tokens por segundo**, mesmo com 100% de aproveitamento da banda. Na prática, com qualquer implementação real, o esperado é **35 a 50 tok/s**. Para passar de 1.000 tok/s em decode seriam necessários mais de 6 TB/s de banda — nenhuma GPU de consumo atual chega perto disso para um modelo de 27 bilhões de parâmetros. Portanto, a certeza honesta é: **decode acima de 1.000 tok/s numa 3060 é impossível**; o que dá para garantir é chegar perto do teto de ~58 tok/s, ou seja, perto do desempenho do llama.cpp.

## Medições reais já feitas neste sandbox

| Caminho | Prefill | Decode | Observação |
| --- | --- | --- | --- |
| AORYU atual, CPU do sandbox | 0,118 tok/s | 0,119 tok/s | 26 tokens de prompt em 220,9 s; 4 tokens gerados em 33,6 s |
| llama.cpp oficial com patch Prism, mesmo sandbox | 2,3 tok/s | 1,9 tok/s | gerou texto coerente; referência de paridade |
| AORYU atual numa RTX 3060 | ~0,1–0,5 tok/s | ~0,1–0,5 tok/s | hoje os 400 tensores Prism são forçados em CPU e TQ1_0/Q2_K/Q3_K não têm kernel CUDA no AORYU |

## Estimativa para a RTX 3060 depois do port completo

| Cenário | Prefill | Decode | Leitura de uma task de 2.000 tokens |
| --- | --- | --- | --- |
| Port GPU completo, sem speculative | 600–1.200 tok/s | 35–50 tok/s | cerca de 40–60 s de geração |
| Port completo + speculative/ngram bem aceito | 600–1.200 tok/s | 50–90 tok/s efetivos | cerca de 25–45 s, depende da aceitação do draft |
| Meta de 1.000 tok/s em decode | — | impossível no hardware | exigiria >6 TB/s de banda de memória |

## O que implementar, espelhando o llama.cpp atual

A primeira fase fecha a diferença de CPU, que hoje está cerca de 16 vezes atrás do llama.cpp no mesmo hardware. Isso significa pool de threads persistente em vez de criar threads a cada multiplicação, dequantização fundida ao produto escalar com SIMD (NEON no ARM e AVX no x86), e atenção/GDN sem alocações por token. A meta dessa fase é igualar os ~1,9 tok/s do llama.cpp no sandbox e dar 3–6 tok/s numa CPU de desktop comum.

A segunda fase é o ganho grande, na GPU. Ela exige kernel CUDA de GEMV/GEMM para TQ1_0, Q2_K e Q3_K mantendo os pesos quantizados na VRAM (nunca desquantizar para FP16, pois o modelo viraria ~54 GB e não caberia), a transformada Prism de sinais e Hadamard fundida na ativação dentro da GPU, o kernel GDN fundido (conv1d, SiLU, norma L2 e regra delta) e atenção com FlashAttention e RoPE IMROPE fundidos. É essa fase que leva o decode para a faixa de 35–50 tok/s e o prefill para centenas ou mais de mil tok/s.

A terceira fase traz as tecnologias recentes de serving: batch contínuo no servidor, cache KV quantizado e paginado, grafos CUDA para reduzir custo de lançamento, e speculative decoding com draft ou n-grama. O MTP/NextN só entra se a camada extra do modelo for obtida, porque o GGUF atual traz 64 das 65 camadas declaradas e roda sem ela.

## Riscos e como validar

O sandbox atual não tem GPU, então os kernels CUDA só podem ser validados de verdade na sua RTX 3060. Cada kernel novo precisa ser comparado numericamente com a referência em CPU que já gera texto coerente, e o bench oficial do engine (`bench` com `--pp` e `--tg`) é o critério de aceitação: prefill e decode reportados separadamente, nunca um número único misturado. Sem essa validação, qualquer promessa de velocidade seria chute.

## Conclusão

Dá para implementar tudo isso e buscar paridade com o llama.cpp, incluindo as tecnologias novas. O que não dá para prometer com honestidade é decode acima de 1.000 tok/s numa 3060: o teto físico é ~58 tok/s. Se a sua meta de 1.000 tok/s for o prefill, ela é plausível; se for a geração token a token, o alvo correto é 35–50 tok/s reais, com speculative podendo passar um pouco disso em textos previsíveis.
