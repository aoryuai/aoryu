# AORYU vs llama.cpp vs Strata — onde estamos (2026-12-29)

> Correção: o engine citado é **Strata** (não "Strada") — fork especializado em MoE gigante
> (Qwen3.8-Flash-Next 125B, Qwen3.6-35B-A3B, Hy4-Flash, Inkling 2 Mini) p/ GPU de 12 GB.
> Fontes: atomic.chat (nov/2026), carteakey.dev (dez/2026), discussão #15013 do llama.cpp.

## Tese em 1 frase
- **llama.cpp** = motor geral, maduro, rápido em modelo denso que cabe na VRAM.
- **Strata** = motor sobre-ajustado p/ MoE que NÃO cabe na VRAM (cache de experts GPU+CPU+SSD).
- **AORYU** = CLI/TUI completa + motor Rust próprio; no Loyal (denso, 6,16 GB, cabe na 3060)
  compete com o llama.cpp — o Strata nem roda esse modelo (só 4 famílias MoE).

## Percentuais (cobertura de recursos p/ rodar o Loyal na RTX 3060)
| Dimensão | llama.cpp | Strata | AORYU hoje | AORYU após DLL validada |
|---|---|---|---|---|
| Kernels quant (TQ1/Q2/Q3/K/legados) | 100% | n/a (MoE próprio) | ~85% (código pronto, sem validar na GPU) | ~90% |
| Prefill (pp) | 100% (ref.) | ~1800 tok/s* | ~30-50% estimado | 70-90% (tiles) |
| Decode (tg) denso cabe VRAM | 100% (ref.) | n/a | ~40% estimado | 80-95% |
| MoE que não cabe na VRAM | ~60% (cache LRU) | 100% (2-3x) | 0% | 0% (fora do escopo Loyal) |
| FlashAttention real | 100% | parcial | ~30% (attn_decode simples) | 30% (pendente) |
| CLI/TUI/agentes/MCP/serve | CLI básica | via Atomic Chat | 100%+ (nosso forte) | 100%+ |
| Cobertura de arquiteturas | 100% (dezenas) | 4 famílias | ~40% (qwen2/3/35, llama, gemma...) | ~40% |

*Strata ~1.800 tok/s prefill medido em Qwen3.8 (MoE 125B) numa RTX 4070 — modelo diferente, não comparável direto.

## Números âncora (mesma GPU/modelo quando possível)
- Strata vs llama.cpp (mesmo GGUF, RTX 4070 12 GB): 1,6–2,3× sem atalhos de roteamento;
  3,8× no Inkling 2 Mini (53,6 vs 14,1 tok/s); até 229,8 tok/s com IQ3_XXS + speculative.
- llama.cpp CUDA (scoreboard): RTX 3080 10 GB ~5.570 pp / ~140 tg (Llama2 7B Q4_0, FA).
  RTX 3060 12 GB fica perto disso em pp; tg limitado por banda (360 GB/s).
- Loyal 6,16 GB na 3060: teto teórico decode ~58 tok/s; alvo prático 35–50 tok/s.
  Prefill >1.000 tok/s é a meta realista (tiles).

## Veredito honesto
- **Contra o llama.cpp no Loyal denso:** estamos a ~60-70% HOJE (código pronto, falta validar na GPU)
  e a ~85-90% DEPOIS da DLL compilada. Passar exige: FlashAttention de verdade + GEMV/MMVQ tunado
  + CUDA graphs + KV quantizado. Sem isso, empate técnico é o teto realista.
- **Contra o Strata:** em MoE gigante que não cabe na VRAM, ele ganha por 2-3× e nós temos 0%.
  Mas ele NÃO roda o Loyal. Se o seu alvo é o Loyal na 3060, o Strata não é concorrente — é outro jogo.
- **Onde o AORYU já ganha dos dois:** CLI/TUI completa estilo opencode/claude (agentes visíveis,
  sessões, MCP pela UI, serve OpenAI-compatível). Nenhum dos dois tem isso.

## Plano p/ passar os dois (ordem de impacto)
1. Compilar DLL na 3060 + paridade CPU/GPU + bench pp/tg (destrava tudo).
2. FlashAttention real (tile + online softmax) p/ prefill longo e decode c/ contexto grande.
3. MMVQ/GEMV tunado por formato (warp shape por tipo) + CUDA graphs (tira overhead de launch).
4. KV cache q8_0/f16 seletivo + paginação (menos VRAM, contexto maior).
5. (Opcional, p/ vencer o Strata no jogo dele) cache de experts MoE GPU+CPU — só faz sentido
   se você quiser rodar MoE 35B+ que não cabe na VRAM; p/ o Loyal é irrelevante.

Sem commit/push. GGUF fora de ZIPs.
