#!/usr/bin/env python3
"""Fase 2 (destilacao): gera respostas do teacher Qwen3.5-9B p/ treinar o aluno.

Fonte do teacher: pesos HF oficiais Qwen/Qwen3.5-9B (mesmo modelo do GGUF
extraido com `aoryu engine inspect`) via transformers com offload CPU/GPU -
SEM llama.cpp/Strata. Continuavel: prompts ja respondidos sao pulados.

Uso:
  python distill_teacher.py --prompts datasets/distill-prompts-pt.jsonl --limit 20
Saida: datasets/distill-qwen35-9b-pt.jsonl no formato messages[] do AORYU.
"""
import argparse, json, time
from pathlib import Path


def load_done(out_path):
    done = set()
    if Path(out_path).exists():
        for line in Path(out_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.add(row["messages"][0]["content"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="datasets/distill-prompts-pt.jsonl")
    ap.add_argument("--out", default="datasets/distill-qwen35-9b-pt.jsonl")
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--limit", type=int, default=0, help="0 = todos")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--system", default="Voce e um assistente util e preciso. Responda em portugues brasileiro, direto e correto.")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    prompts = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    done = load_done(args.out)
    todo = [p for p in prompts if p["prompt"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"Prompts: {len(prompts)} | ja feitos: {len(done)} | a gerar: {len(todo)}", flush=True)
    if not todo:
        return

    print("Carregando teacher (bf16, offload CPU/GPU)...", flush=True)
    processor = AutoProcessor.from_pretrained(args.teacher, trust_remote_code=True)
    try:
        ModelCls = AutoModelForImageTextToText
    except Exception:
        from transformers import AutoModelForCausalLM as ModelCls
    model = ModelCls.from_pretrained(
        args.teacher, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory={0: "10GiB", "cpu": "20GiB"},
    )
    model.eval()
    print(f"Teacher device_map ok. GPU: {torch.cuda.get_device_name(0)}", flush=True)

    out_f = open(args.out, "a", encoding="utf-8")
    for i, p in enumerate(todo):
        msgs = [{"role": "system", "content": args.system},
                {"role": "user", "content": p["prompt"]}]
        try:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], return_tensors="pt")
        inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=True,
                                   temperature=0.7, top_p=0.9, pad_token_id=processor.tokenizer.eos_token_id)
        new_ids = gen[0][inputs["input_ids"].shape[1]:]
        ans = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        dt = time.time() - t0
        row = {"messages": [{"role": "user", "content": p["prompt"]},
                            {"role": "assistant", "content": ans}],
               "meta": {"source": "teacher-qwen3.5-9b-distill", "cat": p.get("cat", ""), "secs": round(dt, 1)}}
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()
        print(f"[{i+1}/{len(todo)}] {len(new_ids)} tok em {dt:.1f}s | {ans[:90]!r}", flush=True)
    out_f.close()
    print("OK ->", args.out)


if __name__ == "__main__":
    main()
