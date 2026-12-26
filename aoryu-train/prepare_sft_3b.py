#!/usr/bin/env python3
"""Prepara datasets/sft-3b-hybrid.jsonl (Fase 1 hibrida do aluno 3B).

Fontes (streaming, sem baixar o dataset inteiro):
  - EN: HuggingFaceTB/smoltalk (smol-magpie-ultra) - mensagens user/assistant
  - PT-matematica: rhaymison/orca-math-portuguese-64k (question/answer)
  - PT-instrucao: paulofinardi/OIG_small_chip2_portuguese_brasil (user/chip2)

Saida: JSONL {"messages":[{role,content}...], "meta":{"source": ...}}
compativel com train_lora.py (formato messages[].content).
"""
import json, random
from pathlib import Path
from datasets import load_dataset

OUT = Path(__file__).parent / "datasets" / "sft-3b-hybrid.jsonl"
random.seed(42)

def ok_text(s, maxlen):
    return isinstance(s, str) and 0 < len(s.strip()) <= maxlen and "http" not in s

def take_en(n):
    ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train", streaming=True)
    out = []
    for row in ds:
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            continue
        if row.get("conversation_tokens", 0) > 900:
            continue
        total = sum(len(m.get("content", "")) for m in msgs)
        if total > 5000 or any(not ok_text(m.get("content", ""), 4500) for m in msgs):
            continue
        out.append({"messages": [{"role": m["role"], "content": m["content"]} for m in msgs],
                    "meta": {"source": "smoltalk-magpie-ultra"}})
        if len(out) >= n:
            break
    return out

def take_orca_pt(n):
    ds = load_dataset("rhaymison/orca-math-portuguese-64k", split="train", streaming=True)
    out = []
    for row in ds:
        q, a = row.get("question", ""), row.get("answer", "")
        if not (ok_text(q, 1500) and ok_text(a, 1500)):
            continue
        out.append({"messages": [{"role": "user", "content": q.strip()},
                                  {"role": "assistant", "content": a.strip()}],
                    "meta": {"source": "orca-math-pt"}})
        if len(out) >= n:
            break
    return out

def take_oig_pt(n):
    ds = load_dataset("paulofinardi/OIG_small_chip2_portuguese_brasil", split="train", streaming=True)
    out = []
    for row in ds:
        q, a = row.get("user", ""), row.get("chip2", "")
        if not (ok_text(q, 1200) and ok_text(a, 2500)):
            continue
        out.append({"messages": [{"role": "user", "content": q.strip()},
                                  {"role": "assistant", "content": a.strip()}],
                    "meta": {"source": "oig-pt-br"}})
        if len(out) >= n:
            break
    return out

def main():
    rows = []
    for label, fn, n in [("smoltalk-magpie-ultra", take_en, 6000),
                         ("orca-math-pt", take_orca_pt, 700),
                         ("oig-pt-br", take_oig_pt, 1300)]:
        got = fn(n)
        print(f"{label}: {len(got)}")
        rows.extend(got)
    random.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"OK {len(rows)} amostras -> {OUT}")

if __name__ == "__main__":
    main()
