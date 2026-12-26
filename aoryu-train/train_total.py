#!/usr/bin/env python3
"""Treinamento TOTAL autônomo do AORYU até o deadline (padrao: amanhã 09:00).

Linha do tempo (cada etapa so roda se couber no tempo que falta, com reserva
para exportar o melhor modelo antes do deadline):
  S1  espera o treino v1 (600 steps) iniciado manualmente terminar
  S2  merge v1 -> GGUF F16 -> quantize nativo Q4_K_M -> benchmark rapido
  S3  treino estendido a partir do merged v1 (dataset hibrido, lr menor)
  S4  destilacao: teacher Qwen3.5-9B (transformers, offload) gera respostas
      PT (113 prompts, retomavel) ate faltar a reserva final
  S5  treino sobre os dados destilados a partir do merged vigente
  S6  (se sobrar >1h) mais um ciclo de treino hibrido com lr menor
  S7  export final (merge -> F16 -> Q4_K_M) + benchmark completo + resumo

Log: runs/total-training.log | Resumo: runs/total-training-SUMMARY.md
Uso: python -u train_total.py [--deadline 2026-12-27T09:00]
"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent.resolve()          # aoryu-train/
REPO = ROOT.parent
AORYU_EXE = REPO / "target" / "release" / "aoryu.exe"
LOG_PATH = ROOT / "runs" / "total-training.log"
PY = sys.executable
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
       "TOKENIZERS_PARALLELISM": "false"}
SEC_PER_STEP = 6.5  # medido na v1 (~5.8s) com margem
FINAL_RESERVE = 2700  # 45min p/ export final + benchmark


def now():
    return datetime.now()


def log(msg):
    line = f"[{now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def remaining(deadline):
    return (deadline - now()).total_seconds()


def run(cmd, cwd=ROOT, capture=True, timeout=None):
    log("RUN: " + " ".join(str(c) for c in cmd))
    t0 = time.time()
    if capture:
        r = subprocess.run(cmd, cwd=str(cwd), env=ENV, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        tail = "\n".join((r.stdout or "").splitlines()[-6:])
        if tail:
            log("OUT: " + tail.replace("\n", " | ")[:1500])
        if r.returncode != 0:
            log(f"ERRO rc={r.returncode}: {(r.stderr or '')[-1200:]}")
        log(f"duracao {time.time()-t0:.0f}s rc={r.returncode}")
        return r.returncode == 0
    # sem capture: saida vai para o stdout deste processo (treinos longos)
    r = subprocess.run(cmd, cwd=str(cwd), env=ENV, timeout=timeout)
    log(f"duracao {time.time()-t0:.0f}s rc={r.returncode}")
    return r.returncode == 0


def wait_stage1(deadline):
    adapter = ROOT / "runs" / "aoryu-qwen35-3b-v1" / "adapter" / "adapter_config.json"
    log("S1: aguardando treino v1 (600 steps) terminar...")
    while remaining(deadline) > FINAL_RESERVE + 600:
        if adapter.exists():
            # confirma que o processo saiu (economiza corrida com save_model)
            time.sleep(20)
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                 "Where-Object {$_.CommandLine -like '*train_lora.py*'}).Count"],
                capture_output=True, text=True, timeout=60)
            if (r.stdout or "0").strip().endswith("0"):
                log("S1: v1 concluida (adapter presente, processo saiu).")
                return True
        time.sleep(60)
    log("S1: SEM TEMPO para esperar a v1.")
    return adapter.exists()


def write_toml(name, base_model, output_name, train_file, lr, steps_note="", qlora=False, lora_r=16):
    p = ROOT / "runs" / name
    p.write_text(
        f"""# gerado por train_total.py {steps_note}
[model]
base_model = "{base_model}"
output_name = "{output_name}"

[data]
train_file = "{train_file}"

[training]
method = "lora_sft"
batch_size = 1
grad_accum = 4
lr = {lr}
max_seq_len = 1024
lora_r = {lora_r}
lora_alpha = {lora_r * 2}
lora_dropout = 0.05
gradient_checkpointing = true
save_steps = 250
qlora = {'true' if qlora else 'false'}

[capabilities]
tools = true
thinking = true
web_search = true
vision = false

[export]
format = "gguf"
quantization = "Q4_K_M"
""", encoding="utf-8")
    return p


BENCH = [
    "What is the capital of France? Answer in one short sentence.",
    "Qual é a capital do Canadá? Responda em uma frase curta.",
    "What is 137 * 48? Show only the result number.",
]


def bench_quick(gguf_path, label):
    log(f"bench rapido {label}: {gguf_path}")
    for q in BENCH:
        r = subprocess.run([str(AORYU_EXE), "engine", "run", str(gguf_path), "-m", q,
                            "--temperature", "0", "--max-tokens", "40", "--device", "cuda"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        out = " ".join((r.stdout or "").splitlines()[-3:])
        log(f"  Q: {q[:50]} -> {out[:300]} rc={r.returncode}")


def export_quantize(name, base_model):
    """merge adapter -> merged HF -> F16 GGUF -> Q4_K_M nativo. Retorna (merged_dir, gguf)."""
    merged = ROOT / "exports" / f"{name}-merged"
    f16 = ROOT / "exports" / f"{name}-f16.gguf"
    q4 = ROOT / "exports" / f"{name}-q4_k_m.gguf"
    if not (merged / "config.json").exists():
        ok = run([PY, "-u", "merge_export.py", "--base", str(base_model),
                  "--adapter", str(ROOT / "runs" / name / "adapter"), "--out", str(merged)])
        if not ok:
            return None, None
    if not f16.exists():
        ok = run([PY, "-u", "convert_llama_min.py", str(merged), "--outfile", str(f16)])
        if not ok:
            return None, None
    if not q4.exists():
        ok = run([str(AORYU_EXE), "engine", "quantize", str(f16), str(q4), "--type", "q4_k_m"])
        if not ok:
            return None, None
    log(f"export {name}: merged={merged} f16={f16.stat().st_size/1048576:.0f}MiB q4={q4.stat().st_size/1048576:.0f}MiB")
    return merged, q4


def gpu_resident_mib(gguf_path):
    """Bytes que o aoryu-engine sobe p/ CUDA (F32/Q4_K/Q6_K exceto token_embd)."""
    try:
        from gguf import GGUFReader, GGMLQuantizationType
        total = 0
        for t in GGUFReader(str(gguf_path)).tensors:
            if t.name == "token_embd.weight":
                continue
            if GGMLQuantizationType(int(t.tensor_type)).name in ("F32", "Q4_K", "Q6_K"):
                total += t.data.nbytes
        return total / 1048576
    except Exception as e:
        log(f"gpu_resident: falha ({e})")
        return -1


def train_stage(name, base_model, train_file, lr, steps, deadline, reserve_after,
                sec_per_step=SEC_PER_STEP, qlora=False, lora_r=16):
    if steps < 50:
        log(f"{name}: steps insuficientes ({steps}), pulando.")
        return None
    avail = remaining(deadline) - reserve_after
    steps = min(steps, int(avail / sec_per_step))
    if steps < 50:
        log(f"{name}: sem tempo (avail {avail:.0f}s), pulando.")
        return None
    toml = write_toml(f"total-{name}.toml", str(base_model).replace("\\", "/"), name, train_file, lr,
                      f"steps={steps}", qlora=qlora, lora_r=lora_r)
    log(f"{name}: {steps} steps (lr {lr}) base={base_model} data={train_file}")
    ok = run([PY, "-u", "train_lora.py", "--config", str(toml.relative_to(ROOT)), "--max-steps", str(steps)],
             capture=False, timeout=max(600, int(avail) + 600))
    if not ok or not (ROOT / "runs" / name / "adapter" / "adapter_config.json").exists():
        log(f"{name}: FALHOU ou sem adapter.")
        return None
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", default="", help="ISO ex 2026-12-27T09:00 (padrao: amanha 09:00)")
    args = ap.parse_args()
    if args.deadline:
        deadline = datetime.fromisoformat(args.deadline)
    else:
        deadline = (now().date() + timedelta(days=1))
        deadline = datetime(deadline.year, deadline.month, deadline.day, 9, 0, 0)
    log(f"=== TREINAMENTO TOTAL ate {deadline.isoformat()} ({remaining(deadline)/3600:.1f}h restantes) ===")
    summary = {"deadline": deadline.isoformat(), "stages": []}

    # S1+S2: v1 -> export
    if not wait_stage1(deadline):
        log("Sem v1; abortando (nada para exportar).")
        return
    summary["stages"].append("v1 (600 steps)")
    merged, gguf = export_quantize("aoryu-qwen35-3b-v1", "Qwen/Qwen2.5-3B-Instruct")
    cur_merged, cur_name = merged, "aoryu-qwen35-3b-v1"
    if gguf:
        bench_quick(gguf, "v1")
        summary["v1_gguf"] = str(gguf); summary["v1_gpu_mib"] = round(gpu_resident_mib(gguf), 1)

    # S2b: QLoRA 4-bit 7B (experimento de modelo maior; NAO substitui o aluno 3B <=2GB)
    reserve_q = 3 * 3600 + FINAL_RESERVE  # destilacao + v3 + final
    steps_q = min(3000, int((remaining(deadline) - reserve_q) / 14.0))
    if steps_q >= 200 and cur_merged is not None:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download("Qwen/Qwen2.5-7B-Instruct",
                              ignore_patterns=["*.pth", "optimizer.pt", "scheduler.pt"])
            log("S2b: base 7B presente no cache HF.")
        except Exception as e:
            log(f"S2b: download 7B falhou ({e}); tentando treino assim mesmo (trainer baixa).")
        nmq = train_stage("aoryu-qwen7b-qlora-v1", "Qwen/Qwen2.5-7B-Instruct",
                          "datasets/sft-3b-hybrid.jsonl", 1e-4, steps_q, deadline, reserve_q,
                          sec_per_step=14.0, qlora=True, lora_r=32)
        if nmq:
            summary["stages"].append(f"7B QLoRA ({steps_q} steps, NF4 r32)")
            mq, gq = export_quantize(nmq, "Qwen/Qwen2.5-7B-Instruct")
            if gq:
                bench_quick(gq, "7B-QLoRA")
                summary["qlora7b_gguf"] = str(gq)
                summary["qlora7b_file_mib"] = round(gq.stat().st_size / 1048576, 1)
                summary["qlora7b_gpu_mib"] = round(gpu_resident_mib(gq), 1)
    else:
        log(f"S2b: QLoRA 7B pulado (steps_q={steps_q}).")

    # S3: treino estendido hibrido (ate 4000 steps ~= 2 epocas)
    reserve_s34 = 2 * 3600 + FINAL_RESERVE  # destilacao+stage3+final
    steps3 = min(4000, int((remaining(deadline) - reserve_s34) / SEC_PER_STEP))
    nm = train_stage("aoryu-qwen35-3b-v2", cur_merged, "datasets/sft-3b-hybrid.jsonl", 5e-5, steps3, deadline, reserve_s34)
    if nm:
        summary["stages"].append(f"v2 estendido ({steps3} steps)")
        m2, g2 = export_quantize(nm, cur_merged)
        if m2:
            cur_merged, cur_name = m2, nm
            bench_quick(g2, "v2"); summary["v2_gpu_mib"] = round(gpu_resident_mib(g2), 1)

    # S4: destilacao do teacher (retomavel; timeout = ate a reserva final)
    distill_out = ROOT / "datasets" / "distill-qwen35-9b-pt.jsonl"
    t_left = remaining(deadline) - (1500 + FINAL_RESERVE)
    if t_left > 900 and cur_merged is not None:
        log(f"S4: destilacao por ate {t_left:.0f}s (retomavel)...")
        run([PY, "-u", "distill_teacher.py", "--prompts", "datasets/distill-prompts-all.jsonl",
             "--out", "datasets/distill-qwen35-9b-pt.jsonl", "--max-new", "384"],
            capture=False, timeout=int(t_left))
        n = len(distill_out.read_text(encoding="utf-8").splitlines()) if distill_out.exists() else 0
        summary["distill_samples"] = n
        summary["stages"].append(f"destilacao ({n} amostras)")

    # S5: treino sobre destilado
    if distill_out.exists() and cur_merged is not None:
        n = len([l for l in distill_out.read_text(encoding="utf-8").splitlines() if l.strip()])
        steps5 = max(120, min(1200, n * 6))
        nm = train_stage("aoryu-qwen35-3b-v3", cur_merged, "datasets/distill-qwen35-9b-pt.jsonl", 7e-5, steps5, deadline, FINAL_RESERVE)
        if nm:
            summary["stages"].append(f"v3 destilado ({steps5} steps)")
            m3, g3 = export_quantize(nm, cur_merged)
            if m3:
                cur_merged, cur_name = m3, nm
                summary["v3_gpu_mib"] = round(gpu_resident_mib(g3), 1)

    # S6: se sobrar >1h alem da reserva, um ciclo hibrido extra
    extra = remaining(deadline) - FINAL_RESERVE
    if extra > 3600 and cur_merged is not None:
        steps6 = min(4000, int((extra - 600) / SEC_PER_STEP))
        nm = train_stage("aoryu-qwen35-3b-v4", cur_merged, "datasets/sft-3b-hybrid.jsonl", 2e-5, steps6, deadline, FINAL_RESERVE)
        if nm:
            summary["stages"].append(f"v4 ciclo extra ({steps6} steps)")
            m4, g4 = export_quantize(nm, cur_merged)
            if m4:
                cur_merged, cur_name = m4, nm
                summary["v4_gpu_mib"] = round(gpu_resident_mib(g4), 1)

    # S7: benchmark final completo do modelo vigente
    final_gguf = ROOT / "exports" / f"{cur_name}-q4_k_m.gguf"
    if final_gguf.exists():
        log(f"S7: benchmark final de {final_gguf} ({final_gguf.stat().st_size/1048576:.0f} MiB, GPU residente ~{gpu_resident_mib(final_gguf):.0f} MiB)")
        for q in BENCH:
            r = subprocess.run([str(AORYU_EXE), "engine", "run", str(final_gguf), "-m", q,
                                "--temperature", "0", "--max-tokens", "48", "--device", "cuda"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            out = " ".join((r.stdout or "").splitlines()[-3:])
            log(f"  FINAL Q: {q[:50]} -> {out[:300]} rc={r.returncode}")
        summary["final_model"] = cur_name
        summary["final_gguf"] = str(final_gguf)
        summary["final_file_mib"] = round(final_gguf.stat().st_size / 1048576, 1)
        summary["final_gpu_mib"] = round(gpu_resident_mib(final_gguf), 1)
    summary["finished_at"] = now().isoformat(timespec="seconds")
    (ROOT / "runs" / "total-training-SUMMARY.md").write_text(
        "# Treinamento total AORYU — resumo\n\n```json\n" + json.dumps(summary, indent=2, ensure_ascii=False) + "\n```\n",
        encoding="utf-8")
    log("=== FIM. Resumo em runs/total-training-SUMMARY.md ===")


if __name__ == "__main__":
    main()
