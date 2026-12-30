//! Pipeline de treino de modelos próprios usando o motor Aoryu.
//!
//! Fluxo completo e honesto:
//! 1. `TrainSpec` descreve o que treinar (linguagem/visão/áudio/vídeo/3D),
//!    o método (SFT, LoRA/QLoRA, destilação, DPO) e o formato de saída.
//! 2. `validate_dataset` confere o JSONL (campos, tamanhos, duplicados).
//! 3. `render_train_script` gera o script Python (PyTorch/Transformers)
//!    pronto para rodar na máquina do usuário (GPU dele).
//! 4. `plan_exports` lista os comandos de conversão/quantização para GGUF
//!    (reaproveita `aoryu-train/convert_hf_to_gguf.py` já existente).
//!
//! Este módulo NÃO treina nada por conta própria: ele gera os artefatos
//! corretos e valida dados. O treino pesado roda onde há GPU (RTX do usuário).

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Modality {
    Language,
    Vision,
    Audio,
    Video,
    ThreeD,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::Language => "language",
            Modality::Vision => "vision",
            Modality::Audio => "audio",
            Modality::Video => "video",
            Modality::ThreeD => "3d",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "language" | "linguagem" | "texto" | "llm" => Some(Modality::Language),
            "vision" | "visao" | "visão" | "imagem" => Some(Modality::Vision),
            "audio" | "áudio" => Some(Modality::Audio),
            "video" | "vídeo" => Some(Modality::Video),
            "3d" => Some(Modality::ThreeD),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSpec {
    pub name: String,
    pub modality: Modality,
    /// Método: sft | lora | qlora | dpo | distill | pretrain
    pub method: String,
    pub base_model: String,
    pub dataset_path: String,
    pub output_dir: String,
    pub epochs: u32,
    pub lr: f64,
    pub batch_size: u32,
    pub max_seq_len: u32,
    /// Formato de exportação: gguf | safetensors
    pub export_format: String,
    /// Quantização alvo (ex.: Q4_K_M, Q8_0, TQ1_0)
    pub quant: String,
}

impl TrainSpec {
    pub fn example(modality: Modality) -> Self {
        let (name, base) = match modality {
            Modality::Language => ("meu-assistente", "Qwen/Qwen2.5-1.5B-Instruct"),
            Modality::Vision => ("minha-visao", "Qwen/Qwen2-VL-2B-Instruct"),
            Modality::Audio => ("meu-asr", "openai/whisper-base"),
            Modality::Video => ("meu-video", "stabilityai/stable-video-diffusion-img2vid"),
            Modality::ThreeD => ("meu-3d", "stabilityai/stable-fast-3d"),
        };
        TrainSpec {
            name: name.to_string(),
            modality,
            method: "lora".to_string(),
            base_model: base.to_string(),
            dataset_path: format!("datasets/{name}.jsonl"),
            output_dir: format!("runs/{name}"),
            epochs: 3,
            lr: 2e-4,
            batch_size: 4,
            max_seq_len: 2048,
            export_format: "gguf".to_string(),
            quant: "Q4_K_M".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetReport {
    pub total: usize,
    pub valid: usize,
    pub invalid: usize,
    pub duplicates: usize,
    pub errors: Vec<String>,
    pub has_vision: bool,
    pub has_audio: bool,
}

fn jsonl_row_ok(v: &serde_json::Value) -> bool {
    // Aceita formatos: {prompt, response} | {messages:[...]} | {text} | {image, prompt, response}
    if v.get("messages").is_some() {
        return true;
    }
    if v.get("text").map(|t| t.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false)).unwrap_or(false) {
        return true;
    }
    let has_prompt = v.get("prompt").is_some() || v.get("instruction").is_some() || v.get("input").is_some();
    let has_answer = v.get("response").is_some() || v.get("output").is_some() || v.get("answer").is_some() || v.get("chosen").is_some();
    has_prompt && has_answer
}

/// Valida um JSONL de treino (texto já carregado). Não toca em rede/GPU.
pub fn validate_dataset(text: &str) -> DatasetReport {
    let mut total = 0usize;
    let mut valid = 0usize;
    let mut invalid = 0usize;
    let mut duplicates = 0usize;
    let mut errors: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut has_vision = false;
    let mut has_audio = false;

    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        total += 1;
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(v) => {
                if v.get("image").is_some() || v.get("images").is_some() {
                    has_vision = true;
                }
                if v.get("audio").is_some() {
                    has_audio = true;
                }
                if jsonl_row_ok(&v) {
                    if !seen.insert(line.to_string()) {
                        duplicates += 1;
                    } else {
                        valid += 1;
                    }
                } else {
                    invalid += 1;
                    if errors.len() < 20 {
                        errors.push(format!("linha {}: formato não reconhecido (use prompt/response, messages ou text)", i + 1));
                    }
                }
            }
            Err(e) => {
                invalid += 1;
                if errors.len() < 20 {
                    errors.push(format!("linha {}: JSON inválido: {e}", i + 1));
                }
            }
        }
    }
    DatasetReport { total, valid, invalid, duplicates, errors, has_vision, has_audio }
}

/// Gera o script Python de treino (SFT/LoRA) pronto para rodar com GPU.
pub fn render_train_script(spec: &TrainSpec) -> String {
    let method_note = match spec.method.to_lowercase().as_str() {
        "qlora" => "# QLoRA: carregue o modelo base em 4 bits (BitsAndBytesConfig) para caber em 8-12GB.\n# from transformers import BitsAndBytesConfig",
        "distill" => "# Destilação: use o modelo professor para gerar respostas no dataset (ver distill_teacher.py).",
        "dpo" => "# DPO: dataset precisa de chosen/rejected; use TRL DPOTrainer.",
        _ => "# SFT/LoRA padrão com PEFT.",
    };
    format!(
        r#"#!/usr/bin/env python3
"""
Treino: {name} ({modality})
Método: {method} | Base: {base} | Saída: {out}
Gere com: aoryu-ops train-spec --modality {modality_lower}
Rode: python train_{name}.py  (requer GPU NVIDIA + pip install torch transformers peft datasets accelerate)
"""
{method_note}
import json
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model

MODEL = "{base}"
DATASET = "{dataset}"
OUT = "{out}"

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("json", data_files=DATASET, split="train")

    def fmt(row):
        if "messages" in row:
            text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        elif "text" in row:
            text = row["text"]
        else:
            text = f"{{row.get('prompt','')}}\n{{row.get('response','')}}"
        return {{"input_ids": tok(text, truncation=True, max_length={max_len})["input_ids"]}}

    ds = ds.map(fmt, remove_columns=ds.column_names)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype="auto", device_map="auto")
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUT,
        num_train_epochs={epochs},
        per_device_train_batch_size={bs},
        learning_rate={lr},
        logging_steps=10,
        save_strategy="epoch",
        report_to=[],
    )
    from transformers import Trainer
    trainer = Trainer(model=model, args=args, train_dataset=ds, processing_class=tok)
    trainer.train()
    model.save_pretrained(OUT + "/final")
    tok.save_pretrained(OUT + "/final")
    print("OK ->", OUT + "/final")

if __name__ == "__main__":
    main()
"#,
        name = spec.name,
        modality = spec.modality.as_str(),
        modality_lower = spec.modality.as_str(),
        method = spec.method,
        base = spec.base_model,
        out = spec.output_dir,
        dataset = spec.dataset_path,
        max_len = spec.max_seq_len,
        epochs = spec.epochs,
        bs = spec.batch_size,
        lr = spec.lr,
    )
}

/// Plano de exportação/quantização (comandos para a máquina do usuário).
pub fn plan_exports(spec: &TrainSpec) -> Vec<String> {
    let mut cmds = Vec::new();
    match spec.modality {
        Modality::Language | Modality::Vision => {
            cmds.push(format!("# 1) mesclar LoRA no modelo base: python merge_export.py --base {} --adapter {}/final --out {}-merged", spec.base_model, spec.output_dir, spec.output_dir));
            cmds.push(format!("# 2) converter para GGUF (script já existente no projeto):"));
            cmds.push(format!("python aoryu-train/convert_hf_to_gguf.py {}-merged {}-merged/model.gguf --outfiletype q8_0", spec.output_dir, spec.output_dir));
            cmds.push(format!("# 3) quantizar para {} com llama.cpp: llama-quantize {}-merged/model.gguf {}-{}.gguf {}", spec.quant, spec.output_dir, spec.output_dir, spec.quant.to_lowercase(), spec.quant));
            cmds.push(format!("# 4) testar no motor Aoryu: aoryu-engine-rs run {}-{}.gguf --prompt \"Olá!\"", spec.output_dir, spec.quant.to_lowercase()));
        }
        Modality::Audio => {
            cmds.push("# Áudio (ASR/TTS): exporte para safetensors/ONNX e sirva via AORYU_WHISPER_CMD / AORYU_TTS_CMD.".to_string());
            cmds.push(format!("# Treino: fine-tune do Whisper com datasets de áudio transcrito (JSONL com audio+text)."));
            cmds.push(format!("# Exportar: salvar modelo em {} e apontar AORYU_WHISPER_CMD para o CLI de inferência.", spec.output_dir));
        }
        Modality::Video => {
            cmds.push("# Vídeo: fine-tune (LoRA) de difusão de vídeo; exporte o LoRA e sirva via AORYU_VIDEO_CMD.".to_string());
            cmds.push(format!("# Ponto de integração já previsto na CLI: descrições via mmproj e edição via ffmpeg (aoryu-ops media_edit)."));
        }
        Modality::ThreeD => {
            cmds.push("# 3D: gere malhas com o modelo 3D e refina no Blender (bpy) via aoryu-ops (skill 3d-blender).".to_string());
            cmds.push("# Fluxo: prompt -> modelo 3D -> .glb/.obj -> Blender (render) -> vídeo via ffmpeg.".to_string());
        }
    }
    cmds
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dataset_validation() {
        let text = "{\"prompt\":\"oi\",\"response\":\"olá\"}\n{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}\n{\"foo\":1}\nnot json\n";
        let r = validate_dataset(text);
        assert_eq!(r.total, 4);
        assert_eq!(r.valid, 2);
        assert_eq!(r.invalid, 2);
    }
    #[test]
    fn script_renders() {
        let spec = TrainSpec::example(Modality::Language);
        let s = render_train_script(&spec);
        assert!(s.contains("LoraConfig"));
        assert!(s.contains(&spec.base_model));
        let plan = plan_exports(&spec);
        assert!(!plan.is_empty());
    }
}
