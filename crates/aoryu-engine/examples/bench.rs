//! Bench do motor nativo na CPU:
//! cargo run --release -p aoryu-engine --example bench -- <modelo.gguf> [tokens] [ctx] [threads]

use aoryu_core::ResourcesConfig;
use aoryu_engine::{DevicePreference, Engine, GenerateOptions};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args
        .first()
        .map(|s| s.as_str())
        .unwrap_or(r"C:\Users\Admin\models\qwen2.5-1.5b-instruct-q4_k_m.gguf");
    let max_tokens = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(12usize);
    let ctx = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(256usize);
    let threads = args.get(3).and_then(|s| s.parse().ok());
    let device = args
        .get(4)
        .and_then(|s| DevicePreference::parse(s))
        .unwrap_or(DevicePreference::Cpu);

    let t0 = Instant::now();
    let mut engine = match Engine::new_with_options(
        std::path::Path::new(model),
        ctx,
        threads,
        device,
        &ResourcesConfig::default(),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("erro: {e}");
            std::process::exit(1);
        }
    };
    let load_s = t0.elapsed().as_secs_f32();
    let prompt_tokens = engine.tokenizer.chatml_encode(
        Some("Você é um assistente útil."),
        "Explique em uma frase o que é a fotossíntese.",
    );
    let opts = GenerateOptions {
        max_tokens,
        temperature: 0.0,
        top_p: 0.9,
        seed: 42,
    };
    let mut count = 0usize;
    let t1 = Instant::now();
    let res = engine.generate(&prompt_tokens, &opts, &mut |_| {
        count += 1;
        true
    });
    let total_s = t1.elapsed().as_secs_f32();
    match res {
        Ok(ids) => {
            let p = prompt_tokens.len();
            let total_decode_tokens = p + ids.len();
            if let Some(note) = &engine.gpu_note {
                eprintln!("nota GPU: {note}");
            }
            println!(
                "bench: modelo={} device={} threads={} load={:.2}s prompt_tokens={} gerados={} total={:.2}s velocidade_efetiva={:.2} tok/s ({} tokens processados)",
                std::path::Path::new(model).file_name().unwrap_or_default().to_string_lossy(),
                engine.device,
                engine.threads(),
                load_s,
                p,
                ids.len(),
                total_s,
                total_decode_tokens as f32 / total_s.max(1e-6),
                total_decode_tokens
            );
        }
        Err(e) => {
            eprintln!("erro na geração: {e}");
            std::process::exit(1);
        }
    }
    let _ = count;
}
