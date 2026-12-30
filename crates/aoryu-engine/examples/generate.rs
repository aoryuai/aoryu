//! Exemplo de uso do motor nativo (não usa llama.cpp):
//! cargo run --release -p aoryu-engine --example generate -- <modelo.gguf> <prompt> [max_tokens] [ctx] [temp]

use aoryu_core::ResourcesConfig;
use aoryu_engine::{print_stream, DevicePreference, Engine, GenerateOptions};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("uso: generate <modelo.gguf> <prompt> [max_tokens] [ctx] [temperatura]");
        std::process::exit(2);
    }
    let model = &args[0];
    let prompt = &args[1];
    let max_tokens = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64usize);
    let ctx = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024usize);
    let temperature = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0f32);

    let device = std::env::var("ENGINE_DEVICE")
        .ok()
        .and_then(|s| DevicePreference::parse(&s))
        .unwrap_or(DevicePreference::Cpu);
    let t0 = Instant::now();
    let mut engine = match Engine::new_with_options(
        std::path::Path::new(model),
        ctx,
        None,
        device,
        &ResourcesConfig::default(),
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("erro ao carregar modelo: {e}");
            std::process::exit(1);
        }
    };
    let cfg = engine.cfg.clone();
    if let Some(note) = &engine.gpu_note {
        eprintln!("nota GPU: {note}");
    }
    eprintln!(
        "motor nativo: {} · {} camadas · {} dim · {} heads ({} KV) · vocab {} · device {} · ctx {}/{} · carregado em {:.2}s",
        cfg.architecture, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.vocab_size, engine.device, ctx, engine.max_seq(), t0.elapsed().as_secs_f32()
    );
    if std::env::var("ENGINE_ENCODE").ok().as_deref() == Some("1") {
        println!("{:?}", engine.tokenizer.encode(prompt));
        return;
    }
    let system = std::env::var("ENGINE_SYSTEM").ok();
    let prompt_tokens = engine.tokenizer.chatml_encode(system.as_deref(), prompt);
    if std::env::var("ENGINE_TOKENS").ok().as_deref() == Some("1") {
        eprintln!(
            "prompt tokens ({}): {:?}",
            prompt_tokens.len(),
            prompt_tokens
        );
    }
    eprintln!("prompt: {} tokens", prompt_tokens.len());
    let opts = GenerateOptions {
        max_tokens,
        temperature,
        top_p: 0.9,
        seed: 42,
    };
    let t1 = Instant::now();
    let mut on_text = |t: &str| print_stream(t);
    match engine.generate(&prompt_tokens, &opts, &mut on_text) {
        Ok(ids) => {
            println!();
            let dt = t1.elapsed().as_secs_f32();
            eprintln!(
                "\n{} tokens em {:.2}s ({:.2} tok/s)",
                ids.len(),
                dt,
                if dt > 0.0 { ids.len() as f32 / dt } else { 0.0 }
            );
        }
        Err(e) => {
            eprintln!("\nerro na geração: {e}");
            std::process::exit(1);
        }
    }
}
