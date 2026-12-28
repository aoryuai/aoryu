use aoryu_gguf::GgufFile;
use aoryu_types::GgmlType;
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::io::{self, Write};

#[derive(Parser, Debug)]
#[command(name = "aoryu-engine-rs", about = "Aoryu Rust engine (bootstrap + CPU inference)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Inspect a GGUF file (parity check against C++ gguf reader).
    GgufCheck {
        /// Path to .gguf file
        path: String,
        /// Print tensor names
        #[arg(long)]
        tensors: bool,
    },
    /// Inspect a safetensors file.
    SafetensorsCheck {
        /// Path to .safetensors file
        path: String,
        /// Print tensor names
        #[arg(long)]
        tensors: bool,
    },
    /// Load model metadata via runtime skeleton.
    Info {
        /// Path to .gguf file
        path: String,
    },
    /// Run CPU inference (llama/qwen2 GGUF). Correctness-first, slow.
    Run {
        /// Path to .gguf model
        path: String,
        /// Prompt text
        #[arg(short, long, default_value = "Hello")]
        prompt: String,
        /// Max tokens to generate
        #[arg(short = 'n', long, default_value_t = 64)]
        max_tokens: usize,
        /// Temperature (0 = greedy)
        #[arg(long, default_value_t = 0.7)]
        temp: f32,
        /// Top-k
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-p
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// Min-p
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        /// Repetition penalty (1.0 = off)
        #[arg(long, default_value_t = 1.1)]
        repeat_penalty: f32,
        /// RNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Context size (tokens)
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Wrap prompt as ChatML (Qwen-style)
        #[arg(long)]
        chatml: bool,
        /// System prompt for --chatml
        #[arg(long, default_value = "You are a helpful assistant.")]
        system: String,
        /// Interactive chat loop
        #[arg(short = 'i', long)]
        interactive: bool,
        /// Device: cpu or cuda
        #[arg(long, default_value = "cpu")]
        device: String,
        /// GPU layers to offload (0 = CPU only). CUDA backend currently uses CPU fallback.
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: usize,
    },
    /// Debug: tokenize a prompt and show token ids/pieces.
    Tokenize {
        path: String,
        #[arg(short, long)]
        prompt: String,
    },
    /// Serve OpenAI-compatible HTTP API (CPU, single-model).
    Serve {
        /// Path to .gguf model
        path: String,
        /// Listen address (e.g. 127.0.0.1:8080)
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Context size (tokens)
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Device: cpu or cuda
        #[arg(long, default_value = "cpu")]
        device: String,
        /// GPU layers to offload (0 = CPU only). CUDA backend currently uses CPU fallback.
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: usize,
    },
    /// Parity: run prompt+generation with greedy params, output JSON.
    Parity {
        /// Path to .gguf model
        path: String,
        /// Prompt text
        #[arg(short, long, default_value = "Hello")]
        prompt: String,
        /// Tokens to generate
        #[arg(short = 'n', long, default_value_t = 16)]
        max_tokens: usize,
        /// Seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Context size
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Device
        #[arg(long, default_value = "cpu")]
        device: String,
        /// GPU layers
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: usize,
    },
    /// Benchmark load/prefill/decode (JSON output).
    Bench {
        /// Path to .gguf model
        path: String,
        /// Prompt text
        #[arg(short, long, default_value = "Hello")]
        prompt: String,
        /// Prompt tokens target (approx by repeating prompt)
        #[arg(long, default_value_t = 32)]
        pp: usize,
        /// Generated tokens
        #[arg(long, default_value_t = 32)]
        tg: usize,
        /// Temperature (0 = greedy)
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        /// Seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Context size
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Device: cpu or cuda
        #[arg(long, default_value = "cpu")]
        device: String,
        /// GPU layers to offload
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: usize,
        /// Output JSON file
        #[arg(long)]
        json: Option<String>,
    },
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    match cli.command {
        Command::GgufCheck { path, tensors } => cmd_gguf_check(&path, tensors),
        Command::SafetensorsCheck { path, tensors } => cmd_safetensors_check(&path, tensors),
        Command::Info { path } => cmd_info(&path),
        Command::Run { path, prompt, max_tokens, temp, top_k, top_p, min_p, repeat_penalty, seed, ctx, chatml, system, interactive, device, n_gpu_layers } => {
            cmd_run(&path, &prompt, max_tokens, temp, top_k, top_p, min_p, repeat_penalty, seed, ctx, chatml, &system, interactive, &device, n_gpu_layers)
        }
        Command::Tokenize { path, prompt } => cmd_tokenize(&path, &prompt),
        Command::Serve { path, addr, ctx, device, n_gpu_layers } => cmd_serve(&path, &addr, ctx, &device, n_gpu_layers),
        Command::Bench { path, prompt, pp, tg, temp, seed, ctx, device, n_gpu_layers, json } => cmd_bench(&path, &prompt, pp, tg, temp, seed, ctx, &device, n_gpu_layers, json.as_deref()),
        Command::Parity { path, prompt, max_tokens, seed, ctx, device, n_gpu_layers } => cmd_parity(&path, &prompt, max_tokens, seed, ctx, &device, n_gpu_layers),
    }
}

fn cmd_tokenize(path: &str, prompt: &str) {
    let gg = match GgufFile::open(path) { Ok(g)=>g, Err(e)=>{ eprintln!("error: {e}"); std::process::exit(1);} };
    let tok = match aoryu_runtime::Tokenizer::from_gguf(&gg) { Ok(t)=>t, Err(e)=>{ eprintln!("error: {e}"); std::process::exit(1);} };
    let ids = tok.encode(prompt);
    println!("prompt: {:?}", prompt);
    println!("ids: {:?}", ids);
    for &id in &ids {
        let piece = tok.tokens.get(id as usize).cloned().unwrap_or_default();
        println!("  {id}	{:?}", piece);
    }
    let dec = tok.decode(&ids);
    println!("decoded: {:?}", dec);
}

fn cmd_gguf_check(path: &str, show_tensors: bool) {
    let gg = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => { eprintln!("error: {e}"); std::process::exit(1); }
    };
    println!("file:        {}", gg.path().display());
    println!("gguf:        v{}", gg.version());
    println!("file size:   {} bytes", gg.file_size());
    println!("alignment:   {}", gg.alignment());
    println!("data_start:  {}", gg.data_start());
    println!("metadata:    {} keys", gg.metadata().len());
    println!("tensors:     {}", gg.tensors().len());
    if let Some(arch) = gg.arch() { println!("arch:        {arch}"); }
    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    for t in gg.tensors() { *by_type.entry(t.type_name().to_string()).or_insert(0) += 1; }
    println!("types:");
    for (k, v) in &by_type { println!("  {k}: {v}"); }
    let q2 = gg.count_type(GgmlType::Q2_0);
    if q2 > 0 { println!("Q2_0 tensors: {q2}"); }
    if show_tensors {
        for t in gg.tensors() {
            println!("  {} {:?} {} offset={}", t.name, t.shape, t.type_name(), t.offset);
        }
    }
}

fn cmd_info(path: &str) {
    let mut session = aoryu_runtime::Session::new(aoryu_runtime::RuntimeConfig {
        model_path: path.to_string(),
        ..Default::default()
    });
    match session.load() {
        Ok(()) => {
            if let Some(g) = &session.geometry {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                    "arch": g.arch,
                    "n_layers": g.n_layers,
                    "n_embd": g.n_embd,
                    "n_head": g.n_head,
                    "n_head_kv": g.n_head_kv,
                    "n_vocab": g.n_vocab,
                    "n_ctx": g.n_ctx,
                })).unwrap());
            }
        }
        Err(e) => { eprintln!("error: {e}"); std::process::exit(1); }
    }
}

fn format_chatml(system: &str, user: &str) -> String {
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

fn cmd_run(path: &str, prompt: &str, max_tokens: usize, temp: f32, top_k: usize, top_p: f32, min_p: f32, repeat_penalty: f32, seed: u64, ctx: usize, chatml: bool, system: &str, interactive: bool, device: &str, n_gpu_layers: usize) {
    println!("device={device} n_gpu_layers={n_gpu_layers} cuda_status={}", aoryu_cuda::status());
    if device == "cuda" && n_gpu_layers > 0 {
        println!("note: CUDA offload requested; runtime currently uses CPU compute path (backend wiring in progress). Use --device cpu to silence.");
    }
    eprintln!("aoryu-engine-rs: loading {path}");
    let cfg_rt = aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() };
    let model = match aoryu_runtime::LlamaModel::load_with_config(&cfg_rt) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    eprintln!("model loaded.{}", if interactive { " interactive mode (empty line to exit)." } else { " generating..." });
    let params = aoryu_runtime::GenParams {
        max_tokens,
        temperature: temp,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        repeat_last_n: 64,
        seed,
        stop: vec!["<|im_end|>".into(), "<|endoftext|>".into()],
        stop_token_ids: vec![],
    };

    let run_once = |model: &aoryu_runtime::LlamaModel, user_prompt: &str, params: &aoryu_runtime::GenParams, chatml: bool, system: &str| {
        let final_prompt = if chatml { format_chatml(system, user_prompt) } else { user_prompt.to_string() };
        let t0 = std::time::Instant::now();
        match aoryu_runtime::generate(model, &final_prompt, params) {
            Ok(res) => {
                let dt = t0.elapsed().as_secs_f64();
                let tps = if dt > 0.0 { res.tokens.len() as f64 / dt } else { 0.0 };
                if chatml {
                    print!("{}", res.text);
                } else {
                    print!("{}", user_prompt);
                    print!("{}", res.text);
                }
                io::stdout().flush().ok();
                eprintln!();
                eprintln!("---");
                eprintln!("prompt_tokens={} gen_tokens={} time={:.2}s tok/s={:.2}", res.prompt_tokens, res.tokens.len(), dt, tps);
            }
            Err(e) => { eprintln!("generate error: {e}"); }
        }
    };

    if interactive {
        let mut line = String::new();
        loop {
            eprint!("> ");
            io::stderr().flush().ok();
            line.clear();
            if io::stdin().read_line(&mut line).is_err() { break; }
            let input = line.trim_end_matches(['\n','\r']).to_string();
            if input.is_empty() { break; }
            run_once(&model, &input, &params, chatml, system);
        }
    } else {
        run_once(&model, prompt, &params, chatml, system);
    }
}

fn cmd_serve(path: &str, addr: &str, ctx: usize, _device: &str, _n_gpu_layers: usize) {
    eprintln!("aoryu-engine-rs: loading {path}");
    let cfg_rt = aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: _n_gpu_layers as i32, device: _device.to_string() };
    let model = match aoryu_runtime::LlamaModel::load_with_config(&cfg_rt) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    let model_name = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("aoryu-model")
        .to_string();
    eprintln!("serving model={model_name} addr=http://{addr} (endpoints: /health /v1/models /v1/chat/completions)");

    let addr_s = addr.to_string();
    let model_name_s = model_name.clone();
    let server = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let result = rt.block_on(aoryu_serve::serve(std::sync::Arc::new(model), model_name_s, &addr_s));
        if let Err(e) = result {
            eprintln!("serve error: {e}");
            std::process::exit(1);
        }
    });

    #[cfg(target_os = "windows")]
    {
        if let Err(e) = run_windows_tray(&model_name, addr) {
            eprintln!("tray warning: {e}");
            let _ = server.join();
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = server.join();
    }
}

#[cfg(target_os = "windows")]
fn run_windows_tray(model_name: &str, addr: &str) -> Result<(), String> {
    use tray_icon::{TrayIconBuilder, Icon, MouseButton, MouseButtonState, TrayIconEvent};
    use muda::{Menu, MenuItem, PredefinedMenuItem};

    let icon_bytes = include_bytes!("../../../assets/engine-rs.ico");
    let img = image::load_from_memory(icon_bytes).map_err(|e| e.to_string())?.into_rgba8();
    let (w, h) = img.dimensions();
    let icon = Icon::from_rgba(img.into_raw(), w, h).map_err(|e| e.to_string())?;

    let menu = Menu::new();
    let status = MenuItem::new(format!("Engine-RS: {} ({})", model_name, addr), false, None);
    let open_api = MenuItem::new("Abrir API no navegador", true, None);
    let open_tui = MenuItem::new("Abrir AORYU (nova sessÃ£o)", true, None);
    let stop = MenuItem::new("Parar engine-rs", true, None);
    let hide = MenuItem::new("Ocultar icone", true, None);
    let sep = PredefinedMenuItem::separator();
    menu.append(&status).map_err(|e| e.to_string())?;
    menu.append(&sep).map_err(|e| e.to_string())?;
    menu.append(&open_api).map_err(|e| e.to_string())?;
    menu.append(&open_tui).map_err(|e| e.to_string())?;
    menu.append(&sep).map_err(|e| e.to_string())?;
    menu.append(&stop).map_err(|e| e.to_string())?;
    menu.append(&hide).map_err(|e| e.to_string())?;

    let _tray = TrayIconBuilder::new()
        .with_tooltip(format!("AORYU Engine-RS - {} - http://{}", model_name, addr))
        .with_icon(icon)
        .with_menu(Box::new(menu.clone()))
        .build()
        .map_err(|e| e.to_string())?;

    let menu_rx = muda::MenuEvent::receiver();
    let tray_rx = TrayIconEvent::receiver();
    let url = format!("http://{}/v1/models", addr);
    loop {
        while let Ok(ev) = tray_rx.try_recv() {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = ev {
                let _ = std::process::Command::new("cmd").args(["/C", "start", "", &url]).spawn();
            }
        }
        if let Ok(ev) = menu_rx.recv_timeout(std::time::Duration::from_millis(250)) {
            if ev.id == open_api.id() {
                let _ = std::process::Command::new("cmd").args(["/C", "start", "", &url]).spawn();
            } else if ev.id == open_tui.id() {
                let _ = std::process::Command::new("cmd").args(["/C", "start", "AORYU", "cmd", "/K", "aoryu"]).spawn();
            } else if ev.id == stop.id() {
                std::process::exit(0);
            } else if ev.id == hide.id() {
                break;
            }
        }
    }
    Ok(())
}

fn cmd_safetensors_check(path: &str, show_tensors: bool) {
    let st = match aoryu_gguf::SafetensorsFile::open(path) {
        Ok(s) => s,
        Err(e) => { eprintln!("error: {e}"); std::process::exit(1); }
    };
    println!("file:    {}", st.path().display());
    println!("tensors: {}", st.tensors().len());
    let mut by_dtype: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for (_, t) in st.tensors() { *by_dtype.entry(t.dtype.clone()).or_insert(0) += 1; }
    println!("dtypes:");
    for (k,v) in &by_dtype { println!("  {k}: {v}"); }
    if show_tensors {
        for (name, t) in st.tensors() {
            println!("  {} {:?} {} [{},{}]", name, t.shape, t.dtype, t.data_offsets[0], t.data_offsets[1]);
        }
    }
}

fn cmd_bench(path: &str, prompt: &str, pp: usize, tg: usize, temp: f32, seed: u64, ctx: usize, device: &str, n_gpu_layers: usize, json_out: Option<&str>) {
    use std::time::Instant;
    println!("device={device} n_gpu_layers={n_gpu_layers} cuda_status={}", aoryu_cuda::status());
    let t0 = Instant::now();
    let model = match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() }) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    let load_ms = t0.elapsed().as_millis();
    // Build prompt approximately pp tokens by repeating.
    let mut full_prompt = prompt.to_string();
    for _ in 0..pp { full_prompt.push(' '); full_prompt.push_str(prompt); }
    let params = aoryu_runtime::GenParams { max_tokens: tg, temperature: temp, top_k: 40, top_p: 0.95, min_p: 0.0, repeat_penalty: 1.0, repeat_last_n: 64, seed, stop: vec![], stop_token_ids: vec![] };
    let t1 = Instant::now();
    let res = match aoryu_runtime::generate(&model, &full_prompt, &params) {
        Ok(r) => r,
        Err(e) => { eprintln!("generate error: {e}"); std::process::exit(1); }
    };
    let total_ms = t1.elapsed().as_millis();
    let gen = res.tokens.len();
    let prompt_tokens = res.prompt_tokens;
    let prefill_ms = res.prefill_ms;
    let decode_ms = res.decode_ms;
    let ttft_ms = res.ttft_ms;
    let pp_tok_s = if prefill_ms > 0 { (prompt_tokens as f64) / (prefill_ms as f64 / 1000.0) } else { 0.0 };
    let tg_tok_s = if decode_ms > 0 { (gen as f64) / (decode_ms as f64 / 1000.0) } else { 0.0 };
    let tok_s = if total_ms > 0 { (gen as f64) / (total_ms as f64 / 1000.0) } else { 0.0 };
    let out = serde_json::json!({
        "model": path,
        "device": device,
        "n_gpu_layers": n_gpu_layers,
        "load_ms": load_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "ttft_ms": ttft_ms,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen,
        "pp_tok_s": pp_tok_s,
        "tg_tok_s": tg_tok_s,
        "total_ms": total_ms,
        "tok_s": tok_s,
        "text_preview": res.text.chars().take(120).collect::<String>(),
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_string()));
    if let Some(p) = json_out {
        let _ = std::fs::write(p, serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_string()));
        println!("json_saved={p}");
    }
}

fn cmd_parity(path: &str, prompt: &str, max_tokens: usize, seed: u64, ctx: usize, device: &str, n_gpu_layers: usize) {
    println!("device={device} n_gpu_layers={n_gpu_layers} cuda_status={}", aoryu_cuda::status());
    let model = match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() }) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    let params = aoryu_runtime::GenParams { max_tokens, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, repeat_last_n: 64, seed, stop: vec![], stop_token_ids: vec![] };
    let a = match aoryu_runtime::generate(&model, prompt, &params) { Ok(r)=>r, Err(e)=>{ eprintln!("run A error: {e}"); std::process::exit(1);} };
    let b = match aoryu_runtime::generate(&model, prompt, &params) { Ok(r)=>r, Err(e)=>{ eprintln!("run B error: {e}"); std::process::exit(1);} };
    let same = a.tokens == b.tokens;
    let mut first_diff: Option<usize> = None;
    for (i,(ta,tb)) in a.tokens.iter().zip(b.tokens.iter()).enumerate() { if ta!=tb { first_diff = Some(i); break; } }
    if first_diff.is_none() && a.tokens.len()!=b.tokens.len() { first_diff = Some(a.tokens.len().min(b.tokens.len())); }
    let out = serde_json::json!({
        "model": path,
        "device": device,
        "n_gpu_layers": n_gpu_layers,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "seed": seed,
        "same_tokens": same,
        "first_diff": first_diff,
        "a_tokens": a.tokens,
        "b_tokens": b.tokens,
        "a_text_preview": a.text.chars().take(120).collect::<String>(),
        "b_text_preview": b.text.chars().take(120).collect::<String>(),
        "a_prefill_ms": a.prefill_ms,
        "a_decode_ms": a.decode_ms,
        "b_prefill_ms": b.prefill_ms,
        "b_decode_ms": b.decode_ms,
        "prompt_tokens": a.prompt_tokens,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_string()));
    if !same { std::process::exit(2); }
}
