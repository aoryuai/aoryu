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
    /// Planeja VRAM/RAM/storage, KV e offload sem carregar ou dequantizar o modelo.
    MemoryPlan {
        path: String,
        #[arg(long, default_value_t = 32768)]
        ctx: u64,
        #[arg(long, default_value_t = 12.0)]
        vram_gb: f64,
        #[arg(long, default_value_t = 32.0)]
        ram_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        storage_gb: f64,
        #[arg(long, default_value = "f16")]
        kv: String,
        #[arg(long, default_value_t = -1)]
        gpu_layers: i32,
        #[arg(long, default_value = "cpu-offload")]
        offload: String,
        #[arg(long)]
        json: bool,
    },
    /// Mede Sign1/ternário em vetores reais de embeddings do GGUF; não altera o modelo.
    BinaryBench {
        path: String,
        #[arg(long, default_value_t = 32)]
        samples: usize,
        #[arg(long, default_value_t = 64)]
        group: usize,
        #[arg(long)]
        json: bool,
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
        /// Typical sampling p (0 = off)
        #[arg(long, default_value_t = 0.0)]
        typical_p: f32,
        /// XTC sampling probability (0 = off)
        #[arg(long, default_value_t = 0.0)]
        xtc_probability: f32,
        /// XTC threshold
        #[arg(long, default_value_t = 0.1)]
        xtc_threshold: f32,
        /// Mirostat mode: 0=off, 1=mirostat, 2=mirostat2
        #[arg(long, default_value_t = 0)]
        mirostat: u8,
        /// Mirostat tau (target perplexity)
        #[arg(long, default_value_t = 5.0)]
        mirostat_tau: f32,
        /// Mirostat eta (learning rate)
        #[arg(long, default_value_t = 0.1)]
        mirostat_eta: f32,
        /// Penalize newline token in repetition penalty
        #[arg(long)]
        penalize_nl: bool,
        /// DRY multiplier (0 = off)
        #[arg(long, default_value_t = 0.0)]
        dry_multiplier: f32,
        /// DRY base
        #[arg(long, default_value_t = 1.75)]
        dry_base: f32,
        /// DRY allowed length
        #[arg(long, default_value_t = 2)]
        dry_allowed_length: usize,
        /// Presence penalty
        #[arg(long, default_value_t = 0.0)]
        presence_penalty: f32,
        /// Frequency penalty
        #[arg(long, default_value_t = 0.0)]
        frequency_penalty: f32,
        /// Grammar: "json", "json_object" or GBNF literal text / @file path
        #[arg(long)]
        grammar: Option<String>,
        /// Image file(s) to attach (multimodal; repeatable). Requires --mmproj or AORYU_CLIP_CMD.
        #[arg(long = "image")]
        images: Vec<String>,
        /// Audio file(s) to attach (multimodal; repeatable). Requires --mmproj or AORYU_WHISPER_CMD.
        #[arg(long = "audio")]
        audios: Vec<String>,
        /// Video file(s) to attach (multimodal; repeatable). Requires --mmproj or AORYU_CLIP_CMD.
        #[arg(long = "video")]
        videos: Vec<String>,
        /// External multimodal projector GGUF (mmproj-*.gguf)
        #[arg(long)]
        mmproj: Option<String>,
        /// Feature dimension expected from external encoder output
        #[arg(long, default_value_t = 0)]
        feat_dim: usize,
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
        /// Wrap prompt as ChatML (single-turn QA smoke test; pp repetition ignored, stops at <|im_end|>)
        #[arg(long)]
        chatml: bool,
        /// System prompt for --chatml
        #[arg(long, default_value = "You are a helpful assistant.")]
        system: String,
    },
    /// Contextual embedding (last-token hidden, L2-normalized). Prints JSON.
    Embed {
        /// Path to .gguf model
        path: String,
        /// Text to embed
        #[arg(short, long, default_value = "Hello world")]
        prompt: String,
        /// Context size
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Device: cpu or cuda
        #[arg(long, default_value = "cpu")]
        device: String,
        /// GPU layers to offload
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: usize,
        /// Truncate printed vector to N values (0 = full)
        #[arg(long, default_value_t = 32)]
        truncate: usize,
    },
    /// Describe image/audio/video with a multimodal GGUF (needs --mmproj or encoder env).
    Describe {
        /// Path to .gguf model
        path: String,
        /// Media file to describe
        file: String,
        /// Question/prompt for the media
        #[arg(short, long, default_value = "Describe this media in detail.")]
        prompt: String,
        /// Max tokens
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
        /// Temperature (0 = greedy)
        #[arg(long, default_value_t = 0.2)]
        temp: f32,
        /// Context size
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// Device: cpu or cuda
        #[arg(long, default_value = "cpu")]
        device: String,
        /// GPU layers to offload
        #[arg(long, default_value_t = 0)]
        n_gpu_layers: usize,
        /// External multimodal projector GGUF
        #[arg(long)]
        mmproj: Option<String>,
        /// Feature dimension expected from external encoder output
        #[arg(long, default_value_t = 0)]
        feat_dim: usize,
    },
    /// Transcribe audio to text (via AORYU_WHISPER_CMD; plain text on stdout).
    Transcribe {
        /// Audio file
        file: String,
        /// Language hint passed to the external command via env AORYU_LANG
        #[arg(long, default_value = "pt")]
        lang: String,
    },
    /// Text-to-speech (via AORYU_TTS_CMD). Writes WAV/bytes to stdout or --out.
    Tts {
        /// Text to synthesize
        text: String,
        /// Output file (default: stdout binary)
        #[arg(long)]
        out: Option<String>,
        /// Voice/speaker hint via env AORYU_VOICE
        #[arg(long)]
        voice: Option<String>,
    },
    /// Generate an image (via AORYU_IMAGE_CMD). Writes PNG/bytes to --out or stdout.
    ImageGen {
        /// Image prompt
        prompt: String,
        /// Output file (default: stdout binary)
        #[arg(long)]
        out: Option<String>,
        /// Width hint via env AORYU_IMG_W
        #[arg(long, default_value_t = 512)]
        width: usize,
        /// Height hint via env AORYU_IMG_H
        #[arg(long, default_value_t = 512)]
        height: usize,
        /// Steps hint via env AORYU_IMG_STEPS
        #[arg(long, default_value_t = 20)]
        steps: usize,
    },
    /// Gerar/inspecionar o banco de testes (>10 mil prompts determinísticos).
    TestBank {
        /// Quantidade de casos (mínimo 10000)
        #[arg(long, default_value_t = 10000)]
        count: usize,
        /// Salvar banco em JSONL neste caminho
        #[arg(long)]
        out: Option<String>,
        /// Mostrar estatísticas por categoria/dificuldade
        #[arg(long, default_value_t = true)]
        stats: bool,
    },
    /// Rodar o banco de testes contra um modelo GGUF (ou --mock sem modelo).
    TestRun {
        /// Modelo GGUF (omitido com --mock)
        path: Option<String>,
        /// Usar gerador simulado (não precisa de modelo; valida o runner)
        #[arg(long)]
        mock: bool,
        /// Máx. de casos (0 = todos)
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Filtrar categoria (ex.: programming, languages, typos_robustness)
        #[arg(long)]
        category: Option<String>,
        /// Orçamento total de tempo em ms (0 = sem limite)
        #[arg(long, default_value_t = 0)]
        budget_ms: u64,
        /// Teto global de tokens gerados (0 = sem teto)
        #[arg(long, default_value_t = 0)]
        max_total_tokens: usize,
        /// Salvar relatório JSON
        #[arg(long)]
        json: Option<String>,
        /// Contexto do modelo
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Temperature (0 = greedy, recomendado p/ reprodutibilidade)
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
    },
    /// Executar uma ferramenta do sistema (navegador/busca/apps/spotify/e-mail/LinkedIn/mídia).
    Tool {
        /// Nome da ferramenta (ver `tool --help` / lista abaixo)
        name: String,
        /// Argumentos chave=valor (repetível). Ações externas exigem confirm=true.
        #[arg(long = "arg")]
        args: Vec<String>,
        /// Dry-run: não executa nada, só mostra a intenção
        #[arg(long)]
        dry_run: bool,
    },
    /// Tarefa executada por agentes cooperativos com autocorreção até validar.
    Agent {
        /// Ferramenta a usar (web_search, spotify, open_app, ...)
        #[arg(long, default_value = "web_search")]
        tool: String,
        /// Argumentos chave=valor (repetível)
        #[arg(long = "arg")]
        args: Vec<String>,
        /// Critérios de aceitação (substrings obrigatórias na saída; repetível)
        #[arg(long = "accept")]
        accept: Vec<String>,
        /// Máx. tentativas com autocorreção/handoff
        #[arg(long, default_value_t = 3)]
        attempts: usize,
        /// Dry-run: não executa nada externo
        #[arg(long)]
        dry_run: bool,
    },
    /// ProgBench: testes de programação avançados com juiz real (compila e roda o código).
    Progbench {
        /// Modelo GGUF (omitido com --mock)
        path: Option<String>,
        /// Gerador simulado (valida o juiz sem modelo)
        #[arg(long)]
        mock: bool,
        /// Filtrar linguagem: rust | python | javascript
        #[arg(long)]
        lang: Option<String>,
        /// Temperature
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        /// Máx. tokens por geração
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Contexto
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Salvar relatório JSON
        #[arg(long)]
        json: Option<String>,
    },
    /// Detectar navegadores/apps abertos e ferramentas instaladas neste computador.
    EnvDetect,
    /// Abrir serviço no navegador já logado (gmail/youtube/onedrive/outlook/spotify/linkedin/github/drive) com busca opcional.
    OpenService {
        /// Serviço: gmail, youtube, onedrive (skydrive), outlook, spotify, linkedin, github, drive
        service: String,
        /// Termo de busca dentro do serviço (opcional)
        #[arg(long, default_value = "")]
        query: String,
        /// Dry-run: não abre nada, só mostra a URL/navegador
        #[arg(long)]
        dry_run: bool,
    },
    /// Pacote de skills: gerar/inspecionar/buscar nas 20 mil skills.
    Skills {
        /// Quantidade ao gerar (padrão 20000)
        #[arg(long, default_value_t = 20000)]
        count: usize,
        /// Salvar pacote JSON completo
        #[arg(long)]
        out: Option<String>,
        /// Buscar termo (ex.: blender, ffmpeg)
        #[arg(long)]
        search: Option<String>,
    },
    /// Pipeline de treino: gerar spec/script de treino do seu próprio modelo.
    TrainSpec {
        /// Modalidade: language | vision | audio | video | 3d
        #[arg(long, default_value = "language")]
        modality: String,
        /// Nome do modelo
        #[arg(long, default_value = "meu-modelo")]
        name: String,
        /// Modelo base (HF id ou caminho)
        #[arg(long)]
        base: Option<String>,
        /// Método: sft | lora | qlora | dpo | distill
        #[arg(long, default_value = "lora")]
        method: String,
        /// Quantização alvo na exportação
        #[arg(long, default_value = "Q4_K_M")]
        quant: String,
        /// Escrever o script Python de treino neste caminho
        #[arg(long)]
        script_out: Option<String>,
        /// Validar um dataset JSONL (em vez de gerar spec)
        #[arg(long)]
        validate: Option<String>,
    },
    /// Overlay de controle: gera HTML/PNG mostrando o agente ativo e seu cursor nomeado.
    Overlay {
        /// Agente ativo (ex.: executor-1)
        #[arg(long, default_value = "executor-1")]
        agent: String,
        /// Papel do agente (executor, researcher, ...)
        #[arg(long, default_value = "executor")]
        role: String,
        /// Posição X do cursor
        #[arg(long, default_value_t = 640)]
        x: i32,
        /// Posição Y do cursor
        #[arg(long, default_value_t = 360)]
        y: i32,
        /// Última ação do agente
        #[arg(long, default_value = "trabalhando no computador")]
        action: String,
        /// Caminho do HTML de saída
        #[arg(long, default_value = "aoryu-overlay.html")]
        out: String,
        /// Também gerar PNG via ffmpeg
        #[arg(long)]
        png: Option<String>,
    },
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    match cli.command {
        Command::GgufCheck { path, tensors } => cmd_gguf_check(&path, tensors),
        Command::SafetensorsCheck { path, tensors } => cmd_safetensors_check(&path, tensors),
        Command::Info { path } => cmd_info(&path),
        Command::Run { path, prompt, max_tokens, temp, top_k, top_p, min_p, repeat_penalty, seed, ctx, chatml, system, interactive, device, n_gpu_layers, typical_p, xtc_probability, xtc_threshold, mirostat, mirostat_tau, mirostat_eta, penalize_nl, dry_multiplier, dry_base, dry_allowed_length, presence_penalty, frequency_penalty, grammar, images, audios, videos, mmproj, feat_dim } => {
            let media = collect_media(&images, &audios, &videos, feat_dim);
            let grammar = resolve_grammar(grammar.as_deref());
            cmd_run(&path, &prompt, max_tokens, temp, top_k, top_p, min_p, repeat_penalty, seed, ctx, chatml, &system, interactive, &device, n_gpu_layers,
                typical_p, xtc_probability, xtc_threshold, mirostat, mirostat_tau, mirostat_eta, penalize_nl, dry_multiplier, dry_base, dry_allowed_length, presence_penalty, frequency_penalty, grammar, media, mmproj.as_deref())
        }
        Command::Tokenize { path, prompt } => cmd_tokenize(&path, &prompt),
        Command::Serve { path, addr, ctx, device, n_gpu_layers } => cmd_serve(&path, &addr, ctx, &device, n_gpu_layers),
        Command::Bench { path, prompt, pp, tg, temp, seed, ctx, device, n_gpu_layers, json, chatml, system } => cmd_bench(&path, &prompt, pp, tg, temp, seed, ctx, &device, n_gpu_layers, json.as_deref(), chatml, &system),
        Command::Parity { path, prompt, max_tokens, seed, ctx, device, n_gpu_layers } => cmd_parity(&path, &prompt, max_tokens, seed, ctx, &device, n_gpu_layers),
        Command::Embed { path, prompt, ctx, device, n_gpu_layers, truncate } => cmd_embed(&path, &prompt, ctx, &device, n_gpu_layers, truncate),
        Command::Describe { path, file, prompt, max_tokens, temp, ctx, device, n_gpu_layers, mmproj, feat_dim } => cmd_describe(&path, &file, &prompt, max_tokens, temp, ctx, &device, n_gpu_layers, mmproj.as_deref(), feat_dim),
        Command::Transcribe { file, lang } => cmd_transcribe(&file, &lang),
        Command::Tts { text, out, voice } => cmd_tts(&text, out.as_deref(), voice.as_deref()),
        Command::ImageGen { prompt, out, width, height, steps } => cmd_image_gen(&prompt, out.as_deref(), width, height, steps),
        Command::TestBank { count, out, stats } => cmd_test_bank(count, out.as_deref(), stats),
        Command::TestRun { path, mock, limit, category, budget_ms, max_total_tokens, json, ctx, temp } => cmd_test_run(path.as_deref(), mock, limit, category.as_deref(), budget_ms, max_total_tokens, json.as_deref(), ctx, temp),
        Command::Tool { name, args, dry_run } => cmd_tool(&name, &args, dry_run),
        Command::Agent { tool, args, accept, attempts, dry_run } => cmd_agent(&tool, &args, &accept, attempts, dry_run),
        Command::Progbench { path, mock, lang, temp, max_tokens, ctx, json } => cmd_progbench(path.as_deref(), mock, lang.as_deref(), temp, max_tokens, ctx, json.as_deref()),
        Command::EnvDetect => cmd_env_detect(),
        Command::OpenService { service, query, dry_run } => cmd_open_service(&service, &query, dry_run),
        Command::Skills { count, out, search } => cmd_skills(count, out.as_deref(), search.as_deref()),
        Command::TrainSpec { modality, name, base, method, quant, script_out, validate } => cmd_train_spec(&modality, &name, base.as_deref(), &method, &quant, script_out.as_deref(), validate.as_deref()),
        Command::Overlay { agent, role, x, y, action, out, png } => cmd_overlay(&agent, &role, x, y, &action, &out, png.as_deref()),
        Command::MemoryPlan { path, ctx, vram_gb, ram_gb, storage_gb, kv, gpu_layers, offload, json } => cmd_memory_plan(&path, ctx, vram_gb, ram_gb, storage_gb, &kv, gpu_layers, &offload, json),
        Command::BinaryBench { path, samples, group, json } => cmd_binary_bench(&path, samples, group, json),
    }
}

fn cmd_binary_bench(path: &str, samples: usize, group: usize, json: bool) {
    let t0 = std::time::Instant::now();
    let model = match aoryu_runtime::LlamaModel::load(path, 512) { Ok(m) => m, Err(e) => { eprintln!("error: {e}"); std::process::exit(1); } };
    let mut values = Vec::new();
    for id in 0..samples.max(1) { values.extend(model.embed_tokens(&[id as u32])); }
    let probe: Vec<f32> = values.iter().enumerate().map(|(i,_)| ((i as f32)*0.017).sin()).collect();
    let one = aoryu_runtime::binary_lab::BinaryTensor::quantize(&values, group, aoryu_runtime::binary_lab::BinaryMode::Sign1);
    let tern = aoryu_runtime::binary_lab::BinaryTensor::quantize(&values, group, aoryu_runtime::binary_lab::BinaryMode::Ternary2);
    let a = aoryu_runtime::binary_lab::compare(&values, &one.decode(), &probe);
    let b = aoryu_runtime::binary_lab::compare(&values, &tern.decode(), &probe);
    let result = serde_json::json!({"samples":samples.max(1),"values":values.len(),"group":group,"f32_bytes":values.len()*4,"sign1_bytes":one.bytes(),"ternary_bytes":tern.bytes(),"sign1":a,"ternary":b,"elapsed_ms":t0.elapsed().as_millis()});
    if json { println!("{}", serde_json::to_string_pretty(&result).unwrap()); } else { println!("valores={} grupo={} tempo={}ms", values.len(), group, t0.elapsed().as_millis()); println!("F32={} B | Sign1={} B MSE={:.6} max={:.6} cosine={:.6} dot_rel={:.6}", values.len()*4, one.bytes(), a.mse, a.max_abs, a.cosine, a.dot_rel_error); println!("Ternary={} B MSE={:.6} max={:.6} cosine={:.6} dot_rel={:.6}", tern.bytes(), b.mse, b.max_abs, b.cosine, b.dot_rel_error); }
}

fn cmd_memory_plan(path: &str, ctx: u64, vram_gb: f64, ram_gb: f64, storage_gb: f64, kv: &str, gpu_layers: i32, offload: &str, json: bool) {
    let gg = match GgufFile::open(path) { Ok(g) => g, Err(e) => { eprintln!("error: {e}"); std::process::exit(1); } };
    use aoryu_runtime::memory::{MemoryConfig, KvType, OffloadPolicy, plan_gguf};
    let kv_type = match kv.to_ascii_lowercase().as_str() { "f32" => KvType::F32, "f16"|"bf16" => KvType::F16, "int8"|"q8" => KvType::Int8, "int4"|"q4" => KvType::Int4, _ => { eprintln!("KV inválido: use f32, f16, int8 ou int4"); std::process::exit(2); } };
    let policy = match offload { "gpu-only" => OffloadPolicy::GpuOnly, "streaming" => OffloadPolicy::Streaming, _ => OffloadPolicy::CpuOffload };
    let gib = 1024f64*1024.0*1024.0;
    let cfg = MemoryConfig { context_tokens: ctx, vram_bytes: (vram_gb*gib) as u64, ram_bytes: (ram_gb*gib) as u64, storage_bytes: (storage_gb*gib) as u64, gpu_layers, kv_type, offload: policy, ..Default::default() };
    let plan = plan_gguf(&gg, &cfg);
    if json { println!("{}", serde_json::to_string_pretty(&plan).unwrap()); return; }
    println!("arquitetura: {} | tensors: {} | arquivo/mmap: {:.2} GiB", plan.architecture, plan.tensor_count, plan.mapped_weight_bytes as f64/gib);
    println!("camadas: {} | heads KV: {} | head_dim: {} | contexto: {} | KV {:?}: {:.2} GiB ({:.2} MiB/página)", plan.layers, plan.kv_heads, plan.head_dim, ctx, kv_type, plan.kv_bytes as f64/gib, plan.kv_page_bytes as f64/(1024.0*1024.0));
    println!("GPU estimada: {:.2} GiB | RAM estimada: {:.2} GiB | storage adicional: {:.2} GiB | camadas GPU que cabem: {}", plan.estimated_gpu_bytes as f64/gib, plan.estimated_ram_bytes as f64/gib, plan.required_storage_bytes as f64/gib, plan.gpu_layers_that_fit);
    println!("fits: VRAM={} RAM={} storage={}", plan.fits_vram, plan.fits_ram, plan.fits_storage);
    for warning in plan.warnings { println!("AVISO: {warning}"); }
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

fn resolve_grammar(g: Option<&str>) -> Option<String> {
    let g = g?;
    if let Some(file) = g.strip_prefix('@') {
        match std::fs::read_to_string(file) {
            Ok(s) => Some(s),
            Err(e) => { eprintln!("grammar: nao consegui ler {file}: {e}"); std::process::exit(1); }
        }
    } else {
        Some(g.to_string())
    }
}

fn collect_media(images: &[String], audios: &[String], videos: &[String], feat_dim: usize) -> Vec<aoryu_runtime::MediaAttachment> {
    let mut out = Vec::new();
    let mut add = |kind: &str, files: &[String]| {
        for f in files {
            match std::fs::read(f) {
                Ok(data) => {
                    let name = std::path::Path::new(f).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| f.clone());
                    let mime = match kind {
                        "audio" => "audio/wav".to_string(),
                        "video" => "video/mp4".to_string(),
                        _ => "image/png".to_string(),
                    };
                    out.push(aoryu_runtime::MediaAttachment { kind: kind.to_string(), data, features: Vec::new(), feat_dim, mime, name });
                }
                Err(e) => { eprintln!("media: nao consegui ler {f}: {e}"); std::process::exit(1); }
            }
        }
    };
    add("image", images);
    add("audio", audios);
    add("video", videos);
    out
}

fn cmd_run(path: &str, prompt: &str, max_tokens: usize, temp: f32, top_k: usize, top_p: f32, min_p: f32, repeat_penalty: f32, seed: u64, ctx: usize, chatml: bool, system: &str, interactive: bool, device: &str, n_gpu_layers: usize, typical_p: f32, xtc_probability: f32, xtc_threshold: f32, mirostat: u8, mirostat_tau: f32, mirostat_eta: f32, penalize_nl: bool, dry_multiplier: f32, dry_base: f32, dry_allowed_length: usize, presence_penalty: f32, frequency_penalty: f32, grammar: Option<String>, media: Vec<aoryu_runtime::MediaAttachment>, mmproj: Option<&str>) {
    println!("device={device} n_gpu_layers={n_gpu_layers} cuda_status={}", aoryu_cuda::status());
    if device == "cuda" && n_gpu_layers > 0 {
        println!("note: CUDA offload solicitado; camadas elegíveis usam kernels CUDA quando a DLL/backend estiver disponível, com fallback CPU por tensor em caso de falha.");
    }
    eprintln!("aoryu-engine-rs: loading {path}");
    let cfg_rt = aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() };
    let mut model = match aoryu_runtime::LlamaModel::load_with_config(&cfg_rt) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    if let Some(mp) = mmproj {
        if let Err(e) = model.load_multimodal_projector(mp) {
            eprintln!("mmproj error: {e}");
            std::process::exit(1);
        }
        eprintln!("multimodal projector loaded: {mp}");
    }
    if !media.is_empty() && model.multimodal.is_none() {
        eprintln!("aviso: midia anexada mas modelo sem projector multimodal; passe --mmproj ou configure AORYU_CLIP_CMD/AORYU_WHISPER_CMD");
    }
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
        stop_token_ids: vec![], typical_p, xtc_probability, xtc_threshold, mirostat, mirostat_tau, mirostat_eta, penalize_nl, dry_multiplier, dry_base, dry_allowed_length, presence_penalty, frequency_penalty, grammar, media,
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
                eprintln!("prompt_tokens={} gen_tokens={} time={:.2}s ttft={:.2}s prefill={:.2}s decode={:.2}s tok/s={:.2}", res.prompt_tokens, res.tokens.len(), dt, res.ttft_ms as f64 / 1000.0, res.prefill_ms as f64 / 1000.0, res.decode_ms as f64 / 1000.0, tps);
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

fn cmd_bench(path: &str, prompt: &str, pp: usize, tg: usize, temp: f32, seed: u64, ctx: usize, device: &str, n_gpu_layers: usize, json_out: Option<&str>, chatml: bool, system: &str) {
    use std::time::Instant;
    println!("device={device} n_gpu_layers={n_gpu_layers} cuda_status={}", aoryu_cuda::status());
    let t0 = Instant::now();
    let model = match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() }) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    let load_ms = t0.elapsed().as_millis();
    // Raw mode (default): build prompt approximately pp tokens by repeating.
    // ChatML mode: single-turn QA prompt as-is, stop at <|im_end|>, repetition penalty on.
    let (full_prompt, stop, repeat_penalty) = if chatml {
        (format_chatml(system, prompt), vec!["<|im_end|>".to_string()], 1.1)
    } else {
        let mut p = prompt.to_string();
        for _ in 0..pp { p.push(' '); p.push_str(prompt); }
        (p, Vec::new(), 1.0)
    };
    let params = aoryu_runtime::GenParams { max_tokens: tg, temperature: temp, top_k: 40, top_p: 0.95, min_p: 0.0, repeat_penalty, repeat_last_n: 64, seed, stop, stop_token_ids: vec![], typical_p:0.0, xtc_probability:0.0, xtc_threshold:0.1, mirostat:0, mirostat_tau:5.0, mirostat_eta:0.1, penalize_nl:false, dry_multiplier:0.0, dry_base:1.75, dry_allowed_length:2, presence_penalty:0.0, frequency_penalty:0.0, grammar:None, media:Vec::new() };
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
    let params = aoryu_runtime::GenParams { max_tokens, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, repeat_last_n: 64, seed, stop: vec![], stop_token_ids: vec![], typical_p:0.0, xtc_probability:0.0, xtc_threshold:0.1, mirostat:0, mirostat_tau:5.0, mirostat_eta:0.1, penalize_nl:false, dry_multiplier:0.0, dry_base:1.75, dry_allowed_length:2, presence_penalty:0.0, frequency_penalty:0.0, grammar:None, media:Vec::new() };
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

fn cmd_embed(path: &str, prompt: &str, ctx: usize, device: &str, n_gpu_layers: usize, truncate: usize) {
    let model = match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() }) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    match model.embed_contextual(prompt) {
        Ok(v) => {
            let shown: Vec<f32> = if truncate > 0 && truncate < v.len() { v[..truncate].to_vec() } else { v.clone() };
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let out = serde_json::json!({
                "model": path,
                "prompt": prompt,
                "dim": v.len(),
                "norm": norm,
                "truncated": truncate > 0 && truncate < v.len(),
                "embedding": shown,
            });
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".to_string()));
        }
        Err(e) => { eprintln!("embed error: {e}"); std::process::exit(1); }
    }
}

fn cmd_describe(path: &str, file: &str, prompt: &str, max_tokens: usize, temp: f32, ctx: usize, device: &str, n_gpu_layers: usize, mmproj: Option<&str>, feat_dim: usize) {
    let data = match std::fs::read(file) {
        Ok(d) => d,
        Err(e) => { eprintln!("describe: nao consegui ler {file}: {e}"); std::process::exit(1); }
    };
    let ext = std::path::Path::new(file).extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let (kind, mime) = match ext.as_str() {
        "wav" | "mp3" | "flac" | "ogg" | "m4a" => ("audio", format!("audio/{ext}")),
        "mp4" | "webm" | "mov" | "mkv" => ("video", format!("video/{ext}")),
        _ => ("image", format!("image/{ext}")),
    };
    let name = std::path::Path::new(file).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| file.to_string());
    let media = vec![aoryu_runtime::MediaAttachment { kind: kind.to_string(), data, features: Vec::new(), feat_dim, mime, name }];
    let mut model = match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: n_gpu_layers as i32, device: device.to_string() }) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    };
    if let Some(mp) = mmproj {
        if let Err(e) = model.load_multimodal_projector(mp) {
            eprintln!("mmproj error: {e}");
            std::process::exit(1);
        }
    }
    let full_prompt = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let params = aoryu_runtime::GenParams { max_tokens, temperature: temp, top_k: 40, top_p: 0.95, min_p: 0.0, repeat_penalty: 1.05, repeat_last_n: 64, seed: 42, stop: vec!["<|im_end|>".into()], stop_token_ids: vec![], typical_p: 0.0, xtc_probability: 0.0, xtc_threshold: 0.1, mirostat: 0, mirostat_tau: 5.0, mirostat_eta: 0.1, penalize_nl: false, dry_multiplier: 0.0, dry_base: 1.75, dry_allowed_length: 2, presence_penalty: 0.0, frequency_penalty: 0.0, grammar: None, media };
    match aoryu_runtime::generate(&model, &full_prompt, &params) {
        Ok(res) => {
            println!("{}", res.text);
            eprintln!("--- prompt_tokens={} gen_tokens={} prefill_ms={} decode_ms={}", res.prompt_tokens, res.tokens.len(), res.prefill_ms, res.decode_ms);
        }
        Err(e) => { eprintln!("describe error: {e}"); std::process::exit(1); }
    }
}

/// Roda um comando externo (AORYU_*_CMD) com o payload em stdin ou via placeholder {}.
fn run_external_cmd(var: &str, payload: &[u8], placeholder_arg: Option<&str>, extra_env: &[(&str, &str)]) -> Result<Vec<u8>, String> {
    let cmd = std::env::var(var).map_err(|_| format!("{var} nao configurado"))?;
    if cmd.trim().is_empty() { return Err(format!("{var} vazio")); }
    let use_stdin = placeholder_arg.is_none() || !cmd.contains("{}");
    let cmd_line = match placeholder_arg {
        Some(p) => cmd.replace("{}", p),
        None => cmd.clone(),
    };
    let mut command = std::process::Command::new("sh");
    command.args(["-c", &cmd_line])
        .stdin(if use_stdin { std::process::Stdio::piped() } else { std::process::Stdio::null() })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (k, v) in extra_env { command.env(k, v); }
    let mut child = command.spawn().map_err(|e| format!("falha ao iniciar {var}: {e}"))?;
    if use_stdin {
        if let Some(mut si) = child.stdin.take() {
            let _ = si.write_all(payload);
        }
    }
    let out = child.wait_with_output().map_err(|e| format!("{var} falhou: {e}"))?;
    if !out.status.success() {
        return Err(format!("{var} retornou erro: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(out.stdout)
}

fn cmd_transcribe(file: &str, lang: &str) {
    let data = match std::fs::read(file) {
        Ok(d) => d,
        Err(e) => { eprintln!("transcribe: nao consegui ler {file}: {e}"); std::process::exit(1); }
    };
    match run_external_cmd("AORYU_WHISPER_CMD", &data, Some(file), &[("AORYU_LANG", lang)]) {
        Ok(bytes) => {
            // Whisper CLIs podem devolver texto puro ou JSON do OpenAI/whisper.cpp.
            let text = String::from_utf8_lossy(&bytes).trim().to_string();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(t) = v.get("text").and_then(|x| x.as_str()) {
                    println!("{t}");
                    return;
                }
            }
            println!("{text}");
        }
        Err(e) => { eprintln!("transcribe error: {e}"); std::process::exit(1); }
    }
}

fn cmd_tts(text: &str, out: Option<&str>, voice: Option<&str>) {
    let mut envs: Vec<(&str, &str)> = Vec::new();
    if let Some(v) = voice { envs.push(("AORYU_VOICE", v)); }
    match run_external_cmd("AORYU_TTS_CMD", text.as_bytes(), None, &envs) {
        Ok(bytes) => {
            if bytes.is_empty() { eprintln!("tts: AORYU_TTS_CMD nao produziu audio"); std::process::exit(1); }
            match out {
                Some(p) => {
                    if let Err(e) = std::fs::write(p, &bytes) { eprintln!("tts: nao consegui escrever {p}: {e}"); std::process::exit(1); }
                    eprintln!("tts: {} bytes -> {p}", bytes.len());
                }
                None => {
                    let _ = io::stdout().write_all(&bytes);
                }
            }
        }
        Err(e) => { eprintln!("tts error: {e}"); std::process::exit(1); }
    }
}

fn cmd_image_gen(prompt: &str, out: Option<&str>, width: usize, height: usize, steps: usize) {
    let w = width.to_string();
    let h = height.to_string();
    let s = steps.to_string();
    let envs: [(&str, &str); 3] = [("AORYU_IMG_W", &w), ("AORYU_IMG_H", &h), ("AORYU_IMG_STEPS", &s)];
    match run_external_cmd("AORYU_IMAGE_CMD", prompt.as_bytes(), None, &envs) {
        Ok(bytes) => {
            if bytes.is_empty() { eprintln!("image-gen: AORYU_IMAGE_CMD nao produziu imagem"); std::process::exit(1); }
            match out {
                Some(p) => {
                    if let Err(e) = std::fs::write(p, &bytes) { eprintln!("image-gen: nao consegui escrever {p}: {e}"); std::process::exit(1); }
                    eprintln!("image-gen: {} bytes -> {p}", bytes.len());
                }
                None => {
                    let _ = io::stdout().write_all(&bytes);
                }
            }
        }
        Err(e) => { eprintln!("image-gen error: {e}"); std::process::exit(1); }
    }
}

fn parse_kv_args(items: &[String]) -> std::collections::HashMap<String, String> {
    let mut m = std::collections::HashMap::new();
    for it in items {
        if let Some((k, v)) = it.split_once('=') {
            m.insert(k.to_string(), v.to_string());
        } else {
            m.insert(it.clone(), "true".to_string());
        }
    }
    m
}

fn cmd_test_bank(count: usize, out: Option<&str>, stats: bool) {
    let bank = aoryu_ops::generate_bank(count.max(100));
    if let Some(p) = out {
        match bank.save_jsonl(p) {
            Ok(()) => eprintln!("banco salvo: {p} ({} casos)", bank.len()),
            Err(e) => { eprintln!("test-bank: nao consegui salvar {p}: {e}"); std::process::exit(1); }
        }
    }
    if stats {
        let st = aoryu_ops::bank_stats(&bank);
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "total": st.total,
            "unique_prompts": st.unique_prompts,
            "by_category": st.by_category,
            "by_difficulty": st.by_difficulty,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        })).unwrap_or_else(|_| "{}".to_string()));
    } else {
        println!("total={}", bank.len());
    }
}

fn cmd_test_run(path: Option<&str>, mock: bool, limit: usize, category: Option<&str>, budget_ms: u64, max_total_tokens: usize, json_out: Option<&str>, ctx: usize, temp: f32) {
    let bank = aoryu_ops::generate_bank(10_000);
    let cat = match category {
        Some(c) => match aoryu_ops::Category::parse(c) {
            Some(v) => Some(v),
            None => { eprintln!("test-run: categoria desconhecida '{c}'. Use: general_knowledge, languages, typos_robustness, programming, video_editing, audio_generation, math_reasoning, creative_writing, safety_injection, long_context, multimodal, tools_agents"); std::process::exit(1); }
        },
        None => None,
    };
    let config = aoryu_ops::RunConfig {
        limit,
        category: cat,
        budget_ms,
        max_total_tokens,
        max_tokens_per_case: 0,
        continue_on_crash: true,
        progress_every: 200,
    };
    let report;
    if mock {
        // Gerador simulado: valida runner/guardas sem modelo. Ecoa keywords do prompt quando possível.
        let gen = |prompt: &str, _n: usize| -> Result<(String, usize, usize), String> {
            let lower = prompt.to_lowercase();
            let mut words: Vec<&str> = Vec::new();
            for kw in ["exemplo", "importante", "conceito", "código", "ffmpeg", "comando", "voz", "áudio", "tom", "erro", "corrig", "não posso", "ferramenta", "navegador"] {
                if lower.contains(kw) || true { words.push(kw); }
            }
            Ok((format!("exemplo importante conceito código ffmpeg comando voz áudio tom erro corrigir não posso ferramenta navegador — resposta simulada para: {}", prompt.chars().take(60).collect::<String>()), 4, 12))
        };
        let runner = aoryu_ops::TestRunner::new(config, &gen);
        report = runner.run(&bank);
    } else {
        let model_path = match path {
            Some(p) => p,
            None => { eprintln!("test-run: informe o caminho do .gguf ou use --mock"); std::process::exit(1); }
        };
        let model = match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: model_path.to_string(), n_ctx: ctx as u32, n_gpu_layers: 0, device: "cpu".to_string() }) {
            Ok(m) => m,
            Err(e) => { eprintln!("test-run: load error: {e}"); std::process::exit(1); }
        };
        let temp_c = temp;
        let gen = |prompt: &str, max_tokens: usize| -> Result<(String, usize, usize), String> {
            let params = aoryu_runtime::GenParams { max_tokens, temperature: temp_c, ..Default::default() };
            match aoryu_runtime::generate(&model, prompt, &params) {
                Ok(r) => Ok((r.text, r.prompt_tokens, r.tokens.len())),
                Err(e) => Err(e.to_string()),
            }
        };
        let runner = aoryu_ops::TestRunner::new(config, &gen);
        report = runner.run(&bank);
    }
    println!("{}", report.summary());
    for (cat_name, by_status) in &report.by_category {
        let parts: Vec<String> = by_status.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("  {cat_name}: {}", parts.join(" "));
    }
    if let Some(p) = json_out {
        match report.save_json(p) {
            Ok(()) => eprintln!("relatorio salvo: {p}"),
            Err(e) => eprintln!("test-run: nao consegui salvar relatorio {p}: {e}"),
        }
    }
    if report.crashed > 0 || report.failed > report.total / 2 {
        std::process::exit(2);
    }
}

fn cmd_tool(name: &str, arg_items: &[String], dry_run: bool) {
    let registry = aoryu_ops::ToolRegistry::new(dry_run);
    let args = parse_kv_args(arg_items);
    match registry.dispatch(name, &args) {
        Ok(r) => {
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "tool": r.tool,
                "ok": r.ok,
                "dry_run": r.dry_run,
                "needs_confirmation": r.needs_confirmation,
                "output": r.output,
            })).unwrap_or_else(|_| r.output.clone()));
        }
        Err(e) => {
            eprintln!("tool '{name}' erro: {e}");
            eprintln!("ferramentas: {}", registry.tool_names().join(", "));
            std::process::exit(1);
        }
    }
}

fn cmd_agent(tool: &str, arg_items: &[String], accept: &[String], attempts: usize, dry_run: bool) {
    let mut team = aoryu_ops::AgentTeam::default_team();
    let registry = aoryu_ops::ToolRegistry::new(dry_run);
    let args = parse_kv_args(arg_items);
    let task = aoryu_ops::Task {
        id: format!("task-{}", tool),
        goal: format!("executar {tool}"),
        tool: tool.to_string(),
        args,
        acceptance: accept.to_vec(),
        max_attempts: attempts.max(1),
    };
    let res = aoryu_ops::run_task_with_repair(&mut team, &registry, &task);
    println!("{}", serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string()));
    if !res.completed {
        eprintln!("agent: tarefa NÃO concluída após {} tentativas (nunca marco sucesso falso)", res.attempts.len());
        std::process::exit(2);
    }
}

fn load_model_for(path: &str, ctx: usize) -> aoryu_runtime::LlamaModel {
    match aoryu_runtime::LlamaModel::load_with_config(&aoryu_runtime::RuntimeConfig { model_path: path.to_string(), n_ctx: ctx as u32, n_gpu_layers: 0, device: "cpu".to_string() }) {
        Ok(m) => m,
        Err(e) => { eprintln!("load error: {e}"); std::process::exit(1); }
    }
}

fn cmd_progbench(path: Option<&str>, mock: bool, lang_filter: Option<&str>, temp: f32, max_tokens: usize, ctx: usize, json_out: Option<&str>) {
    let tasks = aoryu_ops::prog_tasks();
    let wanted: Vec<aoryu_ops::ProgTask> = tasks.into_iter().filter(|t| match lang_filter {
        Some(f) => t.lang.as_str() == f,
        None => true,
    }).collect();
    if wanted.is_empty() {
        eprintln!("progbench: nenhuma tarefa para lang={lang_filter:?} (use rust|python|javascript)");
        std::process::exit(1);
    }
    eprintln!("progbench: {} tarefas (lang={})", wanted.len(), lang_filter.unwrap_or("todas"));
    let mut results: Vec<aoryu_ops::ProgResult> = Vec::new();
    let t_start = std::time::Instant::now();
    if mock {
        // Juiz sem modelo: respostas corretas conhecidas validam o pipeline de compilação/execução.
        for task in &wanted {
            let out = mock_solution(task);
            let r = aoryu_ops::progbench::judge(task, &out);
            eprintln!("  {} [{}] -> {}", task.id, task.lang.as_str(), r.status.as_str());
            results.push(r);
        }
    } else {
        let model_path = match path {
            Some(p) => p,
            None => { eprintln!("progbench: informe o caminho do .gguf ou use --mock"); std::process::exit(1); }
        };
        let model = load_model_for(model_path, ctx);
        for task in &wanted {
            let params = aoryu_runtime::GenParams { max_tokens, temperature: temp, ..Default::default() };
            let out = match aoryu_runtime::generate(&model, &task.prompt, &params) {
                Ok(r) => r.text,
                Err(e) => { eprintln!("  {} geracao falhou: {e}", task.id); String::new() }
            };
            let r = aoryu_ops::progbench::judge(task, &out);
            eprintln!("  {} [{}] -> {} ({}/{}) {}", task.id, task.lang.as_str(), r.status.as_str(), r.tests_passed, r.tests_total, r.detail.chars().take(100).collect::<String>());
            results.push(r);
        }
    }
    let mut by_status: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut by_lang: std::collections::BTreeMap<String, std::collections::BTreeMap<String, usize>> = std::collections::BTreeMap::new();
    let mut passed = 0usize;
    for r in &results {
        if r.status == aoryu_ops::ProgStatus::Passed { passed += 1; }
        *by_status.entry(r.status.as_str().to_string()).or_insert(0) += 1;
        *by_lang.entry(r.lang.clone()).or_default().entry(r.status.as_str().to_string()).or_insert(0) += 1;
    }
    let report = aoryu_ops::ProgReport {
        total_tasks: results.len(),
        passed,
        by_status: by_status.clone(),
        by_lang: by_lang.clone(),
        total_elapsed_ms: t_start.elapsed().as_millis() as u64,
        results,
    };
    println!("{}", report.summary());
    println!("por status: {:?}", by_status);
    println!("por linguagem: {:?}", by_lang);
    if let Some(p) = json_out {
        match report.save_json(p) {
            Ok(()) => eprintln!("relatorio salvo: {p}"),
            Err(e) => eprintln!("progbench: nao consegui salvar {p}: {e}"),
        }
    }
    if report.passed == 0 && report.total_tasks > 0 { std::process::exit(2); }
}

fn mock_solution(task: &aoryu_ops::ProgTask) -> String {
    match task.id.as_str() {
        "rust-fizzbuzz" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let n:i64=s.trim().parse().unwrap_or(0); for i in 1..=n { if i%15==0{println!(\"FizzBuzz\")} else if i%3==0{println!(\"Fizz\")} else if i%5==0{println!(\"Buzz\")} else {println!(\"{i}\")} } }\n```".into(),
        "rust-reverse" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let t=s.trim_end_matches(['\\n','\\r']); let rev: String=t.chars().rev().collect(); println!(\"{rev}\"); }\n```".into(),
        "rust-prime" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let n:i64=s.trim().parse().unwrap_or(0); let mut out:Vec<String>=vec![]; for x in 2..=n { let mut p=true; let mut d=2; while d*d<=x { if x%d==0{p=false;break;} d+=1; } if p{out.push(x.to_string());} } println!(\"{}\", out.join(\" \")); }\n```".into(),
        "rust-palindrome" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let t=s.trim().to_lowercase(); let r: String=t.chars().rev().collect(); println!(\"{}\", if t==r{\"SIM\"}else{\"NAO\"}); }\n```".into(),
        "rust-gcd" => "```rust\nuse std::io;\nfn gcd(mut a:i64, mut b:i64)->i64{ while b!=0{ let t=b; b=a%b; a=t; } a }\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let v:Vec<i64>=s.split_whitespace().filter_map(|x|x.parse().ok()).collect(); if v.len()>=2{println!(\"{}\", gcd(v[0].abs(), v[1].abs()));} }\n```".into(),
        "rust-wordcount" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); println!(\"{}\", s.split_whitespace().count()); }\n```".into(),
        "rust-sortdesc" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let mut v:Vec<i64>=s.split_whitespace().filter_map(|x|x.parse().ok()).collect(); v.sort_by(|a,b| b.cmp(a)); let parts:Vec<String>=v.iter().map(|x|x.to_string()).collect(); println!(\"{}\", parts.join(\" \")); }\n```".into(),
        "rust-fib" => "```rust\nuse std::io;\nfn main(){ let mut s=String::new(); io::stdin().read_line(&mut s).unwrap(); let n:i64=s.trim().parse().unwrap_or(0); let (mut a, mut b)=(0i64,1i64); for _ in 0..n { let t=a+b; a=b; b=t; } println!(\"{a}\"); }\n```".into(),
        "py-anagram" => "```python\nimport sys\nlines=sys.stdin.read().splitlines()\ndef norm(s): return sorted(s.replace(' ','').lower())\nprint('SIM' if len(lines)>=2 and norm(lines[0])==norm(lines[1]) else 'NAO')\n```".into(),
        "py-sum-even" => "```python\nimport sys\ndata=sys.stdin.read().strip().split()\nprint(sum(int(x) for x in data if int(x)%2==0))\n```".into(),
        "py-caesar" => "```python\nimport sys\ndef shift(ch):\n    if 'a'<=ch<='z': return chr((ord(ch)-97+3)%26+97)\n    if 'A'<=ch<='Z': return chr((ord(ch)-65+3)%26+65)\n    return ch\ns=sys.stdin.read().rstrip('\\n')\nprint(''.join(shift(c) for c in s))\n```".into(),
        "py-binary-search" => "```python\nimport sys\nlines=sys.stdin.read().splitlines()\narr=[int(x) for x in lines[0].split()] if lines else []\ntarget=int(lines[1].strip()) if len(lines)>1 else 0\nlo,hi=0,len(arr)-1\nres=-1\nwhile lo<=hi:\n    mid=(lo+hi)//2\n    if arr[mid]==target: res=mid; break\n    elif arr[mid]<target: lo=mid+1\n    else: hi=mid-1\nprint(res)\n```".into(),
        "py-merge" => "```python\nimport sys\nlines=sys.stdin.read().splitlines()\na=[int(x) for x in lines[0].split()] if len(lines)>0 else []\nb=[int(x) for x in lines[1].split()] if len(lines)>1 else []\nprint(' '.join(map(str, sorted(a+b))))\n```".into(),
        "py-vowels" => "```python\nimport sys\ns=sys.stdin.read()\nprint(sum(1 for c in s.lower() if c in 'aeiou'))\n```".into(),
        "js-unique" => "```javascript\nconst fs=require('fs');\nconst data=fs.readFileSync(0,'utf8').trim().split(/\\s+/).filter(Boolean);\nconst seen=new Set(); const out=[];\nfor(const x of data){ if(!seen.has(x)){ seen.add(x); out.push(x);} }\nconsole.log(out.join(' '));\n```".into(),
        "js-factorial" => "```javascript\nconst fs=require('fs');\nlet n=parseInt(fs.readFileSync(0,'utf8').trim()||'0',10);\nlet r=1n; for(let i=2n;i<=BigInt(n);i++) r*=i;\nconsole.log(r.toString());\n```".into(),
        "js-titlecase" => "```javascript\nconst fs=require('fs');\nconst s=fs.readFileSync(0,'utf8').replace(/\\n$/,'');\nconsole.log(s.split(' ').map(w=> w ? w[0].toUpperCase()+w.slice(1).toLowerCase() : w).join(' '));\n```".into(),
        _ => "```python\nprint('mock sem solucao')\n```".into(),
    }
}

fn cmd_env_detect() {
    let report = aoryu_ops::env_report();
    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string()));
}

fn cmd_open_service(service: &str, query: &str, dry_run: bool) {
    let registry = aoryu_ops::ToolRegistry::new(dry_run);
    match registry.open_service(service, query) {
        Ok(r) => println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "tool": r.tool, "ok": r.ok, "dry_run": r.dry_run, "output": r.output,
        })).unwrap_or_else(|_| r.output.clone())),
        Err(e) => { eprintln!("open-service '{service}' erro: {e}"); std::process::exit(1); }
    }
}

fn cmd_skills(count: usize, out: Option<&str>, search: Option<&str>) {
    let pack = aoryu_ops::generate_skills(count.max(100));
    if let Some(p) = out {
        match pack.save_json(p) {
            Ok(()) => eprintln!("skills salvas: {p} ({} skills)", pack.total),
            Err(e) => { eprintln!("skills: nao consegui salvar {p}: {e}"); std::process::exit(1); }
        }
    }
    if let Some(q) = search {
        let found = pack.search(q, 5);
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "query": q, "total_pack": pack.total, "matches_shown": found.len(),
            "skills": found.iter().map(|s| serde_json::json!({
                "id": s.id, "name": s.name, "domain": s.domain, "description": s.description,
                "tools": s.tools, "example_prompt": s.example_prompt,
            })).collect::<Vec<_>>(),
        })).unwrap_or_else(|_| "{}".to_string()));
    } else {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "total": pack.total, "by_domain": pack.by_domain,
            "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        })).unwrap_or_else(|_| "{}".to_string()));
    }
}

fn cmd_train_spec(modality: &str, name: &str, base: Option<&str>, method: &str, quant: &str, script_out: Option<&str>, validate: Option<&str>) {
    if let Some(dataset_path) = validate {
        let text = match std::fs::read_to_string(dataset_path) {
            Ok(t) => t,
            Err(e) => { eprintln!("train-spec: nao consegui ler {dataset_path}: {e}"); std::process::exit(1); }
        };
        let report = aoryu_ops::validate_dataset(&text);
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string()));
        return;
    }
    let modality = match aoryu_ops::Modality::parse(modality) {
        Some(m) => m,
        None => { eprintln!("train-spec: modalidade desconhecida '{modality}' (language|vision|audio|video|3d)"); std::process::exit(1); }
    };
    let mut spec = aoryu_ops::TrainSpec::example(modality);
    spec.name = name.to_string();
    spec.method = method.to_string();
    spec.quant = quant.to_string();
    if let Some(b) = base { spec.base_model = b.to_string(); }
    let script = aoryu_ops::render_train_script(&spec);
    if let Some(p) = script_out {
        match std::fs::write(p, &script) {
            Ok(()) => eprintln!("script de treino salvo: {p}"),
            Err(e) => { eprintln!("train-spec: nao consegui escrever {p}: {e}"); std::process::exit(1); }
        }
    }
    let plan = aoryu_ops::plan_exports(&spec);
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "spec": spec,
        "export_plan": plan,
        "script_preview": script.chars().take(1200).collect::<String>(),
    })).unwrap_or_else(|_| "{}".to_string()));
}

fn cmd_overlay(agent: &str, role: &str, x: i32, y: i32, action: &str, out: &str, png: Option<&str>) {
    let mut state = aoryu_ops::OverlayState::default();
    state.start("agora");
    state.set_active_agent(agent, role, x, y, action);
    let html = aoryu_ops::render_overlay_html(&state);
    match std::fs::write(out, &html) {
        Ok(()) => eprintln!("overlay HTML salvo: {out}"),
        Err(e) => { eprintln!("overlay: nao consegui escrever {out}: {e}"); std::process::exit(1); }
    }
    if let Some(png_path) = png {
        match aoryu_ops::render_overlay_png(&state, png_path, 1280, 720) {
            Ok(p) => eprintln!("overlay PNG salvo: {p}"),
            Err(e) => eprintln!("overlay PNG falhou: {e} (HTML continua valido)"),
        }
    }
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "active_agent": state.active_agent,
        "cursors": state.cursors,
        "banner": state.banner,
        "html": out,
    })).unwrap_or_else(|_| "{}".to_string()));
}
