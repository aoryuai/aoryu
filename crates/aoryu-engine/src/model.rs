//! Forward pass nativo de LLM (arquiteturas Qwen2 e Llama com bias opcional).
//!
//! Implementação própria em Rust puro: embedding, RMSNorm, RoPE (estilo
//! NeoX), atenção com GQA e KV cache, FFN SwiGLU, projeção final e amostragem
//! (greedy ou temperatura + top_p). Nada aqui chama llama.cpp ou qualquer
//! runtime externo.

use crate::cuda::Cuda;
use crate::device::DevicePreference;
use crate::gguf::{GgufFile, TensorType};
use crate::quant::{dequant_row, matvec};
use crate::tokenizer::Tokenizer;
use aoryu_core::{AoryuError, ResourcesConfig, Result};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub context_length: usize,
    pub vocab_size: usize,
}

impl ModelConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g
            .meta_str("general.architecture")
            .unwrap_or("llama")
            .to_string();
        // O motor aceita qualquer nome de arquitetura lido do GGUF.
        // O forward pass foi desenhado para qwen2/llama; arquiteturas exóticas
        // podem exigir ajustes nos nomes dos tensores. Suporte completo para
        // qwen35 (SSM/híbrido) e gemma4 está em desenvolvimento.
        let get_u = |suffix: &str| -> Result<u64> {
            let key = format!("{arch}.{suffix}");
            g.meta_u64(&key)
                .ok_or_else(|| AoryuError::other(format!("GGUF sem metadado obrigatório {key}")))
        };
        let n_layer = get_u("block_count")? as usize;
        let n_embd = get_u("embedding_length")? as usize;
        let n_ff = get_u("feed_forward_length")? as usize;
        let n_head = get_u("attention.head_count")? as usize;
        let n_head_kv = g
            .meta_u64(&format!("{arch}.attention.head_count_kv"))
            .map(|v| v as usize)
            .unwrap_or(n_head);
        let head_dim = n_embd
            .checked_div(n_head)
            .filter(|d| *d > 0)
            .ok_or_else(|| AoryuError::other("GGUF: head_count inválido"))?;
        if n_head == 0 || n_head % n_head_kv.max(1) != 0 {
            return Err(AoryuError::other(format!(
                "GGUF: head_count={n_head} incompatível com head_count_kv={n_head_kv}"
            )));
        }
        let eps = g
            .meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5) as f32;
        let rope_theta = g
            .meta_f64(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000.0) as f32;
        let context_length = g
            .meta_u64(&format!("{arch}.context_length"))
            .map(|v| v as usize)
            .unwrap_or(4096);
        let vocab_size = g
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                crate::gguf::MetaValue::Array(a) => Some(a.len()),
                _ => None,
            })
            .ok_or_else(|| AoryuError::other("GGUF sem tokenizer.ggml.tokens"))?;
        Ok(Self {
            architecture: arch,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            eps,
            rope_theta,
            context_length,
            vocab_size,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    /// <= 0.0 = greedy (determinístico).
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.7,
            top_p: 0.9,
            seed: 42,
        }
    }
}

pub struct Engine {
    pub gguf: GgufFile,
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    /// Dispositivo em uso: "cpu" ou "cuda: <nome da GPU>".
    pub device: String,
    /// Motivo do fallback para CPU (quando houve).
    pub gpu_note: Option<String>,
    cuda: Option<Cuda>,
    /// Tensores 1-D F32 pré-carregados (norms e biases).
    f32w: HashMap<String, Vec<f32>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    inv_freq: Vec<f32>,
    stop_ids: Vec<u32>,
    max_seq: usize,
    cur_len: usize,
    threads: usize,
}

fn tensor_parts<'a>(
    gguf: &'a GgufFile,
    name: &str,
) -> Result<(&'a crate::gguf::TensorInfo, &'a [u8])> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| AoryuError::other(format!("tensor ausente no GGUF: {name}")))?;
    let data = &gguf.data[info.offset..info.offset + info.byte_size];
    Ok((info, data))
}

fn matvec_weight(
    gguf: &GgufFile,
    name: &str,
    x: &[f32],
    y: &mut [f32],
    threads: usize,
) -> Result<()> {
    let (info, data) = tensor_parts(gguf, name)?;
    let cols = info.cols();
    let rows = info.rows();
    if x.len() != cols {
        return Err(AoryuError::other(format!(
            "matvec {name}: entrada {} != colunas {}",
            x.len(),
            cols
        )));
    }
    if y.len() != rows {
        return Err(AoryuError::other(format!(
            "matvec {name}: saída {} != linhas {}",
            y.len(),
            rows
        )));
    }
    matvec(info.ty, data, rows, cols, x, y, threads)
}

/// Lê a linha `row` de uma matriz de embedding/linear como vetor f32.
fn row_vector(gguf: &GgufFile, name: &str, row: usize, cols: usize) -> Result<Vec<f32>> {
    let (info, data) = tensor_parts(gguf, name)?;
    if row >= info.rows() {
        return Err(AoryuError::other(format!(
            "token fora do vocabulário: {row}"
        )));
    }
    let rb = info.ty.row_byte_len(cols).ok_or_else(|| {
        AoryuError::other(format!(
            "tensor {name}: tipo {} não alinha com {cols}",
            info.ty.name()
        ))
    })?;
    let row_data = &data[row * rb..(row + 1) * rb];
    let mut out = vec![0.0f32; cols];
    dequant_row(info.ty, row_data, cols, &mut out)?;
    Ok(out)
}

fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv = 1.0 / ((ss / x.len().max(1) as f64) + eps as f64).sqrt() as f32;
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, inv_freq: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for j in 0..half {
            let angle = pos as f32 * inv_freq[j];
            let (s, c) = angle.sin_cos();
            let x0 = vec[base + j];
            let x1 = vec[base + j + half];
            vec[base + j] = x0 * c - x1 * s;
            vec[base + j + half] = x0 * s + x1 * c;
        }
    }
}

fn add_bias(f32w: &HashMap<String, Vec<f32>>, name: &str, v: &mut [f32]) {
    if let Some(b) = f32w.get(name) {
        if b.len() == v.len() {
            for i in 0..v.len() {
                v[i] += b[i];
            }
        }
    }
}

fn next_rand(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn sample_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return best as u32;
    }
    let inv = 1.0f64 / temperature as f64;
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probs: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| ((((v as f64 - max) * inv).exp()) as f32, i as u32))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.0).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
                if v > acc.1 {
                    (i, v)
                } else {
                    acc
                }
            })
            .0 as u32;
    }
    for p in probs.iter_mut() {
        p.0 /= sum;
    }
    probs.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut acc = 0.0f32;
    let mut cutoff = probs.len();
    for (i, p) in probs.iter().enumerate() {
        acc += p.0;
        if acc >= top_p && top_p > 0.0 && top_p < 1.0 {
            cutoff = i + 1;
            break;
        }
    }
    probs.truncate(cutoff);
    let total: f32 = probs.iter().map(|p| p.0).sum();
    let r = (next_rand(rng) as f64 / (u64::MAX as f64)) as f32;
    let mut c = 0.0f32;
    let mut last = probs.first().map(|p| p.1).unwrap_or(0);
    for (p, id) in &probs {
        last = *id;
        c += p / total;
        if r < c {
            return *id;
        }
    }
    last
}

impl Engine {
    /// Motor na CPU (padrão compatível). Para GPU/auto use `new_with_options`.
    pub fn new(path: &Path, max_seq: usize, threads: Option<usize>) -> Result<Self> {
        Self::new_with_options(
            path,
            max_seq,
            threads,
            DevicePreference::Cpu,
            &ResourcesConfig::default(),
        )
    }

    /// Carrega o GGUF e escolhe o dispositivo respeitando os tetos de RAM/VRAM.
    /// `Auto`: tenta CUDA (NVIDIA) se os pesos couberem no teto de VRAM;
    /// senão cai para CPU com o motivo em `gpu_note`.
    pub fn new_with_options(
        path: &Path,
        max_seq: usize,
        threads: Option<usize>,
        device: DevicePreference,
        resources: &ResourcesConfig,
    ) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        if tokenizer.vocab_size() < cfg.vocab_size {
            return Err(AoryuError::other("GGUF: vocabulário inconsistente"));
        }
        let sys = aoryu_core::sysinfo::collect();
        let file_mb = (gguf.data.len() as u64) / (1024 * 1024);
        let ram_budget = resources.ram_budget_mb(sys.ram_total_mb);
        if ram_budget > 0 && file_mb > ram_budget {
            return Err(AoryuError::other(format!(
                "recusado pelos tetos de RAM: modelo tem ~{file_mb} MB e o teto é {ram_budget} MB (ajuste [resources] no config)"
            )));
        }
        let mut cuda: Option<Cuda> = None;
        let mut gpu_note: Option<String> = None;
        let mut device_label = "cpu".to_string();
        if device != DevicePreference::Cpu {
            let report = crate::device::detect_device_report();
            if matches!(device, DevicePreference::Auto | DevicePreference::Cuda) {
                if report.cuda_available {
                    match Cuda::open(cfg.n_embd.max(cfg.n_ff), cfg.vocab_size) {
                        Ok(mut cu) => {
                            let vram_total = sys.vram_total_mb.or(Some(cu.vram_total_mb));
                            let budget_mb = resources.vram_budget_mb(vram_total);
                            let mut total_bytes: u64 = 0;
                            let mut items: Vec<&crate::gguf::TensorInfo> = Vec::new();
                            for t in &gguf.tensors {
                                if t.dims.len() == 2
                                    && !t.name.starts_with("token_embd.")
                                    && matches!(
                                        t.ty,
                                        TensorType::F32 | TensorType::Q4_K | TensorType::Q6_K
                                    )
                                {
                                    total_bytes += t.byte_size as u64;
                                    items.push(t);
                                }
                            }
                            let fits = budget_mb
                                .map(|b| total_bytes <= b.saturating_mul(1024 * 1024))
                                .unwrap_or(false);
                            if fits {
                                let mut ok = true;
                                for t in items {
                                    let code = match t.ty {
                                        TensorType::F32 => 0,
                                        TensorType::Q4_K => 12,
                                        TensorType::Q6_K => 14,
                                        _ => continue,
                                    };
                                    if let Err(e) = cu.upload(
                                        &t.name,
                                        code,
                                        t.rows(),
                                        t.cols(),
                                        &gguf.data[t.offset..t.offset + t.byte_size],
                                    ) {
                                        gpu_note = Some(format!(
                                            "falha ao enviar {} para a GPU: {e}; usando CPU",
                                            t.name
                                        ));
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    device_label = format!("cuda: {}", cu.device_name);
                                    cuda = Some(cu);
                                }
                            } else {
                                gpu_note = Some(format!(
                                    "pesos (~{} MB) excedem o teto de VRAM ({} MB); usando CPU",
                                    total_bytes / (1024 * 1024),
                                    budget_mb.unwrap_or(0)
                                ));
                            }
                        }
                        Err(e) => gpu_note = Some(format!("CUDA indisponível: {e}; usando CPU")),
                    }
                } else if device == DevicePreference::Cuda {
                    return Err(AoryuError::other(
                        "CUDA não detectado (driver NVIDIA/GPU NVIDIA ausente)",
                    ));
                }
            }
            if cuda.is_none() && device == DevicePreference::Vulkan {
                return Err(AoryuError::other(
                    "Vulkan: execução GPU ainda não implementada no motor nativo; use --device cpu ou cuda",
                ));
            }
            if cuda.is_none()
                && device == DevicePreference::Auto
                && gpu_note.is_none()
                && report.vulkan_available
            {
                gpu_note = Some("Vulkan detectado, mas a execução GPU Vulkan ainda não está implementada; usando CPU".into());
            }
        }
        let threads = threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            })
            .clamp(1, 64);
        let max_seq = max_seq.min(cfg.context_length).max(16);
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let k_cache = vec![vec![0.0f32; max_seq * kv_dim]; cfg.n_layer];
        let v_cache = vec![vec![0.0f32; max_seq * kv_dim]; cfg.n_layer];
        let mut f32w: HashMap<String, Vec<f32>> = HashMap::new();
        for t in &gguf.tensors {
            if t.ty == TensorType::F32 && t.dims.len() == 1 && !t.name.contains("token_embd") {
                let n = t.n_elements as usize;
                let mut v = vec![0.0f32; n];
                dequant_row(
                    TensorType::F32,
                    &gguf.data[t.offset..t.offset + t.byte_size],
                    n,
                    &mut v,
                )?;
                f32w.insert(t.name.clone(), v);
            }
        }
        let inv_freq: Vec<f32> = (0..cfg.head_dim / 2)
            .map(|j| {
                (1.0 / (cfg.rope_theta as f64).powf((2.0 * j as f64) / cfg.head_dim as f64)) as f32
            })
            .collect();
        let mut stop_ids = vec![tokenizer.eos_id];
        for s in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokenizer.id(s) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
        Ok(Self {
            gguf,
            cfg,
            tokenizer,
            device: device_label,
            gpu_note,
            cuda,
            f32w,
            k_cache,
            v_cache,
            inv_freq,
            stop_ids,
            max_seq,
            cur_len: 0,
            threads,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn reset(&mut self) {
        self.cur_len = 0;
    }

    /// Processa um token na posição `pos` e devolve os logits do vocabulário.
    fn forward(&mut self, token: u32, pos: usize) -> Result<Vec<f32>> {
        if pos >= self.max_seq {
            return Err(AoryuError::other(format!(
                "contexto cheio: posição {pos} >= máximo {} (use --ctx maior)",
                self.max_seq
            )));
        }
        let cfg = self.cfg.clone();
        let gguf = &self.gguf;
        let f32w = &self.f32w;
        let threads = self.threads;
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let head_dim = cfg.head_dim;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let kv_dim = n_head_kv * head_dim;
        let group = n_head / n_head_kv;
        let eps = cfg.eps;

        let mut x = row_vector(gguf, "token_embd.weight", token as usize, n_embd)?;
        let mut xnorm = vec![0.0f32; n_embd];
        let mut q = vec![0.0f32; n_embd];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; n_embd];
        let mut proj = vec![0.0f32; n_embd];
        let mut gate = vec![0.0f32; n_ff];
        let mut up = vec![0.0f32; n_ff];
        let mut down = vec![0.0f32; n_embd];
        let mut scores = vec![0.0f32; pos + 1];
        let cuda_ref = &self.cuda;
        let mv = |name: &str, x: &[f32], y: &mut [f32]| -> Result<()> {
            if let Some(cu) = cuda_ref {
                if cu.has(name) {
                    return cu.matvec(name, x, y);
                }
            }
            matvec_weight(gguf, name, x, y, threads)
        };

        for layer in 0..cfg.n_layer {
            let attn_norm = format!("blk.{layer}.attn_norm.weight");
            let norm_w = f32w
                .get(&attn_norm)
                .ok_or_else(|| AoryuError::other(format!("tensor ausente no GGUF: {attn_norm}")))?;
            rmsnorm(&x, norm_w, &mut xnorm, eps);

            mv(&format!("blk.{layer}.attn_q.weight"), &xnorm, &mut q)?;
            add_bias(f32w, &format!("blk.{layer}.attn_q.bias"), &mut q);
            mv(&format!("blk.{layer}.attn_k.weight"), &xnorm, &mut k)?;
            add_bias(f32w, &format!("blk.{layer}.attn_k.bias"), &mut k);
            mv(&format!("blk.{layer}.attn_v.weight"), &xnorm, &mut v)?;
            add_bias(f32w, &format!("blk.{layer}.attn_v.bias"), &mut v);

            apply_rope(&mut q, n_head, head_dim, pos, &self.inv_freq);
            apply_rope(&mut k, n_head_kv, head_dim, pos, &self.inv_freq);

            let kc = &mut self.k_cache[layer];
            let vc = &mut self.v_cache[layer];
            kc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            vc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            let scale = 1.0f32 / (head_dim as f32).sqrt();
            attn_out.fill(0.0);
            for h in 0..n_head {
                let kvh = h / group;
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let mut max = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kt = &kc[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    let mut s = 0.0f32;
                    for i in 0..head_dim {
                        s += qh[i] * kt[i];
                    }
                    s *= scale;
                    scores[t] = s;
                    if s > max {
                        max = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                if sum > 0.0 {
                    for s in scores.iter_mut() {
                        *s /= sum;
                    }
                }
                let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let w = scores[t];
                    if w == 0.0 {
                        continue;
                    }
                    let vt = &vc[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    for i in 0..head_dim {
                        out_h[i] += w * vt[i];
                    }
                }
            }
            mv(
                &format!("blk.{layer}.attn_output.weight"),
                &attn_out,
                &mut proj,
            )?;
            for i in 0..n_embd {
                x[i] += proj[i];
            }

            let ffn_norm = format!("blk.{layer}.ffn_norm.weight");
            let ffn_w = f32w
                .get(&ffn_norm)
                .ok_or_else(|| AoryuError::other(format!("tensor ausente no GGUF: {ffn_norm}")))?;
            rmsnorm(&x, ffn_w, &mut xnorm, eps);
            mv(&format!("blk.{layer}.ffn_gate.weight"), &xnorm, &mut gate)?;
            mv(&format!("blk.{layer}.ffn_up.weight"), &xnorm, &mut up)?;
            for i in 0..n_ff {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            mv(&format!("blk.{layer}.ffn_down.weight"), &gate, &mut down)?;
            for i in 0..n_embd {
                x[i] += down[i];
            }
        }
        let out_norm = f32w
            .get("output_norm.weight")
            .ok_or_else(|| AoryuError::other("tensor ausente no GGUF: output_norm.weight"))?;
        rmsnorm(&x, out_norm, &mut xnorm, eps);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        let out_name = if gguf.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        mv(out_name, &xnorm, &mut logits)?;
        Ok(logits)
    }

    /// Gera tokens a partir de um prompt já tokenizado. `on_text` recebe cada
    /// pedaço de texto conforme é produzido (streaming) e pode devolver `false`
    /// para interromper.
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Vec<u32>> {
        if prompt_tokens.is_empty() {
            return Err(AoryuError::other("prompt vazio"));
        }
        if prompt_tokens.len() >= self.max_seq {
            return Err(AoryuError::other(format!(
                "prompt com {} tokens excede o contexto máximo {} (use --ctx maior)",
                prompt_tokens.len(),
                self.max_seq
            )));
        }
        self.reset();
        let mut logits = Vec::new();
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            logits = self.forward(tok, pos)?;
        }
        self.cur_len = prompt_tokens.len();
        let mut produced: Vec<u32> = Vec::new();
        let mut rng = opts
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
            | 1;
        for step in 0..opts.max_tokens {
            let next = sample_token(&logits, opts.temperature, opts.top_p, &mut rng);
            if self.is_stop_token(next) {
                break;
            }
            let text = self.tokenizer.decode(&[next]);
            produced.push(next);
            if !text.is_empty() && !on_text(&text) {
                break;
            }
            if step + 1 >= opts.max_tokens || self.cur_len >= self.max_seq {
                break;
            }
            let pos = self.cur_len;
            self.cur_len += 1;
            logits = self.forward(next, pos)?;
        }
        Ok(produced)
    }

    /// Conveniência: formata a conversa em ChatML e gera a resposta.
    pub fn generate_chat(
        &mut self,
        system: Option<&str>,
        user: &str,
        opts: &GenerateOptions,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<String> {
        let prompt = self.tokenizer.chatml_encode(system, user);
        let mut acc = String::new();
        self.generate(&prompt, opts, &mut |piece| {
            acc.push_str(piece);
            on_text(piece)
        })?;
        Ok(acc)
    }
}

/// Helper para exemplos/CLI: imprime o texto conforme chega (flush imediato).
pub fn print_stream(text: &str) -> bool {
    print!("{text}");
    let _ = std::io::stdout().flush();
    true
}
