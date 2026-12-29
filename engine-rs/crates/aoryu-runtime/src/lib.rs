//! Minimal CPU inference runtime for GGUF Llama/Qwen2-family models.
//! Phase 2 bootstrap: correctness-first, single-sequence, CPU f32.
//! Supports: F32/F16/Q8_0/Q4_0/Q4_K/Q6_K tensors, BPE tokenizer from GGUF,
//! GQA, RoPE, RMSNorm, SwiGLU, q/k/v bias (Qwen2), greedy/top-k/top-p sampling.

use aoryu_gguf::GgufFile;
use aoryu_types::{AoryuError, GgmlType, ModelGeometry, Result};
use std::collections::HashMap;
pub mod paged_kv;

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub model_path: String,
    pub n_ctx: u32,
    pub n_gpu_layers: i32,
    pub device: String,
}
impl Default for RuntimeConfig {
    fn default() -> Self { Self { model_path: String::new(), n_ctx: 2048, n_gpu_layers: 0, device: "auto".to_string() } }
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
}
impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            stop: vec![],
            stop_token_ids: vec![],
        }
    }
}

#[derive(Clone)]
enum RawBytes {
    Owned(Vec<u8>),
    Mapped { mmap: std::sync::Arc<aoryu_gguf::GgufMmap>, offset: usize, len: usize },
}
impl std::ops::Deref for RawBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            RawBytes::Owned(v) => v,
            RawBytes::Mapped { mmap, offset, len } => &mmap[*offset..*offset + *len],
        }
    }
}

#[derive(Clone)]
enum TensorData {
    F32(Vec<f32>),
    Raw { ggml_type: GgmlType, bytes: RawBytes },
}

#[derive(Clone)]
struct Tensor {
    shape: Vec<usize>, // [dim0, dim1, ...] GGUF order (dim0 fastest)
    data: TensorData,
    // Cached device upload for CUDA path (F32 weights). Empty on CPU / before upload.
    cuda_dev: std::sync::OnceLock<Option<std::sync::Arc<aoryu_cuda::dyn_cuda::CudaF32Buffer>>>,
    // Cached device upload for quantized weights (raw GGUF bytes stay quantized on GPU).
    quant_dev: std::sync::OnceLock<Option<std::sync::Arc<aoryu_cuda::dyn_cuda::CudaF32Buffer>>>,
}
impl Tensor {
    fn dim0(&self) -> usize { self.shape.get(0).copied().unwrap_or(1) }
    fn dim1(&self) -> usize { self.shape.get(1).copied().unwrap_or(1) }
    fn rows(&self) -> usize { self.dim1() }
    fn cols(&self) -> usize { self.dim0() }
    fn elements(&self) -> usize { self.shape.iter().product() }
    fn to_f32_vec(&self) -> Vec<f32> {
        match &self.data {
            TensorData::F32(v) => v.clone(),
            TensorData::Raw { ggml_type, bytes } => dequant_bytes_to_f32(bytes, *ggml_type, self.elements()).unwrap_or_else(|_| vec![0.0; self.elements()]),
        }
    }
    fn as_f32(&self) -> std::borrow::Cow<'_, [f32]> {
        match &self.data {
            TensorData::F32(v) => std::borrow::Cow::Borrowed(v),
            TensorData::Raw { ggml_type, bytes } => std::borrow::Cow::Owned(dequant_bytes_to_f32(bytes, *ggml_type, self.elements()).unwrap_or_else(|_| vec![0.0; self.elements()])),
        }
    }

    fn cuda_f32_buf(&self, b: &aoryu_cuda::dyn_cuda::DynCuda) -> Option<std::sync::Arc<aoryu_cuda::dyn_cuda::CudaF32Buffer>> {
        self.cuda_dev
            .get_or_init(|| {
                let wdata = self.to_f32_vec();
                b.upload_f32(&wdata).ok().map(std::sync::Arc::new)
            })
            .clone()
    }

    fn raw_bytes(&self) -> Option<&[u8]> {
        match &self.data {
            TensorData::Raw { bytes, .. } => match bytes {
                RawBytes::Owned(v) => Some(v.as_slice()),
                RawBytes::Mapped { mmap, offset, len } => Some(&mmap[*offset..*offset + *len]),
            },
            TensorData::F32(_) => None,
        }
    }

    /// ID GGML se o tipo tem kernel quantizado na GPU, senão None.
    fn quant_type_id(&self) -> Option<i32> {
        match &self.data {
            TensorData::Raw { ggml_type, .. } => match ggml_type {
                GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => Some(ggml_type.as_u32() as i32),
                _ => None,
            },
            TensorData::F32(_) => None,
        }
    }

    fn quant_buf(&self, b: &aoryu_cuda::dyn_cuda::DynCuda) -> Option<std::sync::Arc<aoryu_cuda::dyn_cuda::CudaF32Buffer>> {
        if self.quant_type_id().is_none() { return None; }
        self.quant_dev
            .get_or_init(|| self.raw_bytes().and_then(|bytes| b.upload_bytes(bytes).ok()).map(std::sync::Arc::new))
            .clone()
    }
}

fn dequant_row(bytes: &[u8], ggml_type: GgmlType, row_len: usize, start: usize) -> Vec<f32> {
    // Simple row extraction: dequant whole blocks covering range.
    let mut out = vec![0.0f32; row_len];
    match ggml_type {
        GgmlType::F32 => {
            for i in 0..row_len { out[i] = f32::from_le_bytes(bytes[(start+i)*4..(start+i)*4+4].try_into().unwrap()); }
        }
        GgmlType::F16 => {
            for i in 0..row_len { out[i] = aoryu_gguf::read_f16(&bytes[(start+i)*2..(start+i)*2+2]); }
        }
        GgmlType::BF16 => {
            for i in 0..row_len { let bits = u16::from_le_bytes([bytes[(start+i)*2], bytes[(start+i)*2+1]]) as u32; out[i] = f32::from_bits(bits<<16); }
        }
        _ => {
            let (be, bb) = ggml_type.block_geometry().unwrap_or((1,4));
            let be = be as usize; let bb = bb as usize;
            let block_start = start / be;
            let block_end = (start + row_len + be - 1) / be;
            let mut tmp = vec![0.0f32; be];
            let mut pos = 0usize;
            for bi in block_start..block_end {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                tmp.fill(0.0);
                dequant_block_into(blk, ggml_type, &mut tmp);
                let global_start = bi * be;
                for j in 0..be {
                    let g = global_start + j;
                    if g >= start && g < start + row_len { out[g-start] = tmp[j]; }
                }
                pos += be;
            }
        }
    }
    out
}

fn dequant_block_into(blk: &[u8], ggml_type: GgmlType, out: &mut [f32]) {
    match ggml_type {
        GgmlType::Q8_0 => { let v = aoryu_gguf::dequant_q8_0_raw(blk); out[..32].copy_from_slice(&v); }
        GgmlType::Q4_0 => { let v = aoryu_gguf::dequant_q4_0_raw(blk); out[..32].copy_from_slice(&v); }
        GgmlType::Q4_1 => { let v = aoryu_gguf::dequant_q4_1(blk); out[..32].copy_from_slice(&v); }
        GgmlType::Q5_0 => { let v = aoryu_gguf::dequant_q5_0(blk); out[..32].copy_from_slice(&v); }
        GgmlType::Q5_1 => { let v = aoryu_gguf::dequant_q5_1(blk); out[..32].copy_from_slice(&v); }
        GgmlType::Q4_K => { let v = aoryu_gguf::dequant_q4_k(blk); out[..256].copy_from_slice(&v); }
        GgmlType::Q5_K => { let v = aoryu_gguf::dequant_q5_k(blk); out[..256].copy_from_slice(&v); }
        GgmlType::Q6_K => { let v = aoryu_gguf::dequant_q6_k(blk); out[..256].copy_from_slice(&v); }
        GgmlType::F16 => { for i in 0..out.len() { out[i] = aoryu_gguf::read_f16(&blk[i*2..i*2+2]); } }
        GgmlType::F32 => { for i in 0..out.len() { out[i] = f32::from_le_bytes(blk[i*4..i*4+4].try_into().unwrap()); } }
        _ => {}
    }
}

fn dequant_bytes_to_f32(bytes: &[u8], ggml_type: GgmlType, n: usize) -> Result<Vec<f32>> {
    let mut data = vec![0f32; n];
    match ggml_type {
        GgmlType::F32 => {
            for i in 0..n { data[i] = f32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()); }
        }
        GgmlType::F16 => {
            for i in 0..n { data[i] = aoryu_gguf::read_f16(&bytes[i*2..i*2+2]); }
        }
        GgmlType::BF16 => {
            for i in 0..n {
                let bits = u16::from_le_bytes([bytes[i*2], bytes[i*2+1]]) as u32;
                data[i] = f32::from_bits(bits << 16);
            }
        }
        GgmlType::Q8_0 => {
            let (be, bb) = (32usize, 34usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q8_0_raw(blk);
                let ncopy = chunk.len().min(32);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q4_0 => {
            let (be, bb) = (32usize, 18usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q4_0_raw(blk);
                let ncopy = chunk.len().min(32);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q4_K => {
            let (be, bb) = (256usize, 144usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q4_k(blk);
                let ncopy = chunk.len().min(256);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q5_K => {
            let (be, bb) = (256usize, 176usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q5_k(blk);
                let ncopy = chunk.len().min(256);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q6_K => {
            let (be, bb) = (256usize, 210usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q6_k(blk);
                let ncopy = chunk.len().min(256);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q5_0 => {
            let (be, bb) = (32usize, 22usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q5_0(blk);
                let ncopy = chunk.len().min(32);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q4_1 => {
            let (be, bb) = (32usize, 20usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q4_1(blk);
                let ncopy = chunk.len().min(32);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q5_1 => {
            let (be, bb) = (32usize, 24usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q5_1(blk);
                let ncopy = chunk.len().min(32);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        other => return Err(AoryuError::Unsupported(format!("dequant not implemented for type {:?}", other))),
    }
    Ok(data)
}

fn dequant_tensor(gg: &GgufFile, name: &str) -> Result<Tensor> {
    let t = gg.find(name).ok_or_else(|| AoryuError::Model(format!("missing tensor: {name}")))?;
    let n = t.elements() as usize;
    let bytes = gg.tensor_data(t)?;
    let shape = t.shape.iter().map(|&x| x as usize).collect();
    // keep small tensors as f32, large as raw (lower RAM)
    let keep_f32 = n <= 1024*1024 || matches!(t.ggml_type, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
    if keep_f32 {
        let data = dequant_bytes_to_f32(bytes, t.ggml_type, n)?;
        Ok(Tensor { shape, data: TensorData::F32(data), cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() })
    } else {
        // Zero-copy: keep the mmap alive instead of duplicating weights in RAM.
        let (mmap, offset, len) = gg.tensor_data_shared(t)?;
        Ok(Tensor { shape, data: TensorData::Raw { ggml_type: t.ggml_type, bytes: RawBytes::Mapped { mmap, offset, len } }, cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() })
    }
}

fn try_dequant_tensor(gg: &GgufFile, name: &str) -> Option<Tensor> { dequant_tensor(gg, name).ok() }

// ---------- tokenizer ----------
#[derive(Clone)]
pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub merges: Vec<(String,String)>,
    pub bos: u32,
    pub eos: u32,
    pub vocab: HashMap<String,u32>,
    pub chat_template: Option<String>,
}

impl Tokenizer {
    pub fn from_gguf(gg: &GgufFile) -> Result<Self> {
        let toks = gg.get("tokenizer.ggml.tokens").and_then(|v| v.as_array())
            .ok_or_else(|| AoryuError::Model("missing tokenizer.ggml.tokens".into()))?;
        let mut tokens = Vec::with_capacity(toks.len());
        for v in toks { tokens.push(v.as_str().unwrap_or("").to_string()); }
        let scores = gg.get("tokenizer.ggml.scores").and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_else(|| vec![0.0; tokens.len()]);
        let token_types = gg.get("tokenizer.ggml.token_type").and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let merges = gg.get("tokenizer.ggml.merges").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| {
                let s = v.as_str()?;
                let mut it = s.splitn(2, ' ');
                Some((it.next()?.to_string(), it.next()?.to_string()))
            }).collect())
            .unwrap_or_else(Vec::new);
        let bos = gg.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
        let eos = gg.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).unwrap_or(2) as u32;
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i,t) in tokens.iter().enumerate() { vocab.insert(t.clone(), i as u32); }
        let chat_template = gg.get("tokenizer.chat_template").and_then(|v| v.as_str()).map(|s| s.to_string());
        Ok(Self { tokens, scores, token_types, merges, bos, eos, vocab, chat_template })
    }

    pub fn chat_template(&self) -> Option<&str> { self.chat_template.as_deref() }

    fn unicode_to_bytes(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for ch in s.chars() {
            let cp = ch as u32;
            // Reverse GPT-2 byte encoder
            let b = if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
                Some(cp as u8)
            } else if cp >= 256 && cp <= 256 + 32 {
                Some((cp - 256) as u8) // 0..32
            } else if cp >= 256 + 33 && cp <= 256 + 33 + (160-127) {
                Some((127 + (cp - (256 + 33))) as u8) // 127..160
            } else if cp == 256 + 33 + (160 - 127) + 1 {
                Some(173u8)
            } else {
                None
            };
            if let Some(byte) = b { out.push(byte); }
            else { out.extend_from_slice(ch.to_string().as_bytes()); }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out_bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(tok) = self.tokens.get(id as usize) {
                if tok.starts_with("<|") && tok.ends_with("|>") {
                    out_bytes.extend_from_slice(tok.as_bytes());
                    continue;
                }
                let s = tok.replace('\u{0120}', " ").replace('\u{010A}', "\n").replace('\u{2581}', " ");
                if s.starts_with("<0x") && s.ends_with('>') && s.len() == 6 {
                    if let Ok(b) = u8::from_str_radix(&s[3..5], 16) {
                        out_bytes.push(b);
                        continue;
                    }
                }
                // If token looks like GPT2 byte-mapped chars, convert back to bytes
                let bytes = Self::unicode_to_bytes(&s);
                out_bytes.extend(bytes);
            }
        }
        String::from_utf8_lossy(&out_bytes).to_string()
    }

    fn bpe_merge(&self, piece: &str) -> Vec<String> {
        let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        if symbols.len() < 2 { return symbols; }
        let mut rank: HashMap<(String,String), usize> = HashMap::with_capacity(self.merges.len());
        for (i,(a,b)) in self.merges.iter().enumerate() { rank.insert((a.clone(), b.clone()), i); }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let key = (symbols[i].clone(), symbols[i+1].clone());
                if let Some(&r) = rank.get(&key) {
                    if best.map_or(true, |(br,_)| r < br) { best = Some((r, i)); }
                }
            }
            let Some((_, bi)) = best else { break; };
            let merged = format!("{}{}", symbols[bi], symbols[bi+1]);
            let mut next: Vec<String> = Vec::with_capacity(symbols.len()-1);
            let mut j = 0;
            while j < symbols.len() {
                if j == bi { next.push(merged.clone()); j += 2; }
                else { next.push(symbols[j].clone()); j += 1; }
            }
            symbols = next;
            if symbols.len() < 2 { break; }
        }
        symbols
    }

    fn encode_piece_bpe(&self, piece: &str) -> Vec<u32> {
        let symbols = self.bpe_merge(piece);
        let mut out = Vec::new();
        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) { out.push(id); }
            else {
                for b in sym.as_bytes() {
                    let key = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.vocab.get(&key) { out.push(id); }
                }
            }
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() { return vec![]; }
        let mut out: Vec<u32> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            // special token literal like <|...|>
            if c == '<' {
                let mut j = i + 1;
                while j < chars.len() && chars[j] != '>' { j += 1; }
                if j < chars.len() {
                    let cand: String = chars[i..=j].iter().collect();
                    if let Some(&id) = self.vocab.get(&cand) { out.push(id); i = j + 1; continue; }
                }
            }
            // build a piece: optional leading space + word/number/punct run
            let mut piece = String::new();
            if c == ' ' {
                // consume spaces and attach to next token-like run
                let mut j = i;
                while j < chars.len() && chars[j] == ' ' { piece.push(chars[j]); j += 1; }
                // if followed by a word/number, attach it
                if j < chars.len() && (chars[j].is_alphabetic() || chars[j].is_ascii_digit()) {
                    if chars[j].is_alphabetic() {
                        while j < chars.len() && (chars[j].is_alphabetic() || chars[j] == '\'') { piece.push(chars[j]); j += 1; }
                    } else {
                        while j < chars.len() && chars[j].is_ascii_digit() { piece.push(chars[j]); j += 1; }
                    }
                    i = j;
                } else if j < chars.len() && chars[j] == '\n' {
                    // keep spaces as piece, newline handled next iteration
                    i = j;
                } else if j < chars.len() {
                    // attach single punct/symbol
                    piece.push(chars[j]); j += 1; i = j;
                } else {
                    i = j;
                }
            } else if c == '\n' {
                piece.push('\n'); i += 1;
            } else if c.is_alphabetic() {
                let mut j = i;
                while j < chars.len() && (chars[j].is_alphabetic() || chars[j] == '\'') { piece.push(chars[j]); j += 1; }
                i = j;
            } else if c.is_ascii_digit() {
                let mut j = i;
                while j < chars.len() && chars[j].is_ascii_digit() { piece.push(chars[j]); j += 1; }
                i = j;
            } else {
                piece.push(c); i += 1;
            }

            if piece.is_empty() { continue; }
            if let Some(&id) = self.vocab.get(&piece) { out.push(id); continue; }
            // map to GPT2 unicode space
            let mut mapped = String::new();
            for ch in piece.chars() {
                if ch == ' ' { mapped.push('\u{0120}'); }
                else if ch == '\n' { mapped.push('\u{010A}'); }
                else { mapped.push(ch); }
            }
            if let Some(&id) = self.vocab.get(&mapped) { out.push(id); continue; }
            let ids = self.encode_piece_bpe(&mapped);
            if ids.is_empty() {
                for b in piece.as_bytes() {
                    let key = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.vocab.get(&key) { out.push(id); }
                }
            } else { out.extend(ids); }
        }
        out
    }
}

// ---------- math ----------
fn rms_norm(x: &mut [f32], w: &[f32], eps: f32, add_one: bool) {
    let n = x.len();
    if n == 0 { return; }
    if w.len() == n {
        let mut ss = 0.0f32;
        for &v in x.iter() { ss += v * v; }
        let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
        if add_one { for i in 0..n { x[i] = x[i] * inv * (1.0 + w[i]); } }
        else { for i in 0..n { x[i] = x[i] * inv * w[i]; } }
    } else if w.len() > 0 && n % w.len() == 0 {
        // per-head/chunk norm
        let chunk = w.len();
        for c0 in (0..n).step_by(chunk) {
            let mut ss = 0.0f32;
            for i in 0..chunk { ss += x[c0+i] * x[c0+i]; }
            let inv = 1.0f32 / ((ss / chunk as f32) + eps).sqrt();
            if add_one { for i in 0..chunk { x[c0+i] = x[c0+i] * inv * (1.0 + w[i]); } }
            else { for i in 0..chunk { x[c0+i] = x[c0+i] * inv * w[i]; } }
        }
    } else {
        // fallback: no weight
        let mut ss = 0.0f32;
        for &v in x.iter() { ss += v * v; }
        let inv = 1.0f32 / ((ss / n as f32) + eps).sqrt();
        for i in 0..n { x[i] = x[i] * inv; }
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() { *v = (*v - max).exp(); sum += *v; }
    let inv = if sum == 0.0 { 1.0 } else { 1.0 / sum };
    for v in x.iter_mut() { *v *= inv; }
}

// matvec: out[n_out] = W[n_out, n_in] * x[n_in]
// GGUF stores weights as [n_in, n_out] in dim0-fastest order, meaning element (in,out) is at out*n_in + in.
fn matvec(out: &mut [f32], w: &Tensor, x: &[f32]) {
    // Hybrid CUDA offload: persistent device buffer per tensor, gated by n_gpu_layers/current layer.
    if cuda_enabled_here() {
        if let Some(Some(b)) = CUDA_BACKEND.get() {
            // Caminho quantizado: pesos ficam quantizados na GPU (modelo 9B inteiro cabe na VRAM).
            if let Some(tid) = w.quant_type_id() {
                if aoryu_cuda::dyn_cuda::quant_available() {
                    if let Some(buf) = w.quant_buf(b.as_ref()) {
                        if let Ok(y) = b.matvec_quant(&buf, x, out.len(), x.len(), tid) {
                            out.copy_from_slice(&y);
                            return;
                        }
                    }
                }
            }
            if let Some(buf) = w.cuda_f32_buf(b.as_ref()) {
                if let Ok(y) = b.matvec_dev(&buf, x, out.len(), x.len()) {
                    out.copy_from_slice(&y);
                    return;
                }
            }
            // upload/cache failed: per-call fallback
            let wdata = w.to_f32_vec();
            if let Ok(y) = b.matvec(&wdata, x, out.len(), x.len()) {
                out.copy_from_slice(&y);
                return;
            }
        }
    }
    let n_in = w.dim0();
    let n_out_dim = w.dim1();
    debug_assert_eq!(x.len(), n_in);
    debug_assert_eq!(out.len(), n_out_dim);
    // CPU path: dot fused com dequant por bloco (sem alocação por linha), paralelo por linhas.
    let total = n_out_dim.saturating_mul(n_in);
    let n_threads = if total >= 1_048_576 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(n_out_dim.max(1))
    } else { 1 };
    if n_threads > 1 {
        let chunk_rows = (n_out_dim + n_threads - 1) / n_threads;
        std::thread::scope(|scope| {
            let mut start = 0usize;
            for chunk in out.chunks_mut(chunk_rows) {
                let s0 = start;
                start += chunk.len();
                let wref = w;
                let xref = x;
                scope.spawn(move || {
                    for (i, v) in chunk.iter_mut().enumerate() {
                        *v = row_dot(wref, s0 + i, xref);
                    }
                });
            }
        });
    } else {
        for o in 0..n_out_dim { out[o] = row_dot(w, o, x); }
    }
}

/// Dot de uma linha quantizada/f32 com x, sem materializar a linha dequantizada.
fn row_dot(w: &Tensor, o: usize, x: &[f32]) -> f32 {
    let n_in = w.dim0();
    match &w.data {
        TensorData::F32(data) => {
            let base = o * n_in;
            let row = &data[base..base + n_in];
            let mut acc = 0.0f32;
            for i in 0..n_in { acc += row[i] * x[i]; }
            acc
        }
        TensorData::Raw { ggml_type, bytes } => {
            let ty = *ggml_type;
            let row_start = o * n_in;
            match ty {
                GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                    let row = dequant_row(bytes, ty, n_in, row_start);
                    let mut acc = 0.0f32;
                    for i in 0..n_in { acc += row[i] * x[i]; }
                    acc
                }
                _ => {
                    let (be, bb) = ty.block_geometry().unwrap_or((1, 4));
                    let (be, bb) = (be as usize, bb as usize);
                    if be == 0 || be > 256 {
                        let row = dequant_row(bytes, ty, n_in, row_start);
                        let mut acc = 0.0f32;
                        for i in 0..n_in { acc += row[i] * x[i]; }
                        return acc;
                    }
                    let mut tmp = [0.0f32; 256];
                    let mut acc = 0.0f32;
                    let mut done = 0usize;
                    while done < n_in {
                        let g = row_start + done;
                        let blk_idx = g / be;
                        let off_in_blk = g % be;
                        let blk = &bytes[blk_idx * bb..(blk_idx + 1) * bb];
                        dequant_block_into(blk, ty, &mut tmp[..be]);
                        let take = (be - off_in_blk).min(n_in - done);
                        for j in 0..take { acc += tmp[off_in_blk + j] * x[done + j]; }
                        done += take;
                    }
                    acc
                }
            }
        }
    }
}

/// Projeta todas as linhas de x [rows×n_in] por W [n_out×n_in] → [rows×n_out].
/// Usa GEMM quantizada na GPU quando disponível (gate por camada já setado pelo chamador
/// via CUDA_CURRENT_LAYER); senão row_dot por linha (paralelo).
fn gemm_rows(w: &Tensor, x: &[f32], rows: usize) -> Vec<f32> {
    let n_in = w.dim0();
    let n_out = w.dim1();
    if cuda_enabled_here() {
        if let Some(Some(b)) = CUDA_BACKEND.get() {
            if let Some(tid) = w.quant_type_id() {
                if aoryu_cuda::dyn_cuda::quant_available() {
                    if let Some(qb) = w.quant_buf(b.as_ref()) {
                        if let Ok(y) = b.gemm_quant(&qb, x, n_out, n_in, tid) {
                            return y;
                        }
                    }
                }
            }
        }
    }
    let mut out = vec![0.0f32; rows * n_out];
    let total = rows.saturating_mul(n_out).saturating_mul(n_in);
    let n_threads = if total >= 1_048_576 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(rows.max(1))
    } else { 1 };
    if n_threads > 1 {
        let chunk_rows = (rows + n_threads - 1) / n_threads;
        std::thread::scope(|scope| {
            let mut start = 0usize;
            for chunk in out.chunks_mut(chunk_rows * n_out) {
                let s0 = start;
                start += chunk.len() / n_out;
                let wref = w;
                let xref = x;
                scope.spawn(move || {
                    for (i, dst) in chunk.chunks_mut(n_out).enumerate() {
                        let r = s0 + i;
                        let xrow = &xref[r * n_in..(r + 1) * n_in];
                        for (j, v) in dst.iter_mut().enumerate() {
                            *v = row_dot(wref, j, xrow);
                        }
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            let xrow = &x[r * n_in..(r + 1) * n_in];
            for j in 0..n_out { out[r * n_out + j] = row_dot(w, j, xrow); }
        }
    }
    out
}

fn add_inplace(a: &mut [f32], b: &[f32]) { for (x,y) in a.iter_mut().zip(b.iter()) { *x += *y; } }
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

fn apply_rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32, rope_scale: f32) {
    // NeoX-style RoPE (qwen2/llama/qwen3): split halves
    let half = head_dim / 2;
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / freq_base.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32 / rope_scale.max(1.0)) * freq;
            let (s,c) = angle.sin_cos();
            let x0 = x[off + i];
            let x1 = x[off + i + half];
            x[off + i] = x0 * c - x1 * s;
            x[off + i + half] = x0 * s + x1 * c;
        }
    }
}

fn apply_rope_normal(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32, rope_scale: f32) {
    // Normal/adjacent RoPE (gemma)
    for h in 0..n_heads {
        let off = h * head_dim;
        let mut i = 0;
        while i + 1 < head_dim {
            let freq = 1.0f32 / freq_base.powf(i as f32 / head_dim as f32);
            let angle = (pos as f32 / rope_scale.max(1.0)) * freq;
            let (s,c) = angle.sin_cos();
            let x0 = x[off + i];
            let x1 = x[off + i + 1];
            x[off + i] = x0 * c - x1 * s;
            x[off + i + 1] = x0 * s + x1 * c;
            i += 2;
        }
    }
}

fn apply_rope_normal_with_freqs(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freqs: &[f32], rope_scale: f32) {
    // freqs tensor: [head_dim/2] or similar
    for h in 0..n_heads {
        let off = h * head_dim;
        let mut i = 0;
        let mut fi = 0usize;
        while i + 1 < head_dim {
            let freq = if fi < freqs.len() { freqs[fi] } else { 0.0 };
            let angle = (pos as f32 / rope_scale.max(1.0)) * freq;
            let (s,c) = angle.sin_cos();
            let x0 = x[off + i];
            let x1 = x[off + i + 1];
            x[off + i] = x0 * c - x1 * s;
            x[off + i + 1] = x0 * s + x1 * c;
            i += 2;
            fi += 1;
        }
    }
}

/// NeoX RoPE parcial (qwen35): rotaciona só as primeiras `n_rot` dims de cada head;
/// theta_i = pos * base^(-2i/n_rot), pares (i, i+n_rot/2). Igual ao llama.cpp (k_attn_prep).
fn apply_rope_partial_neox(x: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, freq_base: f32, rope_scale: f32) {
    let n_rot = n_rot.min(head_dim);
    let half = n_rot / 2;
    if half == 0 { return; }
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let freq = freq_base.powf(-2.0 * i as f32 / n_rot as f32);
            let angle = (pos as f32 / rope_scale.max(1.0)) * freq;
            let (s, cs) = angle.sin_cos();
            let x0 = x[off + i];
            let x1 = x[off + i + half];
            x[off + i] = x0 * cs - x1 * s;
            x[off + i + half] = x0 * s + x1 * cs;
        }
    }
}

fn erf_approx(x: f32) -> f32 {
    // Abramowitz and Stegun approximation
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t*(-x*x).exp();
    sign * y
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x / std::f32::consts::SQRT_2))
}

fn gelu_tanh(x: f32) -> f32 {
    // approximate gelu used by gemma
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
}

// ---------- model ----------
#[derive(Clone)]
struct Layer {
    attn_norm: Tensor,
    wq: Option<Tensor>, wk: Option<Tensor>, wv: Option<Tensor>, wo: Option<Tensor>,
    bq: Option<Tensor>, bk: Option<Tensor>, bv: Option<Tensor>,
    q_norm: Option<Tensor>, k_norm: Option<Tensor>,
    attn_qkv: Option<Tensor>,
    attn_gate: Option<Tensor>,
    ssm_a: Option<Tensor>,
    ssm_alpha: Option<Tensor>,
    ssm_beta: Option<Tensor>,
    ssm_conv1d: Option<Tensor>,
    ssm_dt_bias: Option<Tensor>,
    ssm_norm: Option<Tensor>,
    ssm_out: Option<Tensor>,
    ffn_norm: Tensor,
    w_gate: Option<Tensor>, w_up: Option<Tensor>, w_down: Option<Tensor>,
    ffn_gate_inp: Option<Tensor>,
    ffn_gate_exps: Option<Tensor>,
    ffn_up_exps: Option<Tensor>,
    ffn_down_exps: Option<Tensor>,
    post_attn_norm: Option<Tensor>,
    post_ffn_norm: Option<Tensor>,
    // Gemma4
    per_layer_inp_gate: Option<Tensor>,
    per_layer_proj: Option<Tensor>,
    per_layer_post_norm: Option<Tensor>,
    layer_out_scale: Option<Tensor>,
    rope_freqs: Option<Tensor>,
    is_swa: bool,
    kv_source: Option<usize>,
}

use std::sync::{Arc, OnceLock};
static CUDA_BACKEND: OnceLock<Option<Arc<aoryu_cuda::dyn_cuda::DynCuda>>> = OnceLock::new();
static CUDA_GPU_LAYERS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static CUDA_CURRENT_LAYER: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

fn cuda_enabled_here() -> bool {
    let n = CUDA_GPU_LAYERS.load(std::sync::atomic::Ordering::Relaxed);
    if n == 0 { return false; }
    let l = CUDA_CURRENT_LAYER.load(std::sync::atomic::Ordering::Relaxed);
    if l < 0 { return n != 0; } // no layer context => allow when CUDA on
    n < 0 || l < n // -1 means all layers
}


#[derive(Clone)]
pub struct LlamaModel {
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    tok_embd: Tensor,
    output_norm: Tensor,
    output: Tensor,
    layers: Vec<Layer>,
    // Gemma4 per-layer embeddings
    per_layer_tok_embd: Option<Tensor>,
    per_layer_model_proj: Option<Tensor>,
    per_layer_proj_norm: Option<Tensor>,
}

#[derive(Debug, Clone)]

pub struct ModelConfig {
    pub arch: String,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub norm_eps: f32,
    pub rope_neox: bool,
    pub embd_scale: f32,
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub use_gelu_tanh: bool,
    pub n_experts: usize,
    pub n_experts_used: usize,
    // Gemma4
    pub rope_base_swa: f32,
    pub head_dim_swa: usize,
    pub sliding_window: usize,
    pub n_embd_per_layer: usize,
    pub attention_scale: f32,
    // Qwen3.5 GDN (gated delta net) + partial rope
    pub ssm_state_size: usize,
    pub ssm_conv_kernel: usize,
    pub rope_dimension_count: usize,
}
pub struct KvCache {
    // Paged-backed storage: [layer][block][block_tokens * kv_dim].
    // Each block is a contiguous chunk so a token slice is &block[off..off+dim].
    k_pages: Vec<Vec<Vec<f32>>>,
    v_pages: Vec<Vec<Vec<f32>>>,
    kv_dim: Vec<usize>, // per layer; may differ (e.g. gemma4 SWA)
    seq_len: usize,
    n_ctx: usize,
    block_tokens: usize,
    conv: Vec<Vec<f32>>, // per layer: [C * 3] conv history for qwen35 ssm
    ssm: Vec<Vec<f32>>,  // per layer: [H_v * S * S] recurrent state for qwen35 gdn
}
impl KvCache {
    fn new(n_layer: usize, n_ctx: usize, n_kv: usize, head_dim: usize) -> Self {
        let kv_dim = n_kv * head_dim;
        let block_tokens = 16usize;
        Self {
            k_pages: vec![Vec::new(); n_layer],
            v_pages: vec![Vec::new(); n_layer],
            kv_dim: vec![kv_dim; n_layer],
            seq_len: 0,
            n_ctx,
            block_tokens,
            conv: vec![Vec::new(); n_layer],
            ssm: vec![Vec::new(); n_layer],
        }
    }

    pub fn seq_len(&self) -> usize { self.seq_len }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        for l in 0..self.k_pages.len() {
            self.k_pages[l].clear();
            self.v_pages[l].clear();
            self.conv[l].clear();
            self.ssm[l].clear();
        }
    }

    fn ensure_layer_dim(&mut self, l: usize, kv_dim: usize) {
        if kv_dim == 0 { return; }
        if self.kv_dim[l] == kv_dim { return; }
        // Dim mudou: reseta blocos dessa camada (crescem sob demanda).
        self.k_pages[l].clear();
        self.v_pages[l].clear();
        self.kv_dim[l] = kv_dim;
    }

    // Back-compat: forward used to call this before write.
    fn ensure_linear(&mut self, l: usize, kv_dim: usize) {
        self.ensure_layer_dim(l, kv_dim);
    }

    fn ensure_pos(&mut self, l: usize, pos: usize, kv_dim: usize) {
        self.ensure_layer_dim(l, kv_dim);
        let need_blocks = (pos / self.block_tokens) + 1;
        while self.k_pages[l].len() < need_blocks {
            self.k_pages[l].push(vec![0.0f32; self.block_tokens * kv_dim.max(1)]);
            self.v_pages[l].push(vec![0.0f32; self.block_tokens * kv_dim.max(1)]);
        }
    }

    #[inline]
    fn block_off(&self, pos: usize, dim: usize) -> (usize, usize) {
        let bi = pos / self.block_tokens;
        let off = (pos % self.block_tokens) * dim;
        (bi, off)
    }

    pub fn push(&mut self, k: &[f32], v: &[f32], layer: usize) {
        let pos = self.seq_len;
        self.write(layer, pos, k, v);
        // seq_len tracks global token count; advance only when layer 0 is pushed.
        if layer == 0 { self.seq_len = pos + 1; }
    }

    fn kv_dim_for(&self, l: usize, fallback: usize) -> usize {
        let d = self.kv_dim[l];
        if d == 0 { fallback } else { d }
    }

    fn write(&mut self, l: usize, pos: usize, k: &[f32], v: &[f32]) {
        let kv_dim = k.len().max(v.len());
        self.ensure_pos(l, pos, kv_dim);
        let (bi, off) = self.block_off(pos, kv_dim);
        self.k_pages[l][bi][off..off + k.len()].copy_from_slice(k);
        self.v_pages[l][bi][off..off + v.len()].copy_from_slice(v);
        if pos + 1 > self.seq_len { self.seq_len = pos + 1; }
    }

    fn k_slice(&self, layer: usize, pos: usize, dim: usize) -> &[f32] {
        let (bi, off) = self.block_off(pos, dim);
        &self.k_pages[layer][bi][off..off + dim]
    }
    fn v_slice(&self, layer: usize, pos: usize, dim: usize) -> &[f32] {
        let (bi, off) = self.block_off(pos, dim);
        &self.v_pages[layer][bi][off..off + dim]
    }
    fn k_slice_mut(&mut self, layer: usize, pos: usize, dim: usize) -> &mut [f32] {
        let (bi, off) = self.block_off(pos, dim);
        &mut self.k_pages[layer][bi][off..off + dim]
    }
    fn v_slice_mut(&mut self, layer: usize, pos: usize, dim: usize) -> &mut [f32] {
        let (bi, off) = self.block_off(pos, dim);
        &mut self.v_pages[layer][bi][off..off + dim]
    }

    fn read_k_at(&self, l: usize, pos: usize, dim: usize) -> &[f32] {
        self.k_slice(l, pos, dim)
    }
    fn read_v_at(&self, l: usize, pos: usize, dim: usize) -> &[f32] {
        self.v_slice(l, pos, dim)
    }

    /// Gather KV paginado para buffers contíguos [n_pos * dim] (passo 3: KV contíguo p/ kernel CUDA).
    fn gather_kv_contiguous(&self, l: usize, n_pos: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
        let mut k = vec![0.0f32; n_pos * dim];
        let mut v = vec![0.0f32; n_pos * dim];
        let block_tokens = self.block_tokens;
        let last_block = if n_pos == 0 { 0 } else { (n_pos - 1) / block_tokens };
        for bi in 0..=last_block {
            let t0 = bi * block_tokens;
            let t1 = ((bi + 1) * block_tokens).min(n_pos);
            let src_k = &self.k_pages[l][bi];
            let src_v = &self.v_pages[l][bi];
            for t in t0..t1 {
                let off_src = ((t % block_tokens) * dim);
                let off_dst = t * dim;
                k[off_dst..off_dst+dim].copy_from_slice(&src_k[off_src..off_src+dim]);
                v[off_dst..off_dst+dim].copy_from_slice(&src_v[off_src..off_src+dim]);
            }
        }
        (k, v)
    }
}

impl LlamaModel {
    pub fn load(path: &str, n_ctx: usize) -> Result<Self> {
        let p = std::path::Path::new(path);
        if p.is_dir() || p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            return Self::load_hf(path, n_ctx);
        }
        let gg = GgufFile::open(path)?;
        let arch = gg.arch().unwrap_or("llama").to_string();
        let get_u = |k: &str, d: usize| gg.get(k).and_then(|v| v.as_u64()).unwrap_or(d as u64) as usize;
        let get_f = |k: &str, d: f32| gg.get(k).and_then(|v| v.as_f64()).unwrap_or(d as f64) as f32;
        let p = |s: &str| format!("{arch}.{s}");
        let n_embd = get_u(&p("embedding_length"), 0);
        let n_head = get_u(&p("attention.head_count"), 0);
        let n_head_kv = get_u(&p("attention.head_count_kv"), n_head);
        let n_layer = get_u(&p("block_count"), 0);
        let n_ctx_train = get_u(&p("context_length"), n_ctx);
        let n_ctx = n_ctx.min(n_ctx_train);
        let n_vocab = gg.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(get_u(&p("vocab_size"), 0));
        let n_ff = get_u(&p("feed_forward_length"), n_embd * 4);
        let head_dim = get_u(&p("attention.key_length"), if n_head>0 { n_embd/n_head } else { 0 });
        let rope_base = get_f(&p("rope.freq_base"), 10000.0);
        let norm_eps = get_f(&p("attention.layer_norm_rms_epsilon"), if arch.starts_with("gemma") { 1e-6 } else { 1e-5 });
        let rope_neox = match arch.as_str() {
            "llama" | "qwen2" | "qwen3" | "qwen3moe" | "phi3" | "starcoder2" | "internlm2" => true,
            "gemma" | "gemma2" | "gemma3" | "gemma4" => false,
            _ => true,
        };
        let embd_scale = if arch.starts_with("gemma") { (n_embd as f32).sqrt() } else { 1.0 };
        let attn_softcap = {
            let v = get_f(&p("attn_logit_softcapping"), 0.0);
            if v > 0.0 { Some(v) } else { None }
        };
        let final_softcap = {
            let v = get_f(&p("final_logit_softcapping"), 0.0);
            if v > 0.0 { Some(v) } else { None }
        };
        let use_gelu_tanh = arch.starts_with("gemma");
                let rope_scale = {
            let f = get_f(&p("rope.scaling.factor"), 1.0);
            if f > 0.0 { f } else { 1.0 }
        };
        let n_experts = get_u(&p("expert_count"), 0);
        let n_experts_used = get_u(&p("expert_used_count"), 0);
        let rope_base_swa = get_f(&p("rope.freq_base_swa"), get_f(&p("rope.freq_base_sliding"), rope_base));
        let head_dim_swa = get_u(&p("attention.key_length_swa"), head_dim);
        let sliding_window = get_u(&p("attention.sliding_window"), 0);
        let n_embd_per_layer = get_u(&p("embedding_length_per_layer_input"), 0);
        let attention_scale = if arch == "gemma4" { 1.0 } else { 0.0 }; // 0 => 1/sqrt(head_dim)
        let ssm_state_size = get_u(&p("ssm.state_size"), 0);
        let ssm_conv_kernel = get_u(&p("ssm.conv_kernel"), 0);
        let rope_dimension_count = get_u(&p("rope.dimension_count"), 0);
        let mut cfg = ModelConfig { arch: arch.clone(), n_vocab, n_ctx, n_embd, n_head, n_head_kv, n_layer, n_ff, head_dim, rope_base, rope_scale, norm_eps, rope_neox, embd_scale, attn_softcap, final_softcap, use_gelu_tanh, n_experts, n_experts_used, rope_base_swa, head_dim_swa, sliding_window, n_embd_per_layer, attention_scale, ssm_state_size, ssm_conv_kernel, rope_dimension_count };
        if cfg.n_experts == 0 {
            // infer from tensor names when metadata missing (Mixtral-style)
            let probe = "blk.0.ffn_gate_inp.weight";
            if let Some(t) = gg.find(probe) { if t.shape.len() == 2 { cfg.n_experts = t.shape[1] as usize; } }
        }
        if cfg.n_experts > 0 && cfg.n_experts_used == 0 { cfg.n_experts_used = 2.min(cfg.n_experts); }
        eprintln!("loading model: arch={arch} layers={n_layer} embd={n_embd} heads={n_head}/{n_head_kv} vocab={n_vocab} ctx={n_ctx} ff={n_ff} rope={rope_base} eps={norm_eps}");
        let tokenizer = Tokenizer::from_gguf(&gg)?;
        let tok_embd = dequant_tensor(&gg, "token_embd.weight")?;
        let output_norm = dequant_tensor(&gg, "output_norm.weight")?;
        let output = try_dequant_tensor(&gg, "output.weight").unwrap_or_else(|| tok_embd.clone());
        let shared_kv_layers = get_u(&p("attention.shared_kv_layers"), 0);
        let n_layer_kv_from_start = if shared_kv_layers > 0 && n_layer > shared_kv_layers { n_layer - shared_kv_layers } else { n_layer };
        let swa_pattern: Vec<bool> = gg.get(&p("attention.sliding_window_pattern")).and_then(|v| v.as_array()).map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect()).unwrap_or_else(Vec::new);
        let per_layer_tok_embd = try_dequant_tensor(&gg, "per_layer_token_embd.weight");
        let per_layer_model_proj = try_dequant_tensor(&gg, "per_layer_model_proj.weight");
        let per_layer_proj_norm = try_dequant_tensor(&gg, "per_layer_proj_norm.weight");
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let pre = format!("blk.{i}");
            eprintln!("  loading layer {i}/{n_layer}...");
            let has_qkv = gg.find(&format!("{pre}.attn_qkv.weight")).is_some();
            let has_q = gg.find(&format!("{pre}.attn_q.weight")).is_some();
            let is_swa = if !swa_pattern.is_empty() { *swa_pattern.get(i).unwrap_or(&false) } else { sliding_window > 0 && arch == "gemma4" && (i % 6) != 5 };
            let kv_source = if arch == "gemma4" && i >= n_layer_kv_from_start && n_layer_kv_from_start >= 2 {
                Some(if is_swa { n_layer_kv_from_start - 2 } else { n_layer_kv_from_start - 1 })
            } else { None };
            layers.push(Layer {
                attn_norm: dequant_tensor(&gg, &format!("{pre}.attn_norm.weight"))?,
                wq: if has_q { Some(dequant_tensor(&gg, &format!("{pre}.attn_q.weight"))?) } else { None },
                wk: if has_q { Some(dequant_tensor(&gg, &format!("{pre}.attn_k.weight"))?) } else { None },
                wv: if has_q { Some(dequant_tensor(&gg, &format!("{pre}.attn_v.weight"))?) } else { None },
                wo: if has_q { Some(dequant_tensor(&gg, &format!("{pre}.attn_output.weight"))?) } else { None },
                bq: try_dequant_tensor(&gg, &format!("{pre}.attn_q.bias")),
                bk: try_dequant_tensor(&gg, &format!("{pre}.attn_k.bias")),
                bv: try_dequant_tensor(&gg, &format!("{pre}.attn_v.bias")),
                q_norm: try_dequant_tensor(&gg, &format!("{pre}.attn_q_norm.weight")),
                k_norm: try_dequant_tensor(&gg, &format!("{pre}.attn_k_norm.weight")),
                attn_qkv: if has_qkv { Some(dequant_tensor(&gg, &format!("{pre}.attn_qkv.weight"))?) } else { None },
                attn_gate: try_dequant_tensor(&gg, &format!("{pre}.attn_gate.weight")),
                ssm_a: try_dequant_tensor(&gg, &format!("{pre}.ssm_a")),
                ssm_alpha: try_dequant_tensor(&gg, &format!("{pre}.ssm_alpha.weight")),
                ssm_beta: try_dequant_tensor(&gg, &format!("{pre}.ssm_beta.weight")),
                ssm_conv1d: try_dequant_tensor(&gg, &format!("{pre}.ssm_conv1d.weight")),
                ssm_dt_bias: try_dequant_tensor(&gg, &format!("{pre}.ssm_dt.bias")),
                ssm_norm: try_dequant_tensor(&gg, &format!("{pre}.ssm_norm.weight")),
                ssm_out: try_dequant_tensor(&gg, &format!("{pre}.ssm_out.weight")),
                ffn_norm: if gg.find(&format!("{pre}.ffn_norm.weight")).is_some() {
                    dequant_tensor(&gg, &format!("{pre}.ffn_norm.weight"))?
                } else {
                    dequant_tensor(&gg, &format!("{pre}.post_attention_norm.weight"))?
                },
                w_gate: try_dequant_tensor(&gg, &format!("{pre}.ffn_gate.weight")),
                w_up: try_dequant_tensor(&gg, &format!("{pre}.ffn_up.weight")),
                w_down: try_dequant_tensor(&gg, &format!("{pre}.ffn_down.weight")),
                ffn_gate_inp: try_dequant_tensor(&gg, &format!("{pre}.ffn_gate_inp.weight")),
                ffn_gate_exps: try_dequant_tensor(&gg, &format!("{pre}.ffn_gate_exps.weight")),
                ffn_up_exps: try_dequant_tensor(&gg, &format!("{pre}.ffn_up_exps.weight")),
                ffn_down_exps: try_dequant_tensor(&gg, &format!("{pre}.ffn_down_exps.weight")),
                post_attn_norm: if gg.find(&format!("{pre}.ffn_norm.weight")).is_some() {
                    try_dequant_tensor(&gg, &format!("{pre}.post_attention_norm.weight"))
                } else {
                    None // post_attention_norm was used as ffn_norm
                },
                post_ffn_norm: try_dequant_tensor(&gg, &format!("{pre}.post_ffw_norm.weight")),
                per_layer_inp_gate: try_dequant_tensor(&gg, &format!("{pre}.inp_gate.weight")),
                per_layer_proj: try_dequant_tensor(&gg, &format!("{pre}.proj.weight")),
                per_layer_post_norm: try_dequant_tensor(&gg, &format!("{pre}.post_norm.weight")),
                layer_out_scale: try_dequant_tensor(&gg, &format!("{pre}.layer_output_scale.weight")),
                rope_freqs: try_dequant_tensor(&gg, &format!("{pre}.rope_freqs.weight")),
                is_swa,
                kv_source,
            });
        }
        Ok(Self { cfg, tokenizer, tok_embd, output_norm, output, layers, per_layer_tok_embd, per_layer_model_proj, per_layer_proj_norm })
    }

    pub fn load_with_config(cfg_rt: &RuntimeConfig) -> Result<Self> {
        eprintln!("[engine-rs] load_with_config device={} n_gpu_layers={}", cfg_rt.device, cfg_rt.n_gpu_layers);
        // Init CUDA backend global if requested
        if cfg_rt.device == "cuda" || cfg_rt.device == "auto" {
            match aoryu_cuda::dyn_cuda::DynCuda::new() {
                Ok(b) => {
                    CUDA_BACKEND.get_or_init(|| Some(std::sync::Arc::new(b)));
                    let layers = if cfg_rt.n_gpu_layers < 0 { -1 } else { cfg_rt.n_gpu_layers };
                    CUDA_GPU_LAYERS.store(layers, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("[engine-rs] CUDA matmul backend: enabled (n_gpu_layers={layers}, -1=all)");
                }
                Err(e) => {
                    CUDA_GPU_LAYERS.store(0, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("[engine-rs] CUDA matmul backend: unavailable, CPU fallback ({e})");
                }
            }
        } else {
            CUDA_GPU_LAYERS.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let m = Self::load(&cfg_rt.model_path, cfg_rt.n_ctx as usize)?;
        // Eager-upload weights to GPU when CUDA active (reduces first-token latency).
        if CUDA_GPU_LAYERS.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            if let Some(Some(b)) = CUDA_BACKEND.get() {
                let mut uploaded = 0usize;
                // tok_embd is only used for CPU embedding lookup, never matvec; uploading it wastes VRAM.
                // Respect n_gpu_layers gate (-1 = all): only eager-upload layers that will run on GPU.
                let gpu_layers = CUDA_GPU_LAYERS.load(std::sync::atomic::Ordering::Relaxed);
                let layer_limit = if gpu_layers < 0 { usize::MAX } else { gpu_layers as usize };
                let mut tensors: Vec<&Tensor> = vec![&m.output_norm, &m.output];
                for (li, l) in m.layers.iter().enumerate() {
                    if li >= layer_limit { break; }
                    tensors.push(&l.attn_norm);
                    tensors.push(&l.ffn_norm);
                    for t in [&l.wq,&l.wk,&l.wv,&l.wo,&l.bq,&l.bk,&l.bv,&l.q_norm,&l.k_norm,&l.attn_qkv,&l.attn_gate,&l.ssm_a,&l.ssm_alpha,&l.ssm_beta,&l.ssm_conv1d,&l.ssm_dt_bias,&l.ssm_norm,&l.ssm_out,&l.w_gate,&l.w_up,&l.w_down,&l.ffn_gate_inp,&l.ffn_gate_exps,&l.ffn_up_exps,&l.ffn_down_exps,&l.post_attn_norm,&l.post_ffn_norm,&l.per_layer_inp_gate,&l.per_layer_proj,&l.per_layer_post_norm,&l.layer_out_scale,&l.rope_freqs] {
                        if let Some(tt)=t { tensors.push(tt); }
                    }
                }
                for t in tensors {
                    // Prefere upload quantizado (bytes GGUF crus na GPU); f32 só como fallback.
                    let ok = if t.quant_type_id().is_some() && aoryu_cuda::dyn_cuda::quant_available() {
                        t.quant_buf(b).is_some()
                    } else {
                        t.cuda_f32_buf(b).is_some()
                    };
                    if ok { uploaded += 1; }
                }
                eprintln!("[engine-rs] CUDA weight buffers cached: {uploaded} tensors");
            }
        }
        Ok(m)
    }


    /// Mean-pooled, L2-normalized token embeddings for the given token IDs.
    pub fn embed_tokens(&self, ids: &[u32]) -> Vec<f32> {
        let n_embd = self.cfg.n_embd;
        let mut out = vec![0.0f32; n_embd];
        if ids.is_empty() || n_embd == 0 { return out; }
        for &id in ids {
            let off = (id as usize) * n_embd;
            match &self.tok_embd.data {
                TensorData::F32(v) => {
                    if off + n_embd <= v.len() {
                        for i in 0..n_embd { out[i] += v[off + i]; }
                    }
                }
                TensorData::Raw { ggml_type, bytes } => {
                    let row = dequant_row(bytes, *ggml_type, n_embd, off);
                    for i in 0..n_embd { out[i] += row[i]; }
                }
            }
        }
        let inv = 1.0 / ids.len() as f32;
        let mut norm = 0.0f32;
        for v in out.iter_mut() { *v *= inv; norm += *v * *v; }
        let norm = norm.sqrt().max(1e-12);
        for v in out.iter_mut() { *v /= norm; }
        out
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.cfg.n_layer, self.cfg.n_ctx, self.cfg.n_head_kv, self.cfg.head_dim)
    }

    fn forward_gemma4(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let n_layer = c.n_layer;
        let mut x = vec![0.0f32; n_embd];
        let off = (token as usize) * n_embd;
        match &self.tok_embd.data {
            TensorData::F32(v) => x.copy_from_slice(&v[off..off+n_embd]),
            TensorData::Raw { ggml_type, bytes } => {
                let row = dequant_row(bytes, *ggml_type, n_embd, off);
                x.copy_from_slice(&row);
            }
        }
        if c.embd_scale != 1.0 { for v in x.iter_mut() { *v *= c.embd_scale; } }
        let inp_embd_scaled = x.clone();

        let mut per_layer_inputs: Option<Vec<f32>> = None; // [n_layer * n_embd_per_layer]
        if let (Some(ple), Some(proj_w), Some(proj_norm)) = (&self.per_layer_tok_embd, &self.per_layer_model_proj, &self.per_layer_proj_norm) {
            let npl = c.n_embd_per_layer;
            if npl > 0 {
                let row_len = npl * n_layer;
                let row_off = (token as usize) * row_len;
                let mut inp = match &ple.data {
                    TensorData::F32(v) => v[row_off..row_off+row_len].to_vec(),
                    TensorData::Raw { ggml_type, bytes } => dequant_row(bytes, *ggml_type, row_len, row_off),
                };
                // ref: tok_embd_scale folded with per_layer_input_scale (1/sqrt(2))
                let tok_scale = (npl as f32).sqrt() / 2.0f32.sqrt();
                for v in inp.iter_mut() { *v *= tok_scale; }

                let mut proj = vec![0.0f32; row_len];
                matvec(&mut proj, proj_w, &inp_embd_scaled);
                // ref: per_layer_projection_scale = 1/sqrt(n_embd), proj_norm_w scaled by 1/sqrt(2), eps adjusted
                let per_layer_projection_scale = 1.0f32 / (n_embd as f32).sqrt();
                let per_layer_input_scale = 1.0f32 / 2.0f32.sqrt();
                let proj_eps = c.norm_eps / (per_layer_projection_scale * per_layer_projection_scale);
                let pn = proj_norm.as_f32();
                for li in 0..n_layer {
                    let base = li * npl;
                    let mut ss = 0.0f32;
                    for i in 0..npl { let vv = proj[base+i]; ss += vv*vv; }
                    let inv = 1.0f32 / ((ss / (npl as f32)) + proj_eps).sqrt();
                    for i in 0..npl { proj[base+i] = proj[base+i] * inv * (pn[i] * per_layer_input_scale); }
                }
                for i in 0..row_len { inp[i] += proj[i]; }
                per_layer_inputs = Some(inp);
            }
        }

        let add_one = c.arch == "gemma"; // gemma1 uses +1, gemma2/3/4 use standard weights
        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            let is_swa = layer.is_swa;
            let head_dim = if is_swa && c.head_dim_swa > 0 { c.head_dim_swa } else { c.head_dim };
            let rope_base = if is_swa && c.rope_base_swa > 0.0 { c.rope_base_swa } else { c.rope_base };
            let n_head = c.n_head;
            let n_head_kv = c.n_head_kv;
            let q_dim = n_head * head_dim;
            let kv_dim = n_head_kv * head_dim;

            let mut xb = x.clone();
            rms_norm(&mut xb, layer.attn_norm.as_f32().as_ref(), c.norm_eps, add_one);

            let mut q = vec![0.0f32; q_dim];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            if let Some(wq) = &layer.wq { matvec(&mut q, wq, &xb); } else { continue; }
            if let Some(wk) = &layer.wk { matvec(&mut k, wk, &xb); }
            if let Some(wv) = &layer.wv { matvec(&mut v, wv, &xb); } else { v.copy_from_slice(&k); }

            if let Some(qn) = &layer.q_norm { rms_norm(&mut q, qn.as_f32().as_ref(), c.norm_eps, add_one); }
            if let Some(kn) = &layer.k_norm { rms_norm(&mut k, kn.as_f32().as_ref(), c.norm_eps, add_one); }
            // V rms norm (no weight), per head_dim (llama.cpp ggml_rms_norm)
            for h in 0..n_head_kv {
                let off = h * head_dim;
                let mut ss = 0.0f32;
                for i in 0..head_dim { let vv = v[off+i]; ss += vv*vv; }
                let inv = 1.0f32 / ((ss / (head_dim as f32)) + c.norm_eps).sqrt();
                for i in 0..head_dim { v[off+i] *= inv; }
            }

            if let Some(rf) = &layer.rope_freqs {
                apply_rope_normal_with_freqs(&mut q, n_head, head_dim, pos, rf.as_f32().as_ref(), c.rope_scale);
                apply_rope_normal_with_freqs(&mut k, n_head_kv, head_dim, pos, rf.as_f32().as_ref(), c.rope_scale);
            } else {
                apply_rope_normal(&mut q, n_head, head_dim, pos, rope_base, c.rope_scale);
                apply_rope_normal(&mut k, n_head_kv, head_dim, pos, rope_base, c.rope_scale);
            }

            let kv_layer = layer.kv_source.unwrap_or(l);
            if layer.kv_source.is_none() {
                cache.ensure_linear(l, kv_dim);
                cache.write(l, pos, &k, &v);
            }
            let kv_dim_store = cache.kv_dim_for(kv_layer, kv_dim);

            let n_rep = n_head / n_head_kv.max(1);
            let scale = if c.attention_scale > 0.0 { c.attention_scale } else { 1.0 / (head_dim as f32).sqrt() };
            let mut attn_out = vec![0.0f32; q_dim];
            let attn_start = if is_swa && c.sliding_window > 0 && pos + 1 > c.sliding_window { pos + 1 - c.sliding_window } else { 0 };
            for h in 0..n_head {
                let kvh = h / n_rep;
                let mut scores = Vec::with_capacity(pos + 1 - attn_start);
                for t in attn_start..=pos {
                    let k_row = cache.read_k_at(kv_layer, t, kv_dim_store);
                    let mut dot = 0.0f32;
                    let qoff = h * head_dim;
                    let koff = kvh * head_dim;
                    for i in 0..head_dim { dot += q[qoff+i] * k_row[koff+i]; }
                    scores.push(dot * scale);
                }
                let mut maxv = f32::NEG_INFINITY;
                for &sv in &scores { if sv > maxv { maxv = sv; } }
                let mut sum = 0.0f32;
                for sv in scores.iter_mut() { *sv = (*sv - maxv).exp(); sum += *sv; }
                let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
                for sv in scores.iter_mut() { *sv *= inv; }
                let qout = h * head_dim;
                let mut si = 0usize;
                for t in attn_start..=pos {
                    let v_row = cache.read_v_at(kv_layer, t, kv_dim_store);
                    let voff = kvh * head_dim;
                    let wgt = scores[si]; si += 1;
                    for i in 0..head_dim { attn_out[qout+i] += wgt * v_row[voff+i]; }
                }
            }

            let mut proj = vec![0.0f32; n_embd];
            if let Some(wo) = &layer.wo { matvec(&mut proj, wo, &attn_out); }
            if let Some(pn) = &layer.post_attn_norm { rms_norm(&mut proj, pn.as_f32().as_ref(), c.norm_eps, add_one); }
            for i in 0..n_embd { x[i] += proj[i]; }

            let mut cur = x.clone();
            rms_norm(&mut cur, layer.ffn_norm.as_f32().as_ref(), c.norm_eps, add_one);
            let mut gate = vec![0.0f32; c.n_ff];
            let mut up = vec![0.0f32; c.n_ff];
            if let Some(wg)=&layer.w_gate { matvec(&mut gate, wg, &cur); }
            if let Some(wu)=&layer.w_up { matvec(&mut up, wu, &cur); }
            for i in 0..c.n_ff { gate[i] = gelu(gate[i]) * up[i]; }
            let mut down = vec![0.0f32; n_embd];
            if let Some(wd)=&layer.w_down { matvec(&mut down, wd, &gate); }
            if let Some(pn) = &layer.post_ffn_norm { rms_norm(&mut down, pn.as_f32().as_ref(), c.norm_eps, add_one); }
            for i in 0..n_embd { x[i] += down[i]; }

            if let (Some(inp_layer_all), Some(gate_w), Some(proj_w), Some(post_norm)) = (&per_layer_inputs, &layer.per_layer_inp_gate, &layer.per_layer_proj, &layer.per_layer_post_norm) {
                let npl = c.n_embd_per_layer;
                let mut gated = vec![0.0f32; npl];
                matvec(&mut gated, gate_w, &x);
                for v in gated.iter_mut() { *v = gelu(*v); }
                let base = l * npl;
                for i in 0..npl { gated[i] *= inp_layer_all[base + i]; }
                let mut proj_out = vec![0.0f32; n_embd];
                matvec(&mut proj_out, proj_w, &gated);
                rms_norm(&mut proj_out, post_norm.as_f32().as_ref(), c.norm_eps, add_one);
                for i in 0..n_embd { x[i] += proj_out[i]; }
            }

            if let Some(sc) = &layer.layer_out_scale {
                let sv = sc.as_f32();
                let svv = if sv.is_empty() { 1.0 } else { sv[0] };
                for v in x.iter_mut() { *v *= svv; }
            }
        }
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);

        rms_norm(&mut x, self.output_norm.as_f32().as_ref(), c.norm_eps, add_one);
        let mut logits = vec![0.0f32; c.n_vocab];
        matvec(&mut logits, &self.output, &x);
        if let Some(cap) = c.final_softcap { for v in logits.iter_mut() { *v = cap * (*v / cap).tanh(); } }
        if std::env::var("AORYU_DEBUG").ok().as_deref()==Some("1") {
            let mut top: Vec<(usize,f32)> = logits.iter().cloned().enumerate().collect();
            top.sort_by(|a,b| b.1.partial_cmp(&a.1).unwrap());
            eprintln!("[debug] top5 logits:");
            for (i,v) in top.iter().take(5) { eprintln!("  tok={} logit={:.4} piece={:?}", i, v, self.tokenizer.decode(&[*i as u32])); }
        }
        logits
    }


    /// Passo recorrente GDN de um token: conv1d causal + SiLU, L2 q/k, delta rule com estado, RMSNorm×silu(z).
    /// Entradas são as linhas já projetadas (qkv, z, alpha, beta); retorno é a linha de saída v_dim (pré ssm_out).
    fn gdn_step_rows(layer: &Layer, qkv_row: &[f32], z_row: &[f32], alpha_row: &[f32], beta_row: &[f32], cache: &mut KvCache, l: usize, c: &ModelConfig) -> Vec<f32> {
        let d_state = if c.ssm_state_size > 0 { c.ssm_state_size } else { 128 };
        let taps = if c.ssm_conv_kernel > 0 { c.ssm_conv_kernel } else { 4 };
        let wconv = layer.ssm_conv1d.as_ref().expect("gdn conv1d");
        let wdtb = layer.ssm_dt_bias.as_ref().expect("gdn dt bias");
        let wa = layer.ssm_a.as_ref().expect("gdn a");
        let wnorm = layer.ssm_norm.as_ref().expect("gdn norm");
        let walpha = layer.ssm_alpha.as_ref().expect("gdn alpha");
        let wqkv = layer.attn_qkv.as_ref().expect("gdn qkv");
        let h_v = walpha.dim1();
        let v_dim = h_v * d_state;
        let qkv_dim = wqkv.dim1();
        let h_k = (qkv_dim - v_dim) / 2 / d_state;
        let q_dim_g = h_k * d_state;
        if cache.conv[l].len() != qkv_dim * (taps - 1) { cache.conv[l] = vec![0.0f32; qkv_dim * (taps - 1)]; }
        let conv_w = wconv.as_f32();
        let mut conv_out = vec![0.0f32; qkv_dim];
        for ch in 0..qkv_dim {
            let base = ch * (taps - 1);
            let mut acc = 0.0f32;
            for t in 0..taps - 1 { acc += cache.conv[l][base + t] * conv_w[ch * taps + t]; }
            acc += qkv_row[ch] * conv_w[ch * taps + taps - 1];
            for t in 0..taps - 2 { cache.conv[l][base + t] = cache.conv[l][base + t + 1]; }
            cache.conv[l][base + taps - 2] = qkv_row[ch];
            conv_out[ch] = silu(acc);
        }
        for head in 0..2 * h_k {
            let off = head * d_state;
            let mut ss = 0.0f32;
            for i in 0..d_state { let vv = conv_out[off + i]; ss += vv * vv; }
            let inv = 1.0f32 / (ss + c.norm_eps).sqrt();
            for i in 0..d_state { conv_out[off + i] *= inv; }
        }
        let dt_bias = wdtb.as_f32();
        let ssm_a_w = wa.as_f32();
        let mut beta = vec![0.0f32; h_v];
        let mut decay = vec![0.0f32; h_v];
        for h in 0..h_v {
            beta[h] = 1.0 / (1.0 + (-beta_row[h]).exp());
            let v = alpha_row[h] + dt_bias.get(h).copied().unwrap_or(0.0);
            let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
            decay[h] = (sp * ssm_a_w.get(h).copied().unwrap_or(0.0)).exp();
        }
        if cache.ssm[l].len() != h_v * d_state * d_state { cache.ssm[l] = vec![0.0f32; h_v * d_state * d_state]; }
        let norm_w = wnorm.as_f32();
        let inv_sqrt_d = 1.0f32 / (d_state as f32).sqrt();
        let mut gdn_out = vec![0.0f32; v_dim];
        for h in 0..h_v {
            let kh = h % h_k.max(1);
            let qh = &conv_out[kh * d_state..(kh + 1) * d_state];
            let khv = &conv_out[q_dim_g + kh * d_state..q_dim_g + (kh + 1) * d_state];
            let vh = &conv_out[2 * q_dim_g + h * d_state..2 * q_dim_g + (h + 1) * d_state];
            let sbase = h * d_state * d_state;
            let g = decay[h];
            let mut delta = vec![0.0f32; d_state];
            for col in 0..d_state {
                let mut kv = 0.0f32;
                for row in 0..d_state { kv += cache.ssm[l][sbase + row * d_state + col] * khv[row]; }
                delta[col] = (vh[col] - g * kv) * beta[h];
            }
            for row in 0..d_state {
                for col in 0..d_state {
                    let idx = sbase + row * d_state + col;
                    cache.ssm[l][idx] = g * cache.ssm[l][idx] + khv[row] * delta[col];
                }
            }
            let mut o = vec![0.0f32; d_state];
            for col in 0..d_state {
                let mut acc = 0.0f32;
                for row in 0..d_state { acc += cache.ssm[l][sbase + row * d_state + col] * qh[row]; }
                o[col] = acc * inv_sqrt_d;
            }
            let mut ss = 0.0f32;
            for vv in &o { ss += vv * vv; }
            let inv = 1.0f32 / ((ss / d_state as f32) + c.norm_eps).sqrt();
            for col in 0..d_state {
                let gw = norm_w.get(col).copied().unwrap_or(1.0);
                gdn_out[h * d_state + col] = o[col] * inv * gw * silu(z_row[h * d_state + col]);
            }
        }
        gdn_out
    }

    /// Prefill em lote: projeções em GEMM por camada; estado (GDN/KV/attn) sequencial. Retorna logits do último token.
    pub fn forward_batch(&self, tokens: &[u32], start_pos: usize, cache: &mut KvCache) -> Vec<f32> {
        if tokens.is_empty() { return vec![0.0; self.cfg.n_vocab]; }
        if self.cfg.arch == "gemma4" || tokens.len() == 1 {
            let mut logits = Vec::new();
            for (i,&tok) in tokens.iter().enumerate() { logits = self.forward(tok, start_pos + i, cache); }
            return logits;
        }
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let n_tok = tokens.len();
        let mut x = vec![0.0f32; n_tok * n_embd];
        for (t,&tok) in tokens.iter().enumerate() {
            let off = (tok as usize) * n_embd;
            let dst = &mut x[t*n_embd..(t+1)*n_embd];
            match &self.tok_embd.data {
                TensorData::F32(v) => dst.copy_from_slice(&v[off..off+n_embd]),
                TensorData::Raw { ggml_type, bytes } => { let row = dequant_row(bytes, *ggml_type, n_embd, off); dst.copy_from_slice(&row); }
            }
            if c.embd_scale != 1.0 { for v in dst.iter_mut() { *v *= c.embd_scale; } }
        }
        let add_one = c.arch == "gemma";
        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            let mut xb = x.clone();
            for t in 0..n_tok { rms_norm(&mut xb[t*n_embd..(t+1)*n_embd], layer.attn_norm.as_f32().as_ref(), c.norm_eps, add_one); }

            if layer.wq.is_none() && layer.attn_qkv.is_some() && layer.ssm_out.is_some() {
                if let (Some(wqkv), Some(wgate), Some(walpha), Some(wbeta), Some(wout)) = (&layer.attn_qkv, &layer.attn_gate, &layer.ssm_alpha, &layer.ssm_beta, &layer.ssm_out) {
                    let qkv_all = gemm_rows(wqkv, &xb, n_tok);
                    let z_all = gemm_rows(wgate, &xb, n_tok);
                    let alpha_all = gemm_rows(walpha, &xb, n_tok);
                    let beta_all = gemm_rows(wbeta, &xb, n_tok);
                    let qkv_dim = wqkv.dim1(); let v_dim = wgate.dim1(); let h_v = walpha.dim1();
                    let mut gdn_all = vec![0.0f32; n_tok * v_dim];
                    for t in 0..n_tok {
                        let qkv_row = &qkv_all[t*qkv_dim..(t+1)*qkv_dim];
                        let z_row = &z_all[t*v_dim..(t+1)*v_dim];
                        let a_row = &alpha_all[t*h_v..(t+1)*h_v];
                        let b_row = &beta_all[t*h_v..(t+1)*h_v];
                        let out = Self::gdn_step_rows(layer, qkv_row, z_row, a_row, b_row, cache, l, c);
                        gdn_all[t*v_dim..(t+1)*v_dim].copy_from_slice(&out);
                    }
                    let proj_all = gemm_rows(wout, &gdn_all, n_tok);
                    for i in 0..x.len() { x[i] += proj_all[i]; }
                }
            } else if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (&layer.wq, &layer.wk, &layer.wv, &layer.wo) {
                let q_dim = wq.dim1(); let k_dim = wk.dim1(); let v_dim = wv.dim1();
                let q_all = gemm_rows(wq, &xb, n_tok);
                let k_all = gemm_rows(wk, &xb, n_tok);
                let v_all = gemm_rows(wv, &xb, n_tok);
                let q_head_dim = q_dim / c.n_head.max(1);
                let k_head_dim = k_dim / c.n_head_kv.max(1);
                let v_head_dim = v_dim / c.n_head_kv.max(1);
                let out_dim = c.n_head * v_head_dim;
                let mut attn_out_all = vec![0.0f32; n_tok * out_dim];
                let n_rep = c.n_head / c.n_head_kv.max(1);
                let scale = if c.attention_scale > 0.0 { c.attention_scale } else { 1.0f32 / (q_head_dim as f32).sqrt() };
                let kv_dim_store = c.n_head_kv * k_head_dim.max(v_head_dim);
                let q_is_gated = c.arch == "qwen35" && c.head_dim > 0 && q_dim == c.n_head * 2 * c.head_dim;
                let q_head_dim_eff = if q_is_gated { c.head_dim } else { q_head_dim };
                let mut scores_buf = vec![0.0f32; start_pos + n_tok];
                let mut attn_out = vec![0.0f32; out_dim];
                for t in 0..n_tok {
                    let pos = start_pos + t;
                    let mut q = q_all[t*q_dim..(t+1)*q_dim].to_vec();
                    let mut k = k_all[t*k_dim..(t+1)*k_dim].to_vec();
                    let mut vrow = v_all[t*v_dim..(t+1)*v_dim].to_vec();
                    if let Some(b) = &layer.bq { add_inplace(&mut q, b.as_f32().as_ref()); }
                    if let Some(b) = &layer.bk { add_inplace(&mut k, b.as_f32().as_ref()); }
                    if let Some(b) = &layer.bv { add_inplace(&mut vrow, b.as_f32().as_ref()); }
                    let mut attn_gate_q: Option<Vec<f32>> = None;
                    if q_is_gated {
                        let hd = c.head_dim; let stride = 2 * hd;
                        let mut q_only = vec![0.0f32; c.n_head * hd]; let mut gate_only = vec![0.0f32; c.n_head * hd];
                        for h in 0..c.n_head { q_only[h*hd..(h+1)*hd].copy_from_slice(&q[h*stride..h*stride+hd]); gate_only[h*hd..(h+1)*hd].copy_from_slice(&q[h*stride+hd..h*stride+stride]); }
                        q = q_only; attn_gate_q = Some(gate_only);
                    }
                    if let Some(qn) = &layer.q_norm { rms_norm(&mut q, qn.as_f32().as_ref(), c.norm_eps, add_one); }
                    if let Some(kn) = &layer.k_norm { rms_norm(&mut k, kn.as_f32().as_ref(), c.norm_eps, add_one); }
                    if c.rope_dimension_count > 0 && c.rope_dimension_count < q_head_dim_eff && c.rope_dimension_count < k_head_dim {
                        apply_rope_partial_neox(&mut q, c.n_head, q_head_dim_eff, c.rope_dimension_count, pos, c.rope_base, c.rope_scale);
                        apply_rope_partial_neox(&mut k, c.n_head_kv, k_head_dim, c.rope_dimension_count, pos, c.rope_base, c.rope_scale);
                    } else if c.rope_neox { apply_rope(&mut q, c.n_head, q_head_dim_eff, pos, c.rope_base, c.rope_scale); apply_rope(&mut k, c.n_head_kv, k_head_dim, pos, c.rope_base, c.rope_scale); }
                    else { apply_rope_normal(&mut q, c.n_head, q_head_dim_eff, pos, c.rope_base, c.rope_scale); apply_rope_normal(&mut k, c.n_head_kv, k_head_dim, pos, c.rope_base, c.rope_scale); }
                    let mut k_store = vec![0.0f32; kv_dim_store]; let mut v_store = vec![0.0f32; kv_dim_store];
                    k_store[..k_dim].copy_from_slice(&k); v_store[..v_dim].copy_from_slice(&vrow);
                    cache.write(l, pos, &k_store, &v_store);
                    attn_out.fill(0.0);
                    let block_tokens = cache.block_tokens;
                    let last_block = pos / block_tokens;
                    for h in 0..c.n_head {
                        let kvh = h / n_rep.max(1);
                        let qoff = h * q_head_dim_eff;
                        let koff = kvh * k_head_dim;
                        let d = q_head_dim_eff.min(k_head_dim);
                        let qh = &q[qoff..qoff+d];
                        for bi in 0..=last_block {
                            let t0 = bi * block_tokens;
                            let t1 = ((bi + 1) * block_tokens - 1).min(pos);
                            let kblk = &cache.k_pages[l][bi];
                            for ttok in t0..=t1 {
                                let off = ((ttok % block_tokens) * kv_dim_store) + koff;
                                let ks = &kblk[off..off+d];
                                let mut dot = 0.0f32;
                                for i in 0..d { dot += qh[i] * ks[i]; }
                                let mut sc = dot * scale;
                                if let Some(cap) = c.attn_softcap { sc = cap * (sc / cap).tanh(); }
                                scores_buf[ttok] = sc;
                            }
                        }
                        softmax(&mut scores_buf[..=pos]);
                        let qout = h * v_head_dim;
                        let voff = kvh * v_head_dim;
                        let outsl = &mut attn_out[qout..qout+v_head_dim];
                        for bi in 0..=last_block {
                            let t0 = bi * block_tokens;
                            let t1 = ((bi + 1) * block_tokens - 1).min(pos);
                            let vblk = &cache.v_pages[l][bi];
                            for ttok in t0..=t1 {
                                let wgt = scores_buf[ttok];
                                let off = ((ttok % block_tokens) * kv_dim_store) + voff;
                                let vs = &vblk[off..off+v_head_dim];
                                for i in 0..v_head_dim { outsl[i] += wgt * vs[i]; }
                            }
                        }
                    }
                    if let Some(gq) = &attn_gate_q { for i in 0..attn_out.len().min(gq.len()) { attn_out[i] *= 1.0 / (1.0 + (-gq[i]).exp()); } }
                    attn_out_all[t*out_dim..(t+1)*out_dim].copy_from_slice(&attn_out);
                }
                let proj_all = gemm_rows(wo, &attn_out_all, n_tok);
                for t in 0..n_tok {
                    let dst = &mut x[t*n_embd..(t+1)*n_embd]; let src = &proj_all[t*n_embd..(t+1)*n_embd];
                    if let Some(pn) = &layer.post_attn_norm { let mut tmp = src.to_vec(); rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one); add_inplace(dst, &tmp); }
                    else { add_inplace(dst, src); }
                }
            }

            let mut xb2 = x.clone();
            for t in 0..n_tok { rms_norm(&mut xb2[t*n_embd..(t+1)*n_embd], layer.ffn_norm.as_f32().as_ref(), c.norm_eps, add_one); }
            if let (Some(w_gate), Some(w_up), Some(w_down)) = (&layer.w_gate, &layer.w_up, &layer.w_down) {
                let gate_all = gemm_rows(w_gate, &xb2, n_tok);
                let up_all = gemm_rows(w_up, &xb2, n_tok);
                let mut hidden = vec![0.0f32; n_tok * c.n_ff];
                if c.use_gelu_tanh { for i in 0..hidden.len() { hidden[i] = gelu_tanh(gate_all[i]) * up_all[i]; } }
                else { for i in 0..hidden.len() { hidden[i] = silu(gate_all[i]) * up_all[i]; } }
                let down_all = gemm_rows(w_down, &hidden, n_tok);
                for t in 0..n_tok {
                    let dst = &mut x[t*n_embd..(t+1)*n_embd]; let src = &down_all[t*n_embd..(t+1)*n_embd];
                    if let Some(pn) = &layer.post_ffn_norm { let mut tmp = src.to_vec(); rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one); add_inplace(dst, &tmp); }
                    else { add_inplace(dst, src); }
                }
            } else if let (Some(router), Some(gate_exps), Some(up_exps), Some(down_exps)) = (&layer.ffn_gate_inp, &layer.ffn_gate_exps, &layer.ffn_up_exps, &layer.ffn_down_exps) {
                let n_experts = router.dim1().max(c.n_experts).max(1); let n_used = c.n_experts_used.max(2).min(n_experts); let ff = c.n_ff;
                for t in 0..n_tok {
                    let xb_row = &xb2[t*n_embd..(t+1)*n_embd];
                    let mut rlogits = vec![0.0f32; n_experts]; matvec(&mut rlogits, router, xb_row);
                    let mut idxs: Vec<usize> = (0..n_experts).collect(); idxs.sort_by(|&a,&b| rlogits[b].partial_cmp(&rlogits[a]).unwrap_or(std::cmp::Ordering::Equal)); idxs.truncate(n_used);
                    let maxv = idxs.iter().map(|&i| rlogits[i]).fold(f32::NEG_INFINITY, f32::max);
                    let mut wts = vec![0.0f32; idxs.len()]; let mut ssum=0.0f32; for (j,&i) in idxs.iter().enumerate() { wts[j]=(rlogits[i]-maxv).exp(); ssum+=wts[j]; }
                    if ssum>0.0 { for w in wts.iter_mut() { *w/=ssum; } }
                    let mut moe_out = vec![0.0f32; n_embd];
                    for (j,&eidx) in idxs.iter().enumerate() {
                        let wt=wts[j]; let mut gate=vec![0.0f32; ff]; let mut upv=vec![0.0f32; ff];
                        matvec_expert(&mut gate, gate_exps, xb_row, eidx, n_experts, ff); matvec_expert(&mut upv, up_exps, xb_row, eidx, n_experts, ff);
                        for i in 0..ff { gate[i]=silu(gate[i])*upv[i]; }
                        let mut down=vec![0.0f32; n_embd]; matvec_expert_down(&mut down, down_exps, &gate, eidx, n_experts, ff, n_embd);
                        for i in 0..n_embd { moe_out[i]+=down[i]*wt; }
                    }
                    let dst=&mut x[t*n_embd..(t+1)*n_embd];
                    if let Some(pn)=&layer.post_ffn_norm { let mut tmp=moe_out.clone(); rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one); add_inplace(dst,&tmp); } else { add_inplace(dst,&moe_out); }
                }
            }
        }
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
        let mut lastv = x[(n_tok-1)*n_embd..n_tok*n_embd].to_vec();
        rms_norm(&mut lastv, self.output_norm.as_f32().as_ref(), c.norm_eps, add_one);
        let mut logits = vec![0.0f32; c.n_vocab];
        matvec(&mut logits, &self.output, &lastv);
        if let Some(cap) = c.final_softcap { for v in logits.iter_mut() { *v = cap * (*v / cap).tanh(); } }
        logits
    }
    pub fn forward(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        if self.cfg.arch == "gemma4" {
            return self.forward_gemma4(token, pos, cache);
        }
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let mut x = vec![0.0f32; n_embd];
        // embedding
        let off = (token as usize) * n_embd;
        match &self.tok_embd.data {
            TensorData::F32(v) => x.copy_from_slice(&v[off..off+n_embd]),
            TensorData::Raw { ggml_type, bytes } => {
                let row = dequant_row(bytes, *ggml_type, n_embd, off);
                x.copy_from_slice(&row);
            }
        }
        if c.embd_scale != 1.0 { for v in x.iter_mut() { *v *= c.embd_scale; } }

        let mut xb = vec![0.0f32; n_embd];
        let mut q = vec![0.0f32; c.n_head * c.head_dim];
        let mut k = vec![0.0f32; c.n_head_kv * c.head_dim];
        let mut v = vec![0.0f32; c.n_head_kv * c.head_dim];
        let mut attn_out = vec![0.0f32; c.n_head * c.head_dim];
        let mut ffn_gate = vec![0.0f32; c.n_ff];
        let mut ffn_up = vec![0.0f32; c.n_ff];
        let mut ffn_down = vec![0.0f32; n_embd];
        let add_one = c.arch == "gemma";

        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            // attn norm
            xb.copy_from_slice(&x);
            rms_norm(&mut xb, layer.attn_norm.as_f32().as_ref(), c.norm_eps, add_one);

            // GDN (qwen35 linear layers): attn_qkv + ssm_* — gated delta-rule recurrent step.
            // Math follows llama.cpp qwen35 / fused_gdn (conv1d causal + SiLU, L2-norm q/k,
            // decay exp(softplus(alpha+dt)*A), delta rule, RMSNorm gated by silu(z), out proj).
            if layer.wq.is_none() && layer.attn_qkv.is_some() && layer.ssm_out.is_some() {
                if let (Some(wqkv), Some(wgate), Some(walpha), Some(wbeta), Some(wconv), Some(wdtb), Some(wa), Some(wnorm), Some(wout)) =
                    (&layer.attn_qkv, &layer.attn_gate, &layer.ssm_alpha, &layer.ssm_beta, &layer.ssm_conv1d, &layer.ssm_dt_bias, &layer.ssm_a, &layer.ssm_norm, &layer.ssm_out)
                {
                    let d_state = if c.ssm_state_size > 0 { c.ssm_state_size } else { 128 };
                    let taps = if c.ssm_conv_kernel > 0 { c.ssm_conv_kernel } else { 4 };
                    let h_v = walpha.dim1();
                    let v_dim = h_v * d_state;
                    let qkv_dim = wqkv.dim1();
                    if h_v > 0 && taps >= 2 && qkv_dim > v_dim && (qkv_dim - v_dim) % (2 * d_state) == 0 {
                        let h_k = (qkv_dim - v_dim) / 2 / d_state;
                        let q_dim_g = h_k * d_state;
                        let mut qkv = vec![0.0f32; qkv_dim];
                        matvec(&mut qkv, wqkv, &xb);
                        let mut beta_raw = vec![0.0f32; h_v];
                        matvec(&mut beta_raw, wbeta, &xb);
                        let mut alpha_raw = vec![0.0f32; h_v];
                        matvec(&mut alpha_raw, walpha, &xb);
                        let mut z = vec![0.0f32; v_dim];
                        matvec(&mut z, wgate, &xb);
                        let gdn_out = Self::gdn_step_rows(layer, &qkv, &z, &alpha_raw, &beta_raw, cache, l, c);
                        let mut proj = vec![0.0f32; n_embd];
                        matvec(&mut proj, wout, &gdn_out);
                        add_inplace(&mut x, &proj);
                    }
                }
            } else if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (&layer.wq, &layer.wk, &layer.wv, &layer.wo) {
                let q_dim = wq.dim1();
                let k_dim = wk.dim1();
                let v_dim = wv.dim1();
                let q_head_dim = q_dim / c.n_head.max(1);
                let k_head_dim = k_dim / c.n_head_kv.max(1);
                let v_head_dim = v_dim / c.n_head_kv.max(1);
                if q.len() != q_dim { q = vec![0.0; q_dim]; }
                if k.len() != k_dim { k = vec![0.0; k_dim]; }
                if v.len() != v_dim { v = vec![0.0; v_dim]; }
                matvec(&mut q, wq, &xb);
                matvec(&mut k, wk, &xb);
                matvec(&mut v, wv, &xb);
                if let Some(b) = &layer.bq { add_inplace(&mut q, b.as_f32().as_ref()); }
                if let Some(b) = &layer.bk { add_inplace(&mut k, b.as_f32().as_ref()); }
                if let Some(b) = &layer.bv { add_inplace(&mut v, b.as_f32().as_ref()); }
                // qwen35 full-attention: attn_q funde pares [q|gate] por head (stride 2*head_dim);
                // gate vira multiplicador sigmoid da saída da atenção (llama.cpp k_attn_prep/k_attn).
                let mut attn_gate_q: Option<Vec<f32>> = None;
                if c.arch == "qwen35" && c.head_dim > 0 && q_dim == c.n_head * 2 * c.head_dim {
                    let hd = c.head_dim;
                    let stride = 2 * hd;
                    let mut q_only = vec![0.0f32; c.n_head * hd];
                    let mut gate_only = vec![0.0f32; c.n_head * hd];
                    for h in 0..c.n_head {
                        q_only[h * hd..(h + 1) * hd].copy_from_slice(&q[h * stride..h * stride + hd]);
                        gate_only[h * hd..(h + 1) * hd].copy_from_slice(&q[h * stride + hd..h * stride + stride]);
                    }
                    q = q_only;
                    attn_gate_q = Some(gate_only);
                }
                let q_head_dim = if attn_gate_q.is_some() { c.head_dim } else { q_head_dim };
                if let Some(qn) = &layer.q_norm { rms_norm(&mut q, qn.as_f32().as_ref(), c.norm_eps, add_one); }
                if let Some(kn) = &layer.k_norm { rms_norm(&mut k, kn.as_f32().as_ref(), c.norm_eps, add_one); }
                if c.rope_dimension_count > 0 && c.rope_dimension_count < q_head_dim && c.rope_dimension_count < k_head_dim {
                    apply_rope_partial_neox(&mut q, c.n_head, q_head_dim, c.rope_dimension_count, pos, c.rope_base, c.rope_scale);
                    apply_rope_partial_neox(&mut k, c.n_head_kv, k_head_dim, c.rope_dimension_count, pos, c.rope_base, c.rope_scale);
                } else if c.rope_neox { apply_rope(&mut q, c.n_head, q_head_dim, pos, c.rope_base, c.rope_scale); apply_rope(&mut k, c.n_head_kv, k_head_dim, pos, c.rope_base, c.rope_scale); }
                else { apply_rope_normal(&mut q, c.n_head, q_head_dim, pos, c.rope_base, c.rope_scale); apply_rope_normal(&mut k, c.n_head_kv, k_head_dim, pos, c.rope_base, c.rope_scale); }
                let kv_dim_store = c.n_head_kv * k_head_dim.max(v_head_dim);
                let mut k_store = vec![0.0f32; kv_dim_store];
                let mut v_store = vec![0.0f32; kv_dim_store];
                k_store[..k_dim].copy_from_slice(&k);
                v_store[..v_dim].copy_from_slice(&v);
                cache.write(l, pos, &k_store, &v_store);
                let n_rep = c.n_head / c.n_head_kv.max(1);
                let scale = if c.attention_scale > 0.0 { c.attention_scale } else { 1.0f32 / (q_head_dim as f32).sqrt() };
                let out_dim = c.n_head * v_head_dim;
                if attn_out.len() != out_dim { attn_out = vec![0.0; out_dim]; }
                attn_out.fill(0.0);
                let mut scores = vec![0.0f32; pos + 1];
                let block_tokens = cache.block_tokens;
                let last_block = pos / block_tokens;
                for h in 0..c.n_head {
                    let kvh = h / n_rep.max(1);
                    let qoff = h * q_head_dim;
                    let koff = kvh * k_head_dim;
                    let d = q_head_dim.min(k_head_dim);
                    let qh = &q[qoff..qoff+d];
                    for bi in 0..=last_block {
                        let t0 = bi * block_tokens;
                        let t1 = ((bi + 1) * block_tokens - 1).min(pos);
                        let kblk = &cache.k_pages[l][bi];
                        for t in t0..=t1 {
                            let off = ((t % block_tokens) * kv_dim_store) + koff;
                            let ks = &kblk[off..off+d];
                            let mut dot = 0.0f32;
                            for i in 0..d { dot += qh[i] * ks[i]; }
                            let mut sc = dot * scale;
                            if let Some(cap) = c.attn_softcap { sc = cap * (sc / cap).tanh(); }
                            scores[t] = sc;
                        }
                    }
                    softmax(&mut scores[..=pos]);
                    let qout = h * v_head_dim;
                    let voff = kvh * v_head_dim;
                    let outsl = &mut attn_out[qout..qout+v_head_dim];
                    for bi in 0..=last_block {
                        let t0 = bi * block_tokens;
                        let t1 = ((bi + 1) * block_tokens - 1).min(pos);
                        let vblk = &cache.v_pages[l][bi];
                        for t in t0..=t1 {
                            let wgt = scores[t];
                            let off = ((t % block_tokens) * kv_dim_store) + voff;
                            let vs = &vblk[off..off+v_head_dim];
                            for i in 0..v_head_dim { outsl[i] += wgt * vs[i]; }
                        }
                    }
                }
                if let Some(gq) = &attn_gate_q {
                    for i in 0..attn_out.len().min(gq.len()) { attn_out[i] *= 1.0 / (1.0 + (-gq[i]).exp()); }
                }
                let mut proj = vec![0.0f32; n_embd];
                matvec(&mut proj, wo, &attn_out);
                if let Some(pn) = &layer.post_attn_norm {
                    let mut tmp = proj.clone();
                    rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one);
                    add_inplace(&mut x, &tmp);
                } else {
                    add_inplace(&mut x, &proj);
                }
            }

            // ffn / moe
            xb.copy_from_slice(&x);
            rms_norm(&mut xb, layer.ffn_norm.as_f32().as_ref(), c.norm_eps, add_one);
            if let (Some(w_gate), Some(w_up), Some(w_down)) = (&layer.w_gate, &layer.w_up, &layer.w_down) {
                if ffn_gate.len() != c.n_ff { ffn_gate = vec![0.0; c.n_ff]; }
                if ffn_up.len() != c.n_ff { ffn_up = vec![0.0; c.n_ff]; }
                matvec(&mut ffn_gate, w_gate, &xb);
                matvec(&mut ffn_up, w_up, &xb);
                if c.use_gelu_tanh {
                    for i in 0..c.n_ff { ffn_gate[i] = gelu_tanh(ffn_gate[i]) * ffn_up[i]; }
                } else if std::env::var("AORYU_GPU_RESIDENT").ok().as_deref() == Some("1") && cuda_enabled_here() {
                    let mut done = false;
                    if let Some(Some(b)) = CUDA_BACKEND.get() {
                        let n = c.n_ff;
                        if b.ensure_scratch(n.max(n_embd)).is_ok() {
                            let ok = b.with_scratch(|s| unsafe {
                                b.copy_h2d(s.gate, ffn_gate.as_ptr() as *const _, n*4)?;
                                b.copy_h2d(s.up, ffn_up.as_ptr() as *const _, n*4)?;
                                b.silu_mul_dev(s.gate, s.up, n)?;
                                b.copy_d2h(ffn_gate.as_mut_ptr() as *mut _, s.gate as *const _, n*4)?;
                                Ok(())
                            }).is_ok();
                            done = ok;
                        }
                    }
                    if !done { for i in 0..c.n_ff { ffn_gate[i] = silu(ffn_gate[i]) * ffn_up[i]; } }
                } else {
                    for i in 0..c.n_ff { ffn_gate[i] = silu(ffn_gate[i]) * ffn_up[i]; }
                }
                if ffn_down.len() != n_embd { ffn_down = vec![0.0; n_embd]; }
                ffn_down.fill(0.0);
                matvec(&mut ffn_down, w_down, &ffn_gate);
                if let Some(pn) = &layer.post_ffn_norm {
                    let mut tmp = ffn_down.clone();
                    rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one);
                    add_inplace(&mut x, &tmp);
                } else {
                    add_inplace(&mut x, &ffn_down);
                }
            } else if let (Some(router), Some(gate_exps), Some(up_exps), Some(down_exps)) = (&layer.ffn_gate_inp, &layer.ffn_gate_exps, &layer.ffn_up_exps, &layer.ffn_down_exps) {
                // MoE merged-expert path (Mixtral-style GGUF tensors)
                let n_experts = router.dim1().max(c.n_experts).max(1);
                let n_used = c.n_experts_used.max(2).min(n_experts);
                let mut rlogits = vec![0.0f32; n_experts];
                matvec(&mut rlogits, router, &xb);
                let mut idxs: Vec<usize> = (0..n_experts).collect();
                idxs.sort_by(|&a,&b| rlogits[b].partial_cmp(&rlogits[a]).unwrap_or(std::cmp::Ordering::Equal));
                idxs.truncate(n_used);
                let maxv = idxs.iter().map(|&i| rlogits[i]).fold(f32::NEG_INFINITY, f32::max);
                let mut wts = vec![0.0f32; idxs.len()];
                let mut ssum = 0.0f32;
                for (j,&i) in idxs.iter().enumerate() { wts[j] = (rlogits[i]-maxv).exp(); ssum += wts[j]; }
                if ssum > 0.0 { for w in wts.iter_mut() { *w /= ssum; } }
                let mut moe_out = vec![0.0f32; n_embd];
                let ff = c.n_ff;
                for (j,&eidx) in idxs.iter().enumerate() {
                    let wt = wts[j];
                    let mut gate = vec![0.0f32; ff];
                    let mut upv = vec![0.0f32; ff];
                    matvec_expert(&mut gate, gate_exps, &xb, eidx, n_experts, ff);
                    matvec_expert(&mut upv, up_exps, &xb, eidx, n_experts, ff);
                    for i in 0..ff { gate[i] = silu(gate[i]) * upv[i]; }
                    let mut down = vec![0.0f32; n_embd];
                    matvec_expert_down(&mut down, down_exps, &gate, eidx, n_experts, ff, n_embd);
                    for i in 0..n_embd { moe_out[i] += down[i] * wt; }
                }
                if let Some(pn) = &layer.post_ffn_norm {
                    let mut tmp = moe_out.clone();
                    rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one);
                    add_inplace(&mut x, &tmp);
                } else {
                    add_inplace(&mut x, &moe_out);
                }
            }
        }
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);

        rms_norm(&mut x, self.output_norm.as_f32().as_ref(), c.norm_eps, add_one);
        let mut logits = vec![0.0f32; c.n_vocab];
        matvec(&mut logits, &self.output, &x);
        if let Some(cap) = c.final_softcap { for v in logits.iter_mut() { *v = cap * (*v / cap).tanh(); } }
        logits
    }
}

fn matvec_expert(out: &mut [f32], w: &Tensor, x: &[f32], expert: usize, n_experts: usize, ff: usize) {
    let n_in = w.dim0();
    let n_out_dim = w.dim1();
    if n_out_dim == n_experts * ff {
        match &w.data {
            TensorData::F32(data) => {
                for o in 0..ff {
                    let row = expert * ff + o;
                    let base = row * n_in;
                    let mut acc = 0.0f32;
                    let sl = &data[base..base+n_in];
                    for i in 0..n_in { acc += sl[i] * x[i]; }
                    out[o] = acc;
                }
            }
            TensorData::Raw { ggml_type, bytes } => {
                let data = dequant_bytes_to_f32(bytes, *ggml_type, w.elements()).unwrap_or_else(|_| vec![0.0; w.elements()]);
                for o in 0..ff {
                    let row = expert * ff + o;
                    let base = row * n_in;
                    let mut acc = 0.0f32;
                    let sl = &data[base..base+n_in];
                    for i in 0..n_in { acc += sl[i] * x[i]; }
                    out[o] = acc;
                }
            }
        }
    } else {
        let mut tmp = vec![0.0f32; n_out_dim];
        matvec(&mut tmp, w, x);
        let start = expert * ff;
        let end = (start + ff).min(tmp.len());
        for (i,v) in tmp[start..end].iter().enumerate() { if i < out.len() { out[i] = *v; } }
    }
}

fn matvec_expert_down(out: &mut [f32], w: &Tensor, x: &[f32], expert: usize, n_experts: usize, ff: usize, n_embd: usize) {
    let n_in = w.dim0();
    let n_out_dim = w.dim1();
    if n_in == ff && n_out_dim == n_experts * n_embd {
        match &w.data {
            TensorData::F32(data) => {
                for o in 0..n_embd {
                    let row = expert * n_embd + o;
                    let base = row * n_in;
                    let mut acc = 0.0f32;
                    let sl = &data[base..base+n_in];
                    for i in 0..n_in { acc += sl[i] * x[i]; }
                    out[o] = acc;
                }
            }
            TensorData::Raw { ggml_type, bytes } => {
                let data = dequant_bytes_to_f32(bytes, *ggml_type, w.elements()).unwrap_or_else(|_| vec![0.0; w.elements()]);
                for o in 0..n_embd {
                    let row = expert * n_embd + o;
                    let base = row * n_in;
                    let mut acc = 0.0f32;
                    let sl = &data[base..base+n_in];
                    for i in 0..n_in { acc += sl[i] * x[i]; }
                    out[o] = acc;
                }
            }
        }
    } else {
        let mut tmp = vec![0.0f32; n_out_dim];
        matvec(&mut tmp, w, x);
        let start = expert * n_embd;
        let end = (start + n_embd).min(tmp.len());
        for (i,v) in tmp[start..end].iter().enumerate() { if i < out.len() { out[i] = *v; } }
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct BatchResult {
    pub seq_id: u64,
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
}

pub struct GenerateResult {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub prefill_ms: u128,
    pub decode_ms: u128,
    pub ttft_ms: u128,
}

pub struct InferenceSession {
    model: std::sync::Arc<LlamaModel>,
    params: GenParams,
    cache: KvCache,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
    text: String,
    pos: usize,
    done: bool,
    prefill_done: bool,
    logits: Vec<f32>,
}

impl InferenceSession {
    pub fn new(model: std::sync::Arc<LlamaModel>, prompt: &str, params: GenParams) -> Result<Self> {
        let mut prompt_tokens = model.tokenizer.encode(prompt);
        if prompt_tokens.is_empty() { prompt_tokens.push(model.tokenizer.bos); }
        if prompt_tokens.first().copied() != Some(model.tokenizer.bos) && model.tokenizer.bos != u32::MAX {
            prompt_tokens.insert(0, model.tokenizer.bos);
        }
        let cache = model.new_cache();
        Ok(Self { model, params, cache, prompt_tokens, generated: Vec::new(), text: String::new(), pos: 0, done: false, prefill_done: false, logits: Vec::new() })
    }
    pub fn is_done(&self) -> bool { self.done }
    pub fn prompt_tokens(&self) -> usize { self.prompt_tokens.len() }
    pub fn output_tokens(&self) -> usize { self.generated.len() }
    pub fn text(&self) -> &str { &self.text }
    pub fn step(&mut self) -> Result<Option<String>> {
        if self.done { return Ok(None); }
        if self.generated.len() >= self.params.max_tokens { self.done = true; return Ok(None); }
        if !self.prefill_done {
            let max_pos = self.model.cfg.n_ctx.saturating_sub(1);
            let prompt_n = self.prompt_tokens.len().min(max_pos);
            let chunk = std::env::var("AORYU_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v>0).unwrap_or(256);
            let mut i = 0usize;
            while i < prompt_n {
                let end = (i + chunk).min(prompt_n);
                self.logits = self.model.forward_batch(&self.prompt_tokens[i..end], i, &mut self.cache);
                i = end;
            }
            self.pos = prompt_n;
            self.prefill_done = true;
        }
        let mut history = self.prompt_tokens.clone();
        history.extend_from_slice(&self.generated);
        let next = sample_token(&self.logits, &self.params, &history);
        if next == self.model.tokenizer.eos || self.params.stop_token_ids.contains(&next) { self.done = true; return Ok(None); }
        let piece = self.model.tokenizer.decode(&[next]);
        self.generated.push(next);
        self.text.push_str(&piece);
        for s in &self.params.stop { if !s.is_empty() && self.text.ends_with(s) { self.done = true; return Ok(Some(piece)); } }
        let max_pos = self.model.cfg.n_ctx.saturating_sub(1);
        if self.pos >= max_pos { self.done = true; return Ok(Some(piece)); }
        self.logits = self.model.forward(next, self.pos, &mut self.cache);
        self.pos += 1;
        Ok(Some(piece))
    }
}

fn sample_token(logits: &[f32], params: &GenParams, recent: &[u32]) -> u32 {
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best = (0u32, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            let mut score = v;
            if params.repeat_penalty > 1.0 && recent.contains(&(i as u32)) {
                score = if score > 0.0 { score / params.repeat_penalty } else { score * params.repeat_penalty };
            }
            if score > best.1 { best = (i as u32, score); }
        }
        return best.0;
    }
    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, mut v)| {
            if params.repeat_penalty > 1.0 && recent.contains(&(i as u32)) {
                v = if v > 0.0 { v / params.repeat_penalty } else { v * params.repeat_penalty };
            }
            (i as u32, v / params.temperature.max(1e-6))
        })
        .collect();
    if params.top_k > 0 && params.top_k < probs.len() {
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        probs.truncate(params.top_k);
    }
    let max = probs.iter().map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (_, v) in probs.iter_mut() { *v = (*v - max).exp(); sum += *v; }
    if sum <= 0.0 { return 0; }
    for (_, v) in probs.iter_mut() { *v /= sum; }
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = probs.len();
        for (i, (_, p)) in probs.iter().enumerate() { cum += *p; if cum >= params.top_p { keep = i + 1; break; } }
        probs.truncate(keep);
        let s: f32 = probs.iter().map(|(_, p)| *p).sum();
        if s > 0.0 { for (_, p) in probs.iter_mut() { *p /= s; } }
    }
    if params.min_p > 0.0 {
        if let Some(max_p) = probs.first().map(|(_, p)| *p) {
            let threshold = max_p * params.min_p;
            probs.retain(|(_, p)| *p >= threshold);
            let s: f32 = probs.iter().map(|(_, p)| *p).sum();
            if s > 0.0 { for (_, p) in probs.iter_mut() { *p /= s; } }
        }
    }
    if probs.is_empty() { return 0; }
    let mut rng = params.seed ^ ((recent.len() as u64).wrapping_mul(6364136223846793005));
    if rng == 0 { rng = 42; }
    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
    let r = (((rng >> 33) as u32) as f32) / ((1u64 << 31) as f32);
    let mut cum = 0.0f32;
    for (id, p) in &probs { cum += *p; if r <= cum { return *id; } }
    probs.last().map(|(id, _)| *id).unwrap_or(0)
}

pub fn generate(model: &LlamaModel, prompt: &str, params: &GenParams) -> Result<GenerateResult> {
    generate_stream(model, prompt, params, &mut |_piece, _id| true)
}

pub fn generate_stream<F>(model: &LlamaModel, prompt: &str, params: &GenParams, on_token: &mut F) -> Result<GenerateResult>
where
    F: FnMut(&str, u32) -> bool,
{
    let t_start = std::time::Instant::now();
    let mut prompt_ids = model.tokenizer.encode(prompt);
    if prompt_ids.is_empty() { prompt_ids.push(model.tokenizer.bos); }
    if prompt_ids.first().copied() != Some(model.tokenizer.bos) && model.tokenizer.bos != u32::MAX {
        prompt_ids.insert(0, model.tokenizer.bos);
    }
    let prompt_tokens = prompt_ids.len();
    let mut cache = model.new_cache();
    let mut logits = Vec::new();
    let max_pos = model.cfg.n_ctx.saturating_sub(1);
    let t_prefill0 = std::time::Instant::now();
    let prompt_n = prompt_ids.len().min(max_pos);
    let chunk = std::env::var("AORYU_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v>0).unwrap_or(256);
    let mut i = 0usize;
    while i < prompt_n {
        let end = (i + chunk).min(prompt_n);
        logits = model.forward_batch(&prompt_ids[i..end], i, &mut cache);
        i = end;
    }
    let prefill_ms = t_prefill0.elapsed().as_millis();
    let mut out_ids: Vec<u32> = Vec::new();
    let mut pos = prompt_ids.len();
    let eos = model.tokenizer.eos;
    let mut full_text = String::new();
    let mut ttft_ms: u128 = 0;
    let t_decode0 = std::time::Instant::now();
    for _ in 0..params.max_tokens {
        let mut history = prompt_ids.clone();
        history.extend_from_slice(&out_ids);
        let next = sample_token(&logits, params, &history);
        if out_ids.is_empty() { ttft_ms = t_start.elapsed().as_millis(); }
        if next == eos { break; }
        if params.stop_token_ids.contains(&next) { break; }
        out_ids.push(next);
        let piece = model.tokenizer.decode(&[next]);
        full_text.push_str(&piece);
        if !on_token(&piece, next) { break; }
        let mut stop_hit = false;
        for s in &params.stop { if !s.is_empty() && full_text.ends_with(s) { stop_hit = true; break; } }
        if stop_hit { break; }
        if pos >= max_pos { break; }
        logits = model.forward(next, pos, &mut cache);
        pos += 1;
    }
    let decode_ms = t_decode0.elapsed().as_millis();
    if ttft_ms == 0 { ttft_ms = t_start.elapsed().as_millis(); }
    Ok(GenerateResult { text: full_text, tokens: out_ids, prompt_tokens, prefill_ms, decode_ms, ttft_ms })
}

pub fn format_chatml(messages: &[ChatMessage], default_system: Option<&str>) -> String {
    let mut out = String::new();
    let mut has_system = false;
    for m in messages { if m.role == "system" { has_system = true; break; } }
    if !has_system {
        if let Some(sys) = default_system {
            out.push_str("<|im_start|>system\n");
            out.push_str(sys);
            out.push_str("<|im_end|>\n");
        }
    }
    for m in messages {
        let role = match m.role.as_str() { "system" | "user" | "assistant" => m.role.as_str(), "tool" => "user", _ => "user" };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

pub fn format_mistral_inst(messages: &[ChatMessage], default_system: Option<&str>) -> String {
    let mut out = String::new();
    let mut system = default_system.unwrap_or("").to_string();
    let mut first_user = true;
    for m in messages {
        match m.role.as_str() {
            "system" => { if !m.content.is_empty() { system = m.content.clone(); } }
            "user" => {
                out.push_str("[INST] ");
                if first_user && !system.is_empty() { out.push_str(&system); out.push_str("\n\n"); first_user = false; }
                out.push_str(&m.content);
                out.push_str(" [/INST]");
            }
            "assistant" => { out.push_str(&m.content); out.push_str("</s>"); }
            _ => { out.push_str("[INST] "); out.push_str(&m.content); out.push_str(" [/INST]"); }
        }
    }
    out
}

pub fn format_chat(messages: &[ChatMessage], chat_template: Option<&str>, default_system: Option<&str>) -> String {
    let t = chat_template.unwrap_or("");
    if t.contains("[INST]") || t.contains("<<SYS>>") { return format_mistral_inst(messages, default_system); }
    format_chatml(messages, default_system)
}

impl LlamaModel {
    pub fn arch(&self) -> &str { &self.cfg.arch }
    pub fn n_ctx(&self) -> usize { self.cfg.n_ctx }
    pub fn n_vocab(&self) -> usize { self.cfg.n_vocab }
    pub fn n_layer(&self) -> usize { self.cfg.n_layer }
    pub fn n_embd(&self) -> usize { self.cfg.n_embd }
    pub fn n_head(&self) -> usize { self.cfg.n_head }
    pub fn n_head_kv(&self) -> usize { self.cfg.n_head_kv }
    pub fn n_ff(&self) -> usize { self.cfg.n_ff }
    pub fn bos_token(&self) -> u32 { self.tokenizer.bos }
    pub fn eos_token(&self) -> u32 { self.tokenizer.eos }
    pub fn chat_template(&self) -> Option<&str> { self.tokenizer.chat_template() }

    fn load_hf(path: &str, n_ctx: usize) -> Result<Self> {
        let p = std::path::Path::new(path);
        let dir = if p.is_dir() { p.to_path_buf() } else { p.parent().unwrap_or_else(|| std::path::Path::new(".")).to_path_buf() };
        let cfg_hf = load_hf_config(&dir)?;
        let n_ctx = n_ctx.min(cfg_hf.n_ctx);
        let cfg = ModelConfig {
            arch: cfg_hf.arch.clone(),
            n_vocab: cfg_hf.n_vocab,
            n_ctx,
            n_embd: cfg_hf.n_embd,
            n_head: cfg_hf.n_head,
            n_head_kv: cfg_hf.n_head_kv,
            n_layer: cfg_hf.n_layer,
            n_ff: cfg_hf.n_ff,
            head_dim: cfg_hf.head_dim,
            rope_base: cfg_hf.rope_base,
            rope_scale: cfg_hf.rope_scale,
            norm_eps: cfg_hf.norm_eps,
            rope_neox: cfg_hf.rope_neox,
            embd_scale: if cfg_hf.arch.starts_with("gemma") { (cfg_hf.n_embd as f32).sqrt() } else { 1.0 },
            attn_softcap: None,
            final_softcap: None,
            use_gelu_tanh: cfg_hf.arch.starts_with("gemma"),
            n_experts: 0,
            n_experts_used: 0,
            rope_base_swa: cfg_hf.rope_base,
            head_dim_swa: cfg_hf.head_dim,
            sliding_window: 0,
            n_embd_per_layer: 0,
            attention_scale: 1.0 / (cfg_hf.head_dim as f32).sqrt(),
            ssm_state_size: 0,
            ssm_conv_kernel: 0,
            rope_dimension_count: 0,
        };
        let tokenizer = load_tokenizer_json(&dir, cfg_hf.bos, cfg_hf.eos, cfg_hf.chat_template.clone()).unwrap_or_else(|_| Tokenizer { tokens: vec![], scores: vec![], token_types: vec![], merges: vec![], bos: cfg_hf.bos, eos: cfg_hf.eos, vocab: HashMap::new(), chat_template: cfg_hf.chat_template.clone() });
        let files = safetensors_files(&dir)?;
        let mut sts = Vec::new();
        for f in &files { sts.push(aoryu_gguf::SafetensorsFile::open(f)?); }
        let find = |name: &str| -> Result<Tensor> {
            for st in &sts { if st.get(name).is_some() { return st_tensor_to_runtime(st, name); } }
            Err(AoryuError::Model(format!("tensor not found: {name}")))
        };
        let try_find = |name: &str| -> Option<Tensor> { find(name).ok() };
        let tok_embd = find("model.embed_tokens.weight")?;
        let output_norm = find("model.norm.weight")?;
        let output = try_find("lm_head.weight").unwrap_or_else(|| tok_embd.clone());
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let pre = format!("model.layers.{i}");
            layers.push(Layer {
                attn_norm: find(&format!("{pre}.input_layernorm.weight"))?,
                wq: Some(find(&format!("{pre}.self_attn.q_proj.weight"))?),
                wk: Some(find(&format!("{pre}.self_attn.k_proj.weight"))?),
                wv: Some(find(&format!("{pre}.self_attn.v_proj.weight"))?),
                wo: Some(find(&format!("{pre}.self_attn.o_proj.weight"))?),
                bq: try_find(&format!("{pre}.self_attn.q_proj.bias")),
                bk: try_find(&format!("{pre}.self_attn.k_proj.bias")),
                bv: try_find(&format!("{pre}.self_attn.v_proj.bias")),
                q_norm: try_find(&format!("{pre}.self_attn.q_norm.weight")),
                k_norm: try_find(&format!("{pre}.self_attn.k_norm.weight")),
                attn_qkv: None,
                attn_gate: None,
                ssm_a: None,
                ssm_alpha: None,
                ssm_beta: None,
                ssm_conv1d: None,
                ssm_dt_bias: None,
                ssm_norm: None,
                ssm_out: None,
                ffn_norm: find(&format!("{pre}.post_attention_layernorm.weight"))?,
                w_gate: Some(find(&format!("{pre}.mlp.gate_proj.weight"))?),
                w_up: Some(find(&format!("{pre}.mlp.up_proj.weight"))?),
                w_down: Some(find(&format!("{pre}.mlp.down_proj.weight"))?),
                ffn_gate_inp: None,
                ffn_gate_exps: None,
                ffn_up_exps: None,
                ffn_down_exps: None,
                post_attn_norm: try_find(&format!("{pre}.post_attention_layernorm.weight")),
                post_ffn_norm: try_find(&format!("{pre}.post_ffw_layernorm.weight")).or_else(|| try_find(&format!("{pre}.pre_feedforward_layernorm.weight"))),
                per_layer_inp_gate: None,
                per_layer_proj: None,
                per_layer_post_norm: None,
                layer_out_scale: None,
                rope_freqs: None,
                is_swa: false,
                kv_source: None,
            });
        }
        Ok(Self { cfg, tokenizer, tok_embd, output_norm, output, layers, per_layer_tok_embd: None, per_layer_model_proj: None, per_layer_proj_norm: None })
    }
}

// Back-compat stub for existing CLI info command
pub struct Session {
    pub config: RuntimeConfig,
    pub gguf: Option<aoryu_gguf::GgufFile>,
    pub geometry: Option<ModelGeometry>,
}
impl Session {
    pub fn new(config: RuntimeConfig) -> Self { Self { config, gguf: None, geometry: None } }
    pub fn load(&mut self) -> Result<()> {
        let gg = aoryu_gguf::GgufFile::open(&self.config.model_path)?;
        let arch = gg.arch().unwrap_or("unknown").to_string();
        let n_layers = gg.get(&format!("{arch}.block_count")).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let n_embd = gg.get(&format!("{arch}.embedding_length")).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let n_head = gg.get(&format!("{arch}.attention.head_count")).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let n_head_kv = gg.get(&format!("{arch}.attention.head_count_kv")).and_then(|v| v.as_u64()).unwrap_or(n_head as u64) as u32;
        let n_vocab = gg.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len() as u32).unwrap_or(0);
        self.geometry = Some(ModelGeometry { arch, n_layers, n_embd, n_head, n_head_kv, n_vocab, n_ctx: self.config.n_ctx });
        self.gguf = Some(gg);
        Ok(())
    }
    pub fn gguf(&self) -> Option<&aoryu_gguf::GgufFile> { self.gguf.as_ref() }
}

#[derive(Debug, Clone)]
struct HfConfig {
    arch: String,
    n_vocab: usize,
    n_ctx: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    n_layer: usize,
    n_ff: usize,
    head_dim: usize,
    rope_base: f32,
    rope_scale: f32,
    norm_eps: f32,
    rope_neox: bool,
    bos: u32,
    eos: u32,
    chat_template: Option<String>,
}

fn hf_u(v: &serde_json::Value, keys: &[&str], d: usize) -> usize {
    for k in keys { if let Some(x)=v.get(*k).and_then(|x| x.as_u64()) { return x as usize; } }
    d
}
fn hf_f(v: &serde_json::Value, keys: &[&str], d: f32) -> f32 {
    for k in keys { if let Some(x)=v.get(*k).and_then(|x| x.as_f64()) { return x as f32; } }
    d
}

fn load_hf_config(dir: &std::path::Path) -> Result<HfConfig> {
    let cfg_path = dir.join("config.json");
    let txt = std::fs::read_to_string(&cfg_path).map_err(AoryuError::Io)?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| AoryuError::Model(format!("config.json: {e}")))?;
    let arch = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("llama").to_string();
    let n_embd = hf_u(&v, &["hidden_size","n_embd"], 0);
    let n_head = hf_u(&v, &["num_attention_heads","n_head"], 0);
    let n_head_kv = hf_u(&v, &["num_key_value_heads","n_head_kv"], n_head);
    let n_layer = hf_u(&v, &["num_hidden_layers","n_layer","num_layers"], 0);
    let n_ctx = hf_u(&v, &["max_position_embeddings","n_ctx"], 2048);
    let n_vocab = hf_u(&v, &["vocab_size"], 0);
    let n_ff = hf_u(&v, &["intermediate_size","n_inner"], n_embd*4);
    let head_dim = hf_u(&v, &["head_dim"], if n_head>0 { n_embd/n_head } else { 0 });
    let rope_base = hf_f(&v, &["rope_theta"], 10000.0);
    let rope_scale = v.get("rope_scaling").and_then(|rs| rs.get("factor")).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
    let norm_eps = hf_f(&v, &["rms_norm_eps","layer_norm_epsilon"], 1e-5);
    let bos = hf_u(&v, &["bos_token_id"], 1) as u32;
    let eos_val = v.get("eos_token_id");
    let eos = eos_val.and_then(|x| x.as_u64()).or_else(|| eos_val.and_then(|x| x.as_array()).and_then(|a| a.first()).and_then(|x| x.as_u64())).unwrap_or(2) as u32;
    let chat_template = v.get("chat_template").and_then(|x| x.as_str()).map(|s| s.to_string());
    let rope_neox = match arch.as_str() { "llama" | "mistral" | "qwen2" | "qwen3" => true, _ => true };
    let rope_scale = if rope_scale > 0.0 { rope_scale } else { 1.0 };
    Ok(HfConfig { arch, n_vocab, n_ctx, n_embd, n_head, n_head_kv, n_layer, n_ff, head_dim, rope_base, rope_scale, norm_eps, rope_neox, bos, eos, chat_template })
}

fn load_tokenizer_json(dir: &std::path::Path, bos: u32, eos: u32, chat_template: Option<String>) -> Result<Tokenizer> {
    let p = dir.join("tokenizer.json");
    let txt = std::fs::read_to_string(&p).map_err(|e| AoryuError::Model(format!("tokenizer.json: {e}")))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| AoryuError::Model(format!("tokenizer.json parse: {e}")))?;
    let model = v.get("model").ok_or_else(|| AoryuError::Model("tokenizer.json missing model".into()))?;
    let vocab_obj = model.get("vocab").and_then(|x| x.as_object()).ok_or_else(|| AoryuError::Model("tokenizer.json missing model.vocab".into()))?;
    let mut max_id = 0u32;
    for (_k,idv) in vocab_obj { if let Some(id)=idv.as_u64() { max_id = max_id.max(id as u32); } }
    let mut tokens = vec![String::new(); (max_id as usize)+1];
    let mut vocab = HashMap::with_capacity(vocab_obj.len());
    for (k,idv) in vocab_obj {
        if let Some(id)=idv.as_u64() { let id=id as u32; if (id as usize) < tokens.len() { tokens[id as usize] = k.clone(); } vocab.insert(k.clone(), id); }
    }
    if let Some(arr)=v.get("added_tokens").and_then(|x| x.as_array()) {
        for it in arr {
            let content = it.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let id = it.get("id").and_then(|x| x.as_u64());
            if let Some(id)=id { let id=id as u32; if (id as usize) >= tokens.len() { tokens.resize(id as usize + 1, String::new()); } tokens[id as usize]=content.to_string(); vocab.insert(content.to_string(), id); }
        }
    }
    let merges = model.get("merges").and_then(|x| x.as_array()).map(|arr| {
        arr.iter().filter_map(|x| {
            if let Some(s)=x.as_str() { let mut it=s.splitn(2,' '); Some((it.next()?.to_string(), it.next()?.to_string())) }
            else if let Some(a)=x.as_array() { Some((a.get(0)?.as_str()?.to_string(), a.get(1)?.as_str()?.to_string())) }
            else { None }
        }).collect::<Vec<_>>()
    }).unwrap_or_default();
    let scores = vec![0.0f32; tokens.len()];
    let token_types = vec![1i32; tokens.len()];
    Ok(Tokenizer { tokens, scores, token_types, merges, bos, eos, vocab, chat_template })
}

fn safetensors_files(dir: &std::path::Path) -> Result<Vec<std::path::PathBuf>> {
    let single = dir.join("model.safetensors");
    if single.exists() { return Ok(vec![single]); }
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let txt = std::fs::read_to_string(&index).map_err(AoryuError::Io)?;
        let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| AoryuError::Model(format!("safetensors index: {e}")))?;
        let mut files = std::collections::BTreeSet::new();
        if let Some(map)=v.get("weight_map").and_then(|x| x.as_object()) {
            for (_k,fv) in map { if let Some(f)=fv.as_str() { files.insert(dir.join(f)); } }
        }
        return Ok(files.into_iter().collect());
    }
    let mut out = Vec::new();
    if let Ok(rd)=std::fs::read_dir(dir) {
        for e in rd.flatten() { let p=e.path(); if p.extension().and_then(|s| s.to_str())==Some("safetensors") { out.push(p); } }
    }
    out.sort();
    if out.is_empty() { return Err(AoryuError::Model("no .safetensors files found".into())); }
    Ok(out)
}

fn st_to_f32(info: &aoryu_gguf::safetensors::StTensorInfo, bytes: &[u8]) -> Result<Vec<f32>> {
    let n: usize = info.shape.iter().product();
    let mut out = vec![0f32; n];
    match info.dtype.as_str() {
        "F32" => { for i in 0..n { out[i] = f32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()); } }
        "F16" => { for i in 0..n { out[i] = aoryu_gguf::read_f16(&bytes[i*2..i*2+2]); } }
        "BF16" => { for i in 0..n { let bits=u16::from_le_bytes([bytes[i*2],bytes[i*2+1]]) as u32; out[i]=f32::from_bits(bits<<16); } }
        _ => return Err(AoryuError::Unsupported(format!("safetensors dtype {}", info.dtype))),
    }
    Ok(out)
}

fn st_tensor_to_runtime(st: &aoryu_gguf::SafetensorsFile, name: &str) -> Result<Tensor> {
    let info = st.get(name).ok_or_else(|| AoryuError::Model(format!("tensor not found: {name}")))?;
    let bytes = st.tensor_bytes(name)?;
    let data = st_to_f32(info, bytes)?;
    let mut shape = info.shape.clone();
    if shape.is_empty() { shape = vec![data.len()]; }
    if shape.len() == 2 {
        let out_dim = shape[0];
        let in_dim = shape[1];
        return Ok(Tensor { shape: vec![in_dim, out_dim], data: TensorData::F32(data), cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() });
    }
    Ok(Tensor { shape, data: TensorData::F32(data), cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_q8_0_row_block() {
        // One Q8_0 block: f16 scale=1.0 (0x3C00) + 32 int8 values = 2.
        let mut bytes = vec![0x00u8, 0x3C];
        for _ in 0..32 { bytes.push(2u8); }
        let w = Tensor {
            shape: vec![32, 1],
            data: TensorData::Raw { ggml_type: GgmlType::Q8_0, bytes: RawBytes::Owned(bytes) },
            cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new(),
        };
        let x = vec![1.0f32; 32];
        let mut out = [0.0f32; 1];
        matvec(&mut out, &w, &x);
        assert!((out[0] - 64.0).abs() < 1e-4);
    }

    #[test]
    fn matvec_f32_matches_reference() {
        // W is [n_out=2, n_in=3] stored row-major; shape GGUF order [3,2].
        let w = Tensor {
            shape: vec![3, 2],
            data: TensorData::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new(),
        };
        let x = [1.0f32, 1.0, 1.0];
        let mut out = [0.0f32; 2];
        matvec(&mut out, &w, &x);
        assert!((out[0] - 6.0).abs() < 1e-5);
        assert!((out[1] - 15.0).abs() < 1e-5);
    }

    #[test]
    fn matvec_q5_0_row_block() {
        // Bloco Q5_0: d=1.0 (f16 0x3C00), qh=0, qs=0x88 x16 -> cada valor = 1.0*(8-16) = -8.
        let mut bytes = vec![0x00u8, 0x3C];
        bytes.extend([0u8; 4]);
        bytes.extend([0x88u8; 16]);
        let w = Tensor { shape: vec![32, 1], data: TensorData::Raw { ggml_type: GgmlType::Q5_0, bytes: RawBytes::Owned(bytes) }, cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() };
        let x = vec![1.0f32; 32];
        let mut out = [0.0f32; 1];
        matvec(&mut out, &w, &x);
        assert!((out[0] + 256.0).abs() < 1e-4, "got {}", out[0]);
    }

    #[test]
    fn matvec_q4_1_row_block() {
        // Bloco Q4_1: d=1.0, m=10.0 (f16 0x4900), qs[0]=0x21, demais 0x00.
        // out[0]=11, out[16]=12, resto=10 -> soma com x=1: 323.
        let mut bytes = vec![0x00u8, 0x3C, 0x00, 0x49, 0x21];
        bytes.extend([0u8; 15]);
        let w = Tensor { shape: vec![32, 1], data: TensorData::Raw { ggml_type: GgmlType::Q4_1, bytes: RawBytes::Owned(bytes) }, cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() };
        let x = vec![1.0f32; 32];
        let mut out = [0.0f32; 1];
        matvec(&mut out, &w, &x);
        assert!((out[0] - 323.0).abs() < 1e-4, "got {}", out[0]);
    }


    #[test]
    fn matvec_quant_gpu_matches_cpu() {
        CUDA_BACKEND.get_or_init(|| aoryu_cuda::dyn_cuda::DynCuda::new().ok().map(std::sync::Arc::new));
        match CUDA_BACKEND.get() { Some(Some(_)) => {}, _ => return }
        assert!(aoryu_cuda::dyn_cuda::quant_available(), "aoryu_cuda.dll nao encontrada para o teste quant");
        // Um tensor [be, 2] por tipo suportado: 2 blocos de bytes padrao deterministico.
        let cases: &[(GgmlType, usize, usize)] = &[
            (GgmlType::Q4_K, 256, 144),
            (GgmlType::Q5_K, 256, 176),
            (GgmlType::Q6_K, 256, 210),
            (GgmlType::Q8_0, 32, 34),
            (GgmlType::Q4_0, 32, 18),
            (GgmlType::Q5_0, 32, 22),
        ];
        for (ty, be, bb) in cases {
            let mut bytes: Vec<u8> = (0..(*bb * 2)).map(|i| ((i * 37 + 11) % 251) as u8).collect();
            // d=f16 1.0 nos dois blocos para nao gerar escalas absurdas a partir do padrao
            bytes[0] = 0x00; bytes[1] = 0x3C;
            bytes[*bb] = 0x00; bytes[*bb + 1] = 0x3C;
            if *ty == GgmlType::Q6_K {
                bytes[208] = 0x00; bytes[209] = 0x3C;
                bytes[*bb + 208] = 0x00; bytes[*bb + 209] = 0x3C;
            }
            let x: Vec<f32> = (0..*be).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
            let dense = dequant_bytes_to_f32(&bytes, *ty, be * 2).unwrap();
            let expected: Vec<f32> = (0..2).map(|o| (0..*be).map(|i| dense[o * be + i] * x[i]).sum()).collect();
            let w = Tensor { shape: vec![*be, 2], data: TensorData::Raw { ggml_type: *ty, bytes: RawBytes::Owned(bytes) }, cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() };
            CUDA_GPU_LAYERS.store(1, std::sync::atomic::Ordering::Relaxed);
            CUDA_CURRENT_LAYER.store(0, std::sync::atomic::Ordering::Relaxed);
            let mut out = [0.0f32; 2];
            matvec(&mut out, &w, &x);
            CUDA_GPU_LAYERS.store(0, std::sync::atomic::Ordering::Relaxed);
            CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
            for o in 0..2 {
                assert!((out[o] - expected[o]).abs() <= 1e-3 + expected[o].abs() * 1e-4, "{ty:?} o={o} got {} expected {}", out[o], expected[o]);
            }
        }
    }
}
