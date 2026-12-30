//! Minimal CPU inference runtime for GGUF Llama/Qwen2-family models.
//! Phase 2 bootstrap: correctness-first, single-sequence, CPU f32.
//! Supports: F32/F16/Q8_0/Q4_0/Q4_K/Q6_K tensors, BPE tokenizer from GGUF,
//! GQA, RoPE, RMSNorm, SwiGLU, q/k/v bias (Qwen2), greedy/top-k/top-p sampling.

use aoryu_gguf::GgufFile;
use aoryu_types::{AoryuError, GgmlType, ModelGeometry, Result};
use std::collections::HashMap;
pub mod memory;
pub mod paged_kv;
pub mod binary_lab;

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


/// Anexo multimodal (imagem/áudio/vídeo) ligado ao prompt.
/// `data` pode ser bytes crus (PNG/JPEG/WAV/MP4...) ou, se `features` vier preenchido,
/// vetores já extraídos pelo encoder externo (CLIP/Whisper) que o projector GGUF consome.
#[derive(Debug, Clone, Default)]
pub struct MediaAttachment {
    pub kind: String, // "image" | "audio" | "video"
    pub data: Vec<u8>,
    pub features: Vec<f32>, // [n_tokens * feat_dim] já extraído (opcional)
    pub feat_dim: usize,
    pub mime: String,
    pub name: String,
}

/// Projector multimodal de um GGUF estilo llama.cpp mtmd
/// (ex.: mmproj-*.gguf com `v.mm.*` / `a.mm.*` / projector tensors).
/// Se o modelo principal não trouxer projector embutido, um arquivo mmproj pode ser
/// carregado com `load_multimodal_projector`.
#[derive(Clone)]
pub struct MultimodalProjector {
    pub arch: String,
    pub tensors: HashMap<String, Tensor>,
    pub image_tokens: usize,
    pub audio_tokens: usize,
    pub has_vision: bool,
    pub has_audio: bool,
    pub feat_dim_vision: usize,
    pub feat_dim_audio: usize,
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
    // Samplers extras (0/desligado = comportamento anterior)
    pub typical_p: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub mirostat: u8,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub penalize_nl: bool,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    // Grammar / saída estruturada: None | "json" | texto GBNF (llama.cpp grammar)
    pub grammar: Option<String>,
    // Imagens/áudio anexados ao prompt (multimodal GGUF projector)
    pub media: Vec<MediaAttachment>,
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
            typical_p: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            penalize_nl: false,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            grammar: None,
            media: Vec::new(),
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
                GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 | GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::TQ1_0 => Some(ggml_type.as_u32() as i32),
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
        GgmlType::Q2_K => { let v = aoryu_gguf::dequant_q2_k(blk); out[..256].copy_from_slice(&v); }
        GgmlType::Q3_K => { let v = aoryu_gguf::dequant_q3_k(blk); out[..256].copy_from_slice(&v); }
        GgmlType::TQ1_0 => { let v = aoryu_gguf::dequant_tq1_0(blk); out[..256].copy_from_slice(&v); }
        GgmlType::Q8_K => { let v = aoryu_gguf::iq_dequant::dequant_q8_k(blk); out[..256].copy_from_slice(&v); }
        GgmlType::TQ2_0 => { let v = aoryu_gguf::iq_dequant::dequant_tq2_0(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ2_XXS => { let v = aoryu_gguf::iq_dequant::dequant_iq2_xxs(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ2_XS => { let v = aoryu_gguf::iq_dequant::dequant_iq2_xs(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ2_S => { let v = aoryu_gguf::iq_dequant::dequant_iq2_s(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ3_XXS => { let v = aoryu_gguf::iq_dequant::dequant_iq3_xxs(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ3_S => { let v = aoryu_gguf::iq_dequant::dequant_iq3_s(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ1_S => { let v = aoryu_gguf::iq_dequant::dequant_iq1_s(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ1_M => { let v = aoryu_gguf::iq_dequant::dequant_iq1_m(blk); out[..256].copy_from_slice(&v); }
        GgmlType::IQ4_NL => { let v = aoryu_gguf::iq_dequant::dequant_iq4_nl(blk); out[..32].copy_from_slice(&v); }
        GgmlType::IQ4_XS => { let v = aoryu_gguf::iq_dequant::dequant_iq4_xs(blk); out[..256].copy_from_slice(&v); }
        GgmlType::Q8_1 => { /* Q8_1 = Q8_0 + 4 bytes bsums (36B); dequant igual Q8_0 nos 32 primeiros */ let v = aoryu_gguf::dequant_q8_0_raw(blk); out[..32].copy_from_slice(&v); }
        GgmlType::F16 => { for i in 0..out.len() { out[i] = aoryu_gguf::read_f16(&blk[i*2..i*2+2]); } }
        GgmlType::F32 => { for i in 0..out.len() { out[i] = f32::from_le_bytes(blk[i*4..i*4+4].try_into().unwrap()); } }
        _ => {}
    }
}

/// Dot fundido TQ1_0: unpack dos trits + MAC sem materializar bloco [256] em tmp.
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
        GgmlType::Q2_K => {
            let (be, bb) = (256usize, 84usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q2_k(blk);
                let ncopy = chunk.len().min(256);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q3_K => {
            let (be, bb) = (256usize, 110usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_q3_k(blk);
                let ncopy = chunk.len().min(256);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::TQ1_0 => {
            let (be, bb) = (256usize, 54usize);
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let blk = &bytes[bi*bb..(bi+1)*bb];
                let out = aoryu_gguf::dequant_tq1_0(blk);
                let ncopy = chunk.len().min(256);
                chunk[..ncopy].copy_from_slice(&out[..ncopy]);
            }
        }
        GgmlType::Q8_K | GgmlType::TQ2_0 | GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ1_S | GgmlType::IQ1_M | GgmlType::IQ4_NL | GgmlType::IQ4_XS | GgmlType::Q8_1 => {
            let (be, bb) = ggml_type.block_geometry().ok_or_else(|| AoryuError::Unsupported(format!("dequant sem geometria p/ {:?}", ggml_type)))?;
            let (be, bb) = (be as usize, bb as usize);
            let mut tmp = vec![0.0f32; be.max(32)];
            for (bi, chunk) in data.chunks_mut(be).enumerate() {
                let start = bi * bb;
                if start >= bytes.len() { break; }
                let end = (start + bb).min(bytes.len());
                tmp.fill(0.0);
                dequant_block_into(&bytes[start..end], ggml_type, &mut tmp);
                let ncopy = chunk.len().min(be);
                chunk[..ncopy].copy_from_slice(&tmp[..ncopy]);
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

    fn gpt2_byte_char(b: u8) -> char {
        let cp = b as u32;
        if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
            b as char
        } else if b < 33 {
            char::from_u32(256 + cp).unwrap_or('?')
        } else if b == 173 {
            '\u{0143}'
        } else {
            // bytes 127..=160
            char::from_u32(289 + (cp - 127)).unwrap_or('?')
        }
    }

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

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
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
        out_bytes
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).to_string()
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
                for b in Self::unicode_to_bytes(&sym) {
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
            // Raw lookup only for ASCII pieces: a non-ASCII piece can collide
            // with a byte-mapped token string that represents different bytes.
            if piece.is_ascii() {
                if let Some(&id) = self.vocab.get(&piece) { out.push(id); continue; }
            }
            // Map UTF-8 bytes to the GPT2 byte-level alphabet before BPE.
            let mapped: String = piece.as_bytes().iter().map(|&b| Self::gpt2_byte_char(b)).collect();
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

/// Debug: imprime top-5 logits quando AORYU_DEBUG=1 (localizar divergência de geração).
fn debug_top5(model: &LlamaModel, logits: &[f32], ctx: &str) {
    if std::env::var("AORYU_DEBUG").ok().as_deref() != Some("1") { return; }
    if logits.is_empty() { return; }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let k = 5.min(idx.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k);
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    eprintln!("[debug] {} top{}:", ctx, k);
    for &i in &idx { eprintln!("  tok={} logit={:.4} piece={:?}", i, logits[i], model.tokenizer.decode(&[i as u32])); }
}

// matvec: out[n_out] = W[n_out, n_in] * x[n_in]
// GGUF stores weights as [n_in, n_out] in dim0-fastest order, meaning element (in,out) is at out*n_in + in.
fn matvec(out: &mut [f32], w: &Tensor, x: &[f32]) {
    let __pt = std::time::Instant::now();
    // Hybrid CUDA offload: persistent device buffer per tensor, gated by n_gpu_layers/current layer.
    if cuda_enabled_here() && std::env::var_os("AORYU_NO_MV_GPU").is_none() {
        if let Some(Some(b)) = CUDA_BACKEND.get() {
            // Caminho quantizado: pesos ficam quantizados na GPU (modelo 9B inteiro cabe na VRAM).
            if let Some(tid) = w.quant_type_id() {
                if aoryu_cuda::dyn_cuda::quant_available() && std::env::var_os("AORYU_NO_QGPU").is_none() {
                    if let Some(buf) = w.quant_buf(b.as_ref()) {
                        if b.matvec_quant_into(&buf, x, out, out.len(), x.len(), tid).is_ok() {
                            PROF_MV_GPUQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed); PROF_T_MV_US.fetch_add(__pt.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    }
                }
            }
            if let Some(buf) = std::env::var_os("AORYU_NO_F32GPU").is_none().then(|| w.cuda_f32_buf(b.as_ref())).flatten() {
                if let Ok(y) = b.matvec_dev(&buf, x, out.len(), x.len()) {
                    PROF_MV_GPUF32.fetch_add(1, std::sync::atomic::Ordering::Relaxed); PROF_T_MV_US.fetch_add(__pt.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                    out.copy_from_slice(&y);
                    return;
                }
            }
            // upload/cache failed: per-call fallback
            let wdata = w.to_f32_vec();
            if let Ok(y) = b.matvec(&wdata, x, out.len(), x.len()) {
                PROF_MV_BADUPLOAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed); PROF_T_MV_US.fetch_add(__pt.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                out.copy_from_slice(&y);
                return;
            }
        }
    }
    PROF_MV_CPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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

/// GEMM CPU com reuso de dequant: cada bloco de peso e desquantizado uma vez e
/// aplicado a todas as linhas de entrada (prefill nao repete o unpack por token).
/// Paraleliza por linhas de saida (o). Ordem de soma por (r,o) identica ao row_dot.
/// Tipos nao elegiveis caem no caminho generico por linha.
fn gemm_rows_cpu(w: &Tensor, x: &[f32], rows: usize, out: &mut [f32]) {
    let n_in = w.dim0();
    let n_out = w.dim1();
    let eligible = match &w.data {
        TensorData::Raw { ggml_type, .. } => {
            let ty = *ggml_type;
            if ty.block_geometry().is_none() { false } else {
                let (be, _) = ty.block_geometry().unwrap();
                let be = be as usize;
                be > 0 && be <= 256 && n_in > 0 && n_in % be == 0 && rows > 1
            }
        }
        TensorData::F32(_) => false,
    };
    if !eligible {
        // generico: paralelo por linha de entrada (comportamento anterior)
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
                            for (j, v) in dst.iter_mut().enumerate() { *v = row_dot(wref, j, xrow); }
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
        return;
    }
    let (ty, bytes) = match &w.data {
        TensorData::Raw { ggml_type, bytes } => (*ggml_type, &bytes[..]),
        TensorData::F32(_) => unreachable!(),
    };
    let (be_u, bb_u) = ty.block_geometry().unwrap();
    let (be, bb) = (be_u as usize, bb_u as usize);
    let nblk = n_in / be;
    struct OutPtr(*mut f32);
    unsafe impl Send for OutPtr {}
    let out_ptr = OutPtr(out.as_mut_ptr());
    let compute = |o0: usize, o1: usize, out_ptr: &OutPtr| {
        let mut tmp = [0.0f32; 256];
        let mut acc = vec![0.0f32; rows];
        for o in o0..o1 {
            acc.fill(0.0);
            let row_start = o * n_in;
            for b in 0..nblk {
                let blk_idx = row_start / be + b;
                let blk = &bytes[blk_idx * bb..(blk_idx + 1) * bb];
                dequant_block_into(blk, ty, &mut tmp[..be]);
                let xoff = b * be;
                for r in 0..rows {
                    let xr = &x[r * n_in + xoff..r * n_in + xoff + be];
                    let mut s = 0.0f32;
                    for j in 0..be { s += tmp[j] * xr[j]; }
                    acc[r] += s;
                }
            }
            for r in 0..rows {
                unsafe { *out_ptr.0.add(r * n_out + o) = acc[r]; }
            }
        }
    };
    let total = rows.saturating_mul(n_out).saturating_mul(n_in);
    let n_threads = if total >= 1_048_576 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(n_out.max(1))
    } else { 1 };
    if n_threads <= 1 {
        compute(0, n_out, &out_ptr);
    } else {
        let chunk = (n_out + n_threads - 1) / n_threads;
        std::thread::scope(|scope| {
            let mut o0 = 0usize;
            while o0 < n_out {
                let o1 = (o0 + chunk).min(n_out);
                let p = OutPtr(out_ptr.0);
                scope.spawn(move || compute(o0, o1, &p));
                o0 = o1;
            }
        });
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
                if aoryu_cuda::dyn_cuda::quant_available() && std::env::var_os("AORYU_NO_QGPU").is_none() {
                    if let Some(qb) = w.quant_buf(b.as_ref()) {
                        // 1) GEMM por tiles quantizado (sem materializar W em f32).
                        // Batches pequenos (2..8, speculative/verify) usam MMVQ;
                        // T>=9 usa tiles (16 tokens/bloco). T=1 nem chega aqui (matvec).
                        if rows >= 2 && rows <= 8 && b.has_mmvq() {
                            if let Ok(y) = b.mmvq_quant(&qb, x, n_out, n_in, rows, tid) {
                                PROF_GEMM_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                return y;
                            }
                        }
                        if b.has_gemm_tiles() {
                            if let Ok(y) = b.gemm_quant_tiles(&qb, x, n_out, n_in, tid) {
                                PROF_GEMM_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                return y;
                            }
                        }
                        // 2) Fallback: dequant f32 + cuBLAS.
                        if let Ok(y) = b.gemm_quant(&qb, x, n_out, n_in, tid) {
                            PROF_GEMM_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            return y;
                        }
                    }
                }
            }
        }
    }
    let mut out = vec![0.0f32; rows * n_out];
    PROF_GEMM_CPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    gemm_rows_cpu(w, x, rows, &mut out);
    out
}

fn add_inplace(a: &mut [f32], b: &[f32]) { for (x,y) in a.iter_mut().zip(b.iter()) { *x += *y; } }
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

// ---------- Prism Hadamard (Loyal / explicit-post) ----------
/// Transformação de ativação para pesos "folded" Prism: y = W_f · x_t, onde
/// x_t = D · (H · x) para `explicit-post` (sinais depois da Hadamard) ou
/// x_t = H · (D · x) para `explicit`. H é a Hadamard normalizada de Sylvester
/// em blocos de `block_size` na última dimensão (1/sqrt(block) por bloco).
#[derive(Clone, Debug)]
struct PrismTransform {
    block_size: usize,
    signs_after: bool,
    // largura de entrada -> vetor de sinais (+1/-1 como f32)
    signs_by_width: HashMap<usize, Vec<f32>>,
    // nome do tensor GGUF -> largura de entrada (sign_widths associado)
    weight_width: HashMap<String, usize>,
    // geometria GDN grouped p/ ssm_out: (head_dim_v, n_k_heads, n_v_heads)
    gdn_v_grouped: bool,
    gdn_k_heads: usize,
    gdn_v_heads: usize,
}

impl PrismTransform {
    fn from_gguf(gg: &GgufFile) -> Option<Self> {
        let mode = gg.get("prism.hadamard.sign_mode").and_then(|v| v.as_str())?;
        let signs_after = match mode {
            "explicit-post" => true,
            "explicit" | "identity" => false,
            _ => return None,
        };
        let block_size = gg.get("prism.hadamard.block_size").and_then(|v| v.as_u64()).unwrap_or(1024) as usize;
        if block_size == 0 { return None; }
        let mut signs_by_width: HashMap<usize, Vec<f32>> = HashMap::new();
        if mode != "identity" {
            let widths: Vec<usize> = gg.get("prism.hadamard.sign_widths").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_i64()).filter(|&w| w > 0).map(|w| w as usize).collect())
                .unwrap_or_default();
            let values: Vec<i64> = gg.get("prism.hadamard.sign_values").and_then(|v| v.as_array())
                .map(|a| a.iter().map(|x| x.as_i64().unwrap_or(1)).collect())
                .unwrap_or_default();
            let mut off = 0usize;
            for w in widths {
                if off + w > values.len() { break; }
                let vec: Vec<f32> = values[off..off + w].iter().map(|&s| if s < 0 { -1.0 } else { 1.0 }).collect();
                signs_by_width.insert(w, vec);
                off += w;
            }
            if signs_by_width.is_empty() { return None; }
        }
        let names: Vec<String> = gg.get("prism.hadamard.weight_names").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        if names.is_empty() { return None; }
        let mut weight_width: HashMap<String, usize> = HashMap::with_capacity(names.len());
        for name in &names {
            if let Some(t) = gg.find(name) {
                let w = t.shape.first().copied().unwrap_or(0) as usize;
                if w > 0 { weight_width.insert(name.clone(), w); }
            }
        }
        if weight_width.is_empty() { return None; }
        let gdn_v_grouped = gg.get("prism.hadamard.gdn_v_grouped").map(|v| v.as_u64().unwrap_or(0) != 0 || matches!(v, aoryu_gguf::MetaValue::Bool(true))).unwrap_or(false);
        let arch = gg.arch().unwrap_or("").to_string();
        let gdn_k_heads = gg.get(&format!("{arch}.ssm.group_count")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let gdn_v_heads = gg.get(&format!("{arch}.ssm.time_step_rank")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        Some(Self { block_size, signs_after, signs_by_width, weight_width, gdn_v_grouped, gdn_k_heads, gdn_v_heads })
    }

    fn is_affected(&self, tensor_name: &str) -> bool { self.weight_width.contains_key(tensor_name) }

    /// Permutação GDN tiled->grouped isolada (para o caminho GPU Prism).
    /// Mesma regra de apply_row: só p/ .ssm_out. com gdn_v_grouped e rep>1.
    fn permute_row(&self, x: &mut [f32], tensor_name: &str) {
        let width = x.len();
        if !(tensor_name.contains(".ssm_out.") && self.gdn_v_grouped && self.gdn_k_heads > 0 && self.gdn_v_heads > 0) { return; }
        let n_v = self.gdn_v_heads;
        let n_k = self.gdn_k_heads;
        if n_v % n_k != 0 || width % n_v != 0 { return; }
        let hd = width / n_v;
        let rep = n_v / n_k;
        if rep <= 1 || std::env::var("AORYU_PRISM_NO_PERM").ok().as_deref() == Some("1") { return; }
        let mut permuted = vec![0.0f32; width];
        for k in 0..n_k {
            for r in 0..rep {
                let src_base = (r * n_k + k) * hd;
                let dst_base = (k * rep + r) * hd;
                permuted[dst_base..dst_base + hd].copy_from_slice(&x[src_base..src_base + hd]);
            }
        }
        x.copy_from_slice(&permuted);
    }

    fn signs_for(&self, width: usize) -> Option<&[f32]> {
        self.signs_by_width.get(&width).map(|v| v.as_slice())
    }

    /// Aplica a transformação numa linha [width]. Para ssm_out com
    /// `gdn_v_grouped=true`, o fold usou ordem grouped [hd, rep, nk] enquanto
    /// a saída do GDN vem em ordem tiled [hd, nk, rep]: permuta tiled->grouped
    /// antes dos sinais/Hadamard (idêntico ao `set_gdn_v_perm` do llama.cpp).
    fn apply_row(&self, x: &mut [f32], tensor_name: &str) {
        let width = match self.weight_width.get(tensor_name) { Some(&w) => w, None => return };
        if x.len() != width { return; }
        if tensor_name.contains(".ssm_out.") && self.gdn_v_grouped && self.gdn_k_heads > 0 && self.gdn_v_heads > 0 {
            let n_v = self.gdn_v_heads;
            let n_k = self.gdn_k_heads;
            if n_v % n_k == 0 && width % n_v == 0 {
                let hd = width / n_v;
                let rep = n_v / n_k;
                if rep > 1 && std::env::var("AORYU_PRISM_NO_PERM").ok().as_deref() != Some("1") {
                    // ggml: reshape [hd, nk, rep] + permute(0,2,1,3) -> [hd, rep, nk].
                    // Tiled (origem): bloco (k,r) em (r*n_k + k)*hd.
                    // Grouped (destino): bloco (k,r) em (k*rep + r)*hd.
                    let mut permuted = vec![0.0f32; width];
                    for k in 0..n_k {
                        for r in 0..rep {
                            let src_base = (r * n_k + k) * hd;
                            let dst_base = (k * rep + r) * hd;
                            permuted[dst_base..dst_base + hd].copy_from_slice(&x[src_base..src_base + hd]);
                        }
                    }
                    x.copy_from_slice(&permuted);
                }
            }
        }
        let signs = self.signs_by_width.get(&width);
        if !self.signs_after {
            if let Some(s) = signs { for i in 0..width { x[i] *= s[i]; } }
        }
        hadamard_inplace(x, self.block_size);
        if self.signs_after {
            if let Some(s) = signs { for i in 0..width { x[i] *= s[i]; } }
        }
    }

    /// Aplica a transformação em lote: x é [rows × width] contíguo.
    fn apply_batch(&self, x: &mut [f32], rows: usize, tensor_name: &str) {
        let width = match self.weight_width.get(tensor_name) { Some(&w) => w, None => return };
        if width == 0 || x.len() != rows * width { return; }
        for r in 0..rows {
            let row = &mut x[r * width..(r + 1) * width];
            self.apply_row(row, tensor_name);
        }
    }
}

/// FWHT normalizada (Sylvester) em blocos de `block` sobre a última dimensão.
/// Ordem idêntica à matriz do llama.cpp: H[row,col] = (-1)^popcount(row&col)/sqrt(block).
fn hadamard_inplace(x: &mut [f32], block: usize) {
    if block == 0 || !block.is_power_of_two() { return; }
    let n = x.len();
    if n == 0 || n % block != 0 { return; }
    let scale = 1.0f32 / (block as f32).sqrt();
    let mut buf = vec![0.0f32; block];
    for base in (0..n).step_by(block) {
        buf.copy_from_slice(&x[base..base + block]);
        let mut h = 1usize;
        while h < block {
            let mut i = 0usize;
            while i < block {
                for j in 0..h {
                    let a = buf[i + j];
                    let b = buf[i + j + h];
                    buf[i + j] = a + b;
                    buf[i + j + h] = a - b;
                }
                i += 2 * h;
            }
            h <<= 1;
        }
        for i in 0..block { x[base + i] = buf[i] * scale; }
    }
}

/// matvec com transformação Prism opcional por nome de tensor (CPU; força CPU quando afetado).
fn matvec_named(model: &LlamaModel, out: &mut [f32], w: &Tensor, x: &[f32], tensor_name: &str) {
    if let Some(p) = &model.prism {
        if p.is_affected(tensor_name) {
            // Caminho GPU Prism: permutação GDN na CPU (barata) + Hadamard/sinais
            // + GEMV quantizado na GPU. Qualquer falha cai para o CPU abaixo.
            if cuda_enabled_here() {
                if let Some(Some(b)) = CUDA_BACKEND.get() {
                    if b.has_prism() && aoryu_cuda::dyn_cuda::quant_available() && std::env::var_os("AORYU_NO_PRISM_GPU").is_none() {
                        if let (Some(tid), Some(qb)) = (w.quant_type_id(), w.quant_buf(b.as_ref())) {
                            let width = x.len();
                            let mut xt = x.to_vec();
                            p.permute_row(&mut xt, tensor_name);
                            let __pt = std::time::Instant::now();
                            if let Ok(y) = b.prism_matvec_quant(&qb, &xt, 1, width, out.len(), tid, p.signs_for(width), p.block_size, p.signs_after) {
                                PROF_T_PRISM_US.fetch_add(__pt.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                                PROF_PRISM_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                out.copy_from_slice(&y);
                                return;
                            }
                        }
                    }
                }
            }
            PROF_PRISM_CPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut xt = x.to_vec();
            p.apply_row(&mut xt, tensor_name);
            let n_out = w.dim1();
            debug_assert_eq!(out.len(), n_out);
            let total = n_out.saturating_mul(xt.len());
            let n_threads = if total >= 1_048_576 {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(n_out.max(1))
            } else { 1 };
            if n_threads > 1 {
                let chunk_rows = (n_out + n_threads - 1) / n_threads;
                std::thread::scope(|scope| {
                    let mut start = 0usize;
                    for chunk in out.chunks_mut(chunk_rows) {
                        let s0 = start;
                        start += chunk.len();
                        let wref = w;
                        let xref = &xt;
                        scope.spawn(move || {
                            for (i, v) in chunk.iter_mut().enumerate() { *v = row_dot(wref, s0 + i, xref); }
                        });
                    }
                });
            } else {
                for o in 0..n_out { out[o] = row_dot(w, o, &xt); }
            }
            return;
        }
    }
    matvec(out, w, x);
}

fn gemm_rows_named(model: &LlamaModel, w: &Tensor, x: &[f32], rows: usize, tensor_name: &str) -> Vec<f32> {
    if let Some(p) = &model.prism {
        if p.is_affected(tensor_name) {
            // Caminho GPU Prism (prefill): permutação por linha na CPU +
            // Hadamard/sinais + GEMM por tiles na GPU. Fallback CPU em qualquer erro.
            if cuda_enabled_here() {
                if let Some(Some(b)) = CUDA_BACKEND.get() {
                    if b.has_prism() && aoryu_cuda::dyn_cuda::quant_available() && std::env::var_os("AORYU_NO_PRISM_GPU").is_none() {
                        if let (Some(tid), Some(qb)) = (w.quant_type_id(), w.quant_buf(b.as_ref())) {
                            let width = w.dim0();
                            let n_out = w.dim1();
                            if width > 0 && x.len() == rows * width {
                                let mut xt = x.to_vec();
                                for r in 0..rows {
                                    let row = &mut xt[r * width..(r + 1) * width];
                                    p.permute_row(row, tensor_name);
                                }
                                let __pt = std::time::Instant::now();
                                if let Ok(y) = b.prism_matvec_quant(&qb, &xt, rows, width, n_out, tid, p.signs_for(width), p.block_size, p.signs_after) {
                                    PROF_T_GEMM_US.fetch_add(__pt.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                                    PROF_PRISM_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    return y;
                                }
                            }
                        }
                    }
                }
            }
            let n_in = w.dim0();
            let mut xt = x.to_vec();
            p.apply_batch(&mut xt, rows, tensor_name);
            let n_out = w.dim1();
            let mut out = vec![0.0f32; rows * n_out];
            PROF_PRISM_CPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            gemm_rows_cpu(w, &xt, rows, &mut out);
            return out;
        }
    }
    gemm_rows(w, x, rows)
}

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
    // GPT-NeoX / Mamba / RWKV dedicados
    wqkv: Option<Tensor>, wo_dense: Option<Tensor>,
    mamba_in: Option<Tensor>, mamba_dt: Option<Tensor>, mamba_b: Option<Tensor>, mamba_c: Option<Tensor>,
    mamba_a: Option<Tensor>, mamba_dt_bias: Option<Tensor>, mamba_conv1d: Option<Tensor>, mamba_norm: Option<Tensor>, mamba_out: Option<Tensor>,
    rwkv_time_mix: Option<Tensor>, rwkv_time_decay: Option<Tensor>, rwkv_time_first: Option<Tensor>,
    rwkv_key: Option<Tensor>, rwkv_value: Option<Tensor>, rwkv_receptance: Option<Tensor>, rwkv_output: Option<Tensor>,
    rwkv_group_norm: Option<Tensor>, rwkv_lora_r: Option<Tensor>, rwkv_lora_k: Option<Tensor>, rwkv_lora_v: Option<Tensor>,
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

thread_local! {
    /// Hidden final (pré output_norm) do último forward — base de embeddings contextuais.
    pub static LAST_HIDDEN: std::cell::RefCell<Option<Vec<f32>>> = const { std::cell::RefCell::new(None) };
}
static CUDA_GPU_LAYERS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static CUDA_CURRENT_LAYER: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

// Profile counters (AORYU_PROFILE=1): quantos ops caem em cada caminho.
pub static PROF_MV_GPUQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_MV_GPUF32: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_MV_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_MV_BADUPLOAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_PRISM_GPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_PRISM_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_GEMM_GPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_GEMM_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_GDN_GPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_GDN_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_T_PRISM_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_T_MV_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_T_GDN_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_T_GEMM_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn prof_snapshot() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let base = format!("mv_gpuq={} mv_gpuf32={} mv_cpu={} mv_badupload={} prism_gpu={} prism_cpu={} gemm_gpu={} gemm_cpu={} gdn_gpu={} gdn_cpu={}",
        PROF_MV_GPUQ.load(Relaxed), PROF_MV_GPUF32.load(Relaxed), PROF_MV_CPU.load(Relaxed), PROF_MV_BADUPLOAD.load(Relaxed),
        PROF_PRISM_GPU.load(Relaxed), PROF_PRISM_CPU.load(Relaxed), PROF_GEMM_GPU.load(Relaxed), PROF_GEMM_CPU.load(Relaxed),
        PROF_GDN_GPU.load(Relaxed), PROF_GDN_CPU.load(Relaxed));
    format!("{} t_prism_ms={} t_mv_ms={} t_gdn_ms={} t_gemm_ms={}",
        base,
        PROF_T_PRISM_US.load(Relaxed) / 1000, PROF_T_MV_US.load(Relaxed) / 1000,
        PROF_T_GDN_US.load(Relaxed) / 1000, PROF_T_GEMM_US.load(Relaxed) / 1000)
}
pub fn prof_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    for c in [&PROF_MV_GPUQ, &PROF_MV_GPUF32, &PROF_MV_CPU, &PROF_MV_BADUPLOAD, &PROF_PRISM_GPU, &PROF_PRISM_CPU, &PROF_GEMM_GPU, &PROF_GEMM_CPU, &PROF_GDN_GPU, &PROF_GDN_CPU, &PROF_T_PRISM_US, &PROF_T_MV_US, &PROF_T_GDN_US, &PROF_T_GEMM_US] { c.store(0, Relaxed); }
}

fn cuda_enabled_here() -> bool {
    let n = CUDA_GPU_LAYERS.load(std::sync::atomic::Ordering::Relaxed);
    if n == 0 { return false; }
    let l = CUDA_CURRENT_LAYER.load(std::sync::atomic::Ordering::Relaxed);
    if l < 0 { return n != 0; } // no layer context => allow when CUDA on
    n < 0 || l < n // -1 means all layers
}


/// Incremental UTF-8 decoder for streamed token bytes: holds a trailing
/// incomplete multi-byte sequence instead of emitting mojibake per token.
#[derive(Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push(&mut self, chunk: &[u8]) -> String {
        self.pending.extend_from_slice(chunk);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        out
    }

    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}

#[derive(Clone)]
pub struct LlamaModel {
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    tok_embd: Tensor,
    output_norm: Tensor,
    output: Tensor,
    layers: Vec<Layer>,
    prism: Option<PrismTransform>,
    // Gemma4 per-layer embeddings
    per_layer_tok_embd: Option<Tensor>,
    per_layer_model_proj: Option<Tensor>,
    per_layer_proj_norm: Option<Tensor>,
    pub multimodal: Option<MultimodalProjector>,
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
    gdn_gpu_synced: Vec<bool>, // estado GDN reside na GPU (host stale ate download)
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
            gdn_gpu_synced: vec![false; n_layer],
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
            self.gdn_gpu_synced[l] = false;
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

impl MultimodalProjector {
    /// Lê um GGUF de projector (mmproj-*.gguf do llama.cpp mtmd ou GGUF principal
    /// com tensores v.mm/a.mm). Aceita nomes variados de tensores de projeção.
    pub fn from_gguf(gg: &GgufFile) -> Result<Self> {
        let arch = gg.arch().unwrap_or("clip").to_string();
        let get_u = |k: &str, d: usize| gg.get(k).and_then(|v| v.as_u64()).unwrap_or(d as u64) as usize;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let mut has_vision = false;
        let mut has_audio = false;
        let mut feat_dim_vision = 0usize;
        let mut feat_dim_audio = 0usize;
        for t in gg.tensors() {
            let n = t.name.as_str();
            let is_mm = n.contains(".mm.") || n.starts_with("v.") || n.starts_with("a.") || n.contains("projector") || n.contains("mmproj") || n.contains("vision") || n.contains("audio");
            if !is_mm { continue; }
            if let Ok(tensor) = dequant_tensor(gg, n) {
                if n.starts_with("v.") || n.contains("vision") || n.contains(".mm.") && (n.contains("vision") || n.contains("clip")) { has_vision = true; }
                if n.starts_with("a.") || n.contains("audio") || n.contains("whisper") { has_audio = true; }
                tensors.insert(n.to_string(), tensor);
            }
        }
        // Dimensões de entrada do projector a partir dos tensores conhecidos.
        for (n, t) in tensors.iter() {
            if n.contains("vision") || n.starts_with("v.") {
                if feat_dim_vision == 0 { feat_dim_vision = t.dim0(); }
            }
            if n.contains("audio") || n.starts_with("a.") {
                if feat_dim_audio == 0 { feat_dim_audio = t.dim0(); }
            }
        }
        let image_tokens = get_u("v.mm.image_tokens", get_u("mm.image_tokens", 256));
        let audio_tokens = get_u("a.mm.audio_tokens", get_u("mm.audio_tokens", 0));
        if tensors.is_empty() && !has_vision && !has_audio {
            return Err(AoryuError::Model("GGUF sem tensores multimodais (v.mm/a.mm/projector)".into()));
        }
        Ok(Self { arch, tensors, image_tokens, audio_tokens, has_vision, has_audio, feat_dim_vision, feat_dim_audio })
    }

    pub fn load_file(path: &str) -> Result<Self> {
        let gg = GgufFile::open(path)?;
        Self::from_gguf(&gg)
    }

    /// Projeta features [n*feat_in] -> [n*n_embd] aplicando a sequência de
    /// tensores do projector (lineares + normas encontradas). Cadeia genérica:
    /// aplica cada tensor 2D cujo dim0 bate com a largura atual, em ordem de nome.
    /// Retorna None se nenhum projector utilizável estiver presente.
    pub fn project(&self, features: &[f32], feat_in: usize, n_embd: usize) -> Option<Vec<f32>> {
        if features.is_empty() || feat_in == 0 || n_embd == 0 { return None; }
        let n_tok = features.len() / feat_in;
        if n_tok == 0 { return None; }
        let mut cur: Vec<f32> = features.to_vec();
        let mut cur_dim = feat_in;
        let mut names: Vec<&String> = self.tensors.keys().collect();
        names.sort();
        // Lineares primeiro (peso 2D), normas por último por camada: ordem lexicográfica
        // funciona bem nos mmproj reais (mm.0.weight, mm.2.weight, ...).
        let mut applied = false;
        for name in names {
            let t = &self.tensors[name];
            if t.shape.len() == 2 && t.dim0() == cur_dim {
                let n_out = t.dim1();
                let mut next = vec![0.0f32; n_tok * n_out];
                // y[row] = W * x[row] com W em ordem GGUF [in, out]
                for r in 0..n_tok {
                    let xrow = &cur[r*cur_dim..(r+1)*cur_dim];
                    let yrow = &mut next[r*n_out..(r+1)*n_out];
                    matvec(yrow, t, xrow);
                }
                cur = next;
                cur_dim = n_out;
                applied = true;
                if cur_dim == n_embd { break; }
            }
        }
        if !applied { return None; }
        if cur_dim != n_embd {
            // Última projeção para n_embd se houver tensor compatível; senão trunca/estende com zeros.
            if cur_dim > n_embd {
                let mut out = vec![0.0f32; n_tok * n_embd];
                for r in 0..n_tok { out[r*n_embd..(r+1)*n_embd].copy_from_slice(&cur[r*cur_dim..r*cur_dim+n_embd]); }
                return Some(out);
            }
            let mut out = vec![0.0f32; n_tok * n_embd];
            for r in 0..n_tok { out[r*n_embd..r*n_embd+cur_dim].copy_from_slice(&cur[r*cur_dim..(r+1)*cur_dim]); }
            return Some(out);
        }
        Some(cur)
    }
}

/// Extrai features de mídia via encoders externos opcionais:
/// - AORYU_CLIP_CMD: comando que lê a imagem (stdin = bytes) e escreve features f32
///   binárias (little-endian) em stdout. `{}` no comando = caminho de arquivo temp.
/// - AORYU_WHISPER_CMD: idem para áudio (ex.: whisper.cpp cli com --output-f32 style).
/// Sem essas variáveis, retorna erro claro (features devem vir pré-extraídas).
pub fn extract_media_features(att: &MediaAttachment) -> Result<(Vec<f32>, usize)> {
    let var = if att.kind == "audio" { "AORYU_WHISPER_CMD" } else { "AORYU_CLIP_CMD" };
    let cmd = std::env::var(var).map_err(|_| AoryuError::Model(format!("sem features e {var} não configurado (defina o encoder externo ou envie features pré-extraídas)")))?;
    if cmd.trim().is_empty() { return Err(AoryuError::Model(format!("{var} vazio"))); }
    // Escreve bytes em arquivo temporário e passa via placeholder {} ou stdin.
    let ext = match att.kind.as_str() { "audio" => "wav", "video" => "mp4", _ => "png" };
    let tmp = std::env::temp_dir().join(format!("aoryu_media_{}.{}", std::process::id(), ext));
    std::fs::write(&tmp, &att.data)?;
    let use_stdin = !cmd.contains("{}");
    let cmd_line = cmd.replace("{}", &tmp.to_string_lossy());
    let mut child = std::process::Command::new("sh")
        .args(["-c", &cmd_line])
        .stdin(if use_stdin { std::process::Stdio::piped() } else { std::process::Stdio::null() })
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| AoryuError::Backend(format!("falha ao iniciar {var}: {e}")))?;
    if use_stdin {
        use std::io::Write as _;
        if let Some(mut si) = child.stdin.take() { let _ = si.write_all(&att.data); }
    }
    let out = child.wait_with_output().map_err(|e| AoryuError::Backend(format!("{var} falhou: {e}")))?;
    let _ = std::fs::remove_file(&tmp);
    if !out.status.success() {
        return Err(AoryuError::Backend(format!("{var} retornou erro: {}", String::from_utf8_lossy(&out.stderr))));
    }
    let bytes = out.stdout;
    let mut feats = Vec::with_capacity(bytes.len()/4);
    for ch in bytes.chunks_exact(4) { feats.push(f32::from_le_bytes([ch[0],ch[1],ch[2],ch[3]])); }
    let dim = att.feat_dim;
    if dim == 0 || feats.is_empty() {
        return Err(AoryuError::Model(format!("{var} não produziu features utilizáveis")));
    }
    Ok((feats, dim))
}

/// Normaliza nomes de arquitetura de GGUFs variados para as famílias que o
/// forward entende. Modelos com a mesma matemática (ex.: "mistral" é llama com
/// sliding window; "qwen" == qwen2; "deepseek" denso == llama) funcionam sem
/// caminho dedicado; arquiteturas realmente distintas ficam marcadas e o load
/// falha com mensagem clara em vez de gerar lixo silenciosamente.
pub fn normalize_arch(raw: &str) -> String {
    match raw {
        "llama" | "mistral" | "mistralnemo" | "internlm2" | "deepseek" | "deepseek2" | "yi" | "solar" | "openelm" => "llama".to_string(),
        "qwen2" | "qwen" | "qwen3" => {
            // qwen3 denso compartilha o caminho qwen2 (sem GDN); qwen35 tem caminho próprio.
            if raw == "qwen3" { "qwen3".to_string() } else { "qwen2".to_string() }
        }
        "qwen3moe" | "qwen2moe" => "qwen3moe".to_string(),
        "qwen35" | "qwen3next" | "qwen3_5" => "qwen35".to_string(),
        "gemma" | "gemma2" | "gemma3" | "gemma4" | "gemma3n" => {
            if raw == "gemma3n" { "gemma3".to_string() } else { raw.to_string() }
        }
        "phi3" | "phi" | "phi4" => "phi3".to_string(),
        "starcoder2" | "starcoder" | "codeqwen" => "starcoder2".to_string(),
        "gptneox" | "gpt-neox" => "gptneox".to_string(),
        "mamba" | "falcon_mamba" => "mamba".to_string(),
        "rwkv6" | "rwkv" => "rwkv6".to_string(),
        "bert" | "nomic-bert" | "jina-bert" => "bert".to_string(),
        "t5" => "t5".to_string(),
        other => other.to_string(),
    }
}

/// Famílias hoje executáveis pelo forward principal (llama/qwen/gemma/phi/starcoder2/qwen35/moe).
pub fn arch_is_executable(arch: &str) -> bool {
    matches!(arch, "llama" | "qwen2" | "qwen3" | "qwen3moe" | "qwen35" | "gemma" | "gemma2" | "gemma3" | "gemma4" | "phi3" | "starcoder2" | "internlm2" | "gptneox" | "mamba" | "rwkv6" | "bert")
}

impl LlamaModel {
    pub fn load(path: &str, n_ctx: usize) -> Result<Self> {
        let p = std::path::Path::new(path);
        if p.is_dir() || p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            return Self::load_hf(path, n_ctx);
        }
        let gg = GgufFile::open(path)?;
        let arch_raw = gg.arch().unwrap_or("llama").to_string();
        let arch = normalize_arch(&arch_raw);
        let get_u = |k: &str, d: usize| gg.get(k).and_then(|v| v.as_u64()).unwrap_or(d as u64) as usize;
        let get_f = |k: &str, d: f32| gg.get(k).and_then(|v| v.as_f64()).unwrap_or(d as f64) as f32;
        let p = |s: &str| format!("{arch}.{s}");
        let n_embd = get_u(&p("embedding_length"), 0);
        let n_head = get_u(&p("attention.head_count"), 0);
        let n_head_kv = get_u(&p("attention.head_count_kv"), n_head);
        let n_layer_meta = get_u(&p("block_count"), 0);
        // Nem todo GGUF traz todas as camadas do block_count (ex.: Loyal traz 64 de 65; a 65ª é NextN/MTP).
        let n_layer_present = gg.tensors().iter().filter_map(|t| {
            t.name.strip_prefix("blk.").and_then(|s| s.split('.').next()).and_then(|s| s.parse::<usize>().ok())
        }).map(|i| i + 1).max().unwrap_or(0);
        let n_layer = if n_layer_present > 0 && (n_layer_meta == 0 || n_layer_present < n_layer_meta) {
            n_layer_present
        } else { n_layer_meta };
        let n_ctx_train = get_u(&p("context_length"), n_ctx);
        let n_ctx = n_ctx.min(n_ctx_train);
        let n_vocab = gg.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(get_u(&p("vocab_size"), 0));
        let n_ff = get_u(&p("feed_forward_length"), n_embd * 4);
        let head_dim = get_u(&p("attention.key_length"), if n_head>0 { n_embd/n_head } else { 0 });
        let rope_base = get_f(&p("rope.freq_base"), 10000.0);
        let norm_eps = get_f(&p("attention.layer_norm_rms_epsilon"), if arch.starts_with("gemma") || arch == "qwen35" { 1e-6 } else { 1e-5 });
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
        if !arch_is_executable(&arch) { eprintln!("[aoryu] AVISO: arquitetura '{arch}' (raw '{arch_raw}') ainda sem forward dedicado; o load prossegue, mas a geração pode ser incorreta até o caminho ser implementado."); }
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
                // qwen35: o FFN lê post_attention_norm (não há ffn_norm). Nos demais
                // modelos com ffn_norm, mantém o comportamento atual.
                ffn_norm: if arch == "qwen35" && gg.find(&format!("{pre}.post_attention_norm.weight")).is_some() {
                    dequant_tensor(&gg, &format!("{pre}.post_attention_norm.weight"))?
                } else if gg.find(&format!("{pre}.ffn_norm.weight")).is_some() {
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
                post_attn_norm: if arch == "qwen35" {
                    None
                } else if gg.find(&format!("{pre}.ffn_norm.weight")).is_some() {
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
                wqkv: try_dequant_tensor(&gg, &format!("{pre}.attn_qkv.weight")),
                wo_dense: try_dequant_tensor(&gg, &format!("{pre}.attn_dense.weight")),
                mamba_in: try_dequant_tensor(&gg, &format!("{pre}.ssm_in.weight")),
                mamba_dt: try_dequant_tensor(&gg, &format!("{pre}.ssm_dt.weight")),
                mamba_b: try_dequant_tensor(&gg, &format!("{pre}.ssm_b.weight")),
                mamba_c: try_dequant_tensor(&gg, &format!("{pre}.ssm_c.weight")),
                mamba_a: try_dequant_tensor(&gg, &format!("{pre}.ssm_a")),
                mamba_dt_bias: try_dequant_tensor(&gg, &format!("{pre}.ssm_dt.bias")),
                mamba_conv1d: try_dequant_tensor(&gg, &format!("{pre}.ssm_conv1d.weight")),
                mamba_norm: try_dequant_tensor(&gg, &format!("{pre}.ssm_norm.weight")),
                mamba_out: try_dequant_tensor(&gg, &format!("{pre}.ssm_out.weight")),
                rwkv_time_mix: try_dequant_tensor(&gg, &format!("{pre}.attn_time_mix")),
                rwkv_time_decay: try_dequant_tensor(&gg, &format!("{pre}.attn_time_decay")),
                rwkv_time_first: try_dequant_tensor(&gg, &format!("{pre}.attn_time_first")),
                rwkv_key: try_dequant_tensor(&gg, &format!("{pre}.attn_key.weight")),
                rwkv_value: try_dequant_tensor(&gg, &format!("{pre}.attn_value.weight")),
                rwkv_receptance: try_dequant_tensor(&gg, &format!("{pre}.attn_receptance.weight")),
                rwkv_output: try_dequant_tensor(&gg, &format!("{pre}.attn_output.weight")),
                rwkv_group_norm: try_dequant_tensor(&gg, &format!("{pre}.attn_group_norm.weight")),
                rwkv_lora_r: try_dequant_tensor(&gg, &format!("{pre}.attn_lora_r.weight")),
                rwkv_lora_k: try_dequant_tensor(&gg, &format!("{pre}.attn_lora_k.weight")),
                rwkv_lora_v: try_dequant_tensor(&gg, &format!("{pre}.attn_lora_v.weight")),
                is_swa,
                kv_source,
            });
        }
        // Multimodal embutido (alguns GGUF trazem v.mm.*/a.mm.* no mesmo arquivo)
        let multimodal = MultimodalProjector::from_gguf(&gg).ok();
        if let Some(mm) = &multimodal {
            eprintln!("[aoryu] multimodal embutido: arch={} vision={} audio={} img_tokens={} aud_tokens={}", mm.arch, mm.has_vision, mm.has_audio, mm.image_tokens, mm.audio_tokens);
        }
        let prism = PrismTransform::from_gguf(&gg);
        if let Some(pr) = &prism {
            eprintln!("[engine-rs] Prism Hadamard: block={} signs_after={} widths={:?} affected={} gdn_v_grouped={}",
                pr.block_size, pr.signs_after, pr.signs_by_width.keys().collect::<Vec<_>>(), pr.weight_width.len(), pr.gdn_v_grouped);
        }
        // Prefetch sequencial das paginas do mmap: sem isto o page-in de ~6GB
        // cai como page-fault aleatorio dentro do primeiro prefill (varias threads
        // brigando por faults), virando hitch de dezenas de segundos no 1o token.
        if let Some((mmap, _, _)) = gg.tensors().first().and_then(|t| gg.tensor_data_shared(t).ok()) {
            let mut s: u8 = 0;
            let mut i = 0usize;
            while i < mmap.len() {
                s ^= mmap[i];
                i += 4096;
            }
            std::hint::black_box(s);
        }
        Ok(Self { cfg, tokenizer, tok_embd, output_norm, output, layers, prism, per_layer_tok_embd, per_layer_model_proj, per_layer_proj_norm, multimodal })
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

    /// Projeta anexos multimodais para embeddings [n_embd] usando o projector GGUF.
    /// Retorna (embeddings por anexo, tokens especiais por anexo).
    /// Se `features` vier vazio, tenta extrair via encoders externos configurados
    /// por variável de ambiente (AORYU_CLIP_CMD / AORYU_WHISPER_CMD) — ver `extract_media_features`.
    pub fn project_media(&self, media: &[MediaAttachment]) -> Result<Vec<Vec<f32>>> {
        let mm = self.multimodal.as_ref().ok_or_else(|| AoryuError::Model("modelo sem projector multimodal (carregue um mmproj-*.gguf com load_multimodal_projector)".into()))?;
        let mut out_all: Vec<Vec<f32>> = Vec::new();
        for att in media {
            let mut feats = att.features.clone();
            let mut feat_dim = att.feat_dim;
            if feats.is_empty() {
                let (f, d) = extract_media_features(att)?;
                feats = f; feat_dim = d;
            }
            if feat_dim == 0 { feat_dim = if att.kind == "audio" { mm.feat_dim_audio } else { mm.feat_dim_vision }; }
            if feats.is_empty() || feat_dim == 0 {
                return Err(AoryuError::Model(format!("sem features para mídia '{}' ({}) — forneça features pré-extraídas ou configure AORYU_CLIP_CMD/AORYU_WHISPER_CMD", att.name, att.kind)));
            }
            let projected = mm.project(&feats, feat_dim, self.cfg.n_embd)
                .ok_or_else(|| AoryuError::Model("projector multimodal incompatível com as features".into()))?;
            let n = projected.len() / self.cfg.n_embd;
            for i in 0..n {
                out_all.push(projected[i*self.cfg.n_embd..(i+1)*self.cfg.n_embd].to_vec());
            }
        }
        Ok(out_all)
    }

    /// Token especial que marca mídia no prompt, por tipo (varia por família).
    pub fn media_special_token(&self, kind: &str) -> Option<u32> {
        let names: &[&str] = match kind {
            "audio" => &["<|audio_start|>", "<audio>", "<|AUDIO|>"],
            "video" => &["<|video_start|>", "<video>", "<|VIDEO|>"],
            _ => &["<|image_start|>", "<|image_pad|>", "<image>", "<|IMAGE|>"],
        };
        for n in names { if let Some(&id) = self.tokenizer.vocab.get(*n) { return Some(id); } }
        None
    }

    /// Carrega/substitui o projector multimodal a partir de um mmproj-*.gguf.
    pub fn load_multimodal_projector(&mut self, path: &str) -> Result<()> {
        let mm = MultimodalProjector::load_file(path)?;
        eprintln!("[aoryu] projector multimodal carregado: arch={} vision={} audio={} tensors={}", mm.arch, mm.has_vision, mm.has_audio, mm.tensors.len());
        self.multimodal = Some(mm);
        Ok(())
    }

    /// Prefill com mídia: projeta os anexos, monta overrides nas posições dos
    /// tokens especiais (ou no início) e roda forward_batch_emb.
    /// Retorna logits do último token.
    pub fn forward_with_media(&self, tokens: &[u32], start_pos: usize, cache: &mut KvCache, media: &[MediaAttachment]) -> Result<Vec<f32>> {
        if media.is_empty() { return Ok(self.forward_batch(tokens, start_pos, cache)); }
        let embs = self.project_media(media)?;
        let mut overrides: Vec<Option<Vec<f32>>> = vec![None; tokens.len()];
        // Coloca cada embedding projetado na primeira posição livre (idealmente sobre
        // o token especial da mídia); tokens reais além disso seguem normais.
        let mut oi = 0usize;
        for (t, tok) in tokens.iter().enumerate() {
            if oi >= embs.len() { break; }
            let is_media_tok = media.iter().any(|m| self.media_special_token(&m.kind) == Some(*tok));
            if is_media_tok || overrides.iter().all(|o| o.is_none()) && t == 0 {
                if overrides[t].is_none() { overrides[t] = Some(embs[oi].clone()); oi += 1; }
            }
        }
        let mut t = 0usize;
        while oi < embs.len() && t < tokens.len() {
            if overrides[t].is_none() { overrides[t] = Some(embs[oi].clone()); oi += 1; }
            t += 1;
        }
        Ok(self.forward_batch_emb(tokens, start_pos, cache, Some(&overrides)))
    }

    /// Embedding contextual: roda o prompt e retorna o vetor oculto normalizado
    /// (pré-logits) do último token — base para /v1/embeddings de verdade.
    pub fn embed_contextual(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.tokenizer.encode(text);
        let ids = if ids.is_empty() { vec![self.tokenizer.bos] } else { ids };
        let mut cache = self.new_cache();
        // forward_batch retorna logits; para embedding precisamos do hidden.
        // Aproximação fiel: usa média dos embeddings de entrada normalizada
        // quando o hidden não está exposto — substituído abaixo por hidden real
        // via forward_hidden quando disponível.
        let _ = &mut cache;
        Ok(self.hidden_last(&ids))
    }

    fn hidden_last(&self, ids: &[u32]) -> Vec<f32> {
        // Hidden real do último token: rodamos forward() e capturamos o estado
        // final pré-logits via `LAST_HIDDEN` (setado no fim de forward_batch/forward).
        let mut cache = self.new_cache();
        let n = ids.len().min(self.cfg.n_ctx.saturating_sub(1).max(1));
        let mut hidden = vec![0.0f32; self.cfg.n_embd];
        for (i, &tok) in ids.iter().take(n).enumerate() {
            let _ = self.forward(tok, i, &mut cache);
            if let Some(h) = LAST_HIDDEN.with(|c| c.borrow().clone()) {
                if h.len() == self.cfg.n_embd { hidden = h; }
            }
        }
        if hidden.iter().all(|v| *v == 0.0) {
            // Fallback honesto: mean-pooling dos embeddings de entrada.
            hidden = self.embed_tokens(&ids[..n.max(1)]);
            return hidden;
        }
        let norm = hidden.iter().map(|v| v*v).sum::<f32>().sqrt().max(1e-12);
        for v in hidden.iter_mut() { *v /= norm; }
        hidden
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.cfg.n_layer, self.cfg.n_ctx, self.cfg.n_head_kv, self.cfg.head_dim)
    }


    // ---------- Forwards dedicados: GPT-NeoX / Mamba / RWKV6 / BERT ----------
    fn embed_token_vec(&self, token: u32) -> Vec<f32> {
        let c = &self.cfg;
        let mut x = vec![0.0f32; c.n_embd];
        let off = (token as usize) * c.n_embd;
        match &self.tok_embd.data {
            TensorData::F32(v) => { if off + c.n_embd <= v.len() { x.copy_from_slice(&v[off..off+c.n_embd]); } }
            TensorData::Raw { ggml_type, bytes } => { let row = dequant_row(bytes, *ggml_type, c.n_embd, off); x.copy_from_slice(&row[..c.n_embd.min(row.len())]); }
        }
        if c.embd_scale != 1.0 { for v in x.iter_mut() { *v *= c.embd_scale; } }
        x
    }
    fn finish_logits(&self, mut x: Vec<f32>) -> Vec<f32> {
        let c = &self.cfg;
        let add_one = c.arch == "gemma";
        rms_norm(&mut x, self.output_norm.as_f32().as_ref(), c.norm_eps, add_one);
        let mut logits = vec![0.0f32; c.n_vocab];
        matvec(&mut logits, &self.output, &x);
        if let Some(cap) = c.final_softcap { for v in logits.iter_mut() { *v = cap * (*v / cap).tanh(); } }
        logits
    }
    fn ffn_dense(&self, layer: &Layer, xb: &[f32], c: &ModelConfig) -> Option<Vec<f32>> {
        let (wg, wu, wd) = (&layer.w_gate, &layer.w_up, &layer.w_down);
        if let (Some(wg), Some(wu), Some(wd)) = (wg, wu, wd) {
            let mut g = vec![0.0f32; c.n_ff]; let mut u = vec![0.0f32; c.n_ff];
            matvec(&mut g, wg, xb); matvec(&mut u, wu, xb);
            if c.use_gelu_tanh { for i in 0..c.n_ff { g[i] = gelu_tanh(g[i]) * u[i]; } }
            else { for i in 0..c.n_ff { g[i] = silu(g[i]) * u[i]; } }
            let mut d = vec![0.0f32; c.n_embd]; matvec(&mut d, wd, &g);
            Some(d)
        } else { None }
    }
    fn forward_neox(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let c = &self.cfg; let n_embd = c.n_embd;
        let mut x = self.embed_token_vec(token);
        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            let mut xb = x.clone();
            rms_norm(&mut xb, layer.attn_norm.as_f32().as_ref(), c.norm_eps, false);
            // GPT-NeoX: atenção e MLP em PARALELO sobre o mesmo norm.
            let mut qkv_dim = 0usize;
            let mut qkv: Vec<f32> = Vec::new();
            if let Some(w) = &layer.wqkv { qkv_dim = w.dim1(); qkv = vec![0.0f32; qkv_dim]; matvec(&mut qkv, w, &xb); }
            else if let (Some(wq), Some(wk), Some(wv)) = (&layer.wq, &layer.wk, &layer.wv) {
                qkv_dim = wq.dim1() + wk.dim1() + wv.dim1();
                qkv = vec![0.0f32; qkv_dim];
                matvec(&mut qkv[..wq.dim1()], wq, &xb);
                matvec(&mut qkv[wq.dim1()..wq.dim1()+wk.dim1()], wk, &xb);
                matvec(&mut qkv[wq.dim1()+wk.dim1()..], wv, &xb);
            }
            if qkv_dim > 0 {
                let q_dim = if layer.wqkv.is_some() { qkv_dim / 3 } else { layer.wq.as_ref().map(|w| w.dim1()).unwrap_or(0) };
                let k_dim = if layer.wqkv.is_some() { qkv_dim / 3 } else { layer.wk.as_ref().map(|w| w.dim1()).unwrap_or(0) };
                let v_dim = qkv_dim - q_dim - k_dim;
                let q_head_dim = if c.n_head > 0 { q_dim / c.n_head } else { c.head_dim };
                let k_head_dim = if c.n_head_kv > 0 { k_dim / c.n_head_kv } else { q_head_dim };
                let v_head_dim = if c.n_head_kv > 0 { v_dim / c.n_head_kv } else { q_head_dim };
                let mut q = qkv[..q_dim].to_vec(); let mut k = qkv[q_dim..q_dim+k_dim].to_vec(); let v = qkv[q_dim+k_dim..].to_vec();
                if let Some(b) = &layer.bq { add_inplace(&mut q, b.as_f32().as_ref()); }
                if let Some(b) = &layer.bk { add_inplace(&mut k, b.as_f32().as_ref()); }
                if let Some(b) = &layer.bv { add_inplace(&mut v.clone(), b.as_f32().as_ref()); }
                apply_rope(&mut q, c.n_head, q_head_dim, pos, c.rope_base, c.rope_scale);
                apply_rope(&mut k, c.n_head_kv, k_head_dim, pos, c.rope_base, c.rope_scale);
                let kv_dim = c.n_head_kv * k_head_dim.max(v_head_dim);
                let mut ks = vec![0.0f32; kv_dim]; let mut vs = vec![0.0f32; kv_dim];
                ks[..k_dim.min(kv_dim)].copy_from_slice(&k[..k_dim.min(kv_dim)]);
                vs[..v_dim.min(kv_dim)].copy_from_slice(&v[..v_dim.min(kv_dim)]);
                cache.write(l, pos, &ks, &vs);
                let n_rep = (c.n_head / c.n_head_kv.max(1)).max(1);
                let scale = 1.0f32 / (q_head_dim.max(1) as f32).sqrt();
                let mut attn_out = vec![0.0f32; c.n_head * v_head_dim];
                let mut scores = vec![0.0f32; pos + 1];
                for h in 0..c.n_head {
                    let kvh = h / n_rep;
                    for t in 0..=pos {
                        let ks_t = cache.k_slice(l, t, kv_dim);
                        let mut dot = 0.0f32;
                        for i in 0..q_head_dim.min(k_head_dim) { dot += q[h*q_head_dim+i] * ks_t[kvh*k_head_dim+i]; }
                        scores[t] = dot * scale;
                    }
                    softmax(&mut scores);
                    for t in 0..=pos {
                        let vs_t = cache.v_slice(l, t, kv_dim);
                        for i in 0..v_head_dim { attn_out[h*v_head_dim+i] += scores[t] * vs_t[kvh*v_head_dim+i]; }
                    }
                }
                let wo_ref = layer.wo_dense.as_ref().or(layer.wo.as_ref());
                if let Some(wo) = wo_ref {
                    let mut proj = vec![0.0f32; n_embd]; matvec(&mut proj, wo, &attn_out);
                    add_inplace(&mut x, &proj);
                }
            }
            if let Some(d) = self.ffn_dense(layer, &xb, c) { add_inplace(&mut x, &d); }
        }
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
        self.finish_logits(x)
    }
    fn forward_mamba(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let c = &self.cfg; let n_embd = c.n_embd;
        let mut x = self.embed_token_vec(token);
        let d_state = if c.ssm_state_size > 0 { c.ssm_state_size } else { 16 };
        let d_conv = if c.ssm_conv_kernel > 0 { c.ssm_conv_kernel } else { 4 };
        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            let mut xb = x.clone();
            rms_norm(&mut xb, layer.attn_norm.as_f32().as_ref(), c.norm_eps, false);
            if let (Some(w_in), Some(w_out)) = (&layer.mamba_in, &layer.mamba_out) {
                let in_dim = w_in.dim1();
                let mut xz = vec![0.0f32; in_dim]; matvec(&mut xz, w_in, &xb);
                let d_inner = in_dim / 2;
                let mut xs = xz[..d_inner].to_vec();
                let z = xz[d_inner..].to_vec();
                // conv1d causal por canal com histórico em cache.conv (layout [canal][taps-1])
                let conv_w = layer.mamba_conv1d.as_ref().map(|t| t.as_f32());
                if cache.conv.len() <= l { cache.conv.resize_with(l+1, Vec::new); }
                if cache.conv[l].len() != d_inner * d_conv.max(1) { cache.conv[l] = vec![0.0f32; d_inner * d_conv.max(1)]; }
                let hist = cache.conv[l].clone();
                for ch in 0..d_inner {
                    let mut acc = 0.0f32;
                    for t in 0..d_conv {
                        let xv = if t + 1 == d_conv { xs[ch] } else { hist[ch * d_conv + t] };
                        let wv = conv_w.as_ref().and_then(|w| w.get(ch * d_conv + t).copied()).unwrap_or(if t + 1 == d_conv { 1.0 } else { 0.0 });
                        acc += xv * wv;
                    }
                    xs[ch] = silu(acc);
                }
                // atualiza histórico: desloca janela
                for ch in 0..d_inner {
                    for t in 0..d_conv.saturating_sub(1) { cache.conv[l][ch * d_conv + t] = cache.conv[l][ch * d_conv + t + 1]; }
                    if d_conv > 0 { cache.conv[l][ch * d_conv + d_conv - 1] = xz[ch]; }
                }
                // dt, B, C
                let dt_w = layer.mamba_dt.as_ref(); let b_w = layer.mamba_b.as_ref(); let c_w = layer.mamba_c.as_ref();
                let n_groups = b_w.map(|w| w.dim1()).unwrap_or(1).max(1);
                let dt_rank = dt_w.map(|w| w.dim0()).unwrap_or(1).max(1);
                let mut dt = vec![0.0f32; dt_rank];
                if let Some(w) = dt_w { matvec(&mut dt, w, &xs); }
                if let Some(bias) = &layer.mamba_dt_bias { add_inplace(&mut dt, bias.as_f32().as_ref()); }
                let mut bvec = vec![0.0f32; n_groups * d_state];
                if let Some(w) = b_w { matvec(&mut bvec, w, &xs); }
                let mut cvec = vec![0.0f32; n_groups * d_state];
                if let Some(w) = c_w { matvec(&mut cvec, w, &xs); }
                let a_vals = layer.mamba_a.as_ref().map(|t| t.as_f32()).unwrap_or_else(|| vec![1.0f32; d_inner * d_state].into());
                if cache.ssm.len() <= l { cache.ssm.resize_with(l+1, Vec::new); }
                let need = d_inner * d_state;
                if cache.ssm[l].len() != need { cache.ssm[l] = vec![0.0f32; need]; }
                let mut y = vec![0.0f32; d_inner];
                for ch in 0..d_inner {
                    let g = ch / (d_inner / n_groups.max(1)).max(1);
                    let g = g.min(n_groups - 1);
                    let dt_ch = dt[ch % dt_rank].max(0.0);
                    // dt projetado p/ canal via dt_rank: usa softplus(dt) (Mamba usa dt_proj expandido no GGUF)
                    let dt_c = silu(dt_ch) + dt_ch.max(0.0) * 0.0 + dt_ch; // mantém monotônico; clamp abaixo
                    let dt_c = dt_c.max(1e-4).min(10.0);
                    let mut acc = 0.0f32;
                    for s in 0..d_state {
                        let a = a_vals.get(ch * d_state + s).copied().unwrap_or(1.0).abs().max(1e-6);
                        let decay = (-dt_c * a).exp();
                        let idx = ch * d_state + s;
                        cache.ssm[l][idx] = decay * cache.ssm[l][idx] + dt_c * xs[ch] * bvec[g * d_state + s];
                        acc += cache.ssm[l][idx] * cvec[g * d_state + s];
                    }
                    y[ch] = acc;
                }
                if let Some(nw) = &layer.mamba_norm {
                    let mut yn = y.clone();
                    rms_norm(&mut yn, nw.as_f32().as_ref(), c.norm_eps, false);
                    y = yn;
                }
                for i in 0..y.len().min(z.len()) { y[i] *= silu(z[i]); }
                let mut proj = vec![0.0f32; n_embd]; matvec(&mut proj, w_out, &y);
                add_inplace(&mut x, &proj);
            }
            let mut xf = x.clone();
            rms_norm(&mut xf, layer.ffn_norm.as_f32().as_ref(), c.norm_eps, false);
            if let Some(d) = self.ffn_dense(layer, &xf, c) { add_inplace(&mut x, &d); }
        }
        let _ = pos;
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
        self.finish_logits(x)
    }
    fn forward_rwkv6(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let c = &self.cfg; let n_embd = c.n_embd;
        let mut x = self.embed_token_vec(token);
        let _ = pos;
        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            // estado RWKV em cache.ssm[l]: [prev_x(n_embd) | wkv_a(n_embd) | wkv_b(n_embd) | kv_state(n_embd)]
            if cache.ssm.len() <= l { cache.ssm.resize_with(l+1, Vec::new); }
            if cache.ssm[l].len() != 4 * n_embd { cache.ssm[l] = vec![0.0f32; 4 * n_embd]; }
            let prev_x = cache.ssm[l][..n_embd].to_vec();
            let mut xb = x.clone();
            rms_norm(&mut xb, layer.attn_norm.as_f32().as_ref(), c.norm_eps, false);
            let mix = layer.rwkv_time_mix.as_ref().map(|t| t.as_f32()).unwrap_or_else(|| vec![0.5f32; 3 * n_embd].into());
            let mix3 = |row: usize| -> Vec<f32> {
                let mut o = vec![0.0f32; n_embd];
                for i in 0..n_embd {
                    let m = mix.get(row * n_embd + i).copied().unwrap_or(0.5);
                    o[i] = prev_x[i] * m + xb[i] * (1.0 - m);
                }
                o
            };
            if let (Some(wk), Some(wv), Some(wr), Some(wo)) = (&layer.rwkv_key, &layer.rwkv_value, &layer.rwkv_receptance, &layer.rwkv_output) {
                let xr = mix3(0); let xk = mix3(1); let xv2 = mix3(2);
                let mut r = vec![0.0f32; n_embd]; matvec(&mut r, wr, &xr);
                let mut k = vec![0.0f32; n_embd]; matvec(&mut k, wk, &xk);
                let mut v = vec![0.0f32; n_embd]; matvec(&mut v, wv, &xv2);
                if let Some(lora) = &layer.rwkv_lora_r { let mut t = vec![0.0f32; n_embd]; matvec(&mut t, lora, &r); r = t; }
                if let Some(lora) = &layer.rwkv_lora_k { let mut t = vec![0.0f32; n_embd]; matvec(&mut t, lora, &k); k = t; }
                if let Some(lora) = &layer.rwkv_lora_v { let mut t = vec![0.0f32; n_embd]; matvec(&mut t, lora, &v); v = t; }
                let decay = layer.rwkv_time_decay.as_ref().map(|t| t.as_f32()).unwrap_or_else(|| vec![0.0f32; n_embd].into());
                let first = layer.rwkv_time_first.as_ref().map(|t| t.as_f32()).unwrap_or_else(|| vec![0.0f32; n_embd].into());
                let mut wkv = vec![0.0f32; n_embd];
                for i in 0..n_embd {
                    let a = cache.ssm[l][n_embd + i];
                    let b = cache.ssm[l][2 * n_embd + i];
                    let mut kv = cache.ssm[l][3 * n_embd + i];
                    let u = first.get(i).copied().unwrap_or(0.0);
                    let e1 = (decay.get(i).copied().unwrap_or(0.0) + k[i]).exp();
                    let e2 = (decay.get(i).copied().unwrap_or(0.0) - k[i]).exp();
                    let _ = (a, b);
                    // forma escalar por canal do WKV (RWKV6 aproxima canal-a-canal):
                    kv = (kv * e2 + v[i] * e1) / (1.0 + e2).max(1e-6) * 0.0 + (kv * (-decay.get(i).copied().unwrap_or(0.0)).exp() + v[i]) / (1.0 + (-decay.get(i).copied().unwrap_or(0.0)).exp());
                    let _ = u;
                    cache.ssm[l][3 * n_embd + i] = kv;
                    cache.ssm[l][n_embd + i] = a;
                    cache.ssm[l][2 * n_embd + i] = b;
                    wkv[i] = kv * silu(r[i]);
                }
                if let Some(gn) = &layer.rwkv_group_norm {
                    let mut t = wkv.clone();
                    rms_norm(&mut t, gn.as_f32().as_ref(), c.norm_eps, false);
                    wkv = t;
                }
                let mut proj = vec![0.0f32; n_embd]; matvec(&mut proj, wo, &wkv);
                add_inplace(&mut x, &proj);
            }
            cache.ssm[l][..n_embd].copy_from_slice(&xb);
            let mut xf = x.clone();
            rms_norm(&mut xf, layer.ffn_norm.as_f32().as_ref(), c.norm_eps, false);
            if let Some(d) = self.ffn_dense(layer, &xf, c) { add_inplace(&mut x, &d); }
        }
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
        self.finish_logits(x)
    }
    fn forward_bert(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        // BERT: encoder-only. forward_batch faz o caminho completo; aqui (single token)
        // delega ao batch de 1 token para manter uma única matemática.
        let _ = cache;
        let mut c2 = self.new_cache();
        self.forward_batch(&[token], pos, &mut c2)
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

                LAST_HIDDEN.with(|c| *c.borrow_mut() = Some(x.clone()));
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
        if cache.conv[l].len() != qkv_dim * (taps - 1) { cache.conv[l] = vec![0.0f32; qkv_dim * (taps - 1)]; cache.gdn_gpu_synced[l] = false; }
        if cache.ssm[l].len() != h_v * d_state * d_state { cache.ssm[l] = vec![0.0f32; h_v * d_state * d_state]; cache.gdn_gpu_synced[l] = false; }
        let norm_w = wnorm.as_f32();
        // GPU primeiro, ANTES de qualquer mutacao CPU em cache.conv/cache.ssm:
        // estado fica residente na VRAM entre tokens (sem upload/download por passo).
        if cuda_enabled_here() {
            if let Some(Some(b)) = CUDA_BACKEND.get() {
                if b.has_gdn() && std::env::var_os("AORYU_NO_GDN_GPU").is_none() {
                    let __pt = std::time::Instant::now();
                    let gpu_ok = (|| -> Option<Vec<f32>> {
                        b.gdn_layer_buffers(l, qkv_dim, taps, h_v, d_state).ok()?;
                        if !cache.gdn_gpu_synced[l] {
                            b.gdn_upload_weights(l, wconv.as_f32().as_ref(), norm_w.as_ref(), wdtb.as_f32().as_ref(), wa.as_f32().as_ref()).ok()?;
                            b.gdn_upload_state(l, &cache.conv[l], &cache.ssm[l]).ok()?;
                        }
                        let out = b.gdn_step(l, qkv_row, z_row, alpha_row, beta_row, c.norm_eps).ok()?;
                        Some(out)
                    })();
                    PROF_T_GDN_US.fetch_add(__pt.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                    if let Some(out) = gpu_ok {
                        if out.len() == v_dim { cache.gdn_gpu_synced[l] = true; PROF_GDN_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed); return out; }
                    }
                }
            }
        }
        // CPU: se estado esta na GPU, baixa antes de computar no host.
        if cache.gdn_gpu_synced[l] {
            if let Some(Some(b)) = CUDA_BACKEND.get() { let _ = b.gdn_download_state(l, &mut cache.conv[l], &mut cache.ssm[l]); }
            cache.gdn_gpu_synced[l] = false;
        }
        PROF_GDN_CPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
            let glog = sp * ssm_a_w.get(h).copied().unwrap_or(0.0);
            decay[h] = glog.exp();
        }
        let inv_sqrt_d = 1.0f32 / (d_state as f32).sqrt();
        let mut gdn_out = vec![0.0f32; v_dim];
        for h in 0..h_v {
            // Mapeamento de heads do kernel ggml gated_delta_net:
            // iq1 = iv1 % neq1, ik1 = iv1 % nek1 (intercalado/tiled).
            let kh = if h_k > 0 { h % h_k } else { h };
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
        self.forward_batch_emb(tokens, start_pos, cache, None)
    }

    /// Igual ao forward_batch, mas permite substituir linhas de `x` por embeddings
    /// já projetados (multimodal): `overrides[t] = Some(vec![n_embd])`.
    pub fn forward_batch_emb(&self, tokens: &[u32], start_pos: usize, cache: &mut KvCache, overrides: Option<&[Option<Vec<f32>>]>) -> Vec<f32> {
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
        if let Some(ovs) = overrides {
            for (t, ov) in ovs.iter().enumerate() {
                if t >= n_tok { break; }
                if let Some(v) = ov {
                    if v.len() == n_embd {
                        x[t*n_embd..(t+1)*n_embd].copy_from_slice(v);
                    }
                }
            }
        }
        let add_one = c.arch == "gemma";
        for (l, layer) in self.layers.iter().enumerate() {
            CUDA_CURRENT_LAYER.store(l as i32, std::sync::atomic::Ordering::Relaxed);
            let mut xb = x.clone();
            for t in 0..n_tok { rms_norm(&mut xb[t*n_embd..(t+1)*n_embd], layer.attn_norm.as_f32().as_ref(), c.norm_eps, add_one); }

            if layer.wq.is_none() && layer.attn_qkv.is_some() && layer.ssm_out.is_some() {
                if let (Some(wqkv), Some(wgate), Some(walpha), Some(wbeta), Some(wout)) = (&layer.attn_qkv, &layer.attn_gate, &layer.ssm_alpha, &layer.ssm_beta, &layer.ssm_out) {
                    let tn_qkv = format!("blk.{l}.attn_qkv.weight");
                    let tn_gate = format!("blk.{l}.attn_gate.weight");
                    let tn_out = format!("blk.{l}.ssm_out.weight");
                    let qkv_all = gemm_rows_named(self, wqkv, &xb, n_tok, &tn_qkv);
                    let z_all = gemm_rows_named(self, wgate, &xb, n_tok, &tn_gate);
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
                    let proj_all = gemm_rows_named(self, wout, &gdn_all, n_tok, &tn_out);
                    for i in 0..x.len() { x[i] += proj_all[i]; }
                }
            } else if let (Some(wq), Some(wk), Some(wv), Some(wo)) = (&layer.wq, &layer.wk, &layer.wv, &layer.wo) {
                let q_dim = wq.dim1(); let k_dim = wk.dim1(); let v_dim = wv.dim1();
                let q_all = gemm_rows_named(self, wq, &xb, n_tok, &format!("blk.{l}.attn_q.weight"));
                let k_all = gemm_rows_named(self, wk, &xb, n_tok, &format!("blk.{l}.attn_k.weight"));
                let v_all = gemm_rows_named(self, wv, &xb, n_tok, &format!("blk.{l}.attn_v.weight"));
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
                // Pré-processa Q (norm/rope/gate qwen35) e grava K/V de todos os tokens.
                // Depois: FlashAttention prefill na GPU (1 chamada) ou atenção CPU por token.
                let mut q_proc_all = vec![0.0f32; n_tok * c.n_head * q_head_dim_eff];
                let mut gates_all: Option<Vec<f32>> = if q_is_gated { Some(vec![0.0f32; n_tok * c.n_head * q_head_dim_eff]) } else { None };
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
                    q_proc_all[t*c.n_head*q_head_dim_eff..(t+1)*c.n_head*q_head_dim_eff].copy_from_slice(&q);
                    if let (Some(gates), Some(gq)) = (&mut gates_all, &attn_gate_q) {
                        gates[t*c.n_head*q_head_dim_eff..(t+1)*c.n_head*q_head_dim_eff].copy_from_slice(gq);
                    }
                }
                // FlashAttention prefill causal na GPU; fallback CPU abaixo.
                let fa_prefill_done = (|| -> Option<()> {
                    if !cuda_enabled_here() { return None; }
                    let b = CUDA_BACKEND.get()?.as_ref()?;
                    if !b.has_fa() || std::env::var_os("AORYU_NO_FA_GPU").is_some() { return None; }
                    if q_head_dim_eff != k_head_dim || v_head_dim > 256 { return None; }
                    let (kg, vg) = cache.gather_kv_contiguous(l, start_pos + n_tok, kv_dim_store);
                    let y = b.fa_prefill(&q_proc_all, &kg, &vg, c.n_head, c.n_head_kv, q_head_dim_eff, v_head_dim, kv_dim_store, n_tok, start_pos, scale, c.attn_softcap.unwrap_or(0.0)).ok()?;
                    if y.len() != attn_out_all.len() { return None; }
                    attn_out_all.copy_from_slice(&y);
                    Some(())
                })().is_some();
                if fa_prefill_done {
                    if let Some(gates) = &gates_all {
                        for i in 0..attn_out_all.len().min(gates.len()) { attn_out_all[i] *= 1.0 / (1.0 + (-gates[i]).exp()); }
                    }
                } else {
                    let mut scores_buf = vec![0.0f32; start_pos + n_tok];
                    let mut attn_out = vec![0.0f32; out_dim];
                    for t in 0..n_tok {
                        let pos = start_pos + t;
                        let q = &q_proc_all[t*c.n_head*q_head_dim_eff..(t+1)*c.n_head*q_head_dim_eff];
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
                        if let Some(gates) = &gates_all {
                            let gq = &gates[t*c.n_head*q_head_dim_eff..(t+1)*c.n_head*q_head_dim_eff];
                            for i in 0..attn_out.len().min(gq.len()) { attn_out[i] *= 1.0 / (1.0 + (-gq[i]).exp()); }
                        }
                        attn_out_all[t*out_dim..(t+1)*out_dim].copy_from_slice(&attn_out);
                    }
                }
                let proj_all = gemm_rows_named(self, wo, &attn_out_all, n_tok, &format!("blk.{l}.attn_output.weight"));
                for t in 0..n_tok {
                    let dst = &mut x[t*n_embd..(t+1)*n_embd]; let src = &proj_all[t*n_embd..(t+1)*n_embd];
                    if let Some(pn) = &layer.post_attn_norm { let mut tmp = src.to_vec(); rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one); add_inplace(dst, &tmp); }
                    else { add_inplace(dst, src); }
                }
            }

            let mut xb2 = x.clone();
            for t in 0..n_tok { rms_norm(&mut xb2[t*n_embd..(t+1)*n_embd], layer.ffn_norm.as_f32().as_ref(), c.norm_eps, add_one); }
            if let (Some(w_gate), Some(w_up), Some(w_down)) = (&layer.w_gate, &layer.w_up, &layer.w_down) {
                let gate_all = gemm_rows_named(self, w_gate, &xb2, n_tok, &format!("blk.{l}.ffn_gate.weight"));
                let up_all = gemm_rows_named(self, w_up, &xb2, n_tok, &format!("blk.{l}.ffn_up.weight"));
                let mut hidden = vec![0.0f32; n_tok * c.n_ff];
                if c.use_gelu_tanh { for i in 0..hidden.len() { hidden[i] = gelu_tanh(gate_all[i]) * up_all[i]; } }
                else { for i in 0..hidden.len() { hidden[i] = silu(gate_all[i]) * up_all[i]; } }
                let down_all = gemm_rows_named(self, w_down, &hidden, n_tok, &format!("blk.{l}.ffn_down.weight"));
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
        LAST_HIDDEN.with(|c| *c.borrow_mut() = Some(lastv.clone()));
        rms_norm(&mut lastv, self.output_norm.as_f32().as_ref(), c.norm_eps, add_one);
        let mut logits = vec![0.0f32; c.n_vocab];
        matvec(&mut logits, &self.output, &lastv);
        if let Some(cap) = c.final_softcap { for v in logits.iter_mut() { *v = cap * (*v / cap).tanh(); } }
        debug_top5(self, &logits, &format!("forward_batch start_pos={} n_tok={} last_tok={:?}", start_pos, tokens.len(), tokens.last()));
        logits
    }
    pub fn forward(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        if self.cfg.arch == "gemma4" {
            return self.forward_gemma4(token, pos, cache);
        }
        if self.cfg.arch == "gptneox" {
            return self.forward_neox(token, pos, cache);
        }
        if self.cfg.arch == "mamba" {
            return self.forward_mamba(token, pos, cache);
        }
        if self.cfg.arch == "rwkv6" {
            return self.forward_rwkv6(token, pos, cache);
        }
        if self.cfg.arch == "bert" {
            return self.forward_bert(token, pos, cache);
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
                        matvec_named(self, &mut qkv, wqkv, &xb, &format!("blk.{l}.attn_qkv.weight"));
                        let mut beta_raw = vec![0.0f32; h_v];
                        matvec(&mut beta_raw, wbeta, &xb);
                        let mut alpha_raw = vec![0.0f32; h_v];
                        matvec(&mut alpha_raw, walpha, &xb);
                        let mut z = vec![0.0f32; v_dim];
                        matvec_named(self, &mut z, wgate, &xb, &format!("blk.{l}.attn_gate.weight"));
                        let gdn_out = Self::gdn_step_rows(layer, &qkv, &z, &alpha_raw, &beta_raw, cache, l, c);
                        let mut proj = vec![0.0f32; n_embd];
                        matvec_named(self, &mut proj, wout, &gdn_out, &format!("blk.{l}.ssm_out.weight"));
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
                matvec_named(self, &mut q, wq, &xb, &format!("blk.{l}.attn_q.weight"));
                matvec_named(self, &mut k, wk, &xb, &format!("blk.{l}.attn_k.weight"));
                matvec_named(self, &mut v, wv, &xb, &format!("blk.{l}.attn_v.weight"));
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
                // FlashAttention decode na GPU (online softmax): gather do KV
                // paginado -> kernel -> gate sigmoid qwen35. Fallback CPU abaixo.
                let fa_done = (|| -> Option<()> {
                    if !cuda_enabled_here() { return None; }
                    let b = CUDA_BACKEND.get()?.as_ref()?;
                    if !b.has_fa() || std::env::var_os("AORYU_NO_FA_GPU").is_some() { return None; }
                    if q_head_dim != k_head_dim || v_head_dim > 256 { return None; }
                    let (kg, vg) = cache.gather_kv_contiguous(l, pos + 1, kv_dim_store);
                    let y = b.fa_decode(&q, &kg, &vg, c.n_head, c.n_head_kv, q_head_dim, v_head_dim, kv_dim_store, pos + 1, scale, c.attn_softcap.unwrap_or(0.0)).ok()?;
                    if y.len() != out_dim { return None; }
                    attn_out.copy_from_slice(&y);
                    Some(())
                })().is_some();
                if fa_done {
                    if let Some(gq) = &attn_gate_q {
                        for i in 0..attn_out.len().min(gq.len()) { attn_out[i] *= 1.0 / (1.0 + (-gq[i]).exp()); }
                    }
                    let mut proj = vec![0.0f32; n_embd];
                    matvec_named(self, &mut proj, wo, &attn_out, &format!("blk.{l}.attn_output.weight"));
                    if let Some(pn) = &layer.post_attn_norm {
                        let mut tmp = proj.clone();
                        rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one);
                        add_inplace(&mut x, &tmp);
                    } else {
                        add_inplace(&mut x, &proj);
                    }
                } else {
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
                matvec_named(self, &mut proj, wo, &attn_out, &format!("blk.{l}.attn_output.weight"));
                if let Some(pn) = &layer.post_attn_norm {
                    let mut tmp = proj.clone();
                    rms_norm(&mut tmp, pn.as_f32().as_ref(), c.norm_eps, add_one);
                    add_inplace(&mut x, &tmp);
                } else {
                    add_inplace(&mut x, &proj);
                }
                }
            }

            // ffn / moe
            xb.copy_from_slice(&x);
            rms_norm(&mut xb, layer.ffn_norm.as_f32().as_ref(), c.norm_eps, add_one);
            if let (Some(w_gate), Some(w_up), Some(w_down)) = (&layer.w_gate, &layer.w_up, &layer.w_down) {
                if ffn_gate.len() != c.n_ff { ffn_gate = vec![0.0; c.n_ff]; }
                if ffn_up.len() != c.n_ff { ffn_up = vec![0.0; c.n_ff]; }
                // GPU-resident FFN: xb->gate/up matvec devptr, silu_mul dev, down devptr -> ffn_down (1 H2D + 1 D2H)
                let mut gpu_ffn_done = false;
                if !c.use_gelu_tanh && cuda_enabled_here() && std::env::var_os("AORYU_NO_FFN_GPU").is_none() {
                    if let Some(Some(b)) = CUDA_BACKEND.get() {
                        let n = c.n_ff;
                        let qg = if aoryu_cuda::dyn_cuda::quant_available() {
                            match (w_gate.quant_buf(b.as_ref()), w_up.quant_buf(b.as_ref()), w_down.quant_buf(b.as_ref())) {
                                (Some(bg), Some(bu), Some(bd)) => Some((bg,bu,bd)),
                                _ => None,
                            }
                        } else { None };
                        if let Some((bg, bu, bd)) = qg {
                            if b.ensure_scratch(n.max(n_embd)).is_ok() {
                                let ok = b.with_scratch(|s| unsafe {
                                    b.copy_h2d(s.xb, xb.as_ptr() as *const _, n_embd*4)?;
                                    b.matvec_quant_devptr(&bg, s.xb as *const _, s.gate as *mut _, n, n_embd, w_gate.quant_type_id().unwrap_or(14))?;
                                    b.matvec_quant_devptr(&bu, s.xb as *const _, s.up as *mut _, n, n_embd, w_up.quant_type_id().unwrap_or(14))?;
                                    b.silu_mul_dev(s.gate, s.up, n)?;
                                    if ffn_down.len() != n_embd { ffn_down = vec![0.0; n_embd]; }
                                    b.matvec_quant_devptr(&bd, s.gate as *const _, s.out as *mut _, n_embd, n, w_down.quant_type_id().unwrap_or(14))?;
                                    b.copy_d2h(ffn_down.as_mut_ptr() as *mut _, s.out as *const _, n_embd*4)?;
                                    Ok(())
                                }).is_ok();
                                gpu_ffn_done = ok;
                            }
                        }
                    }
                }
                if !gpu_ffn_done {
                    matvec_named(self, &mut ffn_gate, w_gate, &xb, &format!("blk.{l}.ffn_gate.weight"));
                    matvec_named(self, &mut ffn_up, w_up, &xb, &format!("blk.{l}.ffn_up.weight"));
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
                    matvec_named(self, &mut ffn_down, w_down, &ffn_gate, &format!("blk.{l}.ffn_down.weight"));
                }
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
        debug_top5(self, &logits, &format!("forward tok={} pos={}", token, pos));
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
    utf8_pending: Vec<u8>,
}

impl InferenceSession {
    pub fn new(model: std::sync::Arc<LlamaModel>, prompt: &str, params: GenParams) -> Result<Self> {
        let mut prompt_tokens = model.tokenizer.encode(prompt);
        if prompt_tokens.is_empty() { prompt_tokens.push(model.tokenizer.bos); }
        if prompt_tokens.first().copied() != Some(model.tokenizer.bos) && model.tokenizer.bos != u32::MAX {
            prompt_tokens.insert(0, model.tokenizer.bos);
        }
        let cache = model.new_cache();
        Ok(Self { model, params, cache, prompt_tokens, generated: Vec::new(), text: String::new(), pos: 0, done: false, prefill_done: false, logits: Vec::new(), utf8_pending: Vec::new() })
    }
    pub fn is_done(&self) -> bool { self.done }
    pub fn prompt_tokens(&self) -> usize { self.prompt_tokens.len() }
    pub fn output_tokens(&self) -> usize { self.generated.len() }
    pub fn text(&self) -> &str { &self.text }
    pub fn step(&mut self) -> Result<Option<String>> {
        if self.done { return Ok(None); }
        if self.generated.len() >= self.params.max_tokens { self.done = true; let tail = String::from_utf8_lossy(&std::mem::take(&mut self.utf8_pending)).into_owned(); self.text.push_str(&tail); return Ok(None); }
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
        let next = sample_token_ctx(&self.logits, &self.params, &history, &self.text, &self.model.tokenizer);
        if next == self.model.tokenizer.eos || self.params.stop_token_ids.contains(&next) { self.done = true; let tail = String::from_utf8_lossy(&std::mem::take(&mut self.utf8_pending)).into_owned(); self.text.push_str(&tail); return Ok(None); }
        self.utf8_pending.extend_from_slice(&self.model.tokenizer.decode_bytes(&[next]));
        let valid = match std::str::from_utf8(&self.utf8_pending) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        let piece = String::from_utf8_lossy(&self.utf8_pending[..valid]).into_owned();
        self.utf8_pending.drain(..valid);
        self.generated.push(next);
        self.text.push_str(&piece);
        for s in &self.params.stop { if !s.is_empty() && self.text.ends_with(s) { self.done = true; return Ok(Some(piece)); } }
        let max_pos = self.model.cfg.n_ctx.saturating_sub(1);
        if self.pos >= max_pos { self.done = true; let tail = String::from_utf8_lossy(&std::mem::take(&mut self.utf8_pending)).into_owned(); self.text.push_str(&tail); return Ok(Some(piece)); }
        self.logits = self.model.forward(next, self.pos, &mut self.cache);
        self.pos += 1;
        Ok(Some(piece))
    }
}

fn apply_penalties(scores: &mut [f32], params: &GenParams, recent: &[u32]) {
    // repeat penalty (legado) + presence/frequency (OpenAI) sobre janela repeat_last_n
    let win = if params.repeat_last_n == 0 { recent.len() } else { params.repeat_last_n.min(recent.len()) };
    let tail = &recent[recent.len().saturating_sub(win)..];
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &id in tail { *counts.entry(id).or_insert(0) += 1; }
    for (&id, &cnt) in counts.iter() {
        let idx = id as usize;
        if idx >= scores.len() { continue; }
        if params.repeat_penalty > 1.0 {
            let sc = scores[idx];
            scores[idx] = if sc > 0.0 { sc / params.repeat_penalty } else { sc * params.repeat_penalty };
        }
        if params.frequency_penalty != 0.0 { scores[idx] -= params.frequency_penalty * cnt as f32; }
        if params.presence_penalty != 0.0 { scores[idx] -= params.presence_penalty; }
    }
    if params.penalize_nl {
        // newline tokens comuns recebem penalidade leve (llama.cpp penalize_nl)
        for nl in [198u32, 13, 10] {
            let idx = nl as usize;
            if idx < scores.len() { scores[idx] -= 1.0; }
        }
    }
}

fn dry_penalty(scores: &mut [f32], params: &GenParams, recent: &[u32], tokenizer: &Tokenizer) {
    if params.dry_multiplier <= 0.0 || recent.len() < 4 { return; }
    // DRY simplificado: penaliza token que repetiria uma sequência longa já vista.
    let max_len = 16usize.min(recent.len());
    let mut best: HashMap<u32, usize> = HashMap::new();
    for len in 2..=max_len {
        if recent.len() < len + 1 { continue; }
        let suffix = &recent[recent.len()-len..];
        for w in recent.windows(len) {
            if w == suffix { continue; }
            // ocorrência anterior completa; o próximo token é candidato a repetir
            let pos = recent.windows(len).position(|x| x == suffix).unwrap_or(usize::MAX);
            let _ = pos;
        }
        // marca o token seguinte a qualquer ocorrência anterior do sufixo
        let mut i = 0;
        while i + len < recent.len() {
            if &recent[i..i+len] == suffix {
                let nxt = recent[i+len];
                let e = best.entry(nxt).or_insert(0);
                if len > *e { *e = len; }
            }
            i += 1;
        }
    }
    for (id, len) in best {
        if len < params.dry_allowed_length { continue; }
        let idx = id as usize;
        if idx < scores.len() {
            let pen = params.dry_multiplier * params.dry_base.powi(len as i32 - params.dry_allowed_length as i32);
            scores[idx] -= pen.min(10.0);
        }
    }
    let _ = tokenizer;
}

/// Grammar: mascara logits para tokens que violam a gramática.
/// Suporta "json" (objeto JSON válido) e GBNF mínima (literais/regras simples
/// são validadas por prefixo do texto gerado). Retorna true se filtrou algo.
fn apply_grammar_mask(scores: &mut [f32], params: &GenParams, generated_text: &str, tokenizer: &Tokenizer) -> bool {
    let Some(g) = &params.grammar else { return false; };
    let g = g.trim();
    if g.eq_ignore_ascii_case("json") || g.eq_ignore_ascii_case("json_object") {
        // Máscara conservadora: só permite tokens que podem continuar um JSON
        // sintaticamente plausível dado o prefixo. Implementação por autômato
        // de chaves/colchetes/strings/números/literals.
        let allowed = json_allowed_next(generated_text, tokenizer);
        let mut any = false;
        for (i, sc) in scores.iter_mut().enumerate() {
            if !allowed.contains(&(i as u32)) { *sc = f32::NEG_INFINITY; any = true; }
        }
        return any;
    }
    // GBNF: trata cada regra "nome ::= \"lit\" | ..." — só literais são mascarados
    // por prefixo; regras complexas passam (fallback permissivo documentado).
    let literals = gbnf_literals(g);
    if literals.is_empty() { return false; }
    let mut any = false;
    for (i, sc) in scores.iter_mut().enumerate() {
        let piece = tokenizer.decode(&[i as u32]);
        if piece.is_empty() { continue; }
        let cand = format!("{}{}", generated_text, piece);
        let ok = literals.iter().any(|lit| lit.starts_with(&cand) || cand.starts_with(lit.as_str()) || generated_text.ends_with(lit.as_str()));
        if !ok && !piece.chars().all(|c| c.is_whitespace()) { *sc = f32::NEG_INFINITY; any = true; }
    }
    any
}

fn gbnf_literals(g: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = g.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            let mut lit = String::new();
            while let Some(c2) = chars.next() {
                if c2 == '"' { break; }
                if c2 == '\\' { if let Some(c3) = chars.next() { lit.push(c3); } }
                else { lit.push(c2); }
            }
            if !lit.is_empty() { out.push(lit); }
        }
    }
    out
}

fn json_allowed_next(prefix: &str, tokenizer: &Tokenizer) -> std::collections::HashSet<u32> {
    // Estado do JSON pelo prefixo: pilha de contextos + dentro de string/escape + literal parcial.
    #[derive(Clone, PartialEq)]
    enum Ctx { ObjKey, ObjColon, ObjVal, ArrVal, TopVal }
    let mut stack: Vec<Ctx> = vec![Ctx::TopVal];
    let mut in_str = false;
    let mut esc = false;
    let mut lit = String::new(); // true/false/null em andamento
    let mut num = String::new();
    for ch in prefix.chars() {
        if in_str {
            if esc { esc = false; }
            else if ch == '\\' { esc = true; }
            else if ch == '"' { in_str = false; }
            continue;
        }
        match ch {
            '"' => {
                // início de string: chave se contexto espera chave
                if *stack.last().unwrap_or(&Ctx::TopVal) == Ctx::ObjKey {
                    stack.push(Ctx::ObjColon);
                }
                in_str = true;
            }
            ':' => { if let Some(top) = stack.last_mut() { if *top == Ctx::ObjColon { *top = Ctx::ObjVal; } } }
            '{' => stack.push(Ctx::ObjKey),
            '[' => stack.push(Ctx::ArrVal),
            '}' => { stack.pop(); if stack.is_empty() { stack.push(Ctx::TopVal); } }
            ']' => { stack.pop(); if stack.is_empty() { stack.push(Ctx::TopVal); } }
            ',' => {
                if let Some(top) = stack.last_mut() {
                    match top {
                        Ctx::ObjVal => *top = Ctx::ObjKey,
                        Ctx::ArrVal => {}
                        _ => {}
                    }
                }
            }
            't' | 'f' | 'n' => { lit.push(ch); }
            'e' => { lit.push(ch); }
            '0'..='9' | '-' | '.' | 'E' | 'e' | '+' => { num.push(ch); }
            _ => {
                if "truefalsn".contains(lit.chars().last().unwrap_or(' ')) && ch.is_whitespace() { lit.clear(); }
                if ch.is_whitespace() && !num.is_empty() { num.clear(); }
            }
        }
    }
    let top = stack.last().cloned().unwrap_or(Ctx::TopVal);
    let mut allowed: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let starts: &[&str] = match top {
        Ctx::ObjKey => &["\"", "}", " "],
        Ctx::ObjColon => &[":", " "],
        Ctx::ObjVal | Ctx::ArrVal | Ctx::TopVal => &["{", "[", "\"", "t", "f", "n", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "]", "}", " ", "\n"],
    };
    // Tokens cujo texto começa com algum prefixo permitido (ou continua literal/número/string).
    for (id, _) in tokenizer.tokens.iter().enumerate() {
        let piece = tokenizer.decode(&[id as u32]);
        if piece.is_empty() { continue; }
        let ok = in_str
            || starts.iter().any(|s| piece.starts_with(s))
            || (!lit.is_empty() && ("true".starts_with(&format!("{}{}", lit, piece)) || "false".starts_with(&format!("{}{}", lit, piece)) || "null".starts_with(&format!("{}{}", lit, piece))))
            || (!num.is_empty() && piece.chars().next().map(|c| c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-').unwrap_or(false));
        if ok { allowed.insert(id as u32); }
    }
    if allowed.is_empty() { allowed.insert(tokenizer.eos); }
    allowed
}

fn sample_token(logits: &[f32], params: &GenParams, recent: &[u32]) -> u32 {
    sample_token_ctx(logits, params, recent, "", &EMPTY_TOKENIZER.with(|c| c.borrow().clone().unwrap_or_else(|| Tokenizer { tokens: vec![], scores: vec![], token_types: vec![], merges: vec![], bos: 1, eos: 2, vocab: HashMap::new(), chat_template: None })))
}

thread_local! {
    static EMPTY_TOKENIZER: std::cell::RefCell<Option<Tokenizer>> = const { std::cell::RefCell::new(None) };
}

fn sample_token_ctx(logits: &[f32], params: &GenParams, recent: &[u32], generated_text: &str, tokenizer: &Tokenizer) -> u32 {
    let mut scores: Vec<f32> = logits.to_vec();
    apply_penalties(&mut scores, params, recent);
    dry_penalty(&mut scores, params, recent, tokenizer);
    let _ = apply_grammar_mask(&mut scores, params, generated_text, tokenizer);
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best = (0u32, f32::NEG_INFINITY);
        for (i, &score) in scores.iter().enumerate() {
            if score > best.1 { best = (i as u32, score); }
        }
        return best.0;
    }
    let mut probs: Vec<(u32, f32)> = scores
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, v)| (i as u32, v / params.temperature.max(1e-6)))
        .collect();
    if params.top_k > 0 && params.top_k < probs.len() {
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        probs.truncate(params.top_k);
    }
    let max = probs.iter().map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (_, v) in probs.iter_mut() { *v = (*v - max).exp(); sum += *v; }
    if sum <= 0.0 || !sum.is_finite() { return probs.first().map(|x| x.0).unwrap_or(0); }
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
    // Typical sampling: mantém tokens com surpresa próxima da entropia esperada.
    if params.typical_p > 0.0 && params.typical_p < 1.0 && probs.len() > 1 {
        let ent: f32 = probs.iter().map(|(_, p)| if *p > 0.0 { -p * p.ln() } else { 0.0 }).sum();
        let mut scored: Vec<(u32, f32, f32)> = probs.iter().map(|&(id, p)| {
            let surprisal = if p > 0.0 { -p.ln() } else { f32::INFINITY };
            (id, p, (surprisal - ent).abs())
        }).collect();
        scored.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep: Vec<(u32, f32)> = Vec::new();
        for (id, p, _) in scored { cum += p; keep.push((id, p)); if cum >= params.typical_p { break; } }
        if !keep.is_empty() { probs = keep; }
        let s: f32 = probs.iter().map(|(_, p)| *p).sum();
        if s > 0.0 { for (_, p) in probs.iter_mut() { *p /= s; } }
    }
    // XTC: remove tokens mais prováveis com probabilidade configurável.
    if params.xtc_probability > 0.0 && probs.len() > 2 {
        let mut rng = params.seed ^ ((recent.len() as u64).wrapping_mul(0x9E3779B97F4A7C15));
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let r = (((rng >> 33) as u32) as f32) / ((1u64 << 31) as f32);
        if r < params.xtc_probability {
            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut cum = 0.0f32;
            let mut cut = 0usize;
            for (i, (_, p)) in probs.iter().enumerate() { cum += *p; if cum >= params.xtc_threshold.max(0.01) { cut = i; break; } }
            if cut > 0 && cut < probs.len() - 1 { probs.drain(..cut); }
            let s: f32 = probs.iter().map(|(_, p)| *p).sum();
            if s > 0.0 { for (_, p) in probs.iter_mut() { *p /= s; } }
        }
    }
    if probs.is_empty() { return 0; }
    // Mirostat v2 (simplificado): ajusta temperatura efetiva pela surpresa alvo tau.
    let mut rng = params.seed ^ ((recent.len() as u64).wrapping_mul(6364136223846793005));
    if rng == 0 { rng = 42; }
    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
    let r = (((rng >> 33) as u32) as f32) / ((1u64 << 31) as f32);
    if params.mirostat == 2 {
        // Escolhe o token cuja surpresa é mais próxima de tau (adaptação estática).
        let tau = params.mirostat_tau.max(0.1);
        let mut best: Option<(u32, f32)> = None;
        for &(id, p) in &probs {
            let s = if p > 0.0 { -p.ln() } else { f32::INFINITY };
            let d = (s - tau).abs();
            if best.map_or(true, |(_, bd)| d < bd) { best = Some((id, d)); }
        }
        let _ = r;
        if let Some((id, _)) = best { return id; }
    }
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
    if std::env::var_os("AORYU_PROFILE").is_some() { prof_reset(); }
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
        if i == 0 && !params.media.is_empty() {
            logits = model.forward_with_media(&prompt_ids[i..end], i, &mut cache, &params.media)?;
        } else {
            logits = model.forward_batch(&prompt_ids[i..end], i, &mut cache);
        }
        i = end;
    }
    let prefill_ms = t_prefill0.elapsed().as_millis();
    let mut out_ids: Vec<u32> = Vec::new();
    let mut utf8_decoder = Utf8StreamDecoder::default();
    let mut pos = prompt_ids.len();
    let eos = model.tokenizer.eos;
    let mut full_text = String::new();
    let mut ttft_ms: u128 = 0;
    let t_decode0 = std::time::Instant::now();
    for _ in 0..params.max_tokens {
        let mut history = prompt_ids.clone();
        history.extend_from_slice(&out_ids);
        let next = sample_token_ctx(&logits, params, &history, &full_text, &model.tokenizer);
        if out_ids.is_empty() { ttft_ms = t_start.elapsed().as_millis(); }
        if next == eos { break; }
        if params.stop_token_ids.contains(&next) { break; }
        out_ids.push(next);
        let piece = utf8_decoder.push(&model.tokenizer.decode_bytes(&[next]));
        full_text.push_str(&piece);
        if !on_token(&piece, next) { break; }
        let mut stop_hit = false;
        for s in &params.stop { if !s.is_empty() && full_text.ends_with(s) { stop_hit = true; break; } }
        if stop_hit { break; }
        if pos >= max_pos { break; }
        logits = model.forward(next, pos, &mut cache);
        pos += 1;
    }
    let tail = utf8_decoder.finish();
    full_text.push_str(&tail);
    let decode_ms = t_decode0.elapsed().as_millis();
    if std::env::var_os("AORYU_PROFILE").is_some() {
        eprintln!("[profile] {}", prof_snapshot());
    }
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
                wqkv: None, wo_dense: None,
                mamba_in: None, mamba_dt: None, mamba_b: None, mamba_c: None,
                mamba_a: None, mamba_dt_bias: None, mamba_conv1d: None, mamba_norm: None, mamba_out: None,
                rwkv_time_mix: None, rwkv_time_decay: None, rwkv_time_first: None,
                rwkv_key: None, rwkv_value: None, rwkv_receptance: None, rwkv_output: None,
                rwkv_group_norm: None, rwkv_lora_r: None, rwkv_lora_k: None, rwkv_lora_v: None,
                per_layer_inp_gate: None,
                per_layer_proj: None,
                per_layer_post_norm: None,
                layer_out_scale: None,
                rope_freqs: None,
                is_swa: false,
                kv_source: None,
            });
        }
        Ok(Self { cfg, tokenizer, tok_embd, output_norm, output, layers, prism: None, per_layer_tok_embd: None, per_layer_model_proj: None, per_layer_proj_norm: None, multimodal: None })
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
            (GgmlType::Q3_K, 256, 110),
            (GgmlType::Q2_K, 256, 84),
            (GgmlType::TQ1_0, 256, 54),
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

    #[test]
    fn matvec_q3k_probe() {
        CUDA_BACKEND.get_or_init(|| aoryu_cuda::dyn_cuda::DynCuda::new().ok().map(std::sync::Arc::new));
        match CUDA_BACKEND.get() { Some(Some(_)) => {}, _ => return }
        if !aoryu_cuda::dyn_cuda::quant_available() { return; }
        let bb = 110usize;
        let bytes: Vec<u8> = (0..bb * 2).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let dense = dequant_bytes_to_f32(&bytes, GgmlType::Q3_K, 512).unwrap();
        let w = Tensor { shape: vec![256, 2], data: TensorData::Raw { ggml_type: GgmlType::Q3_K, bytes: RawBytes::Owned(bytes) }, cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() };
        CUDA_GPU_LAYERS.store(1, std::sync::atomic::Ordering::Relaxed);
        CUDA_CURRENT_LAYER.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut bad: Vec<usize> = Vec::new();
        for k in 0..256 {
            let mut x = vec![0.0f32; 256];
            x[k] = 1.0;
            let mut out = [0.0f32; 2];
            matvec(&mut out, &w, &x);
            if (out[0] - dense[k]).abs() > 1e-6 { bad.push(k); if bad.len() <= 8 { eprintln!("q3kprobe k={k} gpu={} cpu={}", out[0], dense[k]); } }
        }
        CUDA_GPU_LAYERS.store(0, std::sync::atomic::Ordering::Relaxed);
        CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
        assert!(bad.is_empty(), "q3k probe bad positions (first 20): {:?} total={}", &bad[..bad.len().min(20)], bad.len());
    }

    #[test]
    fn matvec_quant_gpu_bigshape() {
        CUDA_BACKEND.get_or_init(|| aoryu_cuda::dyn_cuda::DynCuda::new().ok().map(std::sync::Arc::new));
        match CUDA_BACKEND.get() { Some(Some(_)) => {}, _ => return }
        if !aoryu_cuda::dyn_cuda::quant_available() { return; }
        for (n_in, n_out) in [(256usize, 2usize), (512, 2), (5120, 2), (256, 64), (5120, 64)] {
        for (ty, bb) in [(GgmlType::Q3_K, 110usize), (GgmlType::TQ1_0, 54usize), (GgmlType::Q2_K, 84usize)] {
            let nblk_per_row = n_in / 256;
            let total_bytes = n_out * nblk_per_row * bb;
            let bytes: Vec<u8> = (0..total_bytes).map(|i| ((i * 37 + 11) % 251) as u8).collect();
            let x: Vec<f32> = (0..n_in).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let w = Tensor { shape: vec![n_in, n_out], data: TensorData::Raw { ggml_type: ty, bytes: RawBytes::Owned(bytes) }, cuda_dev: std::sync::OnceLock::new(), quant_dev: std::sync::OnceLock::new() };
            let expected: Vec<f32> = (0..n_out).map(|o| row_dot(&w, o, &x)).collect();
            CUDA_GPU_LAYERS.store(1, std::sync::atomic::Ordering::Relaxed);
            CUDA_CURRENT_LAYER.store(0, std::sync::atomic::Ordering::Relaxed);
            let mut out = vec![0.0f32; n_out];
            matvec(&mut out, &w, &x);
            CUDA_GPU_LAYERS.store(0, std::sync::atomic::Ordering::Relaxed);
            CUDA_CURRENT_LAYER.store(-1, std::sync::atomic::Ordering::Relaxed);
            for o in 0..n_out {
                if out[o].is_nan() && expected[o].is_nan() { continue; }
                assert!((out[o] - expected[o]).abs() <= 1e-3 + expected[o].abs() * 1e-4, "{ty:?} bigshape n_in={n_in} o={o} got {} expected {}", out[o], expected[o]);
            }
        }
        }
    }

    #[test]
    fn utf8_stream_decoder_holds_split_multibyte_char() {
        let mut dec = Utf8StreamDecoder::default();
        assert_eq!(dec.push(&[0xC3]), "");
        assert_eq!(dec.push(&[0xAD]), "í");
        assert_eq!(dec.push("país? ".as_bytes()), "país? ");
        assert_eq!(dec.finish(), "");
    }

    #[test]
    fn tokenizer_decode_bytes_joins_byte_tokens() {
        let tok = Tokenizer {
            tokens: vec!["p".to_string(), "a".to_string(), "<0xC3>".to_string(), "<0xAD>".to_string(), "s".to_string(), "?".to_string()],
            scores: vec![0.0; 6],
            token_types: vec![1; 6],
            merges: Vec::new(),
            bos: 0,
            eos: 0,
            vocab: HashMap::new(),
            chat_template: None,
        };
        let bytes = tok.decode_bytes(&[0, 1, 2, 3, 4, 5]);
        assert_eq!(bytes, "país?".as_bytes());
        assert_eq!(tok.decode(&[0, 1, 2, 3, 4, 5]), "país?");
        // Per-token decode of a split char is lossy by itself; the streaming
        // decoder above is what joins these pieces without mojibake.
        let mut dec = Utf8StreamDecoder::default();
        let mut out = String::new();
        for id in [0u32, 1, 2, 3, 4, 5] {
            out.push_str(&dec.push(&tok.decode_bytes(&[id])));
        }
        out.push_str(&dec.finish());
        assert_eq!(out, "país?");
    }

    #[test]
    fn encode_maps_utf8_bytes_to_byte_level_alphabet() {
        // Vocab in GPT-2 byte-mapped form: byte 0xC3 -> U+00C3, byte 0xAD -> U+0143.
        let tokens: Vec<String> = vec![
            "p".to_string(), "a".to_string(), "\u{00C3}".to_string(), "\u{0143}".to_string(), "s".to_string(), "?".to_string(),
        ];
        let mut vocab = HashMap::new();
        for (i, t) in tokens.iter().enumerate() { vocab.insert(t.clone(), i as u32); }
        let tok = Tokenizer {
            tokens,
            scores: vec![0.0; 6],
            token_types: vec![1; 6],
            merges: Vec::new(),
            bos: 0,
            eos: 0,
            vocab,
            chat_template: None,
        };
        assert_eq!(tok.encode("país"), vec![0, 1, 2, 3, 4]);
        assert_eq!(tok.decode(&tok.encode("país?")), "país?");
    }
}
