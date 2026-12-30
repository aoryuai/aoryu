//! Quantização e escrita GGUF nativas do AORYU (sem llama.cpp).
//!
//! Inverso de [`crate::quant`]: escreve blocos Q4_K/Q6_K/Q8_0/Q4_0 cujos
//! layouts são exatamente os que `dequant_*_block` lê, e serializa um GGUF
//! v3 completo (metadados + tensores). Entrada típica: GGUF F16/F32 gerado
//! pelo pipeline de treino do AORYU (`aoryu-train/`).

use crate::gguf::{GgufFile, MetaValue, TensorInfo, TensorType, DEFAULT_ALIGNMENT};
use aoryu_core::{AoryuError, Result};
use std::collections::HashMap;
use std::path::Path;

// ---------------------------------------------------------------------------
// f32 -> f16 (round-to-nearest)
// ---------------------------------------------------------------------------

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | ((mant >> 13) as u16); // inf/nan
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        // subnormal f16 (escalas Q4_K/Q6_K frequentemente caem aqui!)
        if v == 0.0 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = (14 - e) as u32;
        if shift > 24 {
            return sign;
        }
        let mut r = m >> shift;
        let rem = if shift >= 32 {
            m
        } else {
            m & ((1u32 << shift) - 1)
        };
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | (r as u16);
    }
    // normal: round-to-nearest-even nos 13 bits descartados
    let mut m = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && m & 1 == 1) {
        m += 1;
        if m > 0x3FF {
            return sign | (((e + 1) as u32) << 10) as u16;
        }
    }
    sign | (((e as u32) << 10) | m) as u16
}

fn w_f16(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
}

// ---------------------------------------------------------------------------
// Q4_K (superbloco de 256: d, dmin, 12B de escalas/mins 6-bit, 128B de códigos)
// ---------------------------------------------------------------------------

fn pack_scales_q4k(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for k in 0..4 {
        q[k] = (sc[k] & 0x3F) | (((sc[k + 4] >> 4) & 0x3) << 6);
        q[k + 4] = (mn[k] & 0x3F) | (((mn[k + 4] >> 4) & 0x3) << 6);
        q[k + 8] = (sc[k + 4] & 0x0F) | ((mn[k + 4] & 0x0F) << 4);
    }
    q
}

/// Quantiza um superbloco de 256 valores para Q4_K (144 bytes anexados).
/// Busca um fator de encolhimento de escala (1.0/0.95/0.9/0.85) que minimiza
/// o MSE de reconstrução do superbloco inteiro.
fn quant_block_q4k(vals: &[f32], out: &mut Vec<u8>) {
    debug_assert_eq!(vals.len(), 256);
    let mut best: Option<(f32, [u8; 8], [u8; 8], f32, f32, [u8; 256])> = None;
    for &shrink in &[1.0f32, 0.95, 0.9, 0.85] {
        let mut sc_f = [0f32; 8];
        let mut mn_f = [0f32; 8];
        for j in 0..8 {
            let sub = &vals[j * 32..(j + 1) * 32];
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in sub {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            // reconstrução: valor = scale*code - min', com min' >= 0
            let eff_lo = lo.min(0.0);
            mn_f[j] = -eff_lo;
            sc_f[j] = ((hi - eff_lo) / 15.0) * shrink;
        }
        let max_sc = sc_f.iter().copied().fold(0f32, f32::max);
        let max_mn = mn_f.iter().copied().fold(0f32, f32::max);
        // usa os valores JA arredondados em f16 (sao os que serao gravados)
        let d = crate::quant::f16_to_f32(f32_to_f16_bits(max_sc / 63.0));
        let dmin = crate::quant::f16_to_f32(f32_to_f16_bits(max_mn / 63.0));
        let (mut sc_i, mut mn_i) = ([0u8; 8], [0u8; 8]);
        let mut codes = [0u8; 256];
        let mut mse = 0f32;
        for j in 0..8 {
            sc_i[j] = if d > 0.0 {
                ((sc_f[j] / d).round() as i32).clamp(0, 63) as u8
            } else {
                0
            };
            mn_i[j] = if dmin > 0.0 {
                ((mn_f[j] / dmin).round() as i32).clamp(0, 63) as u8
            } else {
                0
            };
            let scale = d * sc_i[j] as f32;
            let off = dmin * mn_i[j] as f32;
            for l in 0..32 {
                let v = vals[j * 32 + l];
                let c = if scale > 0.0 {
                    (((v + off) / scale).round() as i32).clamp(0, 15) as u8
                } else {
                    0
                };
                codes[j * 32 + l] = c;
                let rec = scale * c as f32 - off;
                mse += (rec - v) * (rec - v);
            }
        }
        if best.as_ref().map_or(true, |(m, ..)| mse < *m) {
            best = Some((mse, sc_i, mn_i, d, dmin, codes));
        }
    }
    let (_, sc_i, mn_i, d, dmin, codes) = best.unwrap();
    w_f16(out, d);
    w_f16(out, dmin);
    out.extend_from_slice(&pack_scales_q4k(&sc_i, &mn_i));
    // códigos: chunk c cobre 64 valores (sub-blocos 2c e 2c+1)
    let base = out.len();
    out.resize(base + 128, 0);
    for c in 0..4 {
        for l in 0..32 {
            out[base + c * 32 + l] = codes[c * 64 + l] | (codes[c * 64 + 32 + l] << 4);
        }
    }
}

// ---------------------------------------------------------------------------
// Q6_K (superbloco de 256: ql[128], qh[64], sc[16] i8, d f16)
// ---------------------------------------------------------------------------

fn quant_block_q6k(vals: &[f32], out: &mut Vec<u8>) {
    debug_assert_eq!(vals.len(), 256);
    let mut sub_max = [0f32; 16];
    let mut amax = 0f32;
    for s in 0..16 {
        for &v in &vals[s * 16..(s + 1) * 16] {
            sub_max[s] = sub_max[s].max(v.abs());
        }
        amax = amax.max(sub_max[s]);
    }
    let mut codes = [32u8; 256]; // 0..63, valor = d*sc*(code-32)
    let mut sc_i = [0i8; 16];
    // d efetivo = valor que sera gravado em f16
    let d = if amax > 0.0 {
        crate::quant::f16_to_f32(f32_to_f16_bits(amax / (31.0 * 127.0)))
    } else {
        0.0
    };
    if d > 0.0 {
        for s in 0..16 {
            sc_i[s] = ((sub_max[s] / (d * 31.0)).round() as i32).clamp(0, 127) as i8;
            let e = d * sc_i[s] as f32;
            for l in 0..16 {
                codes[s * 16 + l] = if e > 0.0 {
                    (((vals[s * 16 + l] / e).round() as i32) + 32).clamp(0, 63) as u8
                } else {
                    32
                };
            }
        }
    }
    let base = out.len();
    out.resize(base + 210, 0);
    for p in 0..256 {
        let h = p / 128;
        let y = p % 128;
        let l = y % 32;
        let quad = y / 32;
        let ql_idx = base + h * 64 + (quad % 2) * 32 + l;
        let qh_idx = base + 128 + h * 32 + l;
        let shift = quad * 2;
        let code = codes[p];
        if quad < 2 {
            out[ql_idx] |= code & 0x0F;
        } else {
            out[ql_idx] |= (code & 0x0F) << 4;
        }
        out[qh_idx] |= ((code >> 4) & 0x3) << shift;
    }
    for s in 0..16 {
        out[base + 192 + s] = sc_i[s] as u8;
    }
    w_f16_at(out, base + 208, d);
}

fn w_f16_at(out: &mut [u8], at: usize, v: f32) {
    out[at..at + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
}

// ---------------------------------------------------------------------------
// Q8_0 / Q4_0 (blocos de 32)
// ---------------------------------------------------------------------------

fn quant_block_q8_0(vals: &[f32], out: &mut Vec<u8>) {
    debug_assert_eq!(vals.len(), 32);
    let amax = vals.iter().fold(0f32, |a, v| a.max(v.abs()));
    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    w_f16(out, d);
    for &v in vals {
        let c = if d > 0.0 {
            ((v / d).round() as i32).clamp(-127, 127)
        } else {
            0
        };
        out.push(c as i8 as u8);
    }
}

fn quant_block_q4_0(vals: &[f32], out: &mut Vec<u8>) {
    debug_assert_eq!(vals.len(), 32);
    let amax = vals.iter().fold(0f32, |a, v| a.max(v.abs()));
    let d = if amax > 0.0 { amax / 8.0 } else { 0.0 };
    w_f16(out, d);
    for i in 0..16 {
        let c0 = if d > 0.0 {
            (((vals[i] / d).round() as i32) + 8).clamp(0, 15) as u8
        } else {
            8
        };
        let c1 = if d > 0.0 {
            (((vals[i + 16] / d).round() as i32) + 8).clamp(0, 15) as u8
        } else {
            8
        };
        out.push(c0 | (c1 << 4));
    }
}

/// Anexa os bytes quantizados de uma linha ao destino.
pub fn quantize_row(ty: TensorType, vals: &[f32], out: &mut Vec<u8>) -> Result<()> {
    match ty {
        TensorType::Q4_K => {
            if vals.len() % 256 != 0 {
                return Err(AoryuError::other(format!(
                    "Q4_K exige linha múltipla de 256 (veio {})",
                    vals.len()
                )));
            }
            for blk in vals.chunks(256) {
                quant_block_q4k(blk, out);
            }
        }
        TensorType::Q6_K => {
            if vals.len() % 256 != 0 {
                return Err(AoryuError::other(format!(
                    "Q6_K exige linha múltipla de 256 (veio {})",
                    vals.len()
                )));
            }
            for blk in vals.chunks(256) {
                quant_block_q6k(blk, out);
            }
        }
        TensorType::Q8_0 => {
            if vals.len() % 32 != 0 {
                return Err(AoryuError::other(format!(
                    "Q8_0 exige linha múltipla de 32 (veio {})",
                    vals.len()
                )));
            }
            for blk in vals.chunks(32) {
                quant_block_q8_0(blk, out);
            }
        }
        TensorType::Q4_0 => {
            if vals.len() % 32 != 0 {
                return Err(AoryuError::other(format!(
                    "Q4_0 exige linha múltipla de 32 (veio {})",
                    vals.len()
                )));
            }
            for blk in vals.chunks(32) {
                quant_block_q4_0(blk, out);
            }
        }
        TensorType::F32 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        TensorType::F16 => {
            for &v in vals {
                w_f16(out, v);
            }
        }
        other => {
            return Err(AoryuError::other(format!(
                "quantize_row: tipo de saída {} não suportado (use Q4_K/Q6_K/Q8_0/Q4_0/F16/F32)",
                other.name()
            )))
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Escritor GGUF v3
// ---------------------------------------------------------------------------

pub struct OutTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: TensorType,
    pub data: Vec<u8>,
}

fn ty_to_u32(ty: TensorType) -> u32 {
    match ty {
        TensorType::F32 => 0,
        TensorType::F16 => 1,
        TensorType::Q4_0 => 2,
        TensorType::Q4_1 => 3,
        TensorType::Q5_0 => 6,
        TensorType::Q5_1 => 7,
        TensorType::Q8_0 => 8,
        TensorType::Q2_K => 10,
        TensorType::Q3_K => 11,
        TensorType::Q4_K => 12,
        TensorType::Q5_K => 13,
        TensorType::Q6_K => 14,
        TensorType::Q8_K => 15,
        TensorType::I8 => 24,
        TensorType::I16 => 25,
        TensorType::I32 => 26,
        TensorType::I64 => 27,
        TensorType::F64 => 28,
        TensorType::BF16 => 30,
        TensorType::IQ2_XXS => 16,
        TensorType::IQ4_NL => 20,
        TensorType::Other(v) => v,
    }
}

fn w_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn w_meta_value(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::Uint(x) if *x <= u32::MAX as u64 => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(*x as u32).to_le_bytes());
        }
        MetaValue::Uint(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Int(x) if *x >= i32::MIN as i64 && *x <= i32::MAX as i64 => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(*x as i32).to_le_bytes());
        }
        MetaValue::Int(x) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Float(x) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(if *x { 1 } else { 0 });
        }
        MetaValue::String(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            w_str(out, s);
        }
        MetaValue::Array(items) => {
            let elem_ty = match items.first() {
                Some(MetaValue::Uint(_)) => {
                    if items.iter().any(|i| matches!(i, MetaValue::Uint(v) if *v > u32::MAX as u64)) { 10u32 } else { 4u32 }
                }
                Some(MetaValue::Int(_)) => {
                    if items.iter().any(|i| matches!(i, MetaValue::Int(v) if *v < i32::MIN as i64 || *v > i32::MAX as i64)) { 11u32 } else { 5u32 }
                }
                Some(MetaValue::Float(_)) => 12u32,
                Some(MetaValue::Bool(_)) => 7u32,
                _ => 8u32,
            };
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&elem_ty.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                w_meta_scalar(out, it);
            }
        }
    }
}

// Escreve um escalar SEM o código de tipo (conteúdo de array).
fn w_meta_scalar(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::Uint(x) => {
            if *x <= u32::MAX as u64 {
                out.extend_from_slice(&(*x as u32).to_le_bytes())
            } else {
                out.extend_from_slice(&x.to_le_bytes())
            }
        }
        MetaValue::Int(x) => {
            if *x >= i32::MIN as i64 && *x <= i32::MAX as i64 {
                out.extend_from_slice(&(*x as i32).to_le_bytes())
            } else {
                out.extend_from_slice(&x.to_le_bytes())
            }
        }
        MetaValue::Float(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Bool(x) => out.push(if *x { 1 } else { 0 }),
        MetaValue::String(s) => w_str(out, s),
        MetaValue::Array(_) => {}
    }
}

fn align_up(pos: usize, align: usize) -> usize {
    if align <= 1 {
        pos
    } else {
        (pos + align - 1) / align * align
    }
}

/// Serializa um GGUF v3 completo em memória.
pub fn gguf_to_bytes(
    metadata: &HashMap<String, MetaValue>,
    tensors: &[OutTensor],
    alignment: usize,
) -> Vec<u8> {
    // offsets relativos de dados (alinhados), calculados antes do header
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut blob: Vec<u8> = Vec::new();
    for t in tensors {
        let pad = align_up(blob.len(), alignment).saturating_sub(blob.len());
        blob.resize(blob.len() + pad, 0);
        rel_offsets.push(blob.len() as u64);
        blob.extend_from_slice(&t.data);
    }
    let mut keys: Vec<&String> = metadata.keys().collect();
    keys.sort();
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(keys.len() as u64).to_le_bytes());
    for k in keys {
        w_str(&mut out, k);
        w_meta_value(&mut out, &metadata[k]);
    }
    for (i, t) in tensors.iter().enumerate() {
        w_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty_to_u32(t.ty).to_le_bytes());
        out.extend_from_slice(&rel_offsets[i].to_le_bytes());
    }
    let data_start = align_up(out.len(), alignment);
    out.resize(data_start, 0);
    out.extend_from_slice(&blob);
    out
}

// ---------------------------------------------------------------------------
// Quantização de um GGUF inteiro
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizeKind {
    Q4K,
    Q6K,
    Q4KMix,
    Q8_0,
    Q4_0,
}

impl QuantizeKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "q4_k" | "q4k" => Some(Self::Q4K),
            "q6_k" | "q6k" => Some(Self::Q6K),
            "q4_k_m" | "q4km" | "q4_k_mix" => Some(Self::Q4KMix),
            "q8_0" | "q8" => Some(Self::Q8_0),
            "q4_0" => Some(Self::Q4_0),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
            Self::Q4KMix => "Q4_K_M (misto)",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
        }
    }
    fn file_type(&self) -> u64 {
        match self {
            // enum ggml_ftype (verificado em gguf-py: LlamaFileType)
            Self::Q4K => 14,    // MOSTLY_Q4_K_S
            Self::Q4KMix => 15, // MOSTLY_Q4_K_M
            Self::Q6K => 18,    // MOSTLY_Q6_K
            Self::Q8_0 => 7,    // MOSTLY_Q8_0
            Self::Q4_0 => 2,    // MOSTLY_Q4_0
        }
    }
    fn base_type(&self) -> TensorType {
        match self {
            Self::Q4K | Self::Q4KMix => TensorType::Q4_K,
            Self::Q6K => TensorType::Q6_K,
            Self::Q8_0 => TensorType::Q8_0,
            Self::Q4_0 => TensorType::Q4_0,
        }
    }
    fn type_for(&self, name: &str, cols: usize) -> TensorType {
        let base = self.base_type();
        let fits = |ty: TensorType| -> bool {
            match ty.block_layout() {
                Some((be, _)) => cols % be == 0,
                None => false,
            }
        };
        if self == &Self::Q4KMix && fits(TensorType::Q6_K) {
            // Receita Q4_K_M clássica: embedding, saída e atenção em Q6_K.
            if name == "token_embd.weight"
                || name == "output.weight"
                || name.ends_with(".attn_v.weight")
                || name.ends_with(".attn_output.weight")
            {
                return TensorType::Q6_K;
            }
        }
        if fits(base) {
            base
        } else if fits(TensorType::Q8_0) {
            TensorType::Q8_0
        } else if fits(TensorType::Q4_0) {
            TensorType::Q4_0
        } else {
            TensorType::F16
        }
    }
}

#[derive(Debug, Default)]
pub struct QuantizeReport {
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub total_params: u64,
    pub by_out_type: HashMap<String, (usize, u64)>, // tipo -> (nº tensores, elementos)
}

fn tensor_values_f32(g: &GgufFile, t: &TensorInfo) -> Result<Vec<f32>> {
    let cols = if t.dims.len() >= 2 {
        t.cols()
    } else {
        t.n_elements as usize
    };
    let rows = if t.dims.len() >= 2 { t.rows() } else { 1 };
    if cols == 0 || rows == 0 {
        return Ok(Vec::new());
    }
    let row_bytes = t.ty.row_byte_len(cols).ok_or_else(|| {
        AoryuError::other(format!(
            "tensor '{}': {} não alinha em {cols} colunas",
            t.name,
            t.ty.name()
        ))
    })?;
    let data = &g.data[t.offset..t.offset + t.byte_size];
    let mut vals = vec![0f32; cols * rows];
    for r in 0..rows {
        crate::quant::dequant_row(
            t.ty,
            &data[r * row_bytes..(r + 1) * row_bytes],
            cols,
            &mut vals[r * cols..(r + 1) * cols],
        )
        .map_err(|e| AoryuError::other(format!("tensor '{}': {e}", t.name)))?;
    }
    Ok(vals)
}

/// Lê `input` (F16/F32, ou qualquer tipo que o engine desquantiza), quantiza
/// com `kind` e escreve o GGUF resultante em `output`.
pub fn quantize_gguf(input: &Path, output: &Path, kind: QuantizeKind) -> Result<QuantizeReport> {
    let g = GgufFile::open(input)?;
    let alignment = g
        .metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .filter(|&v| v > 0 && v <= 1 << 20)
        .unwrap_or(DEFAULT_ALIGNMENT);
    let mut metadata = g.metadata.clone();
    metadata.insert(
        "general.file_type".into(),
        MetaValue::Uint(kind.file_type()),
    );
    metadata.insert(
        "aoryu.quantization".into(),
        MetaValue::String(format!("{} (aoryu-engine quantize)", kind.label())),
    );
    metadata.insert(
        "general.quantized_by".into(),
        MetaValue::String("AORYU".into()),
    );
    metadata.retain(|k, _| !k.starts_with("quantize.imatrix."));

    let mut report = QuantizeReport {
        input_bytes: g.data.len(),
        ..Default::default()
    };
    let mut out_tensors: Vec<OutTensor> = Vec::with_capacity(g.tensors.len());
    for t in &g.tensors {
        report.total_params += t.n_elements;
        let is_2d = t.dims.len() >= 2 && t.cols() > 0;
        let keep = !is_2d || t.ty == TensorType::BF16 || !crate::quant::is_supported(t.ty);
        let (out_ty, data) = if keep {
            // 1D (norms/bias) -> F32; tipos não suportados copiam cru.
            if crate::quant::is_supported(t.ty) {
                let vals = tensor_values_f32(&g, t)?;
                let mut d = Vec::with_capacity(vals.len() * 4);
                quantize_row(TensorType::F32, &vals, &mut d)?;
                (TensorType::F32, d)
            } else {
                (t.ty, g.data[t.offset..t.offset + t.byte_size].to_vec())
            }
        } else {
            let vals = tensor_values_f32(&g, t)?;
            let oty = kind.type_for(&t.name, t.cols());
            let mut d = Vec::new();
            for row in vals.chunks(t.cols()) {
                quantize_row(oty, row, &mut d)?;
            }
            (oty, d)
        };
        let e = report.by_out_type.entry(out_ty.name()).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.n_elements;
        out_tensors.push(OutTensor {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ty: out_ty,
            data,
        });
    }
    let bytes = gguf_to_bytes(&metadata, &out_tensors, alignment);
    std::fs::write(output, &bytes)
        .map_err(|e| AoryuError::other(format!("falha ao escrever {}: {e}", output.display())))?;
    report.output_bytes = bytes.len();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequant_row;

    fn test_vals(n: usize) -> Vec<f32> {
        // pseudo-valores determinísticos em ~[-1, 1]
        (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2654435761) >> 8) as f32 / 16777216.0;
                (x - 0.5) * 2.0 + ((i % 7) as f32 - 3.0) * 0.01
            })
            .collect()
    }

    fn roundtrip_mse(ty: TensorType, vals: &[f32]) -> f32 {
        let mut enc = Vec::new();
        quantize_row(ty, vals, &mut enc).unwrap();
        let mut dec = vec![0f32; vals.len()];
        dequant_row(ty, &enc, vals.len(), &mut dec).unwrap();
        vals.iter()
            .zip(&dec)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / vals.len() as f32
    }

    #[test]
    fn q4k_roundtrip_quality() {
        let v = test_vals(256 * 4);
        let mse = roundtrip_mse(TensorType::Q4_K, &v);
        // Q4_K em dados ~uniformes: MSE deve ficar bem abaixo da variância (~0.33)
        assert!(mse < 0.01, "Q4_K MSE alto demais: {mse}");
    }

    #[test]
    fn q6k_roundtrip_better_than_q4k() {
        let v = test_vals(256 * 4);
        let m4 = roundtrip_mse(TensorType::Q4_K, &v);
        let m6 = roundtrip_mse(TensorType::Q6_K, &v);
        assert!(m6 < m4, "Q6_K ({m6}) deveria ser melhor que Q4_K ({m4})");
        assert!(m6 < 0.001, "Q6_K MSE alto demais: {m6}");
    }

    #[test]
    fn small_scale_subnormal_d() {
        // pesos pequenos: d/dmin caem na faixa subnormal do f16
        let v: Vec<f32> = (0..256)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 8) as f32 / 16777216.0 - 0.5) * 0.01)
            .collect();
        let var = v.iter().map(|x| x * x).sum::<f32>() / 256.0;
        let rel4 = roundtrip_mse(TensorType::Q4_K, &v) / var;
        let rel6 = roundtrip_mse(TensorType::Q6_K, &v) / var;
        assert!(rel4 < 0.05, "Q4_K escala pequena relMSE={rel4}");
        assert!(rel6 < 0.01, "Q6_K escala pequena relMSE={rel6}");
    }

    #[test]
    fn q8_0_and_q4_0_roundtrip() {
        let v = test_vals(32 * 8);
        assert!(roundtrip_mse(TensorType::Q8_0, &v) < 1e-4);
        assert!(roundtrip_mse(TensorType::Q4_0, &v) < 0.02);
    }

    #[test]
    fn writer_roundtrip_parses_back() {
        let mut meta = HashMap::new();
        meta.insert(
            "general.architecture".into(),
            MetaValue::String("qwen2".into()),
        );
        meta.insert("qwen2.block_count".into(), MetaValue::Uint(2));
        meta.insert("general.file_type".into(), MetaValue::Uint(15));
        meta.insert(
            "tokenizer.ggml.tokens".into(),
            MetaValue::Array(vec![
                MetaValue::String("a".into()),
                MetaValue::String("b".into()),
            ]),
        );
        meta.insert(
            "tokenizer.ggml.scores".into(),
            MetaValue::Array(vec![MetaValue::Float(0.5), MetaValue::Float(-1.25)]),
        );
        meta.insert(
            "tokenizer.ggml.token_type".into(),
            MetaValue::Array(vec![MetaValue::Uint(1), MetaValue::Uint(2)]),
        );
        let vals = test_vals(256);
        let mut enc = Vec::new();
        quantize_row(TensorType::Q4_K, &vals, &mut enc).unwrap();
        let tensors = vec![
            OutTensor {
                name: "token_embd.weight".into(),
                dims: vec![256, 4],
                ty: TensorType::Q4_K,
                data: enc,
            },
            OutTensor {
                name: "blk.0.attn_norm.weight".into(),
                dims: vec![256],
                ty: TensorType::F32,
                data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
        ];
        let bytes = gguf_to_bytes(&meta, &tensors, 32);
        let g = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(g.meta_str("general.architecture"), Some("qwen2"));
        assert_eq!(g.meta_u64("qwen2.block_count"), Some(2));
        match &g.metadata["tokenizer.ggml.scores"] {
            MetaValue::Array(v) => assert_eq!(v[0].as_f64(), Some(0.5)),
            other => panic!("scores deveria ser Array, veio {other:?}"),
        }
        assert_eq!(
            g.metadata["tokenizer.ggml.tokens"]
                .as_strings()
                .unwrap()
                .len(),
            2
        );
        let t = g.tensor("token_embd.weight").unwrap();
        assert_eq!(t.ty, TensorType::Q4_K);
        assert_eq!(t.dims, vec![256, 4]);
        assert_eq!(g.tensor_data("token_embd.weight").unwrap().len(), 144 * 4);
    }

    #[test]
    fn scales_pack_roundtrip_via_dequant() {
        // sub-bloco 0 com escala 63 e min 10, sub-bloco 4 com escala 33 e min 61
        let mut vals = vec![0f32; 256];
        for i in 0..32 {
            vals[i] = -0.2 + i as f32 * 0.02; // sub 0: ~[-0.2, 0.42]
        }
        for i in 128..160 {
            vals[i] = -0.9 + (i - 128) as f32 * 0.05; // sub 4
        }
        let mut enc = Vec::new();
        quantize_row(TensorType::Q4_K, &vals, &mut enc).unwrap();
        let mut dec = vec![0f32; 256];
        dequant_row(TensorType::Q4_K, &enc, 256, &mut dec).unwrap();
        for i in 0..32 {
            assert!(
                (dec[i] - vals[i]).abs() < 0.08,
                "sub0 i={i} dec={} v={}",
                dec[i],
                vals[i]
            );
        }
        for i in 128..160 {
            assert!(
                (dec[i] - vals[i]).abs() < 0.12,
                "sub4 i={i} dec={} v={}",
                dec[i],
                vals[i]
            );
        }
    }
}
