//! GGUF v3 reader (mmap, no ggml dependency).
//!
//! Rust port of the core of `engine/include/AORYU/artifact/gguf_reader.hpp`.
//!
//! Scope of this first slice:
//! - GGUF v3 header/metadata/tensor directory
//! - metadata value types including arrays
//! - tensor lookup and payload bounds checks
//! - mmap-backed file access
//! - dequant helpers for CPU kernels (Q2_0/Q4_K/Q4_0/Q8_0/Q5_K)
//!
//! Not yet ported (next slices): split-model merge, arch-specific guards,
//! Qwen4 merged-tensor rewriting, input_scale companion lookup.

use aoryu_types::{AoryuError, GgmlType, Result};
use memmap2::Mmap;
pub use memmap2::Mmap as GgufMmap;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub mod safetensors;
pub mod iq_dequant;
pub use safetensors::SafetensorsFile;

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 { return f32::from_bits(sign << 31); }
        // subnormal
        let mut e = 127 - 15 + 1;
        let mut m = mant;
        while (m & 0x400) == 0 { m <<= 1; e -= 1; }
        m &= 0x3ff;
        return f32::from_bits((sign << 31) | (e << 23) | (m << 13));
    }
    if exp == 31 {
        let m = if mant == 0 { 0 } else { mant << 13 | 0x400000 };
        return f32::from_bits((sign << 31) | (0xff << 23) | m);
    }
    let e = exp + (127 - 15);
    f32::from_bits((sign << 31) | (e << 23) | (mant << 13))
}

pub fn read_f16(data: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([data[0], data[1]]))
}

/// Standard GGML Q4_0: f16 delta + 16 bytes (32 nibbles), 32 elements, 18 bytes.
pub fn dequant_q4_0_raw(block: &[u8]) -> [f32; 32] {
    assert!(block.len() >= 18, "Q4_0 block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let b = block[2 + j];
        let lo = (b & 0x0F) as i32 - 8;
        let hi = ((b >> 4) & 0x0F) as i32 - 8;
        out[j] = d * lo as f32;
        out[j + 16] = d * hi as f32;
    }
    out
}

pub fn dequant_q4_0(block: &[u8]) -> [f32; 32] { dequant_q4_0_raw(block) }

/// Standard GGML Q8_0: f16 delta + 32 int8 values, 32 elements, 34 bytes.
pub fn dequant_q8_0_raw(block: &[u8]) -> [f32; 32] {
    assert!(block.len() >= 34, "Q8_0 block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; 32];
    for i in 0..32 { out[i] = d * (block[2 + i] as i8) as f32; }
    out
}

/// Standard GGML Q5_0: f16 delta + 4 bytes qh + 16 bytes ql, 32 elements, 22 bytes.
pub fn dequant_q5_0(block: &[u8]) -> [f32; 32] {
    assert!(block.len() >= 22, "Q5_0 block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let b = block[6 + j];
        let lo = (b & 0x0F) as i32;
        let hi = ((b >> 4) & 0x0F) as i32;
        let lo = lo + if (qh & (1u32 << j)) != 0 { 16 } else { 0 };
        let hi = hi + if (qh & (1u32 << (j + 16))) != 0 { 16 } else { 0 };
        out[j] = d * (lo - 16) as f32;
        out[j + 16] = d * (hi - 16) as f32;
    }
    out
}

/// Standard GGML Q4_1: f16 delta + f16 min + 16 bytes (32 nibbles unsigned), 32 elementos, 20 bytes.
pub fn dequant_q4_1(block: &[u8]) -> [f32; 32] {
    assert!(block.len() >= 20, "Q4_1 block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let b = block[4 + j];
        out[j] = d * (b & 0x0F) as f32 + m;
        out[j + 16] = d * ((b >> 4) & 0x0F) as f32 + m;
    }
    out
}

/// Standard GGML Q5_1: f16 delta + f16 min + 4 bytes qh + 16 bytes ql, 32 elements, 24 bytes.
pub fn dequant_q5_1(block: &[u8]) -> [f32; 32] {
    assert!(block.len() >= 24, "Q5_1 block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        let b = block[8 + j];
        let lo = (b & 0x0F) as i32;
        let hi = ((b >> 4) & 0x0F) as i32;
        let lo = lo + if (qh & (1u32 << j)) != 0 { 16 } else { 0 };
        let hi = hi + if (qh & (1u32 << (j + 16))) != 0 { 16 } else { 0 };
        out[j] = d * lo as f32 + m;
        out[j + 16] = d * hi as f32 + m;
    }
    out
}


fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        let sc = scales[j] & 63;
        let m = scales[j + 4] & 63;
        (sc, m)
    } else {
        let q = j - 4;
        let sc = (scales[q + 8] & 0xF) | ((scales[q] >> 6) << 4);
        let m = (scales[q + 8] >> 4) | ((scales[q + 4] >> 6) << 4);
        (sc, m)
    }
}

/// Standard GGML Q4_K: 256 elements, 144 bytes.
pub fn dequant_q4_k(block: &[u8]) -> [f32; 256] {
    assert!(block.len() >= 144, "Q4_K block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];
    let mut out = [0.0f32; 256];
    let mut is = 0usize;
    // two chunks of 64 values, each uses 32 bytes (4-bit packed)
    for chunk in 0..4 {
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * m as f32;
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc2 as f32;
        let m2v = dmin * m2 as f32;
        let base = chunk * 64;
        let qbase = chunk * 32;
        for l in 0..32 {
            let b = qs[qbase + l];
            out[base + l] = d1 * (b & 0xF) as f32 - m1;
            out[base + 32 + l] = d2 * ((b >> 4) & 0xF) as f32 - m2v;
        }
        is += 2;
    }
    out
}

/// Standard GGML Q6_K: 256 elements, 210 bytes.
/// Standard GGML Q5_K: 256 elements, 176 bytes.
pub fn dequant_q5_k(block: &[u8]) -> [f32; 256] {
    assert!(block.len() >= 176, "Q5_K block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    let mut out = [0.0f32; 256];
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for j in 0..4 {
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * m as f32;
        let (sc2, m2v) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc2 as f32;
        let m2f = dmin * m2v as f32;
        let base = j * 64;
        let qbase = j * 32;
        for l in 0..32 {
            let ql = qs[qbase + l];
            let qhbit1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let qhbit2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[base + l] = d1 * ((ql & 0xF) as i32 + qhbit1) as f32 - m1;
            out[base + 32 + l] = d2 * (((ql >> 4) & 0xF) as i32 + qhbit2) as f32 - m2f;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    out
}

pub fn dequant_q6_k(block: &[u8]) -> [f32; 256] {
    assert!(block.len() >= 210, "Q6_K block too short");
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let mut out = [0.0f32; 256];
    for half in 0..2 {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let sc_off = half * 8;
        let out_off = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[ql_off + l] & 0xF) as i32) | ((((qh[qh_off + l] >> (2*0)) & 3) as i32) << 4);
            let q2 = ((ql[ql_off + l + 32] & 0xF) as i32) | ((((qh[qh_off + l] >> (2*1)) & 3) as i32) << 4);
            let q3 = (((ql[ql_off + l] >> 4) & 0xF) as i32) | ((((qh[qh_off + l] >> (2*2)) & 3) as i32) << 4);
            let q4 = (((ql[ql_off + l + 32] >> 4) & 0xF) as i32) | ((((qh[qh_off + l] >> (2*3)) & 3) as i32) << 4);
            let s1 = (scales[sc_off + is] as i8) as f32;
            let s2 = (scales[sc_off + is + 2] as i8) as f32;
            let s3 = (scales[sc_off + is + 4] as i8) as f32;
            let s4 = (scales[sc_off + is + 6] as i8) as f32;
            out[out_off + l] = d * s1 * (q1 - 32) as f32;
            out[out_off + l + 32] = d * s2 * (q2 - 32) as f32;
            out[out_off + l + 64] = d * s3 * (q3 - 32) as f32;
            out[out_off + l + 96] = d * s4 * (q4 - 32) as f32;
        }
    }
    out
}

/// TQ1_0 ternary block (ggml block_tq1_0): qs[48] + qh[4] + f16 d = 54 bytes, 256 elements.
/// Trit unpack identical to ggml dequantize_row_tq1_0: element order is
/// qs bytes 0..32 x pow3[0..5], then qs 32..48 x pow3[0..5], then qh x pow3[0..4].
pub fn dequant_tq1_0(block: &[u8]) -> [f32; 256] {
    assert!(block.len() >= 54, "TQ1_0 block too short");
    let d = f16_to_f32(u16::from_le_bytes([block[52], block[53]]));
    let qs = &block[0..48];
    let qh = &block[48..52];
    let mut out = [0.0f32; 256];
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let mut y = 0usize;
    // first 32 qs bytes x 5 trits = 160 elements
    for n in 0..5 {
        for m in 0..32 {
            let q = qs[m].wrapping_mul(POW3[n]);
            let xi = (((q as u16) * 3) >> 8) as i32 - 1;
            out[y] = xi as f32 * d;
            y += 1;
        }
    }
    // remaining 16 qs bytes x 5 trits = 80 elements
    for n in 0..5 {
        for m in 0..16 {
            let q = qs[32 + m].wrapping_mul(POW3[n]);
            let xi = (((q as u16) * 3) >> 8) as i32 - 1;
            out[y] = xi as f32 * d;
            y += 1;
        }
    }
    // qh: 4 bytes x 4 trits = 16 elements
    for n in 0..4 {
        for j in 0..4 {
            let q = qh[j].wrapping_mul(POW3[n]);
            let xi = (((q as u16) * 3) >> 8) as i32 - 1;
            out[y] = xi as f32 * d;
            y += 1;
        }
    }
    debug_assert_eq!(y, 256);
    out
}

/// Standard GGML Q2_K (block_q2_K): scales[16] + qs[64] + d(f16) + dmin(f16) = 84 bytes, 256 elements.
/// Unpack identical to ggml dequantize_row_q2_K.
pub fn dequant_q2_k(block: &[u8]) -> [f32; 256] {
    assert!(block.len() >= 84, "Q2_K block too short");
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));
    let mut out = [0.0f32; 256];
    let mut is = 0usize;
    let mut y = 0usize;
    for n in 0..2 {
        let mut shift = 0u32;
        for _j in 0..4 {
            let sc = scales[is]; is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out[y] = dl * (((qs[n * 32 + l] >> shift) & 3) as f32) - ml;
                y += 1;
            }
            let sc = scales[is]; is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out[y] = dl * (((qs[n * 32 + l + 16] >> shift) & 3) as f32) - ml;
                y += 1;
            }
            shift += 2;
        }
    }
    debug_assert_eq!(y, 256);
    out
}

/// Standard GGML Q3_K (block_q3_K): hmask[32] + qs[64] + scales[12] + d(f16) = 110 bytes, 256 elements.
/// Unpack identical to ggml dequantize_row_q3_K (aux scale shuffle included).
pub fn dequant_q3_k(block: &[u8]) -> [f32; 256] {
    assert!(block.len() >= 110, "Q3_K block too short");
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let scales_raw = &block[96..108];
    let d_all = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
    // ggml aux shuffle -> 16 signed scales (value = scale - 32)
    let mut aux = [0u8; 16];
    aux[0..12].copy_from_slice(scales_raw);
    let kmask1: u32 = 0x03030303;
    let kmask2: u32 = 0x0f0f0f0f;
    let get_u32 = |a: &[u8; 16], i: usize| u32::from_le_bytes([a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
    let put_u32 = |a: &mut [u8; 16], i: usize, v: u32| a[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    let a0 = get_u32(&aux, 0);
    let a1 = get_u32(&aux, 1);
    let a2 = get_u32(&aux, 2);
    put_u32(&mut aux, 2, ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4));
    put_u32(&mut aux, 3, ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4));
    put_u32(&mut aux, 0, (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4));
    put_u32(&mut aux, 1, (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4));
    let scales: Vec<i32> = aux.iter().map(|&b| b as i8 as i32).collect();
    let mut out = [0.0f32; 256];
    let mut is = 0usize;
    let mut m: u8 = 1;
    let mut y = 0usize;
    for n in 0..2 {
        let mut shift = 0u32;
        for _j in 0..4 {
            let dl = d_all * (scales[is] - 32) as f32; is += 1;
            for l in 0..16 {
                let qv = ((qs[n * 32 + l] >> shift) & 3) as i32;
                let adj = if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[y] = dl * (qv - adj) as f32;
                y += 1;
            }
            let dl = d_all * (scales[is] - 32) as f32; is += 1;
            for l in 0..16 {
                let qv = ((qs[n * 32 + l + 16] >> shift) & 3) as i32;
                let adj = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                out[y] = dl * (qv - adj) as f32;
                y += 1;
            }
            shift += 2;
            m <<= 1;
        }
    }
    debug_assert_eq!(y, 256);
    out
}

/// Dequant a Q4_0/Q4_1/Q2_0/Q5_K/Q4_K block into a pre-allocated f32 slice.
/// `out` must be exactly `count * block_elements` f32s.
/// Generic over the dequant closure so the hot path can be tuned per arch later.
pub fn dequantize_block_f32<F>(
    data: &[u8],
    ggml_type: GgmlType,
    count: usize,
    out: &mut [f32],
    mut dequant: F,
) -> Result<()>
where
    F: FnMut(&[u8]) -> [f32; 32],
{
    let (be, bb) = ggml_type.block_geometry()
        .ok_or_else(|| AoryuError::Gguf(format!("dequant unsupported type {:?}", ggml_type)))?;
    let block_elements = be as usize;
    let _total_blocks = count / be as usize;
    let expected_len = _total_blocks * block_elements;
    if out.len() != expected_len {
        return Err(AoryuError::Gguf(format!(
            "dequant output len mismatch: got {}, expected {}",
            out.len(),
            expected_len
        )));
    }
    if data.len() < _total_blocks * bb as usize {
        return Err(AoryuError::Gguf("dequant data too short".into()));
    }
    for (i, block_out) in out.chunks_mut(block_elements).enumerate() {
        let block = &data[i * bb as usize..(i + 1) * bb as usize];
        let raw = dequant(block);
        debug_assert_eq!(raw.len(), block_elements);
        for (j, v) in raw.iter().enumerate() {
            block_out[j] = *v;
        }
    }
    Ok(())
}

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" LE
pub const GGUF_VERSION_V3: u32 = 3;

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array {
        elem_type: MetaTypeId,
        items: Vec<MetaValue>,
    },
}

impl MetaValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            Self::Bool(v) => Some(if *v { 1 } else { 0 }),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I8(v) => Some(*v as i64),
            Self::I16(v) => Some(*v as i64),
            Self::I32(v) => Some(*v as i64),
            Self::I64(v) => Some(*v),
            Self::U8(v) => Some(*v as i64),
            Self::U16(v) => Some(*v as i64),
            Self::U32(v) => Some(*v as i64),
            Self::U64(v) if *v <= i64::MAX as u64 => Some(*v as i64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(*v as f64),
            Self::F64(v) => Some(*v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array { items, .. } => Some(items),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MetaTypeId {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl MetaTypeId {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return Err(AoryuError::Gguf(format!("unknown metadata type id {v}"))),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>, // GGUF order: dim0 fastest
    pub ggml_type: GgmlType,
    pub offset: u64, // relative to data_start
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.shape.iter().copied().fold(1u64, |acc, d| acc.saturating_mul(d))
    }
    pub fn type_name(&self) -> &'static str {
        self.ggml_type.name()
    }
    pub fn payload_bytes(&self) -> Option<u64> {
        let (be, bb) = self.ggml_type.block_geometry()?;
        let elems = self.elements();
        if be == 0 || elems % be != 0 {
            return None;
        }
        let blocks = elems / be;
        blocks.checked_mul(bb)
    }
}

pub struct GgufFile {
    path: PathBuf,
    mmap: std::sync::Arc<Mmap>,
    version: u32,
    metadata: BTreeMap<String, MetaValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: BTreeMap<String, usize>,
    data_start: u64,
    alignment: u64,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("path", &self.path)
            .field("version", &self.version)
            .field("metadata_len", &self.metadata.len())
            .field("tensors_len", &self.tensors.len())
            .field("data_start", &self.data_start)
            .field("alignment", &self.alignment)
            .finish()
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = std::fs::File::open(&path)?;
        let mmap = std::sync::Arc::new(unsafe { Mmap::map(&file)? });
        let mut cur = Cursor::new(&mmap);

        let magic = cur.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(AoryuError::Gguf(format!(
                "bad magic 0x{magic:08x} (expected GGUF)"
            )));
        }
        let version = cur.read_u32()?;
        if version != GGUF_VERSION_V3 {
            return Err(AoryuError::Gguf(format!(
                "unsupported GGUF version {version} (expected v3)"
            )));
        }
        let n_tensors = cur.read_u64()?;
        let n_kv = cur.read_u64()?;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = cur.read_string()?;
            let ty = MetaTypeId::from_u32(cur.read_u32()?)?;
            let val = read_meta_value(&mut cur, ty, 0)?;
            metadata.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        let mut tensor_index = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = cur.read_string()?;
            let nd = cur.read_u32()?;
            if nd == 0 || nd > 8 {
                return Err(AoryuError::Gguf(format!(
                    "tensor {name}: invalid n_dims {nd}"
                )));
            }
            let mut shape = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                shape.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?);
            let offset = cur.read_u64()?;
            if tensor_index.contains_key(&name) {
                return Err(AoryuError::Gguf(format!(
                    "duplicate tensor name '{name}' in {}",
                    path.display()
                )));
            }
            let idx = tensors.len();
            tensor_index.insert(name.clone(), idx);
            tensors.push(TensorInfo {
                name,
                shape,
                ggml_type,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .filter(|v| *v > 0)
            .unwrap_or(32);
        let data_start = align_up(cur.pos as u64, alignment);
        let data_start = if data_start as usize > mmap.len() {
            if !tensors.is_empty() {
                return Err(AoryuError::Gguf("data section starts past EOF".into()));
            }
            mmap.len() as u64
        } else {
            data_start
        };

        Ok(Self {
            path,
            mmap,
            version,
            metadata,
            tensors,
            tensor_index,
            data_start,
            alignment,
        })
    }

    pub fn path(&self) -> &std::path::Path { &self.path }
    pub fn version(&self) -> u32 { self.version }
    pub fn alignment(&self) -> u64 { self.alignment }
    pub fn data_start(&self) -> u64 { self.data_start }
    pub fn file_size(&self) -> u64 { self.mmap.len() as u64 }
    pub fn metadata(&self) -> &BTreeMap<String, MetaValue> { &self.metadata }
    pub fn tensors(&self) -> &[TensorInfo] { &self.tensors }

    pub fn get(&self, key: &str) -> Option<&MetaValue> { self.metadata.get(key) }

    pub fn arch(&self) -> Option<&str> {
        self.get("general.architecture").and_then(|v| v.as_str())
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_data(&self, t: &TensorInfo) -> Result<&[u8]> {
        let bytes = t.payload_bytes().ok_or_else(|| {
            AoryuError::Gguf(format!("tensor {}: unknown/invalid layout", t.name))
        })?;
        let start = self
            .data_start
            .checked_add(t.offset)
            .ok_or_else(|| AoryuError::Gguf("tensor offset overflow".into()))? as usize;
        let end = start
            .checked_add(bytes as usize)
            .ok_or_else(|| AoryuError::Gguf("tensor end overflow".into()))?;
        if end > self.mmap.len() {
            return Err(AoryuError::Gguf(format!(
                "tensor {} out of bounds (end {end} > file {})",
                t.name,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start..end])
    }

    /// Shared mmap + byte range for a tensor (zero-copy; keeps the mmap alive).
    pub fn tensor_data_shared(&self, t: &TensorInfo) -> Result<(std::sync::Arc<Mmap>, usize, usize)> {
        let bytes = t.payload_bytes().ok_or_else(|| {
            AoryuError::Gguf(format!("tensor {}: unknown/invalid layout", t.name))
        })?;
        let start = self
            .data_start
            .checked_add(t.offset)
            .ok_or_else(|| AoryuError::Gguf("tensor offset overflow".into()))? as usize;
        let end = start
            .checked_add(bytes as usize)
            .ok_or_else(|| AoryuError::Gguf("tensor end overflow".into()))?;
        if end > self.mmap.len() {
            return Err(AoryuError::Gguf(format!(
                "tensor {} out of bounds (end {end} > file {})",
                t.name,
                self.mmap.len()
            )));
        }
        Ok((self.mmap.clone(), start, end - start))
    }

    pub fn count_type(&self, ty: GgmlType) -> usize {
        self.tensors.iter().filter(|t| t.ggml_type == ty).count()
    }

    /// Convenience: dequant a scalar quantized tensor to f32 in one shot.
    pub fn dequantize_to_f32(&self, t: &TensorInfo, dequant: impl FnMut(&[u8]) -> [f32; 32]) -> Result<Vec<f32>> {
        let data = self.tensor_data(t)?;
        let count = t.elements() as usize;
        let block_elements = GgmlType::Q4_0.block_geometry().unwrap().0 as usize;
        if count % block_elements != 0 {
            return Err(AoryuError::Gguf("dequant count not a multiple of block size".into()));
        }
        let _total_blocks = count / block_elements;
        let mut out = Vec::with_capacity(count);
        dequantize_block_f32(data, t.ggml_type, count, &mut out, dequant)?;
        Ok(out)
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0 } }

    fn need(&self, n: usize) -> Result<()> {
        if n > self.buf.len().saturating_sub(self.pos) {
            return Err(AoryuError::Gguf("unexpected end of file in GGUF header".into()));
        }
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.need(n)?;
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn read_i8(&mut self) -> Result<i8> { Ok(self.read_u8()? as i8) }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn read_i16(&mut self) -> Result<i16> { Ok(self.read_u16()? as i16) }
    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_i32(&mut self) -> Result<i32> { Ok(self.read_u32()? as i32) }
    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn read_i64(&mut self) -> Result<i64> { Ok(self.read_u64()? as i64) }
    fn read_f32(&mut self) -> Result<f32> { Ok(f32::from_bits(self.read_u32()?)) }
    fn read_f64(&mut self) -> Result<f64> { Ok(f64::from_bits(self.read_u64()?)) }
    fn read_bool(&mut self) -> Result<bool> { Ok(self.read_u8()? != 0) }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| AoryuError::Gguf("invalid UTF-8 string in GGUF".into()))
    }
}

fn read_meta_value(cur: &mut Cursor<'_>, ty: MetaTypeId, depth: usize) -> Result<MetaValue> {
    if depth > 2 {
        return Err(AoryuError::Gguf("array nesting too deep".into()));
    }
    Ok(match ty {
        MetaTypeId::U8 => MetaValue::U8(cur.read_u8()?),
        MetaTypeId::I8 => MetaValue::I8(cur.read_i8()?),
        MetaTypeId::U16 => MetaValue::U16(cur.read_u16()?),
        MetaTypeId::I16 => MetaValue::I16(cur.read_i16()?),
        MetaTypeId::U32 => MetaValue::U32(cur.read_u32()?),
        MetaTypeId::I32 => MetaValue::I32(cur.read_i32()?),
        MetaTypeId::U64 => MetaValue::U64(cur.read_u64()?),
        MetaTypeId::I64 => MetaValue::I64(cur.read_i64()?),
        MetaTypeId::F32 => MetaValue::F32(cur.read_f32()?),
        MetaTypeId::F64 => MetaValue::F64(cur.read_f64()?),
        MetaTypeId::Bool => MetaValue::Bool(cur.read_bool()?),
        MetaTypeId::String => MetaValue::String(cur.read_string()?),
        MetaTypeId::Array => {
            let elem_type = MetaTypeId::from_u32(cur.read_u32()?)?;
            let count = cur.read_u64()? as usize;
            // Safety cap for absurd values; real GGUF arrays can be large (tokens).
            if count > (1usize << 28) {
                return Err(AoryuError::Gguf("implausible array length".into()));
            }
            let mut items = Vec::with_capacity(count.min(1024));
            for _ in 0..count {
                items.push(read_meta_value(cur, elem_type, depth + 1)?);
            }
            MetaValue::Array { elem_type, items }
        }
    })
}

fn align_up(n: u64, a: u64) -> u64 {
    if a == 0 { return n; }
    (n + a - 1) / a * a
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
    fn push_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
    fn push_str(v: &mut Vec<u8>, s: &str) {
        push_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(v: &mut Vec<u8>, key: &str, val: &str) {
        push_str(v, key);
        push_u32(v, MetaTypeId::String as u32);
        push_str(v, val);
    }
    fn push_kv_u32(v: &mut Vec<u8>, key: &str, val: u32) {
        push_str(v, key);
        push_u32(v, MetaTypeId::U32 as u32);
        push_u32(v, val);
    }

    fn make_minimal_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, GGUF_VERSION_V3);
        push_u64(&mut b, 1); // n_tensors
        push_u64(&mut b, 2); // n_kv

        push_kv_str(&mut b, "general.architecture", "llama");
        push_kv_u32(&mut b, "general.alignment", 32);

        // tensor: name, ndims, dims, type, offset
        push_str(&mut b, "tok_embd.weight");
        push_u32(&mut b, 2);
        push_u64(&mut b, 4); // dim0
        push_u64(&mut b, 2); // dim1
        push_u32(&mut b, GgmlType::F32.as_u32());
        push_u64(&mut b, 0); // offset

        // pad to alignment 32
        while b.len() % 32 != 0 { b.push(0); }
        // tensor data: 8 f32 values
        for i in 0..8u32 {
            b.extend_from_slice(&(i as f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn parses_minimal_gguf() {
        let bytes = make_minimal_gguf();
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&bytes).unwrap();
        let gg = GgufFile::open(f.path()).unwrap();
        assert_eq!(gg.version(), 3);
        assert_eq!(gg.arch(), Some("llama"));
        assert_eq!(gg.tensors().len(), 1);
        let t = gg.find("tok_embd.weight").unwrap();
        assert_eq!(t.shape, vec![4, 2]);
        assert_eq!(t.ggml_type, GgmlType::F32);
        assert_eq!(t.elements(), 8);
        let data = gg.tensor_data(t).unwrap();
        assert_eq!(data.len(), 32);
        let first = f32::from_le_bytes(data[0..4].try_into().unwrap());
        assert_eq!(first, 0.0);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut b = make_minimal_gguf();
        b[0] = b'X';
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&b).unwrap();
        let err = GgufFile::open(f.path()).unwrap_err();
        assert!(err.to_string().contains("bad magic"));
    }

    #[test]
    fn block_geometry_q2_0() {
        assert_eq!(GgmlType::Q2_0.block_geometry(), Some((64, 18)));
        assert_eq!(GgmlType::Q4_0.block_geometry(), Some((32, 18)));
    }

    #[test]
    fn dequant_q4_0_block_identity_toy() {
        // Standard GGML Q4_0: f16 d + 16 quant bytes = 18 bytes, 32 values.
        let q4_0: [u8; 18] = [0u8; 18]; // d=0, quants=0 => all zero
        let mut out = vec![0.0f32; 32];
        dequantize_block_f32(&q4_0, GgmlType::Q4_0, 32, &mut out, dequant_q4_0).unwrap();
        for v in &out { assert!(*v == 0.0); }
    }

    #[test]
    fn dequant_q4_0_raw_block_nonzero() {
        // d = f16(1.0) = 0x3C00, quant byte 0 = 0x12 => lo=2, hi=1
        let mut q4_0 = [0u8; 18];
        q4_0[0] = 0x00; q4_0[1] = 0x3C; // f16 1.0
        q4_0[2] = 0x12; // element 0 = (2-8)=-6, element 16 = (1-8)=-7
        let out = dequant_q4_0_raw(&q4_0);
        assert!((out[0] - (-6.0)).abs() < 1e-5, "got {}", out[0]);
        assert!((out[16] - (-7.0)).abs() < 1e-5, "got {}", out[16]);
        assert!((out[1] - (-8.0)).abs() < 1e-5); // nibble 0 => (0-8)
    }
}


