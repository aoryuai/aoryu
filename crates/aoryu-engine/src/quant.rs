//! Desquantização e produto matriz-vetor diretamente sobre pesos GGUF.
//!
//! Suporta F32, F16 e os blocos K-quant usados pelos GGUF reais
//! (Q4_K, Q6_K, Q8_0, Q4_0). Os pesos nunca são expandidos para f32 na
//! memória: cada bloco é decodificado em um buffer de pilha (256 f32) e
//! multiplicado pelo vetor de entrada. Isso mantém o uso de RAM próximo ao
//! tamanho do arquivo.

use crate::gguf::TensorType;
use aoryu_core::{AoryuError, Result};

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn rd_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

fn rd_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Q4_K: 8 sub-blocos de 32 valores. `q[0..12]` = escalas/mins de 6 bits.
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    let (d, m) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    };
    (d as f32, m as f32)
}

fn dequant_q4_k_block(b: &[u8], out: &mut [f32]) {
    let d = rd_f16(&b[0..2]);
    let dmin = rd_f16(&b[2..4]);
    let scales = &b[4..16];
    let qs = &b[16..144];
    let mut q = 0usize;
    let mut is = 0usize;
    let mut o = 0usize;
    for _ in 0..4 {
        let (sc1, m1) = scale_min_k4(is, scales);
        let (sc2, m2) = scale_min_k4(is + 1, scales);
        let d1 = d * sc1;
        let min1 = dmin * m1;
        let d2 = d * sc2;
        let min2 = dmin * m2;
        for l in 0..32 {
            out[o + l] = d1 * (qs[q + l] & 0x0F) as f32 - min1;
        }
        for l in 0..32 {
            out[o + 32 + l] = d2 * (qs[q + l] >> 4) as f32 - min2;
        }
        q += 32;
        is += 2;
        o += 64;
    }
}

fn dequant_q6_k_block(b: &[u8], out: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = rd_f16(&b[208..210]);
    let mut y = 0usize;
    let mut ql_off = 0usize;
    let mut qh_off = 0usize;
    let mut sc_off = 0usize;
    for _ in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let q1 =
                (((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4)) as i32 - 32) as f32;
            let q2 = (((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4)) as i32
                - 32) as f32;
            let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4)) as i32 - 32)
                as f32;
            let q4 = (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4)) as i32
                - 32) as f32;
            let s0 = sc[sc_off + is] as i8 as f32;
            let s2 = sc[sc_off + is + 2] as i8 as f32;
            let s4 = sc[sc_off + is + 4] as i8 as f32;
            let s6 = sc[sc_off + is + 6] as i8 as f32;
            out[y + l] = d * s0 * q1;
            out[y + l + 32] = d * s2 * q2;
            out[y + l + 64] = d * s4 * q3;
            out[y + l + 96] = d * s6 * q4;
        }
        y += 128;
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
    }
}

pub fn is_supported(ty: TensorType) -> bool {
    matches!(
        ty,
        TensorType::F32
            | TensorType::F16
            | TensorType::BF16
            | TensorType::Q4_K
            | TensorType::Q6_K
            | TensorType::Q8_0
            | TensorType::Q4_0
            | TensorType::Q2_K
            | TensorType::IQ2_XXS
            | TensorType::IQ4_NL
    )
}

/// Decodifica uma linha completa (`n` elementos) para `out`.
pub fn dequant_row(ty: TensorType, row: &[u8], n: usize, out: &mut [f32]) -> Result<()> {
    if out.len() < n {
        return Err(AoryuError::other(format!(
            "dequant_row: saída menor que {n}"
        )));
    }
    match ty {
        TensorType::F32 => {
            for i in 0..n {
                out[i] = rd_f32(&row[i * 4..]);
            }
        }
        TensorType::F16 => {
            for i in 0..n {
                out[i] = rd_f16(&row[i * 2..]);
            }
        }
        TensorType::Q8_0 => {
            let blocks = n / 32;
            for b in 0..blocks {
                let blk = &row[b * 34..(b + 1) * 34];
                let d = rd_f16(&blk[0..2]);
                for i in 0..32 {
                    out[b * 32 + i] = d * (blk[2 + i] as i8) as f32;
                }
            }
        }
        TensorType::Q4_0 => {
            let blocks = n / 32;
            for b in 0..blocks {
                let blk = &row[b * 18..(b + 1) * 18];
                let d = rd_f16(&blk[0..2]);
                for i in 0..16 {
                    let q = blk[2 + i];
                    out[b * 32 + i] = d * ((q & 0x0F) as i32 - 8) as f32;
                    out[b * 32 + 16 + i] = d * ((q >> 4) as i32 - 8) as f32;
                }
            }
        }
        TensorType::Q4_K => {
            let blocks = n / 256;
            for b in 0..blocks {
                dequant_q4_k_block(&row[b * 144..(b + 1) * 144], &mut out[b * 256..(b + 1) * 256]);
            }
        }
        TensorType::Q6_K => {
            let blocks = n / 256;
            for b in 0..blocks {
                dequant_q6_k_block(&row[b * 210..(b + 1) * 210], &mut out[b * 256..(b + 1) * 256]);
            }
        }
        TensorType::BF16 => {
            for i in 0..n {
                let h = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
                out[i] = f32::from_bits((h as u32) << 16);
            }
        }
        TensorType::IQ4_NL => {
            let blocks = n / 32;
            for b in 0..blocks {
                let blk = &row[b * 18..(b + 1) * 18];
                let d = rd_f16(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[b * 32 + j] = d * crate::quant_tables::KVALUES_IQ4NL[qs[j] as usize & 0x0f] as f32;
                    out[b * 32 + 16 + j] = d * crate::quant_tables::KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                }
            }
        }
        TensorType::IQ2_XXS => {
            use crate::quant_tables::{IQ2XXS_GRID, KSIGNS_IQ2XS, KMASK_IQ2XS};
            let nb = n / 256;
            let mut y = 0usize;
            for i in 0..nb {
                let d = rd_f16(&row[i * 66..i * 66 + 2]);
                let qs = &row[i * 66 + 2..(i + 1) * 66];
                let mut off = 0usize;
                for ib32 in 0..8 {
                    let aux32_0 = u32::from_le_bytes([qs[off], qs[off + 1], qs[off + 2], qs[off + 3]]);
                    let aux32_1 = u32::from_le_bytes([qs[off + 4], qs[off + 5], qs[off + 6], qs[off + 7]]);
                    let db = d * (0.5 + ((aux32_1 >> 28) as f32)) * 0.25;
                    let _aux8 = aux32_0.to_le_bytes(); // not exactly; use bytes
                    // Re-read aux bytes from qs
                    let aux_bytes = &qs[off..off + 8];
                    for l in 0..4 {
                        let grid_idx = aux_bytes[l] as usize;
                        let grid = IQ2XXS_GRID[grid_idx];
                        let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                        let grid_bytes = grid.to_le_bytes();
                        for j in 0..8 {
                            let g = grid_bytes[j] as f32;
                            let sign = if signs & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0f32 };
                            out[y] = db * g * sign;
                            y += 1;
                        }
                    }
                    off += 8;
                }
            }
        }
        TensorType::Q2_K => {
            let nb = n / 256;
            for i in 0..nb {
                let base = i * 84;
                let scales = &row[base..base + 16];
                let qs = &row[base + 16..base + 16 + 64];
                let d = rd_f16(&row[base + 80..base + 82]);
                let dmin = rd_f16(&row[base + 82..base + 84]);
                let mut yoff = i * 256;
                let mut is = 0usize;
                let mut qoff = 0usize;
                for _n in 0..2 {
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let sc = scales[is]; is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            let v = ((qs[qoff + l] >> shift) & 3) as i8;
                            out[yoff] = dl * v as f32 - ml;
                            yoff += 1;
                        }
                        let sc2 = scales[is]; is += 1;
                        let dl2 = d * (sc2 & 0x0F) as f32;
                        let ml2 = dmin * (sc2 >> 4) as f32;
                        for l in 0..16 {
                            let v = ((qs[qoff + 16 + l] >> shift) & 3) as i8;
                            out[yoff] = dl2 * v as f32 - ml2;
                            yoff += 1;
                        }
                        shift += 2;
                    }
                    qoff += 32;
                }
            }
        }
        other => {
            return Err(AoryuError::other(format!(
                "motor nativo: quantização {} ainda não suportada (suportadas: F32, F16, Q4_K, Q6_K, Q8_0, Q4_0)",
                other.name()
            )))
        }
    }
    Ok(())
}

fn dot_q4_k_block_scalar(b: &[u8], xb: &[f32]) -> f32 {
    let d = rd_f16(&b[0..2]);
    let dmin = rd_f16(&b[2..4]);
    let scales = &b[4..16];
    let qs = &b[16..144];
    let mut q = 0usize;
    let mut is = 0usize;
    let mut o = 0usize;
    let mut acc = 0.0f32;
    for _ in 0..4 {
        let (sc1, m1) = scale_min_k4(is, scales);
        let (sc2, m2) = scale_min_k4(is + 1, scales);
        let d1 = d * sc1;
        let min1 = dmin * m1;
        let d2 = d * sc2;
        let min2 = dmin * m2;
        for l in 0..32 {
            let byte = qs[q + l];
            acc += (d1 * (byte & 0x0F) as f32 - min1) * xb[o + l];
            acc += (d2 * (byte >> 4) as f32 - min2) * xb[o + 32 + l];
        }
        q += 32;
        is += 2;
        o += 64;
    }
    acc
}

fn dot_q6_k_block_scalar(b: &[u8], xb: &[f32]) -> f32 {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = rd_f16(&b[208..210]);
    let mut acc = 0.0f32;
    let mut y = 0usize;
    let mut ql_off = 0usize;
    let mut qh_off = 0usize;
    let mut sc_off = 0usize;
    for _ in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let q1 =
                (((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4)) as i32 - 32) as f32;
            let q2 = (((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4)) as i32
                - 32) as f32;
            let q3 = (((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4)) as i32 - 32)
                as f32;
            let q4 = (((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4)) as i32
                - 32) as f32;
            let s0 = sc[sc_off + is] as i8 as f32;
            let s2 = sc[sc_off + is + 2] as i8 as f32;
            let s4 = sc[sc_off + is + 4] as i8 as f32;
            let s6 = sc[sc_off + is + 6] as i8 as f32;
            acc += d * s0 * q1 * xb[y + l];
            acc += d * s2 * q2 * xb[y + l + 32];
            acc += d * s4 * q3 * xb[y + l + 64];
            acc += d * s6 * q4 * xb[y + l + 96];
        }
        y += 128;
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_block_avx2(b: &[u8], xb: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let d = rd_f16(&b[0..2]);
    let dmin = rd_f16(&b[2..4]);
    let scales = &b[4..16];
    let qs = &b[16..144];
    let mut acc = _mm256_setzero_ps();
    let mask = _mm256_set1_epi32(0x0F);
    let mut q = 0usize;
    let mut is = 0usize;
    let mut o = 0usize;
    for _ in 0..4 {
        let (sc1, m1) = scale_min_k4(is, scales);
        let (sc2, m2) = scale_min_k4(is + 1, scales);
        let d1 = _mm256_set1_ps(d * sc1);
        let min1 = _mm256_set1_ps(dmin * m1);
        let d2 = _mm256_set1_ps(d * sc2);
        let min2 = _mm256_set1_ps(dmin * m2);
        for l in (0..32).step_by(8) {
            let bytes = _mm_loadl_epi64(qs.as_ptr().add(q + l) as *const __m128i);
            let v = _mm256_cvtepu8_epi32(bytes);
            let low = _mm256_cvtepi32_ps(_mm256_and_si256(v, mask));
            let w1 = _mm256_sub_ps(_mm256_mul_ps(d1, low), min1);
            let xv1 = _mm256_loadu_ps(xb.as_ptr().add(o + l));
            acc = _mm256_fmadd_ps(w1, xv1, acc);
            let high = _mm256_cvtepi32_ps(_mm256_srli_epi32::<4>(v));
            let w2 = _mm256_sub_ps(_mm256_mul_ps(d2, high), min2);
            let xv2 = _mm256_loadu_ps(xb.as_ptr().add(o + 32 + l));
            acc = _mm256_fmadd_ps(w2, xv2, acc);
        }
        q += 32;
        is += 2;
        o += 64;
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_block_avx2(b: &[u8], xb: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = rd_f16(&b[208..210]);
    let mut acc = _mm256_setzero_ps();
    let mask0f = _mm256_set1_epi32(0x0F);
    let mask03 = _mm256_set1_epi32(0x03);
    let sub32 = _mm256_set1_epi32(32);
    for half in 0..2 {
        let ql_off = half * 64;
        let qh_off = half * 32;
        let sc_off = half * 8;
        let y = half * 128;
        for l in (0..32).step_by(8) {
            let ql_a = _mm_loadl_epi64(ql.as_ptr().add(ql_off + l) as *const __m128i);
            let ql_b = _mm_loadl_epi64(ql.as_ptr().add(ql_off + l + 32) as *const __m128i);
            let qh_v = _mm_loadl_epi64(qh.as_ptr().add(qh_off + l) as *const __m128i);
            let a = _mm256_cvtepu8_epi32(ql_a);
            let bb = _mm256_cvtepu8_epi32(ql_b);
            let h = _mm256_cvtepu8_epi32(qh_v);
            let q1 = _mm256_or_si256(
                _mm256_and_si256(a, mask0f),
                _mm256_slli_epi32::<4>(_mm256_and_si256(h, mask03)),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(bb, mask0f),
                _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<2>(h), mask03)),
            );
            let q3 = _mm256_or_si256(
                _mm256_srli_epi32::<4>(a),
                _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<4>(h), mask03)),
            );
            let q4 = _mm256_or_si256(
                _mm256_srli_epi32::<4>(bb),
                _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srli_epi32::<6>(h), mask03)),
            );
            let f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(q1, sub32));
            let f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(q2, sub32));
            let f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(q3, sub32));
            let f4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(q4, sub32));
            let is = l / 16;
            let s0 = _mm256_set1_ps(d * sc[sc_off + is] as i8 as f32);
            let s2 = _mm256_set1_ps(d * sc[sc_off + is + 2] as i8 as f32);
            let s4 = _mm256_set1_ps(d * sc[sc_off + is + 4] as i8 as f32);
            let s6 = _mm256_set1_ps(d * sc[sc_off + is + 6] as i8 as f32);
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(s0, f1),
                _mm256_loadu_ps(xb.as_ptr().add(y + l)),
                acc,
            );
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(s2, f2),
                _mm256_loadu_ps(xb.as_ptr().add(y + l + 32)),
                acc,
            );
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(s4, f3),
                _mm256_loadu_ps(xb.as_ptr().add(y + l + 64)),
                acc,
            );
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(s6, f4),
                _mm256_loadu_ps(xb.as_ptr().add(y + l + 96)),
                acc,
            );
        }
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().sum()
}

fn use_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Produto escalar linha·x para um tipo já validado por `is_supported`.
fn dot_row_supported(ty: TensorType, row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    match ty {
        TensorType::F32 => {
            let mut s = 0.0f32;
            for i in 0..n {
                s += rd_f32(&row[i * 4..]) * x[i];
            }
            s
        }
        TensorType::F16 => {
            let mut s = 0.0f32;
            for i in 0..n {
                s += rd_f16(&row[i * 2..]) * x[i];
            }
            s
        }
        TensorType::Q8_0 => {
            let mut s = 0.0f32;
            let blocks = n / 32;
            for b in 0..blocks {
                let blk = &row[b * 34..(b + 1) * 34];
                let d = rd_f16(&blk[0..2]);
                let mut acc = 0.0f32;
                for i in 0..32 {
                    acc += (blk[2 + i] as i8) as f32 * x[b * 32 + i];
                }
                s += d * acc;
            }
            s
        }
        TensorType::Q4_0 => {
            let mut s = 0.0f32;
            let blocks = n / 32;
            for b in 0..blocks {
                let blk = &row[b * 18..(b + 1) * 18];
                let d = rd_f16(&blk[0..2]);
                let mut acc = 0.0f32;
                for i in 0..16 {
                    let q = blk[2 + i];
                    acc += ((q & 0x0F) as i32 - 8) as f32 * x[b * 32 + i];
                    acc += ((q >> 4) as i32 - 8) as f32 * x[b * 32 + 16 + i];
                }
                s += d * acc;
            }
            s
        }
        TensorType::Q4_K => {
            let blocks = n / 256;
            let mut s = 0.0f32;
            #[cfg(target_arch = "x86_64")]
            if use_avx2() {
                for b in 0..blocks {
                    s += unsafe {
                        dot_q4_k_block_avx2(
                            &row[b * 144..(b + 1) * 144],
                            &x[b * 256..(b + 1) * 256],
                        )
                    };
                }
                return s;
            }
            for b in 0..blocks {
                s +=
                    dot_q4_k_block_scalar(&row[b * 144..(b + 1) * 144], &x[b * 256..(b + 1) * 256]);
            }
            s
        }
        TensorType::Q6_K => {
            let blocks = n / 256;
            let mut s = 0.0f32;
            #[cfg(target_arch = "x86_64")]
            if use_avx2() {
                for b in 0..blocks {
                    s += unsafe {
                        dot_q6_k_block_avx2(
                            &row[b * 210..(b + 1) * 210],
                            &x[b * 256..(b + 1) * 256],
                        )
                    };
                }
                return s;
            }
            for b in 0..blocks {
                s +=
                    dot_q6_k_block_scalar(&row[b * 210..(b + 1) * 210], &x[b * 256..(b + 1) * 256]);
            }
            s
        }
        _ => 0.0,
    }
}

/// y[0..rows] = W · x, com W em `rows` linhas de `cols` elementos.
/// Paraleliza por linhas quando `threads > 1` e a matriz é grande.
pub fn matvec(
    ty: TensorType,
    data: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    threads: usize,
) -> Result<()> {
    if !is_supported(ty) {
        return Err(AoryuError::other(format!(
            "motor nativo: quantização {} ainda não suportada (suportadas: F32, F16, Q4_K, Q6_K, Q8_0, Q4_0)",
            ty.name()
        )));
    }
    if x.len() != cols || y.len() < rows {
        return Err(AoryuError::other(format!(
            "matvec: dimensões inválidas (x={}, y={}, esperado {}x{})",
            x.len(),
            y.len(),
            rows,
            cols
        )));
    }
    let row_bytes = ty.row_byte_len(cols).ok_or_else(|| {
        AoryuError::other(format!(
            "matvec: {} não alinha com {cols} colunas",
            ty.name()
        ))
    })?;
    if data.len() < row_bytes * rows {
        return Err(AoryuError::other(
            "matvec: dados do tensor menores que o esperado",
        ));
    }
    let threads = threads.max(1).min(rows.max(1));
    // Matrizes pequenas não compensam o custo de criar threads (Q/K/V/O).
    let big_enough = rows.saturating_mul(cols) >= 4_000_000;
    if threads == 1 || rows < 128 || !big_enough {
        for r in 0..rows {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            y[r] = dot_row_supported(ty, row, x);
        }
        return Ok(());
    }
    let chunk = (rows + threads - 1) / threads;
    std::thread::scope(|scope| {
        for (ti, ychunk) in y[..rows].chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let data = data;
            scope.spawn(move || {
                for (j, out) in ychunk.iter_mut().enumerate() {
                    let r = start + j;
                    let row = &data[r * row_bytes..(r + 1) * row_bytes];
                    *out = dot_row_supported(ty, row, x);
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (b >> 13) & 0x3FF;
        if v == 0.0 {
            0
        } else {
            sign | (((exp as u32) << 10) | mant) as u16
        }
    }

    #[test]
    fn f16_roundtrip_common_values() {
        for v in [0.0f32, 1.0, 0.5, -2.0, 3.5, 0.099975586] {
            let h = f32_to_f16_bits(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() < 1e-2, "v={v} back={back}");
        }
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
    }

    #[test]
    fn q4_k_block_dequant_layout() {
        let mut blk = [0u8; 144];
        // d=1.0, dmin=0.0
        blk[0..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16_bits(0.0).to_le_bytes());
        // scales[] ocupa blk[4..16]: q[0..4] = escalas baixas, q[4..8] = mins
        // baixos, q[8..12] = escalas/mins altos dos sub-blocos 4..7.
        blk[4] = 1; // q[0]: escala do sub-bloco 0 = 1
        blk[8] = 0; // q[4]: min do sub-bloco 0 = 0
        blk[12] = 1; // q[8]: nibble baixo = escala do sub-bloco 4 = 1
        blk[4 + 1] = 1; // q[1]: escala do sub-bloco 1 = 1
        let qs = 16;
        blk[qs] = 3; // nibble baixo = 3 -> peso 0 = 3 (sub-bloco 0)
        blk[qs + 1] = 0xF0; // nibble alto = 15 -> peso 32 = 15 (sub-bloco 1, escala 1)
                            // chunk 2 (sub-blocos 4 e 5): qs[64..96]
        blk[qs + 64] = 5; // peso 128 = 1 * 5 = 5 (sub-bloco 4, escala 1)
        let mut out = [0.0f32; 256];
        dequant_row(TensorType::Q4_K, &blk, 256, &mut out).unwrap();
        assert_eq!(out[0], 3.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[32], 0.0);
        assert_eq!(out[33], 15.0);
        assert_eq!(out[128], 5.0);
    }

    #[test]
    fn q6_k_block_dequant_layout() {
        let mut blk = [0u8; 210];
        blk[0] = 5; // ql[0] low nibble = 5
        blk[192] = 1; // scales[0] = +1
        blk[208..210].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        let mut out = [0.0f32; 256];
        dequant_row(TensorType::Q6_K, &blk, 256, &mut out).unwrap();
        // (5 | 0) - 32 = -27
        assert_eq!(out[0], -27.0);
        // segundo bloco de 128: ql=0, qh=0, scales[8..16]=0 -> 0
        assert_eq!(out[128], 0.0);
    }

    #[test]
    fn avx2_q4_k_and_q6_k_match_scalar() {
        if !use_avx2() {
            return;
        }
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.013).sin()).collect();
        let mut q4 = [0u8; 144];
        let mut seed = 12345u64;
        for b in q4.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 33) as u8;
        }
        q4[0..2].copy_from_slice(&f32_to_f16_bits(0.02).to_le_bytes());
        q4[2..4].copy_from_slice(&f32_to_f16_bits(0.01).to_le_bytes());
        let s = dot_q4_k_block_scalar(&q4, &x);
        let v = unsafe { dot_q4_k_block_avx2(&q4, &x) };
        assert!((s - v).abs() < 1e-2, "q4_k scalar={s} avx2={v}");

        let mut q6 = [0u8; 210];
        for b in q6.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 33) as u8;
        }
        q6[208..210].copy_from_slice(&f32_to_f16_bits(0.02).to_le_bytes());
        let s6 = dot_q6_k_block_scalar(&q6, &x);
        let v6 = unsafe { dot_q6_k_block_avx2(&q6, &x) };
        assert!((s6 - v6).abs() < 1e-2, "q6_k scalar={s6} avx2={v6}");
    }

    #[test]
    fn matvec_f32_and_parallel_match() {
        let data: Vec<u8> = (0..64)
            .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
            .collect();
        let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let mut y1 = vec![0.0f32; 8];
        let mut y2 = vec![0.0f32; 8];
        matvec(TensorType::F32, &data, 8, 8, &x, &mut y1, 1).unwrap();
        matvec(TensorType::F32, &data, 8, 8, &x, &mut y2, 4).unwrap();
        assert_eq!(y1, y2);
        // linha 1 do W: [4, 4.5, ...,] -> soma com x
        let expect: f32 = (0..8).map(|j| ((8 + j) as f32 * 0.5) * j as f32).sum();
        assert!((y1[1] - expect).abs() < 1e-4);
    }
}
