//! Dequantização IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/IQ4_NL/IQ4_XS,
//! TQ2_0 e Q8_K — port fiel de `dequantize_row_*` do ggml (ggml-quants.c).
//! Blocos de 256 elementos (exceto IQ4_NL: 32). Endianness little-endian assumida
//! (formato GGUF). Funções retornam zeros com segurança em bloco curto (sem panic).

include!("iq_tables.rs");

const QK_K: usize = 256;
const IQ1S_DELTA: f32 = 0.125;

#[inline]
fn f16(b: &[u8], off: usize) -> f32 {
    if off + 2 > b.len() { return 0.0; }
    crate::read_f16(&b[off..off + 2])
}
#[inline]
fn u16le(b: &[u8], off: usize) -> u16 {
    if off + 2 > b.len() { return 0; }
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn u32le(b: &[u8], off: usize) -> u32 {
    if off + 4 > b.len() { return 0; }
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn grid8(grid: &[u64], idx: usize, out: &mut [u8; 8]) {
    let v = grid[idx % grid.len()];
    for j in 0..8 { out[j] = ((v >> (8 * j)) & 0xff) as u8; }
}
#[inline]
fn grid8_32(grid: &[u32], idx: usize, out: &mut [u8; 8]) {
    let v = grid[idx % grid.len()];
    for j in 0..4 { out[j] = ((v >> (8 * j)) & 0xff) as u8; }
    for j in 0..4 { out[4 + j] = out[j]; }
}

/// Q8_K: float d + 256 int8 qs + 16 int16 bsums (292 bytes). Só d e qs importam p/ dequant.
pub fn dequant_q8_k(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 260 { return out; }
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for j in 0..256 { out[j] = d * (block[4 + j] as i8) as f32; }
    out
}

/// TQ2_0: 64 bytes qs (2 bits/valor, valores -1/0/+1) + f16 d no FINAL. 66 bytes.
/// (struct ggml: `uint8_t qs[QK_K/4]; ggml_half d;` — d depois dos qs!)
pub fn dequant_tq2_0(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 66 { return out; }
    let d = f16(block, 64);
    let qs = &block[0..64];
    let mut idx = 0usize;
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            for m in 0..32 {
                let q = ((qs[j + m] >> (2 * l)) & 3) as i32 - 1;
                out[idx] = q as f32 * d;
                idx += 1;
            }
        }
    }
    out
}

/// IQ2_XXS: f16 d + 32×u16 qs (64 bytes) = 66 bytes.
pub fn dequant_iq2_xxs(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 66 { return out; }
    let d = f16(block, 0);
    let mut idx = 0usize;
    for ib32 in 0..8 {
        let aux0 = u32le(block, 2 + 8 * ib32);
        let aux1 = u32le(block, 2 + 8 * ib32 + 4);
        let aux_bytes = [aux0.to_le_bytes(), aux1.to_le_bytes()];
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let gidx = aux_bytes[l / 4][l % 4] as usize;
            let mut grid = [0u8; 8];
            grid8(IQ2XXS_GRID, gidx, &mut grid);
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                out[idx] = db * grid[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                idx += 1;
            }
        }
    }
    out
}

/// IQ2_XS: f16 d + 32×u16 qs + 8 scales (74 bytes).
pub fn dequant_iq2_xs(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 74 { return out; }
    let d = f16(block, 0);
    let mut idx = 0usize;
    for ib32 in 0..8 {
        let sc = block[66 + ib32];
        let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
        for l in 0..4 {
            let q = u16le(block, 2 + 2 * (4 * ib32 + l)) as usize;
            let mut grid = [0u8; 8];
            grid8(IQ2XS_GRID, q & 511, &mut grid);
            let signs = KSIGNS_IQ2XS[q >> 9];
            for j in 0..8 {
                out[idx] = db[l / 2] * grid[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                idx += 1;
            }
        }
    }
    out
}

/// IQ2_S: f16 d + 64 qs + 8 qh + 8 scales (82 bytes).
pub fn dequant_iq2_s(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 82 { return out; }
    let d = f16(block, 0);
    let qs_base = 2usize;
    let qh_base = 2 + 64;
    let scales_base = 2 + 64 + 8;
    let mut idx = 0usize;
    for ib32 in 0..8 {
        let sc = block[scales_base + ib32];
        let db = [d * (0.5 + (sc & 0xf) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
        for l in 0..4 {
            let q = block[qs_base + 4 * ib32 + l] as usize;
            let hi = ((block[qh_base + ib32] as usize) << (8 - 2 * l)) & 0x300;
            let mut grid = [0u8; 8];
            grid8(IQ2S_GRID, q | hi, &mut grid);
            let signs = block[qs_base + 32 + 4 * ib32 + l];
            for j in 0..8 {
                out[idx] = db[l / 2] * grid[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                idx += 1;
            }
        }
    }
    out
}

/// IQ3_XXS: f16 d + 96 qs (64 quants + 32 scales_and_signs) = 98 bytes.
pub fn dequant_iq3_xxs(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 98 { return out; }
    let d = f16(block, 0);
    let mut idx = 0usize;
    for ib32 in 0..8 {
        let aux32 = u32le(block, 2 + 64 + 4 * ib32);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let mut g1 = [0u8; 8];
            let mut g2 = [0u8; 8];
            grid8_32(IQ3XXS_GRID, block[2 + 8 * ib32 + 2 * l] as usize, &mut g1);
            grid8_32(IQ3XXS_GRID, block[2 + 8 * ib32 + 2 * l + 1] as usize, &mut g2);
            for j in 0..4 {
                out[idx + j] = db * g1[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                out[idx + j + 4] = db * g2[j] as f32 * if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
            }
            idx += 8;
        }
    }
    out
}

/// IQ3_S: f16 d + 64 qs + 8 qh + 32 signs + 4 scales = 110 bytes.
pub fn dequant_iq3_s(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 110 { return out; }
    let d = f16(block, 0);
    let mut idx = 0usize;
    let mut qs_off = 2usize;
    let mut qh_off = 2 + 64;
    let mut signs_off = 2 + 64 + 8;
    for ib32 in (0..8).step_by(2) {
        let sc = block[2 + 64 + 8 + 32 + ib32 / 2];
        let db1 = d * (1.0 + 2.0 * (sc & 0xf) as f32);
        let db2 = d * (1.0 + 2.0 * (sc >> 4) as f32);
        for half in 0..2 {
            let db = if half == 0 { db1 } else { db2 };
            for l in 0..4 {
                let mut g1 = [0u8; 8];
                let mut g2 = [0u8; 8];
                let i1 = block[qs_off + 2 * l] as usize | (((block[qh_off + half] as usize) << (8 - 2 * l)) & 256);
                let i2 = block[qs_off + 2 * l + 1] as usize | (((block[qh_off + half] as usize) << (7 - 2 * l)) & 256);
                grid8_32(IQ3S_GRID, i1, &mut g1);
                grid8_32(IQ3S_GRID, i2, &mut g2);
                let signs = block[signs_off + l];
                for j in 0..4 {
                    out[idx + j] = db * g1[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    out[idx + j + 4] = db * g2[j] as f32 * if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                }
                idx += 8;
            }
            qs_off += 8;
            signs_off += 4;
        }
        qh_off += 2;
    }
    out
}

/// IQ1_S: f16 d + 32 qs + 16 qh(u16) = 50 bytes.
pub fn dequant_iq1_s(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 50 { return out; }
    let d = f16(block, 0);
    let mut idx = 0usize;
    for ib in 0..8 {
        let qh = u16le(block, 2 + 32 + 2 * ib);
        let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
        let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        for l in 0..4 {
            let gi = block[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let v = IQ1S_GRID[gi % IQ1S_GRID.len()];
            for j in 0..8 {
                let byte = ((v >> (8 * j)) & 0xff) as u8 as i8;
                out[idx] = dl * (byte as f32 + delta);
                idx += 1;
            }
        }
    }
    out
}

/// IQ1_M: 32 qs + 16 qh + 8 scales = 56 bytes (sem d f16 próprio; d vem dos scales).
pub fn dequant_iq1_m(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 56 { return out; }
    let sc_off = 32 + 16;
    let s0 = u16le(block, sc_off);
    let s1 = u16le(block, sc_off + 2);
    let s2 = u16le(block, sc_off + 4);
    let s3 = u16le(block, sc_off + 6);
    let scale_u16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
    let d = crate::read_f16(&scale_u16.to_le_bytes());
    let mut idx = 0usize;
    for ib in 0..8 {
        let sc = u16le(block, sc_off + 2 * (ib / 2));
        let sh = 6 * (ib % 2);
        let dl1 = d * (2.0 * ((sc >> sh) & 0x7) as f32 + 1.0);
        let dl2 = d * (2.0 * ((sc >> (sh + 3)) & 0x7) as f32 + 1.0);
        let qh0 = block[32 + 2 * ib];
        let qh1 = block[32 + 2 * ib + 1];
        let indices = [
            block[4 * ib] as usize | (((qh0 as usize) << 8) & 0x700),
            block[4 * ib + 1] as usize | (((qh0 as usize) << 4) & 0x700),
            block[4 * ib + 2] as usize | (((qh1 as usize) << 8) & 0x700),
            block[4 * ib + 3] as usize | (((qh1 as usize) << 4) & 0x700),
        ];
        let deltas = [
            if qh0 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if qh0 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if qh1 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if qh1 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let v = IQ1S_GRID[indices[l] % IQ1S_GRID.len()];
            for j in 0..8 {
                let byte = ((v >> (8 * j)) & 0xff) as u8 as i8;
                out[idx] = dl * (byte as f32 + deltas[l]);
                idx += 1;
            }
        }
    }
    out
}

/// IQ4_NL: bloco de 32: f16 d + 16 bytes nibbles não-lineares (18 bytes).
pub fn dequant_iq4_nl(block: &[u8]) -> [f32; 32] {
    let mut out = [0.0f32; 32];
    if block.len() < 18 { return out; }
    let d = f16(block, 0);
    for j in 0..16 {
        let b = block[2 + j];
        out[j] = d * KVALUES_IQ4NL[(b & 0xf) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
    }
    out
}

/// IQ4_XS: f16 d + u16 scales_h + 4 scales_l + 128 qs = 136 bytes.
pub fn dequant_iq4_xs(block: &[u8]) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    if block.len() < 136 { return out; }
    let d = f16(block, 0);
    let scales_h = u16le(block, 2);
    let mut idx = 0usize;
    for ib in 0..8 {
        let ls = (((block[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as usize) | ((((scales_h >> (2 * ib)) & 3) as usize) << 4);
        let dl = d * (ls as f32 - 32.0);
        for j in 0..16 {
            let b = block[8 + 16 * ib + j];
            out[idx + j] = dl * KVALUES_IQ4NL[(b & 0xf) as usize] as f32;
            out[idx + j + 16] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
        }
        idx += 32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tables_sizes() {
        assert_eq!(KVALUES_IQ4NL.len(), 16);
        assert_eq!(IQ2XXS_GRID.len(), 256);
        assert_eq!(IQ2XS_GRID.len(), 512);
        assert_eq!(IQ2S_GRID.len(), 1024);
        assert_eq!(IQ3XXS_GRID.len(), 256);
        assert_eq!(IQ3S_GRID.len(), 512);
        assert_eq!(IQ1S_GRID.len(), 2048);
        assert_eq!(KSIGNS_IQ2XS.len(), 128);
        assert_eq!(KMASK_IQ2XS.len(), 8);
    }
    #[test]
    fn short_blocks_do_not_panic() {
        let empty: [u8; 0] = [];
        assert!(dequant_q8_k(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_tq2_0(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq2_xxs(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq2_xs(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq2_s(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq3_xxs(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq3_s(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq1_s(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq1_m(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq4_xs(&empty).iter().all(|v| *v == 0.0));
        assert!(dequant_iq4_nl(&empty).iter().all(|v| *v == 0.0));
    }
    #[test]
    fn q8k_and_tq2_known_values() {
        // Q8_K: d=1.0, qs = 0.. -> primeiros valores = qs
        let mut blk = vec![0u8; 292];
        blk[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        blk[4] = 5u8; blk[5] = (-3i8) as u8;
        let out = dequant_q8_k(&blk);
        assert_eq!(out[0], 5.0);
        assert_eq!(out[1], -3.0);
        // TQ2_0: d=1.0 (f16 0x3c00). Loop oficial ggml: p/ cada grupo de 32 bytes,
        // l=0..3 (campos 2b) e m=0..31. byte0=0b11100100 -> campos [0,1,2,3] -> [-1,0,1,2].
        // out[0]=campo l=0 de byte0 = 0 -> -1; out[1]=l=0 de byte1(0) -> -1;
        // out[32]=l=1 de byte0 = 1 -> 0; out[64]=l=2 de byte0 = 2 -> 1; out[96]=l=3 -> 2.
        let mut blk2 = vec![0u8; 66];
        blk2[64] = 0x00; blk2[65] = 0x3c; // d=1.0 no final do bloco
        blk2[0] = 0b11100100;
        let out2 = dequant_tq2_0(&blk2);
        assert_eq!(out2[0], -1.0);
        assert_eq!(out2[1], -1.0);
        assert_eq!(out2[32], 0.0);
        assert_eq!(out2[64], 1.0);
        assert_eq!(out2[96], 2.0);
    }
}
