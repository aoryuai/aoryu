//! Leitor mínimo do cabeçalho GGUF (v2/v3) para planejamento de carga.
//!
//! Lê apenas metadados (arquitetura, nº de camadas, contexto, embedding,
//! heads/KV heads) — nunca os tensores. É o suficiente para o auto-fit
//! GPU×CPU estimar quantas camadas cabem no orçamento de VRAM antes de
//! lançar o llama-server (o `--fit` interno do llama.cpp refina o resto).

use aoryu_core::{AoryuError, Result};
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufInfo {
    pub architecture: Option<String>,
    pub block_count: Option<u64>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub file_size_mb: u64,
}

struct Reader<R: Read> {
    inner: R,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; n];
        self.inner
            .read_exact(&mut buf)
            .map_err(|e| AoryuError::other(format!("GGUF truncado/inválido: {e}")))?;
        Ok(buf)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        if len > 1_000_000 {
            return Err(AoryuError::other(format!(
                "GGUF: string de metadado grande demais ({len})"
            )));
        }
        Ok(String::from_utf8_lossy(&self.bytes(len)?).to_string())
    }
    /// Pula um valor pelo tipo GGUF (tipos 0..=12 da spec).
    fn skip_value(&mut self, ty: u32) -> Result<()> {
        match ty {
            0 | 1 | 7 => {
                self.u8()?;
            }
            2 | 3 => {
                self.u16()?;
            }
            4 | 5 | 6 => {
                self.bytes(4)?;
            }
            10 | 11 | 12 => {
                self.bytes(8)?;
            }
            8 => {
                self.string()?;
            }
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()?;
                if n > 10_000_000 {
                    return Err(AoryuError::other("GGUF: array grande demais"));
                }
                for _ in 0..n {
                    if elem_ty == 8 {
                        self.string()?;
                    } else if elem_ty == 9 {
                        return Err(AoryuError::other("GGUF: array aninhado não suportado"));
                    } else {
                        self.skip_value(elem_ty)?;
                    }
                }
            }
            other => {
                return Err(AoryuError::other(format!(
                    "GGUF: tipo de metadado desconhecido {other}"
                )))
            }
        }
        Ok(())
    }
}

/// Lê um valor numérico escalar (u32/i32/u64...) como u64 quando aplicável.
fn scalar_u64<R: Read>(r: &mut Reader<R>, ty: u32) -> Result<Option<u64>> {
    let v = match ty {
        0 => Some(r.u8()? as u64),
        1 => Some(r.i8()? as u64),
        2 => Some(r.u16()? as u64),
        3 => Some(r.i16()? as u64),
        4 => Some(r.u32()? as u64),
        5 => Some(r.i32()? as u64),
        10 => Some(r.u64()?),
        11 => Some(r.i64()? as u64),
        _ => {
            r.skip_value(ty)?;
            None
        }
    };
    Ok(v)
}

pub fn parse_gguf_header(path: &Path) -> Result<GgufInfo> {
    let file = std::fs::File::open(path)?;
    let file_size_mb = std::fs::metadata(path)
        .map(|m| m.len() / 1024 / 1024)
        .unwrap_or(0);
    // BufReader: sem ele cada campo vira um syscall (vocab de 250k tokens = ~500k leituras).
    let mut file = std::io::BufReader::new(file);
    let mut r = Reader { inner: &mut file };
    let magic = r.bytes(4)?;
    if magic != b"GGUF" {
        return Err(AoryuError::other(format!(
            "{path:?}: não é um arquivo GGUF (magic inválido)"
        )));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(AoryuError::other(format!(
            "GGUF v{version} não suportado (esperado 2 ou 3)"
        )));
    }
    let _tensor_count = r.u64()?;
    let kv_count = r.u64()?;
    if kv_count > 100_000 {
        return Err(AoryuError::other(format!(
            "GGUF: nº de metadados absurdo ({kv_count})"
        )));
    }
    let mut info = GgufInfo {
        file_size_mb,
        ..Default::default()
    };
    let mut arch: Option<String> = None;
    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32()?;
        if key == "general.architecture" {
            if ty == 8 {
                arch = Some(r.string()?);
                info.architecture = arch.clone();
                continue;
            }
            r.skip_value(ty)?;
            continue;
        }
        // Chaves dependentes da arquitetura: <arch>.block_count etc.
        let suffix = key.rsplit('.').next().unwrap_or("");
        let wanted_suffix = matches!(
            suffix,
            "block_count" | "context_length" | "embedding_length"
        ) || key.ends_with(".attention.head_count")
            || key.ends_with(".attention.head_count_kv");
        if wanted_suffix {
            if let Some(v) = scalar_u64(&mut r, ty)? {
                if key.ends_with("block_count") {
                    info.block_count = Some(v);
                } else if key.ends_with("context_length") {
                    info.context_length = Some(v);
                } else if key.ends_with("embedding_length") {
                    info.embedding_length = Some(v);
                } else if key.ends_with("head_count_kv") {
                    info.head_count_kv = Some(v);
                } else if key.ends_with("head_count") {
                    info.head_count = Some(v);
                }
            }
            continue;
        }
        r.skip_value(ty)?;
    }
    Ok(info)
}

/// Bytes por elemento do KV conforme o tipo (`-ctk/-ctv` do llama.cpp).
pub fn kv_bytes_per_elem(kv_type: &str) -> f64 {
    match kv_type.trim().to_ascii_lowercase().as_str() {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" | "q5_0" | "q5_1" | "f8_e4m3" => 1.0,
        "q4_0" | "q4_1" | "iq4_nl" => 0.5,
        _ => 2.0,
    }
}

/// Estima o auto-fit de camadas GPU respeitando o orçamento de VRAM.
///
/// Heurística documentada (o `--fit` do llama.cpp faz o ajuste fino):
/// pesos ≈ tamanho do arquivo distribuídos por (camadas + 1) (embedding/saída
/// contam como ~1 camada); KV estimado pelos metadados quando presentes
/// (senão reserva de 10% do orçamento); buffers de computação = 256 MiB.
pub fn recommend_gpu_layers(
    info: &GgufInfo,
    ctx_size: u64,
    vram_budget_mb: u64,
    kv_type: &str,
) -> Option<u32> {
    let layers = info.block_count? as f64;
    if layers <= 0.0 || info.file_size_mb == 0 || vram_budget_mb == 0 {
        return None;
    }
    let size = info.file_size_mb as f64;
    let per_layer = size / (layers + 1.0);
    let kv_mb = match (
        info.embedding_length,
        info.head_count_kv.or(info.head_count),
        info.head_count.or(info.head_count_kv),
    ) {
        (Some(emb), Some(heads_kv), Some(heads)) if emb > 0 && heads_kv > 0 && heads > 0 => {
            // head_dim deriva de head_count (atenção completa), não do KV.
            let head_dim = emb as f64 / heads as f64;
            let per_token = layers * heads_kv as f64 * head_dim * 2.0 * kv_bytes_per_elem(kv_type);
            ctx_size as f64 * per_token / 1_000_000.0
        }
        _ => vram_budget_mb as f64 * 0.10,
    };
    let avail = vram_budget_mb as f64 - kv_mb - 256.0;
    if avail <= 0.0 {
        return Some(0);
    }
    let ngl = (avail / per_layer).floor().clamp(0.0, layers);
    Some(ngl as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn w_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn w_kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
        w_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn w_kv_str(buf: &mut Vec<u8>, key: &str, v: &str) {
        w_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        w_str(buf, v);
    }

    fn sample_gguf(dir: &std::path::Path) -> std::path::PathBuf {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&6u64.to_le_bytes()); // kv_count
        w_kv_str(&mut b, "general.architecture", "qwen2");
        w_kv_u32(&mut b, "qwen2.block_count", 28);
        w_kv_u32(&mut b, "qwen2.context_length", 32768);
        w_kv_u32(&mut b, "qwen2.embedding_length", 1536);
        w_kv_u32(&mut b, "qwen2.attention.head_count", 12);
        w_kv_u32(&mut b, "qwen2.attention.head_count_kv", 2);
        let p = dir.join("tiny.gguf");
        std::fs::write(&p, b).unwrap();
        p
    }

    #[test]
    fn parses_header_metadata() {
        let dir = std::env::temp_dir().join(format!("aoryu-gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = sample_gguf(&dir);
        let info = parse_gguf_header(&p).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("qwen2"));
        assert_eq!(info.block_count, Some(28));
        assert_eq!(info.context_length, Some(32768));
        assert_eq!(info.embedding_length, Some(1536));
        assert_eq!(info.head_count, Some(12));
        assert_eq!(info.head_count_kv, Some(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_bad_magic() {
        let dir = std::env::temp_dir().join(format!("aoryu-gguf-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad.gguf");
        std::fs::write(&p, b"NOPE1234").unwrap();
        assert!(parse_gguf_header(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_fit_clamps_to_layers_and_budget() {
        let info = GgufInfo {
            architecture: Some("qwen2".into()),
            block_count: Some(28),
            context_length: Some(32768),
            embedding_length: Some(1536),
            head_count: Some(12),
            head_count_kv: Some(2),
            file_size_mb: 1065,
        };
        // Budget folgado: todas as camadas.
        assert_eq!(recommend_gpu_layers(&info, 8192, 10444, "q8_0"), Some(28));
        // Budget apertado (600 MB): KV q8_0 ≈ 117MB + 256 buffers → ~6 camadas.
        let ngl = recommend_gpu_layers(&info, 8192, 600, "q8_0").unwrap();
        assert!((4..=8).contains(&ngl), "ngl={ngl} fora da faixa esperada");
        // f16 dobra o KV: menos camadas que q8_0 no mesmo budget.
        let ngl_f16 = recommend_gpu_layers(&info, 8192, 600, "f16").unwrap();
        assert!(
            ngl_f16 <= ngl,
            "f16 deveria caber menos: {ngl_f16} vs {ngl}"
        );
    }
}
