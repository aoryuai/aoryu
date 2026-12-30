//! Leitor GGUF (v2/v3) completo: metadados, tensores e dados.
//!
//! O arquivo inteiro é lido para memória uma vez; os tensores são fatias
//! (`offset` absoluto + tamanho) desse buffer, sem cópias adicionais.

use aoryu_core::{AoryuError, Result};
use std::collections::HashMap;
use std::path::Path;

pub const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone)]
pub enum MetaValue {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::Uint(v) => Some(*v),
            MetaValue::Int(v) if *v >= 0 => Some(*v as u64),
            MetaValue::Float(v) if *v >= 0.0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::Float(v) => Some(*v),
            MetaValue::Uint(v) => Some(*v as f64),
            MetaValue::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_strings(&self) -> Option<Vec<String>> {
        match self {
            MetaValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_str()?.to_string());
                }
                Some(out)
            }
            _ => None,
        }
    }
    pub fn as_i64s(&self) -> Option<Vec<i64>> {
        match self {
            MetaValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    let v = match it {
                        MetaValue::Uint(v) => *v as i64,
                        MetaValue::Int(v) => *v,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(out)
            }
            _ => None,
        }
    }
    pub fn as_u64s(&self) -> Option<Vec<u64>> {
        match self {
            MetaValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_u64()?);
                }
                Some(out)
            }
            _ => None,
        }
    }
    /// Representação curta para `engine info` (sem despejar arrays gigantes).
    pub fn summary(&self) -> String {
        match self {
            MetaValue::Uint(v) => v.to_string(),
            MetaValue::Int(v) => v.to_string(),
            MetaValue::Float(v) => format!("{v}"),
            MetaValue::Bool(v) => v.to_string(),
            MetaValue::String(s) => {
                let t: String = s.chars().take(80).collect();
                if s.chars().count() > 80 {
                    format!("{t}… ({} chars)", s.chars().count())
                } else {
                    t
                }
            }
            MetaValue::Array(items) => format!("[array de {} itens]", items.len()),
        }
    }
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    I8,
    I16,
    I32,
    I64,
    F64,
    BF16,
    IQ2_XXS,
    IQ4_NL,
    Other(u32),
}

impl TensorType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            3 => TensorType::Q4_1,
            6 => TensorType::Q5_0,
            7 => TensorType::Q5_1,
            8 => TensorType::Q8_0,
            10 => TensorType::Q2_K,
            11 => TensorType::Q3_K,
            12 => TensorType::Q4_K,
            13 => TensorType::Q5_K,
            14 => TensorType::Q6_K,
            15 => TensorType::Q8_K,
            16 => TensorType::IQ2_XXS,
            20 => TensorType::IQ4_NL,
            24 => TensorType::I8,
            25 => TensorType::I16,
            26 => TensorType::I32,
            27 => TensorType::I64,
            28 => TensorType::F64,
            30 => TensorType::BF16,
            other => TensorType::Other(other),
        }
    }

    pub fn name(&self) -> String {
        match self {
            TensorType::F32 => "F32".into(),
            TensorType::F16 => "F16".into(),
            TensorType::Q4_0 => "Q4_0".into(),
            TensorType::Q4_1 => "Q4_1".into(),
            TensorType::Q5_0 => "Q5_0".into(),
            TensorType::Q5_1 => "Q5_1".into(),
            TensorType::Q8_0 => "Q8_0".into(),
            TensorType::Q2_K => "Q2_K".into(),
            TensorType::Q3_K => "Q3_K".into(),
            TensorType::Q4_K => "Q4_K".into(),
            TensorType::Q5_K => "Q5_K".into(),
            TensorType::Q6_K => "Q6_K".into(),
            TensorType::Q8_K => "Q8_K".into(),
            TensorType::I8 => "I8".into(),
            TensorType::I16 => "I16".into(),
            TensorType::I32 => "I32".into(),
            TensorType::I64 => "I64".into(),
            TensorType::F64 => "F64".into(),
            TensorType::BF16 => "BF16".into(),
            TensorType::IQ2_XXS => "IQ2_XXS".into(),
            TensorType::IQ4_NL => "IQ4_NL".into(),
            TensorType::Other(v) => format!("tipo#{v}"),
        }
    }

    /// (elementos por bloco, bytes por bloco). `None` = tipo desconhecido.
    pub fn block_layout(&self) -> Option<(usize, usize)> {
        match self {
            TensorType::F32 => Some((1, 4)),
            TensorType::F16 => Some((1, 2)),
            TensorType::BF16 => Some((1, 2)),
            TensorType::IQ2_XXS => Some((256, 66)),
            TensorType::IQ4_NL => Some((32, 18)),
            TensorType::I8 => Some((1, 1)),
            TensorType::I16 => Some((1, 2)),
            TensorType::I32 => Some((1, 4)),
            TensorType::I64 => Some((1, 8)),
            TensorType::F64 => Some((1, 8)),
            TensorType::Q4_0 => Some((32, 18)),
            TensorType::Q4_1 => Some((32, 20)),
            TensorType::Q5_0 => Some((32, 22)),
            TensorType::Q5_1 => Some((32, 24)),
            TensorType::Q8_0 => Some((32, 34)),
            TensorType::Q2_K => Some((256, 84)),
            TensorType::Q3_K => Some((256, 110)),
            TensorType::Q4_K => Some((256, 144)),
            TensorType::Q5_K => Some((256, 176)),
            TensorType::Q6_K => Some((256, 210)),
            TensorType::Q8_K => Some((256, 292)),
            TensorType::Other(_) => None,
        }
    }

    /// Bytes de uma linha com `cols` elementos (blocos alinhados à linha).
    pub fn row_byte_len(&self, cols: usize) -> Option<usize> {
        let (be, bb) = self.block_layout()?;
        if be == 0 || cols % be != 0 {
            return None;
        }
        Some((cols / be) * bb)
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: TensorType,
    /// Offset absoluto no buffer do arquivo.
    pub offset: usize,
    pub n_elements: u64,
    pub byte_size: usize,
}

impl TensorInfo {
    /// Dimensões no estilo ggml: dims[0] = ne0 = colunas (eixo contíguo).
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }
    pub fn rows(&self) -> usize {
        self.dims.get(1).copied().unwrap_or(1) as usize
    }
}

pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    /// Conteúdo integral do arquivo GGUF.
    pub data: Vec<u8>,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .map_err(|e| AoryuError::other(format!("falha ao ler GGUF {}: {e}", path.display())))?;
        Self::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let mut c = Cur { b: &data, p: 0 };
        if c.take(4)? != b"GGUF" {
            return Err(AoryuError::other("não é um arquivo GGUF (magic inválido)"));
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(AoryuError::other(format!(
                "GGUF v{version} não suportado (esperado 2 ou 3)"
            )));
        }
        let tensor_count = c.u64()? as usize;
        let kv_count = c.u64()? as usize;
        if kv_count > 1_000_000 || tensor_count > 1_000_000 {
            return Err(AoryuError::other(
                "GGUF: contagem de metadados/tensores absurda",
            ));
        }
        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = c.value(ty)?;
            metadata.insert(key, val);
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|v| *v > 0 && *v <= 1 << 20)
            .unwrap_or(DEFAULT_ALIGNMENT);
        // Lê os descritores de tensor (antes de calcular o início dos dados).
        struct RawTensor {
            name: String,
            dims: Vec<u64>,
            ty_u32: u32,
            offset: u64,
        }
        let mut raw = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            if nd > 8 {
                return Err(AoryuError::other(format!(
                    "GGUF: tensor '{name}' com {nd} dimensões"
                )));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ty_u32 = c.u32()?;
            let offset = c.u64()?;
            raw.push(RawTensor {
                name,
                dims,
                ty_u32,
                offset,
            });
        }
        let data_start = align_up(c.p, alignment);
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);
        for t in raw {
            let ty = TensorType::from_u32(t.ty_u32);
            let n_elements: u64 = t.dims.iter().product();
            let (be, bb) = ty.block_layout().ok_or_else(|| {
                AoryuError::other(format!(
                    "GGUF: tensor '{}' usa tipo '{}' não suportado pelo motor nativo",
                    t.name,
                    ty.name()
                ))
            })?;
            if n_elements % be as u64 != 0 {
                return Err(AoryuError::other(format!(
                    "GGUF: tensor '{}' tem {} elementos, não múltiplo do bloco {be} de {}",
                    t.name,
                    n_elements,
                    ty.name()
                )));
            }
            let byte_size = (n_elements / be as u64) as usize * bb;
            let offset = data_start.checked_add(t.offset as usize).ok_or_else(|| {
                AoryuError::other(format!("GGUF: offset inválido no tensor '{}'", t.name))
            })?;
            if offset + byte_size > data.len() {
                return Err(AoryuError::other(format!(
                    "GGUF truncado: tensor '{}' termina em {} além do arquivo ({})",
                    t.name,
                    offset + byte_size,
                    data.len()
                )));
            }
            let idx = tensors.len();
            index.insert(t.name.clone(), idx);
            tensors.push(TensorInfo {
                name: t.name,
                dims: t.dims,
                ty,
                offset,
                n_elements,
                byte_size,
            });
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            index,
            data,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_data(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensor(name)?;
        Some(&self.data[t.offset..t.offset + t.byte_size])
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }

    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(|v| v.as_f64())
    }
}

fn align_up(pos: usize, align: usize) -> usize {
    if align <= 1 {
        return pos;
    }
    (pos + align - 1) / align * align
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            return Err(AoryuError::other(
                "GGUF truncado: fim de arquivo inesperado",
            ));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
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
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        if len > 100_000_000 {
            return Err(AoryuError::other(format!(
                "GGUF: string grande demais ({len} bytes)"
            )));
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).to_string())
    }
    fn value(&mut self, ty: u32) -> Result<MetaValue> {
        let v = match ty {
            0 => MetaValue::Uint(self.u8()? as u64),
            1 => MetaValue::Int(self.i8()? as i64),
            2 => MetaValue::Uint(self.u16()? as u64),
            3 => MetaValue::Int(self.i16()? as i64),
            4 => MetaValue::Uint(self.u32()? as u64),
            5 => MetaValue::Int(self.i32()? as i64),
            6 => MetaValue::Float(self.f32()? as f64),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                if n > 200_000_000 {
                    return Err(AoryuError::other("GGUF: array de metadados grande demais"));
                }
                if elem_ty == 9 {
                    return Err(AoryuError::other("GGUF: array aninhado não suportado"));
                }
                // Alocação incremental evita capacity absurda em arquivo corrompido.
                let mut items = Vec::with_capacity(n.min(1_000_000));
                for _ in 0..n {
                    items.push(self.value(elem_ty)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::Uint(self.u64()?),
            11 => MetaValue::Int(self.i64()?),
            12 => MetaValue::Float(self.f64()?),
            other => {
                return Err(AoryuError::other(format!(
                    "GGUF: tipo de metadado desconhecido {other}"
                )))
            }
        };
        Ok(v)
    }
}
