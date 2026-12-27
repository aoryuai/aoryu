use aoryu_types::{AoryuError, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::{collections::HashMap, fs::File, path::{Path, PathBuf}};

#[derive(Debug, Clone, Deserialize)]
pub struct StTensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Debug)]
pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Mmap,
    tensors: HashMap<String, StTensorInfo>,
    data_start: usize,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| AoryuError::Io(e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| AoryuError::Io(e))? };
        if mmap.len() < 8 { return Err(AoryuError::Model("safetensors too small".into())); }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let end = 8 + header_len;
        if end > mmap.len() { return Err(AoryuError::Model("safetensors header out of bounds".into())); }
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..end])
            .map_err(|e| AoryuError::Model(format!("safetensors header json: {e}")))?;
        let obj = header.as_object().ok_or_else(|| AoryuError::Model("safetensors header not object".into()))?;
        let mut tensors = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" { continue; }
            let info: StTensorInfo = serde_json::from_value(v.clone())
                .map_err(|e| AoryuError::Model(format!("tensor {k}: {e}")))?;
            tensors.insert(k.clone(), info);
        }
        Ok(Self { path, mmap, tensors, data_start: end })
    }

    pub fn path(&self) -> &Path { &self.path }
    pub fn tensors(&self) -> &HashMap<String, StTensorInfo> { &self.tensors }
    pub fn get(&self, name: &str) -> Option<&StTensorInfo> { self.tensors.get(name) }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.get(name).ok_or_else(|| AoryuError::Model(format!("tensor not found: {name}")))?;
        let a = self.data_start + info.data_offsets[0];
        let b = self.data_start + info.data_offsets[1];
        if b > self.mmap.len() || a > b { return Err(AoryuError::Model(format!("tensor out of bounds: {name}"))); }
        Ok(&self.mmap[a..b])
    }
}
