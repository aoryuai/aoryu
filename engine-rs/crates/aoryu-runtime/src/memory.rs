use aoryu_gguf::GgufFile;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum KvType { F32, F16, Int8, Int4 }
impl KvType { pub fn bytes_per_value(self) -> f64 { match self { Self::F32=>4.0, Self::F16=>2.0, Self::Int8=>1.0, Self::Int4=>0.5 } } }

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum OffloadPolicy { GpuOnly, CpuOffload, Streaming }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    pub context_tokens: u64,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub storage_bytes: u64,
    pub gpu_layers: i32,
    pub kv_type: KvType,
    pub page_tokens: u32,
    pub safety_fraction: f64,
    pub offload: OffloadPolicy,
}
impl Default for MemoryConfig {
    fn default() -> Self { Self { context_tokens: 32768, vram_bytes: 12*1024*1024*1024, ram_bytes: 32*1024*1024*1024, storage_bytes: 0, gpu_layers: -1, kv_type: KvType::F16, page_tokens: 256, safety_fraction: 0.12, offload: OffloadPolicy::CpuOffload } }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub architecture: String,
    pub tensor_count: usize,
    pub file_bytes: u64,
    pub mapped_weight_bytes: u64,
    pub estimated_f32_bytes: u64,
    pub layers: u64,
    pub embedding: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub kv_bytes: u64,
    pub kv_page_bytes: u64,
    pub estimated_gpu_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub required_storage_bytes: u64,
    pub gpu_layers_that_fit: u64,
    pub fits_vram: bool,
    pub fits_ram: bool,
    pub fits_storage: bool,
    pub warnings: Vec<String>,
}
fn u64meta(g: &GgufFile, arch: &str, suffix: &str, fallback: u64) -> u64 {
    [format!("{arch}.{suffix}"), suffix.to_string()].iter().find_map(|k| g.get(k).and_then(|v| v.as_u64())).unwrap_or(fallback)
}

/// Planeja sem carregar/dequantizar tensors. O payload GGUF continua mmap-backed.
pub fn plan_gguf(g: &GgufFile, cfg: &MemoryConfig) -> MemoryPlan {
    let arch = g.arch().unwrap_or("unknown").to_string();
    let mut mapped = 0u64; let mut f32 = 0u64;
    for t in g.tensors() { let n=t.payload_bytes().unwrap_or(0); mapped=mapped.saturating_add(n); f32=f32.saturating_add(t.elements().saturating_mul(4)); }
    let layers=u64meta(g,&arch,"block_count",0);
    let emb=u64meta(g,&arch,"embedding_length",u64meta(g,&arch,"d_model",4096));
    let heads=u64meta(g,&arch,"attention.head_count",u64meta(g,&arch,"head_count",32));
    let kv_heads=u64meta(g,&arch,"attention.head_count_kv",heads);
    let head_dim=u64meta(g,&arch,"attention.key_length",(emb/heads.max(1)).max(1));
    let kv_values=cfg.context_tokens.saturating_mul(layers).saturating_mul(kv_heads).saturating_mul(head_dim).saturating_mul(2);
    let kv_bytes=(kv_values as f64 * cfg.kv_type.bytes_per_value()).ceil() as u64;
    let page_values=(cfg.page_tokens as u64).saturating_mul(layers).saturating_mul(kv_heads).saturating_mul(head_dim).saturating_mul(2);
    let page_bytes=(page_values as f64*cfg.kv_type.bytes_per_value()).ceil() as u64;
    let safety_v=(cfg.vram_bytes as f64*(1.0-cfg.safety_fraction)) as u64;
    let safety_r=(cfg.ram_bytes as f64*(1.0-cfg.safety_fraction)) as u64;
    let per_layer=if layers>0 { mapped/layers } else { mapped };
    let gpu_budget=safety_v.saturating_sub(kv_bytes);
    let fit=if per_layer==0 {0} else { (gpu_budget/per_layer).min(layers) };
    let requested=if cfg.gpu_layers<0 {layers} else {(cfg.gpu_layers as u64).min(layers)};
    let gpu_weights=per_layer.saturating_mul(requested.min(fit));
    let ram_weights=if cfg.offload==OffloadPolicy::GpuOnly {0} else {mapped.saturating_sub(gpu_weights)};
    let working=(emb.saturating_mul(4)).saturating_add(64*1024*1024);
    let required_ram=ram_weights.saturating_add(kv_bytes).saturating_add(working);
    let required_storage=if mapped>cfg.ram_bytes {mapped.saturating_sub(cfg.ram_bytes)} else {0};
    let mut warnings=Vec::new();
    if f32>mapped.saturating_mul(2) { warnings.push("Não dequantizar o modelo inteiro: isso pode multiplicar a RAM; use Raw/mmap e dequantização por tile.".into()); }
    if requested>fit { warnings.push(format!("{} camadas solicitadas na GPU, mas só {} cabem no orçamento estimado; use CPU offload/streaming.",requested,fit)); }
    if kv_bytes>cfg.vram_bytes { warnings.push("KV excede a VRAM mesmo antes dos pesos; use KV int8/int4, janela deslizante ou RAM paginada.".into()); }
    if required_ram> safety_r { warnings.push("RAM insuficiente para manter todos os pesos fora da GPU; armazenamento mmap/streaming será necessário.".into()); }
    MemoryPlan { architecture:arch, tensor_count:g.tensors().len(), file_bytes:g.file_size(), mapped_weight_bytes:mapped, estimated_f32_bytes:f32, layers, embedding:emb, heads, kv_heads, head_dim, kv_bytes, kv_page_bytes:page_bytes, estimated_gpu_bytes:gpu_weights.saturating_add(kv_bytes), estimated_ram_bytes:required_ram, required_storage_bytes:required_storage, gpu_layers_that_fit:fit, fits_vram:gpu_weights.saturating_add(kv_bytes)<=safety_v, fits_ram:required_ram<=safety_r, fits_storage:cfg.storage_bytes==0 || required_storage<=cfg.storage_bytes, warnings }
}

#[cfg(test)]
mod tests { use super::*; #[test] fn kv_scales_with_context_and_format() { let a=KvType::F32.bytes_per_value(); let b=KvType::Int4.bytes_per_value(); assert_eq!(a,8.0*b); } }
