//! AORYU Engine — motor de inferência local nativo em Rust.
//!
//! Sem llama.cpp e sem runtime externo: lê GGUF diretamente, desquantiza
//! blocos K-quant sob demanda, tokeniza BPE e executa o forward pass do
//! transformer na CPU (atenção GQA com KV cache, RoPE, SwiGLU) com geração
//! incremental. Esta é a base do motor próprio; GPU e mais arquiteturas
//! entram depois.

pub mod cuda;
pub mod device;
pub mod dlss;
pub mod gguf;
pub mod model;
pub mod quant;
pub mod quant_tables;
pub mod quantize;
pub mod tokenizer;

pub use device::{detect_device_report, DevicePreference, DeviceReport};
pub use dlss::{detect_dlss, render_resolution, upscale_rgba, DlssPreset, DlssReport};
pub use gguf::{GgufFile, MetaValue, TensorInfo, TensorType};
pub use model::{print_stream, Engine, GenerateOptions, ModelConfig};
pub use quant::{dequant_row, f16_to_f32, matvec};
pub use quantize::{gguf_to_bytes, quantize_gguf, quantize_row, QuantizeKind, QuantizeReport};
pub use tokenizer::Tokenizer;
