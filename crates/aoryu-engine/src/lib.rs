//! AORYU Engine — motor de inferência local nativo em Rust.
//!
//! Sem llama.cpp e sem runtime externo: lê GGUF diretamente, desquantiza
//! blocos K-quant sob demanda, tokeniza BPE e executa o forward pass do
//! transformer na CPU (atenção GQA com KV cache, RoPE, SwiGLU) com geração
//! incremental. Esta é a base do motor próprio; GPU e mais arquiteturas
//! entram depois.

pub mod cuda;
pub mod device;
pub mod gguf;
pub mod model;
pub mod quant;
pub mod tokenizer;

pub use device::{detect_device_report, DevicePreference, DeviceReport};
pub use gguf::{GgufFile, MetaValue, TensorInfo, TensorType};
pub use model::{print_stream, Engine, GenerateOptions, ModelConfig};
pub use quant::{dequant_row, f16_to_f32, matvec};
pub use tokenizer::Tokenizer;
