use anyhow::{anyhow, Result};
use base64::Engine;
use image::ImageEncoder;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureFrame {
    pub width: u32,
    pub height: u32,
    pub png_bytes: Vec<u8>,
    pub monitor_index: usize,
    pub captured_at: String,
}

impl CaptureFrame {
    pub fn base64_png(&self) -> String {
        base64::engine::general_purpose::STANDARD.encode(&self.png_bytes)
    }

    pub fn data_url(&self) -> String {
        format!("data:image/png;base64,{}", self.base64_png())
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &self.png_bytes)?;
        Ok(())
    }
}

pub struct ScreenCapture {
    monitor_index: usize,
    last_width: u32,
    last_height: u32,
}

impl ScreenCapture {
    pub fn new() -> Result<Self> {
        let screens =
            screenshots::Screen::all().map_err(|e| anyhow!("falha ao listar monitores: {e}"))?;
        if screens.is_empty() {
            return Err(anyhow!("nenhum monitor detectado para captura"));
        }
        Ok(Self {
            monitor_index: 0,
            last_width: 0,
            last_height: 0,
        })
    }

    pub fn set_monitor(&mut self, index: usize) -> Result<()> {
        let screens =
            screenshots::Screen::all().map_err(|e| anyhow!("falha ao listar monitores: {e}"))?;
        if index >= screens.len() {
            return Err(anyhow!(
                "monitor {index} não existe (total: {})",
                screens.len()
            ));
        }
        self.monitor_index = index;
        Ok(())
    }

    pub fn info(&self) -> serde_json::Value {
        let screens = screenshots::Screen::all().unwrap_or_default();
        let current = screens.get(self.monitor_index);
        serde_json::json!({
            "monitor_index": self.monitor_index,
            "monitor_count": screens.len(),
            "width": current.map(|s| s.display_info.width).unwrap_or(self.last_width),
            "height": current.map(|s| s.display_info.height).unwrap_or(self.last_height),
            "scale_factor": current.map(|s| s.display_info.scale_factor).unwrap_or(1.0),
        })
    }

    pub fn capture_frame(&mut self) -> Result<CaptureFrame> {
        let screens =
            screenshots::Screen::all().map_err(|e| anyhow!("falha ao listar monitores: {e}"))?;
        let screen = screens
            .get(self.monitor_index)
            .ok_or_else(|| anyhow!("monitor {} não encontrado", self.monitor_index))?;

        let image = screen
            .capture()
            .map_err(|e| anyhow!("falha ao capturar tela: {e}"))?;
        let width = image.width();
        let height = image.height();

        // screenshots 0.8 returns image 0.24 RgbaImage
        let png_bytes = encode_png_rgba(width, height, image.as_raw())?;

        self.last_width = width;
        self.last_height = height;
        Ok(CaptureFrame {
            width,
            height,
            png_bytes,
            monitor_index: self.monitor_index,
            captured_at: chrono::Utc::now().to_rfc3339(),
        })
    }
}

fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut buf);
    encoder
        .write_image(rgba, width, height, image::ColorType::Rgba8)
        .map_err(|e| anyhow!("falha ao codificar PNG: {e}"))?;
    Ok(buf)
}
