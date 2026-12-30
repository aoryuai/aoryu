//! Suporte DLSS (NVIDIA NGX) + upscaler espacial de fallback.
//!
//! DLSS temporal (NGX) exige: runtime `nvngx.dll` do driver, um ProjectId
//! de aplicação registrado na NVIDIA e uma superfície de renderização
//! (D3D11/D3D12/Vulkan/CUDA) com G-buffers (cor, profundidade, motion
//! vectors, jitter). Este módulo implementa tudo que é verificável sem o
//! SDK: detecção da GPU/geração RTX, localização das DLLs NGX no driver,
//! probe dos símbolos exportados (Init/CreateFeature/EvaluateFeature por
//! backend), presets oficiais e o relatório de prontidão. A avaliação
//! temporal em si fica atrás de `dlss_project_id` configurado (ver
//! [`DlssReport::notes`]) — sem ProjectId registrado o NGX recusa o Init, e
//! os headers do SDK são necessários para os parâmetros de avaliação.
//!
//! Enquanto isso, [`upscale_rgba`] é o caminho funcional: upscaler espacial
//! (Catmull-Rom separável + sharpening opcional) para frames RGBA8, usado
//! quando o DLSS temporal não está disponível.

use aoryu_core::{AoryuError, Result};
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DlssPreset {
    UltraPerformance,
    Performance,
    Balanced,
    Quality,
    UltraQuality,
    Dlaa,
    Auto,
}

impl DlssPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "ultra_performance" | "ultraperformance" | "up" | "ultra" => {
                Some(Self::UltraPerformance)
            }
            "performance" | "perf" | "p" => Some(Self::Performance),
            "balanced" | "b" => Some(Self::Balanced),
            "quality" | "q" => Some(Self::Quality),
            "ultra_quality" | "ultraquality" | "uq" => Some(Self::UltraQuality),
            "dlaa" | "native" => Some(Self::Dlaa),
            "auto" => Some(Self::Auto),
            "off" | "none" => None,
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::UltraPerformance => "Ultra Performance",
            Self::Performance => "Performance",
            Self::Balanced => "Balanced",
            Self::Quality => "Quality",
            Self::UltraQuality => "Ultra Quality",
            Self::Dlaa => "DLAA (nativo)",
            Self::Auto => "Auto",
        }
    }

    /// Fator de escala de renderização (resolução de entrada / saída).
    /// Valores canônicos dos presets DLSS; o NGX refina por resolução via
    /// `GetOptimalSettings` quando inicializado.
    pub fn render_scale(&self) -> f32 {
        match self {
            Self::UltraPerformance => 1.0 / 3.0,
            Self::Performance => 0.5,
            Self::Balanced => 0.58,
            Self::Quality => 0.67,
            Self::UltraQuality => 0.77,
            Self::Dlaa => 1.0,
            Self::Auto => 0.67, // Auto cai em Quality como ponto de partida
        }
    }
}

/// Resolução de renderização para um preset e uma saída alvo.
pub fn render_resolution(out_w: u32, out_h: u32, preset: DlssPreset) -> (u32, u32) {
    let s = preset.render_scale();
    (
        ((out_w as f32 * s).round() as u32).max(1),
        ((out_h as f32 * s).round() as u32).max(1),
    )
}

// ---------------------------------------------------------------------------
// Detecção NGX / DLSS
// ---------------------------------------------------------------------------

/// Símbolos NGX verificados nos exports reais do `nvngx.dll` do driver.
const NGX_PROBE_SYMBOLS: &[&str] = &[
    "NVSDK_NGX_CUDA_Init",
    "NVSDK_NGX_CUDA_CreateFeature",
    "NVSDK_NGX_CUDA_EvaluateFeature",
    "NVSDK_NGX_D3D11_Init",
    "NVSDK_NGX_D3D11_CreateFeature",
    "NVSDK_NGX_D3D11_EvaluateFeature",
    "NVSDK_NGX_D3D12_Init",
    "NVSDK_NGX_D3D12_CreateFeature",
    "NVSDK_NGX_D3D12_EvaluateFeature",
    "NVSDK_NGX_VULKAN_Init",
    "NVSDK_NGX_VULKAN_CreateFeature",
    "NVSDK_NGX_VULKAN_EvaluateFeature",
];

#[derive(Debug, Clone)]
pub struct DlssReport {
    pub gpu_name: Option<String>,
    /// Geração RTX detectada (2=RTX 20, 3=RTX 30, 4=RTX 40, 5=RTX 50); None fora de RTX.
    pub rtx_generation: Option<u32>,
    pub ngx_dll_path: Option<PathBuf>,
    pub dlssg_dll_path: Option<PathBuf>,
    /// Símbolos NGX encontrados na DLL do driver (probe por GetProcAddress).
    pub ngx_symbols: Vec<String>,
    /// Super Resolution temporal disponível em princípio: GPU NVIDIA com
    /// suporte + runtime NGX presente. A avaliação exige ProjectId e G-buffers.
    pub sr_supported: bool,
    /// Frame Generation: exige RTX 40+ (hardware) + `nvngx_dlssg.dll`.
    pub frame_gen_supported: bool,
    pub notes: Vec<String>,
}

impl DlssReport {
    pub fn ngx_present(&self) -> bool {
        self.ngx_dll_path.is_some()
    }
    pub fn has_backend(&self, backend: &str) -> bool {
        self.ngx_symbols
            .iter()
            .any(|s| s.contains(&format!("NGX_{backend}_")))
    }
}

/// Geração RTX a partir do nome da GPU ("NVIDIA GeForce RTX 3060" -> 3).
pub fn parse_rtx_generation(gpu_name: &str) -> Option<u32> {
    let up = gpu_name.to_ascii_uppercase();
    let pos = up.find("RTX")?;
    let rest = up[pos + 3..].trim_start();
    rest.chars().next()?.to_digit(10)
}

fn system32() -> PathBuf {
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
    PathBuf::from(root).join("System32")
}

/// Localiza uma DLL do driver NVIDIA: System32 ou DriverStore (nv_dispi.inf_*).
pub fn find_driver_dll(name: &str) -> Option<PathBuf> {
    let direct = system32().join(name);
    if direct.exists() {
        return Some(direct);
    }
    let repo = system32().join("DriverStore").join("FileRepository");
    if let Ok(entries) = std::fs::read_dir(&repo) {
        for e in entries.flatten() {
            let p = e.path().join(name);
            if p.exists() && e.file_name().to_string_lossy().contains("nv_dispi") {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(windows)]
fn probe_symbols(dll_path: &std::path::Path) -> Vec<String> {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp: *const u16) -> *mut c_void;
        fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(h: *mut c_void) -> i32;
    }
    let wide: Vec<u16> = dll_path
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect();
    let lib = unsafe { LoadLibraryW(wide.as_ptr()) };
    if lib.is_null() {
        return Vec::new();
    }
    let mut found = Vec::new();
    for sym in NGX_PROBE_SYMBOLS {
        let mut cname = sym.as_bytes().to_vec();
        cname.push(0);
        let p = unsafe { GetProcAddress(lib, cname.as_ptr()) };
        if !p.is_null() {
            found.push(sym.to_string());
        }
    }
    unsafe {
        FreeLibrary(lib);
    }
    found
}

#[cfg(not(windows))]
fn probe_symbols(_dll_path: &std::path::Path) -> Vec<String> {
    Vec::new()
}

/// Relatório DLSS para a GPU informada (None -> detecta via sysinfo).
pub fn detect_dlss_for(gpu_name: Option<&str>) -> DlssReport {
    let owned;
    let name = match gpu_name {
        Some(n) => n.to_string(),
        None => {
            owned = aoryu_core::sysinfo::collect().gpu_name;
            owned.unwrap_or_default()
        }
    };
    let is_nvidia = name.to_ascii_lowercase().contains("nvidia");
    let generation = parse_rtx_generation(&name);
    let ngx_path = find_driver_dll("nvngx.dll");
    let dlssg_path = find_driver_dll("nvngx_dlssg.dll");
    let symbols = ngx_path.as_deref().map(probe_symbols).unwrap_or_default();
    let sr_supported = is_nvidia && generation.map_or(false, |g| g >= 2) && !symbols.is_empty();
    let frame_gen_supported = generation.map_or(false, |g| g >= 4) && dlssg_path.is_some();

    let mut notes = Vec::new();
    if !cfg!(target_os = "windows") {
        notes.push(
            "DLSS/NGX so existe no Windows (driver NVIDIA); realocando p/ upscaler espacial."
                .into(),
        );
    } else if !is_nvidia {
        notes.push(
            "GPU nao-NVIDIA: DLSS indisponivel (FSR/XeSS seriam o caminho equivalente).".into(),
        );
    } else if ngx_path.is_none() {
        notes.push("nvngx.dll nao encontrado no driver; DLSS indisponivel ate instalar/actualizar o driver NVIDIA.".into());
    } else if sr_supported {
        notes.push("NGX presente com backends DLSS (Init/CreateFeature/EvaluateFeature). Avaliacao temporal exige ProjectId registrado na NVIDIA (config dlss_project_id ou AORYU_DLSS_PROJECT_ID) + superficie/G-buffers; ate la o motor usa o upscaler espacial.".into());
    }
    if dlssg_path.is_some() && !frame_gen_supported {
        notes.push("nvngx_dlssg.dll presente, mas Frame Generation exige hardware RTX 40+; DLSS SR segue suportado.".into());
    }
    if generation.is_none() && is_nvidia {
        notes.push(
            "Modelo GTX/sem tensor cores RTX: DLSS SR limitado ou indisponivel nesta GPU.".into(),
        );
    }

    DlssReport {
        gpu_name: if name.is_empty() { None } else { Some(name) },
        rtx_generation: generation,
        ngx_dll_path: ngx_path,
        dlssg_dll_path: dlssg_path,
        ngx_symbols: symbols,
        sr_supported,
        frame_gen_supported,
        notes,
    }
}

pub fn detect_dlss() -> DlssReport {
    detect_dlss_for(None)
}

// ---------------------------------------------------------------------------
// Upscaler espacial (fallback funcional, RGBA8)
// ---------------------------------------------------------------------------

fn catmull_rom(t: f32) -> f32 {
    let t = t.abs();
    if t < 1.0 {
        1.5 * t * t * t - 2.5 * t * t + 1.0
    } else if t < 2.0 {
        -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0
    } else {
        0.0
    }
}

fn axis_weights(src_len: u32, dst_len: u32) -> Vec<[(i32, f32); 4]> {
    let scale = src_len as f32 / dst_len as f32;
    let mut out = Vec::with_capacity(dst_len as usize);
    for d in 0..dst_len {
        let center = (d as f32 + 0.5) * scale - 0.5;
        let base = center.floor() as i32;
        let mut taps = [(0i32, 0f32); 4];
        let mut sum = 0f32;
        for (k, slot) in taps.iter_mut().enumerate() {
            let idx = base - 1 + k as i32;
            let w = catmull_rom(center - idx as f32);
            *slot = (idx.clamp(0, src_len as i32 - 1), w);
            sum += w;
        }
        if sum.abs() > 1e-9 {
            for slot in &mut taps {
                slot.1 /= sum;
            }
        }
        out.push(taps);
    }
    out
}

/// Upscale espacial RGBA8 (Catmull-Rom separavel, multi-thread por linhas)
/// com sharpening opcional (unsharp mask 3x3; 0 = sem sharpen).
pub fn upscale_rgba(
    src: &[u8],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    sharpness: f32,
) -> Result<Vec<u8>> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err(AoryuError::other("upscale_rgba: dimensões zeradas"));
    }
    let expect = (sw as usize)
        .checked_mul(sh as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| AoryuError::other("upscale_rgba: dimensões grandes demais"))?;
    if src.len() != expect {
        return Err(AoryuError::other(format!(
            "upscale_rgba: fonte tem {} bytes, esperado {expect} ({sw}x{sh} RGBA)",
            src.len()
        )));
    }
    let wx = axis_weights(sw, dw);
    let wy = axis_weights(sh, dh);
    // passe H: sw x sh -> dw x sh (f32)
    let mut tmp = vec![0f32; dw as usize * sh as usize * 4];
    for y in 0..sh as usize {
        for x in 0..dw as usize {
            let mut acc = [0f32; 4];
            for &(sx, w) in &wx[x] {
                let i = (y * sw as usize + sx as usize) * 4;
                for c in 0..4 {
                    acc[c] += src[i + c] as f32 * w;
                }
            }
            let o = (y * dw as usize + x) * 4;
            tmp[o..o + 4].copy_from_slice(&acc);
        }
    }
    // passe V (paralelo por faixas de linhas): dw x sh -> dw x dh
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    let rows_per = ((dh as usize) + threads - 1) / threads.max(1);
    let mut dst_f = vec![0f32; dw as usize * dh as usize * 4];
    let (dw_s, dh_s) = (dw as usize, dh as usize);
    let bands: Vec<usize> = (0..threads)
        .map(|t| t * rows_per)
        .take_while(|&s| s < dh_s)
        .collect();
    std::thread::scope(|scope| {
        let mut rest: &mut [f32] = &mut dst_f;
        for &start in &bands {
            let take = rows_per.min(dh_s - start).saturating_mul(dw_s * 4);
            let (band, tail) = rest.split_at_mut(take);
            rest = tail;
            let tmp = &tmp;
            let wy = &wy;
            let y0 = start;
            scope.spawn(move || {
                for (ly, row_out) in band.chunks_mut(dw_s * 4).enumerate() {
                    let y = y0 + ly;
                    for x in 0..dw_s {
                        let mut acc = [0f32; 4];
                        for &(sy, w) in &wy[y] {
                            let i = (sy as usize * dw_s + x) * 4;
                            for c in 0..4 {
                                acc[c] += tmp[i + c] * w;
                            }
                        }
                        row_out[x * 4..x * 4 + 4].copy_from_slice(&acc);
                    }
                }
            });
        }
    });

    let mut out = vec![0u8; dst_f.len()];
    let sharp = sharpness.clamp(0.0, 2.0);
    for y in 0..dh_s {
        for x in 0..dw_s {
            let i = (y * dw_s + x) * 4;
            for c in 0..4 {
                let v = dst_f[i + c];
                let s = if sharp > 0.0 {
                    // blur 3x3 (bordas clamp)
                    let mut b = 0f32;
                    let mut n = 0f32;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let xx = (x as i32 + dx).clamp(0, dw as i32 - 1) as usize;
                            let yy = (y as i32 + dy).clamp(0, dh as i32 - 1) as usize;
                            b += dst_f[(yy * dw_s + xx) * 4 + c];
                            n += 1.0;
                        }
                    }
                    v + sharp * (v - b / n)
                } else {
                    v
                };
                out[i + c] = s.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_parse_and_scale() {
        assert_eq!(DlssPreset::parse("quality"), Some(DlssPreset::Quality));
        assert_eq!(
            DlssPreset::parse("Ultra_Performance"),
            Some(DlssPreset::UltraPerformance)
        );
        assert_eq!(DlssPreset::parse("off"), None);
        let scales: Vec<f32> = [
            DlssPreset::UltraPerformance,
            DlssPreset::Performance,
            DlssPreset::Balanced,
            DlssPreset::Quality,
            DlssPreset::UltraQuality,
            DlssPreset::Dlaa,
        ]
        .iter()
        .map(|p| p.render_scale())
        .collect();
        for w in scales.windows(2) {
            assert!(w[0] < w[1], "escalas devem crescer: {scales:?}");
        }
        assert_eq!(
            render_resolution(2560, 1440, DlssPreset::Quality),
            (1715, 965)
        );
        assert_eq!(
            render_resolution(2560, 1440, DlssPreset::Dlaa),
            (2560, 1440)
        );
        assert_eq!(
            render_resolution(640, 360, DlssPreset::UltraPerformance).0,
            213
        );
    }

    #[test]
    fn rtx_generation_parse() {
        assert_eq!(parse_rtx_generation("NVIDIA GeForce RTX 3060"), Some(3));
        assert_eq!(parse_rtx_generation("NVIDIA GeForce RTX 4090"), Some(4));
        assert_eq!(parse_rtx_generation("NVIDIA GeForce GTX 1660 SUPER"), None);
        assert_eq!(parse_rtx_generation("AMD Radeon RX 7600"), None);
    }

    fn solid(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut v = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            v.extend_from_slice(&rgba);
        }
        v
    }

    #[test]
    fn upscale_solid_color_preserved() {
        let src = solid(8, 8, [128, 64, 200, 255]);
        let out = upscale_rgba(&src, 8, 8, 16, 16, 0.0).unwrap();
        assert_eq!(out.len(), 16 * 16 * 4);
        for px in out.chunks_exact(4) {
            assert!((px[0] as i32 - 128).abs() <= 1, "canal R desviou: {px:?}");
            assert!((px[1] as i32 - 64).abs() <= 1);
            assert!((px[2] as i32 - 200).abs() <= 1);
        }
    }

    #[test]
    fn upscale_rejects_bad_input() {
        assert!(upscale_rgba(&[0u8; 10], 2, 2, 4, 4, 0.0).is_err());
        assert!(upscale_rgba(&[], 0, 2, 4, 4, 0.0).is_err());
    }

    #[test]
    fn upscale_gradient_center_close() {
        // gradiente horizontal 0..255 em 16px -> upscale 2x; pixel central ~meio
        let mut src = Vec::new();
        for y in 0..4u32 {
            for x in 0..16u32 {
                let v = (x * 255 / 15) as u8;
                src.extend_from_slice(&[v, v, v, 255]);
            }
            let _ = y;
        }
        let out = upscale_rgba(&src, 16, 4, 32, 8, 0.0).unwrap();
        let mid = out[((4 * 32 + 16) * 4)] as i32;
        assert!(
            (mid - 128).abs() <= 24,
            "centro deveria ficar ~128, veio {mid}"
        );
    }

    #[test]
    fn sharpening_increases_edge_contrast() {
        // metade esquerda preta, direita branca
        let (w, h) = (32u32, 8u32);
        let mut src = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 0u8 } else { 255u8 };
                src.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let plain = upscale_rgba(&src, w, h, 64, 16, 0.0).unwrap();
        let sharp = upscale_rgba(&src, w, h, 64, 16, 1.0).unwrap();
        let variance = |img: &[u8]| -> f64 {
            let vals: Vec<f64> = img.iter().step_by(4).map(|&b| b as f64).collect();
            let mean: f64 = vals.iter().sum::<f64>() / vals.len() as f64;
            vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64
        };
        assert!(
            variance(&sharp) >= variance(&plain) * 0.99,
            "sharpen nao deve reduzir contraste"
        );
        // pixel logo a esquerda da borda deve escurecer com sharpen (overshoot)
        let mid_plain = plain[((8 * 64 + 31) * 4)] as i32;
        let mid_sharp = sharp[((8 * 64 + 31) * 4)] as i32;
        assert!(
            mid_sharp <= mid_plain,
            "borda: sharp={mid_sharp} plain={mid_plain}"
        );
    }
}
