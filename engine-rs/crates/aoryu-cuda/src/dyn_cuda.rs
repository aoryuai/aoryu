#![allow(non_camel_case_types, non_snake_case, dead_code)]
use aoryu_types::{AoryuError, Result};
use libloading::{Library, Symbol};

type cudaError_t = i32;
type cublasStatus_t = i32;
type cublasHandle_t = *mut std::ffi::c_void;
type cudaMemcpyKind = i32;
const cudaMemcpyHostToDevice: cudaMemcpyKind = 1;
const cudaMemcpyDeviceToHost: cudaMemcpyKind = 2;
const CUBLAS_OP_N: i32 = 0;

fn ck(st: cudaError_t, ctx: &str) -> Result<()> {
    if st == 0 { Ok(()) } else { Err(AoryuError::Backend(format!("{ctx}: {st}"))) }
}

pub struct CudaF32Buffer {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
    free: unsafe extern "C" fn(*mut std::ffi::c_void) -> cudaError_t,
}
unsafe impl Send for CudaF32Buffer {}
unsafe impl Sync for CudaF32Buffer {}

impl CudaF32Buffer {
    pub fn ptr(&self) -> *mut std::ffi::c_void { self.ptr }
    pub fn bytes(&self) -> usize { self.bytes }
    pub fn as_ptr(&self) -> *const std::ffi::c_void { self.ptr as *const _ }
}

impl Drop for CudaF32Buffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.free)(self.ptr); }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct GpuScratch {
    pub x: *mut std::ffi::c_void,
    pub xb: *mut std::ffi::c_void,
    pub q: *mut std::ffi::c_void,
    pub k: *mut std::ffi::c_void,
    pub v: *mut std::ffi::c_void,
    pub gate: *mut std::ffi::c_void,
    pub up: *mut std::ffi::c_void,
    pub out: *mut std::ffi::c_void,
    pub bytes: usize,
}
unsafe impl Send for GpuScratch {}
unsafe impl Sync for GpuScratch {}

/// Buffers persistentes do GDN fundido para uma camada (todos em VRAM).
#[derive(Clone)]
pub struct GdnLayerBufs {
    pub layer: usize,
    pub qkv_dim: usize,
    pub taps: usize,
    pub h_v: usize,
    pub d_state: usize,
    pub conv_hist: *mut std::ffi::c_void,
    pub state: *mut std::ffi::c_void,
    pub conv_out: *mut std::ffi::c_void,
    pub qkv: *mut std::ffi::c_void,
    pub z: *mut std::ffi::c_void,
    pub out: *mut std::ffi::c_void,
    pub alpha: *mut std::ffi::c_void,
    pub beta: *mut std::ffi::c_void,
    pub conv_w: *mut std::ffi::c_void,
    pub norm_w: *mut std::ffi::c_void,
    pub dt_bias: *mut std::ffi::c_void,
    pub ssm_a: *mut std::ffi::c_void,
}
unsafe impl Send for GdnLayerBufs {}
unsafe impl Sync for GdnLayerBufs {}

pub struct DynCuda {
    _cudart: Library,
    _cublas: Library,
    scratch_x: std::sync::Mutex<(*mut std::ffi::c_void, usize)>,
    scratch_y: std::sync::Mutex<(*mut std::ffi::c_void, usize)>,
    scratch_w: std::sync::Mutex<(*mut std::ffi::c_void, usize)>,
    last_x_key: std::sync::Mutex<(usize, usize)>,
    fa_bufs: std::sync::Mutex<[(*mut std::ffi::c_void, usize); 4]>,
    fa_kv: std::sync::Mutex<std::collections::HashMap<usize, (*mut std::ffi::c_void, *mut std::ffi::c_void, usize, usize)>>, // layer -> (k_dev,v_dev,cap_tokens,filled_tokens)
    gpu_scratch: std::sync::Mutex<Option<GpuScratch>>,
    // Cache de vetores de sinais Prism por largura (evita H2D repetido).
    prism_signs: std::sync::Mutex<Vec<(usize, std::sync::Arc<CudaF32Buffer>)>>,
    // Buffers persistentes do GDN por camada (conv_hist/estado/scratch na VRAM).
    gdn_layers: std::sync::Mutex<Vec<GdnLayerBufs>>,
    cudaMalloc: unsafe extern "C" fn(*mut *mut std::ffi::c_void, usize) -> cudaError_t,
    cudaFree: unsafe extern "C" fn(*mut std::ffi::c_void) -> cudaError_t,
    cudaMemcpy: unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, cudaMemcpyKind) -> cudaError_t,
    cudaMemset: unsafe extern "C" fn(*mut std::ffi::c_void, i32, usize) -> cudaError_t,
    cublasCreate_v2: unsafe extern "C" fn(*mut cublasHandle_t) -> cublasStatus_t,
    cublasDestroy_v2: unsafe extern "C" fn(cublasHandle_t) -> cublasStatus_t,
    cublasSgemm_v2: unsafe extern "C" fn(cublasHandle_t, i32, i32, i32, i32, i32, *const f32, *const f32, i32, *const f32, i32, *const f32, *mut f32, i32) -> cublasStatus_t,
    cublasSgemv_v2: unsafe extern "C" fn(cublasHandle_t, i32, i32, i32, *const f32, *const f32, i32, *const f32, i32, *const f32, *mut f32, i32) -> cublasStatus_t,
    handle: cublasHandle_t,
}

unsafe impl Send for DynCuda {}
unsafe impl Sync for DynCuda {}

impl DynCuda {
    pub fn new() -> Result<Self> {
        unsafe {
            // Ensure known DLL dirs are searchable (cublas depends on cublasLt in same dir).
            for d in [r"C:\Windows\System32\engines\llama.cpp", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"] {
                if std::path::Path::new(d).exists() {
                    let cur = std::env::var_os("PATH").unwrap_or_default();
                    let mut paths = std::env::split_paths(&cur).collect::<Vec<_>>();
                    let pb = std::path::PathBuf::from(d);
                    if !paths.iter().any(|p| p == &pb) { paths.insert(0, pb); if let Ok(joined)=std::env::join_paths(paths) { std::env::set_var("PATH", joined); } }
                    break;
                }
            }
            let cudart_names = [r"C:\Windows\System32\engines\llama.cpp\cudart64_12.dll","cudart64_12.dll","cudart64_13.dll","cudart64_11.dll",r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cudart64_12.dll",r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cudart64_12.dll",r"C:\Windows\System32\cudart64_12.dll"];
            let cublas_names = [r"C:\Windows\System32\engines\llama.cpp\cublas64_12.dll","cublas64_12.dll","cublas64_13.dll","cublas64_11.dll",r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cublas64_12.dll",r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cublas64_12.dll",r"C:\Windows\System32\cublas64_12.dll"];
            let mut cudart: Option<Library> = None; let mut last = String::new();
            for n in &cudart_names { match Library::new(n) { Ok(lib)=>{ cudart=Some(lib); break; }, Err(e)=> last=format!("{n}: {e}") } }
            let cudart = cudart.ok_or_else(|| AoryuError::Backend(format!("load cudart failed; last={last}")))?;
            let mut cublas: Option<Library> = None;
            for n in &cublas_names { match Library::new(n) { Ok(lib)=>{ cublas=Some(lib); break; }, Err(e)=> last=format!("{n}: {e}") } }
            let cublas = cublas.ok_or_else(|| AoryuError::Backend(format!("load cublas failed; last={last}")))?;
            let cudaMalloc: Symbol<unsafe extern "C" fn(*mut *mut std::ffi::c_void, usize) -> cudaError_t> = cudart.get(b"cudaMalloc\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cudaFree: Symbol<unsafe extern "C" fn(*mut std::ffi::c_void) -> cudaError_t> = cudart.get(b"cudaFree\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cudaMemcpy: Symbol<unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, cudaMemcpyKind) -> cudaError_t> = cudart.get(b"cudaMemcpy\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cublasCreate_v2: Symbol<unsafe extern "C" fn(*mut cublasHandle_t) -> cublasStatus_t> = cublas.get(b"cublasCreate_v2\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cublasDestroy_v2: Symbol<unsafe extern "C" fn(cublasHandle_t) -> cublasStatus_t> = cublas.get(b"cublasDestroy_v2\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cublasSgemm_v2: Symbol<unsafe extern "C" fn(cublasHandle_t, i32, i32, i32, i32, i32, *const f32, *const f32, i32, *const f32, i32, *const f32, *mut f32, i32) -> cublasStatus_t> = cublas.get(b"cublasSgemm_v2\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cudaMalloc = *cudaMalloc;
            let cudaFree = *cudaFree;
            let cudaMemcpy = *cudaMemcpy;
            let cudaMemset: Symbol<unsafe extern "C" fn(*mut std::ffi::c_void, i32, usize) -> cudaError_t> = cudart.get(b"cudaMemset\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cudaMemset = *cudaMemset;
            let cublasCreate_v2 = *cublasCreate_v2;
            let cublasDestroy_v2 = *cublasDestroy_v2;
            let cublasSgemm_v2 = *cublasSgemm_v2;
            let cublasSgemv_v2: Symbol<unsafe extern "C" fn(cublasHandle_t, i32, i32, i32, *const f32, *const f32, i32, *const f32, i32, *const f32, *mut f32, i32) -> cublasStatus_t> = cublas.get(b"cublasSgemv_v2\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cublasSgemv_v2 = *cublasSgemv_v2;
            let mut handle: cublasHandle_t = std::ptr::null_mut();
            let st = cublasCreate_v2(&mut handle as *mut _);
            if st != 0 { return Err(AoryuError::Backend(format!("cublasCreate_v2 failed: {st}"))); }
            Ok(Self { _cudart: cudart, _cublas: cublas, scratch_x: std::sync::Mutex::new((std::ptr::null_mut(), 0)), scratch_y: std::sync::Mutex::new((std::ptr::null_mut(), 0)), scratch_w: std::sync::Mutex::new((std::ptr::null_mut(), 0)), last_x_key: std::sync::Mutex::new((0, 0)), fa_bufs: std::sync::Mutex::new([(std::ptr::null_mut(),0),(std::ptr::null_mut(),0),(std::ptr::null_mut(),0),(std::ptr::null_mut(),0)]), fa_kv: std::sync::Mutex::new(std::collections::HashMap::new()), gpu_scratch: std::sync::Mutex::new(None), prism_signs: std::sync::Mutex::new(Vec::new()), gdn_layers: std::sync::Mutex::new(Vec::new()), cudaMalloc, cudaFree, cudaMemcpy, cudaMemset, cublasCreate_v2, cublasDestroy_v2, cublasSgemm_v2, cublasSgemv_v2, handle })
        }
    }

    /// Upload f32 slice once to device. Caller keeps returned buffer for reuse.
    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaF32Buffer> {
        unsafe {
            let bytes = data.len() * 4;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let st = (self.cudaMalloc)(&mut ptr as *mut _, bytes);
            if st != 0 { return Err(AoryuError::Backend(format!("cudaMalloc upload: {st}"))); }
            let st = (self.cudaMemcpy)(ptr, data.as_ptr() as *const _, bytes, cudaMemcpyHostToDevice);
            if st != 0 { (self.cudaFree)(ptr); return Err(AoryuError::Backend(format!("cudaMemcpy upload: {st}"))); }
            Ok(CudaF32Buffer { ptr, bytes, free: self.cudaFree })
        }
    }

    /// Upload raw bytes (pesos quantizados) once to device.
    pub fn upload_bytes(&self, data: &[u8]) -> Result<CudaF32Buffer> {
        unsafe {
            let bytes = data.len();
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let st = (self.cudaMalloc)(&mut ptr as *mut _, bytes);
            if st != 0 { return Err(AoryuError::Backend(format!("cudaMalloc upload_bytes: {st}"))); }
            let st = (self.cudaMemcpy)(ptr, data.as_ptr() as *const _, bytes, cudaMemcpyHostToDevice);
            if st != 0 { (self.cudaFree)(ptr); return Err(AoryuError::Backend(format!("cudaMemcpy upload_bytes: {st}"))); }
            Ok(CudaF32Buffer { ptr, bytes, free: self.cudaFree })
        }
    }

    /// Matvec using pre-uploaded weight buffer. x uploaded per call (small).
    pub fn matvec_dev(&self, w: &CudaF32Buffer, x: &[f32], n_out: usize, n_in: usize) -> Result<Vec<f32>> {
        let d_w = w.ptr as *const std::ffi::c_void;
        unsafe {
            let bytes_x = n_in * std::mem::size_of::<f32>();
            let bytes_y = n_out * std::mem::size_of::<f32>();
            let mut sx = self.scratch_x.lock().unwrap();
                        *self.last_x_key.lock().unwrap() = (0, 0);
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            let mut sy = self.scratch_y.lock().unwrap();
            if sy.1 < bytes_y { if !sy.0.is_null() { (self.cudaFree)(sy.0); } ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; sy.1 = bytes_y; }
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x")?;
            let alpha: f32 = 1.0; let beta: f32 = 0.0;
            // Buffer em ordem GGUF (row-major W[n_out][n_in]) visto como col-major é W^T (n_in×n_out);
            // y = W*x exige trans=T (A^T*x), senão o cuBLAS computa W^T*x com dimensões trocadas.
            ck((self.cublasSgemv_v2)(self.handle, 1, n_in as i32, n_out as i32, &alpha as *const f32, d_w as *const f32, n_in as i32, sx.0 as *const f32, 1, &beta as *const f32, sy.0 as *mut f32, 1), "cublasSgemv_v2")?;
            let mut out = vec![0.0f32; n_out];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, sy.0 as *const _, bytes_y, cudaMemcpyDeviceToHost), "cudaMemcpy y")?;
            Ok(out)
        }
    }

    /// GEMV quantizado na GPU via kernels de aoryu_cuda.dll (pesos ficam quantizados no device).
    /// type_id = id GGML (Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14).
    pub fn upload_x(&self, x: &[f32]) -> Result<()> {
        unsafe {
            let bytes_x = x.len() * std::mem::size_of::<f32>();
            let mut sx = self.scratch_x.lock().unwrap();
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x upload")?;
            *self.last_x_key.lock().unwrap() = (x.as_ptr() as usize, x.len());
            Ok(())
        }
    }

    pub fn matvec_quant_into(&self, w: &CudaF32Buffer, x: &[f32], out: &mut [f32], n_out: usize, n_in: usize, type_id: i32) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll (gemv_quant) indisponivel".into()))?;
        let d_w = w.ptr;
        unsafe {
            let bytes_x = n_in * std::mem::size_of::<f32>();
            let bytes_y = n_out * std::mem::size_of::<f32>();
            let mut sx = self.scratch_x.lock().unwrap();
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            let mut sy = self.scratch_y.lock().unwrap();
            if sy.1 < bytes_y { if !sy.0.is_null() { (self.cudaFree)(sy.0); } ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; sy.1 = bytes_y; }
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x quant")?;
            let st = (lib.gemv_quant)(d_w, sx.0 as *const f32, sy.0 as *mut f32, n_out as i32, n_in as i32, type_id);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gemv_quant: {st}"))); }
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, sy.0 as *const _, bytes_y, cudaMemcpyDeviceToHost), "cudaMemcpy y quant")?;
            Ok(())
        }
    }

    pub fn matvec_quant(&self, w: &CudaF32Buffer, x: &[f32], n_out: usize, n_in: usize, type_id: i32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll (gemv_quant) indisponível".into()))?;
        let d_w = w.ptr;
        unsafe {
            let bytes_x = n_in * std::mem::size_of::<f32>();
            let bytes_y = n_out * std::mem::size_of::<f32>();
            let mut sx = self.scratch_x.lock().unwrap();
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            let mut sy = self.scratch_y.lock().unwrap();
            if sy.1 < bytes_y { if !sy.0.is_null() { (self.cudaFree)(sy.0); } ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; sy.1 = bytes_y; }
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x quant")?;
            let st = (lib.gemv_quant)(d_w, sx.0 as *const f32, sy.0 as *mut f32, n_out as i32, n_in as i32, type_id);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gemv_quant: {st}"))); }
            // cudaMemcpy no stream default espera o kernel terminar antes de copiar.
            let mut out = vec![0.0f32; n_out];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, sy.0 as *const _, bytes_y, cudaMemcpyDeviceToHost), "cudaMemcpy y quant")?;
            Ok(out)
        }
    }

    /// GEMM batched (prefill): Y[T×n_out] = X[T×n_in] · W^T com W quantizado no device.
    /// Dequantiza W para scratch f32, sobe X, SGEMM cuBLAS (OP_T sobre o buffer row-major
    /// é o mesmo truque do Sgemv: col-major lê W como W^T), desce Y.
    pub fn gemm_quant(&self, wq: &CudaF32Buffer, x: &[f32], n_out: usize, n_in: usize, type_id: i32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let dequant = lib.dequant.ok_or_else(|| AoryuError::Backend("aoryu_cuda_dequant indisponível".into()))?;
        if n_in == 0 || x.len() % n_in != 0 { return Err(AoryuError::Backend("gemm_quant: x.len() % n_in != 0".into())); }
        let t = x.len() / n_in;
        let d_w = wq.ptr;
        unsafe {
            let bytes_w = n_out * n_in * 4;
            let bytes_x = x.len() * 4;
            let bytes_y = t * n_out * 4;
            let mut sw = self.scratch_w.lock().unwrap();
            if sw.1 < bytes_w { if !sw.0.is_null() { (self.cudaFree)(sw.0); } ck((self.cudaMalloc)(&mut sw.0 as *mut _, bytes_w), "cudaMalloc scratch_w")?; sw.1 = bytes_w; }
            let mut sx = self.scratch_x.lock().unwrap();
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            let mut sy = self.scratch_y.lock().unwrap();
            if sy.1 < bytes_y { if !sy.0.is_null() { (self.cudaFree)(sy.0); } ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; sy.1 = bytes_y; }
            let st = dequant(d_w, sw.0 as *mut f32, (n_out * n_in) as i64, type_id);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_dequant: {st}"))); }
*self.last_x_key.lock().unwrap() = (0,0);
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x gemm")?;
            let alpha: f32 = 1.0; let beta: f32 = 0.0;
            ck((self.cublasSgemm_v2)(self.handle, 1, 0, n_out as i32, t as i32, n_in as i32, &alpha as *const f32, sw.0 as *const f32, n_in as i32, sx.0 as *const f32, n_in as i32, &beta as *const f32, sy.0 as *mut f32, n_out as i32), "cublasSgemm_v2")?;
            let mut out = vec![0.0f32; t * n_out];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, sy.0 as *const _, bytes_y, cudaMemcpyDeviceToHost), "cudaMemcpy y gemm")?;
            Ok(out)
        }
    }

    pub fn matvec(&self, w: &[f32], x: &[f32], n_out: usize, n_in: usize) -> Result<Vec<f32>> {
        let d_w = self.upload_f32(w)?;
        self.matvec_dev(&d_w, x, n_out, n_in)
    }

    /// Matvec into caller-provided device buffers (no alloc/free). x_d/y_d are device pointers.
    pub unsafe fn matvec_dev_ptrs(&self, w: &CudaF32Buffer, x_d: *const std::ffi::c_void, y_d: *mut std::ffi::c_void, n_out: usize, n_in: usize) -> Result<()> {
        let d_w = w.ptr as *const std::ffi::c_void;
        let alpha: f32 = 1.0; let beta: f32 = 0.0;
        ck((self.cublasSgemv_v2)(self.handle, 1, n_in as i32, n_out as i32, &alpha as *const f32, d_w as *const f32, n_in as i32, x_d as *const f32, 1, &beta as *const f32, y_d as *mut f32, 1), "cublasSgemv_v2")
    }
    pub unsafe fn alloc(&self, bytes: usize) -> Result<*mut std::ffi::c_void> {
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        ck((self.cudaMalloc)(&mut p as *mut _, bytes), "cudaMalloc")?; Ok(p)
    }
    pub unsafe fn free_ptr(&self, p: *mut std::ffi::c_void) { if !p.is_null() { (self.cudaFree)(p); } }
    pub unsafe fn copy_h2d(&self, dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize) -> Result<()> { ck((self.cudaMemcpy)(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D") }
    pub unsafe fn copy_d2h(&self, dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, bytes: usize) -> Result<()> { ck((self.cudaMemcpy)(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H") }

    pub fn ensure_scratch(&self, max_elems: usize) -> Result<()> {
        let bytes = max_elems * 4;
        let mut g = self.gpu_scratch.lock().unwrap();
        let need = match g.as_ref() { Some(s) => s.bytes < bytes, None => true };
        if !need { return Ok(()); }
        unsafe {
            if let Some(s) = g.take() {
                for p in [s.x,s.xb,s.q,s.k,s.v,s.gate,s.up,s.out] { if !p.is_null() { (self.cudaFree)(p); } }
            }
            let mut mk = || -> Result<*mut std::ffi::c_void> { let mut p: *mut std::ffi::c_void = std::ptr::null_mut(); ck((self.cudaMalloc)(&mut p as *mut _, bytes), "cudaMalloc scratch")?; Ok(p) };
            *g = Some(GpuScratch { x: mk()?, xb: mk()?, q: mk()?, k: mk()?, v: mk()?, gate: mk()?, up: mk()?, out: mk()?, bytes });
        }
        Ok(())
    }

    pub fn with_scratch<F, R>(&self, f: F) -> Result<R> where F: FnOnce(&GpuScratch) -> Result<R> {
        let g = self.gpu_scratch.lock().unwrap();
        let s = g.as_ref().ok_or_else(|| AoryuError::Backend("gpu scratch not initialized".into()))?;
        f(s)
    }

    /// Matvec quantizado: w device quant, x device f32, y device f32.
    pub fn matvec_quant_devptr(&self, w: &CudaF32Buffer, x_d: *const std::ffi::c_void, y_d: *mut std::ffi::c_void, n_out: usize, n_in: usize, type_id: i32) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll (gemv_quant) indisponível".into()))?;
        let st = unsafe { (lib.gemv_quant)(w.ptr, x_d as *const f32, y_d as *mut f32, n_out as i32, n_in as i32, type_id) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gemv_quant: {st}"))); }
        Ok(())
    }

    pub fn rmsnorm_dev(&self, x: *mut std::ffi::c_void, w: *const std::ffi::c_void, n: usize, eps: f32, add_one: bool) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.rmsnorm.ok_or_else(|| AoryuError::Backend("aoryu_cuda_rmsnorm indisponível".into()))?;
        let st = unsafe { f(x as *mut f32, x as *const f32, w as *const f32, n as i32, eps, if add_one {1} else {0}) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_rmsnorm: {st}"))); } Ok(())
    }
    pub fn rope_dev(&self, x: *mut std::ffi::c_void, n_heads: usize, head_dim: usize, pos: usize, base: f32, scale: f32, neox: bool) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = if neox { lib.rope_neox } else { lib.rope_normal }.ok_or_else(|| AoryuError::Backend("aoryu_cuda_rope_* indisponivel".into()))?;
        let st = unsafe { f(x as *mut f32, n_heads as i32, head_dim as i32, pos as i32, base, scale) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_rope: {st}"))); } Ok(())
    }
    pub fn silu_mul_dev(&self, gate: *mut std::ffi::c_void, up: *const std::ffi::c_void, n: usize) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.silu_mul.ok_or_else(|| AoryuError::Backend("aoryu_cuda_silu_mul indisponível".into()))?;
        let st = unsafe { f(gate as *mut f32, up as *const f32, n as i32) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_silu_mul: {st}"))); } Ok(())
    }
    pub fn add_dev(&self, a: *mut std::ffi::c_void, b: *const std::ffi::c_void, n: usize) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.add.ok_or_else(|| AoryuError::Backend("aoryu_cuda_add indisponível".into()))?;
        let st = unsafe { f(a as *mut f32, b as *const f32, n as i32) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_add: {st}"))); } Ok(())
    }
    pub fn scale_dev(&self, x: *mut std::ffi::c_void, n: usize, s: f32) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.scale.ok_or_else(|| AoryuError::Backend("aoryu_cuda_scale indisponível".into()))?;
        let st = unsafe { f(x as *mut f32, n as i32, s) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_scale: {st}"))); } Ok(())
    }

    // ---------- GEMM quantizado por tiles (prefill) ----------
    /// Y[T×n_out] = X[T×n_in]·W^T com W quantizado no device, dequant 1×/elemento.
    /// Requer aoryu_cuda_gemm_quant na DLL (retorna erro se ausente; chamador faz fallback).
    pub fn gemm_quant_tiles(&self, w: &CudaF32Buffer, x: &[f32], n_out: usize, n_in: usize, type_id: i32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.gemm_quant_tiles.ok_or_else(|| AoryuError::Backend("aoryu_cuda_gemm_quant indisponível (DLL antiga)".into()))?;
        if n_in == 0 || x.len() % n_in != 0 { return Err(AoryuError::Backend("gemm_quant_tiles: x.len() % n_in != 0".into())); }
        let t = x.len() / n_in;
        unsafe {
            let bytes_x = x.len() * 4;
            let bytes_y = t * n_out * 4;
            let mut sx = self.scratch_x.lock().unwrap();
                        *self.last_x_key.lock().unwrap() = (0, 0);
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            let mut sy = self.scratch_y.lock().unwrap();
            if sy.1 < bytes_y { if !sy.0.is_null() { (self.cudaFree)(sy.0); } ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; sy.1 = bytes_y; }
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x tiles")?;
            let st = f(w.ptr, sx.0 as *const f32, sy.0 as *mut f32, n_out as i32, n_in as i32, t as i32, type_id);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gemm_quant: {st}"))); }
            let mut out = vec![0.0f32; t * n_out];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, sy.0 as *const _, bytes_y, cudaMemcpyDeviceToHost), "cudaMemcpy y tiles")?;
            Ok(out)
        }
    }

    /// Indica se a DLL carregada expõe aoryu_cuda_gemm_quant (tiles).
    pub fn has_gemm_tiles(&self) -> bool { quant_lib().map(|l| l.gemm_quant_tiles.is_some()).unwrap_or(false) }
    /// Indica se a DLL expõe FlashAttention (decode+prefill).
    pub fn has_fa(&self) -> bool { quant_lib().map(|l| l.fa_decode.is_some() && l.fa_prefill.is_some()).unwrap_or(false) }
    /// Indica se a DLL expõe MMVQ (GEMV multi-token T=2..8).
    pub fn has_mmvq(&self) -> bool { quant_lib().map(|l| l.mmvq.is_some()).unwrap_or(false) }

    // ---------- FlashAttention (online softmax) ----------
    /// Decode: q [n_head*q_dim], k/v [n_pos*kv_dim] -> out [n_head*v_dim]. Tudo host->device por chamada.
    pub fn fa_kv_append(&self, layer: usize, k: &[f32], v: &[f32], pos: usize, kv_dim: usize, max_tokens: usize) -> Result<()> {
        unsafe {
            let mut map = self.fa_kv.lock().unwrap();
            let need_tokens = (pos + 1).max(1);
            let entry = map.entry(layer).or_insert((std::ptr::null_mut(), std::ptr::null_mut(), 0usize, 0usize));
            if pos == 0 { entry.3 = 0; }
            if entry.2 < need_tokens {
                let new_cap = (need_tokens.max(entry.2 * 2).max(256)).min(max_tokens.max(need_tokens));
                let bytes = new_cap * kv_dim * 4;
                let mut nk: *mut std::ffi::c_void = std::ptr::null_mut();
                let mut nv: *mut std::ffi::c_void = std::ptr::null_mut();
                ck((self.cudaMalloc)(&mut nk as *mut _, bytes), "cudaMalloc fa_kv k")?;
                ck((self.cudaMalloc)(&mut nv as *mut _, bytes), "cudaMalloc fa_kv v")?;
                if !entry.0.is_null() && entry.3 > 0 {
                    let old_bytes = entry.3 * kv_dim * 4;
                    ck((self.cudaMemcpy)(nk, entry.0 as *const _, old_bytes, 3 /*D2D*/), "cudaMemcpy fa_kv k d2d")?;
                    ck((self.cudaMemcpy)(nv, entry.1 as *const _, old_bytes, 3 /*D2D*/), "cudaMemcpy fa_kv v d2d")?;
                    (self.cudaFree)(entry.0);
                    (self.cudaFree)(entry.1);
                }
                entry.0 = nk; entry.1 = nv; entry.2 = new_cap;
            }
            let off = pos * kv_dim * 4;
            ck((self.cudaMemcpy)((entry.0 as usize + off) as *mut std::ffi::c_void, k.as_ptr() as *const _, kv_dim * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa_kv k")?;
            ck((self.cudaMemcpy)((entry.1 as usize + off) as *mut std::ffi::c_void, v.as_ptr() as *const _, kv_dim * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa_kv v")?;
            if pos + 1 > entry.3 { entry.3 = pos + 1; }
            Ok(())
        }
    }

    pub fn fa_decode_cached(&self, layer: usize, q: &[f32], n_head: usize, n_kv_head: usize, q_dim: usize, v_dim: usize, kv_dim: usize, n_pos: usize, scale: f32, softcap: f32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponivel".into()))?;
        let f = lib.fa_decode.ok_or_else(|| AoryuError::Backend("aoryu_cuda_fa_decode indisponivel (DLL antiga)".into()))?;
        unsafe {
            let mut bufs = self.fa_bufs.lock().unwrap();
            let sizes = [q.len()*4, 0usize, 0usize, n_head*v_dim*4];
            // ensure q/out buffers
            for i in [0usize,3usize] {
                if bufs[i].1 < sizes[i] {
                    if !bufs[i].0.is_null() { (self.cudaFree)(bufs[i].0); }
                    ck((self.cudaMalloc)(&mut bufs[i].0 as *mut _, sizes[i]), "cudaMalloc fa")?;
                    bufs[i].1 = sizes[i];
                }
            }
            let (pq,po) = (bufs[0].0, bufs[3].0);
            ck((self.cudaMemcpy)(pq, q.as_ptr() as *const _, q.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa q")?;
            let map = self.fa_kv.lock().unwrap();
            let (pk,pv,_cap,filled) = map.get(&layer).ok_or_else(|| AoryuError::Backend("fa_kv missing layer".into()))?;
            if *filled < n_pos { return Err(AoryuError::Backend("fa_kv incomplete".into())); }
            let st = f(pq as *const f32, *pk as *const f32, *pv as *const f32, po as *mut f32, n_head as i32, n_kv_head as i32, q_dim as i32, v_dim as i32, kv_dim as i32, n_pos as i32, scale, softcap);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_fa_decode: {st}"))); }
            let mut out = vec![0.0f32; n_head * v_dim];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, po as *const _, out.len() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy fa out")?;
            Ok(out)
        }
    }

    pub fn fa_decode_devptr(&self, q_d: *const std::ffi::c_void, k_d: *const std::ffi::c_void, v_d: *const std::ffi::c_void, out_d: *mut std::ffi::c_void,
        n_head: usize, n_kv_head: usize, q_dim: usize, v_dim: usize, kv_dim: usize, n_pos: usize, scale: f32, softcap: f32) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponivel".into()))?;
        let f = lib.fa_decode.ok_or_else(|| AoryuError::Backend("aoryu_cuda_fa_decode indisponivel (DLL antiga)".into()))?;
        let st = unsafe { f(q_d as *const f32, k_d as *const f32, v_d as *const f32, out_d as *mut f32, n_head as i32, n_kv_head as i32, q_dim as i32, v_dim as i32, kv_dim as i32, n_pos as i32, scale, softcap) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_fa_decode: {st}"))); }
        Ok(())
    }

    pub fn fa_decode(&self, q: &[f32], k: &[f32], v: &[f32], n_head: usize, n_kv_head: usize, q_dim: usize, v_dim: usize, kv_dim: usize, n_pos: usize, scale: f32, softcap: f32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponivel".into()))?;
        let f = lib.fa_decode.ok_or_else(|| AoryuError::Backend("aoryu_cuda_fa_decode indisponivel (DLL antiga)".into()))?;
        unsafe {
            let mut bufs = self.fa_bufs.lock().unwrap();
            let sizes = [q.len()*4, k.len()*4, v.len()*4, n_head*v_dim*4];
            for i in 0..4 {
                if bufs[i].1 < sizes[i] {
                    if !bufs[i].0.is_null() { (self.cudaFree)(bufs[i].0); }
                    ck((self.cudaMalloc)(&mut bufs[i].0 as *mut _, sizes[i]), "cudaMalloc fa")?;
                    bufs[i].1 = sizes[i];
                }
            }
            let (pq,pk,pv,po) = (bufs[0].0, bufs[1].0, bufs[2].0, bufs[3].0);
            ck((self.cudaMemcpy)(pq, q.as_ptr() as *const _, q.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa q")?;
            ck((self.cudaMemcpy)(pk, k.as_ptr() as *const _, k.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa k")?;
            ck((self.cudaMemcpy)(pv, v.as_ptr() as *const _, v.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa v")?;
            let st = f(pq as *const f32, pk as *const f32, pv as *const f32, po as *mut f32, n_head as i32, n_kv_head as i32, q_dim as i32, v_dim as i32, kv_dim as i32, n_pos as i32, scale, softcap);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_fa_decode: {st}"))); }
            let mut out = vec![0.0f32; n_head * v_dim];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, po as *const _, out.len() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy fa out")?;
            Ok(out)
        }
    }

    /// Prefill causal: q [T*n_head*q_dim], k/v [(start_pos+T)*kv_dim] -> out [T*n_head*v_dim].
    pub fn fa_prefill(&self, q: &[f32], k: &[f32], v: &[f32], n_head: usize, n_kv_head: usize, q_dim: usize, v_dim: usize, kv_dim: usize, t: usize, start_pos: usize, scale: f32, softcap: f32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.fa_prefill.ok_or_else(|| AoryuError::Backend("aoryu_cuda_fa_prefill indisponível (DLL antiga)".into()))?;
        unsafe {
            let mut pq: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut pk: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut pv: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut po: *mut std::ffi::c_void = std::ptr::null_mut();
            ck((self.cudaMalloc)(&mut pq as *mut _, q.len() * 4), "cudaMalloc fa q")?;
            ck((self.cudaMalloc)(&mut pk as *mut _, k.len() * 4), "cudaMalloc fa k")?;
            ck((self.cudaMalloc)(&mut pv as *mut _, v.len() * 4), "cudaMalloc fa v")?;
            ck((self.cudaMalloc)(&mut po as *mut _, t * n_head * v_dim * 4), "cudaMalloc fa out")?;
            let r = (|| -> Result<Vec<f32>> {
                ck((self.cudaMemcpy)(pq, q.as_ptr() as *const _, q.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa q")?;
                ck((self.cudaMemcpy)(pk, k.as_ptr() as *const _, k.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa k")?;
                ck((self.cudaMemcpy)(pv, v.as_ptr() as *const _, v.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy fa v")?;
                let st = f(pq as *const f32, pk as *const f32, pv as *const f32, po as *mut f32, n_head as i32, n_kv_head as i32, q_dim as i32, v_dim as i32, kv_dim as i32, t as i32, start_pos as i32, scale, softcap);
                if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_fa_prefill: {st}"))); }
                let mut out = vec![0.0f32; t * n_head * v_dim];
                ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, po as *const _, out.len() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy fa out")?;
                Ok(out)
            })();
            (self.cudaFree)(pq); (self.cudaFree)(pk); (self.cudaFree)(pv); (self.cudaFree)(po);
            r
        }
    }

    // ---------- MMVQ (GEMV multi-token) ----------
    /// Y[T×n_out] = X[T×n_in]·W^T para T=2..8 (speculative/verify, batches pequenos).
    pub fn mmvq_quant(&self, w: &CudaF32Buffer, x: &[f32], n_out: usize, n_in: usize, t: usize, type_id: i32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.mmvq.ok_or_else(|| AoryuError::Backend("aoryu_cuda_mmvq_quant indisponível (DLL antiga)".into()))?;
        if t == 0 || t > 8 || x.len() != t * n_in { return Err(AoryuError::Backend("mmvq_quant: T inválido".into())); }
        unsafe {
            let bytes_x = x.len() * 4;
            let bytes_y = t * n_out * 4;
            let mut sx = self.scratch_x.lock().unwrap();
                        *self.last_x_key.lock().unwrap() = (0, 0);
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc scratch_x")?; sx.1 = bytes_x; }
            let mut sy = self.scratch_y.lock().unwrap();
            if sy.1 < bytes_y { if !sy.0.is_null() { (self.cudaFree)(sy.0); } ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; sy.1 = bytes_y; }
            ck((self.cudaMemcpy)(sx.0, x.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy x mmvq")?;
            let st = f(w.ptr, sx.0 as *const f32, sy.0 as *mut f32, n_out as i32, n_in as i32, t as i32, type_id);
            if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_mmvq_quant: {st}"))); }
            let mut out = vec![0.0f32; t * n_out];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, sy.0 as *const _, bytes_y, cudaMemcpyDeviceToHost), "cudaMemcpy y mmvq")?;
            Ok(out)
        }
    }
    /// Indica se a DLL carregada expõe aoryu_cuda_prism_apply.
    pub fn has_prism(&self) -> bool { quant_lib().map(|l| l.prism_apply.is_some()).unwrap_or(false) }
    /// Indica se a DLL carregada expõe o GDN fundido (conv+core).
    pub fn has_gdn(&self) -> bool { quant_lib().map(|l| l.gdn_conv.is_some() && l.gdn_core.is_some()).unwrap_or(false) }

    // ---------- Prism Hadamard na GPU ----------
    /// Aplica Prism (sinais + FWHT normalizada em blocos) em x [rows×width] já no device.
    /// `signs_d` pode ser null se não houver sinais (só Hadamard).
    pub fn prism_apply_dev(&self, x_d: *mut std::ffi::c_void, signs_d: *const std::ffi::c_void, rows: usize, width: usize, block_size: usize, signs_after: bool) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.prism_apply.ok_or_else(|| AoryuError::Backend("aoryu_cuda_prism_apply indisponível (DLL antiga)".into()))?;
        let st = unsafe { f(x_d as *mut f32, signs_d as *const f32, rows as i32, width as i32, block_size as i32, if signs_after {1} else {0}) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_prism_apply: {st}"))); }
        Ok(())
    }

    /// Sobe `signs` uma vez e cacheia por largura (evita H2D a cada projeção Prism).
    pub fn prism_signs_buffer(&self, width: usize, signs: &[f32]) -> Result<std::sync::Arc<CudaF32Buffer>> {
        let mut cache = self.prism_signs.lock().unwrap();
        if let Some((w, buf)) = cache.iter().find(|(w, _)| *w == width) {
            let _ = w;
            return Ok(buf.clone());
        }
        let buf = std::sync::Arc::new(self.upload_f32(signs)?);
        cache.push((width, buf.clone()));
        Ok(buf)
    }

    /// GEMM quantizado por tiles com X já no device (sem H2D extra). Y[T×n_out] no device.
    pub fn gemm_quant_tiles_devptr(&self, w: &CudaF32Buffer, x_d: *const std::ffi::c_void, y_d: *mut std::ffi::c_void, rows: usize, n_out: usize, n_in: usize, type_id: i32) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.gemm_quant_tiles.ok_or_else(|| AoryuError::Backend("aoryu_cuda_gemm_quant indisponível (DLL antiga)".into()))?;
        let st = unsafe { f(w.ptr, x_d as *const f32, y_d as *mut f32, n_out as i32, n_in as i32, rows as i32, type_id) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gemm_quant: {st}"))); }
        Ok(())
    }

    /// Prism completo: sobe x [rows×width] (permutação GDN feita na CPU pelo chamador),
    /// aplica sinais+Hadamard na GPU e projeta com GEMV (rows=1) ou GEMM tiles (rows>1).
    pub fn prism_matvec_quant(&self, w: &CudaF32Buffer, x_rows: &[f32], rows: usize, width: usize, n_out: usize, type_id: i32, signs: Option<&[f32]>, block_size: usize, signs_after: bool) -> Result<Vec<f32>> {
        if !self.has_prism() { return Err(AoryuError::Backend("prism_apply indisponível".into())); }
        let x_d = unsafe {
            let bytes_x = rows * width * 4;
            let mut sx = self.scratch_x.lock().unwrap();
                        *self.last_x_key.lock().unwrap() = (0, 0);
            if sx.1 < bytes_x { if !sx.0.is_null() { (self.cudaFree)(sx.0); } ck((self.cudaMalloc)(&mut sx.0 as *mut _, bytes_x), "cudaMalloc prism x")?; sx.1 = bytes_x; }
            ck((self.cudaMemcpy)(sx.0, x_rows.as_ptr() as *const _, bytes_x, cudaMemcpyHostToDevice), "cudaMemcpy prism x")?;
            sx.0
        };
        let signs_ptr: *const std::ffi::c_void = match signs {
            Some(s) => self.prism_signs_buffer(width, s)?.ptr,
            None => std::ptr::null(),
        };
        self.prism_apply_dev(x_d, signs_ptr, rows, width, self.block_size_or(block_size), signs_after)?;
        let y_d = self.scratch_y_ptr(rows * n_out)?;
        if rows == 1 {
            self.matvec_quant_devptr(w, x_d, y_d, n_out, width, type_id)?;
        } else {
            self.gemm_quant_tiles_devptr(w, x_d, y_d, rows, n_out, width, type_id)?;
        }
        let mut out = vec![0.0f32; rows * n_out];
        unsafe { ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, y_d as *const _, rows * n_out * 4, cudaMemcpyDeviceToHost), "cudaMemcpy prism y")?; }
        Ok(out)
    }

    fn block_size_or(&self, b: usize) -> usize { if b == 0 { 1024 } else { b } }

    fn scratch_y_ptr(&self, n_out: usize) -> Result<*mut std::ffi::c_void> {
        let bytes_y = n_out * 4;
        let mut sy = self.scratch_y.lock().unwrap();
        if sy.1 < bytes_y { if !sy.0.is_null() { unsafe { (self.cudaFree)(sy.0); } } unsafe { ck((self.cudaMalloc)(&mut sy.0 as *mut _, bytes_y), "cudaMalloc scratch_y")?; } sy.1 = bytes_y; }
        Ok(sy.0)
    }

    // ---------- GDN fundido (conv + core) ----------
    /// Buffers persistentes por camada para o GDN na GPU (conv_hist + estado + scratch).
    pub fn gdn_layer_buffers(&self, layer: usize, qkv_dim: usize, taps: usize, h_v: usize, d_state: usize) -> Result<GdnLayerBufs> {
        let mut g = self.gdn_layers.lock().unwrap();
        if let Some(b) = g.iter().find(|b| b.layer == layer && b.qkv_dim == qkv_dim && b.taps == taps && b.h_v == h_v && b.d_state == d_state) {
            return Ok(b.clone());
        }
        let mk = |n: usize| -> Result<*mut std::ffi::c_void> {
            unsafe { let mut p: *mut std::ffi::c_void = std::ptr::null_mut(); ck((self.cudaMalloc)(&mut p as *mut _, n * 4), "cudaMalloc gdn")?; ck((self.cudaMemset)(p, 0, n * 4), "cudaMemset gdn")?; Ok(p) }
        };
        let bufs = GdnLayerBufs {
            layer, qkv_dim, taps, h_v, d_state,
            conv_hist: mk(qkv_dim * (taps - 1))?,
            state: mk(h_v * d_state * d_state)?,
            conv_out: mk(qkv_dim)?,
            qkv: mk(qkv_dim)?,
            z: mk(h_v * d_state)?,
            out: mk(h_v * d_state)?,
            alpha: mk(h_v)?,
            beta: mk(h_v)?,
            conv_w: std::ptr::null_mut(),
            norm_w: std::ptr::null_mut(),
            dt_bias: std::ptr::null_mut(),
            ssm_a: std::ptr::null_mut(),
        };
        g.push(bufs.clone());
        Ok(bufs)
    }

    /// Sobe (uma vez por camada) conv_w/norm_w/dt_bias/ssm_a para o GDN.
    pub fn gdn_upload_weights(&self, layer: usize, conv_w: &[f32], norm_w: &[f32], dt_bias: &[f32], ssm_a: &[f32]) -> Result<()> {
        let mut g = self.gdn_layers.lock().unwrap();
        let b = g.iter_mut().find(|b| b.layer == layer).ok_or_else(|| AoryuError::Backend("gdn buffers não alocados".into()))?;
        unsafe {
            let up = |dst: &mut *mut std::ffi::c_void, data: &[f32]| -> Result<()> {
                if !dst.is_null() { return Ok(()); }
                let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
                ck((self.cudaMalloc)(&mut p as *mut _, data.len() * 4), "cudaMalloc gdn w")?;
                ck((self.cudaMemcpy)(p, data.as_ptr() as *const _, data.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn w")?;
                *dst = p; Ok(())
            };
            up(&mut b.conv_w, conv_w)?;
            up(&mut b.norm_w, norm_w)?;
            up(&mut b.dt_bias, dt_bias)?;
            up(&mut b.ssm_a, ssm_a)?;
        }
        Ok(())
    }

    /// Um passo GDN completo na GPU para 1 token. `cache` host (conv/ssm) é sincronizado
    /// pelo chamador: esta função assume buffers já espelham o estado host.
    pub fn gdn_step(&self, layer: usize, qkv: &[f32], z: &[f32], alpha: &[f32], beta: &[f32], eps: f32) -> Result<Vec<f32>> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let (fconv, fcore) = match (lib.gdn_conv, lib.gdn_core) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(AoryuError::Backend("gdn conv/core indisponível (DLL antiga)".into())),
        };
        let bufs = { let g = self.gdn_layers.lock().unwrap(); g.iter().find(|b| b.layer == layer).cloned().ok_or_else(|| AoryuError::Backend("gdn buffers não alocados".into()))? };
        unsafe {
            ck((self.cudaMemcpy)(bufs.qkv, qkv.as_ptr() as *const _, qkv.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn qkv")?;
            ck((self.cudaMemcpy)(bufs.z, z.as_ptr() as *const _, z.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn z")?;
            // alpha/beta são pequenos (h_v floats): usa scratch_x temporário via upload direto.
            let pa: *mut std::ffi::c_void = bufs.alpha;
            let pb: *mut std::ffi::c_void = bufs.beta;
            let r = (|| -> Result<()> {
                ck((self.cudaMemcpy)(pa, alpha.as_ptr() as *const _, alpha.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn alpha")?;
                ck((self.cudaMemcpy)(pb, beta.as_ptr() as *const _, beta.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn beta")?;
                let st = fconv(bufs.qkv as *const f32, bufs.conv_w as *const f32, bufs.conv_hist as *mut f32, bufs.conv_out as *mut f32, bufs.qkv_dim as i32, (bufs.qkv_dim as i32 - (bufs.h_v * bufs.d_state) as i32) / (2 * bufs.d_state as i32), bufs.d_state as i32, bufs.taps as i32, eps);
                if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gdn_conv: {st}"))); }
                let h_k = (bufs.qkv_dim - bufs.h_v * bufs.d_state) / (2 * bufs.d_state);
                let st = fcore(bufs.conv_out as *const f32, bufs.z as *const f32, pa as *const f32, pb as *const f32, bufs.dt_bias as *const f32, bufs.ssm_a as *const f32, bufs.norm_w as *const f32, bufs.state as *mut f32, bufs.out as *mut f32, bufs.h_v as i32, h_k as i32, bufs.d_state as i32, eps);
                if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_gdn_core: {st}"))); }
                Ok(())
            })();
            r?;
            let mut out = vec![0.0f32; bufs.h_v * bufs.d_state];
            ck((self.cudaMemcpy)(out.as_mut_ptr() as *mut _, bufs.out as *const _, out.len() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy gdn out")?;
            Ok(out)
        }
    }

    /// Baixa conv_hist+estado da GPU para os buffers host do cache (sync pós-passo).
    pub fn gdn_download_state(&self, layer: usize, conv_host: &mut [f32], ssm_host: &mut [f32]) -> Result<()> {
        let bufs = { let g = self.gdn_layers.lock().unwrap(); g.iter().find(|b| b.layer == layer).cloned().ok_or_else(|| AoryuError::Backend("gdn buffers não alocados".into()))? };
        unsafe {
            ck((self.cudaMemcpy)(conv_host.as_mut_ptr() as *mut _, bufs.conv_hist as *const _, conv_host.len() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy gdn conv down")?;
            ck((self.cudaMemcpy)(ssm_host.as_mut_ptr() as *mut _, bufs.state as *const _, ssm_host.len() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy gdn state down")?;
        }
        Ok(())
    }

    /// Sobe conv_hist+estado host para a GPU (sync pré-passo quando o host mudou).
    pub fn gdn_upload_state(&self, layer: usize, conv_host: &[f32], ssm_host: &[f32]) -> Result<()> {
        let bufs = { let g = self.gdn_layers.lock().unwrap(); g.iter().find(|b| b.layer == layer).cloned().ok_or_else(|| AoryuError::Backend("gdn buffers não alocados".into()))? };
        unsafe {
            ck((self.cudaMemcpy)(bufs.conv_hist, conv_host.as_ptr() as *const _, conv_host.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn conv up")?;
            ck((self.cudaMemcpy)(bufs.state, ssm_host.as_ptr() as *const _, ssm_host.len() * 4, cudaMemcpyHostToDevice), "cudaMemcpy gdn state up")?;
        }
        Ok(())
    }
}

type GemvQuantFn = unsafe extern "C" fn(*const std::ffi::c_void, *const f32, *mut f32, i32, i32, i32) -> i32;
type DequantFn = unsafe extern "C" fn(*const std::ffi::c_void, *mut f32, i64, i32) -> i32;
type RmsnormFn = unsafe extern "C" fn(*mut f32, *const f32, *const f32, i32, f32, i32) -> i32;
type RopeFn = unsafe extern "C" fn(*mut f32, i32, i32, i32, f32, f32) -> i32;
type SiluMulFn = unsafe extern "C" fn(*mut f32, *const f32, i32) -> i32;
type AddFn = unsafe extern "C" fn(*mut f32, *const f32, i32) -> i32;
type ScaleFn = unsafe extern "C" fn(*mut f32, i32, f32) -> i32;
type GemmQuantTilesFn = unsafe extern "C" fn(*const std::ffi::c_void, *const f32, *mut f32, i32, i32, i32, i32) -> i32;
type PrismApplyFn = unsafe extern "C" fn(*mut f32, *const f32, i32, i32, i32, i32) -> i32;
type GdnConvFn = unsafe extern "C" fn(*const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, f32) -> i32;
type GdnCoreFn = unsafe extern "C" fn(*const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, f32) -> i32;
type FaDecodeFn = unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32, f32, f32) -> i32;
type FaPrefillFn = unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, i32, i32, i32, i32, i32, i32, i32, f32, f32) -> i32;
type MmvqFn = unsafe extern "C" fn(*const std::ffi::c_void, *const f32, *mut f32, i32, i32, i32, i32) -> i32;

pub struct QuantLib {
    _lib: Library,
    gemv_quant: GemvQuantFn,
    dequant: Option<DequantFn>,
    rmsnorm: Option<RmsnormFn>,
    rope_normal: Option<RopeFn>,
    rope_neox: Option<RopeFn>,
    silu_mul: Option<SiluMulFn>,
    add: Option<AddFn>,
    scale: Option<ScaleFn>,
    gemm_quant_tiles: Option<GemmQuantTilesFn>,
    prism_apply: Option<PrismApplyFn>,
    gdn_conv: Option<GdnConvFn>,
    gdn_core: Option<GdnCoreFn>,
    fa_decode: Option<FaDecodeFn>,
    fa_prefill: Option<FaPrefillFn>,
    mmvq: Option<MmvqFn>,
}

static QUANT_LIB: std::sync::OnceLock<Option<QuantLib>> = std::sync::OnceLock::new();

pub fn quant_lib() -> Option<&'static QuantLib> { QUANT_LIB.get_or_init(load_quant_lib).as_ref() }

pub fn quant_available() -> bool { quant_lib().is_some() }

fn load_quant_lib() -> Option<QuantLib> {
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            cands.push(d.join("../../cuda/aoryu_cuda.dll"));
            cands.push(d.join("../../../cuda/aoryu_cuda.dll"));
            cands.push(d.join("../cuda/aoryu_cuda.dll"));
            cands.push(d.join("cuda/aoryu_cuda.dll"));
        }
    }
    cands.push(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../cuda/aoryu_cuda.dll"));
    cands.push("engine-rs\\cuda\\aoryu_cuda.dll".into());
    cands.push(".\\cuda\\aoryu_cuda.dll".into());
    cands.push("aoryu_cuda.dll".into());
    for c in cands {
        if let Ok(lib) = unsafe { Library::new(&c) } {
            let f_opt = unsafe { lib.get::<GemvQuantFn>(b"aoryu_cuda_gemv_quant\0") }.ok().map(|s| *s);
            if let Some(f) = f_opt {
                let dq = unsafe { lib.get::<DequantFn>(b"aoryu_cuda_dequant\0") }.ok().map(|s| *s);
                let rmsnorm = unsafe { lib.get::<RmsnormFn>(b"aoryu_cuda_rmsnorm\0") }.ok().map(|s| *s);
                let rope_normal = unsafe { lib.get::<RopeFn>(b"aoryu_cuda_rope_normal\0") }.ok().map(|s| *s);
                let rope_neox = unsafe { lib.get::<RopeFn>(b"aoryu_cuda_rope_neox\0") }.ok().map(|s| *s);
                let silu_mul = unsafe { lib.get::<SiluMulFn>(b"aoryu_cuda_silu_mul\0") }.ok().map(|s| *s);
                let add = unsafe { lib.get::<AddFn>(b"aoryu_cuda_add\0") }.ok().map(|s| *s);
                let scale = unsafe { lib.get::<ScaleFn>(b"aoryu_cuda_scale\0") }.ok().map(|s| *s);
                let gemm_quant_tiles = unsafe { lib.get::<GemmQuantTilesFn>(b"aoryu_cuda_gemm_quant\0") }.ok().map(|s| *s);
                let prism_apply = unsafe { lib.get::<PrismApplyFn>(b"aoryu_cuda_prism_apply\0") }.ok().map(|s| *s);
                let gdn_conv = unsafe { lib.get::<GdnConvFn>(b"aoryu_cuda_gdn_conv\0") }.ok().map(|s| *s);
                let gdn_core = unsafe { lib.get::<GdnCoreFn>(b"aoryu_cuda_gdn_core\0") }.ok().map(|s| *s);
                let fa_decode = unsafe { lib.get::<FaDecodeFn>(b"aoryu_cuda_fa_decode\0") }.ok().map(|s| *s);
                let fa_prefill = unsafe { lib.get::<FaPrefillFn>(b"aoryu_cuda_fa_prefill\0") }.ok().map(|s| *s);
                let mmvq = unsafe { lib.get::<MmvqFn>(b"aoryu_cuda_mmvq_quant\0") }.ok().map(|s| *s);
                return Some(QuantLib { _lib: lib, gemv_quant: f, dequant: dq, rmsnorm, rope_normal, rope_neox, silu_mul, add, scale, gemm_quant_tiles, prism_apply, gdn_conv, gdn_core, fa_decode, fa_prefill, mmvq });
            }
        }
    }
    None
}

impl Drop for DynCuda {
    fn drop(&mut self) {
        unsafe { (self.cublasDestroy_v2)(self.handle); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // O buffer de pesos vem em ordem GGUF (dim0=inner/n_in varia mais rápido):
    // elemento (out,in) em w[out*n_in+in]. matvec_dev deve computar y = W_rowmajor * x.
    #[test]
    fn matvec_dev_matches_cpu_reference() {
        let Ok(b) = DynCuda::new() else { return }; // sem CUDA acessível: pula
        let (n_in, n_out) = (37usize, 19usize);
        let w: Vec<f32> = (0..n_in * n_out).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x: Vec<f32> = (0..n_in).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let buf = b.upload_f32(&w).unwrap();
        let y = b.matvec_dev(&buf, &x, n_out, n_in).unwrap();
        assert_eq!(y.len(), n_out);
        for o in 0..n_out {
            let expected: f32 = (0..n_in).map(|i| w[o * n_in + i] * x[i]).sum();
            assert!((y[o] - expected).abs() < 1e-3, "o={o} got {} expected {expected}", y[o]);
        }
    }
}
