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

pub struct DynCuda {
    _cudart: Library,
    _cublas: Library,
    scratch_x: std::sync::Mutex<(*mut std::ffi::c_void, usize)>,
    scratch_y: std::sync::Mutex<(*mut std::ffi::c_void, usize)>,
    scratch_w: std::sync::Mutex<(*mut std::ffi::c_void, usize)>,
    gpu_scratch: std::sync::Mutex<Option<GpuScratch>>,
    cudaMalloc: unsafe extern "C" fn(*mut *mut std::ffi::c_void, usize) -> cudaError_t,
    cudaFree: unsafe extern "C" fn(*mut std::ffi::c_void) -> cudaError_t,
    cudaMemcpy: unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, cudaMemcpyKind) -> cudaError_t,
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
            let cublasCreate_v2 = *cublasCreate_v2;
            let cublasDestroy_v2 = *cublasDestroy_v2;
            let cublasSgemm_v2 = *cublasSgemm_v2;
            let cublasSgemv_v2: Symbol<unsafe extern "C" fn(cublasHandle_t, i32, i32, i32, *const f32, *const f32, i32, *const f32, i32, *const f32, *mut f32, i32) -> cublasStatus_t> = cublas.get(b"cublasSgemv_v2\0").map_err(|e| AoryuError::Backend(format!("{e}")))?;
            let cublasSgemv_v2 = *cublasSgemv_v2;
            let mut handle: cublasHandle_t = std::ptr::null_mut();
            let st = cublasCreate_v2(&mut handle as *mut _);
            if st != 0 { return Err(AoryuError::Backend(format!("cublasCreate_v2 failed: {st}"))); }
            Ok(Self { _cudart: cudart, _cublas: cublas, scratch_x: std::sync::Mutex::new((std::ptr::null_mut(), 0)), scratch_y: std::sync::Mutex::new((std::ptr::null_mut(), 0)), scratch_w: std::sync::Mutex::new((std::ptr::null_mut(), 0)), gpu_scratch: std::sync::Mutex::new(None), cudaMalloc, cudaFree, cudaMemcpy, cublasCreate_v2, cublasDestroy_v2, cublasSgemm_v2, cublasSgemv_v2, handle })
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
        let st = unsafe { f(x as *mut f32, w as *const f32, n as i32, eps, if add_one {1} else {0}) };
        if st != 0 { return Err(AoryuError::Backend(format!("aoryu_cuda_rmsnorm: {st}"))); } Ok(())
    }
    pub fn rope_dev(&self, x: *mut std::ffi::c_void, n_heads: usize, head_dim: usize, pos: usize, base: f32, scale: f32) -> Result<()> {
        let lib = quant_lib().ok_or_else(|| AoryuError::Backend("aoryu_cuda.dll indisponível".into()))?;
        let f = lib.rope.ok_or_else(|| AoryuError::Backend("aoryu_cuda_rope indisponível".into()))?;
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
}

type GemvQuantFn = unsafe extern "C" fn(*const std::ffi::c_void, *const f32, *mut f32, i32, i32, i32) -> i32;
type DequantFn = unsafe extern "C" fn(*const std::ffi::c_void, *mut f32, i64, i32) -> i32;
type RmsnormFn = unsafe extern "C" fn(*mut f32, *const f32, i32, f32, i32) -> i32;
type RopeFn = unsafe extern "C" fn(*mut f32, i32, i32, i32, f32, f32) -> i32;
type SiluMulFn = unsafe extern "C" fn(*mut f32, *const f32, i32) -> i32;
type AddFn = unsafe extern "C" fn(*mut f32, *const f32, i32) -> i32;
type ScaleFn = unsafe extern "C" fn(*mut f32, i32, f32) -> i32;

pub struct QuantLib {
    _lib: Library,
    gemv_quant: GemvQuantFn,
    dequant: Option<DequantFn>,
    rmsnorm: Option<RmsnormFn>,
    rope: Option<RopeFn>,
    silu_mul: Option<SiluMulFn>,
    add: Option<AddFn>,
    scale: Option<ScaleFn>,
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
                let rope = unsafe { lib.get::<RopeFn>(b"aoryu_cuda_rope\0") }.ok().map(|s| *s);
                let silu_mul = unsafe { lib.get::<SiluMulFn>(b"aoryu_cuda_silu_mul\0") }.ok().map(|s| *s);
                let add = unsafe { lib.get::<AddFn>(b"aoryu_cuda_add\0") }.ok().map(|s| *s);
                let scale = unsafe { lib.get::<ScaleFn>(b"aoryu_cuda_scale\0") }.ok().map(|s| *s);
                return Some(QuantLib { _lib: lib, gemv_quant: f, dequant: dq, rmsnorm, rope, silu_mul, add, scale });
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
