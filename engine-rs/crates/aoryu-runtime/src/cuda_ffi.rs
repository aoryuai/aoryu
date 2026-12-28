#![allow(dead_code)]
use std::ffi::c_void;

pub type CudaCtx = *mut c_void;
pub type CudaFnInit = unsafe extern "C" fn(i32) -> CudaCtx;
pub type CudaFnDestroy = unsafe extern "C" fn(CudaCtx);
pub type CudaFnMalloc = unsafe extern "C" fn(usize) -> *mut c_void;
pub type CudaFnFree = unsafe extern "C" fn(*mut c_void);
pub type CudaFnMemcpyHtod = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32;
pub type CudaFnMemcpyDtoh = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32;
pub type CudaFnSgemv = unsafe extern "C" fn(CudaCtx, *const f32, *const f32, *mut f32, i32, i32) -> i32;
pub type CudaFnHgemv = unsafe extern "C" fn(CudaCtx, *const c_void, *const f32, *mut f32, i32, i32) -> i32;
pub type CudaFnF32ToF16 = unsafe extern "C" fn(*mut c_void, *const f32, i32) -> i32;
pub type CudaFnGetDeviceCount = unsafe extern "C" fn() -> i32;
pub type CudaFnAttention = unsafe extern "C" fn(*mut f32,*const f32,*const f32,*const f32,i32,i32,i32,i32,i32,f32,i32) -> i32;
pub type CudaFnMemcpyDtod = unsafe extern "C" fn(*mut c_void,*const c_void,usize) -> i32;
pub type CudaFnMemset = unsafe extern "C" fn(*mut c_void,i32,usize) -> i32;
pub type CudaFnRmsnorm = unsafe extern "C" fn(*mut f32,*const f32,*const f32,i32,f32,i32) -> i32;
pub type CudaFnAdd = unsafe extern "C" fn(*mut f32,*const f32,i32) -> i32;
pub type CudaFnSiluMul = unsafe extern "C" fn(*mut f32,*const f32,i32) -> i32;
pub type CudaFnGeluMul = unsafe extern "C" fn(*mut f32,*const f32,i32) -> i32;
pub type CudaFnScale = unsafe extern "C" fn(*mut f32,f32,i32) -> i32;
pub type CudaFnRopeNormal = unsafe extern "C" fn(*mut f32,i32,i32,i32,f32,f32) -> i32;
pub type CudaFnRopeNeox = unsafe extern "C" fn(*mut f32,i32,i32,i32,f32,f32) -> i32;

#[derive(Clone)]
pub struct CudaApi {
    pub ctx: CudaCtx,
    pub destroy: CudaFnDestroy,
    pub malloc: CudaFnMalloc,
    pub free: CudaFnFree,
    pub htod: CudaFnMemcpyHtod,
    pub dtoh: CudaFnMemcpyDtoh,
    pub dtod: CudaFnMemcpyDtod,
    pub memset: CudaFnMemset,
    pub sgemv: CudaFnSgemv,
    pub hgemv: CudaFnHgemv,
    pub f32_to_f16: CudaFnF32ToF16,
    pub attention: CudaFnAttention,
    pub rmsnorm: CudaFnRmsnorm,
    pub add: CudaFnAdd,
    pub silu_mul: CudaFnSiluMul,
    pub gelu_mul: CudaFnGeluMul,
    pub scale: CudaFnScale,
    pub rope_normal: CudaFnRopeNormal,
    pub rope_neox: CudaFnRopeNeox,
}
unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    #[link(name="kernel32")]
    extern "system" {
        pub fn LoadLibraryA(name: *const u8) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void { GetProcAddress(lib, name.as_ptr()) }
}

#[cfg(windows)]
pub unsafe fn load() -> Option<CudaApi> {
    use std::ffi::CString;
    let candidates = [
        b"aoryu_cuda.dll\0".as_ptr(),
        b".\\cuda\\aoryu_cuda.dll\0".as_ptr(),
        b"engine-rs\\cuda\\aoryu_cuda.dll\0".as_ptr(),
    ];
    let mut lib = std::ptr::null_mut();
    for c in candidates { lib = win::LoadLibraryA(c); if !lib.is_null() { break; } }
    if lib.is_null() { return None; }
    macro_rules! g { ($n:expr, $t:ty) => {{ let p = win::sym(lib, $n); if p.is_null() { return None; } std::mem::transmute::<*mut c_void, $t>(p) }}; }
    let init: CudaFnInit = g!(b"aoryu_cuda_init\0", CudaFnInit);
    let ctx = init(0);
    if ctx.is_null() { return None; }
    Some(CudaApi {
        ctx,
        destroy: g!(b"aoryu_cuda_destroy\0", CudaFnDestroy),
        malloc: g!(b"aoryu_cuda_malloc\0", CudaFnMalloc),
        free: g!(b"aoryu_cuda_free\0", CudaFnFree),
        htod: g!(b"aoryu_cuda_memcpy_htod\0", CudaFnMemcpyHtod),
        dtoh: g!(b"aoryu_cuda_memcpy_dtoh\0", CudaFnMemcpyDtoh),
        sgemv: g!(b"aoryu_cuda_sgemv\0", CudaFnSgemv),
        dtod: g!(b"aoryu_cuda_memcpy_dtod\0", CudaFnMemcpyDtod),
        memset: g!(b"aoryu_cuda_memset\0", CudaFnMemset),
        hgemv: g!(b"aoryu_cuda_hgemv\0", CudaFnHgemv),
        f32_to_f16: g!(b"aoryu_cuda_f32_to_f16\0", CudaFnF32ToF16),
        attention: g!(b"aoryu_cuda_attention\0", CudaFnAttention),
        rmsnorm: g!(b"aoryu_cuda_rmsnorm\0", CudaFnRmsnorm),
        add: g!(b"aoryu_cuda_add\0", CudaFnAdd),
        silu_mul: g!(b"aoryu_cuda_silu_mul\0", CudaFnSiluMul),
        gelu_mul: g!(b"aoryu_cuda_gelu_mul\0", CudaFnGeluMul),
        scale: g!(b"aoryu_cuda_scale\0", CudaFnScale),
        rope_normal: g!(b"aoryu_cuda_rope_normal\0", CudaFnRopeNormal),
        rope_neox: g!(b"aoryu_cuda_rope_neox\0", CudaFnRopeNeox),
    })
}
