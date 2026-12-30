//! Execução GPU via CUDA (driver API carregada dinamicamente) com kernel PTX
//! próprio (`cuda/matvec.cu` compilado para `cuda/matvec.ptx`).
//!
//! Nada de llama.cpp: o kernel é nosso e roda na GPU quando há driver NVIDIA.
//! Sem driver/PTX válido, o motor usa CPU automaticamente (fallback).

#[cfg(target_os = "windows")]
mod imp {
    use aoryu_core::{AoryuError, Result};
    use std::collections::HashMap;
    use std::ffi::c_void;

    static PTX: &str = include_str!("../cuda/matvec.ptx");
    type CuResult = i32;
    const CUDA_SUCCESS: CuResult = 0;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp: *const u16) -> *mut c_void;
        fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(h: *mut c_void) -> i32;
    }

    struct CuTensor {
        ptr: u64,
        ty: i32,
        rows: i32,
        cols: i32,
        bytes: usize,
    }

    pub struct Cuda {
        lib: *mut c_void,
        ctx: *mut c_void,
        module: *mut c_void,
        func: *mut c_void,
        pub device_name: String,
        pub vram_total_mb: u64,
        tensors: HashMap<String, CuTensor>,
        x_buf: u64,
        y_buf: u64,
        cu_ctx_set_current: unsafe extern "system" fn(*mut c_void) -> CuResult,
        cu_mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> CuResult,
        cu_mem_free: unsafe extern "system" fn(u64) -> CuResult,
        cu_memcpy_htod: unsafe extern "system" fn(u64, *const c_void, usize) -> CuResult,
        cu_memcpy_dtoh: unsafe extern "system" fn(*mut c_void, u64, usize) -> CuResult,
        cu_launch_kernel: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CuResult,
        cu_ctx_synchronize: unsafe extern "system" fn() -> CuResult,
        cu_module_unload: unsafe extern "system" fn(*mut c_void) -> CuResult,
        cu_ctx_destroy: unsafe extern "system" fn(*mut c_void) -> CuResult,
    }

    impl Cuda {
        pub fn open(x_cap: usize, y_cap: usize) -> Result<Self> {
            let mut wide: Vec<u16> = "nvcuda.dll".encode_utf16().collect();
            wide.push(0);
            let lib = unsafe { LoadLibraryW(wide.as_ptr()) };
            if lib.is_null() {
                return Err(AoryuError::other(
                    "nvcuda.dll não encontrado (driver NVIDIA ausente)",
                ));
            }
            unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
                let mut c = name.as_bytes().to_vec();
                c.push(0);
                let p = GetProcAddress(lib, c.as_ptr());
                if p.is_null() {
                    return Err(AoryuError::other(format!(
                        "CUDA: símbolo '{name}' ausente em nvcuda.dll"
                    )));
                }
                Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
            }
            unsafe fn ck(r: CuResult, what: &str) -> Result<()> {
                if r == CUDA_SUCCESS {
                    Ok(())
                } else {
                    Err(AoryuError::other(format!(
                        "CUDA: {what} falhou (código {r})"
                    )))
                }
            }
            let r = (|| -> Result<Self> {
                unsafe {
                    let cu_init: unsafe extern "system" fn(u32) -> CuResult = sym(lib, "cuInit")?;
                    ck(cu_init(0), "cuInit")?;
                    let cu_device_get: unsafe extern "system" fn(*mut i32, i32) -> CuResult =
                        sym(lib, "cuDeviceGet")?;
                    let cu_device_get_name: unsafe extern "system" fn(
                        *mut u8,
                        i32,
                        i32,
                    )
                        -> CuResult = sym(lib, "cuDeviceGetName")?;
                    let cu_device_total_mem: unsafe extern "system" fn(
                        *mut usize,
                        i32,
                    )
                        -> CuResult = sym(lib, "cuDeviceTotalMem_v2")?;
                    let cu_ctx_create: unsafe extern "system" fn(
                        *mut *mut c_void,
                        u32,
                        i32,
                    ) -> CuResult = sym(lib, "cuCtxCreate_v2")?;
                    let cu_module_load_data: unsafe extern "system" fn(
                        *mut *mut c_void,
                        *const c_void,
                    )
                        -> CuResult = sym(lib, "cuModuleLoadData")?;
                    let cu_module_get_function: unsafe extern "system" fn(
                        *mut *mut c_void,
                        *mut c_void,
                        *const u8,
                    )
                        -> CuResult = sym(lib, "cuModuleGetFunction")?;
                    let cu_ctx_set_current = sym(lib, "cuCtxSetCurrent")?;
                    let cu_mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> CuResult =
                        sym(lib, "cuMemAlloc_v2")?;
                    let cu_mem_free: unsafe extern "system" fn(u64) -> CuResult =
                        sym(lib, "cuMemFree_v2")?;
                    let cu_memcpy_htod = sym(lib, "cuMemcpyHtoD_v2")?;
                    let cu_memcpy_dtoh = sym(lib, "cuMemcpyDtoH_v2")?;
                    let cu_launch_kernel = sym(lib, "cuLaunchKernel")?;
                    let cu_ctx_synchronize = sym(lib, "cuCtxSynchronize")?;
                    let cu_module_unload = sym(lib, "cuModuleUnload")?;
                    let cu_ctx_destroy = sym(lib, "cuCtxDestroy_v2")?;

                    let mut dev: i32 = 0;
                    ck(cu_device_get(&mut dev, 0), "cuDeviceGet (nenhuma GPU CUDA)")?;
                    let mut name_buf = [0u8; 128];
                    let _ = cu_device_get_name(name_buf.as_mut_ptr(), 128, dev);
                    let device_name = String::from_utf8_lossy(&name_buf)
                        .trim_end_matches('\0')
                        .to_string();
                    let mut total: usize = 0;
                    let _ = cu_device_total_mem(&mut total, dev);
                    let mut ctx: *mut c_void = std::ptr::null_mut();
                    ck(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate")?;
                    let mut ptx_bytes = PTX.as_bytes().to_vec();
                    ptx_bytes.push(0);
                    let mut module: *mut c_void = std::ptr::null_mut();
                    ck(
                        cu_module_load_data(&mut module, ptx_bytes.as_ptr() as *const c_void),
                        "cuModuleLoadData (PTX)",
                    )?;
                    let mut func: *mut c_void = std::ptr::null_mut();
                    ck(
                        cu_module_get_function(&mut func, module, b"matvec\0".as_ptr()),
                        "cuModuleGetFunction",
                    )?;
                    let mut x_buf: u64 = 0;
                    let mut y_buf: u64 = 0;
                    ck(cu_mem_alloc(&mut x_buf, x_cap.max(16) * 4), "cuMemAlloc(x)")?;
                    ck(cu_mem_alloc(&mut y_buf, y_cap.max(16) * 4), "cuMemAlloc(y)")?;
                    Ok(Self {
                        lib,
                        ctx,
                        module,
                        func,
                        device_name,
                        vram_total_mb: (total / (1024 * 1024)) as u64,
                        tensors: HashMap::new(),
                        x_buf,
                        y_buf,
                        cu_ctx_set_current,
                        cu_mem_alloc,
                        cu_mem_free,
                        cu_memcpy_htod,
                        cu_memcpy_dtoh,
                        cu_launch_kernel,
                        cu_ctx_synchronize,
                        cu_module_unload,
                        cu_ctx_destroy,
                    })
                }
            })();
            if r.is_err() {
                unsafe {
                    FreeLibrary(lib);
                }
            }
            r
        }

        pub fn upload(
            &mut self,
            name: &str,
            ty_code: i32,
            rows: usize,
            cols: usize,
            data: &[u8],
        ) -> Result<()> {
            let mut ptr: u64 = 0;
            unsafe {
                if (self.cu_ctx_set_current)(self.ctx) != CUDA_SUCCESS {
                    return Err(AoryuError::other("CUDA: falha ao ativar contexto"));
                }
                let rc = (self.cu_mem_alloc)(&mut ptr, data.len());
                if rc != CUDA_SUCCESS {
                    return Err(AoryuError::other(format!(
                        "CUDA: cuMemAlloc({} bytes) falhou ({rc})",
                        data.len()
                    )));
                }
                let rc = (self.cu_memcpy_htod)(ptr, data.as_ptr() as *const c_void, data.len());
                if rc != CUDA_SUCCESS {
                    let _ = (self.cu_mem_free)(ptr);
                    return Err(AoryuError::other(format!(
                        "CUDA: cuMemcpyHtoD falhou ({rc})"
                    )));
                }
            }
            self.tensors.insert(
                name.to_string(),
                CuTensor {
                    ptr,
                    ty: ty_code,
                    rows: rows as i32,
                    cols: cols as i32,
                    bytes: data.len(),
                },
            );
            Ok(())
        }

        pub fn has(&self, name: &str) -> bool {
            self.tensors.contains_key(name)
        }

        pub fn matvec(&self, name: &str, x: &[f32], y: &mut [f32]) -> Result<()> {
            let t = self.tensors.get(name).ok_or_else(|| {
                AoryuError::other(format!("CUDA: tensor '{name}' não está na GPU"))
            })?;
            if x.len() != t.cols as usize || y.len() < t.rows as usize {
                return Err(AoryuError::other(format!(
                    "CUDA: dimensões inválidas em {name} (x={}, y={}, esperado {}x{})",
                    x.len(),
                    y.len(),
                    t.rows,
                    t.cols
                )));
            }
            unsafe {
                if (self.cu_ctx_set_current)(self.ctx) != CUDA_SUCCESS {
                    return Err(AoryuError::other("CUDA: falha ao ativar contexto"));
                }
                let rc =
                    (self.cu_memcpy_htod)(self.x_buf, x.as_ptr() as *const c_void, x.len() * 4);
                if rc != CUDA_SUCCESS {
                    return Err(AoryuError::other(format!("CUDA: HtoD(x) falhou ({rc})")));
                }
                let mut w_ptr = t.ptr;
                let mut ty = t.ty;
                let mut rows = t.rows;
                let mut cols = t.cols;
                let mut xptr = self.x_buf;
                let mut yptr = self.y_buf;
                let mut params: [*mut c_void; 6] = [
                    &mut w_ptr as *mut u64 as *mut c_void,
                    &mut ty as *mut i32 as *mut c_void,
                    &mut rows as *mut i32 as *mut c_void,
                    &mut cols as *mut i32 as *mut c_void,
                    &mut xptr as *mut u64 as *mut c_void,
                    &mut yptr as *mut u64 as *mut c_void,
                ];
                let rc = (self.cu_launch_kernel)(
                    self.func,
                    rows as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if rc != CUDA_SUCCESS {
                    return Err(AoryuError::other(format!(
                        "CUDA: cuLaunchKernel({name}) falhou ({rc})"
                    )));
                }
                let rc = (self.cu_ctx_synchronize)();
                if rc != CUDA_SUCCESS {
                    return Err(AoryuError::other(format!(
                        "CUDA: cuCtxSynchronize falhou ({rc})"
                    )));
                }
                let rc =
                    (self.cu_memcpy_dtoh)(y.as_mut_ptr() as *mut c_void, self.y_buf, y.len() * 4);
                if rc != CUDA_SUCCESS {
                    return Err(AoryuError::other(format!("CUDA: DtoH(y) falhou ({rc})")));
                }
            }
            Ok(())
        }
    }

    impl Drop for Cuda {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.cu_ctx_set_current)(self.ctx);
                for (_, t) in self.tensors.drain() {
                    let _ = (self.cu_mem_free)(t.ptr);
                    let _ = t.bytes;
                }
                let _ = (self.cu_mem_free)(self.x_buf);
                let _ = (self.cu_mem_free)(self.y_buf);
                let _ = (self.cu_module_unload)(self.module);
                let _ = (self.cu_ctx_destroy)(self.ctx);
                FreeLibrary(self.lib);
            }
        }
    }

    // O contexto CUDA é usado apenas na thread que criou o Engine.
    unsafe impl Send for Cuda {}
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use aoryu_core::{AoryuError, Result};

    pub struct Cuda {
        pub device_name: String,
        pub vram_total_mb: u64,
    }

    impl Cuda {
        pub fn open(_x_cap: usize, _y_cap: usize) -> Result<Self> {
            Err(AoryuError::other(
                "CUDA nesta versão do motor nativo está habilitado apenas no Windows",
            ))
        }
        pub fn upload(
            &mut self,
            _name: &str,
            _ty: i32,
            _rows: usize,
            _cols: usize,
            _data: &[u8],
        ) -> Result<()> {
            Err(AoryuError::other("CUDA indisponível"))
        }
        pub fn has(&self, _name: &str) -> bool {
            false
        }
        pub fn matvec(&self, _name: &str, _x: &[f32], _y: &mut [f32]) -> Result<()> {
            Err(AoryuError::other("CUDA indisponível"))
        }
    }
}

pub use imp::Cuda;
