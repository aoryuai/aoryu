#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

extern "C" {

struct AoryuCuda { cublasHandle_t blas; int device; };

__global__ void rmsnorm_f32(float* out, const float* x, const float* w, int n, float eps, int add_one) {
    extern __shared__ float ssum[]; float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = x[i]; ss += v*v; }
    ssum[threadIdx.x] = ss; __syncthreads();
    for (int s = blockDim.x/2; s>0; s>>=1) { if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x+s]; __syncthreads(); }
    float inv = rsqrtf(ssum[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float ww = w ? w[i] : 1.0f; out[i] = x[i] * inv * (add_one ? (1.0f + ww) : ww); }
}
__global__ void add_f32(float* a, const float* b, int n) { for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) a[i] += b[i]; }
__global__ void mul_f32(float* a, const float* b, int n) { for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) a[i] *= b[i]; }
__global__ void silu_mul_f32(float* gate, const float* up, int n) { for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) { float g = gate[i]; gate[i] = (g / (1.0f + expf(-g))) * up[i]; } }
__global__ void gelu_mul_f32(float* gate, const float* up, int n) { for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) { float x = gate[i]; float gel = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); gate[i] = gel * up[i]; } }
__global__ void scale_f32(float* x, float s, int n) { for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) x[i] *= s; }
__global__ void f32_to_f16(__half* out, const float* in, int n) { for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += blockDim.x*gridDim.x) out[i] = __float2half(in[i]); }
__global__ void rope_normal_f32(float* x, int n_heads, int head_dim, int pos, float freq_base, float freq_scale) {
    int h = blockIdx.x * blockDim.x + threadIdx.x; if (h >= n_heads) return; int off = h * head_dim;
    for (int i = 0; i + 1 < head_dim; i += 2) { float freq = 1.0f / powf(freq_base, (float)i / (float)head_dim); float angle = ((float)pos / fmaxf(1.0f, freq_scale)) * freq; float s,c; sincosf(angle,&s,&c); float x0=x[off+i], x1=x[off+i+1]; x[off+i]=x0*c-x1*s; x[off+i+1]=x0*s+x1*c; }
}
__global__ void rope_neox_f32(float* x, int n_heads, int head_dim, int pos, float freq_base, float freq_scale) {
    int h = blockIdx.x * blockDim.x + threadIdx.x; if (h >= n_heads) return; int off = h * head_dim; int half = head_dim/2;
    for (int i = 0; i < half; i++) { float freq = 1.0f / powf(freq_base, (float)(2*i) / (float)head_dim); float angle = ((float)pos / fmaxf(1.0f, freq_scale)) * freq; float s,c; sincosf(angle,&s,&c); float x0=x[off+i], x1=x[off+i+half]; x[off+i]=x0*c-x1*s; x[off+i+half]=x0*s+x1*c; }
}
__global__ void attn_f32(float* out, const float* q, const float* k_cache, const float* v_cache,
    int n_heads, int n_kv_heads, int head_dim, int pos, int kv_dim, float scale, int start_pos) {
    int h = blockIdx.x; if (h >= n_heads) return;
    int n_rep = n_heads / n_kv_heads; int kvh = h / n_rep; extern __shared__ float scores[];
    for (int t = threadIdx.x; t <= pos - start_pos; t += blockDim.x) {
        const float* kh = k_cache + (start_pos + t) * kv_dim + kvh * head_dim;
        const float* qh = q + h * head_dim;
        float dot = 0.0f; for (int i=0;i<head_dim;i++) dot += qh[i]*kh[i];
        scores[t] = dot * scale;
    }
    __syncthreads();
    __shared__ float sdata[256]; float maxv = -1e30f; int rows = pos - start_pos + 1;
    for (int t = threadIdx.x; t < rows; t += blockDim.x) maxv = fmaxf(maxv, scores[t]);
    sdata[threadIdx.x] = maxv; __syncthreads();
    for (int s=blockDim.x/2;s>0;s>>=1){ if(threadIdx.x<s) sdata[threadIdx.x]=fmaxf(sdata[threadIdx.x],sdata[threadIdx.x+s]); __syncthreads(); }
    maxv = sdata[0]; float sum = 0.0f;
    for (int t = threadIdx.x; t < rows; t += blockDim.x) { float v = expf(scores[t]-maxv); scores[t]=v; sum+=v; }
    sdata[threadIdx.x]=sum; __syncthreads();
    for (int s=blockDim.x/2;s>0;s>>=1){ if(threadIdx.x<s) sdata[threadIdx.x]+=sdata[threadIdx.x+s]; __syncthreads(); }
    float inv = 1.0f / (sdata[0] + 1e-20f);
    for (int t = threadIdx.x; t < rows; t += blockDim.x) scores[t] *= inv;
    __syncthreads();
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int t=0; t<rows; t++) { const float* vh = v_cache + (start_pos + t) * kv_dim + kvh * head_dim; acc += scores[t] * vh[i]; }
        out[h*head_dim + i] = acc;
    }
}

API void* aoryu_cuda_malloc(size_t bytes) { void* p=nullptr; cudaMalloc(&p, bytes); return p; }
API void aoryu_cuda_free(void* p) { if(p) cudaFree(p); }
API int aoryu_cuda_memcpy_htod(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); }
API int aoryu_cuda_memcpy_dtoh(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); }
API int aoryu_cuda_memcpy_dtod(void* dst, const void* src, size_t bytes) { return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice); }
API int aoryu_cuda_memset(void* dst, int v, size_t bytes) { return (int)cudaMemset(dst, v, bytes); }

API AoryuCuda* aoryu_cuda_init(int device) {
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    AoryuCuda* c = new AoryuCuda(); c->device = device;
    if (cublasCreate(&c->blas) != CUBLAS_STATUS_SUCCESS) { delete c; return nullptr; }
    cublasSetMathMode(c->blas, CUBLAS_DEFAULT_MATH);
    return c;
}
API void aoryu_cuda_destroy(AoryuCuda* c) { if(!c) return; cublasDestroy(c->blas); delete c; }
API int aoryu_cuda_sgemv(AoryuCuda* c, const float* w, const float* x, float* y, int n_out, int n_in) {
    const float alpha=1.0f, beta=0.0f;
    cublasStatus_t st = cublasSgemv(c->blas, CUBLAS_OP_T, n_in, n_out, &alpha, w, n_in, x, 1, &beta, y, 1);
    return (int)st;
}
API int aoryu_cuda_hgemv(AoryuCuda* c, const void* w16, const float* x, float* y, int n_out, int n_in) {
    const float alpha=1.0f, beta=0.0f;
    cublasStatus_t st = cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N,
        n_out, 1, n_in, &alpha, w16, CUDA_R_16F, n_in, x, CUDA_R_32F, n_in, &beta, y, CUDA_R_32F, n_out,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return (int)st;
}
API int aoryu_cuda_f32_to_f16(void* out16, const float* in32, int n) { f32_to_f16<<<(n+255)/256,256>>>((__half*)out16, in32, n); return (int)cudaGetLastError(); }
API int aoryu_cuda_rmsnorm(float* out, const float* x, const float* w, int n, float eps, int add_one) { rmsnorm_f32<<<1,256,256*sizeof(float)>>>(out,x,w,n,eps,add_one); return (int)cudaGetLastError(); }
API int aoryu_cuda_add(float* a, const float* b, int n) { add_f32<<<(n+255)/256,256>>>(a,b,n); return (int)cudaGetLastError(); }
API int aoryu_cuda_silu_mul(float* gate, const float* up, int n) { silu_mul_f32<<<(n+255)/256,256>>>(gate,up,n); return (int)cudaGetLastError(); }
API int aoryu_cuda_gelu_mul(float* gate, const float* up, int n) { gelu_mul_f32<<<(n+255)/256,256>>>(gate,up,n); return (int)cudaGetLastError(); }
API int aoryu_cuda_scale(float* x, float s, int n) { scale_f32<<<(n+255)/256,256>>>(x,s,n); return (int)cudaGetLastError(); }
API int aoryu_cuda_rope_normal(float* x, int n_heads, int head_dim, int pos, float freq_base, float freq_scale) { rope_normal_f32<<<(n_heads+31)/32,32>>>(x,n_heads,head_dim,pos,freq_base,freq_scale); return (int)cudaGetLastError(); }
API int aoryu_cuda_rope_neox(float* x, int n_heads, int head_dim, int pos, float freq_base, float freq_scale) { rope_neox_f32<<<(n_heads+31)/32,32>>>(x,n_heads,head_dim,pos,freq_base,freq_scale); return (int)cudaGetLastError(); }
API int aoryu_cuda_get_device_count() { int n=0; cudaGetDeviceCount(&n); return n; }
API int aoryu_cuda_attention(float* out, const float* q, const float* k_cache, const float* v_cache,
    int n_heads, int n_kv_heads, int head_dim, int pos, int kv_dim, float scale, int start_pos) {
    int rows = pos - start_pos + 1; size_t shmem = rows * sizeof(float);
    attn_f32<<<n_heads, 256, shmem>>>(out,q,k_cache,v_cache,n_heads,n_kv_heads,head_dim,pos,kv_dim,scale,start_pos);
    return (int)cudaGetLastError();
}

}
