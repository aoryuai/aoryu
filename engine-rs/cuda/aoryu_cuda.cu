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

// ---- Quantized GEMV: warp per output row, dequant on the fly (weights stay quantized on device) ----
__device__ __forceinline__ float q_f16(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* scales, int& sc, int& m) {
    if (j < 4) { sc = scales[j] & 63; m = scales[j + 4] & 63; }
    else { int q = j - 4; sc = (scales[q + 8] & 0xF) | ((scales[q] >> 6) << 4); m = (scales[q + 8] >> 4) | ((scales[q + 4] >> 6) << 4); }
}

} // fecha extern "C": templates nao podem ter linkage C

template<int TID> __device__ __forceinline__ float dequant_elem(const uint8_t* b, int i);

template<> __device__ __forceinline__ float dequant_elem<12>(const uint8_t* b, int i) { // Q4_K 144B/256
    float d = q_f16(b), dmin = q_f16(b + 2);
    int sub = i >> 5, l = i & 31, chunk = sub >> 1;
    int sc, m; get_scale_min_k4_dev(sub, b + 4, sc, m);
    uint8_t byte = b[16 + chunk * 32 + l];
    int q = (sub & 1) == 0 ? (byte & 0xF) : (byte >> 4);
    return d * (float)sc * (float)q - dmin * (float)m;
}

template<> __device__ __forceinline__ float dequant_elem<13>(const uint8_t* b, int i) { // Q5_K 176B/256
    float d = q_f16(b), dmin = q_f16(b + 2);
    int sub = i >> 5, l = i & 31, chunk = sub >> 1;
    int sc, m; get_scale_min_k4_dev(sub, b + 4, sc, m);
    uint8_t ql = b[48 + chunk * 32 + l];
    uint8_t qh = b[16 + l];
    int q = (sub & 1) == 0 ? ((ql & 0xF) + (((qh >> (2 * chunk)) & 1) ? 16 : 0))
                           : (((ql >> 4) & 0xF) + (((qh >> (2 * chunk + 1)) & 1) ? 16 : 0));
    return d * (float)sc * (float)q - dmin * (float)m;
}

template<> __device__ __forceinline__ float dequant_elem<14>(const uint8_t* b, int i) { // Q6_K 210B/256
    int half = i >> 7, local = i & 127, quad = local >> 5, l = local & 31, is = l >> 4;
    const uint8_t* ql = b + half * 64;
    const uint8_t* qh = b + 128 + half * 32;
    const uint8_t* scales = b + 192 + half * 8;
    float d = q_f16(b + 208);
    uint8_t qhb = qh[l];
    int q;
    switch (quad) {
        case 0: q = (ql[l] & 0xF) | (((qhb >> 0) & 3) << 4); break;
        case 1: q = (ql[l + 32] & 0xF) | (((qhb >> 2) & 3) << 4); break;
        case 2: q = ((ql[l] >> 4) & 0xF) | (((qhb >> 4) & 3) << 4); break;
        default: q = ((ql[l + 32] >> 4) & 0xF) | (((qhb >> 6) & 3) << 4); break;
    }
    return d * (float)(int8_t)scales[is + quad * 2] * (float)(q - 32);
}

template<> __device__ __forceinline__ float dequant_elem<8>(const uint8_t* b, int i) { // Q8_0 34B/32
    return q_f16(b) * (float)(int8_t)b[2 + (i & 31)];
}

template<> __device__ __forceinline__ float dequant_elem<2>(const uint8_t* b, int i) { // Q4_0 18B/32
    float d = q_f16(b);
    uint8_t byte = b[2 + (i & 15)];
    int q = i < 16 ? (byte & 0xF) : (byte >> 4);
    return d * (float)(q - 8);
}

template<> __device__ __forceinline__ float dequant_elem<3>(const uint8_t* b, int i) { // Q4_1 20B/32
    float d = q_f16(b), m = q_f16(b + 2);
    uint8_t byte = b[4 + (i & 15)];
    int q = i < 16 ? (byte & 0xF) : (byte >> 4);
    return d * (float)q + m;
}

template<> __device__ __forceinline__ float dequant_elem<6>(const uint8_t* b, int i) { // Q5_0 22B/32
    float d = q_f16(b);
    uint32_t qh = *reinterpret_cast<const uint32_t*>(b + 2);
    uint8_t byte = b[6 + (i & 15)];
    int q = (i < 16 ? (byte & 0xF) : (byte >> 4)) + (((qh >> i) & 1) ? 16 : 0);
    return d * (float)(q - 16);
}

template<> __device__ __forceinline__ float dequant_elem<7>(const uint8_t* b, int i) { // Q5_1 24B/32
    float d = q_f16(b), m = q_f16(b + 2);
    uint32_t qh = *reinterpret_cast<const uint32_t*>(b + 4);
    uint8_t byte = b[8 + (i & 15)];
    int q = (i < 16 ? (byte & 0xF) : (byte >> 4)) + (((qh >> i) & 1) ? 16 : 0);
    return d * (float)q + m;
}

template<int TID, int BE, int BB>
__global__ void gemv_quant_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= n_out) return;
    const uint8_t* row_w = w + (size_t)warp * (n_in / BE) * BB;
    float acc = 0.0f;
    for (int e = lane; e < n_in; e += 32) {
        acc += dequant_elem<TID>(row_w + (size_t)(e / BE) * BB, e % BE) * x[e];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[warp] = acc;
}

// v2 (Q4_K/Q5_K/Q6_K): escamas/minimas resolvidas 1x por sub-bloco (uniforme no warp),
// em vez de unpack por elemento como no kernel generico.
__global__ void gemv_q4k_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= n_out) return;
    const uint8_t* row_w = w + (size_t)warp * (n_in / 256) * 144;
    float acc = 0.0f;
    int n_sb = n_in / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row_w + (size_t)sb * 144;
        float d = q_f16(blk), dmin = q_f16(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xp = x + sb * 256;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            int sc, mn; get_scale_min_k4_dev(sub, scales, sc, mn);
            float d1 = d * (float)sc, m1 = dmin * (float)mn;
            uint8_t byte = qs[(sub >> 1) * 32 + lane];
            int q = (sub & 1) == 0 ? (byte & 0xF) : (byte >> 4);
            acc += (d1 * (float)q - m1) * xp[sub * 32 + lane];
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[warp] = acc;
}

__global__ void gemv_q5k_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= n_out) return;
    const uint8_t* row_w = w + (size_t)warp * (n_in / 256) * 176;
    float acc = 0.0f;
    int n_sb = n_in / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row_w + (size_t)sb * 176;
        float d = q_f16(blk), dmin = q_f16(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xp = x + sb * 256;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            int sc, mn; get_scale_min_k4_dev(sub, scales, sc, mn);
            float d1 = d * (float)sc, m1 = dmin * (float)mn;
            uint8_t ql = qs[(sub >> 1) * 32 + lane];
            int bit = (qh[lane] >> (2 * (sub >> 1) + (sub & 1))) & 1;
            int q = ((sub & 1) == 0 ? (ql & 0xF) : (ql >> 4)) + (bit ? 16 : 0);
            acc += (d1 * (float)q - m1) * xp[sub * 32 + lane];
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[warp] = acc;
}

__global__ void gemv_q6k_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= n_out) return;
    const uint8_t* row_w = w + (size_t)warp * (n_in / 256) * 210;
    float acc = 0.0f;
    int n_sb = n_in / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row_w + (size_t)sb * 210;
        float d = q_f16(blk + 208);
        const uint8_t* scales = blk + 192;
        const float* xp = x + sb * 256;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            uint8_t qhb = qh[lane];
            #pragma unroll
            for (int quad = 0; quad < 4; ++quad) {
                // escala depende só de lane>>4 (2 valores por quad): select, sem array indexado por lane
                float s = (lane < 16) ? d * (float)(int8_t)scales[half * 8 + quad * 2]
                                      : d * (float)(int8_t)scales[half * 8 + quad * 2 + 1];
                int q;
                switch (quad) {
                    case 0: q = (ql[lane] & 0xF) | (((qhb >> 0) & 3) << 4); break;
                    case 1: q = (ql[lane + 32] & 0xF) | (((qhb >> 2) & 3) << 4); break;
                    case 2: q = ((ql[lane] >> 4) & 0xF) | (((qhb >> 4) & 3) << 4); break;
                    default: q = ((ql[lane + 32] >> 4) & 0xF) | (((qhb >> 6) & 3) << 4); break;
                }
                acc += s * (float)(q - 32) * xp[half * 128 + quad * 32 + lane];
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[warp] = acc;
}

template<int TID, int BE, int BB>
__global__ void dequant_matrix_kernel(const uint8_t* w, float* out, int64_t n_elems) {
    int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_elems) return;
    out[e] = dequant_elem<TID>(w + (size_t)(e / BE) * BB, (int)(e % BE));
}

API int aoryu_cuda_dequant(const void* w, float* out, int64_t n_elems, int type_id) {
    if (!w || !out || n_elems <= 0) return -1;
    int blocks = (int)((n_elems + 255) / 256);
    const uint8_t* wp = (const uint8_t*)w;
    switch (type_id) {
        case 12: dequant_matrix_kernel<12, 256, 144><<<blocks, 256>>>(wp, out, n_elems); break;
        case 13: dequant_matrix_kernel<13, 256, 176><<<blocks, 256>>>(wp, out, n_elems); break;
        case 14: dequant_matrix_kernel<14, 256, 210><<<blocks, 256>>>(wp, out, n_elems); break;
        case 8:  dequant_matrix_kernel<8, 32, 34><<<blocks, 256>>>(wp, out, n_elems); break;
        case 2:  dequant_matrix_kernel<2, 32, 18><<<blocks, 256>>>(wp, out, n_elems); break;
        case 3:  dequant_matrix_kernel<3, 32, 20><<<blocks, 256>>>(wp, out, n_elems); break;
        case 6:  dequant_matrix_kernel<6, 32, 22><<<blocks, 256>>>(wp, out, n_elems); break;
        case 7:  dequant_matrix_kernel<7, 32, 24><<<blocks, 256>>>(wp, out, n_elems); break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

API int aoryu_cuda_gemv_quant(const void* w, const float* x, float* y, int n_out, int n_in, int type_id) {
    if (!w || !x || !y || n_out <= 0 || n_in <= 0) return -1;
    const int grid = (n_out + 7) / 8;
    const uint8_t* wp = (const uint8_t*)w;
    switch (type_id) {
        case 12: gemv_q4k_kernel<<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 13: gemv_q5k_kernel<<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 14: gemv_q6k_kernel<<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 8:  gemv_quant_kernel<8, 32, 34><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 2:  gemv_quant_kernel<2, 32, 18><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 3:  gemv_quant_kernel<3, 32, 20><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 6:  gemv_quant_kernel<6, 32, 22><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 7:  gemv_quant_kernel<7, 32, 24><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

// Atenção decode: 1 query x n_pos keys/values (contíguos). Um bloco por head.
__global__ void attn_decode_kernel(const float* q, const float* k, const float* v, float* out,
    int n_head, int n_kv_head, int q_head_dim, int v_head_dim, int kv_dim, int n_pos, float scale, float softcap) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int tid = threadIdx.x;
    int kvh = h / (n_head / max(1,n_kv_head));
    extern __shared__ float smem[]; // scores[n_pos]
    float* scores = smem;
    const float* qh = q + h * q_head_dim;
    // scores
    for (int t = tid; t < n_pos; t += blockDim.x) {
        const float* kh = k + t * kv_dim + kvh * q_head_dim;
        float dot = 0.0f;
        for (int i = 0; i < q_head_dim; ++i) dot += qh[i] * kh[i];
        float sc = dot * scale;
        if (softcap > 0.0f) { float z = sc / softcap; sc = softcap * tanhf(z); }
        scores[t] = sc;
    }
    __syncthreads();
    // softmax (thread 0) - n_pos small/medium
    if (tid == 0) {
        float mx = -1e30f;
        for (int t=0;t<n_pos;++t) if (scores[t] > mx) mx = scores[t];
        float sum = 0.0f;
        for (int t=0;t<n_pos;++t) { scores[t] = expf(scores[t]-mx); sum += scores[t]; }
        float inv = sum > 0.0f ? 1.0f/sum : 0.0f;
        for (int t=0;t<n_pos;++t) scores[t] *= inv;
    }
    __syncthreads();
    // weighted V
    for (int i = tid; i < v_head_dim; i += blockDim.x) {
        float acc = 0.0f;
        const float* vv = v + kvh * v_head_dim + i;
        for (int t=0;t<n_pos;++t) acc += scores[t] * vv[t * kv_dim];
        out[h * v_head_dim + i] = acc;
    }
}

API int aoryu_cuda_attn_decode(const float* q, const float* k, const float* v, float* out,
    int n_head, int n_kv_head, int q_head_dim, int v_head_dim, int kv_dim, int n_pos, float scale, float softcap) {
    if (!q||!k||!v||!out||n_head<=0||n_pos<=0) return -1;
    size_t smem = (size_t)n_pos * sizeof(float);
    attn_decode_kernel<<<n_head, 128, smem>>>(q,k,v,out,n_head,n_kv_head,q_head_dim,v_head_dim,kv_dim,n_pos,scale,softcap);
    return (int)cudaGetLastError();
}
