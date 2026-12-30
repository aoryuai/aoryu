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

// TQ1_0 (id 34, 54B/256): ternário { -d, 0, +d } via truque pow3 do ggml.
// Ordem dos elementos: qs[0..32) x pow3[0..5) (160), qs[32..48) x pow3[0..5) (80),
// qh[0..4) x pow3[0..4) (16). xi = ((uint16)(q*pow3[n]) * 3) >> 8) - 1.
__device__ __forceinline__ float tq1_trit(uint8_t byte, int n, float d) {
    static const uint8_t POW3[6] = {1, 3, 9, 27, 81, 243};
    uint8_t q = (uint8_t)(byte * POW3[n]);
    int xi = (int)(((uint32_t)q * 3u) >> 8) - 1;
    return (float)xi * d;
}

template<> __device__ __forceinline__ float dequant_elem<34>(const uint8_t* b, int i) { // TQ1_0 54B/256
    float d = q_f16(b + 52);
    if (i < 160) return tq1_trit(b[i & 31], i / 32, d);
    if (i < 240) return tq1_trit(b[32 + ((i - 160) & 15)], (i - 160) / 16, d);
    return tq1_trit(b[48 + ((i - 240) & 3)], (i - 240) / 4, d);
}

// Q2_K (id 10, 84B/256): scales[16] + qs[64] + d(f16) + dmin(f16).
// Elemento: sub-bloco de 16 (is = i/16), dl = d*(sc&0xF), ml = dmin*(sc>>4);
// metade n = (is>=8), dentro da metade: l = i&15, byte = qs[n*32 + (is&4) + l], shift = ((is>>1)&3)*2... 
// Segue exatamente a ordem de dequantize_row_q2_K do ggml (e da referência Rust).
template<> __device__ __forceinline__ float dequant_elem<10>(const uint8_t* b, int i) { // Q2_K 84B/256
    float d = q_f16(b + 80), dmin = q_f16(b + 82);
    int is = i >> 4;            // 0..15 sub-blocos de 16
    int l = i & 15;
    uint8_t sc = b[is];
    float dl = d * (float)(sc & 0xF);
    float ml = dmin * (float)(sc >> 4);
    int n = is >> 3;            // metade (0/1)
    int pair = (is >> 1) & 3;   // 0..3 dentro da metade (cada par = 2 sub-blocos de 16)
    int second = is & 1;        // 0 = qs[l], 1 = qs[l+16]
    int shift = pair * 2;
    uint8_t byte = b[16 + n * 32 + second * 16 + l];
    int q = (byte >> shift) & 3;
    return dl * (float)q - ml;
}

// Q3_K (id 11, 110B/256): hmask[32] + qs[64] + scales[12] + d(f16).
// Escalas: shuffle aux do ggml (kmask1/kmask2) -> 16 escalas com sinal (valor-32).
__device__ __forceinline__ void q3k_scales_dev(const uint8_t* b, int16_t* scales) {
    uint8_t aux[16];
    for (int i = 0; i < 12; ++i) aux[i] = b[96 + i];
    aux[12] = aux[13] = aux[14] = aux[15] = 0;
    auto rd = [&](int i) -> uint32_t { return (uint32_t)aux[i*4] | ((uint32_t)aux[i*4+1] << 8) | ((uint32_t)aux[i*4+2] << 16) | ((uint32_t)aux[i*4+3] << 24); };
    auto wr = [&](int i, uint32_t v) { aux[i*4] = (uint8_t)v; aux[i*4+1] = (uint8_t)(v >> 8); aux[i*4+2] = (uint8_t)(v >> 16); aux[i*4+3] = (uint8_t)(v >> 24); };
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    uint32_t a0 = rd(0), a1 = rd(1), a2 = rd(2);
    wr(2, ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4));
    wr(3, ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4));
    wr(0, (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4));
    wr(1, (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4));
    for (int i = 0; i < 16; ++i) scales[i] = (int16_t)(int8_t)aux[i];
}

template<> __device__ __forceinline__ float dequant_elem<11>(const uint8_t* b, int i) { // Q3_K 110B/256
    float d_all = q_f16(b + 108);
    int16_t scales[16];
    q3k_scales_dev(b, scales);
    int is = i >> 4;            // 0..15
    int l = i & 15;
    float dl = d_all * (float)(scales[is] - 32);
    int n = is >> 3;
    int pair = (is >> 1) & 3;
    int second = is & 1;
    int shift = pair * 2;
    int m = 1 << (n * 4 + pair); // bit do hmask (ggml: nao reseta entre metades)
    int idx = second * 16 + l;  // 0..31 dentro da metade
    int qv = (b[32 + n * 32 + idx] >> shift) & 3;
    int adj = (b[idx] & m) != 0 ? 0 : 4;
    return dl * (float)(qv - adj);
}

template<int TID, int BE, int BB>
__global__ void gemv_quant_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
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
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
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
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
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
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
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

// ---- GEMV dedicados v2: TQ1_0 / Q2_K / Q3_K (escalas 1x por bloco, lane = elemento) ----
__global__ void gemv_tq1_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
    const uint8_t* row_w = w + (size_t)warp * (n_in / 256) * 54;
    float acc = 0.0f;
    int n_sb = n_in / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row_w + (size_t)sb * 54;
        float d = q_f16(blk + 52);
        const float* xp = x + sb * 256;
        // 160 elementos: qs[0..32) x 5 trits; lane cobre os 32 bytes de cada trit.
        #pragma unroll
        for (int n = 0; n < 5; ++n) acc += tq1_trit(blk[lane], n, d) * xp[n * 32 + lane];
        // 80 elementos: qs[32..48) x 5 trits; lane<16 usa o byte, demais contribuem 0.
        #pragma unroll
        for (int n = 0; n < 5; ++n) {
            float wv = (lane < 16) ? tq1_trit(blk[32 + lane], n, d) : 0.0f;
            float xv = (lane < 16) ? xp[160 + n * 16 + lane] : 0.0f;
            acc += wv * xv;
        }
        // 16 elementos: qh[0..4) x 4 trits; lane<4.
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float wv = (lane < 4) ? tq1_trit(blk[48 + lane], n, d) : 0.0f;
            float xv = (lane < 4) ? xp[240 + n * 4 + lane] : 0.0f;
            acc += wv * xv;
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[warp] = acc;
}

__global__ void gemv_q2k_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
    const uint8_t* row_w = w + (size_t)warp * (n_in / 256) * 84;
    float acc = 0.0f;
    int n_sb = n_in / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row_w + (size_t)sb * 84;
        float d = q_f16(blk + 80), dmin = q_f16(blk + 82);
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16;
        const float* xp = x + sb * 256;
        // Ordem ggml: n=0..1 (metades), par p=0..3, sub-bloco A (l 0..15), sub-bloco B (l+16).
        // Posição global dentro do bloco: n*128 + p*32 + (second?16:0) + l.
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int shift = p * 2;
                #pragma unroll
                for (int second = 0; second < 2; ++second) {
                    int is = n * 8 + p * 2 + second;
                    uint8_t sc = scales[is];
                    float dl = d * (float)(sc & 0xF);
                    float ml = dmin * (float)(sc >> 4);
                    // Apenas lane<16 tem elemento neste sub-bloco de 16; os demais
                    // contribuem 0 (evita ler qs[lane]/x[lane] além do sub-bloco).
                    float wv = 0.0f, xv = 0.0f;
                    if (lane < 16) {
                        wv = dl * (float)((qs[n * 32 + second * 16 + lane] >> shift) & 3) - ml;
                        xv = xp[n * 128 + p * 32 + second * 16 + lane];
                    }
                    acc += wv * xv;
                }
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[warp] = acc;
}

__global__ void gemv_q3k_kernel(const uint8_t* w, const float* x, float* y, int n_out, int n_in) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
    const uint8_t* row_w = w + (size_t)warp * (n_in / 256) * 110;
    float acc = 0.0f;
    int n_sb = n_in / 256;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = row_w + (size_t)sb * 110;
        float d_all = q_f16(blk + 108);
        int16_t scales[16];
        q3k_scales_dev(blk, scales);
        const uint8_t* hmask = blk;
        const uint8_t* qs = blk + 32;
        const float* xp = x + sb * 256;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int shift = p * 2;
                int m = 1 << (n * 4 + p); // ggml: m nao reseta entre metades
                #pragma unroll
                for (int second = 0; second < 2; ++second) {
                    int is = n * 8 + p * 2 + second;
                    float dl = d_all * (float)(scales[is] - 32);
                    // Apenas lane<16 tem elemento neste sub-bloco de 16.
                    float wv = 0.0f, xv = 0.0f;
                    if (lane < 16) {
                        int idx = second * 16 + lane;
                        int qv = (qs[n * 32 + idx] >> shift) & 3;
                        int adj = (hmask[idx] & m) != 0 ? 0 : 4;
                        wv = dl * (float)(qv - adj);
                        xv = xp[n * 128 + p * 32 + second * 16 + lane];
                    }
                    acc += wv * xv;
                }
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
        case 34: dequant_matrix_kernel<34, 256, 54><<<blocks, 256>>>(wp, out, n_elems); break;
        case 10: dequant_matrix_kernel<10, 256, 84><<<blocks, 256>>>(wp, out, n_elems); break;
        case 11: dequant_matrix_kernel<11, 256, 110><<<blocks, 256>>>(wp, out, n_elems); break;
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
        case 34: gemv_tq1_kernel<<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 10: gemv_q2k_kernel<<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 11: gemv_q3k_kernel<<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 8:  gemv_quant_kernel<8, 32, 34><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 2:  gemv_quant_kernel<2, 32, 18><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 3:  gemv_quant_kernel<3, 32, 20><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 6:  gemv_quant_kernel<6, 32, 22><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        case 7:  gemv_quant_kernel<7, 32, 24><<<grid, 256>>>(wp, x, y, n_out, n_in); break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

// ---- GEMM quantizado por tiles (prefill): Y[T x n_out] = X[T x n_in] . W^T ----
// Tile: 8 warps = 8 linhas de saída; cada warp mantém 16 acumuladores (1 por token
// do tile) e reduz em n_in por warp-shuffle. Cada elemento de peso é dequantizado
// UMA vez e reusado nos 16 tokens — sem materializar W em f32. Tile de entrada em
// shared memory cobre GEMM_TILE_T x BE floats (BE=256 p/ tipos K/TQ; tipos legados
// BE=32 usam tiles de 32 entradas, 8 sub-blocos por passo — ver laço em sb8).
// Tokens além de T são zero-filled na shared memory.
#define GEMM_TILE_O 8
#define GEMM_TILE_T 16

template<int TID, int BE, int BB>
__global__ void gemm_quant_tiled_kernel(const uint8_t* w, const float* x, float* y,
                                        int n_out, int n_in, int T) {
    // Um bloco por (tile_O, tile_T). blockDim = 256 (8 warps x 32 lanes).
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * GEMM_TILE_O + warp_in_block;
    int t0 = blockIdx.y * GEMM_TILE_T;
    // Tile de entrada: GEMM_TILE_T linhas x BE colunas.
    __shared__ float xs[GEMM_TILE_T][BE];
    float acc[GEMM_TILE_T];
    #pragma unroll
    for (int tt = 0; tt < GEMM_TILE_T; ++tt) acc[tt] = 0.0f;
    int n_sb = n_in / BE;
    const uint8_t* row_w = (o < n_out) ? (w + (size_t)o * (size_t)n_sb * BB) : nullptr;
    for (int sb = 0; sb < n_sb; ++sb) {
        // Carrega o tile de entrada deste sub-bloco cooperativamente (16 x BE).
        for (int idx = threadIdx.x; idx < GEMM_TILE_T * BE; idx += (int)blockDim.x) {
            int lt = idx / BE, le = idx % BE;
            int gt = t0 + lt;
            xs[lt][le] = (gt < T) ? x[(size_t)gt * n_in + sb * BE + le] : 0.0f;
        }
        __syncthreads();
        if (o < n_out) {
            const uint8_t* blk = row_w + (size_t)sb * BB;
            // lane varre os BE elementos do sub-bloco (stride 32); cada peso
            // dequantizado alimenta os 16 acumuladores de token.
            for (int e = lane; e < BE; e += 32) {
                float wv = dequant_elem<TID>(blk, e);
                #pragma unroll
                for (int tt = 0; tt < GEMM_TILE_T; ++tt) acc[tt] = fmaf(wv, xs[tt][e], acc[tt]);
            }
        }
        __syncthreads();
    }
    if (o < n_out) {
        #pragma unroll
        for (int tt = 0; tt < GEMM_TILE_T; ++tt) {
            float v = acc[tt];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0 && (t0 + tt) < T) y[(size_t)(t0 + tt) * n_out + o] = v;
        }
    }
}

API int aoryu_cuda_gemm_quant(const void* w, const float* x, float* y, int n_out, int n_in, int T, int type_id) {
    if (!w || !x || !y || n_out <= 0 || n_in <= 0 || T <= 0) return -1;
    const uint8_t* wp = (const uint8_t*)w;
    dim3 grid((n_out + GEMM_TILE_O - 1) / GEMM_TILE_O, (T + GEMM_TILE_T - 1) / GEMM_TILE_T);
    switch (type_id) {
        case 34: gemm_quant_tiled_kernel<34, 256, 54><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 10: gemm_quant_tiled_kernel<10, 256, 84><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 11: gemm_quant_tiled_kernel<11, 256, 110><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 12: gemm_quant_tiled_kernel<12, 256, 144><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 13: gemm_quant_tiled_kernel<13, 256, 176><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 14: gemm_quant_tiled_kernel<14, 256, 210><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 8:  gemm_quant_tiled_kernel<8, 32, 34><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 2:  gemm_quant_tiled_kernel<2, 32, 18><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 3:  gemm_quant_tiled_kernel<3, 32, 20><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 6:  gemm_quant_tiled_kernel<6, 32, 22><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 7:  gemm_quant_tiled_kernel<7, 32, 24><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

// ---- Prism Hadamard na GPU: FWHT normalizada (Sylvester) em blocos + sinais ----
// x_t = D . (H . x) se signs_after (explicit-post) ou H . (D . x) caso contrário.
// Um bloco por linha (row), block_size threads cooperando via shared memory.
// Permutação GDN do ssm_out (tiled -> grouped) é feita antes, na CPU, via perm buffer.
__global__ void prism_apply_kernel(float* x, const float* signs, int rows, int width,
                                    int block_size, int signs_after) {
    int row = blockIdx.x;
    if (row >= rows) return;
    float* xp = x + (size_t)row * width;
    extern __shared__ float smem[];
    float scale = rsqrtf((float)block_size);
    for (int base = 0; base < width; base += block_size) {
        // Buffer único de block_size floats reutilizado por bloco (nunca smem+base:
        // o shared alocado é apenas block_size floats).
        float* s = smem;
        // carrega o bloco inteiro cooperativamente
        for (int i = threadIdx.x; i < block_size; i += blockDim.x) s[i] = xp[base + i];
        __syncthreads();
        if (!signs_after && signs) {
            for (int i = threadIdx.x; i < block_size; i += blockDim.x) s[i] *= signs[base + i];
            __syncthreads();
        }
        // FWHT iterativa (Sylvester) SEM escala por estágio; a normalização
        // 1/sqrt(block) é aplicada uma única vez no final do bloco (idêntico
        // à referência CPU hadamard_inplace).
        for (int h = 1; h < block_size; h <<= 1) {
            int half = h;
            int span = h << 1;
            for (int i = threadIdx.x; i < block_size; i += blockDim.x) {
                int j = i % span;
                if (j < half) {
                    float a = s[i];
                    float b = s[i + half];
                    s[i] = a + b;
                    s[i + half] = a - b;
                }
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < block_size; i += blockDim.x) s[i] *= scale;
        __syncthreads();
        if (signs_after && signs) {
            for (int i = threadIdx.x; i < block_size; i += blockDim.x) s[i] *= signs[base + i];
            __syncthreads();
        }
        for (int i = threadIdx.x; i < block_size; i += blockDim.x) xp[base + i] = s[i];
        __syncthreads();
    }
}

API int aoryu_cuda_prism_apply(float* x, const float* signs, int rows, int width,
                               int block_size, int signs_after) {
    if (!x || rows <= 0 || width <= 0 || block_size <= 0) return -1;
    if ((width % block_size) != 0) return -3;
    // shared memory: um bloco inteiro (block_size floats) basta por estágio.
    size_t smem = (size_t)block_size * sizeof(float);
    prism_apply_kernel<<<rows, 256, smem>>>(x, signs, rows, width, block_size, signs_after);
    return (int)cudaGetLastError();
}

// ---- GDN fundido (1 token) em dois kernels ----
// 1) gdn_conv_kernel: conv1d causal + SiLU para todos os canais qkv, lendo o
//    histórico ANTES de deslocá-lo (shift por canal numa única thread, sem corrida),
//    e já aplica L2-norm por head em q/k (heads 0..2*h_k). Saída em conv_out[qkv_dim].
// 2) gdn_core_kernel: delta rule + RMSNorm gated por head-v, sobre conv_out já
//    normalizada. Um bloco por head-v. Layout idêntico ao gdn_step_rows da CPU:
//    estado S[h] [d_state x d_state] row-major (S[row][col]),
//    delta[col] = (v[col] - decay * sum_row S[row][col]*k[row]) * beta,
//    S = decay*S + k (outer) delta; out[col] = sum_row S[row][col]*q[row] / sqrt(d_state);
//    saída = RMSNorm(out, ssm_norm) * silu(z).
// Estado e histórico ficam na VRAM entre tokens (buffers persistentes do chamador).
__global__ void gdn_conv_kernel(const float* qkv, const float* conv_w, float* conv_hist,
                                float* conv_out, int qkv_dim, int h_k, int d_state, int taps, float eps) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;
    float* hist = conv_hist + (size_t)ch * (taps - 1);
    const float* cw = conv_w + (size_t)ch * taps;
    float acc = 0.0f;
    for (int t = 0; t < taps - 1; ++t) acc += hist[t] * cw[t];
    acc += qkv[ch] * cw[taps - 1];
    // desloca o histórico (só esta thread toca este canal) e guarda o token atual
    for (int t = 0; t < taps - 2; ++t) hist[t] = hist[t + 1];
    hist[taps - 2] = qkv[ch];
    conv_out[ch] = acc / (1.0f + expf(-acc)); // SiLU
    // L2-norm em q/k: heads q = 0..h_k, heads k = h_k..2*h_k (mesma semântica CPU:
    // normaliza conv_out[head*d_state..] por 1/sqrt(sum(x^2)+eps)).
    // Cada head tem d_state=128 elementos < blockDim; uma thread por head basta,
    // mas fazemos warp-redução quando d_state<=32 e serial quando maior.
    // Implementação simples e correta: thread 0 de cada bloco de head reduz.
    // Para d_state=128 usamos 128 threads cooperando via shared do bloco de conv:
    // aqui cada thread trata no máximo 1 elemento (ch já é o índice global) e a
    // redução por head é feita com __shfl dentro de sub-warps quando aplicável;
    // fallback serial (lane 0 do head) garante correção para qualquer d_state.
    // L2-norm por head e feita em kernel separado (gdn_l2norm_kernel) apos
    // esta conv: normalizar aqui exigiria sincronizar threads/blocks que
    // ainda escrevem conv_out (corrida), entao removido deste kernel.
    (void)h_k;
}

// L2-norm por head em q/k (heads 0..2*h_k): 1 bloco (128 threads) por head,
// reducao em shared. Lancado DEPOIS da conv (stream default serializa).
__global__ void gdn_l2norm_kernel(float* conv_out, int n_heads, int d_state, float eps) {
    int head = blockIdx.x;
    if (head >= n_heads) return;
    __shared__ float ssum2[128];
    float* hp = conv_out + (size_t)head * d_state;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < d_state; e += (int)blockDim.x) { float v = hp[e]; ss += v * v; }
    ssum2[threadIdx.x] = ss;
    __syncthreads();
    for (int off = (int)blockDim.x / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) ssum2[threadIdx.x] += ssum2[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(ssum2[0] + eps);
    for (int e = threadIdx.x; e < d_state; e += (int)blockDim.x) hp[e] *= inv;
}

__global__ void gdn_core_kernel(const float* conv_out, const float* z, const float* alpha,
                                const float* beta, const float* dt_bias, const float* ssm_a,
                                const float* norm_w, float* state, float* out,
                                int h_v, int h_k, int d_state, float eps) {
    int h = blockIdx.x;
    if (h >= h_v) return;
    int kh = (h_k > 0) ? (h % h_k) : h;
    int tid = threadIdx.x;
    int nb = blockDim.x;
    extern __shared__ float smem[];
    float* sq = smem;                 // d_state
    float* sk = sq + d_state;         // d_state
    float* sv = sk + d_state;         // d_state
    float* so = sv + d_state;         // d_state
    float* ssum = so + d_state;       // blockDim (reduções)
    // Copia q/k/v já normalizados (L2 aplicado no kernel de conv) para shared.
    {
        const float* qp = conv_out + (size_t)kh * d_state;
        const float* kp = conv_out + (size_t)(h_k + kh) * d_state;
        const float* vp = conv_out + (size_t)(2 * h_k + h) * d_state;
        for (int e = tid; e < d_state; e += nb) { sq[e] = qp[e]; sk[e] = kp[e]; sv[e] = vp[e]; }
        __syncthreads();
    }
    // --- gate/beta deste head (thread 0 escreve em shared via so[0..1]) ---
    __shared__ float sgate[2];
    if (tid == 0) {
        float v = alpha[h] + dt_bias[h];
        float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
        sgate[0] = expf(sp * ssm_a[h]);                    // decay
        sgate[1] = 1.0f / (1.0f + expf(-beta[h]));         // sigmoid(beta)
    }
    __syncthreads();
    float decay = sgate[0], beta_h = sgate[1];
    float* S = state + (size_t)h * d_state * d_state;
    // --- delta[col] = (v[col] - decay * sum_row S[row][col]*k[row]) * beta ---
    // so[] guarda delta temporariamente.
    for (int col = tid; col < d_state; col += nb) {
        float kv = 0.0f;
        for (int row = 0; row < d_state; ++row) kv += S[row * d_state + col] * sk[row];
        so[col] = (sv[col] - decay * kv) * beta_h;
    }
    __syncthreads();
    // --- S = decay*S + k (outer) delta ---
    for (int idx = tid; idx < d_state * d_state; idx += nb) {
        int row = idx / d_state, col = idx % d_state;
        S[idx] = decay * S[idx] + sk[row] * so[col];
    }
    __syncthreads();
    // --- out[col] = sum_row S[row][col]*q[row] / sqrt(d_state) ---
    float inv_sqrt_d = rsqrtf((float)d_state);
    for (int col = tid; col < d_state; col += nb) {
        float acc = 0.0f;
        for (int row = 0; row < d_state; ++row) acc += S[row * d_state + col] * sq[row];
        so[col] = acc * inv_sqrt_d;
    }
    __syncthreads();
    // --- RMSNorm(out) * norm_w * silu(z) ---
    float ss = 0.0f;
    for (int e = tid; e < d_state; e += nb) ss += so[e] * so[e];
    ssum[tid] = ss; __syncthreads();
    for (int off = nb / 2; off > 0; off >>= 1) { if (tid < off) ssum[tid] += ssum[tid + off]; __syncthreads(); }
    float inv = rsqrtf(ssum[0] / (float)d_state + eps);
    const float* zh = z + h * d_state;
    for (int e = tid; e < d_state; e += nb) {
        float zg = zh[e];
        out[h * d_state + e] = so[e] * inv * norm_w[e] * (zg / (1.0f + expf(-zg)));
    }
}

// API pública GDN em duas etapas (mesmo stream default: ordem garantida).
API int aoryu_cuda_gdn_conv(const float* qkv, const float* conv_w, float* conv_hist,
                            float* conv_out, int qkv_dim, int h_k, int d_state, int taps, float eps) {
    if (!qkv || !conv_w || !conv_hist || !conv_out || qkv_dim <= 0 || d_state <= 0 || taps < 2) return -1;
    int grid = (qkv_dim + 255) / 256;
    gdn_conv_kernel<<<grid, 256>>>(qkv, conv_w, conv_hist, conv_out, qkv_dim, h_k, d_state, taps, eps);
    int st = (int)cudaGetLastError();
    if (st != 0) return st;
    if (h_k > 0) gdn_l2norm_kernel<<<2 * h_k, 128>>>(conv_out, 2 * h_k, d_state, eps);
    return (int)cudaGetLastError();
}

API int aoryu_cuda_gdn_core(const float* conv_out, const float* z, const float* alpha,
                            const float* beta, const float* dt_bias, const float* ssm_a,
                            const float* norm_w, float* state, float* out,
                            int h_v, int h_k, int d_state, float eps) {
    if (!conv_out || !z || !alpha || !beta || !state || !out || h_v <= 0 || d_state <= 0) return -1;
    size_t smem = (size_t)(4 * d_state + 256) * sizeof(float);
    gdn_core_kernel<<<h_v, 128, smem>>>(conv_out, z, alpha, beta, dt_bias, ssm_a, norm_w,
                                        state, out, h_v, h_k, d_state, eps);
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

// ================= FlashAttention (online softmax, sem materializar scores) =================
// Decode: 1 query x n_pos. Um bloco por head-q, 128 threads. Varre K/V em tiles de
// 64 posições mantendo (m, l, acc[v_head_dim]) em registradores/shared — memória O(head_dim),
// independente de n_pos (suporta contexto de 262k sem estourar shared memory).
// Prefill: T queries causais x (start_pos+T) keys. Um bloco por (head-q, query);
// tile de KV limitado à posição causal da query. Mesmo online softmax por query.
#define FA_TILE_KV 64
__device__ __forceinline__ float fa_softcap(float sc, float softcap) {
    if (softcap > 0.0f) { float z = sc / softcap; sc = softcap * tanhf(z); }
    return sc;
}
__device__ __forceinline__ float fa_block_max(const float* v, int n) {
    // n<=128, uma thread por valor; redução em shared feita pelo chamador quando preciso.
    return v[threadIdx.x < n ? threadIdx.x : 0];
}

__global__ void fa_decode_kernel(const float* q, const float* k, const float* v, float* out,
    int n_head, int n_kv_head, int q_head_dim, int v_head_dim, int kv_dim, int n_pos, float scale, float softcap) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int tid = threadIdx.x;
    int nb = blockDim.x;
    int kvh = h / max(1, n_head / max(1, n_kv_head));
    int d = q_head_dim; // dispatch garante q_head_dim==k_head_dim (fallback CPU caso contrário)
    extern __shared__ float smem[];
    float* s_scores = smem;                    // FA_TILE_KV
    float* s_acc = smem + FA_TILE_KV;          // v_head_dim (<=256 no uso atual; alocado pelo host)
    float* s_red = s_acc + 256;                // 128 reduções
    const float* qh = q + h * q_head_dim;
    float m = -1e30f;
    float l = 0.0f;
    for (int e = tid; e < v_head_dim; e += nb) s_acc[e] = 0.0f;
    __syncthreads();
    for (int t0 = 0; t0 < n_pos; t0 += FA_TILE_KV) {
        int t1 = min(n_pos, t0 + FA_TILE_KV);
        int cnt = t1 - t0;
        // scores do tile: uma thread por posição (cnt<=64<128)
        if (tid < cnt) {
            const float* kh = k + (t0 + tid) * kv_dim + kvh * d;
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += qh[i] * kh[i];
            s_scores[tid] = fa_softcap(dot * scale, softcap);
        }
        __syncthreads();
        // max do tile (redução)
        float tile_max = -1e30f;
        if (tid < cnt) tile_max = s_scores[tid];
        s_red[tid] = tile_max; __syncthreads();
        for (int off = nb / 2; off > 0; off >>= 1) { if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]); __syncthreads(); }
        tile_max = s_red[0]; __syncthreads(); // barreira antes de reusar s_red p/ a soma
        float m_new = fmaxf(m, tile_max);
        float alpha = (m == -1e30f) ? 0.0f : expf(m - m_new); // 1o tile: acc/l ainda zerados
        // l e acc reescalados
        l *= alpha;
        for (int e = tid; e < v_head_dim; e += nb) s_acc[e] *= alpha;
        // exp(scores - m_new) e soma do tile
        float tile_sum = 0.0f;
        if (tid < cnt) { float e2 = expf(s_scores[tid] - m_new); s_scores[tid] = e2; tile_sum = e2; }
        s_red[tid] = tile_sum; __syncthreads();
        for (int off = nb / 2; off > 0; off >>= 1) { if (tid < off) s_red[tid] += s_red[tid + off]; __syncthreads(); }
        l += s_red[0];
        m = m_new;
        __syncthreads();
        // acc += sum_t p_t * V[t]
        for (int e = tid; e < v_head_dim; e += nb) {
            float a = 0.0f;
            const float* vv = v + kvh * v_head_dim + e;
            for (int t = 0; t < cnt; ++t) a += s_scores[t] * vv[(t0 + t) * kv_dim];
            s_acc[e] += a;
        }
        __syncthreads();
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + h * v_head_dim;
    for (int e = tid; e < v_head_dim; e += nb) oh[e] = s_acc[e] * inv_l;
}

API int aoryu_cuda_fa_decode(const float* q, const float* k, const float* v, float* out,
    int n_head, int n_kv_head, int q_head_dim, int v_head_dim, int kv_dim, int n_pos, float scale, float softcap) {
    if (!q||!k||!v||!out||n_head<=0||n_pos<=0||q_head_dim<=0||v_head_dim<=0||v_head_dim>256) return -1;
    size_t smem = (size_t)(FA_TILE_KV + 256 + 128) * sizeof(float);
    fa_decode_kernel<<<n_head, 128, smem>>>(q,k,v,out,n_head,n_kv_head,q_head_dim,v_head_dim,kv_dim,n_pos,scale,softcap);
    return (int)cudaGetLastError();
}

// Prefill causal: Q[T*n_head*q_head_dim], K/V[(start_pos+T)*kv_dim], Out[T*n_head*v_head_dim].
// Grid: (n_head*T) blocos, 128 threads. Cada bloco = 1 query (t global = start_pos + tq).
__global__ void fa_prefill_kernel(const float* q, const float* k, const float* v, float* out,
    int n_head, int n_kv_head, int q_head_dim, int v_head_dim, int kv_dim, int T, int start_pos, float scale, float softcap) {
    int blk = blockIdx.x;
    int tq = blk % max(1, T);
    int h = blk / max(1, T);
    if (h >= n_head || tq >= T) return;
    int tid = threadIdx.x;
    int nb = blockDim.x;
    int kvh = h / max(1, n_head / max(1, n_kv_head));
    int d = q_head_dim;
    int pos = start_pos + tq;          // última chave visível (causal)
    int n_pos = pos + 1;
    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_acc = smem + FA_TILE_KV;
    float* s_red = s_acc + 256;
    const float* qh = q + ((size_t)tq * n_head + h) * q_head_dim;
    float m = -1e30f;
    float l = 0.0f;
    for (int e = tid; e < v_head_dim; e += nb) s_acc[e] = 0.0f;
    __syncthreads();
    for (int t0 = 0; t0 < n_pos; t0 += FA_TILE_KV) {
        int t1 = min(n_pos, t0 + FA_TILE_KV);
        int cnt = t1 - t0;
        if (tid < cnt) {
            const float* kh = k + (t0 + tid) * kv_dim + kvh * d;
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += qh[i] * kh[i];
            s_scores[tid] = fa_softcap(dot * scale, softcap);
        }
        __syncthreads();
        float tile_max = -1e30f;
        if (tid < cnt) tile_max = s_scores[tid];
        s_red[tid] = tile_max; __syncthreads();
        for (int off = nb / 2; off > 0; off >>= 1) { if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]); __syncthreads(); }
        tile_max = s_red[0]; __syncthreads(); // barreira antes de reusar s_red p/ a soma
        float m_new = fmaxf(m, tile_max);
        float alpha = (m == -1e30f) ? 0.0f : expf(m - m_new);
        l *= alpha;
        for (int e = tid; e < v_head_dim; e += nb) s_acc[e] *= alpha;
        float tile_sum = 0.0f;
        if (tid < cnt) { float e2 = expf(s_scores[tid] - m_new); s_scores[tid] = e2; tile_sum = e2; }
        s_red[tid] = tile_sum; __syncthreads();
        for (int off = nb / 2; off > 0; off >>= 1) { if (tid < off) s_red[tid] += s_red[tid + off]; __syncthreads(); }
        l += s_red[0];
        m = m_new;
        __syncthreads();
        for (int e = tid; e < v_head_dim; e += nb) {
            float a = 0.0f;
            const float* vv = v + kvh * v_head_dim + e;
            for (int t = 0; t < cnt; ++t) a += s_scores[t] * vv[(t0 + t) * kv_dim];
            s_acc[e] += a;
        }
        __syncthreads();
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + ((size_t)tq * n_head + h) * v_head_dim;
    for (int e = tid; e < v_head_dim; e += nb) oh[e] = s_acc[e] * inv_l;
}

API int aoryu_cuda_fa_prefill(const float* q, const float* k, const float* v, float* out,
    int n_head, int n_kv_head, int q_head_dim, int v_head_dim, int kv_dim, int T, int start_pos, float scale, float softcap) {
    if (!q||!k||!v||!out||n_head<=0||T<=0||q_head_dim<=0||v_head_dim<=0||v_head_dim>256) return -1;
    size_t smem = (size_t)(FA_TILE_KV + 256 + 128) * sizeof(float);
    int grid = n_head * T;
    fa_prefill_kernel<<<grid, 128, smem>>>(q,k,v,out,n_head,n_kv_head,q_head_dim,v_head_dim,kv_dim,T,start_pos,scale,softcap);
    return (int)cudaGetLastError();
}

// ================= MMVQ: GEMV multi-token (T=2..8) =================
// Mesmo warp-por-linha do GEMV, mas cada lane mantém T acumuladores e cada peso
// dequantizado é reusado nos T tokens (X em shared memory: T x 256 por sub-bloco).
// Ideal p/ speculative/verify e batches pequenos onde o GEMM por tiles (T=16) desperdiça.
#define MMVQ_MAX_T 8
template<int TID, int BE, int BB>
__global__ void mmvq_quant_kernel(const uint8_t* w, const float* x, float* y,
                                  int n_out, int n_in, int T) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool active = warp < n_out; // warps inativos participam dos __syncthreads (sem eles: deadlock)
    __shared__ float xs[MMVQ_MAX_T][256];
    float acc[MMVQ_MAX_T];
    #pragma unroll
    for (int t = 0; t < MMVQ_MAX_T; ++t) acc[t] = 0.0f;
    int n_sb = n_in / BE;
    const uint8_t* row_w = w + (size_t)warp * (size_t)n_sb * BB;
    for (int sb = 0; sb < n_sb; ++sb) {
        // Carrega T x BE (BE<=256; p/ BE=32 carrega 32 e o laço de elementos cobre 32)
        for (int idx = threadIdx.x; idx < MMVQ_MAX_T * BE; idx += (int)blockDim.x) {
            int lt = idx / BE, le = idx % BE;
            xs[lt][le] = (lt < T) ? x[(size_t)lt * n_in + sb * BE + le] : 0.0f;
        }
        __syncthreads();
        const uint8_t* blk = row_w + (size_t)sb * BB;
        for (int e = lane; e < BE; e += 32) {
            float wv = active ? dequant_elem<TID>(blk, e) : 0.0f;
            #pragma unroll
            for (int t = 0; t < MMVQ_MAX_T; ++t) if (t < T) acc[t] = fmaf(wv, xs[t][e], acc[t]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < MMVQ_MAX_T; ++t) {
        if (t >= T) break;
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (active && lane == 0) y[(size_t)t * n_out + warp] = v;
    }
}

API int aoryu_cuda_mmvq_quant(const void* w, const float* x, float* y, int n_out, int n_in, int T, int type_id) {
    if (!w || !x || !y || n_out <= 0 || n_in <= 0 || T <= 0 || T > MMVQ_MAX_T) return -1;
    const int grid = (n_out + 7) / 8;
    const uint8_t* wp = (const uint8_t*)w;
    switch (type_id) {
        case 34: mmvq_quant_kernel<34, 256, 54><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 10: mmvq_quant_kernel<10, 256, 84><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 11: mmvq_quant_kernel<11, 256, 110><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 12: mmvq_quant_kernel<12, 256, 144><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 13: mmvq_quant_kernel<13, 256, 176><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 14: mmvq_quant_kernel<14, 256, 210><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 8:  mmvq_quant_kernel<8, 32, 34><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 2:  mmvq_quant_kernel<2, 32, 18><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 3:  mmvq_quant_kernel<3, 32, 20><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 6:  mmvq_quant_kernel<6, 32, 22><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        case 7:  mmvq_quant_kernel<7, 32, 24><<<grid, 256>>>(wp, x, y, n_out, n_in, T); break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}
