// Kernels CUDA do motor nativo AORYU (aoryu-engine).
// Um bloco por linha da matriz; 128 threads reduzem o produto escalar.
// Tipos: 0 = F32, 12 = Q4_K (bloco 256, 144 bytes), 14 = Q6_K (bloco 256, 210 bytes).
#include <cuda_fp16.h>

__device__ __forceinline__ void scale_min_k4(int j, const unsigned char* q, float* d, float* m) {
    if (j < 4) {
        *d = (float)(q[j] & 63);
        *m = (float)(q[j + 4] & 63);
    } else {
        *d = (float)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

extern "C" __global__ void matvec(
    const unsigned char* __restrict__ W,
    int ty,
    int rows,
    int cols,
    const float* __restrict__ x,
    float* __restrict__ y
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[128];
    float acc = 0.0f;

    if (ty == 0) {
        const float* w = (const float*)W + (size_t)row * (size_t)cols;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += w[i] * x[i];
    } else if (ty == 12) {
        int nblocks = cols / 256;
        const unsigned char* base = W + (size_t)row * (size_t)nblocks * 144;
        for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
            const unsigned char* blk = base + (size_t)b * 144;
            float d = __half2float(*(const __half*)blk);
            float dmin = __half2float(*((const __half*)(blk + 2)));
            const unsigned char* sc = blk + 4;
            const unsigned char* qs = blk + 16;
            const float* xb = x + b * 256;
            int q = 0, is = 0, o = 0;
            for (int chunk = 0; chunk < 4; ++chunk) {
                float s1, m1, s2, m2;
                scale_min_k4(is, sc, &s1, &m1);
                scale_min_k4(is + 1, sc, &s2, &m2);
                float d1 = d * s1, min1 = dmin * m1, d2 = d * s2, min2 = dmin * m2;
                for (int l = 0; l < 32; ++l) {
                    unsigned char byte = qs[q + l];
                    acc += (d1 * (float)(byte & 0x0F) - min1) * xb[o + l];
                    acc += (d2 * (float)(byte >> 4) - min2) * xb[o + 32 + l];
                }
                q += 32; is += 2; o += 64;
            }
        }
    } else if (ty == 14) {
        int nblocks = cols / 256;
        const unsigned char* base = W + (size_t)row * (size_t)nblocks * 210;
        for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
            const unsigned char* blk = base + (size_t)b * 210;
            const unsigned char* ql = blk;
            const unsigned char* qh = blk + 128;
            const signed char* sc = (const signed char*)(blk + 192);
            float d = __half2float(*((const __half*)(blk + 208)));
            const float* xb = x + b * 256;
            for (int half = 0; half < 2; ++half) {
                int ql_off = half * 64, qh_off = half * 32, sc_off = half * 8, yy = half * 128;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    float q1 = (float)(((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 0x03) << 4)) - 32);
                    float q2 = (float)(((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 0x03) << 4)) - 32);
                    float q3 = (float)(((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 0x03) << 4)) - 32);
                    float q4 = (float)(((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 0x03) << 4)) - 32);
                    acc += d * (float)sc[sc_off + is] * q1 * xb[yy + l];
                    acc += d * (float)sc[sc_off + is + 2] * q2 * xb[yy + l + 32];
                    acc += d * (float)sc[sc_off + is + 4] * q3 * xb[yy + l + 64];
                    acc += d * (float)sc[sc_off + is + 6] * q4 * xb[yy + l + 96];
                }
            }
        }
    }

    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[row] = smem[0];
}
