#pragma once

#include "common.cuh"

// shared by the trellis-coded experts and the ops of Neutrino-2

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
static __device__ __forceinline__ int tb_dp4a(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
#else
static __device__ __forceinline__ int tb_dp4a(int a, int b, int c) {
    for (int i = 0; i < 32; i += 8) {
        c += (int) (int8_t) (a >> i) * (int) (int8_t) (b >> i);
    }
    return c;
}
#endif

// rotate a vector, y = (Q x H) (sign * x), and quantize it to int8. One block per vector, the output is HEAD words with
// a scale per TILE values, then the values
template <int N, int NQ, int TILE, int HEAD>
static __global__ void tb_rotate(const float * b, const int64_t b_used, const int64_t b_token, const int n_b,
        const float * sign, const float * q, const float norm, uint32_t * out, const int y_stride) {
    constexpr int NH = N/NQ; // a power of 2
    __shared__ float    x[N];
    __shared__ uint32_t peak[HEAD];

    const int id    = threadIdx.x;
    const int vec   = blockIdx.x;
    const int token = vec / n_b;
    const float * in = b + token*b_token + (vec - token*n_b)*b_used;

    for (int i = id; i < N; i += blockDim.x) {
        x[i] = in[i]*sign[i];
    }
    if (id < HEAD) {
        peak[id] = 0;
    }
    __syncthreads();

    for (int len = 1; len < NH; len *= 2) {
        for (int i = id; i < N/2; i += blockDim.x) {
            const int   j = ((i & ~(len - 1)) << 1) | (i & (len - 1));
            const float u = x[j];
            const float v = x[j + len];
            x[j]       = u + v;
            x[j + len] = u - v;
        }
        __syncthreads();
    }

    for (int h = id; h < NH; h += blockDim.x) {
        float col[NQ];
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            col[k] = x[k*NH + h]*norm;
        }
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < NQ; ++k) {
                s += q[i*NQ + k]*col[k];
            }
            x[i*NH + h] = s;
            atomicMax(&peak[(i*NH + h)/TILE], __float_as_uint(fabsf(s)));
        }
    }
    __syncthreads();

    uint32_t * y = out + (int64_t) vec*y_stride;
    if (id < N/TILE) {
        y[id] = __float_as_uint(__uint_as_float(peak[id])/127.0f);
    }
    for (int i = id; i < N/4; i += blockDim.x) {
        const float m   = __uint_as_float(peak[4*i/TILE]);
        const float inv = m > 0.0f ? 127.0f/m : 0.0f;
        uint32_t word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            word |= (uint32_t) (__float2int_rn(x[4*i + k]*inv) & 0xFF) << (8*k);
        }
        y[HEAD + i] = word;
    }
}
