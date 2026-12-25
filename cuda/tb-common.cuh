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

struct tb_rotate_args {
    const float * b;
    const float * sign;
    const float * q;
    uint32_t    * out;
};

#define TB_ROTATE_MAX 4 // rotations of one launch

struct tb_rotate_batch {
    tb_rotate_args a[TB_ROTATE_MAX];
    int64_t b_used, b_token; // floats
    int     n_b, y_stride;
    float   norm;
};

// rotate a vector, y = (Q x H) (sign * x), and quantize it to int8. One block per vector and rotation, the output is
// HEAD words with a scale per TILE values, then the values
template <int N, int NQ, int TILE, int HEAD>
static __global__ void tb_rotate(const tb_rotate_batch p) {
    constexpr int NH = N/NQ; // a power of 2
    static_assert(TILE % 32 == 0 && NH % 32 == 0, "the values of a warp share their tile");
    __shared__ float    x[N];
    __shared__ uint32_t peak[HEAD];

    const tb_rotate_args & a = p.a[blockIdx.y];
    const int id    = threadIdx.x;
    const int vec   = blockIdx.x;
    const int token = vec / p.n_b;
    const float * in = a.b + token*p.b_token + (vec - token*p.n_b)*p.b_used;

    for (int i = id; i < N; i += blockDim.x) {
        x[i] = __ldg(in + i)*__ldg(a.sign + i);
    }
    if (id < HEAD) {
        peak[id] = 0;
    }
    __syncthreads();

    int len = 1;
    for (; 4*len <= NH; len *= 4) {
        for (int i = id; i < N/4; i += blockDim.x) {
            const int   j  = ((i & ~(len - 1)) << 2) | (i & (len - 1));
            const float x0 = x[j];
            const float x1 = x[j + len];
            const float x2 = x[j + 2*len];
            const float x3 = x[j + 3*len];
            const float u0 = x0 + x1;
            const float u1 = x0 - x1;
            const float u2 = x2 + x3;
            const float u3 = x2 - x3;
            x[j]         = u0 + u2;
            x[j + len]   = u1 + u3;
            x[j + 2*len] = u0 - u2;
            x[j + 3*len] = u1 - u3;
        }
        __syncthreads();
    }
    if (len < NH) {
        for (int i = id; i < N/2; i += blockDim.x) {
            const int   j = ((i & ~(len - 1)) << 1) | (i & (len - 1));
            const float u = x[j];
            const float v = x[j + len];
            x[j]       = u + v;
            x[j + len] = u - v;
        }
        __syncthreads();
    }

    float mat[NQ*NQ];
#pragma unroll
    for (int i = 0; i < NQ*NQ; ++i) {
        mat[i] = __ldg(a.q + i);
    }
    for (int h = id; h < NH; h += blockDim.x) {
        float col[NQ];
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            col[k] = x[k*NH + h]*p.norm;
        }
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < NQ; ++k) {
                s += mat[i*NQ + k]*col[k];
            }
            x[i*NH + h] = s;
            uint32_t m = __float_as_uint(fabsf(s));
#pragma unroll
            for (int off = 16; off > 0; off /= 2) {
                m = max(m, __shfl_down_sync(0xffffffff, m, off));
            }
            if (id%32 == 0) {
                atomicMax(&peak[(i*NH + h)/TILE], m);
            }
        }
    }
    __syncthreads();

    uint32_t * y = a.out + (int64_t) vec*p.y_stride;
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
