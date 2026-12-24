// CUDA versions of the ggml_inkling2_* internal ops. ggml-cpu/ops.cpp has the reference.
#include "inkling2-nf.cuh"
#include "tb-common.cuh"

#define I2_BLOCK 256

// sum of a value of every thread of a block of I2_BLOCK
static __device__ __forceinline__ float i2_block_sum(float v, float * s) {
    const int id = threadIdx.x;
    __syncthreads();
    s[id] = v;
    for (int step = I2_BLOCK/2; step > 0; step /= 2) {
        __syncthreads();
        if (id < step) {
            s[id] += s[id + step];
        }
    }
    __syncthreads();
    const float r = s[0];
    __syncthreads();
    return r;
}

// sum over the lanes of a warp
static __device__ __forceinline__ float i2_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off /= 2) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

static float i2_param(const ggml_tensor * op, int i) {
    return ggml_get_op_params_f32(op, GGML_INTERNAL_OP_PARAMS + i);
}

#define I2_LAUNCH(kernel, gx, gy, block, ...)                                                              \
    do {                                                                                                   \
        const ggml_cuda_kernel_launch_params params(dim3(gx, gy, 1), dim3(block, 1, 1), 0, ctx.stream());  \
        ggml_cuda_kernel_launch(kernel, params, __VA_ARGS__);                                              \
    } while (0)

// ---------------------------------------------------------------- attention over the depth

struct mix_args {
    const float * state[8];
    const float * query;
    const float * weight; // or nullptr
    float       * dst;
    int           n, n_t, n_k;
    float         eps, eps_out, scale;
};

#define MIX_WARPS 18
#define MIX_BLOCK (32*MIX_WARPS)

// a block takes a token and a query, a thread 4 adjacent values at a time
static __global__ void i2_mix(const mix_args p) {
    __shared__ float part[16][MIX_WARPS];
    __shared__ float shared_w[8];
    const int id   = threadIdx.x;
    const int lane = id%32;
    const int warp = id/32;
    const int t    = blockIdx.x;
    const int q    = blockIdx.y;

    float acc[16]; // square and dot with the query of each state
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        acc[k] = 0.0f;
    }
    for (int i = 4*id; i < p.n; i += 4*MIX_BLOCK) {
        const float4 qv = __ldg((const float4 *) (p.query + q*p.n + i));
        for (int k = 0; k < p.n_k; ++k) {
            const float4 v = __ldg((const float4 *) (p.state[k] + (int64_t) t*p.n + i));
            acc[2*k]     += v.x*v.x  + v.y*v.y  + v.z*v.z  + v.w*v.w;
            acc[2*k + 1] += v.x*qv.x + v.y*qv.y + v.z*qv.z + v.w*qv.w;
        }
    }
    for (int k = 0; k < 2*p.n_k; ++k) {
        const float v = i2_warp_sum(acc[k]);
        if (lane == 0) {
            part[k][warp] = v;
        }
    }
    __syncthreads();

    float w[8]; // weight of each state, including its norm
    if (warp == 0) {
        float inv[8];
        float peak = -INFINITY;
        for (int k = 0; k < p.n_k; ++k) {
            const float sq  = i2_warp_sum(lane < MIX_WARPS ? part[2*k][lane]     : 0.0f);
            const float dot = i2_warp_sum(lane < MIX_WARPS ? part[2*k + 1][lane] : 0.0f);
            inv[k] = rsqrtf(__shfl_sync(0xffffffff, sq, 0)/p.n + p.eps);
            w[k]   = __shfl_sync(0xffffffff, dot, 0)*inv[k]*p.scale;
            peak   = fmaxf(peak, w[k]);
        }
        float total = 0.0f;
        for (int k = 0; k < p.n_k; ++k) {
            w[k]   = expf(w[k] - peak);
            total += w[k];
        }
        if (lane == 0) {
            for (int k = 0; k < p.n_k; ++k) {
                shared_w[k] = w[k]*inv[k]/total;
            }
        }
    }
    __syncthreads();
    for (int k = 0; k < p.n_k; ++k) {
        w[k] = shared_w[k];
    }

    float * out = p.dst + ((int64_t) q*p.n_t + t)*p.n;
    float sq = 0.0f;
    for (int i = 4*id; i < p.n; i += 4*MIX_BLOCK) {
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < p.n_k; ++k) {
            const float4 v = __ldg((const float4 *) (p.state[k] + (int64_t) t*p.n + i));
            r.x += v.x*w[k];
            r.y += v.y*w[k];
            r.z += v.z*w[k];
            r.w += v.w*w[k];
        }
        *(float4 *) (out + i) = r;
        sq += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
    }
    if (p.weight) {
        const float v = i2_warp_sum(sq);
        if (lane == 0) {
            part[0][warp] = v;
        }
        __syncthreads();
        float tot = i2_warp_sum(lane < MIX_WARPS ? part[0][lane] : 0.0f);
        tot = __shfl_sync(0xffffffff, tot, 0);
        const float r = rsqrtf(tot/p.n + p.eps_out);
        for (int i = 4*id; i < p.n; i += 4*MIX_BLOCK) {
            float4 x = *(const float4 *) (out + i);
            const float4 g = __ldg((const float4 *) (p.weight + i));
            x.x *= r*g.x;
            x.y *= r*g.y;
            x.z *= r*g.z;
            x.w *= r*g.w;
            *(float4 *) (out + i) = x;
        }
    }
}

static void i2_op_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    mix_args p = {};
    while (1 + p.n_k < GGML_MAX_SRC && dst->src[1 + p.n_k]) {
        ++p.n_k;
    }
    p.eps     = i2_param(dst, 0);
    p.eps_out = i2_param(dst, 1);
    if (p.eps_out > 0.0f) {
        p.weight = (const float *) dst->src[p.n_k--]->data;
    }
    GGML_ASSERT(p.n_k <= 8);
    for (int k = 0; k < p.n_k; ++k) {
        p.state[k] = (const float *) dst->src[1 + k]->data;
    }
    p.query = (const float *) dst->src[0]->data;
    p.dst   = (float *) dst->data;
    p.n     = dst->ne[0];
    p.n_t   = dst->ne[1];
    p.scale = 1.0f/sqrtf((float) p.n);
    I2_LAUNCH(i2_mix, p.n_t, (int) dst->src[0]->ne[1], MIX_BLOCK, p);
}

// ---------------------------------------------------------------- activation of the experts

static __global__ void i2_situ(const float * g, const float * w, float * dst, const int n, const int64_t rows,
        const float beta, const float lb) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float a = g[r*2*n + i];
        const float u = g[r*2*n + n + i];
        dst[r*n + i] = beta*tanhf(a/beta)/(1.0f + expf(-a))*lb*tanhf(u/lb)*w[r];
    }
}

static void i2_op_situ(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nrows(dst);
    I2_LAUNCH(i2_situ, (n + 255)/256, (int) std::min<int64_t>(rows, 65535), 256,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (float *) dst->data, n, rows,
            i2_param(dst, 0), i2_param(dst, 1));
}

// ---------------------------------------------------------------- causal convolution

static __global__ void i2_conv(const float * x, const float * past, const float * weight, const float * res, float * dst,
        const int n, const int n_t, const int n_past, const float scale) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= n) {
        return;
    }
    float sum = x[(int64_t) t*n + c];
    for (int j = 0; j <= n_past; ++j) {
        sum += weight[c*(n_past + 1) + j]*(t + j < n_past ? past[c*n_past + t + j] : x[(int64_t) (t + j - n_past)*n + c]);
    }
    dst[(int64_t) t*n + c] = scale*sum + (res ? res[(int64_t) t*n + c] : 0.0f);
}

static void i2_op_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n = dst->ne[0];
    I2_LAUNCH(i2_conv, (n + 255)/256, (int) dst->ne[1], 256,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
            dst->src[3] ? (const float *) dst->src[3]->data : nullptr, (float *) dst->data,
            n, (int) dst->ne[1], (int) dst->src[2]->ne[0] - 1, i2_param(dst, 0));
}

// ---------------------------------------------------------------- gate between loop passes

static __global__ void i2_gate(const float * x, const float * m, const float * g, const float * f, float * dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = (1.0f - tanhf(f[i]))*x[i] + tanhf(g[i])*m[i];
}

static void i2_op_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(dst);
    I2_LAUNCH(i2_gate, (int) ((n + 255)/256), 1, 256, (const float *) dst->src[0]->data, (const float *) dst->src[1]->data,
            (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, (float *) dst->data, n);
}

// ---------------------------------------------------------------- relative position bias

static __global__ void i2_bias(const float * table, const float * r, const float * sink, float * dst,
        const int n_rel, const int n, const int64_t rows) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (n_rel == 16 && i < n - 1) {
        float4 t[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            t[j] = __ldg((const float4 *) table + i*4 + j);
        }
        for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
            float v = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 x = __ldg((const float4 *) r + row*4 + j);
                v += t[j].x*x.x + t[j].y*x.y + t[j].z*x.z + t[j].w*x.w;
            }
            dst[row*n + i] = v - __ldg(sink + row);
        }
        return;
    }
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        float v = 0.0f;
        if (i < n - 1) {
            for (int j = 0; j < n_rel; ++j) {
                v += __ldg(table + i*n_rel + j)*__ldg(r + row*n_rel + j);
            }
        }
        dst[row*n + i] = v - __ldg(sink + row);
    }
}

static void i2_op_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nrows(dst);
    I2_LAUNCH(i2_bias, (n + 127)/128, (int) std::min<int64_t>(rows, 65535), 128,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
            (float *) dst->data, (int) dst->src[0]->ne[0], n, rows);
}

// ---------------------------------------------------------------- clip the norm of rows

// a warp takes a row
static __global__ void i2_clip(const float * x, const float * scale, const float * tau, float * dst,
        const int n, const int n_head, const int64_t rows, const float limit) {
    const int     lane = threadIdx.x%32;
    const int64_t r    = (int64_t) blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (r >= rows) {
        return;
    }
    float sq = 0.0f;
    for (int i = lane; i < n; i += 32) {
        const float v = x[r*n + i]*(scale ? scale[(r%n_head)*n + i] : 1.0f);
        sq += v*v;
    }
#pragma unroll
    for (int off = 16; off > 0; off /= 2) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
    }
    sq = __shfl_sync(0xffffffff, sq, 0);
    const float f = limit/fmaxf(sqrtf(sq), limit)*(tau ? tau[r/n_head] : 1.0f);
    for (int i = lane; i < n; i += 32) {
        dst[r*n + i] = x[r*n + i]*(scale ? scale[(r%n_head)*n + i] : 1.0f)*f;
    }
}

static void i2_op_clip(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int     flags = (int) i2_param(dst, 1);
    const int64_t rows  = ggml_nrows(dst);
    I2_LAUNCH(i2_clip, (int) ((rows + 7)/8), 1, 256, (const float *) dst->src[0]->data,
            flags & 1 ? (const float *) dst->src[1]->data : nullptr,
            flags & 2 ? (const float *) dst->src[flags & 1 ? 2 : 1]->data : nullptr,
            (float *) dst->data, (int) dst->ne[0], (int) dst->ne[1], rows, i2_param(dst, 0));
}

// ---------------------------------------------------------------- loop controller with Q8_0 matrices

struct i2_q8 { // a block of Q8_0
    uint16_t d;
    int8_t   qs[32];
};

static __device__ __forceinline__ float i2_half(const uint16_t * h) {
    return __half2float(*(const __half *) h);
}

static __device__ __forceinline__ int2 i2_pair(const i2_q8 * b, int k) {
    const int v = __ldg((const int16_t *) (b->qs + k));
    return make_int2((int8_t) v, (int8_t) (v >> 8));
}

static __device__ __forceinline__ float i2_scale(const i2_q8 * b) {
    return __half2float(__short_as_half((short) __ldg((const uint16_t *) &b->d)));
}

// a block takes a row of W and a token: dot(W[0:n], rms_norm(x)) + dot(W[n:2n], rms_norm(message))
static __global__ void i2_ctrl_down(const float * x, const float * msg, const char * w, const int64_t w_stride,
        float * dst, const int n, const int rank, const float eps) {
    __shared__ float s[4][I2_BLOCK/32];
    const int id   = threadIdx.x;
    const int lane = id%32;
    const int warp = id/32;
    const int r    = blockIdx.x;
    const int t    = blockIdx.y;

    const i2_q8 * row = (const i2_q8 *) (w + r*w_stride);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; // of x: square and dot, then of the message
    for (int j = 0; j < 2; ++j) {
        const float * v = (j ? msg : x) + (int64_t) t*n;
        for (int i = 2*id; i < n; i += 2*I2_BLOCK) {
            const int     c = j*n + i;
            const i2_q8 * b = row + c/32;
            const float2  a = __ldg((const float2 *) (v + i));
            const int2    q = i2_pair(b, c%32);
            acc[2*j]     += a.x*a.x + a.y*a.y;
            acc[2*j + 1] += (a.x*q.x + a.y*q.y)*i2_scale(b);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v = i2_warp_sum(acc[k]);
        if (lane == 0) {
            s[k][warp] = v;
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
    float tot[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        tot[k] = i2_warp_sum(lane < I2_BLOCK/32 ? s[k][lane] : 0.0f);
    }
    if (lane == 0) {
        dst[(int64_t) t*rank + r] = tot[1]*rsqrtf(tot[0]/n + eps) + tot[3]*rsqrtf(tot[2]/n + eps);
    }
}

static void i2_op_ctrl_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[2];
    I2_LAUNCH(i2_ctrl_down, (int) dst->ne[0], (int) dst->ne[1], I2_BLOCK,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const char *) w->data, (int64_t) w->nb[1],
            (float *) dst->data, (int) dst->src[0]->ne[0], (int) dst->ne[0], i2_param(dst, 0));
}

// a thread takes a value of a token
static __global__ void i2_ctrl_gate(const float * x, const float * msg, const float * a, const char * gain, const char * forget,
        const int64_t gain_stride, const int64_t forget_stride, float * dst, const int n, const int rank) {
    __shared__ float as[I2_BLOCK]; // the gate of this token
    const int id = threadIdx.x;
    const int i  = blockIdx.x*I2_BLOCK + id;
    const int t  = blockIdx.y;

    for (int k = id; k < rank; k += I2_BLOCK) {
        as[k] = a[(int64_t) t*rank + k];
    }
    __syncthreads();
    if (i >= n) {
        return;
    }

    const i2_q8 * g = (const i2_q8 *) (gain   + i*gain_stride);
    const i2_q8 * f = (const i2_q8 *) (forget + i*forget_stride);
    float sg = 0.0f;
    float sf = 0.0f;
    for (int b = 0; b < rank/32; ++b) {
        float dg = 0.0f;
        float df = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; k += 2) {
            const int2  qg = i2_pair(g + b, k);
            const int2  qf = i2_pair(f + b, k);
            const float a0 = as[b*32 + k];
            const float a1 = as[b*32 + k + 1];
            dg += qg.x*a0 + qg.y*a1;
            df += qf.x*a0 + qf.y*a1;
        }
        sg += dg*i2_scale(g + b);
        sf += df*i2_scale(f + b);
    }
    dst[(int64_t) t*n + i] = (1.0f - tanhf(sf))*x[(int64_t) t*n + i] + tanhf(sg)*msg[(int64_t) t*n + i];
}

// dst = weight*rms_norm(dst), a block takes a token
static __global__ void i2_norm(float * dst, const float * weight, const int n, const float eps) {
    __shared__ float s[I2_BLOCK/32];
    const int id   = threadIdx.x;
    const int lane = id%32;
    float * x = dst + (int64_t) blockIdx.x*n;

    float sq = 0.0f;
    for (int i = id; i < n; i += I2_BLOCK) {
        sq += x[i]*x[i];
    }
    sq = i2_warp_sum(sq);
    if (lane == 0) {
        s[id/32] = sq;
    }
    __syncthreads();
    float tot = i2_warp_sum(lane < I2_BLOCK/32 ? s[lane] : 0.0f);
    tot = __shfl_sync(0xffffffff, tot, 0);
    const float r = rsqrtf(tot/n + eps);
    for (int i = id; i < n; i += I2_BLOCK) {
        x[i] = x[i]*r*weight[i];
    }
}

static void i2_op_ctrl_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * gain   = dst->src[3];
    const ggml_tensor * forget = dst->src[4];
    const int n   = dst->ne[0];
    const int n_t = dst->ne[1];
    I2_LAUNCH(i2_ctrl_gate, (n + I2_BLOCK - 1)/I2_BLOCK, n_t, I2_BLOCK,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
            (const char *) gain->data, (const char *) forget->data, (int64_t) gain->nb[1], (int64_t) forget->nb[1],
            (float *) dst->data, n, (int) dst->src[2]->ne[0]);
    I2_LAUNCH(i2_norm, n_t, 1, I2_BLOCK, (float *) dst->data, (const float *) dst->src[5]->data, n, i2_param(dst, 0));
}

// ---------------------------------------------------------------- rotation for the matrices of codes

static void i2_op_rot(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const float       * sign = (const float *) dst->src[1]->data;
    const float       * q    = (const float *) dst->src[2]->data;

    const int     n      = x->ne[0];
    const int     n_q    = dst->src[2]->ne[0];
    const float   norm   = 1.0f/sqrtf((float) (n/n_q));
    const int64_t stride = x->nb[1]/sizeof(float);
    uint32_t    * out    = (uint32_t *) dst->data;
    if (n == 2304) {
        I2_LAUNCH((tb_rotate<2304, 9, 128, 18>), (int) x->ne[1], 1, 256, (const float *) x->data, stride, stride, 1, sign, q, norm, out, (int) dst->ne[0]);
    } else {
        I2_LAUNCH((tb_rotate<3072, 3, 128, 24>), (int) x->ne[1], 1, 256, (const float *) x->data, stride, stride, 1, sign, q, norm, out, (int) dst->ne[0]);
    }
}

// ---------------------------------------------------------------- matrices of 3 to 5-bit codes

#define NF_ROWS  64
#define NF_BLOCK 4 // vectors that are skipped together when unused

struct nf_args {
    const uint32_t * data;
    const uint32_t * table;
    const uint32_t * y;
    float          * dst;
    int              n_rows, n_vecs, n_groups, y_stride;
};

// a thread takes a row, or every SPLIT-th group of columns of it, and multiplies it with up to NV vectors
template <int BITS, int NV, int SPLIT>
static __global__ void i2_nf(const nf_args p) {
    constexpr int GROUP      = BITS == 5 ? 64 : 128;
    constexpr int N_WORDS    = 16 + GROUP*BITS; // of a group in 32 rows
    constexpr int TABLE_SIZE = 1 << (2*BITS);
    constexpr int TABLE      = BITS == 3 ? 0 : BITS == 4 ? 64 : 320;

    __shared__ uint32_t table[TABLE_SIZE];
    __shared__ float    partial[SPLIT > 1 ? SPLIT*NF_ROWS*NV : 1];

    const int  local = threadIdx.x;
    const int  part  = local/NF_ROWS;
    const int  row   = blockIdx.y*NF_ROWS + local%NF_ROWS;
    const bool valid = row < p.n_rows;
    const int  r     = valid ? row : p.n_rows - 1;
    const int  lane  = r%32;

    const int y_scales = p.n_groups*GROUP/128;
    const int first    = blockIdx.x*NV;

    uint32_t y_off[NV];
    float    sum[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        y_off[v] = (uint32_t) min(first + v, p.n_vecs - 1)*p.y_stride;
        sum[v]   = 0.0f;
    }

    for (int i = local; i < TABLE_SIZE; i += NF_ROWS*SPLIT) {
        table[i] = p.table[TABLE + i];
    }
    __syncthreads();

    const uint32_t * base = p.data + (int64_t) (r/32)*p.n_groups*N_WORDS;

    for (int g = part; g < p.n_groups; g += SPLIT) {
        const uint32_t * words = base + (int64_t) g*N_WORDS;
        const float scale = __half2float(((const __half *) words)[lane]);

        int isum[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            isum[v] = 0;
        }
        // 64 codes take 2*BITS words
        for (int u = 0; u < GROUP/64; ++u) {
            uint32_t w[2*BITS + 1];
#pragma unroll
            for (int j = 0; j < 2*BITS; ++j) {
                w[j] = __ldg(words + 16 + (u*2*BITS + j)*32 + lane);
            }
            w[2*BITS] = 0;

            uint32_t c[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t pair[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int pos = (2*i + j)*2*BITS;
                    pair[j] = table[__funnelshift_r(w[pos/32], w[pos/32 + 1], pos%32) & (TABLE_SIZE - 1)];
                }
                c[i] = (pair[0] & 0xFFFF) | (pair[1] << 16);
            }
#pragma unroll
            for (int bl = 0; bl < NV; bl += NF_BLOCK) {
                if (NV > 1 && first + bl >= p.n_vecs) {
                    continue;
                }
#pragma unroll
                for (int v = bl; v < (bl + NF_BLOCK < NV ? bl + NF_BLOCK : NV); ++v) {
                    // the values of a vector start at an even word
                    const uint2 * y = (const uint2 *) (p.y + y_off[v] + y_scales + (g*GROUP + u*64)/4);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint2 yy = __ldg(y + i);
                        isum[v] = tb_dp4a((int) c[2*i + 0], (int) yy.x, isum[v]);
                        isum[v] = tb_dp4a((int) c[2*i + 1], (int) yy.y, isum[v]);
                    }
                }
            }
        }
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            sum[v] += (float) isum[v]*scale*__uint_as_float(__ldg(p.y + y_off[v] + g*GROUP/128));
        }
    }

    if (SPLIT > 1) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            partial[v*SPLIT*NF_ROWS + local] = sum[v];
        }
        __syncthreads();
        if (part > 0) {
            return;
        }
#pragma unroll
        for (int i = 1; i < SPLIT; ++i) {
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                sum[v] += partial[v*SPLIT*NF_ROWS + i*NF_ROWS + local];
            }
        }
    }

    if (!valid) {
        return;
    }
    const float norm = __uint_as_float(p.table[1344 + BITS - 3]);
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (first + v < p.n_vecs) {
            p.dst[(int64_t) (first + v)*p.n_rows + r] = sum[v]*norm;
        }
    }
}

template <int BITS>
static void i2_nf_launch(ggml_backend_cuda_context & ctx, const nf_args & p) {
    const int gy = (p.n_rows + NF_ROWS - 1)/NF_ROWS;
    if (p.n_vecs == 1) {
        I2_LAUNCH((i2_nf<BITS, 1, 9>), 1, gy, NF_ROWS*9, p);
    } else if (p.n_vecs <= 4) {
        // small batches, such as the guesses of a draft head: split the rows, to keep the GPU busy
        I2_LAUNCH((i2_nf<BITS, 2, 4>), (p.n_vecs + 1)/2, gy, NF_ROWS*4, p);
    } else if (p.n_vecs <= 8) {
        I2_LAUNCH((i2_nf<BITS, 4, 3>), (p.n_vecs + 3)/4, gy, NF_ROWS*3, p);
    } else {
        I2_LAUNCH((i2_nf<BITS, 8, 1>), (p.n_vecs + 7)/8, gy, NF_ROWS, p);
    }
}

static void i2_op_nf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * data = dst->src[0];
    const ggml_tensor * y    = dst->src[2];

    nf_args p = {};
    p.data     = (const uint32_t *) data->data;
    p.table    = (const uint32_t *) dst->src[1]->data;
    p.y        = (const uint32_t *) y->data;
    p.dst      = (float *) dst->data;
    p.n_rows   = dst->ne[0];
    p.n_vecs   = dst->ne[1];
    p.n_groups = data->ne[1];
    p.y_stride = y->ne[0];

    const int n_cols = y->ne[0]*128/33;
    const int bits   = (data->ne[0] - 16)/(n_cols/p.n_groups);
    if (bits == 3) {
        i2_nf_launch<3>(ctx, p);
    } else if (bits == 4) {
        i2_nf_launch<4>(ctx, p);
    } else {
        GGML_ASSERT(bits == 5);
        i2_nf_launch<5>(ctx, p);
    }
}

// ---------------------------------------------------------------- join the parts of the output table

struct unsort_args {
    const int32_t * pos;
    const float   * part[4];
    int             size[4];
    float         * dst;
    int             n;
};

static __global__ void i2_unsort(const unsort_args p) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= p.n) {
        return;
    }
    int j = p.pos[i];
    int k = 0;
    while (k < 3 && j >= p.size[k]) {
        j -= p.size[k++];
    }
    p.dst[(int64_t) t*p.n + i] = p.part[k][(int64_t) t*p.size[k] + j];
}

static void i2_op_unsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    unsort_args p = {};
    p.pos = (const int32_t *) dst->src[0]->data;
    for (int k = 0; k < 4; ++k) {
        p.part[k] = (const float *) dst->src[1 + k]->data;
        p.size[k] = dst->src[1 + k]->ne[0];
    }
    p.dst = (float *) dst->data;
    p.n   = dst->ne[0];
    I2_LAUNCH(i2_unsort, (p.n + 255)/256, (int) dst->ne[1], 256, p);
}

// ---------------------------------------------------------------- dispatch

struct i2_op_entry {
    const char * id;
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const i2_op_entry i2_ops[] = {
    { "ggml_inkling2_mix",       i2_op_mix       },
    { "ggml_inkling2_situ",      i2_op_situ      },
    { "ggml_inkling2_conv",      i2_op_conv      },
    { "ggml_inkling2_gate",      i2_op_gate      },
    { "ggml_inkling2_bias",      i2_op_bias      },
    { "ggml_inkling2_clip",      i2_op_clip      },
    { "ggml_inkling2_ctrl_down", i2_op_ctrl_down },
    { "ggml_inkling2_ctrl_gate", i2_op_ctrl_gate },
    { "ggml_inkling2_rot",       i2_op_rot       },
    { "ggml_inkling2_nf",        i2_op_nf        },
    { "ggml_inkling2_unsort",    i2_op_unsort    },
};

static const i2_op_entry * i2_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const i2_op_entry & e : i2_ops) {
        if (strcmp(e.id, id) == 0) {
            return &e;
        }
    }
    return nullptr;
}

bool ggml_cuda_inkling2_supported(const ggml_tensor * op) {
    const i2_op_entry * e = i2_find(op);
    if (e == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
        if (!ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    if (e->forward == i2_op_mix) {
        return op->ne[0] % 4 == 0;
    }
    if (e->forward == i2_op_rot) {
        const int64_t n = op->src[0]->ne[0], n_q = op->src[2]->ne[0];
        return (n == 2304 && n_q == 9) || (n == 3072 && n_q == 3);
    }
    if (e->forward == i2_op_nf) {
        const int64_t words = op->src[0]->ne[0];
        return words == 16 + 128*3 || words == 16 + 128*4 || words == 16 + 64*5;
    }
    if (e->forward == i2_op_ctrl_down || e->forward == i2_op_ctrl_gate) {
        return op->src[2]->type != GGML_TYPE_Q8_0 || op->src[2]->ne[0] % 32 == 0;
    }
    return true;
}

void ggml_cuda_op_inkling2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const i2_op_entry * e = i2_find(dst);
    GGML_ASSERT(e != nullptr);
    e->forward(ctx, dst);
}
