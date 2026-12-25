// CUDA versions of the ggml_inkling2_* internal ops. ggml-cpu/ops.cpp has the reference.
#include "inkling2-nf.cuh"
#include "tb-common.cuh"

#include <algorithm>
#include <vector>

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

// nodes that are computed by one launch
typedef std::vector<ggml_tensor *> i2_nodes;

static float i2_param(const ggml_tensor * op, int i) {
    return ggml_get_op_params_f32(op, GGML_INTERNAL_OP_PARAMS + i);
}

#define I2_LAUNCH_3D(kernel, gx, gy, gz, block, ...)                                                       \
    do {                                                                                                   \
        const ggml_cuda_kernel_launch_params params(dim3(gx, gy, gz), dim3(block, 1, 1), 0, ctx.stream()); \
        ggml_cuda_kernel_launch(kernel, params, __VA_ARGS__);                                              \
    } while (0)

#define I2_LAUNCH(kernel, gx, gy, block, ...) I2_LAUNCH_3D(kernel, gx, gy, 1, block, __VA_ARGS__)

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

    // the values of the states stay in registers when a thread has only 4 of each, as with the 2304 of the model
    const bool once = p.n <= 4*MIX_BLOCK;
    float4 val[8];
    float acc[16]; // square and dot with the query of each state
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        acc[k] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        val[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int i = 4*id; i < p.n; i += 4*MIX_BLOCK) {
        const float4 qv = __ldg((const float4 *) (p.query + q*p.n + i));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= p.n_k) {
                break;
            }
            const float4 v = __ldg((const float4 *) (p.state[k] + (int64_t) t*p.n + i));
            val[k] = v;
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
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= p.n_k) {
                break;
            }
            const float4 v = once ? val[k] : __ldg((const float4 *) (p.state[k] + (int64_t) t*p.n + i));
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

#define BIAS_ROWS 32 // rows of a block

// a thread takes a distance, its row of the table stays in registers. The rows of r are packed into shared memory
static __global__ void i2_bias(const float * table, const float * r, const float * sink, float * dst,
        const int n, const int64_t rows) {
    __shared__ float s_r[BIAS_ROWS][16];
    __shared__ float s_sink[BIAS_ROWS];
    const int     id    = threadIdx.x;
    const int     i     = blockIdx.x*blockDim.x + id;
    const int64_t first = (int64_t) blockIdx.y*BIAS_ROWS;
    const int     n_r   = (int) min((int64_t) BIAS_ROWS, rows - first);

    for (int k = id; k < n_r*16; k += blockDim.x) {
        s_r[k/16][k%16] = __ldg(r + first*16 + k);
    }
    if (id < n_r) {
        s_sink[id] = __ldg(sink + first + id);
    }
    __syncthreads();
    if (i >= n) {
        return;
    }
    float t[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v = i < n - 1 ? __ldg((const float4 *) table + i*4 + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        t[4*j + 0] = v.x;
        t[4*j + 1] = v.y;
        t[4*j + 2] = v.z;
        t[4*j + 3] = v.w;
    }
    for (int k = 0; k < n_r; ++k) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v += t[j]*s_r[k][j];
        }
        dst[(first + k)*n + i] = v - s_sink[k];
    }
}

static void i2_op_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int     n    = dst->ne[0];
    const int64_t rows = ggml_nrows(dst);
    I2_LAUNCH(i2_bias, (n + 127)/128, (int) ((rows + BIAS_ROWS - 1)/BIAS_ROWS), 128,
            (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) dst->src[2]->data,
            (float *) dst->data, n, rows);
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

#define CTRL_MAX 4 // controllers of one launch

struct ctrl_down_args {
    struct {
        const float * x;
        const float * msg;
        const char  * w;
        float       * dst;
    } a[CTRL_MAX];
    int64_t w_stride;
    int     n, rank;
    float   eps;
};

// a block takes a row of W and a token: dot(W[0:n], rms_norm(x)) + dot(W[n:2n], rms_norm(message))
static __global__ void i2_ctrl_down(const ctrl_down_args p) {
    const auto  & a    = p.a[blockIdx.z];
    const float * x    = a.x;
    const float * msg  = a.msg;
    const char  * w    = a.w;
    float       * dst  = a.dst;
    const int64_t w_stride = p.w_stride;
    const int     n    = p.n;
    const int     rank = p.rank;
    const float   eps  = p.eps;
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
            const float2  f = __ldg((const float2 *) (v + i));
            const int2    q = i2_pair(b, c%32);
            acc[2*j]     += f.x*f.x + f.y*f.y;
            acc[2*j + 1] += (f.x*q.x + f.y*q.y)*i2_scale(b);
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

#define CTRL_NV    16  // tokens of a block in the batched versions
#define CTRL_CHUNK 64  // values of a token packed at a time
#define CTRL_SPLIT 4
#define CTRL_RANK  64  // rows of a block

// 1/rms of each row of x, a block takes a row
static __global__ void i2_inv_rms(const float * x, float * out, const int n, const float eps) {
    __shared__ float s[I2_BLOCK/32];
    const int lane = threadIdx.x%32;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += I2_BLOCK) {
        const float v = x[(int64_t) blockIdx.x*n + i];
        sq += v*v;
    }
    sq = i2_warp_sum(sq);
    if (lane == 0) {
        s[threadIdx.x/32] = sq;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float tot = i2_warp_sum(lane < I2_BLOCK/32 ? s[lane] : 0.0f);
        if (lane == 0) {
            out[blockIdx.x] = rsqrtf(tot/n + eps);
        }
    }
}

// i2_ctrl_down for a batch: a thread takes a row of W, every CTRL_SPLIT-th chunk of its columns and CTRL_NV tokens
static __global__ void i2_ctrl_down_batch(const float * x, const float * msg, const float * inv, const char * w,
        const int64_t w_stride, float * dst, const int n, const int rank, const int n_t) {
    __shared__ float s_x[CTRL_SPLIT][CTRL_CHUNK*CTRL_NV]; // [value][token]
    __shared__ float part[CTRL_NV][CTRL_SPLIT*CTRL_RANK];
    const int id    = threadIdx.x;
    const int split = id/CTRL_RANK;
    const int local = id%CTRL_RANK;
    const int wrow  = blockIdx.x*CTRL_RANK + local;
    const int r     = min(wrow, rank - 1);
    const int first = blockIdx.y*CTRL_NV;
    const int n_v   = min(CTRL_NV, n_t - first);
    const i2_q8 * row = (const i2_q8 *) (w + r*w_stride);

    float sum[CTRL_NV];
#pragma unroll
    for (int v = 0; v < CTRL_NV; ++v) {
        sum[v] = 0.0f;
    }
    for (int j = 0; j < 2; ++j) {
        const float * in = (j ? msg : x) + (int64_t) first*n;
        for (int c0 = 0; c0 < n; c0 += CTRL_CHUNK*CTRL_SPLIT) {
            const int c = c0 + split*CTRL_CHUNK;
            __syncthreads();
            for (int i = local; i < CTRL_CHUNK*CTRL_NV; i += CTRL_RANK) {
                const int v = i/CTRL_CHUNK;
                const int k = c + i%CTRL_CHUNK;
                s_x[split][(i%CTRL_CHUNK)*CTRL_NV + v] = v < n_v && k < n ? in[(int64_t) v*n + k]*inv[j*n_t + first + v] : 0.0f;
            }
            __syncthreads();
            if (c >= n) {
                continue;
            }
            for (int b = 0; b < min(CTRL_CHUNK, n - c); b += 32) {
                const i2_q8 * q     = row + (j*n + c + b)/32;
                const float   scale = i2_scale(q);
#pragma unroll
                for (int k = 0; k < 32; k += 2) {
                    const int2  qq = i2_pair(q, k);
                    const float a0 = qq.x*scale;
                    const float a1 = qq.y*scale;
#pragma unroll
                    for (int v = 0; v < CTRL_NV; ++v) {
                        sum[v] += a0*s_x[split][(b + k)*CTRL_NV + v] + a1*s_x[split][(b + k + 1)*CTRL_NV + v];
                    }
                }
            }
        }
    }
    for (int v = 0; v < CTRL_NV; ++v) {
        part[v][id] = sum[v];
    }
    __syncthreads();
    if (split == 0 && wrow < rank) {
        for (int v = 0; v < n_v; ++v) {
            float t = 0.0f;
#pragma unroll
            for (int k = 0; k < CTRL_SPLIT; ++k) {
                t += part[v][k*CTRL_RANK + local];
            }
            dst[(int64_t) (first + v)*rank + r] = t;
        }
    }
}

static void i2_op_ctrl_down(ggml_backend_cuda_context & ctx, const i2_nodes & nodes) {
    const int n    = nodes[0]->src[0]->ne[0];
    const int rank = nodes[0]->ne[0];
    const int n_t  = nodes[0]->ne[1];
    if (n_t > CTRL_NV) {
        for (ggml_tensor * dst : nodes) {
            const ggml_tensor * w = dst->src[2];
            ggml_cuda_pool_alloc<float> inv(ctx.pool(), 2*(size_t) n_t);
            for (int j = 0; j < 2; ++j) {
                I2_LAUNCH(i2_inv_rms, n_t, 1, I2_BLOCK, (const float *) dst->src[j]->data, inv.get() + j*n_t, n, i2_param(dst, 0));
            }
            I2_LAUNCH(i2_ctrl_down_batch, (rank + CTRL_RANK - 1)/CTRL_RANK, (n_t + CTRL_NV - 1)/CTRL_NV, CTRL_SPLIT*CTRL_RANK,
                    (const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (const float *) inv.get(),
                    (const char *) w->data, (int64_t) w->nb[1], (float *) dst->data, n, rank, n_t);
        }
        return;
    }
    ctrl_down_args p = {};
    for (size_t i = 0; i < nodes.size(); ++i) {
        p.a[i] = { (const float *) nodes[i]->src[0]->data, (const float *) nodes[i]->src[1]->data,
                   (const char *) nodes[i]->src[2]->data, (float *) nodes[i]->data };
    }
    p.w_stride = nodes[0]->src[2]->nb[1];
    p.n        = n;
    p.rank     = rank;
    p.eps      = i2_param(nodes[0], 0);
    I2_LAUNCH_3D(i2_ctrl_down, rank, n_t, (int) nodes.size(), I2_BLOCK, p);
}

struct ctrl_gate_args {
    struct {
        const float * x;
        const float * msg;
        const float * a;
        const char  * gain;
        const char  * forget;
        const float * weight; // of the norm
        float       * dst;
    } a[CTRL_MAX];
    int64_t gain_stride, forget_stride;
    int     n, rank;
    float   eps;
};

// a thread takes a value of a token
static __global__ void i2_ctrl_gate(const ctrl_gate_args p) {
    const auto  & c   = p.a[blockIdx.z];
    const float * x   = c.x;
    const float * msg = c.msg;
    const float * a   = c.a;
    const int     n    = p.n;
    const int     rank = p.rank;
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

    const i2_q8 * g = (const i2_q8 *) (c.gain   + i*p.gain_stride);
    const i2_q8 * f = (const i2_q8 *) (c.forget + i*p.forget_stride);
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
    c.dst[(int64_t) t*n + i] = (1.0f - tanhf(sf))*x[(int64_t) t*n + i] + tanhf(sg)*msg[(int64_t) t*n + i];
}

// i2_ctrl_gate for a batch: a thread takes a value of CTRL_NV tokens
static __global__ void i2_ctrl_gate_batch(const float * x, const float * msg, const float * a, const char * gain, const char * forget,
        const int64_t gain_stride, const int64_t forget_stride, float * dst, const int n, const int rank, const int n_t) {
    __shared__ float as[32*CTRL_NV]; // [value][token]
    const int id    = threadIdx.x;
    const int wi    = blockIdx.x*I2_BLOCK + id;
    const int i     = min(wi, n - 1);
    const int first = blockIdx.y*CTRL_NV;
    const int n_v   = min(CTRL_NV, n_t - first);

    const i2_q8 * g = (const i2_q8 *) (gain   + i*gain_stride);
    const i2_q8 * f = (const i2_q8 *) (forget + i*forget_stride);
    float sg[CTRL_NV];
    float sf[CTRL_NV];
#pragma unroll
    for (int v = 0; v < CTRL_NV; ++v) {
        sg[v] = 0.0f;
        sf[v] = 0.0f;
    }
    for (int b = 0; b < rank/32; ++b) {
        __syncthreads();
        for (int k = id; k < 32*CTRL_NV; k += I2_BLOCK) {
            const int v = k/32;
            as[(k%32)*CTRL_NV + v] = v < n_v ? a[(int64_t) (first + v)*rank + b*32 + k%32] : 0.0f;
        }
        __syncthreads();
        const float scale_g = i2_scale(g + b);
        const float scale_f = i2_scale(f + b);
#pragma unroll
        for (int k = 0; k < 32; k += 2) {
            const int2  qg = i2_pair(g + b, k);
            const int2  qf = i2_pair(f + b, k);
            const float g0 = qg.x*scale_g;
            const float g1 = qg.y*scale_g;
            const float f0 = qf.x*scale_f;
            const float f1 = qf.y*scale_f;
#pragma unroll
            for (int v = 0; v < CTRL_NV; ++v) {
                const float a0 = as[k*CTRL_NV + v];
                const float a1 = as[(k + 1)*CTRL_NV + v];
                sg[v] += g0*a0 + g1*a1;
                sf[v] += f0*a0 + f1*a1;
            }
        }
    }
    if (wi >= n) {
        return;
    }
    for (int v = 0; v < n_v; ++v) {
        const int64_t o = (int64_t) (first + v)*n + i;
        dst[o] = (1.0f - tanhf(sf[v]))*x[o] + tanhf(sg[v])*msg[o];
    }
}

// dst = weight*rms_norm(dst), a block takes a token
static __global__ void i2_norm(const ctrl_gate_args p) {
    __shared__ float s[I2_BLOCK/32];
    float       * dst    = p.a[blockIdx.y].dst;
    const float * weight = p.a[blockIdx.y].weight;
    const int     n      = p.n;
    const float   eps    = p.eps;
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

static void i2_op_ctrl_gate(ggml_backend_cuda_context & ctx, const i2_nodes & nodes) {
    const ggml_tensor * dst = nodes[0];
    const int n   = dst->ne[0];
    const int n_t = dst->ne[1];

    ctrl_gate_args p = {};
    for (size_t i = 0; i < nodes.size(); ++i) {
        ggml_tensor * op = nodes[i];
        p.a[i] = { (const float *) op->src[0]->data, (const float *) op->src[1]->data, (const float *) op->src[2]->data,
                   (const char *) op->src[3]->data, (const char *) op->src[4]->data, (const float *) op->src[5]->data, (float *) op->data };
    }
    p.gain_stride   = dst->src[3]->nb[1];
    p.forget_stride = dst->src[4]->nb[1];
    p.n    = n;
    p.rank = dst->src[2]->ne[0];
    p.eps  = i2_param(dst, 0);

    if (n_t > CTRL_NV) {
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto & a = p.a[i];
            I2_LAUNCH(i2_ctrl_gate_batch, (n + I2_BLOCK - 1)/I2_BLOCK, (n_t + CTRL_NV - 1)/CTRL_NV, I2_BLOCK,
                    a.x, a.msg, a.a, a.gain, a.forget, p.gain_stride, p.forget_stride, a.dst, n, p.rank, n_t);
        }
    } else {
        I2_LAUNCH_3D(i2_ctrl_gate, (n + I2_BLOCK - 1)/I2_BLOCK, n_t, (int) nodes.size(), I2_BLOCK, p);
    }
    I2_LAUNCH(i2_norm, n_t, (int) nodes.size(), I2_BLOCK, p);
}

// ---------------------------------------------------------------- rotation for the matrices of codes

static void i2_op_rot(ggml_backend_cuda_context & ctx, const i2_nodes & nodes) {
    const ggml_tensor * dst = nodes[0];
    const ggml_tensor * x   = dst->src[0];
    const int n   = x->ne[0];
    const int n_q = dst->src[2]->ne[0];

    tb_rotate_batch p = {};
    for (size_t i = 0; i < nodes.size(); ++i) {
        p.a[i] = { (const float *) nodes[i]->src[0]->data, (const float *) nodes[i]->src[1]->data,
                   (const float *) nodes[i]->src[2]->data, (uint32_t *) nodes[i]->data };
    }
    p.b_used   = x->nb[1]/sizeof(float);
    p.b_token  = p.b_used;
    p.n_b      = 1;
    p.y_stride = (int) dst->ne[0];
    p.norm     = 1.0f/sqrtf((float) (n/n_q));
    if (n == 2304) {
        I2_LAUNCH((tb_rotate<2304, 9, 128, 18>), (int) x->ne[1], (int) nodes.size(), 256, p);
    } else {
        I2_LAUNCH((tb_rotate<3072, 3, 128, 24>), (int) x->ne[1], (int) nodes.size(), 256, p);
    }
}

// ---------------------------------------------------------------- matrices of 3 to 5-bit codes

#define NF_BLOCK 4 // vectors that are skipped together when unused

struct nf_args {
    const uint32_t * data;
    const uint32_t * table;
    const uint32_t * y;
    float          * dst;
    int              n_rows, n_vecs, n_groups, y_stride;
};

#define NF_MATS_MAX 6 // matrices of one launch

struct nf_mats {
    const uint32_t * table;
    int              n_vecs;
    struct {
        const uint32_t * data;
        const uint32_t * y;
        float          * dst;
        int              n_rows, n_groups, y_stride, bits;
        int              end; // blocks up to the end of this matrix
    } m[NF_MATS_MAX];
};

// the products of a thread with rows r of a matrix, summed over every SPLIT-th group of columns
template <int BITS, int NV, int SPLIT>
static __device__ __forceinline__ void i2_nf_rows(const uint32_t * base, const uint32_t * const * y, const int n_groups,
        const int part, const int lane, const uint32_t * table, float * sum) {
    constexpr int GROUP   = BITS == 5 ? 64 : 128;
    constexpr int N_WORDS = 16 + GROUP*BITS;
    const int y_scales = n_groups*GROUP/128;

    for (int g = part; g < n_groups; g += SPLIT) {
        const uint32_t * words = base + (int64_t) g*N_WORDS;
        const float scale = __half2float(__short_as_half((short) __ldg((const uint16_t *) words + lane)));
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
                    pair[j] = table[__funnelshift_r(w[pos/32], w[pos/32 + 1], pos%32) & ((1 << (2*BITS)) - 1)];
                }
                c[i] = (pair[0] & 0xFFFF) | (pair[1] & 0xFFFF0000);
            }
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                // the values of a vector start at an even word
                const uint2 * yy = (const uint2 *) (y[v] + y_scales + (g*GROUP + u*64)/4);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint2 q = __ldg(yy + i);
                    isum[v] = tb_dp4a((int) c[2*i + 0], (int) q.x, isum[v]);
                    isum[v] = tb_dp4a((int) c[2*i + 1], (int) q.y, isum[v]);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            sum[v] += (float) isum[v]*scale*__uint_as_float(__ldg(y[v] + g*GROUP/128));
        }
    }
}

// for a few vectors: a block takes ROWS rows of one of the matrices and NV vectors
template <int NV, int ROWS, int SPLIT>
static __global__ void i2_nf(const nf_mats p) {
    __shared__ uint32_t table[1024]; // both halves of a word have the pair
    __shared__ float    partial[NV][SPLIT*ROWS];

    int k = 0;
    while ((int) blockIdx.y >= p.m[k].end) {
        ++k;
    }
    const auto & m = p.m[k];

    const int local = threadIdx.x;
    const int part  = local/ROWS;
    const int row   = (blockIdx.y - (k == 0 ? 0 : p.m[k - 1].end))*ROWS + local%ROWS;
    const int r     = min(row, m.n_rows - 1);
    const int first = blockIdx.x*NV;
    const int bits  = m.bits;

    for (int i = local; i < (1 << (2*bits)); i += ROWS*SPLIT) {
        table[i] = __ldg(p.table + (bits == 3 ? 0 : bits == 4 ? 64 : 320) + i)*0x10001u;
    }
    __syncthreads();

    const uint32_t * y[NV];
    float sum[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        y[v]   = m.y + (int64_t) min(first + v, p.n_vecs - 1)*m.y_stride;
        sum[v] = 0.0f;
    }
    const int        n_words = 16 + bits*(bits == 5 ? 64 : 128);
    const uint32_t * base    = m.data + (int64_t) (r/32)*m.n_groups*n_words;
    if (bits == 4) {
        i2_nf_rows<4, NV, SPLIT>(base, y, m.n_groups, part, r%32, table, sum);
    } else if (bits == 5) {
        i2_nf_rows<5, NV, SPLIT>(base, y, m.n_groups, part, r%32, table, sum);
    } else {
        i2_nf_rows<3, NV, SPLIT>(base, y, m.n_groups, part, r%32, table, sum);
    }

#pragma unroll
    for (int v = 0; v < NV; ++v) {
        partial[v][local] = sum[v];
    }
    __syncthreads();
    if (part > 0 || row >= m.n_rows) {
        return;
    }
    const float norm = __uint_as_float(__ldg(p.table + 1344 + bits - 3));
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (first + v < p.n_vecs) {
            float t = sum[v];
#pragma unroll
            for (int i = 1; i < SPLIT; ++i) {
                t += partial[v][i*ROWS + local];
            }
            m.dst[(int64_t) (first + v)*m.n_rows + r] = t*norm;
        }
    }
}

// like i2_nf for a batch: the vectors are packed into shared memory in chunks, read directly they miss the L1 cache
template <int BITS, int NV, int ROWS>
static __global__ void i2_nf_batch(const nf_args p) {
    constexpr int GROUP      = BITS == 5 ? 64 : 128;
    constexpr int N_WORDS    = 16 + GROUP*BITS;
    constexpr int TABLE_SIZE = 1 << (2*BITS);
    constexpr int TABLE      = BITS == 3 ? 0 : BITS == 4 ? 64 : 320;
    constexpr int CHUNK      = 256/GROUP; // groups packed at a time

    __shared__ uint32_t table[TABLE_SIZE];
    __shared__ uint32_t s_y[64*NV];       // [word][vector]
    __shared__ float    s_scale[2*NV];    // of 128 values

    const int  local = threadIdx.x;
    const int  row   = blockIdx.y*ROWS + local;
    const int  r     = min(row, p.n_rows - 1);
    const int  lane  = r%32;
    const int  first = blockIdx.x*NV;
    const int  n     = min(NV, p.n_vecs - first);
    const int  y_scales = p.n_groups*GROUP/128;
    const uint32_t * y  = p.y + (int64_t) first*p.y_stride;

    for (int i = local; i < TABLE_SIZE; i += ROWS) {
        table[i] = p.table[TABLE + i];
    }
    float sum[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        sum[v] = 0.0f;
    }
    const uint32_t * base = p.data + (int64_t) (r/32)*p.n_groups*N_WORDS;

    for (int g0 = 0; g0 < p.n_groups; g0 += CHUNK) {
        __syncthreads();
        const int n_g = min(CHUNK, p.n_groups - g0);
        for (int i = local; i < n*32; i += ROWS) {
            const int v = i/32;
            const int c = i%32;
            if (c < n_g*GROUP/8) { // the values of a vector start at an even word
                const uint2 yy = __ldg((const uint2 *) (y + v*p.y_stride + y_scales + g0*GROUP/4) + c);
                s_y[(2*c + 0)*NV + v] = yy.x;
                s_y[(2*c + 1)*NV + v] = yy.y;
            }
        }
        for (int i = local; i < 2*NV; i += ROWS) {
            const int v = i%NV;
            const int k = g0*GROUP/128 + i/NV;
            s_scale[i] = v < n && k < y_scales ? __uint_as_float(__ldg(y + v*p.y_stride + k)) : 0.0f;
        }
        __syncthreads();

        for (int g = 0; g < n_g; ++g) {
            const uint32_t * words = base + (int64_t) (g0 + g)*N_WORDS;
            const float scale = __half2float(((const __half *) words)[lane]);
            int isum[NV];
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                isum[v] = 0;
            }
            for (int u = 0; u < GROUP/64; ++u) {
                uint32_t w[2*BITS + 1];
#pragma unroll
                for (int j = 0; j < 2*BITS; ++j) {
                    w[j] = __ldg(words + 16 + (u*2*BITS + j)*32 + lane);
                }
                w[2*BITS] = 0;
                const uint32_t * yy = s_y + (g*GROUP/4 + u*16)*NV;
#pragma unroll
                for (int h = 0; h < 16; h += 8) {
                    uint32_t c[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t pair[2];
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int pos = (2*(h + i) + j)*2*BITS;
                            pair[j] = table[__funnelshift_r(w[pos/32], w[pos/32 + 1], pos%32) & (TABLE_SIZE - 1)];
                        }
                        c[i] = (pair[0] & 0xFFFF) | (pair[1] << 16);
                    }
#pragma unroll
                    for (int bl = 0; bl < NV; bl += NF_BLOCK) {
                        if (bl >= n) {
                            break;
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
#pragma unroll
                            for (int v = bl; v < bl + NF_BLOCK; ++v) {
                                isum[v] = tb_dp4a((int) c[i], (int) yy[(h + i)*NV + v], isum[v]);
                            }
                        }
                    }
                }
            }
            const float * sc = s_scale + (g*GROUP/128)*NV;
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                sum[v] += (float) isum[v]*scale*sc[v];
            }
        }
    }

    if (row >= p.n_rows) {
        return;
    }
    const float norm = __uint_as_float(p.table[1344 + BITS - 3]);
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (v < n) {
            p.dst[(int64_t) (first + v)*p.n_rows + r] = sum[v]*norm;
        }
    }
}

#define NF_BATCH      32
#define NF_BATCH_ROWS 256

#define NF_FEW 16 // vectors up to which the matrices of a layer share a launch

#define NF_FEW_LAUNCH(nv, rows, split)                                                                     \
    do {                                                                                                   \
        int end = 0;                                                                                       \
        for (size_t i = 0; i < nodes.size(); ++i) {                                                        \
            end += (mats.m[i].n_rows + (rows) - 1)/(rows);                                                 \
            mats.m[i].end = end;                                                                           \
        }                                                                                                  \
        I2_LAUNCH((i2_nf<nv, rows, split>), (mats.n_vecs + (nv) - 1)/(nv), end, (rows)*(split), mats);     \
    } while (0)

static int i2_nf_bits(const ggml_tensor * op) {
    const int n_cols = op->src[2]->ne[0]*128/33;
    return (op->src[0]->ne[0] - 16)/(n_cols/op->src[0]->ne[1]);
}

static void i2_op_nf(ggml_backend_cuda_context & ctx, const i2_nodes & nodes) {
    if (nodes[0]->ne[1] <= NF_FEW) {
        nf_mats mats = {};
        mats.table  = (const uint32_t *) nodes[0]->src[1]->data;
        mats.n_vecs = nodes[0]->ne[1];
        for (size_t i = 0; i < nodes.size(); ++i) {
            const ggml_tensor * op = nodes[i];
            auto & m = mats.m[i];
            m.data     = (const uint32_t *) op->src[0]->data;
            m.y        = (const uint32_t *) op->src[2]->data;
            m.dst      = (float *) op->data;
            m.n_rows   = op->ne[0];
            m.n_groups = op->src[0]->ne[1];
            m.y_stride = op->src[2]->ne[0];
            m.bits     = i2_nf_bits(op);
        }
        if (mats.n_vecs == 1) {
            NF_FEW_LAUNCH(1, 64, 9);
        } else if (mats.n_vecs <= 4) {
            NF_FEW_LAUNCH(2, 64, 6);
        } else {
            NF_FEW_LAUNCH(4, 64, 6);
        }
        return;
    }

    for (const ggml_tensor * op : nodes) {
        nf_args p = {};
        p.data     = (const uint32_t *) op->src[0]->data;
        p.table    = (const uint32_t *) op->src[1]->data;
        p.y        = (const uint32_t *) op->src[2]->data;
        p.dst      = (float *) op->data;
        p.n_rows   = op->ne[0];
        p.n_vecs   = op->ne[1];
        p.n_groups = op->src[0]->ne[1];
        p.y_stride = op->src[2]->ne[0];
        const int gx = (p.n_vecs + NF_BATCH - 1)/NF_BATCH;
        const int gy = (p.n_rows + NF_BATCH_ROWS - 1)/NF_BATCH_ROWS;
        switch (i2_nf_bits(op)) {
            case 3: I2_LAUNCH((i2_nf_batch<3, NF_BATCH, NF_BATCH_ROWS>), gx, gy, NF_BATCH_ROWS, p); break;
            case 4: I2_LAUNCH((i2_nf_batch<4, NF_BATCH, NF_BATCH_ROWS>), gx, gy, NF_BATCH_ROWS, p); break;
            case 5: I2_LAUNCH((i2_nf_batch<5, NF_BATCH, NF_BATCH_ROWS>), gx, gy, NF_BATCH_ROWS, p); break;
            default: GGML_ABORT("unexpected number of bits");
        }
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
    // for ops that can compute several nodes in a launch, up to n_max
    void (*forward_nodes)(ggml_backend_cuda_context & ctx, const i2_nodes & nodes);
    size_t n_max;
};

static const i2_op_entry i2_ops[] = {
    { "ggml_inkling2_mix",       i2_op_mix,    nullptr,         1 },
    { "ggml_inkling2_situ",      i2_op_situ,   nullptr,         1 },
    { "ggml_inkling2_conv",      i2_op_conv,   nullptr,         1 },
    { "ggml_inkling2_gate",      i2_op_gate,   nullptr,         1 },
    { "ggml_inkling2_bias",      i2_op_bias,   nullptr,         1 },
    { "ggml_inkling2_clip",      i2_op_clip,   nullptr,         1 },
    { "ggml_inkling2_unsort",    i2_op_unsort, nullptr,         1 },
    { "ggml_inkling2_ctrl_down", nullptr,      i2_op_ctrl_down, CTRL_MAX      },
    { "ggml_inkling2_ctrl_gate", nullptr,      i2_op_ctrl_gate, CTRL_MAX      },
    { "ggml_inkling2_rot",       nullptr,      i2_op_rot,       TB_ROTATE_MAX },
    { "ggml_inkling2_nf",        nullptr,      i2_op_nf,        NF_MATS_MAX   },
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
    if (strcmp(e->id, "ggml_inkling2_mix") == 0) {
        return op->ne[0] % 4 == 0;
    }
    if (strcmp(e->id, "ggml_inkling2_bias") == 0) {
        return op->src[0]->ne[0] == 16;
    }
    if (strcmp(e->id, "ggml_inkling2_rot") == 0) {
        const int64_t n = op->src[0]->ne[0], n_q = op->src[2]->ne[0];
        return (n == 2304 && n_q == 9) || (n == 3072 && n_q == 3);
    }
    if (strcmp(e->id, "ggml_inkling2_nf") == 0) {
        const int64_t words = op->src[0]->ne[0];
        return words == 16 + 128*3 || words == 16 + 128*4 || words == 16 + 64*5;
    }
    if (strcmp(e->id, "ggml_inkling2_ctrl_down") == 0 || strcmp(e->id, "ggml_inkling2_ctrl_gate") == 0) {
        return op->src[2]->type != GGML_TYPE_Q8_0 || op->src[2]->ne[0] % 32 == 0;
    }
    return true;
}

void ggml_cuda_op_inkling2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const i2_op_entry * e = i2_find(dst);
    GGML_ASSERT(e != nullptr);
    if (e->forward_nodes) {
        e->forward_nodes(ctx, { dst });
    } else {
        e->forward(ctx, dst);
    }
}

static bool i2_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static bool i2_is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// whether two nodes can change places: neither writes what the other one reads or writes
static bool i2_independent(const ggml_tensor * a, const ggml_tensor * b) {
    if (i2_overlap(a, b)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if ((a->src[i] && i2_overlap(a->src[i], b)) || (b->src[i] && i2_overlap(b->src[i], a))) {
            return false;
        }
    }
    return true;
}

static bool i2_same_shape(const ggml_tensor * a, const ggml_tensor * b, bool rows_differ) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (!a->src[i] != !b->src[i] || (a->src[i] && !rows_differ && !ggml_are_same_shape(a->src[i], b->src[i]))) {
            return false;
        }
    }
    return a->ne[1] == b->ne[1] && (rows_differ || a->ne[0] == b->ne[0]) &&
        memcmp(&a->op_params[GGML_INTERNAL_OP_PARAMS], &b->op_params[GGML_INTERNAL_OP_PARAMS], 2*sizeof(float)) == 0;
}

bool ggml_cuda_inkling2_batch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        std::unordered_set<const ggml_tensor *> & done) {
    constexpr int WINDOW = 48; // nodes to look ahead

    ggml_tensor * node = cgraph->nodes[i];
    const i2_op_entry * e = node->op == GGML_OP_CUSTOM ? i2_find(node) : nullptr;
    if (e == nullptr || e->forward_nodes == nullptr) {
        return false;
    }
    const bool is_nf = e->forward_nodes == i2_op_nf;

    i2_nodes nodes = { node };
    for (int j = i + 1; j < std::min(i + WINDOW, cgraph->n_nodes) && nodes.size() < e->n_max; ++j) {
        ggml_tensor * other = cgraph->nodes[j];
        if (other->op != GGML_OP_CUSTOM || i2_find(other) != e || !(other->flags & GGML_TENSOR_FLAG_COMPUTE) || done.count(other) ||
                !i2_same_shape(node, other, is_nf) || (is_nf && node->src[1] != other->src[1])) {
            continue;
        }
        bool ok = true;
        for (int k = i; k < j && ok; ++k) {
            ok = i2_is_noop(cgraph->nodes[k]) || i2_independent(cgraph->nodes[k], other);
        }
        if (ok) {
            nodes.push_back(other);
            done.insert(other);
        }
    }
    if (nodes.size() == 1) {
        return false;
    }
    e->forward_nodes(ctx, nodes);
    return true;
}
