// CUDA version of GGML_OP_MUL_MAT_ID_TB for GPUs with dp4a (sm_61 and later).
// The CPU version in ggml-cpu/ops.cpp describes the layout and is the reference.
#include "mul-mat-id-tb.cuh"
#include "tb-common.cuh"

#define TB_HEAD  16   // words for the scales of the tiles of a rotated vector
#define TB_NQ    9
#define TB_ROWS  128   // rows of a block, the words of 32 rows are interleaved: a warp reads adjacent words
#define TB_EXPERTS_MAX 1024
#define TB_IDS_MAX     8192 // ids of one call, they are sorted in shared memory
#define TB_STEPS 8    // steps of the decoder between the dot products, a multiple of 4
#define TB_BLOCK 4    // vectors of a group that are skipped together when unused

// put the vectors of each expert into groups of at most nv. map: [n_groups], then (expert, size) per group,
// then nv entries (used | token << 16) per group. One block, a thread per expert
static __global__ void tb_group(const char * ids, const int64_t ids_token, const int n_used, const int n_tokens,
        const int nv, int32_t * map, const int max_groups) {
    __shared__ int32_t copy[TB_IDS_MAX];
    __shared__ int32_t groups[TB_EXPERTS_MAX]; // of each expert
    const int a     = threadIdx.x;
    const int n_as  = blockDim.x;
    const int total = n_used*n_tokens;

    for (int i = a; i < total; i += n_as) {
        copy[i] = ((const int32_t *) (ids + (i/n_used)*ids_token))[i%n_used];
    }
    __syncthreads();

    int count = 0;
    for (int i = 0; i < total; ++i) {
        count += copy[i] == a;
    }
    groups[a] = (count + nv - 1)/nv;
    __syncthreads();

    int first = 0;
    for (int e = 0; e < a; ++e) {
        first += groups[e];
    }
    if (a == n_as - 1) {
        map[0] = first + groups[a];
    }

    int32_t * list = map + 1 + 2*max_groups + first*nv;
    for (int i = 0, m = 0; m < count; ++i) {
        if (copy[i] == a) {
            list[m++] = (i%n_used) | ((i/n_used) << 16);
        }
    }
    for (int g = 0; g < groups[a]; ++g) {
        map[1 + 2*(first + g)] = a;
        map[2 + 2*(first + g)] = min(count - g*nv, nv);
    }
}

struct tb_args {
    const uint32_t * data;
    const uint32_t * y;
    const char     * ids;
    const int32_t  * index;
    const float    * scale;
    const uint32_t * codebook;
    float          * dst;
    const int32_t  * map;
    int64_t ids_token;              // bytes
    int64_t y_used, y_token;        // words
    int64_t d_used, d_token;        // floats
    int     n_rows, n_tiles, n_used, max_groups;
};

// a thread decodes a row, or every SPLIT-th tile of it, and multiplies it with up to NV vectors
template <int NV, int SPLIT, int PIECES = 1>
static __global__ void tb_mul(const tb_args p) {
    __shared__ uint32_t book[1024];
    __shared__ float    partial[SPLIT > 1 ? SPLIT*TB_ROWS*NV : 1];

    const int local = threadIdx.x;
    const int part  = local/TB_ROWS;
    const int wrow  = blockIdx.x*TB_ROWS + local%TB_ROWS;
    const bool valid = wrow < p.n_rows;
    const int row   = valid ? wrow : p.n_rows - 1;
    const int group = blockIdx.y;

    int     a;
    int     n = 1;
    uint32_t y_off[NV];
    int64_t d_off0 = 0;

    if (NV > 1) {
        if (group >= p.map[0]) {
            return;
        }
        a = p.map[1 + 2*group];
        n = p.map[2 + 2*group];
        const int32_t * list = p.map + 1 + 2*p.max_groups + group*NV;
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const uint32_t id = list[min(v, n - 1)];
            y_off[v] = (id >> 16)*p.y_token + (id & 0xFFFF)*p.y_used;
        }
    } else {
        const int token = group / p.n_used;
        const int used  = group - token*p.n_used;
        a = ((const int32_t *) (p.ids + token*p.ids_token))[used];
        y_off[0] = token*p.y_token + used*p.y_used;
        d_off0   = token*p.d_token + used*p.d_used;
    }

    for (int i = local; i < 1024; i += TB_ROWS*SPLIT) {
        book[i] = p.codebook[i];
    }
    __syncthreads();

    const int rate    = p.index[2*a + 1];
    const int n_words = (144*rate + 31) >> 5;
    const int lead    = (rate & 1)*16;

    const uint32_t * first = p.data + p.index[2*a] + (int64_t) (row/32)*p.n_tiles*32*n_words + row%32;

    float sum[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        sum[v] = 0.0f;
    }

    for (int piece = part; piece < p.n_tiles*PIECES; piece += SPLIT) {
        const int tile = piece/PIECES;
        const int t0   = (piece%PIECES)*(144/PIECES);
        const uint32_t * base = first + (int64_t) tile*32*n_words;
        int isum[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            isum[v] = 0;
        }

        // the last 3 words read; the first steps of an even rate wrap around to the end of the tile.
        // A later piece starts in the middle, more than 2 words in
        int end = lead + t0*rate;
        int k   = t0 == 0 ? 0 : (end - 1) >> 5;
        uint32_t w2 = __ldg(base + 32*(t0 == 0 ? n_words - 2 : k - 2));
        uint32_t w1 = __ldg(base + 32*(t0 == 0 ? n_words - 1 : k - 1));
        uint32_t w0 = __ldg(base + 32*k);

        for (int t = t0; t < t0 + 144/PIECES; t += TB_STEPS) {
            uint32_t w[TB_STEPS];
#pragma unroll
            for (int u = 0; u < TB_STEPS; u += 4) {
            // 4 steps take at most 32 bits, so at most one new word
            end += 4*rate;
            if (end > 32*(k + 1)) {
                ++k;
                w2 = w1;
                w1 = w0;
                w0 = __ldg(base + 32*k);
            }
            // the 64 bits before end
            const int      shift = 32*(k + 1) - end; // < 32
            const uint32_t lo = __funnelshift_r(w0, w1, shift);
            const uint32_t hi = __funnelshift_r(w1, w2, shift);

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t m = __funnelshift_r(lo, hi, (3 - i)*rate);
                m ^= (m >> 8) & 0xFF;
                m  = (m & 0xFFFF)*0x88B5u;
                m ^= (m >> 7) & 0x1FF;
                m  = (m & 0xFFFF)*0xDB2Du;
                m ^= (m >> 9) & 0x7F;

                const uint32_t c = book[m & 1023];
                // -c = ~c + 1 in the bytes with their sign bit set
                const uint32_t neg = (((m >> 10) & 15)*0x00204081u) & 0x01010101u;
                const uint32_t inv = __funnelshift_r(c, c, ((m >> 14) & 3)*8) ^ ((neg << 8) - neg);

                if (NV == 1) {
                    const int y = (int) __ldg(p.y + y_off[0] + TB_HEAD + tile*144 + t + u + i);
                    isum[0] = tb_dp4a((int) inv, y, isum[0]);
                    isum[0] = tb_dp4a((int) neg, y, isum[0]);
                } else {
                    // add the 1 without a carry into the next byte
                    w[u + i] = ((inv & 0x7F7F7F7Fu) + neg) ^ (inv & 0x80808080u);
                }
            }
            }
            if (NV > 1) {
#pragma unroll
                for (int bl = 0; bl < NV; bl += TB_BLOCK) {
                    if (bl >= n) {
                        continue;
                    }
#pragma unroll
                    for (int v = bl; v < bl + TB_BLOCK; ++v) {
#pragma unroll
                        for (int u = 0; u < TB_STEPS; u += 4) {
                            const uint4 y = __ldg((const uint4 *) (p.y + y_off[v] + TB_HEAD + tile*144 + t + u));
                            isum[v] = tb_dp4a((int) w[u + 0], (int) y.x, isum[v]);
                            isum[v] = tb_dp4a((int) w[u + 1], (int) y.y, isum[v]);
                            isum[v] = tb_dp4a((int) w[u + 2], (int) y.z, isum[v]);
                            isum[v] = tb_dp4a((int) w[u + 3], (int) y.w, isum[v]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            sum[v] += (float) isum[v]*__uint_as_float(p.y[y_off[v] + tile]);
        }
    }

    if (SPLIT > 1) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            partial[v*SPLIT*TB_ROWS + local] = sum[v];
        }
        __syncthreads();
        if (part > 0) {
            return;
        }
#pragma unroll
        for (int i = 1; i < SPLIT; ++i) {
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                sum[v] += partial[v*SPLIT*TB_ROWS + i*TB_ROWS + local];
            }
        }
    }

    if (!valid) {
        return;
    }
    const float scale = p.scale[(int64_t) a*p.n_rows + row];
    if (NV == 1) {
        p.dst[d_off0 + row] = sum[0]*scale;
        return;
    }
    const int32_t * list = p.map + 1 + 2*p.max_groups + group*NV;
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (v < n) {
            const uint32_t id = list[v];
            p.dst[(id >> 16)*p.d_token + (id & 0xFFFF)*p.d_used + row] = sum[v]*scale;
        }
    }
}

bool ggml_cuda_mul_mat_id_tb_supported(const ggml_tensor * op) {
    const ggml_tensor * b   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    return (b->ne[0] == 576 || b->ne[0] == 1152 || b->ne[0] == 2304) && op->src[7]->ne[0] == TB_NQ &&
        ids->nb[0] == sizeof(int32_t) && ids->ne[0] < 65536 && ids->ne[1] < 65536 &&
        op->src[3]->ne[1] <= TB_EXPERTS_MAX && ggml_nelements(ids) <= TB_IDS_MAX;
}

template <int NV, int SPLIT, int PIECES = 1>
static void tb_launch(ggml_backend_cuda_context & ctx, const tb_args & args, int n_groups) {
    const dim3 grid((args.n_rows + TB_ROWS - 1)/TB_ROWS, n_groups, 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(TB_ROWS*SPLIT, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch((tb_mul<NV, SPLIT, PIECES>), params, args);
}

void ggml_cuda_op_mul_mat_id_tb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * data     = dst->src[0];
    const ggml_tensor * b        = dst->src[1];
    const ggml_tensor * ids      = dst->src[2];
    const ggml_tensor * index    = dst->src[3];
    const ggml_tensor * scale    = dst->src[4];
    const ggml_tensor * codebook = dst->src[5];
    const ggml_tensor * rot_sign = dst->src[6];
    const ggml_tensor * rot_q    = dst->src[7];

    const int n_as     = (int) index->ne[1];
    const int n_used   = (int) ids->ne[0];
    const int n_tokens = (int) ids->ne[1];
    const int n_cols   = (int) b->ne[0];
    const int n_b      = (int) b->ne[1];
    const int n_tiles  = n_cols/576;

    const int    y_stride = TB_HEAD + n_cols/4;
    const size_t n_vecs   = (size_t) n_b*n_tokens;

    ggml_cuda_pool_alloc<uint32_t> y(ctx.pool(), n_vecs*y_stride);
    {
        const float norm = 1.0f/sqrtf((float) (n_cols/TB_NQ));
        const dim3 grid((unsigned) n_vecs, 1, 1);
        const ggml_cuda_kernel_launch_params params(grid, dim3(256, 1, 1), 0, ctx.stream());
        const float * in = (const float *) b->data;
        const int64_t b_used  = b->nb[1]/sizeof(float);
        const int64_t b_token = b->nb[2]/sizeof(float);
        if (n_cols == 576) {
            ggml_cuda_kernel_launch(tb_rotate<576, TB_NQ, 576, TB_HEAD>,  params, in, b_used, b_token, n_b, (const float *) rot_sign->data, (const float *) rot_q->data, norm, y.get(), y_stride);
        } else if (n_cols == 1152) {
            ggml_cuda_kernel_launch(tb_rotate<1152, TB_NQ, 576, TB_HEAD>, params, in, b_used, b_token, n_b, (const float *) rot_sign->data, (const float *) rot_q->data, norm, y.get(), y_stride);
        } else {
            ggml_cuda_kernel_launch(tb_rotate<2304, TB_NQ, 576, TB_HEAD>, params, in, b_used, b_token, n_b, (const float *) rot_sign->data, (const float *) rot_q->data, norm, y.get(), y_stride);
        }
    }

    tb_args args = {};
    args.data      = (const uint32_t *) data->data;
    args.y         = y.get();
    args.ids       = (const char *) ids->data;
    args.index     = (const int32_t *) index->data;
    args.scale     = (const float *) scale->data;
    args.codebook  = (const uint32_t *) codebook->data;
    args.dst       = (float *) dst->data;
    args.ids_token = ids->nb[1];
    args.y_used    = n_b == 1 ? 0 : y_stride;
    args.y_token   = (int64_t) n_b*y_stride;
    args.d_used    = dst->nb[1]/sizeof(float);
    args.d_token   = dst->nb[2]/sizeof(float);
    args.n_rows    = (int) dst->ne[0];
    args.n_tiles   = n_tiles;
    args.n_used    = n_used;

    const int total = n_used*n_tokens;
    if (n_tokens == 1) {
        // the threads mostly wait for the matrix data, so the tiles of a row are read in parallel
        if (n_tiles == 4) {
            tb_launch<1, 8, 2>(ctx, args, total);
        } else if (n_tiles == 2) {
            tb_launch<1, 4, 2>(ctx, args, total);
        } else {
            tb_launch<1, 2, 2>(ctx, args, total);
        }
        return;
    }

    const int nv = n_tokens <= 32 ? 8 : 32;
    const int max_groups = total <= n_as ? total : n_as + (total - n_as)/nv;

    ggml_cuda_pool_alloc<int32_t> map(ctx.pool(), 1 + (size_t) max_groups*(2 + nv));
    const ggml_cuda_kernel_launch_params params(dim3(1, 1, 1), dim3(n_as, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(tb_group, params, args.ids, args.ids_token, n_used, n_tokens, nv, map.get(), max_groups);

    args.map        = map.get();
    args.max_groups = max_groups;
    if (nv == 8) {
        tb_launch<8, 1>(ctx, args, max_groups);
    } else {
        tb_launch<32, 1>(ctx, args, max_groups);
    }
}
