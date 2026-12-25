// CUDA version of GGML_OP_MUL_MAT_ID_TB for GPUs with dp4a (sm_61 and later).
// The CPU version in ggml-cpu/ops.cpp describes the layout and is the reference.
#include "mul-mat-id-tb.cuh"
#include "tb-common.cuh"

#define TB_HEAD  16   // words for the scales of the tiles of a rotated vector
#define TB_NQ    9
#define TB_EXPERTS_MAX 1024
#define TB_IDS_MAX     8192 // ids of one call, they are sorted in shared memory
#define TB_TILES_MAX   4
#define TB_STEPS 8    // steps of the decoder between the dot products of a batch, a multiple of 4
#define TB_CHUNK 72   // steps of the vectors of a batch that are packed into shared memory at a time
#define TB_BOOK  1024 // words of the codebook, in shared memory the 16 sign masks follow

// put the vectors of each expert into groups of at most nv. map: [n_groups], then (expert, size) per group,
// then nv entries (used | token << 16) per group. One block, with at least a thread per expert. The order of the
// vectors in the groups of an expert varies, no result depends on it
static __global__ void tb_group(const char * ids, const int64_t ids_token, const int n_used, const int n_tokens,
        const int n_as, const int nv, int32_t * map, const int max_groups) {
    __shared__ uint16_t expert[TB_IDS_MAX];
    __shared__ uint16_t place[TB_IDS_MAX]; // among the vectors of the expert
    __shared__ int32_t  count[TB_EXPERTS_MAX];
    __shared__ int32_t  first[TB_EXPERTS_MAX];
    const int id    = threadIdx.x;
    const int total = n_used*n_tokens;

    if (id < n_as) {
        count[id] = 0;
    }
    __syncthreads();
    for (int i = id; i < total; i += blockDim.x) {
        const int a = ((const int32_t *) (ids + (i/n_used)*ids_token))[i%n_used];
        expert[i] = a;
        place[i]  = atomicAdd(&count[a], 1);
    }
    __syncthreads();

    if (id < n_as) {
        int f = 0;
        for (int e = 0; e < id; ++e) {
            f += (count[e] + nv - 1)/nv;
        }
        first[id] = f;
        const int n = (count[id] + nv - 1)/nv;
        for (int g = 0; g < n; ++g) {
            map[1 + 2*(f + g)] = id;
            map[2 + 2*(f + g)] = min(count[id] - g*nv, nv);
        }
        if (id == n_as - 1) {
            map[0] = f + n;
        }
    }
    __syncthreads();
    for (int i = id; i < total; i += blockDim.x) {
        map[1 + 2*max_groups + first[expert[i]]*nv + place[i]] = (i%n_used) | ((i/n_used) << 16);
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

// The decoder. The arithmetic runs at full rate on Pascal, shifts at half of it and a 32-bit multiplication takes 3
// instructions, so the helpers pin the cheap forms: the compiler otherwise turns them back into wide multiplications.

// 16 x 16 bits
static __device__ __forceinline__ uint32_t tb_mul16(uint32_t a, uint32_t k) {
    uint32_t r;
    asm("{ .reg .u16 t; .reg .u16 c; cvt.u16.u32 t, %1; cvt.u16.u32 c, %2; mul.wide.u16 %0, t, c; }" : "=r"(r) : "r"(a), "r"(k));
    return r;
}

template <int POS, int LEN>
static __device__ __forceinline__ uint32_t tb_bits(uint32_t a) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "n"(POS), "n"(LEN));
    return r;
}

// word x of a table in shared memory, x < 65536
static __device__ __forceinline__ uint32_t tb_word(uint32_t x, uint32_t table) {
    uint32_t r;
    asm volatile("{ .reg .u16 t; .reg .u32 p; cvt.u16.u32 t, %1; mad.wide.u16 p, t, 4, %2; ld.shared.b32 %0, [p]; }" : "=r"(r) : "r"(x), "r"(table));
    return r;
}

// the word at an offset in bytes
static __device__ __forceinline__ uint32_t tb_byte(uint32_t offset, uint32_t table) {
    uint32_t r;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r) : "r"(offset + table));
    return r;
}

// fill the codebook and the masks, 0xFF in the bytes with their sign bit set
static __device__ __forceinline__ void tb_load_book(uint32_t * book, const uint32_t * codebook) {
    for (int i = threadIdx.x; i < TB_BOOK; i += blockDim.x) {
        book[i] = __ldg(codebook + i);
    }
    if (threadIdx.x < 16) {
        book[TB_BOOK + threadIdx.x] = ((threadIdx.x*0x00204081u) & 0x01010101u)*255;
    }
}

struct tb_decoder {
    const uint32_t * next;
    uint32_t w0, w1, w2;
    int      rate, shift;

    // start at step t0 of the tile at base, 0 or more than 2 words in.
    // The first steps of an even rate wrap around to the end of the tile
    __device__ __forceinline__ void start(const uint32_t * base, int rate_, int t0) {
        rate = rate_;
        const int n_words = (144*rate + 31) >> 5;
        const int end     = (rate & 1)*16 + t0*rate;
        const int k       = t0 == 0 ? 0 : (end - 1) >> 5;
        w2    = __ldg(base + 32*(t0 == 0 ? n_words - 2 : k - 2));
        w1    = __ldg(base + 32*(t0 == 0 ? n_words - 1 : k - 1));
        w0    = __ldg(base + 32*k);
        next  = base + 32*(k + 1);
        shift = 32*(k + 1) - end;
    }

    // 4 steps: the values c ^ s, where the bytes of s are -1 for the negated values and 0 for the others.
    // The value is (c ^ s) - s
    __device__ __forceinline__ void read(uint32_t book, uint32_t * x, uint32_t * s) {
        // they take at most 32 bits, so at most one new word
        shift -= 4*rate;
        if (shift < 0) {
            shift += 32;
            w2 = w1;
            w1 = w0;
            w0 = __ldg(next);
            next += 32;
        }
        const uint32_t lo = __funnelshift_r(w0, w1, shift);
        const uint32_t hi = __funnelshift_r(w1, w2, shift);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t m = i == 3 ? lo : __funnelshift_r(lo, hi, (3 - i)*rate);
            m = tb_mul16(m ^ tb_bits<8, 8>(m), 0x88B5u);
            m = tb_mul16(m ^ tb_bits<7, 9>(m), 0xDB2Du);
            const uint32_t c = tb_word((tb_bits<9, 7>(m) ^ m) & 1023, book);
            s[i] = tb_byte((m >> 8) & 0x3C, book + 4*TB_BOOK);
            x[i] = __funnelshift_r(c, c, (m >> 11) & 0x18) ^ s[i];
        }
    }
};

// one vector per block. A thread takes every SPLIT-th piece of a row, PIECES per tile
template <int ROWS, int SPLIT, int PIECES>
static __global__ void tb_mul_one(const tb_args p) {
    constexpr int STEPS = 144/PIECES;
    __shared__ uint32_t book[TB_BOOK + 16];
    __shared__ float    partial[SPLIT*ROWS];

    const int local = threadIdx.x;
    const int part  = local/ROWS;
    const int wrow  = blockIdx.x*ROWS + local%ROWS;
    const int row   = min(wrow, p.n_rows - 1);
    const int token = blockIdx.y/p.n_used;
    const int used  = blockIdx.y - token*p.n_used;
    const int a     = ((const int32_t *) (p.ids + token*p.ids_token))[used];

    tb_load_book(book, p.codebook);
    const uint32_t bk = (uint32_t) __cvta_generic_to_shared(book);

    const uint32_t * y       = p.y + token*p.y_token + used*p.y_used;
    const int        rate    = __ldg(p.index + 2*a + 1);
    const int        n_words = (144*rate + 31) >> 5;
    const uint32_t * first   = p.data + __ldg(p.index + 2*a) + (int64_t) (row/32)*p.n_tiles*32*n_words + row%32;
    __syncthreads();

    float sum = 0.0f;
    for (int piece = part; piece < p.n_tiles*PIECES; piece += SPLIT) {
        const int tile = piece/PIECES;
        const int t0   = (piece%PIECES)*STEPS;
        const uint4 * yp = (const uint4 *) (y + TB_HEAD + tile*144 + t0);
        tb_decoder dec;
        dec.start(first + tile*32*n_words, rate, t0);

        int isum = 0;
        int ineg = 0;
        for (int t = 0; t < STEPS; t += 4) {
            uint32_t x[4], s[4];
            const uint4 v = __ldg(yp++);
            dec.read(bk, x, s);
            const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                isum = tb_dp4a((int) x[i], (int) w[i], isum);
                ineg = tb_dp4a((int) s[i], (int) w[i], ineg);
            }
        }
        sum += (float) (isum - ineg)*__uint_as_float(__ldg(y + tile));
    }
    partial[local] = sum;
    __syncthreads();
    if (part > 0 || wrow >= p.n_rows) {
        return;
    }
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) {
        sum += partial[i*ROWS + local];
    }
    p.dst[token*p.d_token + used*p.d_used + row] = sum*__ldg(p.scale + (int64_t) a*p.n_rows + row);
}

// a group of up to NV vectors of an expert per block, a thread takes a row. The vectors are packed into shared memory
// in chunks: read directly, each would miss the L1 cache every few steps. BLOCK vectors are skipped together when unused
template <int ROWS, int NV, int BLOCK>
static __global__ void tb_mul(const tb_args p) {
    __shared__ uint32_t book[TB_BOOK + 16];
    __shared__ uint32_t s_y[TB_CHUNK*NV]; // [step][vector]
    __shared__ uint32_t s_off[NV];
    __shared__ float    s_scale[TB_TILES_MAX][NV];

    const int group = blockIdx.y;
    if (group >= p.map[0]) {
        return;
    }
    const int local = threadIdx.x;
    const int wrow  = blockIdx.x*ROWS + local;
    const int row   = min(wrow, p.n_rows - 1);
    const int a     = p.map[1 + 2*group];
    const int n     = p.map[2 + 2*group];
    const int32_t * list = p.map + 1 + 2*p.max_groups + group*NV;

    if (local < n) {
        const uint32_t id  = list[local];
        const uint32_t off = (id >> 16)*p.y_token + (id & 0xFFFF)*p.y_used;
        s_off[local] = off + TB_HEAD;
        for (int tile = 0; tile < p.n_tiles; ++tile) {
            s_scale[tile][local] = __uint_as_float(p.y[off + tile]);
        }
    } else if (local < NV) {
        for (int tile = 0; tile < p.n_tiles; ++tile) {
            s_scale[tile][local] = 0.0f;
        }
    }
    tb_load_book(book, p.codebook);
    const uint32_t bk = (uint32_t) __cvta_generic_to_shared(book);

    const int        rate    = __ldg(p.index + 2*a + 1);
    const int        n_words = (144*rate + 31) >> 5;
    const uint32_t * first   = p.data + __ldg(p.index + 2*a) + (int64_t) (row/32)*p.n_tiles*32*n_words + row%32;

    float sum[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        sum[v] = 0.0f;
    }

    for (int tile = 0; tile < p.n_tiles; ++tile) {
        tb_decoder dec;
        dec.start(first + tile*32*n_words, rate, 0);
        int isum[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            isum[v] = 0;
        }

        for (int t0 = 0; t0 < 144; t0 += TB_CHUNK) {
            __syncthreads();
            for (int i = local; i < n*(TB_CHUNK/4); i += ROWS) {
                const int   v = i/(TB_CHUNK/4);
                const int   c = i%(TB_CHUNK/4);
                const uint4 y = __ldg((const uint4 *) (p.y + s_off[v] + tile*144 + t0) + c);
                s_y[(4*c + 0)*NV + v] = y.x;
                s_y[(4*c + 1)*NV + v] = y.y;
                s_y[(4*c + 2)*NV + v] = y.z;
                s_y[(4*c + 3)*NV + v] = y.w;
            }
            __syncthreads();

            for (int t = 0; t < TB_CHUNK; t += TB_STEPS) {
                uint32_t w[TB_STEPS];
#pragma unroll
                for (int u = 0; u < TB_STEPS; u += 4) {
                    uint32_t x[4], s[4];
                    dec.read(bk, x, s);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        // add the 1 without a carry into the next byte
                        w[u + i] = ((x[i] & 0x7F7F7F7Fu) + (s[i] & 0x01010101u)) ^ (x[i] & 0x80808080u);
                    }
                }
#pragma unroll
                for (int bl = 0; bl < NV; bl += BLOCK) {
                    if (bl >= n) {
                        break;
                    }
#pragma unroll
                    for (int u = 0; u < TB_STEPS; ++u) {
#pragma unroll
                        for (int v = bl; v < bl + BLOCK; ++v) {
                            isum[v] = tb_dp4a((int) w[u], (int) s_y[(t + u)*NV + v], isum[v]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            sum[v] += (float) isum[v]*s_scale[tile][v];
        }
    }

    if (wrow >= p.n_rows) {
        return;
    }
    const float scale = __ldg(p.scale + (int64_t) a*p.n_rows + row);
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

#define TB_LAUNCH(kernel, rows, threads, n_groups)                                                        \
    do {                                                                                                   \
        const dim3 grid((args.n_rows + (rows) - 1)/(rows), n_groups, 1);                                   \
        const ggml_cuda_kernel_launch_params params(grid, dim3(threads, 1, 1), 0, ctx.stream());           \
        ggml_cuda_kernel_launch(kernel, params, args);                                                     \
    } while (0)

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
        tb_rotate_batch rot = {};
        rot.a[0]     = { (const float *) b->data, (const float *) rot_sign->data, (const float *) rot_q->data, y.get() };
        rot.b_used   = b->nb[1]/sizeof(float);
        rot.b_token  = b->nb[2]/sizeof(float);
        rot.n_b      = n_b;
        rot.y_stride = y_stride;
        rot.norm     = 1.0f/sqrtf((float) (n_cols/TB_NQ));
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) n_vecs, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        if (n_cols == 576) {
            ggml_cuda_kernel_launch(tb_rotate<576, TB_NQ, 576, TB_HEAD>, params, rot);
        } else if (n_cols == 1152) {
            ggml_cuda_kernel_launch(tb_rotate<1152, TB_NQ, 576, TB_HEAD>, params, rot);
        } else {
            ggml_cuda_kernel_launch(tb_rotate<2304, TB_NQ, 576, TB_HEAD>, params, rot);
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
        if (n_tiles == 4) {
            TB_LAUNCH((tb_mul_one<32, 8, 2>), 32, 32*8, total);
        } else if (n_tiles == 2) {
            TB_LAUNCH((tb_mul_one<64, 4, 2>), 64, 64*4, total);
        } else {
            TB_LAUNCH((tb_mul_one<64, 2, 2>), 64, 64*2, total);
        }
        return;
    }

    // few tokens rarely share an expert
    const int nv = n_tokens <= 4 ? 2 : n_tokens <= 16 ? 4 : n_tokens <= 32 ? 8 : 32;
    const int max_groups = total <= n_as ? total : n_as + (total - n_as)/nv;

    ggml_cuda_pool_alloc<int32_t> map(ctx.pool(), 1 + (size_t) max_groups*(2 + nv));
    const int n_threads = std::min(std::max(n_as, 256), TB_EXPERTS_MAX);
    const ggml_cuda_kernel_launch_params params(dim3(1, 1, 1), dim3(n_threads, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(tb_group, params, args.ids, args.ids_token, n_used, n_tokens, n_as, nv, map.get(), max_groups);

    args.map        = map.get();
    args.max_groups = max_groups;
    if (nv == 2) {
        TB_LAUNCH((tb_mul<64, 2, 1>), 64, 64, max_groups);
    } else if (nv == 4) {
        TB_LAUNCH((tb_mul<128, 4, 1>), 128, 128, max_groups);
    } else if (nv == 8) {
        TB_LAUNCH((tb_mul<128, 8, 2>), 128, 128, max_groups);
    } else {
        TB_LAUNCH((tb_mul<256, 32, 4>), 256, 256, max_groups);
    }
}
