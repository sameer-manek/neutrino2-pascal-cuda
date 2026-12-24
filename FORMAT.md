# Neutrino-2 server weight format

Notes on `neutrino-2-server.weights` (4,795,427,584 bytes), worked out from its manifest and by comparing
decoded tensors with Fermion's own loader. `convert_neutrino2_to_gguf.py --verify` repeats that comparison.

## Container

| Offset | Size | Content |
|---|---|---|
| 0 | 8 | magic `FERMV510` |
| 8 | 4 | u32 LE, length N of the compressed manifest |
| 12 | 32 | SHA-256 of the compressed manifest |
| 44 | N | zlib stream: JSON manifest |
| 272736 | | tensor data, back to back in manifest order, no padding |

Each manifest entry is `[[scope, name, kind, dtype, shape], bytes, sha256]`. `const` entries hold their value in
the shape field and take no space.

The model is Inkling-2-Mini: 24 layers of weights, layers 6-17 run three times, 128 experts with 8 active. Tensor
order inside each matrix equals llama.cpp's: gate rows before up rows, cross-pass queries as q, k, v, ffn.

## Experts: trellis code, 1 to 2 bits per weight

Scopes `L00` to `L23`; `gu` is gate+up (2304 x 2304 per expert), `dn` is down (2304 x 1152).

- `rates[128]`: the rate r of each expert, 4 to 8 bits per 4 weights. The average is 1.34 bits per weight.
- `p_r4` to `p_r8`: the tiles, grouped by rate, then by expert number, then row-major.
- `alpha[128, 2304]`: one f16 scale per output row.

A tile is 576 consecutive weights of a row in 18*r bytes: 144 steps of r bits, 4 weights per step. The tile is a
circular bit string, most significant bit first. The state of step t is the 16 bits ending at bit (t+1)*r, so step
0 wraps around to the end of the tile.

The state selects 4 weights from a 65536 x 4 codebook, which follows from a table of 1024 entries. Scramble the state,
with all arithmetic in 16 bits:

    m = state
    m ^= m >> 8;  m *= 0x88B5
    m ^= m >> 7;  m *= 0xDB2D
    m ^= m >> 9

Then:

- bits 0-9 pick one of 1024 entries of `lut/exp_lut_i8` (4 signed bytes, divide by 36)
- bits 14-15 rotate the 4 values left by that count
- bits 10-13 then flip the sign of output 0 to 3

Multiply by `alpha` of the row to get the weight in rotated space.

## Rotation

Matrices are stored as W R, with R = diag(s) (Q^T kron H): s is a vector of signs, Q a small orthogonal matrix and
H the normalized Sylvester-Hadamard matrix. So either W = stored R^T, or rotate the input: W x = stored (R^T x).

| Matrix | n | Q | H |
|---|---|---|---|
| gu | 2304 | 9 | 256 |
| dn | 1152 | 9 | 128 |
| attention, input 2304 | 2304 | 9 | 256 |
| attention output | 3072 | 3 | 1024 |
| embed, head | 2304 | 9 | 256 |

s and Q differ per layer and per input: the q, k, v, gate and relative-position matrices of a layer share one.

## Attention

Scopes `L{n}.self_attn.*`: `bits`-wide codes, packed least significant bit first, index normal-float centroids.
`sc[rows, cols/gsize]` holds an f16 scale per group. Then undo the rotation. Matrices with `eora_A` and `eora_B` get
A @ B added after that.

## Vocabulary

`embed` and `head` are one blob each: a 2-bit tier per token for the first 200,000 tokens, 4-bit codes, their
scales, 3-bit codes, their scales, trellis tiles (`tail_r`, codebook `vocab_lut_i8`), one scale per row, and BF16
rows for the last 58 tokens. All but the BF16 rows are rotated.

## Everything else

`side` entries are plain BF16 or F32 (`native`), or 8-bit with one scale per 64 weights (`q8_g64`).

## The packed GGUF

Architecture `inkling2_loop`, but each `blk.N.ffn_{gate_up,down}_exps.weight` is replaced by the tensors below, so
unmodified llama.cpp stops at the missing tensor. `patches/1-ops.patch` adds the operation that reads
them, `ggml_mul_mat_id_tb`, for the CPU; `cuda/` has the CUDA version.

| Suffix | Type | Content |
|---|---|---|
| `tb_data` | I32 | the tiles of all experts, realigned |
| `tb_index` | I32 [128, 2] | first word in `tb_data` and rate, per expert |
| `tb_scale` | F32 [128, 2304] | `alpha` / 36 |
| `tb_rot_sign`, `tb_rot_q` | F32 | s and Q |

plus one `trellis_codebook`, I32 [1024]: `exp_lut_i8` with the 4 values of an entry in one word.

The bits of a tile are Fermion's, in a layout that suits a GPU:

- A tile is a sequence of 32-bit words, first bit in the most significant position. A tile of an odd rate is half a
  word short, so its last 16 bits are repeated in front. That makes 18, 23, 27, 32 or 36 words for rate 4 to 8.
- The words of 32 consecutive rows are interleaved, so threads that decode neighbouring rows read adjacent memory.
  Timed on its own on a Radeon 8060S, the operation takes less than half the time this way for a single token.

The GPU kernels rotate the input and quantize it to int8 with one scale per tile (`tb_rotate in cuda/tb-common.cuh`), then
decode and multiply (`mul_mat_id_tb.comp`). For a batch, tokens are grouped by expert, so that a decoded row is used
for up to 32 of them.

### Attention

The model code reads the attention matrices in their own 4 or 5 bits. `blk.N.attn_*.weight` becomes:

| Tensor | Type | Content |
|---|---|---|
| `blk.N.attn_*.nf_data` | I32 [rows/32, cols/group, 16 + group * bits] | scales and codes |
| `blk.N.attn_{q,output}.nf_rot_sign`, `nf_rot_q` | F32 | s and Q; q, k, v, gate and relative position share those of `attn_q` |
| `blk.N.attn_{q,output}.corr_{a,b}` | F16 | A and B of the low-rank correction |
| `nf_table` | I32 [1347] | the centroids of each pair of codes as int8, and a factor per code size |

For 32 rows and a group of columns, `nf_data` has the 32 f16 scales and then the codes, which are Fermion's bits: 32
codes of a row fill 3, 4 or 5 words, and the words of the 32 rows are interleaved. Only the centroids are rounded, by at
most 0.4% of the largest one. `ggml_inkling2_rot` rotates and quantizes the vectors, with one scale per 128 values, and
`ggml_inkling2_nf` multiplies.

### Output table

`output.weight` becomes `output.nf_q4` and `nf_q3` (like `nf_data`), `nf_tail*` (the trellis-coded rows, like one
expert), `rest` (the BF16 rows, as F32) and `nf_pos`, the row of each token in these four parts together.

### Other tensors

- The `q8_g64` matrices are stored as Q8_0, with each scale twice. Nothing is lost.
- The token embeddings are un-rotated and stored as Q8_0.
- Files from before this layout, with Q8_0 attention and output tensors, still work.

## The draft head

`neutrino-2-draft-server.weights` has a magic of `FERMSPC1` and a manifest like that of the main weights. The matrices
have 4-bit codes with normal-float centroids and a scale per 128 columns, without a rotation. The head is a transformer
of 3 layers that works on four states of the model per token: the output of the loop after each pass, and the output of
the last norm.

- Context: each layer normalizes the four states, adds them up with a weight per state and channel, normalizes again, and
  projects the sum to its keys and values. Layers 1 and 3 see the last 1024 tokens, layer 2 the last 8192.
- Input of a step: the normalized embedding of the last token plus `step_bias`, plus a state times a gate. In the first
  step, the state is a mix of the four states of the last context token. After that, it is the normalized output of the
  step before.
- The embedding and output tables are the model's own, limited to the 32,826 tokens of the 4-bit tier and the special ones.
  They cover 97% of the tokens in a test text, the others are never guessed.

The GGUF has architecture `dflash`, which llama.cpp uses for such heads, with these additions of
`patches/2-model.patch`:

| Name | Content |
|---|---|
| `blk.N.ctx_mix`, `markov_ctx_mix` | weights of the four states per channel, with the scales of the first norm merged in |
| `rec_norm` | norm of the state that a step hands to the next one, times its gate |
| `token_embd_norm.bias` | `step_bias` |
| `draft_embd` | embeddings of the tokens in `d2t`, so that a step does not have to wait for the CPU |
| `dflash.attention.sliding_window_global` | the window of layer 2 |

The original also estimates how likely a guess is right, from inputs that Fermion's PyTorch code does not use. That part
is left out.
