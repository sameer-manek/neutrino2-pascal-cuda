# neutrino2-cuda

Runs Fermion's Neutrino-2 on older NVIDIA cards with CUDA. Written for Pascal and only tested on a GTX 1080 Ti (11 GB).
It is llama.cpp v1.1.1 (pinned commit) plus the patches and kernels in this folder.

## Use

Needs CUDA 12 (13 dropped Pascal), gcc-13/g++-13, cmake, ninja and git; for the converter also uv and bubblewrap.

    ./setup.sh              # fetch llama.cpp, apply this project, build into build/
    ./setup.sh --converter  # the same, plus the Python environment of the converter
    ./convert.sh model      # download, check and convert the weights to ~/.fermion/models
    ./convert.sh draft      # the same for the draft head, used for speculative decoding
    ./serve.sh start        # http://127.0.0.1:8090, OpenAI compatible; ./serve.sh stop
    ./test.sh               # every kernel against the CPU reference
    ./test.sh bench         # speed, with the server stopped
    python3 stress.py       # long prompt and parallel requests, with the server running

`PORT`, `CTX`, `DRAFT`, `P_MIN` and `KV` change the server's defaults. `CUDA_ARCH` is the target of the build (61: Pascal).

## Layout

- `cuda/`: the kernels. `mul-mat-id-tb` multiplies by the trellis-coded experts, `inkling2-nf` has the attention
  matrices and the other operations of the model, `tb-common.cuh` what they share.
- `patches/1-ops.patch`: the operations in ggml, their CPU reference and their tests.
- `patches/2-model.patch`: the model, the draft head and the loader.
- `patches/3-cuda-dispatch.patch`: hooks the kernels into llama.cpp's CUDA backend.
- `patches/4-draft-confidence.patch`: ends a draft early when its own probabilities say it will be rejected.
- `patches/5-draft-rollback.patch`: fixes a crash of llama.cpp with parallel requests and drafting, "failed to remove sequence".
- `convert.py`, `FORMAT.md`: the converter and the GGUF layout.

Edit `cuda/` and `patches/`, not `build/llama.cpp`: setup.sh resets that tree every time.

## Speed on Pascal

GTX 1080 Ti at 150 W, `./test.sh bench`: 715 tok/s for a prompt of 512 tokens, 46 tok/s generated without drafting.

What mattered, measured with small benchmarks of single kernels:

- Pack the vectors of a batch into shared memory. Read directly, each misses the L1 cache every few steps (2x).
- 16-bit multiplications are one instruction, 32-bit ones three, and shifts run at half rate. The compiler undoes the
  cheap forms, so `tb_decoder` pins them with inline PTX.
- llama.cpp has no CUDA graphs on Pascal and small launches leave most of the GPU idle: `ggml_cuda_inkling2_batch`
  runs independent nodes of the same op in one launch, with the same results.
- Fixed draft lengths suit either code or prose. Fermion's DSpark head has no confidence head, `P_MIN` uses the
  probabilities of the draft in its place, after the confidence scheduling of DeepSeek's DSpark.

## KV cache

llama.cpp rotates keys and values with a Hadamard matrix before it quantizes them, the idea of PolarQuant and TurboQuant.
Compared to f16 on 10k predicted tokens (contexts of 4096). Sizes are for a context of 65536:

| `KV` | cache | KL divergence | without rotation | same top token |
|---|---|---|---|---|
| `f16` | 2768 MiB | 0.0031 (other batch size) | | 98.0% |
| `q8_0` (default) | 1470 MiB | 0.0035 | 0.0036 | 98.0% |
| `q4_0` | 778 MiB | 0.0106 | 0.0202 | 96.5% |

Generation is 3 to 7% slower than with f16. Scales with the least squared error made little difference for q4_0 (0.0100).

## Origin and trust

- The kernels in `cuda/` were written for this project, based on the CPU reference and the design of the port named below.
- `patches/1-ops.patch`, `patches/2-model.patch`, `convert.py` and `FORMAT.md` derive from danslo/neutrino2-vulkan at
  b2f7331 (MIT, see LICENSE). They were reviewed and are kept here; nothing is downloaded from that repository.
- The converter needs closed binaries from Fermion's Python package. `convert.sh` runs it without network or home
  directory. The server does not use them.
- The loader does not check every bound of a GGUF file: only load files you converted yourself.
