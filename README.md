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

`PORT`, `CTX` and `DRAFT` change the server's defaults. `CUDA_ARCH` is the target of the build (61: Pascal).

## Layout

- `cuda/`: the kernels. `mul-mat-id-tb` multiplies by the trellis-coded experts, `inkling2-nf` has the attention
  matrices and the other operations of the model, `tb-common.cuh` what they share.
- `patches/1-ops.patch`: the operations in ggml, their CPU reference and their tests.
- `patches/2-model.patch`: the model, the draft head and the loader.
- `patches/3-cuda-dispatch.patch`: hooks the kernels into llama.cpp's CUDA backend.
- `convert.py`, `FORMAT.md`: the converter and the GGUF layout.

Edit `cuda/` and `patches/`, not `build/llama.cpp`: setup.sh resets that tree every time.

## Origin and trust

- The kernels in `cuda/` were written for this project, based on the CPU reference and the design of the port named below.
- `patches/1-ops.patch`, `patches/2-model.patch`, `convert.py` and `FORMAT.md` derive from danslo/neutrino2-vulkan at
  b2f7331 (MIT, see LICENSE). They were reviewed and are kept here; nothing is downloaded from that repository.
- The converter needs closed binaries from Fermion's Python package. `convert.sh` runs it without network or home
  directory. The server does not use them.
- The loader does not check every bound of a GGUF file: only load files you converted yourself.
