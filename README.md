# neutrino2-pascal-cuda

![Neutrino-2 on a GTX 1080 Ti: 24 layers of weights, of which the middle 12 run three times. 50 to 70 tokens per second with drafting, 128k tokens of context, 9 GB of GPU memory, 150 W power cap.](docs/overview.svg)

Runs [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2), a language model by Fermion Research, on old NVIDIA
cards that it does not officially support. It was written for Pascal, the GTX 10 series of 2016, and gives you a local
server with an OpenAI-compatible API.

On a GTX 1080 Ti (11 GB) **capped at 150 W** instead of the usual 250 W, it writes 46 tokens per second. With drafting that
becomes about 50 for prose and 60 to 70 for code. It has a context of 128k tokens.

> Unofficial: this project is not made or endorsed by Fermion Research. Powered by Neutrino, Fermion Research.
> The model has its own license, see [License](#license).

## How it works

Neutrino-2 is small on disk because its weights are heavily compressed, to 1.34 bits per weight on average for the
experts. A GPU has to decode them while it computes, and stock llama.cpp cannot read this format.

This project is [llama.cpp](https://github.com/ggml-org/llama.cpp) v1.1.1 (a pinned commit), five patches, and CUDA kernels
that decode the weights on the fly. The model is Inkling-2-Mini inside: 24 layers of weights, of which the middle 12 run
three times, so every token passes through 48 layers. All three passes always run here; nothing is skipped to gain speed.

## Quick start

You need Linux, an NVIDIA card with 11 GB, CUDA 12 (13 dropped Pascal), gcc-13/g++-13, cmake, ninja, git and curl. The
converter also needs [uv](https://docs.astral.sh/uv/) and bubblewrap. The download is about 5 GB, and as much again for the
converted files.

    ./setup.sh --converter  # fetch llama.cpp, apply the patches, build into build/, prepare the converter
    ./convert.sh model      # download, check and convert the weights to ~/.fermion/models
    ./convert.sh draft      # the same for the draft head, used to speed up generation
    ./serve.sh start        # http://127.0.0.1:8090, stop with ./serve.sh stop

Then try it:

    curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"messages": [{"role": "user", "content": "Write a haiku about old graphics cards."}]}'

Any tool that speaks the OpenAI API can use it, coding agents included: tool calls work. The server has no password and only
listens on this machine. To use it from another one, forward the port over SSH.

### Settings

Set these as environment variables, for example `CTX=65536 ./serve.sh start`:

| Variable | Default | Meaning |
|---|---|---|
| `CTX` | 131072 | context size in tokens; the default is the most the model is rated for |
| `KV` | `q8_0` | precision of the KV cache: `f16`, `q8_0` or `q4_0` |
| `DRAFT` | 3 | most tokens to guess ahead, 0 turns drafting off |
| `P_MIN` | 0.3 | stop guessing when the guesses are less likely than this to be right |
| `PORT` | 8090 | port of the server |

`CUDA_ARCH` sets the target of the build in `setup.sh` (61: Pascal). Other cards are untested.

## Hardware

Everything here was developed and measured on one machine:

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1080 Ti, 11 GB, Pascal (2017) |
| Power | capped at 150 W for every result here; the card's default is 250 W |
| CPU, RAM | Intel Core i5-12400F, 16 GB |
| Software | Ubuntu 26.04, driver 580.196.07, CUDA 12.4, g++ 13.4 |

The cap is set with `sudo nvidia-smi -pl 150`. Raising it back to 250 W did not make generation faster.

## The ideas

Generation speed went from 40.6 to 46 tokens per second and reading from 325 to 715, compared to the first working version
of these kernels. Drafting comes on top.

1. **Read the weights once, close to the cores.** Reading compressed weights straight from GPU memory misses the cache every
   few steps. The kernels first pack what a batch needs into fast shared memory, which made that kernel about twice as fast.
2. **Use the arithmetic Pascal is good at.** A 16-bit multiplication is one instruction there, a 32-bit one is three. The
   compiler undoes the cheap forms, so the decoder pins them with inline PTX, NVIDIA's GPU assembly.
3. **Launch less often.** Many small jobs leave most of the GPU idle, and llama.cpp has no CUDA graphs on Pascal. Independent
   operations of the same kind now run in one launch, with identical results.
4. **Guess ahead, and stop in time.** A small draft model proposes the next tokens and the full model checks them together
   (speculative decoding). Code is easier to guess than prose, so a fixed number of guesses suits neither. After the
   confidence scheduling in DeepSeek's DSpark, guessing stops when the draft's own probabilities say it is likely wrong.
5. **Shrink the KV cache.** The model's memory of the conversation is stored in 8 bits instead of 16. llama.cpp rotates the
   values first so that they compress well, the idea of PolarQuant and TurboQuant. This is what makes room for 128k tokens.
6. **Fix a crash.** With parallel requests and drafting, llama.cpp could move the state of a conversation without the
   snapshots needed to undo wrong guesses, and stopped with "failed to remove sequence". Patch 5 prevents that move.

Tried and dropped: lookup tables without cache conflicts (slower than plain ones), and scales with the least squared error
for the 4-bit cache (hardly better).

## Results

### Speed

GTX 1080 Ti at 150 W:

| | tokens per second |
|---|---|
| Reading a prompt of 512 tokens (`f16` cache) | 715 |
| Generating, no drafting (`f16` cache) | 46 |
| Generating with drafting, prose | about 50 |
| Generating with drafting, code | 60 to 70 |

Short prompts, one request at a time. Parallel requests share the speed.

### Long prompts

Six codes hidden in a long prompt of source code, with the 8-bit cache and drafting:

| Prompt | Codes recalled | Reading | Generating |
|---|---|---|---|
| 60k tokens | 6 of 6 | 346 tok/s | 28.7 tok/s |
| 122k tokens | 6 of 6 | 252 tok/s | 20.9 tok/s |

The server takes 9.0 GB of GPU memory with a context of 128k. A prompt of 122k tokens takes about 8 minutes to read. Later
messages only read what is new. This shows that the model can find facts, not how well it reasons over so much text.

### KV cache precision

Compared to `f16` on 10k predicted tokens. A lower KL divergence means closer to the original:

| `KV` | Cache size at 64k | KL divergence | without rotation | Same top token |
|---|---|---|---|---|
| `f16` | 2768 MiB | 0.0031 (only the batch size changed) | | 98.0% |
| `q8_0` (default) | 1470 MiB | 0.0035 | 0.0036 | 98.0% |
| `q4_0` | 778 MiB | 0.0106 | 0.0202 | 96.5% |

So 8 bits cost about as much accuracy as a different batch size does. Generation is 3 to 7% slower than with `f16`.

## Tests

| Test | What it checks | Last result |
|---|---|---|
| `./test.sh` | each of the 11 kernel groups against the CPU reference | all pass |
| `python3 tests/stress.py` | recall over a prompt of 23k tokens, then six questions, four at a time | correct, 6 of 6 |
| `python3 tests/overlap.py` | 24 overlapping requests of mixed lengths, which used to crash the server | 24 of 24 |
| `python3 tests/long_context.py 122000` | the long prompt test above | 6 of 6 |
| `./test.sh bench` | speed; stop the server first | see above |

The tests in `tests/` need a running server. The perplexity of the model on a text of 56 KB is 2.912 with the 8-bit cache and
2.913 with 16 bits.

### Planned

A comparison with Claude Sonnet 4.5 and 4.6 on common coding benchmarks (HumanEval+ and LiveCodeBench). There are no results
to publish yet.

## What is in here

- `cuda/`: the kernels. `mul-mat-id-tb` multiplies by the compressed experts, `inkling2-nf` has the attention matrices and the
  other operations of the model, `tb-common.cuh` what they share.
- `patches/1-ops.patch`: the new operations in ggml, their CPU reference and their tests.
- `patches/2-model.patch`: the model, the draft head and the loader.
- `patches/3-cuda-dispatch.patch`: hooks the kernels into llama.cpp's CUDA backend.
- `patches/4-draft-confidence.patch`: ends a draft early (idea 4).
- `patches/5-draft-rollback.patch`: the crash fix (idea 6).
- `convert.py`, `convert.sh`, `FORMAT.md`: the converter, and a description of the weight format.
- `setup.sh`, `serve.sh`, `test.sh`, `tests/`: build, run and check it.

To change something, edit `cuda/` and `patches/`, not `build/llama.cpp`: `setup.sh` resets that tree every time.

## How it was made

Claude Opus 5.6 and Claude Sonnet 5.6, working in Claude Code, did the heavy lifting: the CUDA kernels, the optimization, the
crash fix, the tests and this text. A human set the goals, made the decisions and ran it on their own card. The kernels are
checked against a CPU reference, but only on one machine, so treat it as an experiment and not as production software.

## Origin and safety

- The kernels in `cuda/` were written for this project, based on the CPU reference and the design of
  [danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan).
- `patches/1-ops.patch`, `patches/2-model.patch`, `convert.py` and `FORMAT.md` derive from that project at b2f7331 (MIT).
  Thanks to its author, who worked out the format of the weights. Nothing is downloaded from there.
- The converter loads closed binaries from Fermion's Python package. `convert.sh` runs it in a sandbox without network or home
  directory. The server does not use them.
- The loader does not check every bound of a GGUF file: only load files that you converted yourself.

## License

The code is under the MIT license, see [LICENSE](LICENSE).

The model is not part of this repository. The scripts download it from Fermion Research, and the weights and the files
converted from them stay under the
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md). It limits commercial
use, so read it first. "Neutrino" and "Fermion Research" are trademarks of Fermion Research, Inc., used here only to say which
model this runs.
