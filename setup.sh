#!/bin/bash
# Build the patched llama.cpp in build/. With --converter also prepare what convert.sh needs.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd); B=$ROOT/build; L=$B/llama.cpp
COMMIT=1579b02545274244eb159d204218d8dfab37baf0   # llama.cpp v1.1.1
ARCH=${CUDA_ARCH:-61}                              # 61: Pascal

if [[ ! -d $L/.git ]]; then
  git init -q "$L"
  git -C "$L" remote add origin https://github.com/ggml-org/llama.cpp
fi
git -C "$L" cat-file -e $COMMIT 2>/dev/null || git -C "$L" fetch -q --depth 1 origin $COMMIT
# llama.cpp is always the pinned commit plus this project: edit patches/ and cuda/, not build/
git -C "$L" -c advice.detachedHead=false checkout -qf $COMMIT
git -C "$L" clean -fdq -e /build
for p in "$ROOT"/patches/*.patch; do git -C "$L" apply "$p"; done
cp "$ROOT"/cuda/*.cu "$ROOT"/cuda/*.cuh "$L/ggml/src/ggml-cuda/"

cmake -S "$L" -B "$L/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" > "$B/cmake.log" 2>&1 || { tail -20 "$B/cmake.log"; exit 1; }
nice cmake --build "$L/build" -j "${JOBS:-10}" --target llama-server llama-bench llama-perplexity test-backend-ops \
  > "$B/build.log" 2>&1 || { grep -m10 -E 'error|FAILED' "$B/build.log"; exit 1; }
echo "built $L/build/bin"

[[ ${1:-} == --converter ]] || exit 0
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
[[ -d $B/venv ]] || "$UV" venv -q --python 3.13 "$B/venv"
"$UV" pip install -q --python "$B/venv/bin/python" --no-deps -r "$ROOT/requirements.txt"
"$UV" pip install -q --python "$B/venv/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
# Fermion's package has the tokenizer and the constants of the format. Unpacked, not installed
W=fermion_research-0.3.26-cp313-cp313-manylinux_2_28_x86_64.whl
[[ -f $B/$W ]] || curl -sfL -o "$B/$W" "https://files.pythonhosted.org/packages/2e/b5/0819cbea77478c73eac7ba3083abcb86300893ee05aad3036e4a527657f8/$W"
echo "d7fad66fca7fb8f76525b760c6cd58ed5a4ed6d4188a8a9a18ced49741092f5c  $B/$W" | sha256sum -c --quiet
[[ -d $B/wheel ]] || python3 -I -m zipfile -e "$B/$W" "$B/wheel"
echo "converter ready"
