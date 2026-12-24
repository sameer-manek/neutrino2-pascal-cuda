#!/bin/bash
# Check every CUDA kernel against the CPU reference. test.sh bench: measure the speed of the model (stop the server first).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd); BIN=$ROOT/build/llama.cpp/build/bin
if [[ ${1:-} == bench ]]; then
  exec "$BIN/llama-bench" -m "${FERMION_MODEL_DIR:-$HOME/.fermion/models}/neutrino-2-packed.gguf" -ngl 99 -p 512 -n 32 -r 2
fi
bad=0
for op in MUL_MAT_ID_TB INKLING2_{mix,situ,conv,gate,bias,clip,ctrl_down,ctrl_gate,nf,unsort}; do
  out=$("$BIN/test-backend-ops" -b CUDA0 -o $op 2>&1); s=$?
  n=$(grep -m1 -oE '[0-9]+/[0-9]+ tests passed' <<< "$out" || echo "no result")
  if [[ $s != 0 || $n == "no result" || $n == 0/* ]] || grep -q "not supported" <<< "$out"; then bad=1; n="$n  FAILED"; fi
  echo "$op: $n"
done
exit $bad
