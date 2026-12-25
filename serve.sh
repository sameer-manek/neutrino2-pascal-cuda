#!/bin/bash
# serve.sh          run the server in this terminal
# serve.sh start    run it in the background (systemd user unit neutrino2), stop with: serve.sh stop
# PORT, CTX (context size), DRAFT (most guesses per step of speculative decoding, 0: off) and P_MIN (stop guessing when
# the guesses so far are all right with less than this probability) change the defaults. KV is the type of the KV cache:
# q8_0, q4_0 (less memory, less accurate) or f16. DRY discourages the model from repeating long passages, which is how it gets
# stuck in a loop: only after 20 repeated tokens, so that code can still be copied. 0: off.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd); M=${FERMION_MODEL_DIR:-$HOME/.fermion/models}
PORT=${PORT:-8090} CTX=${CTX:-131072} DRAFT=${DRAFT:-3} P_MIN=${P_MIN:-0.3} KV=${KV:-q8_0} DRY=${DRY:-0.5}
case ${1:-} in
  stop) exec systemctl --user stop neutrino2 ;;
  start)
    systemctl --user stop neutrino2 2>/dev/null || true
    systemd-run -q --user --collect --unit=neutrino2 -E PORT="$PORT" -E CTX="$CTX" -E DRAFT="$DRAFT" -E P_MIN="$P_MIN" -E KV="$KV" -E DRY="$DRY" -E NEUTRINO_VEC_BATCH="${NEUTRINO_VEC_BATCH:-8}" -E FERMION_MODEL_DIR="$M" "$ROOT/serve.sh"
    for _ in $(seq 60); do
      curl -sf "127.0.0.1:$PORT/health" >/dev/null && { echo "up on http://127.0.0.1:$PORT"; exit 0; }
      sleep 1
    done
    echo "did not start, see: journalctl --user -u neutrino2" >&2; exit 1 ;;
esac
spec=()
[[ $DRAFT != 0 ]] && spec=(-md "$M/neutrino-2-draft.gguf" -ngld 99 --spec-type ngram-mod,draft-dspark --spec-draft-n-max "$DRAFT" --spec-draft-p-min "$P_MIN" --spec-draft-n-ubatch 128)
exec "$ROOT/build/llama.cpp/build/bin/llama-server" -m "$M/neutrino-2-packed.gguf" --alias neutrino-2-cuda -ngl 99 -c "$CTX" -ctk "$KV" -ctv "$KV" \
  --temp 0.6 --top-p 0.95 --reasoning-budget 4096 \
  --dry-multiplier "$DRY" --dry-allowed-length 20 --dry-penalty-last-n 2048 "${spec[@]}" --host 127.0.0.1 --port "$PORT" "$@"
