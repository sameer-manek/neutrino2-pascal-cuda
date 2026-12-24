#!/bin/bash
# Download Fermion's weights if needed, check them, and convert them to GGUF. convert.sh [model|draft] [options of convert.py]
# The converter loads closed binaries from Fermion's package, so it runs without network and home directory.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd); B=$ROOT/build
M=${FERMION_MODEL_DIR:-$HOME/.fermion/models}; mkdir -p "$M"
get() {
  [[ -f $M/$2 ]] || { curl -L --fail -C - -o "$M/$2.part" "https://huggingface.co/FermionResearch/$1/resolve/main/$2"; mv "$M/$2.part" "$M/$2"; }
  echo "$3  $M/$2" | sha256sum -c --quiet
}
get Neutrino-2       neutrino-2-server.weights       6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be
get Neutrino-2-Draft neutrino-2-draft-server.weights 944a3108b1f71405c511f8b38433926332d243b5d76780ad9b2b55e0db810718
what=${1:-model}; shift || true
case $what in
  model) args=() ;;
  draft) args=(--draft "$M/neutrino-2-draft-server.weights") ;;
  *) echo "usage: $0 [model|draft] [options]" >&2; exit 1 ;;
esac
PY=$(dirname "$(dirname "$(readlink -f "$B/venv/bin/python")")")
exec bwrap --unshare-all --die-with-parent --clearenv \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind "$ROOT" "$ROOT" --ro-bind "$(dirname "$PY")" "$(dirname "$PY")" --bind "$M" "$M" \
  --ro-bind "$M/neutrino-2-server.weights" "$M/neutrino-2-server.weights" \
  --ro-bind "$M/neutrino-2-draft-server.weights" "$M/neutrino-2-draft-server.weights" \
  --setenv FERMION_MODEL_DIR "$M" --setenv HOME /tmp --setenv PYTHONDONTWRITEBYTECODE 1 \
  --setenv PYTHONPATH "$B/llama.cpp/gguf-py:$B/wheel" \
  "$B/venv/bin/python" "$ROOT/convert.py" "$M/neutrino-2-server.weights" "${args[@]}" "$@"
