#!/bin/bash
# Build the patched llama.cpp: upstream master at $(cat BASE) + patches/*.patch, Metal, static.
# Usage: ./build.sh            -> ./llama.cpp (gitignored), binaries in ./llama.cpp/build/bin
# env:   LLAMA_DIR=<path>      build somewhere else
#        JOBS=<n>              parallel build jobs (default: all cores)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D="${LLAMA_DIR:-$HERE/llama.cpp}"
BASE="$(cat "$HERE/BASE")"
if [ ! -d "$D/.git" ]; then
  git init -q "$D"
  git -C "$D" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if ! git -C "$D" cat-file -e "$BASE^{commit}" 2>/dev/null; then
  git -C "$D" fetch -q --depth 1 origin "$BASE"
fi
# Re-applying is idempotent: always start from BASE on a local branch.
git -C "$D" checkout -q -B inkling-metal "$BASE"
git -C "$D" -c user.name=build -c user.email=build@localhost am -q "$HERE"/patches/*.patch
cmake -S "$D" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON >/dev/null
cmake --build "$D/build" -j "${JOBS:-$(sysctl -n hw.ncpu)}" \
      --target llama-server llama-bench llama-perplexity llama-quantize test-backend-ops
echo "built: $D/build/bin (base $BASE + $(ls "$HERE"/patches/*.patch | wc -l | tr -d ' ') patches)"
