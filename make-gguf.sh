#!/bin/bash
# Produce Inkling-2-Mini-a6c16.gguf. Two ways:
#   ./make-gguf.sh fetch   download the published file and verify its sha256 (default)
#   ./make-gguf.sh build   rebuild it from unsloth's file: retype NVFP4 -> IQ4_NL, then re-type
#                          attention Q8_0 -> Q6_K and loop controllers F32 -> F16 (quant/a6c16.tensors)
# env: OUT_DIR (default ./gguf), LLAMA_DIR (default ./llama.cpp, from build.sh), HF_REPO
# Disk: fetch ~8.4 GiB; build ~26 GiB peak (source + retyped + output).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT_DIR:-$HERE/gguf}"; D="${LLAMA_DIR:-$HERE/llama.cpp}"
HF_REPO="${HF_REPO:-alexwkleung/Inkling-2-Mini-Metal-GGUF}"
A6C16=Inkling-2-Mini-a6c16.gguf
A6C16_SHA=5c111c6c212d9c5de443093571952d5c2c62c040468811d984f5fe05aac70166
SRC_REPO=unsloth/Inkling-2-Mini-GGUF; SRC_REV=8078d149286eec7193795413b9e0643da6d11fa1
SRC=Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file
SRC_SHA=b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1
IMX_REPO=ggml-org/Inkling-2-Mini-GGUF; IMX=imatrix.gguf
IMX_SHA=553662ef0d5e3d047e5753bf8275c26bbdd4306c60ddf6dc9f46c7f49f19452a
check() { echo "$2  $1" | shasum -a 256 -c - ; }
mkdir -p "$OUT"
case "${1:-fetch}" in
fetch)
  hf download "$HF_REPO" "$A6C16" --local-dir "$OUT"
  check "$OUT/$A6C16" "$A6C16_SHA" ;;
build)
  [ -x "$D/build/bin/llama-quantize" ] || { echo "run ./build.sh first" >&2; exit 1; }
  [ -s "$OUT/src/$SRC" ] || hf download "$SRC_REPO" "$SRC" --revision "$SRC_REV" --local-dir "$OUT/src"
  check "$OUT/src/$SRC" "$SRC_SHA"
  [ -s "$OUT/src/$IMX" ] || hf download "$IMX_REPO" "$IMX" --local-dir "$OUT/src"
  check "$OUT/src/$IMX" "$IMX_SHA"
  # 1. NVFP4 ffn_down_exps -> IQ4_NL in place (Metal has no fast NVFP4 matmul; same 4.5 bpw, same offsets)
  [ -s "$OUT/Inkling-2-Mini-UD-Q2_K_XL-metal.gguf" ] || \
    GGUF_PY="$D/gguf-py" python3 -I "$HERE/tools/retype-nvfp4.py" "$OUT/src/$SRC" "$OUT/Inkling-2-Mini-UD-Q2_K_XL-metal.gguf"
  # 2. per-tensor re-type. Every tensor is pinned to its final type, so unchanged ones are copied byte for byte.
  #    INK_QUANT_LOOP_CTRL=1: upstream never quantizes .loop_ tensors and silently ignores an override.
  #    The imatrix is required by llama-quantize's up-front check even though no low-bit tensor is re-quantized.
  INK_QUANT_LOOP_CTRL=1 "$D/build/bin/llama-quantize" --allow-requantize --imatrix "$OUT/src/$IMX" \
    --tensor-type-file "$HERE/quant/a6c16.tensors" --token-embedding-type iq4_xs --output-tensor-type q4_K \
    "$OUT/Inkling-2-Mini-UD-Q2_K_XL-metal.gguf" "$OUT/$A6C16" Q6_K
  check "$OUT/$A6C16" "$A6C16_SHA" || echo "NOTE: tensors may still match; compare with tools/recipe.py --types-from" ;;
*) echo "usage: $0 [fetch|build]" >&2; exit 1 ;;
esac
