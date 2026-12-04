#!/bin/bash
# llama-server for Inkling-2-Mini-a6c16 on the patched build. OpenAI API on 127.0.0.1:$PORT.
# Usage: ./serve.sh [ctx] [ubatch]          defaults 32768 256
# env:
#   GGUF       model file (default ./gguf/Inkling-2-Mini-a6c16.gguf)
#   LLAMA_BIN  llama-server (default ./llama.cpp/build/bin/llama-server)
#   KVQ=1      q8_0 KV cache. Use it above ~24k: KL 0.0019 vs f16 at 32k, -2.7% decode at short ctx,
#              and 32k fits at ~11.1 GiB wired vs 11.7 for f16 (FINDINGS.md, "Context and KV"). Default on.
#              KVQ=q4_0 (or any -ctk type): -0.57 GiB at 64k, KL 0.0048 vs f16 at 32k, same decode speed.
#              KVQ=0 = f16.
#   EFFORT     reasoning effort: none|minimal|low|medium|high|xhigh|max or a float in [0, 0.99].
#              Default here: low (recommended, see README). EFFORT= (empty) passes nothing, so the template's
#              own default applies (0.9 = high). Anything else makes the template raise.
#   CKPT=1     checkpoints at tool/assistant message starts (patch 0017): fewer re-prefilled tokens when an
#              agent harness drops older tool results. ~89 MiB per checkpoint, CKPT_N of them. Default on.
#   PORT NP CACHE_RAM TEMP TOPP TOPK
# Sampling defaults = the model's generation_config (temp 1.0, top_p 1.0, top_k off).
# Debug toggles (restore the unfused graph per change, no rebuild): see FINDINGS.md, "Env toggles".
HERE="$(cd "$(dirname "$0")" && pwd)"
GGUF="${GGUF:-$HERE/gguf/Inkling-2-Mini-a6c16.gguf}"
LLAMA_BIN="${LLAMA_BIN:-$HERE/llama.cpp/build/bin/llama-server}"
CTX="${1:-32768}"; UB="${2:-256}"
[ -s "$GGUF" ] || { echo "missing $GGUF (./make-gguf.sh)" >&2; exit 1; }
[ -x "$LLAMA_BIN" ] || { echo "missing $LLAMA_BIN (./build.sh)" >&2; exit 1; }
KVQ="${KVQ:-1}"; KV=(); case "$KVQ" in 0) ;; 1) KV=(-ctk q8_0 -ctv q8_0) ;; *) KV=(-ctk "$KVQ" -ctv "$KVQ") ;; esac
if [ "${CKPT:-1}" = 1 ]; then
  export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS="${CKPT_N:-12}"
fi
EFFORT="${EFFORT-low}"   # unset -> low; set but empty -> template default
EFF=()
if [ -n "$EFFORT" ]; then
  if [[ "$EFFORT" =~ ^[0-9.]+$ ]]; then EFF=(--chat-template-kwargs "{\"reasoning_effort\":$EFFORT}")
  else EFF=(--chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}"); fi
fi
exec "$LLAMA_BIN" -m "$GGUF" -ngl 99 -c "$CTX" -fa on -ub "$UB" "${KV[@]}" \
  -np "${NP:-1}" --cache-ram "${CACHE_RAM:-0}" --jinja "${EFF[@]}" \
  --temp "${TEMP:-1.0}" --top-p "${TOPP:-1.0}" --top-k "${TOPK:-0}" \
  --host 127.0.0.1 --port "${PORT:-8080}"
