#!/bin/bash
# Long-context KV-cache precision test (2026-12-03): does q4_0 KV cost more than q8_0 at 32k?
# The q8_0-vs-f16 KL in FINDINGS.md was measured at -c 512/2048, which says nothing about long context.
# Reference = the SAME a6c16 file with f16 KV at -c 32768, so this isolates the KV effect from the weights.
# Scored tokens are the second half of each chunk, i.e. positions 16k-32k.
#
#   bench/kv-longctx.sh kl      f16 base logits, then arms f16 (negative control, expect ~0), q8_0, q4_0
#   bench/kv-longctx.sh speed   llama-bench tg64 at depth 0 and 16384, arms f16 q8 q4 q4 q8 f16 (ABBA), cooldowns
#   bench/kv-longctx.sh all     both
# Run after a reboot with browser and other heavy apps closed and the router stopped. Results -> $OUT.
# Disk: the base .kld is ~13 GB (2 chunks x 16384 tokens x 201k vocab x 2 bytes), written to the SanDisk.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
M="${GGUF:-$HOME/llm-models/gguf/Inkling-2-Mini/mainline/Inkling-2-Mini-a6c16.gguf}"
D=/Volumes/SanDisk/llm-models/gguf/Inkling-2-Mini/kld/longctx
CORPUS="$D/corpus-code.txt"     # llama.cpp src/*.cpp concatenated: public, long-range identifier reuse
OUT="${OUT:-$HERE/bench/results/2026-12-03-kv-longctx}"
CTX="${CTX:-32768}" CHUNKS="${CHUNKS:-2}" COOL="${COOL:-120}"
mkdir -p "$OUT"
C=(-m "$M" -f "$CORPUS" -c "$CTX" --chunks "$CHUNKS" -ngl 99 -fa on -ub 256 -b 512)

guard() {  # refuse to start an arm under memory pressure (see experiments-persistent-and-memory-guarded)
  local lvl; lvl=$(sysctl -n kern.memorystatus_level)
  echo "[$(date +%T)] memorystatus_level=$lvl swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
  if [ "$lvl" -lt 25 ]; then echo "memory level $lvl < 25: close apps / reboot first" >&2; exit 1; fi
}
cool() { echo "[$(date +%T)] cooldown ${COOL}s"; sleep "$COOL"; }

kl() {
  [ -f "$D/f16-base.kld" ] || { guard; "$BIN/llama-perplexity" "${C[@]}" --kl-divergence-base "$D/f16-base.kld" > "$OUT/base-f16.log" 2>&1; cool; }
  for kv in f16 q8_0 q4_0; do
    [ -f "$OUT/kl-$kv.log" ] && grep -q 'Mean    KLD' "$OUT/kl-$kv.log" && continue
    guard
    "$BIN/llama-perplexity" "${C[@]}" -ctk "$kv" -ctv "$kv" --kl-divergence-base "$D/f16-base.kld" --kl-divergence \
      > "$OUT/kl-$kv.log" 2>&1
    echo "== $kv"; grep -E 'Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$OUT/kl-$kv.log"
    cool
  done
}

speed() {
  local i=0
  for kv in f16 q8_0 q4_0 q4_0 q8_0 f16; do
    i=$((i+1)); guard
    "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -ub 256 -ctk "$kv" -ctv "$kv" -p 0 -n 64 -d 0,16384 -r 2 -o md \
      > "$OUT/speed-$i-$kv.md" 2>&1
    echo "== $i $kv"; grep -E '^\|' "$OUT/speed-$i-$kv.md" | tail -2
    cool
  done
}

case "${1:-}" in
  kl) kl ;; speed) speed ;; all) kl; speed ;;
  *) sed -n 2,12p "$0"; exit 1 ;;
esac
