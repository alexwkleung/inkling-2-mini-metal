#!/bin/bash
# Public KL baseline: reference = ggml-org Q8_0 on UNPATCHED upstream (BASE), CPU only; then arms on the GPU.
# Corpus: wikitext-2-raw test split (ggml-org/ci wikitext-2-raw-v1.zip), 6 x 2048 tokens.
# usage: bench/kl-wikitext.sh <stock llama-perplexity> <patched llama-perplexity> <Q8_0.gguf> <unsloth.gguf_file> <a6c16.gguf> <wiki.test.raw> <outdir>
set -u
ST=$1 PA=$2 Q8=$3 US=$4 A6=$5 TXT=$6 O=$7
REF=$O/q8ref-wikitext.kld
C=(-f "$TXT" -c 2048 --chunks 6 -b 512)
guard() { while [ "$(sysctl -n kern.memorystatus_level)" -lt 6 ]; do echo "[kl] memory level low, waiting" >&2; sleep 20; done; }
log() { echo "# $(date '+%F %T') $*" | tee -a "$O/kl-wikitext.txt"; }
summ() { grep -E 'Mean PPL\(Q\)|Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$1" | tee -a "$O/kl-wikitext.txt"; }
if ! [ -s "$REF" ]; then
  log "reference: Q8_0, stock, CPU"
  /usr/bin/time -l "$ST" -m "$Q8" "${C[@]}" -ub 512 -ngl 0 --no-op-offload --no-repack -t 4 \
    --kl-divergence-base "$REF" > "$O/ref.log" 2>&1; echo "exit $?" >> "$O/ref.log"
  grep -E 'Final estimate|exit|maximum resident' "$O/ref.log" | tee -a "$O/kl-wikitext.txt"
fi
arm() { local name=$1 bin=$2 model=$3; shift 3; guard; sleep 30; log "arm $name"
  "$bin" -m "$model" "${C[@]}" -ub 256 -ngl 99 -fa on --kl-divergence-base "$REF" --kl-divergence "$@" > "$O/arm-$name.log" 2>&1
  echo "exit $?" | tee -a "$O/kl-wikitext.txt"; summ "$O/arm-$name.log"; }
arm patched-a6c16      "$PA" "$A6"
arm stock-unsloth      "$ST" "$US"
arm stock-a6c16        "$ST" "$A6"
arm patched-a6c16-kvq8 "$PA" "$A6" -ctk q8_0 -ctv q8_0
log "done"
