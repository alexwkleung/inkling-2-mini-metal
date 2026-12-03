#!/bin/bash
# KL divergence of a build/file/env change against reference logits.
# Usage:
#   bench/kl.sh base <ref.gguf> <corpus.txt> <out.kld>        write reference logits once
#   bench/kl.sh arm  <file.gguf> <corpus.txt> <ref.kld> <log> [llama-perplexity args]   one arm
# Prefix an arm with env (e.g. INK_NOFUSE_SITU=1) to compare the fused graph with the unfused one.
# Methods used in FINDINGS.md:
#   * quality vs the real model: ref = ggml-org Q8_0 on the CPU (-ngl 0 --no-repack, ~1 h, 26.5 GiB)
#   * a fusion's numerical cost: ref = the same file with the INK_NOFUSE_* toggle set, at -ub 256 AND -ub 1
#     (prefill and decode kernels differ)
# Public reference: bench/kl-wikitext.sh (wikitext-2, unpatched upstream). Use -b 512: at -b 2048 the 2048 x 201k f32 logits (1.6 GB) make Metal run out of memory.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
P="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin/llama-perplexity"
C=(-c 2048 --chunks "${CHUNKS:-6}" -ngl "${NGL:-99}" -fa on -ub "${UB:-256}" -b 512)
case "$1" in
  base) "$P" -m "$2" -f "$3" "${C[@]}" --kl-divergence-base "$4" ;;
  arm)  m=$2 f=$3 k=$4 log=$5; shift 5
        "$P" -m "$m" -f "$f" "${C[@]}" --kl-divergence-base "$k" --kl-divergence "$@" > "$log" 2>&1
        grep -E 'Mean    KLD|Median  KLD|99.0%   KLD|Same top p|Mean PPL\(Q\)' "$log" ;;
  *) sed -n 2,12p "$0"; exit 1 ;;
esac
