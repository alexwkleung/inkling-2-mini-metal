#!/bin/zsh
# Stock upstream vs this recipe, interleaved. Three arms:
#   S = upstream llama.cpp at BASE, unpatched, unsloth's file UNMODIFIED (native NVFP4 on Metal, #32825)
#   R = upstream at BASE, unpatched, unsloth's file with NVFP4 retyped to IQ4_NL (tools/retype-nvfp4.py)
#   P = this recipe: BASE + patches, a6c16
# Decode: tg64 x3, ub 256, FA, order SRPPRSSRPPRS, 45 s cooldowns. Prefill: pp512 x2, order SRPPRS.
# usage: bench/baseline-vs-stock.sh <stock llama-bench> <patched llama-bench> <unsloth.gguf_file> <retyped.gguf> <a6c16.gguf> <out.txt>
STOCK=$1 PATCHED=$2 FS=$3 FR=$4 FP=$5 OUT=$6
typeset -A BIN FILE; BIN=(S $STOCK R $STOCK P $PATCHED); FILE=(S $FS R $FR P $FP)
hdr() { echo "# $(date '+%F %T') $1 | uptime: $(uptime | sed 's/.*load/load/') | lvl=$(sysctl -n kern.memorystatus_level) | $(sysctl -n vm.swapusage)" | tee -a $OUT; }
run() { local arm=$1; shift
  r=$(${BIN[$arm]} -m ${FILE[$arm]} -ub 256 -fa 1 "$@" -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1), "±", $NF}')
  echo "$arm $r lvl=$(sysctl -n kern.memorystatus_level)" | tee -a $OUT; sleep 45; }
hdr "decode tg64 x3"
for a in S R P P R S S R P P R S; do run $a -p 0 -n 64 -r 3; done
hdr "prefill pp512 x2"
for a in S R P P R S; do run $a -p 512 -n 0 -r 2; done
hdr "done"
