#!/bin/zsh
# Interleaved decode A/B of two llama-bench commands: ABBAABBA, tg64 x3, ub 256, FA, 45 s cooldowns.
# Usage: bench/bench-ab.sh <cmdA> <cmdB> <out.txt> [extra llama-bench args]
#   cmdA/cmdB: a llama-bench binary, or a 2-line wrapper that sets env first, e.g.
#     #!/bin/zsh
#     INK_NOFUSE_SITU=1 exec ./llama.cpp/build/bin/llama-bench "$@"
# env: GGUF (default ./gguf/Inkling-2-Mini-a6c16.gguf)
# Accept a change only if the A and B ranges do not overlap. Run on a quiet machine: after a reboot,
# browsers/media apps closed, load < 4, swap ~0. This machine is fanless; heat shifts results ~20-30%.
A=$1 B=$2 OUT=$3; shift 3
M=${GGUF:-${0:A:h}/../gguf/Inkling-2-Mini-a6c16.gguf}
echo "# $(date '+%F %T') A=$A B=$B extra='$*' lvl=$(sysctl -n kern.memorystatus_level) $(sysctl -n vm.swapusage)" >> $OUT
for arm in A B B A A B B A; do
  bin=${(P)arm}
  r=$($bin -m $M -p 0 -n 64 -r 3 -ub 256 -fa 1 "$@" -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1), "±", $NF}')
  echo "$arm $r lvl=$(sysctl -n kern.memorystatus_level)" | tee -a $OUT
  sleep 45
done
