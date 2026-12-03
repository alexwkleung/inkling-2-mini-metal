#!/usr/bin/env python3
"""Bytes read per decoded token for an inkling2_loop GGUF, and the ideal time from per-type op rates.

Usage: GGUF_PY=<llama.cpp>/gguf-py python3 -I ink-bytes.py <file.gguf> [--passes N] [--topk K]

Model: every application of a block reads all its non-expert tensors once; routed experts read
top-k/n_expert of the expert tensors (all distinct, i.e. no reuse within a token); loop controllers
are read on passes >= 1 of the core; the output head once; one embedding row (ignored).
Ideal time = sum(weights read x us per Mweight) at Inkling's own shapes (RATES below). Small matrices run below that rate, so the
ideal is a floor, not a prediction.
"""
import os, sys, collections, argparse
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
from gguf import GGUFReader

# us per million weights, test-backend-ops perf on this M2 at Inkling's own decode shapes (perf-mmid-base.txt,
# INK_PERF=1, 2026-11-21): routed experts 128 x top-8 with k=2304 (gate_up) / k=1152 (down), dense 3072 x 2304.
RATES = {
    "exp_k2304": {'Q2_K': 6.51, 'Q2_0': 6.06, 'IQ1_S': 9.09, 'IQ2_XXS': 8.32, 'IQ2_XS': 9.27, 'IQ2_S': 10.42, 'IQ3_XXS': 8.52, 'Q3_K': 11.55, 'IQ4_NL': 7.93, 'IQ4_XS': 8.33, 'MXFP4': 10.71, 'Q4_K': 7.96, 'Q4_0': 6.44, 'Q5_K': 12.69, 'Q6_K': 10.08, 'Q8_0': 13.65, 'F16': 21.49, 'F32': 43.34},
    "exp_k1152": {'Q2_0': 7.94, 'IQ4_NL': 10.89, 'MXFP4': 14.93, 'Q4_0': 8.72, 'Q8_0': 22.3, 'F16': 22.76, 'F32': 43.91},
    "dense":     {'Q2_K': 7.32, 'Q2_0': 8.39, 'IQ1_S': 10.06, 'IQ2_XXS': 9.79, 'IQ2_XS': 10.11, 'IQ2_S': 12.76, 'IQ3_XXS': 9.21, 'Q3_K': 14.14, 'IQ4_NL': 9.21, 'IQ4_XS': 9.38, 'MXFP4': 11.4, 'Q4_K': 9.98, 'Q4_0': 9.09, 'Q5_K': 14.82, 'Q6_K': 12.74, 'Q8_0': 15.15, 'F16': 23.11, 'F32': 49.49, 'BF16': 23.11},
}
def rate(kind, ty):
    r = RATES[kind].get(ty)
    if r is None and kind == "exp_k1152":
        r = RATES["exp_k2304"].get(ty, 10) * 1.3   # short rows run ~1.3x slower per weight (measured on the types that have both)
    return r if r is not None else RATES["dense"].get(ty, 10)

ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("--passes", type=int)
ap.add_argument("--topk", type=int)
ap.add_argument("--retype", action="append", default=[], metavar="REGEX=TYPE",
                help="what-if: price tensors whose name matches REGEX as TYPE (bytes from ggml block sizes)")
ap.add_argument("--rate", action="append", default=[], metavar="KIND:TYPE=US",
                help="what-if: override a rate, e.g. exp_k2304:IQ2_S=6.06 for a faster kernel")
a = ap.parse_args()

import re
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
retype = [(re.compile(x.split("=")[0]), x.split("=")[1].upper()) for x in a.retype]
for x in a.rate:
    k, v = x.split("="); kind, ty = k.split(":"); RATES[kind][ty.upper()] = float(v)
r = GGUFReader(a.gguf)
def key(k):
    f = r.fields[k]; return f.parts[f.data[0]][0]
arch = "inkling2_loop"
n_phys = int(key(f"{arch}.block_count")); start = int(key(f"{arch}.loop.start")); end = int(key(f"{arch}.loop.end"))
passes = a.passes or int(key(f"{arch}.loop.count"))
n_exp = int(key(f"{arch}.expert_count")); topk = a.topk or int(key(f"{arch}.expert_used_count"))

# applications per physical block, and how many of them carry loop control
apps = {i: (passes if start <= i < end else 1) for i in range(n_phys)}
ctrl_apps = {i: (passes - 1 if start <= i < end else 0) for i in range(n_phys)}

byb = collections.defaultdict(float)   # bucket -> bytes per token
tim = collections.defaultdict(float)   # bucket -> ideal us per token
typ = collections.defaultdict(float)   # (bucket, type) -> bytes
for t in r.tensors:
    n = t.name
    if n == "token_embd.weight" or t.tensor_type.name == "F32" and len(t.shape) == 1:
        continue
    w = float(t.n_elements)
    ty, nbytes = t.tensor_type.name, t.n_bytes
    for rx, nt in retype:
        if rx.search(n):
            blk, sz = GGML_QUANT_SIZES[GGMLQuantizationType[nt]]
            ty, nbytes = nt, int(w) // blk * sz
            break
    if n.startswith("blk."):
        i = int(n.split(".")[1])
        if "loop_" in n:
            mult, b = ctrl_apps[i], "loop ctrl"
        elif "_exps" in n:
            if n.endswith(".scale"):
                continue
            mult, b = apps[i] * topk / n_exp, "experts"
        elif "gate_inp" in n:
            mult, b = apps[i], "router"
        else:
            mult, b = apps[i], "always-on"
    elif n == "output.weight":
        mult, b = 1, "output head"
    else:
        continue
    byb[b] += nbytes * mult
    typ[(b, ty)] += nbytes * mult
    kind = ("exp_k1152" if "down" in n else "exp_k2304") if b == "experts" else "dense"
    tim[b] += w * mult / 1e6 * rate(kind, ty)

tot_b = sum(byb.values()); tot_t = sum(tim.values())
fsize = sum(t.n_bytes for t in r.tensors)  # file size is not re-priced by --retype; see the bytes/token line
print(f"passes {passes}, top-k {topk}: {tot_b/2**30:.3f} GiB/token, ideal {tot_t/1000:.1f} ms/token = {1e6/tot_t:.1f} t/s")
for b in sorted(byb, key=lambda b: -tim[b]):
    print(f"  {b:12s} {byb[b]/2**20:8.1f} MiB  {tim[b]/1000:6.2f} ms  ({100*tim[b]/tot_t:4.1f}%)")
    for (bb, ty), v in sorted(typ.items(), key=lambda kv: -kv[1]):
        if bb == b:
            print(f"      {ty:8s} {v/2**20:8.1f} MiB")
