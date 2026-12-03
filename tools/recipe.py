#!/usr/bin/env python3
"""Per-tensor llama-quantize recipe for an Inkling GGUF: every 2-D+ tensor pinned to its CURRENT type with an
anchored line (so llama-quantize copies it untouched), then overrides applied on top.

Usage: python3 -I recipe.py [--types-from REF.gguf] <in.gguf> <out.tensors> [REGEX=TYPE ...]
  --types-from: pin each tensor to the type it has in REF (same names) instead of its own; tensors missing
  from REF keep their own type and are listed. Used to re-quantize a higher-precision source to a known mix.
  REGEX is matched (re.search) against the tensor name; the first matching override wins.
  REGEX@FROM=TYPE only applies to tensors currently of type FROM (e.g. 'attn_@q8_0=q6_K').
  TYPE is a ggml type name (q6_K, f16, q2_K, ...).
Prints the overrides' tensor counts so a too-broad or dead pattern is visible.
token_embd / output are not settable from the file: pass --token-embedding-type / --output-tensor-type.
"""
import os, re, sys, collections
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
from gguf import GGUFReader

def ggml_name(t):
    n = t.lower()
    return n[:-2] + "_K" if n.endswith("_k") else n

argv = sys.argv[1:]
ref_types = {}
if argv and argv[0] == "--types-from":
    ref_types = {t.name: ggml_name(t.tensor_type.name) for t in GGUFReader(argv[1]).tensors}
    argv = argv[2:]
src, out, *ov = argv
missing = []
def parse(x):
    lhs, ty = x.rsplit("=", 1)
    rx, _, frm = lhs.partition("@")
    return re.compile(rx), frm.lower() or None, ty
ov = [parse(x) for x in ov]
hits = collections.Counter()
lines = []
for t in GGUFReader(src).tensors:
    if len(t.shape) < 2 or t.name in ("token_embd.weight", "output.weight"):
        continue
    ty = ggml_name(t.tensor_type.name)
    if ref_types:
        if t.name in ref_types:
            ty = ref_types[t.name]
        else:
            missing.append(t.name)
    for i, (rx, frm, nt) in enumerate(ov):
        if rx.search(t.name) and (frm is None or ty.lower() == frm):
            hits[i] += 1
            ty = nt
            break
    lines.append(f"^{re.escape(t.name)}$={ty}")
open(out, "w").write("\n".join(lines) + "\n")
for i, (rx, frm, nt) in enumerate(ov):
    print(f"  {rx.pattern}{'@' + frm if frm else ''} -> {nt}: {hits[i]} tensors")
print(f"{len(lines)} lines -> {out}")
if missing:
    print(f"{len(missing)} tensors not in --types-from, kept their own type: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
