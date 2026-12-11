![Inkling-2-Mini on a 16 GB M2 MacBook Air](assets/banner.webp)

# Inkling-2-Mini recipe for a 16 GB M2 MacBook Air

A reproducible recipe for running Thinking Machines' **Inkling-2-Mini** (looped MoE, 26.2B total / 3.4B
active, middle 12 of 24 blocks run 3x) fast on a base Apple M2 with 16 GB unified memory, through llama.cpp:

- **Engine**: upstream llama.cpp pinned at [`BASE`](BASE) + 16 patches ([`patches/`](patches/)): fused Metal ops
  for Inkling's graph, a faster IQ mat-vec split, base-M2 flash-attention tuning rows, and mid-prompt
  checkpoints for agent harnesses
- **Weights**: unsloth's UD-Q2_K_XL with three tensor re-types (`a6c16`), published at
  [`alexwkleung/Inkling-2-Mini-Metal-GGUF`](https://huggingface.co/alexwkleung/Inkling-2-Mini-Metal-GGUF)
- **Method**: how every change was measured and gated ([`FINDINGS.md`](FINDINGS.md))

This was ported out of a personal local LLM setup, so it is tuned to one machine (MacBook Air M2, 16 GB,
fanless, macOS 26). The fused ops have
CPU reference implementations and pass `test-backend-ops`, but only Metal on a base M2 has been benchmarked.

## Results

Against **plain llama.cpp today** (upstream at `BASE`, no patches, unsloth's file unmodified), interleaved on a
freshly rebooted machine ([`bench/results/2026-12-02-stock-vs-recipe.txt`](bench/results/2026-12-02-stock-vs-recipe.txt)):

| | decode (tg64) | prefill (pp512) |
|---|---|---|
| stock llama.cpp + unsloth's file | 12.9 t/s | 91.9 t/s |
| **this recipe** | **20.3 t/s (1.58x)** | **169.3 t/s (1.84x)** |

Kernels per token fell from 7,489 to 2,050. (On day 1, 2026-11-20, unsloth's file ran at 2.1 t/s: Metal had no
NVFP4 matmul yet. Upstream has since added one, so stock now runs at the speed above.)
Quality, as mean KL divergence from ggml-org's Q8_0 on wikitext-2 (lower is better;
[`bench/results/2026-12-02-kl-wikitext.txt`](bench/results/2026-12-02-kl-wikitext.txt)):

| | mean KL | same top token | PPL |
|---|---|---|---|
| Q8_0 reference | — | — | 6.055 |
| unsloth's file, stock llama.cpp | 0.0611 ± 0.0018 | 90.1% | 6.308 |
| **a6c16, this recipe** | **0.0633 ± 0.0018** | 89.9% | 6.327 |
| a6c16, stock llama.cpp | 0.0635 | 89.9% | 6.330 |

The patches cost no quality (patched and stock score the same file alike). The three re-types in a6c16 cost
~0.002 KL, about one error bar, against the 2-bit quantization's own ~0.06.

### What to expect: numbers by regime

These come from different conditions. Keep them separate.

| regime | decode | prefill | how measured |
|---|---|---|---|
| clean bench, short context, cool machine | **~20.3 t/s** | **~165 t/s** (pp512, ub 256) | `llama-bench`, post-reboot, interleaved |
| ~23k context, after a 150 s cooldown | ~14 t/s | ~108 t/s (cold 23k prompt) | llama-server |
| ~30k context, after a 150 s cooldown | ~13.5 t/s | ~92 t/s (cold 30k prompt) | llama-server, q8_0 KV |
| ~30k context, straight after the long prefill | ~10–11 t/s | — | same run, before the cooldown |
| **long agent sessions, sustained** | **~8–9 t/s** | **~50–70 t/s** | observed in real multi-hour use, not benchmarked |

Long sessions run well below the bench numbers for three reasons:

- **Heat.** The machine is fanless. A matmul held under load loses ~25% within about 2 minutes and then stays
  there, and an agent session never cools down between turns.
- **Depth.** Attention at long context reads the 8 growing-KV layers' cache every token (~15 ms/token at
  23k). Flash attention is already near the bandwidth roofline, so this cost is real, not a kernel bug.
- **Memory pressure.** At 32k the model uses ~11–12 GiB wired out of 16 GB, and anything else running
  competes with it.

Use the bench numbers to compare builds, and the last row to plan sessions.

## Quick start

```sh
./build.sh                 # llama.cpp at BASE + patches -> ./llama.cpp/build/bin (Metal, static)
./make-gguf.sh             # download a6c16 (8.4 GiB) and verify its sha256
                           # (or: ./make-gguf.sh build  -> rebuild it from unsloth's file; byte-identical,
                           #  same sha256 -- verified 2026-12-02, ~8 min, ~26 GiB peak disk)
./serve.sh                 # 32k ctx, q8_0 KV, checkpoints on, reasoning effort low; OpenAI API on 127.0.0.1:8080
EFFORT= ./serve.sh         # the template's own default effort instead (0.9 = high)
```

Requirements:

| what | for | install |
|---|---|---|
| Apple Silicon Mac, 16 GB+ | running it | tested on a base M2 / 16 GB, macOS 26 |
| Xcode command-line tools (clang, git) | `build.sh` | `xcode-select --install` |
| cmake | `build.sh` | `brew install cmake` |
| `hf` CLI | `make-gguf.sh` (downloads) | `pip install -U huggingface_hub` |
| Python 3 + numpy | `make-gguf.sh build` only | `pip install numpy` |
| ~10 GiB disk (~26 GiB peak for `make-gguf.sh build`) | build tree + model | — |

**Context: 32k is the recommended maximum on a 16 GB Mac.** It is the highest setting that stays comfortable in daily
use, even with other apps open, and it is `serve.sh`'s default. 64k works with a q4_0 KV cache and 2 checkpoints, but
a fresh 60k prompt takes ~13–15 min to prefill: see [GPU memory limit](#gpu-memory-limit).

**Reasoning effort: `low` is recommended, and `serve.sh` uses it by default.** The chat template's own default is 0.9 (high). In real
multi-hour agent sessions, `low` overthought less and got further through tasks, and at ~8–20 t/s every reasoning
token is decode time you wait for. This is from daily use, not a benchmark: a small quality cost on hard problems is
possible but unmeasured. Even the minimum does not fully turn reasoning off (model card). Without `serve.sh`, pass
`--chat-template-kwargs '{"reasoning_effort":"low"}'` to llama-server.

## GPU memory limit

macOS caps how much memory the GPU may wire. On a 16 GB Mac the default is ~12.7 GB (`iogpu.wired_limit_mb`
= 0). Every measurement here was taken with it raised to **14 GiB** (14336 MB). That leaves ~2 GB for macOS.
It is a ceiling, not a reservation: nothing is held while no model is loaded.

| ctx (KV) | wired, measured | default limit enough? | verdict |
|---|---|---|---|
| 24k (f16) | 11.42 GiB, 23k filled | probably, but not tested at the default | fine; f16 is ~2.7% faster at short context: `KVQ=0 ./serve.sh 24576` |
| 32k (f16) | 11.70 GiB peak, filled | probably, but not tested at the default | works, but q8_0 is better here on every axis (FINDINGS) |
| 32k (q8_0) | 11.07 GiB peak, filled | probably (under ~12.7 GB), but not tested at the default | **recommended**: comfortable, even with other apps open |
| 64k (q8_0) | 12.17 GiB empty (fresh boot), up to ~13.2 with 12 checkpoints | **no** | **not recommended**: near the 14 GiB wall; needs the raised limit, a fresh reboot and other apps closed |
| 64k (q4_0, 2 checkpoints) | 11.60 GiB empty (fresh boot), ~11.8 with checkpoints (not measured filled) | **no** | possible: the same peak as 32k q8_0 with 12 checkpoints, for KL +0.003 over q8_0 (FINDINGS). `KVQ=q4_0 CKPT_N=2 ./serve.sh 65536`. A fresh ~60k prompt still takes ~13–15 min to prefill |

```sh
# one session (resets at reboot)
sudo sysctl iogpu.wired_limit_mb=14336
sudo sysctl iogpu.wired_limit_mb=0          # back to the default

# every boot: install the LaunchDaemon in extras/
sudo cp extras/com.local.iogpu-wired-limit.plist /Library/LaunchDaemons/
sudo chown root:wheel /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sudo chmod 644 /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sysctl iogpu.wired_limit_mb                 # -> 14336

# remove it
sudo launchctl bootout system /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sudo rm /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
```

When it is too tight, the failure is a beachballed machine (memory pressure), not a clean error.
Watch `sysctl kern.memorystatus_level`: single digits mean nothing else will run.

## Layout

| path | what |
|---|---|
| `BASE` | upstream llama.cpp commit the patches apply to |
| `patches/` | `git am` series; see the table below |
| `build.sh` | fetch BASE (shallow), apply the series, build |
| `make-gguf.sh` | `fetch` the published GGUF, or `build` it: `tools/retype-nvfp4.py`, then `llama-quantize` with `quant/a6c16.tensors` |
| `serve.sh` | llama-server with the settings used in practice |
| `extras/com.local.iogpu-wired-limit.plist` | LaunchDaemon that raises the GPU wired limit to 14 GiB at boot |
| `tools/retype-nvfp4.py` | NVFP4 → IQ4_NL in place (same 4.5 bpw and byte offsets). Needed on day 1; with upstream's native NVFP4 kernel it is now worth ~2.5% prefill and nothing measurable at decode, but a6c16 is built on it |
| `tools/recipe.py` | writes an anchored per-tensor `--tensor-type-file` that pins every tensor and applies overrides |
| `tools/ink-bytes.py` | bytes read per token and ideal ms/token from per-type op rates; prices a quant before you build it |
| `bench/bench-ab.sh` | ABBAABBA decode A/B with cooldowns |
| `bench/kl.sh` | KL vs reference logits |
| `bench/splitcheck.py` | batch-split sensitivity check (see Known issues in FINDINGS.md) |

### Patch series

The first number is the position in the series; the second (in file names from 0005 on) is the historical
number used in FINDINGS.md and in commit messages.

| # | historical | what | effect |
|---|---|---|---|
| 0001 | 0008 | graph dedupe (memoized depth-mix stack, `clip` as l2_norm, shared mask cast) | 7,489 → 6,150 kernels; +7.4% decode |
| 0002 | 0009 | `GGML_METAL_PROFILE=1` (or `=2`): per-op GPU profiler | off unless set |
| 0003 | 0010 | base-M2 FA vec tuning rows, dk 128 | −9% to −16% FA time (f16) |
| 0004 | 0011 | `INK_PERF=1` perf cases at Inkling's shapes (test-backend-ops) | tests only |
| 0005 | 0012 | `GGML_OP_INK_LOOP_CTRL`, plus `INK_QUANT_LOOP_CTRL` in llama-quantize | +10–14% (with a6c16) |
| 0006 | 0013 | `GGML_OP_INK_DEPTH_MIX` | +3.8% |
| 0007 | 0014 | `GGML_OP_INK_REL_MASK` + `GGML_OP_INK_SHORT_CONV` | +14%; prefill at 23k 72 → 108 t/s |
| 0008 | 0015 | lane-balanced IQ mat-vec split (nb32 % 32 != 0) + IQ2_S grid in threadgroup memory | +4.8% |
| 0009 | 0016 | FA vec eval cases at Inkling's decode shape | tests only |
| 0010 | 0017 | `LLAMA_CKPT_ALL_MSGS=1`: server checkpoints at tool/assistant message starts | −11.6% prompt tokens on a replayed agent session |
| 0011 | 0017a | op-count fix after rebasing onto BASE | — |
| 0012 | 0018 | `GGML_OP_INK_SITU` + `GGML_OP_INK_CLIP` | +3.3% |
| 0013 | 0019 | conv-state store fused into INK_SHORT_CONV | +2.2%, exact |
| 0014 | 0020 | INK_LOOP_CTRL v2 kernels; fused only at ≤ 4 tokens | +0.8% decode, +7.4% prefill |
| 0015 | 0021 | per-expert NVFP4 matmul scales folded into INK_SITU | +2.2% |
| 0016 | 0022 | `GGML_OP_INK_SIGMUL` attention gate + uncopied views | +0.9%, exact |

Percentages are decode at short context, each measured against the build before it. Only the whole series is
known to compile: the enum count is fixed in 0011, so the commits from 0005 to 0010 do not build on their own.

## Support

If this is useful to you, you can [buy me a coffee on Ko-fi](https://ko-fi.com/U6U21EB7NZ). It goes toward local
hardware for quantizing and testing larger models. I also build [Reika](https://github.com/alexwkleung/reika), a
coding agent designed for small local models.

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/U6U21EB7NZ)

## Credits and licenses

- Model: Thinking Machines, Inkling-2-Mini (Apache-2.0).
- Quantization: unsloth (`Inkling-2-Mini-GGUF`, Mainline_Support UD-Q2_K_XL); imatrix: ggml-org.
- Engine: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT; its license is in `patches/LICENSE-llama.cpp`).
  The patches are modifications of llama.cpp.
- This repository (scripts, docs, and the changes in `patches/`) is MIT, see [`LICENSE`](LICENSE). The patches
  are modifications of llama.cpp, so llama.cpp's own notice in `patches/LICENSE-llama.cpp` applies to them too.
  The model weights are not in this repo; they keep Apache-2.0 on the HF repo.
