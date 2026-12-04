# Findings

Condensed from the working log (2026-11-21 → 2026-12-02). Machine: MacBook Air M2 (base, 8-core GPU),
16 GB unified memory, fanless, macOS 26, GPU wired limit raised to 14 GiB. All speeds are decode at short
context unless stated.

## The model, as far as cost is concerned

- Arch `inkling2_loop`: 24 physical blocks; the core (blocks 6–17) runs **3 times** with shared weights, giving
  48 layer applications per token. `loop.varying = false` means it was trained at exactly 3 passes.
- MoE: 128 experts, top-8, expert width 1152; n_embd 2304; vocab 201,024.
- Hybrid attention: 1024-token SWA on 5 of every 6 applications, so only **8 of 48** keep a growing KV cache.
- unsloth UD-Q2_K_XL: experts gate_up IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S, down Q2_0/NVFP4/MXFP4; attention mostly
  Q8_0; loop controllers F32; output head Q4_K.
- Per token it reads **~2.6 GiB**, since the looped core re-reads its weights 3x. This is the model's basic
  problem on a 100 GB/s machine. It was built for 32 GB+ Macs.

## Where the time went (start: ~13.2 t/s, ~76 ms/token)

- Ideal matmul-only time from per-type op rates at Inkling's own shapes (`tools/ink-bytes.py`): **56 ms**
  (experts 29.3, always-on 18.6, head 4.6, loop controllers 2.8, router 0.7). The remaining **~20 ms (26%)
  was ~4,600 small kernels** at ~4.3 µs each: `control()`, `mix()`, `convolve()`, the rel-pos bias, `clip()`.
- Low-bit expert kernels run at a quarter to a third of memory bandwidth (IQ2_S/IQ2_XXS ~34 GB/s, IQ1_S ~24,
  against Q8_0's ~94). They are ALU-bound on decode and grid lookup, not load-bound.
- MUL_MAT_ID costs the same as a dense matmul over the same bytes. Routing is not the overhead.
- K = 1152 is not a multiple of 256, so the down projections cannot use K-quants or IQ2/IQ3 types at all.

## What landed

Each change was gated three ways: `test-backend-ops` (with a negative control that must fail), KL against
the unfused graph at ub 256 **and** ub 1, and an interleaved ABBAABBA decode A/B whose ranges must not
overlap. The patch table in the README gives per-patch effects. In summary:

| date | stage | decode t/s | kernels/token |
|---|---|---|---|
| 2026-11-20 | day 1: unsloth file on the draft-PR build; NVFP4 experts fall back to the CPU (Metal had no NVFP4 matmul) | 2.1 | — |
| 2026-11-20 | same, NVFP4 retyped to IQ4_NL (`tools/retype-nvfp4.py`) | 13.75 | — |
| 2026-11-21 | merged upstream arch (`inkling2_loop`) + #32704, retyped file | 13.21 | 7,489 |
| 2026-11-21 | + graph dedupe (0008) | 14.18 | 6,150 |
| 2026-11-21 | + a6c16 file + LOOP_CTRL/DEPTH_MIX/REL_MASK/SHORT_CONV (0012–0014) | ~17.65 | 3,385 |
| 2026-11-21 | + IQ mat-vec lane split (0015) | ~18.4 | — |
| 2026-11-22 | + checkpoints at tool/assistant message starts (0017; prefill tokens, not decode) | — | — |
| 2026-11-23 | + rebase onto BASE (neutral), SITU/CLIP, conv-state, ctrl v2, scale fold, SIGMUL (0018–0022) | **~20.3** | **2,050** |
| 2026-12-02 | upstream changes since BASE re-checked; none help on M2 (see Closed) | — | — |

The 13.21 → 14.18 pair is one interleaved A/B. Each later row's gain also comes from its own interleaved A/B
(README patch table), but the absolute numbers in this column were measured in different sessions and machine
states, so they are indicative only.

**Against stock, measured 2026-12-02** (post-reboot, swap 0, browser and media apps closed; interleaved SRPPRSSRPPRS, 45 s
cooldowns; `bench/baseline-vs-stock.sh`, raw in `bench/results/2026-12-02-stock-vs-recipe.txt`):

| arm | decode tg64, 4 runs | mean | prefill pp512 |
|---|---|---|---|
| S: upstream at BASE, unpatched, unsloth's file unmodified (native NVFP4) | 13.73 / 12.69 / 12.55 / 12.65 | 12.9 | 91.9 |
| R: upstream at BASE, unpatched, NVFP4 retyped | 12.81 / 12.97 / 12.85 / 13.14 | 12.9 | 94.2 |
| P: BASE + patches, a6c16 | 20.25 / 20.39 / 20.36 / 20.32 | **20.3** | **169.3** |

The recipe is **1.58x** stock at decode and **1.84x** at prefill (ranges disjoint). S and R tie at decode (ranges
overlap): upstream's native NVFP4 kernel, 33% slower than IQ4_NL as a single op, is ~4% of the token, so it does not
show end to end. P matches the 2026-11-23 clean figure (20.3).

Prefill (pp512, ub 256): ~152 → **~165 t/s**. At 23k context a cold prompt went from 72 to 108 t/s, mostly
because REL_MASK removed an n_kv × n_tokens × n_head F32 bias tensor (~590 MB per global layer).

**Quality.** The yardstick is ggml-org's Q8_0 run on the CPU (it does not fit the GPU; ~1 h per reference).
**Public numbers (2026-12-02; reference on unpatched upstream at BASE, wikitext-2 test, 6 × 2048 tokens;
`bench/kl-wikitext.sh`, raw in `bench/results/2026-12-02-kl-wikitext.txt`):** unsloth's file on stock
0.0611 ± 0.0018 (same top 90.1%, PPL 6.308 vs Q8_0's 6.055); a6c16 on the patched build **0.0633** ± 0.0018
(89.9%, 6.327); a6c16 on stock 0.0635; patched with q8_0 KV 0.0635. So the patches cost nothing measurable, and
the three re-types cost ~0.002 (about one error bar). Stock llama.cpp loads a6c16's F16 loop controllers fine.

Every other KL number in this file was measured during development on an internal docs corpus, against a Q8_0
reference made on the fork with fusions switched off. Compare those only with each other. On that corpus
unsloth's file scored 0.0695 and a6c16 0.0698. Every
non-exact fusion sits at the model's own last-bit level (KL 0.003 against the unfused graph; a 1-ulp nudge
to the original graph gives 0.0025), because 48 applications amplify summation-order differences.

### The a6c16 file (three re-types of unsloth's file)

| change | tensors | why | cost |
|---|---|---|---|
| NVFP4 → IQ4_NL (`ffn_down_exps`) | 11 | Metal had no NVFP4 matmul (CPU fallback: 2.1 t/s). Upstream's later native NVFP4 kernel is 33% slower than IQ4_NL as a single op, but end to end stock decode ties (12.9 vs 12.9) and the retype gains ~2.5% prefill | 7.5% rel. RMS error on those tensors; end-to-end KL unchanged |
| attention Q8_0 → Q6_K | 86 | bandwidth, −84 MiB | KL 0.0071 vs the retyped file |
| loop controllers F32 → F16 | 144 | the values are bf16, so f16 holds them exactly | 0 (KL identical to every digit) |

The expert tensors are unsloth's bytes, unchanged.

### Context and KV

- **q8_0 KV has no measurable quality cost at short context** (wikitext, -c 2048: 0.0635 vs 0.0633 f16) and costs −2.7% decode at short
  context and nothing at depth. At 32k it is better on every axis: 11.07 GiB wired (f16 11.70), memory level
  min 11 (9), prefill 92 t/s (85). Use it above ~24k. q8_0 FA is only 3–7% slower than f16 in **time**; the
  "half the GB/s" figure is because it reads half the bytes.
- f16 KV is fine up to ~24k: 11.42 GiB wired with 23k filled, prefill 108 t/s (2026-11-21, post-reboot).
  The first served setting was 16k f16; q8_0 at 32k replaced it once q8_0 measured free.
- The depth cost is ~14–18 ms/token at 23k, mostly attention bandwidth: f16 FA already reaches ~87 GB/s.
- Weights are wired after load, so serving does not read the GGUF again. Disk location only affects load time.
- **Long context does show KV precision** (2026-12-03, `bench/kv-longctx.sh`, results in `bench/results/2026-12-03-kv-longctx/`).
  Reference = a6c16 with f16 KV at -c 32768, 2 chunks of llama.cpp source, scored at positions 16k–32k:
  f16 control 0.000000 (100% same top); **q8_0 0.0019** (99th pct 0.031, 99.25%); **q4_0 0.0048** (0.069, 98.77%).
  Both are small against the weights' ~0.06–0.07, but the -c 2048 test above could not see them at all.
  Decode (llama-bench tg64, f16/q8/q4/q4/q8/f16): depth 0 20.3/20.4, 19.8/19.8, 19.9/19.7; at depth 16k every arm
  swings 11–16 t/s between runs, so no q4_0 penalty is visible.
- 64k, load-only on a fresh boot (idle 1.45 GiB wired): q8_0 **12.17 GiB** wired, memory level 21; q4_0 **11.60**,
  level 24 (−0.57 GiB). An earlier 12.4 GiB / level 5 was a machine already 3.4 GiB into swap. q4_0 with 2 checkpoints
  peaks about where 32k q8_0 with 12 does, so that is the 64k setting; 32k stays on q8_0.

### Agent harness: checkpoints at every message start (0017)

Stock llama-server creates mid-prompt checkpoints only at **user**-message starts. An agent prompt usually
has one user message near the top. So on a hybrid/SWA model, whenever the harness drops an older tool result
the server rolls back to the task message and re-prefills everything after it. With `LLAMA_CKPT_ALL_MSGS=1`,
tool and assistant message starts become checkpoint candidates too. On a replayed real session this cut
prompt tokens by 11.6%. Each checkpoint costs ~89 MiB, up to `LLAMA_ARG_CTX_CHECKPOINTS`. Judge correctness by
next-token logprobs, not by greedy text: two fresh prefills at temperature 0 already differ here.

## Closed: tried, measured, not worth it

| idea | result |
|---|---|
| 2 loop passes instead of 3 | KL 0.83, PPL 6.4 → 14.3. The model needs all 3 passes |
| re-quantize experts from the Q8_0 ourselves | same types 2x worse than unsloth's (KL 0.149). Unsloth quantized from the original NVFP4/MXFP8 with per-expert scales. Q2_0 gate_up: KL 0.74 |
| Q2_K gate_up | +0.83 GiB; does not fit 24k |
| repacked IQ2_S weight layout | speed-of-light prototype −9% on IQ2_S = ~1.5% of decode |
| faster q8_0 FA (GQA grouping, aligned loads, smem staging) | all slower or flat |
| native NVFP4 (upstream #32825) instead of the retype | 33% slower as a single op; ties end to end at decode, −2.5% prefill |
| chunked Metal command commit (#32947) | −1% |
| DASLab GSQ-RCO quants | Q2_K_XL KL 0.0786 (worse than 0.0698); IQ2_S +5% decode for +68% KL |
| speculative decoding (DSpark drafter) | ~1.0x: small-batch MoE verify costs ~2x per 3 tokens |
| `-cms` (checkpoint min spacing) alone | no change: there were no candidates to space, hence 0017 |
| remaining small-op fusions | ≤ ~0.5% each, below the A/B floor and far below thermal drift |

Still open, not taken: top-k 6 (`--override-kv inkling2_loop.expert_used_count=int:6`, KL 0.044, ~+10%
projected) is a quality-for-speed trade. #32808 (indexed bias inside FA) would save ~0.2 ms/token at 23k.

## Known issues

- **Batch-split sensitivity.** The same prompt gives slightly different logits depending on where the prefill
  is split. Prefilling 5k tokens and appending the rest, against one fresh prefill, gives max KL 2e-2 over 16
  greedy tokens (fresh vs fresh is exact). It is still 6e-3 with every `INK_NOFUSE_*` toggle set, so it is
  not the fused ops; it lies somewhere in the Inkling graph and has not been located. It affects every
  ordinary append. Re-check with `bench/splitcheck.py` after any graph change.
- `GGML_METAL_PROFILE=1` re-counts the tail of fusions that span RESHAPE/VIEW nodes, so its kernel totals are
  ~144 too high. Compare them only against each other.
- The per-expert NVFP4 scales are ~1e-4. Never move them in front of a prefill mul_mm: its f16 input
  conversion makes them subnormal (0021 folds the down scale at decode only, for this reason).

## Env toggles (restore the pre-change graph, no rebuild)

| toggle | undoes |
|---|---|
| `INK_NOFUSE_SIGMUL=1`, `INK_KEEP_CONT=1` | 0022 |
| `INK_NOFUSE_SCALE=1` | 0021 |
| `INK_CTRL_FUSE_MAXT=0` / `INK_NOFUSE_CTRL=1`; `INK_CTRL_DOWN=0 INK_CTRL_APPLY=1` (v1 kernels) | 0020 / 0012 |
| `INK_NOFUSE_CSTATE=1` | 0019 |
| `INK_NOFUSE_SITU=1`, `INK_NOFUSE_CLIP1=1` | 0018 |
| `INK_NOFUSE_DMIX=1`, `INK_NOFUSE_RMASK=1`, `INK_NOFUSE_SCONV=1` | 0013, 0014 |
| `INK_NOFUSE_MIX=1`, `INK_NOFUSE_CLIP=1` | 0008 |

If something looks wrong, add them one at a time to the server's environment.

## Method notes (what made the numbers trustworthy here)

- **Measure at the op level first**: `INK_PERF=1 test-backend-ops perf -b MTL0 -o <OP>` gives tight intervals
  in milliseconds, free of memory-state noise. (`-b Metal` is not a valid name: the tool silently skips every
  backend and exits 0.)
- **End-to-end A/Bs only on a quiet machine** (after a reboot, browsers/media closed, load < 4, swap ~0),
  interleaved ABBAABBA with 45 s cooldowns. Any arm over ~90 s is thermally contaminated on a fanless machine.
- **Check fused ops at ub 256 as well as at decode.** A fused per-token op can win at decode and lose at
  prefill (0020's loop controller was ~10% of prefill).
- **Metal library staleness**: the embedded library is regenerated by mtime. A kernel source copied in the
  same second a build finished counts as "not newer" and is silently skipped. `sleep 2 && touch` kernel
  sources before rebuilding, and grep the autogenerated embed for a marker.
- **KL needs `-b 512`**: at 2048 the logits buffer (1.6 GB) makes Metal run out of memory.
- Make the KL reference with unpatched upstream on public text (wikitext-2), as `bench/kl-wikitext.sh` does, so
  anyone can reproduce it. Comparisons on any other corpus only hold between arms on that corpus.
