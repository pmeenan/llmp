<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KVQ4: `kv_cache_encoding = "q4_0"` quality gate

Protocol: [prereg.json](prereg.json) (written 2026-11-16 before any Q4_0 run;
executed as written). Q4_0 K/V is lossy by design, so native Q4_0 (N4) is held
to llama.cpp's own Q4_0 K/V cost against its F16 truth T (the family's
governing `reference-PHASE.jsonl`), plus the family's F16 allowance. Arms:
R_g = llama.cpp v0.6.0, same pinned image and IDs, `type_k = type_v = q4_0`,
flash attention on, batch = ubatch = g in {512, 64, 2048} (all three ran);
N4 = this tree's `llmp-runtime`, `kv_cache_encoding = "q4_0"`, 512-row
chunks, one slot; N16 = the same build, key absent (F16). Metrics: h hard
mismatches (two-way 0.5-nat rule), a mean |dNLL|, p signed PPL change in
percent, each X against T (`tools/reference/logits.py compare`).

Bounds (`bounds-FAMILY-PHASE.json`, written from the R_g compares only, before
the first N4 run, never edited): h <= max_g h(R_g) + F16 bound; a <= (max_g a
+ F16 bound) rounded up to 3 decimals; p <= max_g p(R_g) + F16 |p| bound
(one-sided, rounded up to 4 decimals). SHA-256: muse short `ce0bcd09`,
muse depth `d345eee9`, gptoss short `762fb311`, gptoss depth `b9d3af93`
(full values in the job logs; `results.json` holds every arm's dump hash and
the bounds hash).

## Results (host spark-b; `results.json` has the full numbers)

h / a / p% / PPL of each arm against T:

| arm | muse short | muse depth | gptoss short | gptoss depth |
| --- | --- | --- | --- | --- |
| T (PPL) | 12.2024 | 14.0247 | 19.3874 | 63.6807 |
| R512 | 34 / 0.176 / +2.77 | 260 / 0.189 / +2.73 | 174 / 0.520 / +18.97 | 2734 / 0.738 / +39.94 |
| R64 | 28 / 0.168 / +4.39 | 248 / 0.187 / +2.71 | 198 / 0.511 / +17.88 | 3139 / 0.873 / +74.86 |
| R2048 | 27 / 0.167 / +3.82 | 266 / 0.185 / +2.64 | 195 / 0.495 / +15.13 | 3126 / 0.884 / +78.29 |
| N16 | 0 / 0.046 / +0.05 | 0 / 0.052 / -0.15 | 78 / 0.319 / +11.05 | 1615 / 0.523 / +31.77 |
| N8 (diagnostic) | 0 / 0.049 / +0.14 | 1 / 0.055 / -0.16 | 61 / 0.277 / -1.23 | 1574 / 0.506 / +22.01 |
| N4 | 43 / 0.195 / +2.93 | 338 / 0.214 / +2.98 | 428 / 1.091 / +106.73 | 5498 / 1.532 / +227.64 |
| bounds h / a / p | 43 / 0.247 / 6.39 | 284 / 0.264 / 4.73 | 531 / 0.971 / 57.22 | 7342 / 1.447 / 127.57 |
| N4 verdict | PASS (h at its limit) | FAIL (h) | FAIL (a, p) | FAIL (a, p) |

Quality cost, PPL(N4)/PPL(N16) - 1 and PPL(R512)/PPL(T) - 1:

| family, phase | N4 / N16 | R512 / T |
| --- | --- | --- |
| muse short | +2.88% | +2.77% |
| muse depth | +3.14% | +2.73% |
| gptoss short | +86.16% | +18.97% |
| gptoss depth | +148.64% | +39.94% |

Decision tree (both families fail, so it ran): the plan selects
`ggml.flash_attn_ext.vec_q4_0` (616 nodes Muse, 424 gpt-oss, `gate.sh plans`
with `--debug-plans`; `vec_q8_0` and no `vec_q4_0` for q8_0). Native q8_0
(N8) tracks N16 on both families. Extra: N4 against R512 directly
(PPL +0.15% short, +0.25% depth on Muse; +73.8% short, +134.1% depth on
gpt-oss, top-1 agreement 0.60 and 0.42).

- **Muse (dense, D128): fails only the depth hard-mismatch bound, 338 > 284.**
  PPL and mean |dNLL| are within bound and N4's PPL sits within 0.25% of
  llama.cpp's own Q4_0 (R512). The bound is tight (R_g's worst 266 + F16's 18);
  N4 exceeds R_g's worst by 72 hard mismatches. Not loosened; this is a miss
  of the pre-registered rule, not evidence of a defect.
- **gpt-oss (MoE, D64, sinks, sliding window): fails by a wide margin.**
  N4's loss is several times llama.cpp's Q4_0 loss (short +106.7% vs +15-19%,
  depth +227.6% vs +40-78%) while native q8_0 is fine, so the quantized-path
  loss specific to this family is a defect to debug (candidates, not yet
  tested: sinks or sliding-window handling of the Q4_0 vector kernel at D64,
  the D64 Q4_0 quantizing store). Not fixable by this gate run (see the
  debugging rounds and the outcome below).

Speed note (not a gate; Muse C1, 8,192 deep, 128 tokens, one run each,
`--gpu`): decode 14.83 tok/s N16 vs 14.51 tok/s N4 (0.98x); prefill 896 vs 507
tok/s (0.57x; round 1, when Q4_0 prefill attention ran the vector kernel;
round 2's reading is below).

## Files and jobs

`gate.sh` (this gate's driver; also `ref` compiles the modified
`tools/reference/llamacpp_logits.cc` inside the unchanged pinned image, so the
image pin is untouched), `bounds-*.json`, `results.json`. Shared edit:
`../m35-qwen38-27b/native.py` takes `F1_KV_ENCODING` (default `f16`, output
byte-identical). Jobs on spark-b: `kvq4-build`, `kvq4-muse-r512s`,
`kvq4-muse-rg`, `kvq4-gptoss-rg`, `kvq4-muse-nat`, `kvq4-gptoss-nat`,
`kvq4-muse-diag`, `kvq4-gptoss-diag`, `kvq4-muse-speed` (the only `--gpu`).
Raw dumps were deleted afterwards; the families' `qg/kvq4-compare-*.json`
reports (with dump hashes) were kept.

## Debugging round 1 (2026-11-16, labelled amendment; bounds unchanged)

- GGML patch 0024 (RE-075): the vector kernel's Q4_0 key product now uses
  signed codes. `kv_quant_gpu_test`'s new outlier-and-sinks cases: NMSE
  1.0e-4 to 6.8e-4 before (spark, job `kvq4-pre`), 1.0e-5 to 2.3e-5 after
  (spark-b `kvq4-fixbuild`; RTX 3080 Ti the same).
- gpt-oss short N4 with 0024 (spark-b `kvq4-gptoss-fix`): h 434 / a 1.165 /
  p +137.7% against bounds 531 / 0.971 / 57.22: still FAIL (a, p). The patch
  is a real kernel fix but not this defect.
- Localization (diagnostic env, removed from the tree; spark `kvq4-split5`,
  short): Q4_0 on the sliding-window layers only, Q8_0 on the rest, h 207 /
  a 0.627 / p +41.4%; on the full layers only, 262 / 0.769 / +51.7%. The
  excess loss is spread over both layer kinds (not a ring or window defect).
- Not yet run with 0024: gpt-oss depth, Muse short and depth.

## Debugging round 2: Fix A (2026-11-16, labelled amendment in prereg.json; bounds unchanged)

Change: attention of several query rows over Q4_0 K/V (prefill chunks, a
verify that is not row-invariant) decodes the read cells into a transient F16
tensor (`llmp.kv_decode.f16`, kernels/ggml/kv_quant.h) and runs the F16
attention kernels, as llama.cpp's selector does beyond two rows (its
`launch_fattn` need_f16_K/V), so N4 and R_g now share their prefill
arithmetic; one-row attention keeps `ggml.flash_attn_ext.vec_q4_0` (with
0024). Plan check (`gate.sh gptoss plans n4`, spark-b `kvq4-r2-gptoss`
step 1): 704 kv_decode lines, prefill attention `mma_common`, 72
`vec_q4_0` (decode). The decode kernel equals the reference executor's
decode value for value (`kv_quant_gpu_test`, GB10 and RTX 3080 Ti).

N4 (round 2) against T, h / a / p%, verdicts against the unchanged bounds
(spark-b `kvq4-r2-muse`, `kvq4-r2-gptoss`; `results.json` key `N4-r2`):

| family, phase | N4 round 1 | N4 round 2 | bound h / a / p | verdict |
| --- | --- | --- | --- | --- |
| muse short | 43 / 0.195 / +2.93 | 34 / 0.199 / +3.49 | 43 / 0.247 / 6.39 | PASS |
| muse depth | 338 / 0.214 / +2.98 | 313 / 0.208 / +3.05 | 284 / 0.264 / 4.73 | FAIL (h) |
| gptoss short | 434 / 1.165 / +137.7 (0024) | 386 / 0.946 / +74.83 | 531 / 0.971 / 57.22 | FAIL (p) |
| gptoss depth | 5498 / 1.532 / +227.6 | not run (fail fast) | 7342 / 1.447 / 127.57 | — |

Fix A halves gpt-oss's excess loss (+137.7% to +74.8%) but it stays about
four times llama.cpp's own Q4_0 cost (R512 +19.0%); Muse depth still misses
the hard-mismatch bound by 29 (R_g's worst 266).

**Outcome (the amendment's "refuse" branch):** `kv_cache_encoding = "q4_0"`
refuses at configuration for every model (runtime `ResolveSettings`,
`components::kKvQ4Refusal`). Patch 0024, the decode kernel, Fix A and the
state plumbing stay, tested at component and kernel level. Remaining
suspects, now plan item KVQ4-2: the quantizing store on real gpt-oss K
(attention-K bias and per-head outliers; compare stored blocks and decoded
K with llama.cpp's cache on the same prompt), and the fused RoPE-store with
YaRN's unrounded rotation (Q rotated by the separate RoPE node, K by the
fused store: check they agree on gpt-oss's real rows), then the sinks and
window handling of one-row decode.

Speed note, round 2 (not a gate; Muse C1, 8,192 deep, 128 tokens, one run
each, spark-b `kvq4-r2-speed`, `--gpu`, the pre-refusal binary): prefill
900.9 tok/s N16 vs 893.4 N4 (0.99x; round 1 0.57x), decode 14.76 vs 14.67
tok/s (0.99x).

## Debugging round 3: KVQ4-2, the Hadamard-rotated cache (2026-11-17, labelled amendment in prereg.json; bounds unchanged)

Method (AGENTS.md rule 13, a diff against the reference): the pinned
llama.cpp (v0.6.0 image, `--cache-type q4_0` and `f16`) ran the gpt-oss
short prompt with an eval callback dumping every tensor of the first
512-token ubatch (scratch `llamacpp_kvdump.cc`, a copy of
`tools/reference/llamacpp_logits.cc`; spark `kvq4-2-lcppdump`), and the
dumps were compared layer by layer with the GGML reference quantizer in
NumPy.

**First divergence: the stored blocks themselves.** llama.cpp's Q4_0 K cache
of every layer equals the reference quantization of `H · Kcur`, not of
`Kcur` (99.99% of blocks identical to `quantize_row_q4_0_ref(H · Kcur)`,
0% to `quantize_row_q4_0_ref(Kcur)`; the same for V with H of 64), where H
is the orthonormal Sylvester Walsh–Hadamard matrix of the head size. Since
PR 21038 (`llama-kv-cache.cpp` `attn_rot_k`/`attn_rot_v`, `llama-graph.cpp`
`build_attn`, `llama_mul_mat_hadamard`), a quantized K or V cache whose head
size is a multiple of 64 stores rotated keys and values: Q and K are rotated
after RoPE (the scores are unchanged, H orthonormal), V before its store, and
the attention output is rotated back (H = Hᵀ = H⁻¹). Our store quantized
the unrotated rows (its blocks equal the reference quantizer's, as the
component tests say); the kernels after the store are equivalent.

Why it matters on gpt-oss and not on Muse: gpt-oss's keys have per-head
channel outliers of 10x to 94x the block median (Muse's keys have none to
speak of), and a Q4_0 block's scale is its largest magnitude, so the other 31
channels of an outlier's block lose their precision. On llama.cpp's own
Kcur of the 36 layers, Q4_0's decoded-K rel RMS error is 0.130 unrotated and
0.072 rotated (V 0.088 to 0.086): the rotation spreads every outlier over its
whole head before the blocks are cut. llama.cpp's K-only and V-only Q4_0
arms (gate.sh `ref ... --cache-type-k q4_0`, spark `kvq4-2-lcppsplit`, short):
K q4_0 h 171 / a 0.506 / p +8.72%, V q4_0 140 / 0.452 / +28.83%, q8_0 both
77 / 0.301 / +10.28% (both-Q4 R512 +18.97%): gpt-oss's teacher-forced PPL
swings about 10% between any two arithmetic variants of either engine, so
only the four-fold gap was a defect, and these arms are recorded, not bounds.

**Change (generic, in the shared component).** `attention.dense` with
`kv_encoding = "q4_0"` rotates each head of Q and K after their norms, RoPE
and scales by the Hadamard matrix of the largest power of two dividing
`key_dim` (64 to 512), each 64 values of V before the store, and the joined
attention output back, through the existing `ggml.mul_mat.fwht` transform
and `StepContext::Hadamard` constant (`attention_core.h EmitHadamardRows`;
the scalar reference does the same in double, `HadamardRowsRef`). The
quantizing stores, the F16 decode of several-row attention and the one-row
vector kernel read the rotated blocks unchanged. (The injected drafter cache
stays F16: `Shapes` refuses a quantized injected cache, so that rotation branch
is unreachable today.) `q8_0` is unchanged: its gates track F16 on both
families, and the rotation would add four transforms a layer for nothing
measured.

**Round 3 results.** N4 (rotated) against T, h / a / p%, against the unchanged
bounds; the spark-native build `7f60ac41…` (gpt-oss on spark, job
`kvq4-2-gate-gptoss3`; Muse on spark, job `kvq4-2-gate-muse`; `results.json`
key `N4-r3`; the plan check `kvq4-2-plans`: 1,712 `ggml.mul_mat.fwht` beside
432 `llmp.set_rows.grouped_quant`, 704 `llmp.kv_decode.f16`, 72 `vec_q4_0`):

| family, phase | N4 round 2 | N4 round 3 | llama.cpp R512 | bound h / a / p | verdict |
| --- | --- | --- | --- | --- | --- |
| gptoss short | 386 / 0.946 / +74.83 | 176 / 0.462 / −1.50 | 174 / 0.520 / +18.97 | 531 / 0.971 / 57.22 | PASS |
| gptoss depth | — (round 1: 5498 / 1.532 / +227.6) | 2715 / 0.748 / +22.75 | 2734 / 0.738 / +39.94 | 7342 / 1.447 / 127.57 | PASS |
| muse short | 34 / 0.199 / +3.49 | 28 / 0.162 / +3.24 | 34 / 0.176 / +2.77 | 43 / 0.247 / 6.39 | PASS |
| muse depth | 313 / 0.208 / +3.05 | 247 / 0.181 / +2.42 | 260 / 0.189 / +2.73 | 284 / 0.264 / 4.73 | PASS |

gpt-oss's Q4_0 cost is now llama.cpp's own (short 176 vs 174 hard
mismatches, depth 2715 vs 2734; PPL within gpt-oss's 10% arithmetic swing,
closer to truth than the reference in both phases).

**Outcome:** all four cells pass under the unchanged bounds (Muse short 28 vs
43, depth 247 vs 284, both below the F16-reference-plus-bound and within
0.03 of llama.cpp R512 on PPL), so the preregistered accept branch applies:
`q4_0` KV serves dense attention at head sizes 64 and 128 (gpt-oss, Muse), as
a per-alias quality-for-speed mode, off by default. Head size 256 (Gemma,
softcap) still refuses at setup; it is an open plan item, not a final outcome.

Review follow-ups: the emitted rotation is covered by the model gates above and
the reference rotation by `q8_state_test`, but no catalog parity case compares
Emit with Reference for q4_0 (D64 with sinks and window, D128, a shared
`kv_layer`); it is listed with the D256 gate in plan.md. After the rebase onto
main (GGML patch 0025, skip-hidden vector attention) the targeted tests passed
(308/308, spark job `kvq4-2-rb2`) and the gates were rerun on the rebased build
(job `kvq4-2-post3`, build `ea42bce4…`): all four cells reproduced bit-identical numbers (gpt-oss 176 / 2715 hard, Muse 28 / 247), so patch 0025 changes nothing here.

Speed note, round 3 (not a gate; Muse C1, 8,192 deep, 128 tokens, two
readings per arm alternating, spark-b `--gpu`, current main after the StableID reseal, jobs `kvq4sp-speed`/`kvq4sp-speed1`): decode q4_0 15.15 and 15.08 tok/s, F16 15.23 and 14.91 tok/s (means 15.12 vs 15.07, 1.00x; ranges overlap). Order was q4_0, F16, q4_0, F16 (the first F16 reading reran after a stale-directory failure). q4_0 KV is speed-neutral at this depth on Muse; it is a quality-for-speed trade only in memory (KV bytes), not decode speed.
