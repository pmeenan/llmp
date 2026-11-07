<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GGML's vector attention read its queries before their producer finished, under PDL (M3.5 slice X3, 2026-11-07)

F16e found that Gemma 4 E4B's history-copy verify parted from single-row
decode at solo margins of 4.3–5.2 nats
([F16e, section 5](../m35-f16-gemma4-e4b/README.md#open-bug-for-x3-history-copy-verify-parts-from-decode)).
X3 traced that to a launch-ordering race in GGML's vector flash attention under
programmatic dependent launch (PDL). The fix is GGML patch 0017
([RE-069](../../rough-edges.md), [upstream note](../../upstream/ggml.md#vector-flash-attention-loads-queries-before-its-pdl-wait)).

Every run was a `spark-job` job on `spark` (`spark-c4e2`). The fix is worktree
`m35/x3-fix`, uncommitted: first on main `76186b9d` (F16e), then rebased onto
`e20f7968` (VQ's bounds-v4), whose build every approval-bearing run below used
(runtime `afc46088…`), and last onto `73ba73bb` (docs and the E4B speed
recipe only; the runtime is the same `afc46088…`). Diagnostics ran in throw-away worktrees (main
`c207070d`, and the same with an F16 snapshot), since deleted.

## 1. Is it the query-head group? No

Llama 3.2 1B (32 query heads over 8 KV heads, so group 4, like E4B) has history
rows on by default. Its multi-row verify was checked teacher-forced: 1,024
passage IDs, llama.cpp's tokenization. Owner 0 verifies K rows a step and
owner 1 decodes the same IDs one a step. The statistics were compared with
llama.cpp's own ubatch-K against ubatch-1 statistics on the same GGUF and IDs
(`tools/reference/batch_sensitivity.cc` in the pinned image). "Hard" means an
argmax change at a one-row margin above 0.5 nats.

| Model (main `c207070d`) | K | mean KL | argmax changes | hard | llama.cpp (mean KL / changes / hard) |
| --- | ---: | ---: | ---: | ---: | --- |
| Llama 3.2 1B Q4_K_M | 4 | 7.5e-4 | 24 | 0 | 8.2e-4 / 13 / 0 |
| Llama 3.2 1B Q4_K_M | 8 | 7.8e-4 | 20 | 0 | 8.4e-4 / 21 / 0 |
| Llama 3.2 1B Q8_0 | 4 / 8 | 7.4e-4 / 7.6e-4 | 25 / 17 | 0 / 0 | (Q4_K_M's) |
| Qwen2.5 0.5B FP16 (group 7) | 4 / 8 | 5.2e-6 | 2 | 0 | not run |
| Gemma 3 4B QAT (group 2, control) | 4 | 7.68e-3 | 43 | 3 (1.701) | 7.68e-3 / 43 / 3 (1.701) |
| Gemma 3 4B QAT | 8 | 6.64e-3 | 45 | 3 | 6.64e-3 / 45 / 3 |
| **Gemma 4 E4B Q8_0** (F16 snapshot) | 4 | **0.854** | **261** | **166 (16.5)** | 1.95e-3 / 12 / 0 |

No served model was affected: the served dense decoders match llama.cpp,
and Gemma 3 matches it to every printed digit. E4B is far outside its
reference.

## 2. Localizing it

- **By row.** In each E4B multi-row step, rows 0, 2, 4, ... are wrong (mean KL
  1.7–3.9) and the odd rows match. This holds at K 2, 4 and 8, and also with
  the multi-row steps run as prefills. A one-position offset keeps the parity
  of the row within its step, not of the position.
- **By layer** (the spec cut to N layers). Layers 0–23 are clean. Layer 24, the
  first KV-shared layer, breaks. The per-layer side rows are therefore not the
  cause: every layer reads them.
- **Not** CUDA graphs (off: unchanged), placement (1 MiB padding after every
  activation: unchanged) or the shared layer reading its owner's cells before
  they are stored (cells written by an earlier probe step: unchanged).
- **Run to run.** The broken rows' statistics changed between identical runs;
  the odd rows' did not.
- **PDL.** With GGML's PDL launches off, E4B matches llama.cpp (2.2e-3, 0 hard).
  Launching only `flash_attn_ext_vec` without PDL fixes it too. Of the other
  kernels tried that way (the query's norm/rope, MMVQ, Q8_1 quantize, RMS norm,
  the attention's combine), none does; the norm/rope comes closest (mean KL
  0.195), since its own launch then waits for its predecessor.
- **SASS** (`cuobjdump -sass`). `flash_attn_ext_vec<256, 2, F16, F16>` issues 8
  `LDG.E.128.CONSTANT` loads before `ACQBULK` (griddepcontrol.wait): its first
  query column's, the second column's coming after the wait. D128 has one such
  load (first column). At D192 the 12 early loads cover both columns, and every
  row raced there (section 3). Unpatched, the committed `tools/pdl_audit.py`
  finds these 5 functions and no other (job `x3r-audit-unpatched`, the review's,
  which printed 10 because `fattn.cu` is compiled into two targets; the tool
  now counts each function once, and job `x3u-pdl-red2` repeats it: the same 5,
  plus the test's deliberately early control kernel).
- **Why only the KV-shared layers.** A trace (nsys, graphs off) shows the
  ordinary layers' attention preceded by the grouped K/V cache store. In the
  shared layers the query's norm/rope launches straight into the attention,
  and the attention starts before the norm/rope ends.

**Cause.** GGML lets every kernel's successor launch at once and makes it wait
before reading. The vector kernel loads its queries through
`ggml_cuda_memcpy_1`, whose `__restrict__` const source lets NVCC 13.4 make the
loads invariant and schedule some of them above the wait. At two or more rows
a step, the rows those loads serve read queries their producer had not
finished writing.

**The same class elsewhere.** Other loads of a predecessor's output still go
through `__restrict__` const pointers under PDL: `quantize_q8_1_to_shared`
(the vector kernel's quantized-K branch, `fattn-common.cuh`) and
`ggml_cuda_memcpy_1`'s K, V and mask loads in the tile and MMA kernels. NVCC
schedules them after the wait today (the audit's 0, and the test's quantized-K
and produced-key cases pass unpatched), so they are safe only by the current
schedule. They are not patched; the audit, now run by `tools/check spark`, is
their guard.

Where it can occur: GGML's vector attention at 2–16 query rows (decode-shaped
steps: verifies, short prompt tails, joined decode waves) right after the
kernel producing the queries. In production that is E4B's KV-shared layers.
E2B's are the same kind, but E2B groups eight query heads a KV head, and the
lowering sends a D256 or D512 attention whose group is above 4 to the MMA
kernel (`src/kernels/ggml/lower.cc`, the attention selection after its D256
group-2 and group-3/4 branches; `capabilities.cc` `AcceptsAttentionMma`).
Prompt chunks of 512 rows take MMA, and one-row decode takes the one-column
kernel. The standing gates therefore never ran the raced shape, and reproduced
F16e's numbers to the printed digits after the fix (section 4).

## 3. The fix: GGML patch 0017

`ggml_cuda_memcpy_1_ordered` is `ggml_cuda_memcpy_1` with `GGML_CUDA_RESTRICT`
pointers: empty under PDL on Hopper and newer, `__restrict__` otherwise. The
macro is now defined before the device helpers. The vector kernel's four
query loads use it. Copies and arithmetic are unchanged. Lock: patch
`79a7cfa6…`, prepared tree `c49e376c…`.

**Speed.** A first form dropped `__restrict__` from `ggml_cuda_memcpy_1`
itself. The rule was pre-registered (`speed-rule.txt`, SHA-256 `b8d253a5…`,
printed first in the jobs): tools/speed_gate.py, tier 1, 2 ABBA blocks a
family, pass at no more than +1.0% on every gated metric, scope the fix
otherwise. The broad form's screen charged Gemma 3 4B's C2 decode +1.06%, so
the fix was scoped to the loads that read a predecessor's output.

| Family (old main `76186b9d` against new) | broad form (job `x3-speed1`) | scoped patch 0017 (job `x3-speed2`) |
| --- | --- | --- |
| gemma3 C1 decode / prefill / wall | +0.21% / −0.45% / −0.10% | −0.12% / −0.23% / −0.22% |
| gemma3 C2 decode / prefill / wall | **+1.06%** / +0.46% / **+1.47%** | −0.53% / −1.35% / −0.81% |
| gemma26 C1 decode / prefill / wall | −0.15% / −0.41% / −0.27% | +0.00% / −0.53% / −0.23% |
| gemma26 C4 decode / prefill / wall | −0.24% / −0.34% / −0.30% | +0.22% / −0.27% / −0.13% |
| qwen38-gguf C1 / C2 / C4 decode | +0.14% / −0.18% / −0.51% | −0.07% / +0.06% / +0.96% (sd 1.60%) |
| qwen38-gguf C1 / C2 / C4 wall | +0.09% / +0.11% / −0.08% | +0.01% / +0.26% / +0.41% |

What these numbers are, and are not:

- **The tool's verdicts are INVALID for gemma3 and gemma26** (both screens) and
  INCOMPLETE for qwen38-gguf. Every gemma3 and gemma26 request reported one
  cached prompt token, in both arms. Every chat prompt starts with the same
  template tokens, and the runtime reused one of them from an earlier request.
  The protocol allows a family `template_prefix_tokens` cached tokens, and
  allowed Gemma none, so it refused every run. That is a harness assumption
  this main no longer meets, not a difference between the arms. X3 sets the
  tolerance to 1 for the two families (`tools/speed_gate.py`) for later runs.
  Which change began reusing the token was not traced. The records above were
  taken before that change, so their verdicts stay INVALID.
- **The pass is X3's reading of the 2-block means**, not a tool verdict. Every
  scoped metric is at most +0.96%. Tier 1 at 2 blocks shows "no gross
  regression" only: for example qwen38-gguf C4 decode's sd is 1.60% and its
  upper bound +16.47%, so it cannot tell 0% from 3%.
- **The broad form's +1.06% is one 2-block screen, not a confirmed cost.** The
  same old binary measured gemma3 C2 decode 186.30 tok/s in `x3-speed1` and
  178.67 in `x3-speed2`, a 4.3% host drift between screens.
- The screens ran on the scoped tree at base `76186b9d`. The rebase onto
  `e20f7968` changed only docs and a test, so the final runtime was not
  screened again.

**E4B's own speed** (job `x3-e4b-ab2`, F16e's `gate.sh speed` and `batch`;
unpatched main `e20f7968`, runtime `28698910…`, against patched `afc46088…`, in
the order unpatched, patched, patched, unpatched). These runs used an explicit
4,096-row prompt chunk: the harness then lacked `F1_CHUNK=0`, which main
`73ba73bb` now sets, so they are not the policy's 512-row chunk and not
comparable with F16e's README figures. At that chunk, patched and unpatched are
equal:

| Metric | unpatched | patched |
| --- | --- | --- |
| 8K prefill (tok/s) | 2,354–2,376 | 2,348–2,356 |
| 32K prefill (tok/s) | 1,937–1,944 | 1,934–1,946 |
| 8K / 32K decode (tok/s) | 29.0–29.3 / 12.4 | 28.9–29.4 / 12.4 |
| C1 / C2 decode (tok/s) | 37.9–38.0 / 62.7–63.3 | 37.7–37.9 / 62.9–63.2 |

C4 decode is bimodal, at about 90 or about 101 tok/s, in both arms (job
`x3-e4b-ab3`, six alternating runs: patched 90.3, 95.4, 98.8; unpatched 90.3,
102.0, 102.9). At the policy chunk, main reproduces F16e's figures (job
`e4bs-chunk-ab2`, another slice's).

Checks on the scoped build:

- **`GgmlPdlOrderTest`** (new, `tests/unit/ggml_pdl_order_gpu_test.cc`, three
  tests). A slow test-only PDL producer (`tests/support/pdl_slow_copy.cu`)
  writes the queries, or the keys, over zero bytes. The attention runs straight
  after it and is compared bit for bit with a rerun on a drained stream.
  - **Vector attention, queries produced:** each vector entry point at every
    head size it serves (F16 keys at D64–D256, Q8_0 keys at D64/128/256), 1–5
    rows. Unpatched, it failed **30 rows in 12 cases** (D128, D192 and D256 at
    2–5 rows: the first column's rows at D128 and D256, every row at D192), the
    same in two runs (job `x3u-pdl-red3`). The one-row, D64 and Q8_0 cases never
    failed. Patched: 0 (job `x3f-pdl4`, main `73ba73bb` plus X3, the same runtime
    `afc46088…`).
  - **Keys produced:** the D256 vector kernel and the GQA2 and group-8
    tensor-core kernels at 1, 2, 4 and 16 rows. 0 rows raced, unpatched and
    patched: their K loads come after the wait today.
  - **Rows 1 and 2:** one row takes the one-column kernel, which loads nothing
    early. Two rows did race; the first version of the test missed it because a
    kernel's first launch loads its module (CUDA's lazy loading) and outlasted
    the producer's 0.5 ms spin, and the two-row cases came first. That version
    failed 26 rows in 9 cases (3–5 rows; jobs `x3-pdl-red3`, `x3u-pdl-red2`). A
    throw-away exploration (job `x3u-explore2`: the first launch of the early
    reader read late, every later one early; the first two-row shape read late,
    every later two-row shape early) showed it. The test now warms every kernel
    and spins about 2 ms.
  - **Positive control** (`AnEarlyReaderSeesTheOldBytesSoPdlIsActive`): a
    kernel that reads before its wait, after the slow producer, read all 4,096
    words before the producer wrote them, unpatched and patched. So PDL let it
    start early, and the cases above are live.
- **SASS audit** (`tools/pdl_audit.py`, new, with `tools/tests/test_pdl_audit.py`;
  `tools/check spark` runs it over the cross build's deployed runtime):
  - accesses before a function's last wait: 5 GGML functions unpatched (every
    CUDA object, job `x3u-pdl-red2`); 0 in the patched runtime (job
    `x3f-pdl4`) and, with the first form of the tool, in every patched object
    (job `x3f-scoped1`);
  - 27 `llmp_fused.cu` kernels trigger their successor and never wait. All are
    launched with plain `<<<>>>` (or a cluster attribute only), so without the
    PDL attribute; the tool lists them as warnings.
- **E4B teacher-forced, the patched build:** K=4 gave mean KL 1.62e-3, 21 argmax
  changes, 0 hard (llama.cpp 1.95e-3 / 12 / 0). K=8 gave 1.54e-3 / 23 / 0
  (llama.cpp 1.51e-3 / 19 / 0).
- **`KvSharedVerifyEquivalenceGpu`** (new, in
  `tests/unit/verify_equivalence_gpu_test.cc`): the committed form of that
  check, so the raced shape stays gated. E4B Q8_0 is imported from its staged
  GGUF. It verifies the VQ passage's 2,048 IDs 4 and 8 rows a step against its
  decodes, within llama.cpp's ubatch-4 and ubatch-8 statistics.
  - The bounds (`bounds.json`, SHA-256 `052d6439…`) are VQ's v2 rule,
    unchanged. They were written before the golden's runs and the test's first
    run. llama.cpp's K=4/8 statistics on 1,024 other IDs (section 1) and the
    patched K=4 result above were already known.
  - The golden is `golden/batch_sensitivity.json`, made by
    `tools/reference/batch_sensitivity_golden.sh` (`tokenize`, `run-k`,
    `pack-k`). Its IDs are VQ's, from Gemma 3's GGUF tokenizer. The first 1,024
    equal E4B's own llama.cpp tokenization of the same passage (`x3-ref1`); the
    rest were not compared.
  - Result: pass at both K in both regions (job `x3f-kvshared3`, 20 of 20 with
    `GgmlPdlOrderTest` and `Gemma4SmallModelsTest`; again in `x3f-final1` on
    the rebased tree):

  | K, region | mean KL (llama.cpp) | argmax changes (llama.cpp) | hard (llama.cpp) |
  | --- | --- | --- | --- |
  | 4, positions 0–1,023 | 1.62e-3 (1.95e-3) | 21 (12) | 0 (0) |
  | 4, positions 1,024–2,047 | 1.43e-3 (1.59e-3) | 16 (19) | 0 (1) |
  | 8, positions 0–1,023 | 1.54e-3 (1.51e-3) | 23 (19) | 0 (0) |
  | 8, positions 1,024–2,047 | 1.32e-3 (1.67e-3) | 22 (21) | 0 (0) |

  The committed test was not run on an unpatched build. Section 1's check (1,024
  other IDs, K=4) on the unpatched F16 snapshot gave mean KL 0.854 and 166 hard
  changes, far past these bounds.

## 4. Re-gates and approvals

Every F16e gate re-ran on the rebased scoped build (main `e20f7968` plus X3,
runtime `afc46088…`, job `x3f-regate3`), with the 666-tensor imports and
F16e's pre-registered bounds unchanged. Each reproduced F16e's numbers to the
printed digits. (The first re-gates, `x3f-regate-a` and `x3f-regate-b2`, ran the
broad form's runtime `341aa1ee…` and gave the same numbers.)

| Format | Gate | Result |
| --- | --- | --- |
| E4B Q8_0 (`b1d9b230…`) | short and depth vs llama.cpp's five geometries | 10 of 10 (short 0.214 / 18 / +2.12% vs 512; depth 0.105 / 35 / −0.64%) |
| E4B Q4_K_M (`9ec0a562…`) | quality vs transformers BF16 | pass 0.79977 / 160 / +9.34% (agreement vs llama.cpp still fails, 0.280) |
| E4B BF16 GGUF (`f55c162d…`) | vs llama.cpp; vs transformers BF16 / F32 | pass 0.040; 0.090 / 0.027 |
| E4B qat UD-Q4_K_XL (`248bf443…`) | vs llama.cpp | pass 0.125 / 7 |
| E4B google qat q4_0 (`683d6200…`) | vs llama.cpp | pass 0.079 / 1 |
| E4B BF16 safetensors (`78fff840…`) | vs transformers BF16 / F32 | pass 0.094 / 0.029 |
| E2B Q8_0 (`69a38355…`) | vs its own five geometries | **FAIL** as before: PPL +4.0 / +4.8 / +4.8 / +5.8% against 3.911%; passes only against llama.cpp's flash-attention-off run |

The five E4B GGUFs are approved again on those results (`src/runtime/approvals.cc`,
C4 at 8K, inventories and spec as `Gemma4SmallModelsTest` pins them; the
approved runtime is the re-gated `afc46088…`). E2B is not approved. Its
failure is unchanged by the fix and does not involve the vector kernel: open
as F16f.

**History rows** stay off by default for per-layer-input and KV-shared targets.
The teacher-forced verify now matches llama.cpp's batch statistics, but no
S3g-style gate (free generations' quality, speed) has run on E4B.

## 5. The VQ invariant test on Gemma 26B-A4B

On main `76186b9d`, `VerifyEquivalenceGpu.MultiRowStepsAreInvariantBitForBit/gemma26`
failed both unpatched and patched (two-row against four-row max |Δ| 3.3933
against bounds-v3's 2.872, two runs of each, job `x3-vq26`). Main `e20f7968`
re-gated that check on quality (bounds-v4). On the rebased tree it passes,
with the X3 `Parity()` refactor and `KvSharedVerifyEquivalenceGpu` in the same
binary (job `x3f-final1`: 25 of 25, and the shared `-L gpu -LE 'models|timing'`
set 566 of 566).

## Files

In the repository (worktree `m35/x3-fix`, uncommitted): this directory
(`README.md`, `bounds.json`, `golden/`), GGML patch 0017 with its lock entry,
`tools/pdl_audit.py` and its test, the `tools/check spark` step, the
`tools/speed_gate.py` tolerance, the two new GPU tests and
`tests/support/pdl_slow_copy.{h,cu}`, the restored approval rows, the golden
generator's `run-k` and `pack-k`, and the docs named in the record.
