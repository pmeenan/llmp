<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11 (part 1): Llama 3.3 70B in vLLM's 4-bit formats (M3.5, 2026-11-13)

Llama 3.3 70B Instruct runs on the shared dense decoder (`llama` mapping, no
per-family code) from three 4-bit checkpoints:

- AWQ;
- act-order GPTQ (`desc_act`);
- act-order compressed-tensors (`actorder: group`).

Each is judged against vLLM on the same weights, and against an FP32 forward
of the same weights (the truth arm, owner rule of 2026-11-13). Nemotron 3
Super, F11's second half, is not in this slice (section 7).

Everything ran on `spark` (`spark-c4e2`, GB10, driver 580.178.04) as
`spark-job` jobs from the worktree `m35/f11` on main `3e539765`. The logs are
in `~/.local/share/llmp/jobs/f11-*/log` on `spark`.

- The final source built twice, as `8f6a01b3…` on `spark` (AWQ speed, `f11-s1`) and
  `02f231e3…` on `spark-b` (quality `f11-g5`, act-order speed `f11-s2`).
- G4's exclusive gates held `spark`, so the act-order runs moved to `spark-b`. The
  checkpoints and artifacts went over the direct link.
- Earlier binaries carried the experiments of section 4 and are history.

## Verdicts

(Quality figures are mean |ΔNLL| against the FP32 truth, native against vLLM's
best geometry. Hard mismatches against the truth are 0 everywhere.)

| Item | AWQ | GPTQ (act-order) | compressed-tensors (act-order) |
| --- | --- | --- | --- |
| Imports and runs (runtime chat route; not approved) | yes (`490515f2…`) | yes (`987138d0…`) | yes (`f2e99c29…`): only after the two import and tokenizer fixes of section 2 |
| Quality, short (1,023 targets) | **fail**: 0.0046 against vLLM's 0.0027 | pass by truth: 0.0053 against 0.0213 | pass by truth: 0.0048 against 0.0204 |
| Quality, depth (9,215 targets) | **fail**: 0.0070 against 0.0030 | pass, both rules: 0.0073 against 0.0234 | pass, both rules: 0.0071 against 0.0229 |
| C1 8K prefill vs vLLM | **−58.3% (fail)** | **−59.9% (fail)** | **−59.6% (fail)** |
| C1 8K decode vs vLLM | **−13.0% (fail)** | **−12.4% (fail)** | **−12.0% (fail)** |
| C2 / C4 aggregate decode vs vLLM | **−31.3% / −58.0% (fail)** | **−34.8% / −59.2% (fail)** | **−35.5% / −59.4% (fail)** |
| Greedy rule at C1–C4 | 0 breaks | 0 breaks | 0 breaks |

**Claims.** No format is approved in `approvals.cc` or served. GPTQ and
compressed-tensors are quality-qualified and not speed-qualified; AWQ is
neither. The speed gap is a recorded exception in plan.md's F11 entry, open
until F11-2 (not owner-accepted).

**F11b-3 is not what F11 needs next.** The act-order formats' end-to-end gap
to their vLLM comparator is the plain `affine.split` kernels' gap, which AWQ
shows with no gather at all (section 5). Removing the act-order input gather
(F11b-3) changes native act-order speed against native AWQ by at most
what the gather costs today: 3.3% (GPTQ) and 2.7% (compressed-tensors) of 8K prefill and 0.1% of decode, measured on the same host against AWQ. What closes the gap to vLLM is the affine products
themselves:

- a real prefill GEMM in place of the decode tile kernel;
- decode GEMV bandwidth;
- multi-row decode.

That work is listed in section 7.

## Inputs and pins

| Item | Identity |
| --- | --- |
| AWQ | `casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14` (GEMM, 4-bit, group 128, zero points, F16 scales, `torch_dtype` float16) |
| GPTQ | `shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8` (GPTQModel 1.4.0-dev, 4-bit, group 128, symmetric, `desc_act`, F16 scales, `torch_dtype` bfloat16) |
| compressed-tensors | `RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812` (pack-quantized, 4-bit, group 128, symmetric, `actorder: group`, BF16 scales) |
| Reference, AWQ | vLLM v0.33.0 (`llmp-vllm-reference:20261103`) |
| Reference, act-order | vLLM `0.1.dev20073+g8e685d198` (`vllm/vllm-openai:qwen38-flash-next`, local image `sha256:fc120ece…`, built 2026-08-26, Mia's pinned launcher image) |
| Truth | [llama_quant_forward.py](../../../tools/reference/llama_quant_forward.py) in `llmp-hf-reference:20261103` (transformers 5.22.1) |
| Corpus and IDs | `m3-reference-corpus.txt` (`55381941…`), the checkpoints' `tokenizer.json` through transformers: BOS 128000, then the text's IDs; `prompts-short.json` `e9faabec…` (1,024 IDs), `prompts-depth.json` `04d208d5…` (9,216 IDs), `ids.i32` `7d73568f…` |
| Pre-registration | [prereg.json](prereg.json); bounds `bounds-{short,depth}-{awq,gptq,ct}.json` |

vLLM v0.33.0 refuses both act-order formats at load. vLLM #54809
(2026-09-08) removed GPTQ group activation ordering ("desc_act=True is no
longer supported") and compressed-tensors `actorder: group`/`dynamic`
(`gptq_utils.py`, `compressed_tensors.py` in the local vLLM tree). The
reference for those two formats is therefore the last vLLM build on these
hosts from before that change.

As a cross-version control, that old build ran the AWQ C1 cell. It was
within 1% of v0.33.0 there:

- prefill 395.0 against 393.3 tok/s;
- decode 5.57 against 5.54 tok/s.

## 1. Method

[gate.sh](gate.sh) holds every step: prompts, import, vLLM dumps and bounds,
truth, native dumps, compare, quality, verdict, and both speed benches.

- **Logit dumps.** Each engine scores the same IDs teacher-forced, with every
  position's full-vocabulary log-softmax (R0's
  [logits.py](../../../tools/reference/logits.py)).
  - vLLM runs one sequence with `--enforce-eager`, `raw_logprobs`, the
    checkpoint's 16-bit K/V and no prefix cache, at three
    `max-num-batched-tokens` geometries: 512, 1,024 and 2,048.
  - Native uses prefill chunks of 512 and F16 K/V.
- **Agreement bounds.** They come from vLLM's own spread over its six
  ordered pairs, per format and phase. They were written by
  `gate.sh vllm-bounds` before any native run of that format; the files'
  mtimes on `spark` precede each format's first native dump.
- **Truth arm.** [llama_quant_forward.py](../../../tools/reference/llama_quant_forward.py)
  runs transformers' own `LlamaDecoderLayer`, `LlamaRotaryEmbedding` and
  `LlamaRMSNorm` in float32, one layer resident, with TF32 off.
  - Each quantized linear is dequantized to float32 by the upstream
    libraries' formulas.
  - The hf image holds none of those libraries, so the script first
    dequantizes every committed upstream golden module of the revision:
    AutoAWQ 0.2.9 (`m35-c9-affine-decode`), GPTQModel 7.8.0 and
    compressed-tensors 0.20.1 (`m35-f11b-actorder-decode`). It refuses to
    run unless each window's SHA-256 is equal. All 2/3/3 goldens were equal.
- **Rule** (prereg.json, owner rule 2026-11-13). A phase passes if native
  passes the agreement bounds against all three vLLM dumps, or if native is
  at least as close to the truth as vLLM. "As close" means:
  - its mean |ΔNLL| is at most vLLM's smallest;
  - its |PPL change| is at most vLLM's largest;
  - its hard mismatches are at most vLLM's largest.
- **Speed.** F1's [bench.py](../m35-qwen38-27b/bench.py), exact-ID
  non-streamed requests against both engines on loopback. vLLM ran with CUDA
  graphs and native with production defaults.
  - C1: 8K prompt, 128 tokens, three repeats, medians.
  - Batch: 1,024-token prompts, 128 tokens, cells 1, 2 and 4, with F1's
    greedy rule.

## 2. What changed

1. **compressed-tensors `weight_shape` companions publish**
   (`src/import/normalize.cc`).
   - The reader validated their shape but nothing received them, so the
     archived RedHatAI checkpoint (and any pack-quantized compressed-tensors
     checkpoint) failed publication: "part publication source disposition
     coverage (tensor 0)".
   - Each is now checked against the quantized weight the reader assembled
     beside it (its `[N, K]`, I64 or I32, non-negative) and recorded as a
     semantic source with its receipt. A disagreeing or orphaned
     `weight_shape` is refused.
   - Tests: `ImportWriterTest.CompressedTensorsWeightShapeIsCheckedAndPublished`
     (publishes, and refuses K 31 against 32).
     `ImportSafetensorsFilesTest.NormalizesCompressedTensorsSymmetricPackQuantized`
     now writes a true shape.
2. **`tokenizer.json`'s `truncation` and `padding` are ignored, not refused**
   (`src/tokenizer/hf.cc`).
   - RedHatAI's file ships `truncation: {max_length: 8196, …}`, and the
     runtime refused to serve it.
   - transformers' fast tokenizer turns both off on every call that does not
     ask for them (`set_truncation_and_padding`). vLLM truncates only with
     `truncate_prompt_tokens`.
   - Test: `HfTokenizer.EncodeCallTruncationAndPaddingAreIgnored`.
3. **F16 cuBLAS products accumulate in F32 and write F32 on the GB10**
   (`src/kernels/ggml/mul_mat_cublas.cu`, `F32Output`).
   - Upstream GGML runs an F16 weight's product with `CUBLAS_COMPUTE_16F` and
     F16 output since Turing. That covers the scoring head of an F16
     checkpoint: 128,256 logits a row, each summed over 8,192 in F16 and
     rounded to F16.
   - On AWQ (F16 head) that alone put native at ten times vLLM's distance
     from the truth: mean |ΔNLL| 0.0238 against 0.0027 (section 4). With F32
     accumulation it is 0.0046 (0.0011 with the reverted F16 tiles of
     section 4 as well).
   - BF16 products already accumulated in F32. The change reaches every F16
     dense or dequantized-to-F16 cuBLAS product of every model on the GB10;
     section 8 measures it. Other NVIDIA parts keep upstream's F16 output.
   - Tests: `GgmlCublasTest`'s pool peaks (the F16 output temporary is gone),
     the alignment of kqv, and the tight-scratch refusal.
4. **Test coverage** for affine zero points on the device: every group's own
   4-bit zero, through the vector, tile and F32 tile products
   (`DecodeGpuTest.AffineZeroPointsOfEveryGroup`). Until now the synthetic
   decoder tests used biases only.

## 3. Quality

Final source (`f11-g5`, spark-b): mean |ΔNLL|, |PPL change| and hard mismatches
against the FP32 truth.

| Format | Phase | Native | vLLM (three geometries) | Agreement (native vs each vLLM dump) | Verdict |
| --- | --- | --- | --- | --- | --- |
| AWQ | short | 0.0046, 0.029%, 0 | 0.0027–0.0028, ≤0.018%, 0 | 0/3 (mean 0.0052–0.0054 > 0.003) | **fail** |
| AWQ | depth | 0.0070, 0.015%, 0 | 0.0030, 0.006%, 0 | 0/3 (0.0076 > 0.004) | **fail** |
| GPTQ | short | 0.0053, 0.048%, 0 | 0.0213–0.0215, ≤0.16%, 0 | 0/3 (0.021 > 0.015) | pass (truth) |
| GPTQ | depth | 0.0073, 0.007%, 0 | 0.0234, ≤0.13%, 0 | 3/3 | pass |
| compressed-tensors | short | 0.0048, 0.058%, 0 | 0.0204–0.0212, ≤0.095%, 0 | 0/3 (0.021 > 0.015) | pass (truth) |
| compressed-tensors | depth | 0.0071, 0.016%, 0 | 0.0228–0.0230, ≤0.069%, 0 | 3/3 | pass |

- The act-order references are BF16 vLLM builds of BF16 models, about 0.02 from
  the truth. Native is three to four times closer, which is why the short
  agreement bounds (vLLM's own spread, 0.015) fail while the truth rule passes.
- AWQ is an F16 model, and vLLM runs it in F16 at 0.003 from the truth. Native's
  affine tiles round to BF16, which costs it the AWQ gate (section 4).

## 4. Precision findings on the way

- **F16 head (fixed, section 2 item 3).** Native's distance to the truth was
  ten times vLLM's on AWQ only. It did not change when the affine tiles
  changed. GPTQ's and compressed-tensors' heads are BF16 and were already
  close.
- **Affine tile arithmetic (tried, reverted).** The affine tile (mma)
  products round inputs and decoded weights to BF16.
  - Rounding them to F16 when a weight's scales are F16 measured better:
    - GPTQ short went 0.0053 → 0.0020 (job `f11-g3b` against `f11-g2`);
    - AWQ short went 0.0245 → 0.0238, still with the F16 head.
  - With F16 tiles plus the F32 head, AWQ passed short (0.0011 against vLLM's
    0.0027) and failed depth narrowly (0.0046 against 0.0030; job `f11-g4`).
  - It was reverted on review. GPTQ and AWQ store F16 scales whatever the
    model's dtype (the GPTQ checkpoint is a BF16 model with F16 scales). F16
    inputs overflow to ±inf above 65,504, which models with large linear
    inputs (Gemma 3's MLP) reach.
  - Choosing F16 by the model's activation dtype (config `torch_dtype`,
    recorded at import) is the sound rule. It is listed in section 7.
- **Native's error grows with position (open).** Against the truth, native's
  mean |ΔNLL| rises roughly linearly over the depth prompt, while vLLM stays
  flat:
  - AWQ, per ninth of 9,215 positions: native 0.0011 → 0.0094, vLLM about
    0.0030 throughout;
  - GPTQ: native 0.0020 → 0.0088.

  RoPE is the suspect. GGML computes each angle as
  `pos * powf(theta_scale, i) / freq_factor` with `cosf`/`sinf` under
  `-use_fast_math`, whose error grows with the argument. transformers and
  vLLM compute one float32 product `inv_freq * pos` and accurate
  `cos`/`sin`. The truth's own float32 angles are also an approximation, so
  a float64-angle truth (`ROPE_F64=1`, `truth64-*`) was run for AWQ. It gives
  the same distances to four decimals (native 0.0070 and vLLM 0.0030 at depth),
  so the growth is native's own and not the truth's angle rounding. It is
  unproven that GGML's RoPE is the cause.
  - **Resolved by G4 (F11-2c, 2026-11-14,
    [report](../m35-f11-2-depth/README.md)).** These dumps predate G4's F32
    P·V accumulators.
    - On main `ec9bce9b`, all three formats' ninths run flat: AWQ
      0.0048 → 0.0048, GPTQ 0.0053 → 0.0058, compressed-tensors
      0.0048 → 0.0056.
    - Main rebuilt with F16 P·V (`LLMP_FATTN_VKQ_F32=0`) reproduces the
      ninths above to four decimals.
    - Llama 3.2 1B and Qwen2.5 0.5B are flat both before and after G4.
    - No RoPE change was made.
    - On main, GPTQ and compressed-tensors pass (depth 0.0059 and 0.0051,
      against vLLM's 0.0234 and 0.0228). AWQ still fails (depth 0.0051
      against 0.0030), from its BF16 tiles.

## 5. Speed

Medians of three (C1) or one run per cell (batch); tok/s.

| Format | Engine | Host | 8K prefill | Decode C1 | C1 / C2 / C4 aggregate decode (1K prompts) | Peak memory (GiB, C1 / batch) |
| --- | --- | --- | ---: | ---: | --- | --- |
| AWQ | native | spark | 164.0 | 4.82 | 5.16 / 8.01 / 9.53 | 86.9 / 102.5 |
| AWQ | vLLM v0.33.0 | spark | 393.3 | 5.54 | 5.92 / 11.66 / 22.70 | 75.3 / 75.4 |
| AWQ | vLLM pre-#54809 | spark | 395.0 | 5.57 | not run | 74.3 |
| AWQ | native (control) | spark-b | 159.2 | 4.90 | not run | 87.2 |
| GPTQ | native | spark-b | 154.0 | 4.89 | 5.11 / 7.56 / 9.21 | 87.9 / 103.0 |
| GPTQ | vLLM pre-#54809 | spark-b | 383.9 | 5.58 | 5.91 / 11.60 / 22.57 | 74.9 / 74.8 |
| compressed-tensors | native | spark-b | 154.9 | 4.89 | 5.12 / 7.57 / 9.19 | 87.4 / 103.0 |
| compressed-tensors | vLLM pre-#54809 | spark-b | 383.3 | 5.56 | 5.90 / 11.73 / 22.63 | 74.7 / 74.4 |

- Every cell fails D-085 against vLLM, in every format. In every format the gap
  comes from the plain affine products:
  - Prefill runs `llmp.decode.matrix.affine.split`, the decode tile kernel, at
    every row count (`gate.sh plans`: 5,550 tile products in a 2K-token
    prefill). vLLM runs Marlin GEMMs.
  - Single-stream decode is the vector template at about 190 GB/s (4.82 tok/s
    over 39.8 GB of weights), against vLLM's about 220.
  - Decode barely scales with rows: C4 aggregate is 1.9× C1, where vLLM's is
    3.8×.
- The act-order gather (F11b-2's accepted exception) is not the problem.
  Against AWQ on the same host, GPTQ is −3.3% and compressed-tensors −2.7% in
  8K prefill, and both are −0.1% in decode. F11b-3 is not needed for F11; it
  stays an optional optimization.
- The greedy rule held in every batch cell: every request equalled its solo
  run.

## 6. Memory

Peak memory is the node's MemAvailable drop while serving, so it includes
page cache the engine pulls in. vLLM's figure is its fixed
`--gpu-memory-utilization 0.6` pool.

Native ran at context 16,384 with production defaults. That is 1.16× vLLM at
C1, and 1.37× with four slots (four 16K slots of F16 K/V beside 37 GB of
weights). The complete workload fits the GB10. Memory was not gated.

## 7. Open, handed on

1. **Affine prefill needs a GEMM.** Every format, every model with
   AWQ/GPTQ/compressed-tensors/MLX affine weights: dequantize-to-tiles plus
   tensor cores at prefill row counts (a Marlin-class kernel, or a decode to
   F16/BF16 workspace plus cuBLAS), measured at 512–4,096 rows. This is the
   −58% to −60% of every format. It belongs with CP or as its own slice
   ("QFmt" umbrella).
2. **Affine decode GEMV and multi-row decode:** −12% to −13% at C1, −58% at C4.
3. **Affine tile arithmetic by the model's activation dtype.** F16 tiles for
   F16 models (AWQ here, `torch_dtype` float16 recorded at import and carried
   to the product), BF16 otherwise. F16 tiles measured AWQ short at 0.0011
   against vLLM's 0.0027 (pass). Without them AWQ fails its quality gate. Any
   new prefill GEMM (item 1) should take the same rule.
4. *(Done, F11-2c: resolved by G4; section 4.)* The error that grew with
   depth was flash attention's F16 P·V accumulation, not RoPE.
5. *(Done after the rebase: section 8.)*
6. **Not run:** Llama 3.3's NVFP4 (`nvidia/Llama-3.3-70B-Instruct-NVFP4`,
   staged on spark) and FP8-dynamic checkpoints (rule 11); long context past
   9K; swap rows; the chat template's hash against transformers (the smoke
   chat answered correctly through the interpreter's `e10ca381…` render);
   C8–C12.
7. **Nemotron 3 Super** (F11's second half): hybrid Mamba2 + LatentMoE NVFP4,
   archived (`nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f54`, 80.3
   GB). Its mapping is import-only today. It is the next slice.

## 8. The F32 F16-cuBLAS change on served models

Measured after rebasing onto main `2e3d4102`, on the spark-native build of
this tree against the refbuild of `2e3d4102`
([prereg-f16-cublas.json](prereg-f16-cublas.json), with its decision tree,
written before the runs).

- **Speed (D-085, bound 1.10).** Qwen2.5 0.5B FP16 is the speed-gated
  model whose prefill runs F16 cuBLAS products. `speed_gate.py` qwen25, 3
  ABBA blocks on spark-b (job `f11r-sq25`): prefill time −7.29% (C1) and
  −6.79% (C4); decode tok/s +1.7% (C1) and +1.0% (C4), within their spread;
  wall tok/s +5.0%/+4.2%. It passes, and is faster: the F16 output temporary
  and its F32 conversion are gone. This 0.5B prefill is launch- and
  bandwidth-bound, so it does not show the cost of F32 accumulation in a
  large compute-bound F16 GEMM.
  - DeepSeek V4 (the served UD-Q2_K_XL target and DSpark) kept every pin bit
    for bit, so none of its products reaches F16 cuBLAS and its speed cannot
    move. The community IQ2_XXS target does reach it (its pins and its
    512-row dumps moved); which products is not established (no plan
    capture), and its speed is not timed (no speed family).
  - Not measured on other NVIDIA parts. GeForce tensor cores (the RTX 3080 Ti,
    `sm_86`) run F16 products with F32 accumulation at half rate, so
    `F32Output` is limited to the GB10 (and Volta, as upstream); the 3080 Ti
    keeps upstream's F16 output, and with it the F16 head's error, until
    measured. On the 3080 Ti, `GgmlCublasTest.TheOutputHeadDrawsTheRecordedPoolPeaks`
    reads upstream's F16-output plan and pool peaks (5,196,288 and 9,781,248
    bytes), and passes. The gate tool marked every run invalid for "21 cached prompt tokens",
  in both arms alike: the family's shared system prefix is now reused across
  requests (PScope, on main), which the matched 1% protocol forbids and the
  coarse check does not need. `speed_gate.py` now declares qwen25's 21-token
  template prefix (`template_prefix_tokens=21`, as llama32 declares 26).
- **`models` tests** (`tools/models-split`, both Sparks, on main `2e3d4102`
  plus this change; jobs `f11r-models-spark`, `f11r-models-spark-b`): spark's
  share (importer, gemma4, qwen38, gemma23) passed 119 of 119 with its three
  expected opt-in skips; spark-b's share (other, tokenizer, dense, dsv4,
  image) failed only on pins and staging:
  - `qwen2_fp16` pins moved (`ComponentRunnerQwen2Gpu`
    `FrozenFp16ControlMatchesTheBridge`, the two state suites). Its truth gate
    in the same test, transformers' FP32 forward of the same GGUF, passes in
    every row set: native 0.0029–0.0037 against the bridge's 0.0087–0.0185
    plus the truth's spread.
  - `dsv4_iq2xxs` pins moved (`Dsv4EngineTargetGpu`
    `PublishedIq2xxsMatchesFrozenHeadsStateAndSpill`). Its pin test has no
    quality bound, so D3a-h's decode-path measure ran again with 512-row
    chunks, the axis that reaches F16 cuBLAS
    ([prereg](prereg-f16-cublas-dsv4iq2.json), [bounds](f16-cublas-dsv4iq2-bounds.json),
    [result](f16-cublas-dsv4iq2-gate.json); job `f11r-dsq`). llama.cpp
    v0.6.0's R1 and R512 dumps reproduced D3a-h's byte for byte. PASS on all
    four: distance to R1 0.0863 → 0.0894 (excess +0.0031, 95% CI
    [−0.0001, +0.0065], bound 0.0229); mean |new − old| 0.0879 (bound, the
    truth's spread, 0.0917); PPL −0.43% (bound 0.83%); hard mismatches 65
    (bound 135).
  - Both families' pins were re-recorded after those passes (job `f11r-rec`).
  - **Re-gated on main `cb410f9c` (after G4's F32 P·V attention), 2026-11-14.**
    The old arm is that main's refbuild, the candidate this tree on it.
    - DeepSeek IQ2_XXS, same measure, the same R1/R512 dumps
      ([bounds](f16-cublas-dsv4iq2-g4-bounds.json),
      [result](f16-cublas-dsv4iq2-g4-gate.json); job `f11r-dsq2`): PASS.
      Distance to R1 0.0874 → 0.0869 (excess −0.0005, 95% CI
      [−0.0039, +0.0027], bound 0.0229); mean |new − old| 0.0856 (bound
      0.0917); PPL delta 0.56% (bound 0.71%); hard 63 (bound 130).
      `dsv4_iq2xxs` was re-recorded over G4's pins (job `f11r-rec3`).
    - Qwen2.5 FP16: G4 did not move `qwen2_fp16`; this slice's pins hold
      unchanged on the combined tree, and its truth gate gives the same
      figures as above.
    - Every other family G4 re-recorded (Gemma 2/3/26/31 and assistants,
      Qwen3.8 GGUF, Qwen2 EXL3, Qwen-Image) keeps G4's pins with this change
      (job `f11r-fd1`, 12 of 12 suites).
  - Failures unrelated to the change, from what spark-b has staged: GLM-4.7
    Flash's GGUF, the DeepSeek tokenizer GGUFs and the Clef decision
    compositions are not on spark-b (`GlmChat`, `Vocabularies.DeepSeek0731…`,
    `DecisionServingGpu`).
- **Kept:** F32 output for every F16 cuBLAS product on the GB10. Limiting it
  to the head was not needed there. Qwen2.5 FP16 moved closer to its truth;
  DeepSeek IQ2_XXS moved slightly away from llama.cpp's R1 (+0.0031, within a
  quarter of the truth's spread, its CI touching zero) and its mean move
  (0.0879) is near the bound (0.0917): a pass, by a narrow margin on that
  bound.

## Files

- [gate.sh](gate.sh): every step above.
- [prereg.json](prereg.json): the rules, written before any model run, with
  the truth arm added the same day before any run.
- `bounds-{short,depth}-{awq,gptq,ct}.json`: vLLM's own spread, written
  before native runs.
- [tools/reference/llama_quant_forward.py](../../../tools/reference/llama_quant_forward.py)
  and its wrapper `.sh`: the truth arm.
