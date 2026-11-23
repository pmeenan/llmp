<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice F14: Qwen3.8 Flash Next FP4-Local (`m35-f14-fp4-local`)

**Date:** 2026-11-22  
**Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121a`, 128 GiB unified memory)  
**Checkpoint:** `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300` (102.2 GB, 21 shards under `tensors/`, 375,487 tensors: ModelOpt `MIXED_PRECISION` with 48 NVFP4-CSF routed MoE layers, 438 MXFP8 dense/attention/shared-expert layers, 1 NVFP4 PLE n-gram embedding table, and 58 W4A16-NVFP4 MTP/vision layers)  
**Published Artifact (spark-b):** `278be3ea498042a07690ea458f427644a49b80297594b407dab586ba8fa68693` (in `~/.local/share/llmp/m35-f14/store`, 103.88 GB across 20 shards; text-only `qwen4_exp` mapping; `model.visual.` and `mtp.` excluded)  
**Spec SHA-256:** `02d130bce7462794251cc29e5554565a0ad83a398ce2776fd8078ef4b683618a` (identical to approved `qwen3.8-flash-next-modelopt`)  
**Inventory SHA-256:** `53a291b1577aa7c24696c68a477dff27a7b41d8f86b951802b2a3b291bbe220f`  
**Index SHA-256:** `c6fd712cd7c3c09992b02bedc1672a27608d67c9e1e9e7a2420633f530d5a53d`  
**Runtime Binary SHA-256 (`spark-native`):** `b0c6457ff293b02a1ded98a7b91777e667593daf54b4b571d0246e51b136353f`  
**Reference Comparator:** `llmp-vllm-ink-reference:20261120@sha256:8e456ed4cab0bb347dde838cd039c5b60f3fdebe3f385a2d7b9df11c039353bb` (`vLLM >= 0.35.0`, `vllm/vllm-openai:inkling-2-mini-arm64-7cb5dae`, supports `qwen4_exp` and CSF-compressed NVFP4 scales natively)  
**Status:** Imported, executes end-to-end with CUDA graph capture and 0.0 4-slot contamination, **not yet approved in `approvals.cc`** (pre-registered Q-gate misses tight vLLM cross-geometry bounds on 4/7 short and 3/7 depth metrics while achieving lower depth PPL; vLLM speed arm was NAS-bound on `--engram-config '{"disk_offload":true}'`).

---

## 1. Import & Workstation Verification

- **Normalization budget finding:** `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6` has 375,487 tensors (73,728 additional `nvfp4_csf_exceptions` companion tensors over `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4`), pushing `NormalizationBound`'s conservative metadata estimate slightly above 4 GiB. Importing requires `--metadata-mib 8192` (and `tests/unit/import_models_test.cc` `ProofCheckpoints` uses `8ULL << 30U`).
- **Workstation (`cpu` preset, under `hostlock shared`):**
  - Added `"nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300"` to `ProofCheckpoints` in `tests/unit/import_models_test.cc`.
  - `ProofCheckpoints/ImportGenericModelsTest.NativeHeadersProduceAValidStoredSpec/4` passed (`spec=02d130bce7462794251cc29e5554565a0ad83a398ce2776fd8078ef4b683618a`, `inventory=53a291b1577aa7c24696c68a477dff27a7b41d8f86b951802b2a3b291bbe220f`).
- **Spark-b build & import:**
  - `f14-build` (`--shared --owner f14`, rc 0): `~/.local/bin/mise run prepare && ~/.local/bin/mise run build -- spark-native --target llmp llmp-runtime`.
  - `f14-import` (`--shared --mem 12G --owner f14`, rc 0):
    ```sh
    ./build/spark-native/src/cli/llmp import \
      /mnt/llm/checkpoints/hf/nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6887e18c089fdea8509a33e63429a3300 \
      --store ~/.local/share/llmp/m35-f14/store --metadata-mib 8192
    ```
    Published `278be3ea498042a07690ea458f427644a49b80297594b407dab586ba8fa68693` (folds: `gdn.value_heads_tiled` 468, `norm.plus_one` 148, `ssm.a_neg_exp` 36; relayouts 818).

---

## 2. Quality Gate & Pre-Registration

### 2.1 Prompts & Reference Dumps (`spark-b`)

- **Tokenization (`f14-vllm-ids`, `--shared --owner f14`, rc 0):** `m3-reference-corpus.txt` (first 400,000 chars), checkpoint HF fast tokenizer, no BOS (`add_bos_token=false`, vocab 248,077):
  - `prompts-short.json` (1,024 IDs): `8144a792adff6b2092a250665be93f88b9573cb4c50de6b9f4a6d6937e92e08b`
  - `prompts-depth.json` (9,216 IDs): `91a18830440ba2f1b61c5ccb61e5cb9d6b01fbb686eb58ef2f7fb4368c7a2214`
  - `ids.i32`: `c73aa18a350441afa6f01d64ec68e789fe7ab21361e042213796644587f0ba06`
- **Reference dumps (`llmp-vllm-ink-reference:20261120`, `--kv-cache-dtype bfloat16 --no-enable-prefix-caching --max-num-seqs 1 --max-logprobs 20 --logprobs-mode raw_logprobs --engram-config '{"disk_offload":true}'`):**
  - `f14-vllm-qref` (`--gpu-functional --mem 85G --owner f14`, timed out after `b8192` completed):
    - `reference-f14-short.jsonl` (`b8192`): `ad716b7bda0a8d4858b5ff36495f71e8522f2e141d2f2948e176c3bf3d38fd80`
    - `reference-f14-depth.jsonl` (`b8192`): `482c3067d3c91b914c0d67bba67b4b9aad87ee367997f838a24f1fa843b5692f`
  - `f14-vllm-qref2` (`--gpu-functional --mem 85G --owner f14`, timed out after `b1024` short+depth and `b256` short completed):
    - `reference-f14-short-b1024.jsonl`: `a41a10954af8e30643223d9e3d0ba75706791ba780cc7ddd6f3af6492f85f9c9`
    - `reference-f14-depth-b1024.jsonl`: `30ac8de529e78fd18dbc4247103a0b440bcaafa4c42742d01a43122d26ecc810`
    - `reference-f14-short-b256.jsonl`: `4d04c24b3ed16d443b90f42c12ed50ae811057c2adb4191266d900d47bd76c21`

### 2.2 vLLM Cross-Geometry Self-Variance (Pre-Registered Bounds)

Bounds were pre-registered in [f14-gate-prereg.json](f14-gate-prereg.json), [f14-bounds-short.json](f14-bounds-short.json), and [f14-bounds-depth.json](f14-bounds-depth.json) before running any native dump:

| Pair | Targets | PPL Δ (%) | Mean \|ΔNLL\| | Max \|ΔNLL\| | Hard (`near_tie=0.5`) | Top-1 | Top-20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short `b1024` vs `b8192` | 1,023 | +4.4094% | 0.27901 | 3.0101 | 100 | 0.8641 | 0.8124 |
| short `b256` vs `b8192` | 1,023 | +3.0179% | 0.26050 | 3.1893 | 78 | 0.8651 | 0.8163 |
| short `b1024` vs `b256` | 1,023 | +1.3507% | 0.26817 | 3.7132 | 96 | 0.8661 | 0.8136 |
| depth `b1024` vs `b8192` | 9,215 | −1.2686% | 0.31161 | 8.5269 | 933 | 0.8393 | 0.8242 |

### 2.3 Native Q-Gate Results (`f14-native-qgate3`, `--gpu-functional --mem 96G --owner f14`, rc 0)

- `llmp-runtime` (`slots=1, context=10240, kv_cache_encoding="f16", prefill_chunk=4096, fp4_activation_encoding="mxfp8"`):
  - `native-f14-short.jsonl`: `355db783dc4d61544c8e05be69a93e223bc8adcd910c86ac9924b8259b5198a3`
  - `native-f14-depth.jsonl`: `f4bce110c4a8ef1b38a09557e38ca1aabc9862d8be38cb85d826c87e6cdcd6e8`
  - Setup: 1.25 s, 35,792 weight extents (75.00 GB read a load), 71.16 GiB resident, 0 primitive fallbacks.

| Set | Metric | Native vs `vLLM b8192` | Pre-Registered Bound | Verdict | Native vs `vLLM b1024` (info) |
| --- | --- | ---: | ---: | :---: | ---: |
| short (1,023) | \|ΔPPL\| % | +1.9246% (7.173 vs 7.038) | ≤ 4.4094% | **PASS** | −2.3799% (7.173 vs 7.348) |
| short | mean \|ΔNLL\| | 0.2845 | ≤ 0.2790 | **FAIL** | 0.2688 (≤ 0.2790) |
| short | max \|ΔNLL\| | 4.7931 (at `[0, 14]`) | ≤ 3.7132 | **FAIL** | 5.5869 |
| short | hard mismatches | 110 | ≤ 100 | **FAIL** | 102 (vs `b256`: 90) |
| short | top-1 agreement | 0.8553 | ≥ 0.8641 | **FAIL** | 0.8592 (vs `b256`: 0.8612) |
| short | top-20 overlap | 0.8143 | ≥ 0.8124 | **PASS** | 0.8157 |
| depth (9,215) | \|ΔPPL\| % | −0.9992% (8.949 vs 9.039) | ≤ 1.2686% | **PASS** | +0.2728% (8.949 vs 8.925) |
| depth | mean \|ΔNLL\| | 0.3090 | ≤ 0.3116 | **PASS** | 0.3111 (≤ 0.3116) |
| depth | max \|ΔNLL\| | 9.6017 (at `[0, 8962]`) | ≤ 8.5269 | **FAIL** | 5.5954 (≤ 8.5269) |
| depth | hard mismatches | 947 | ≤ 933 | **FAIL** | 926 (≤ 933) |
| depth | top-1 agreement | 0.8356 | ≥ 0.8393 | **FAIL** | 0.8375 |
| depth | top-20 overlap | 0.8255 | ≥ 0.8242 | **PASS** | 0.8249 |

- **Diagnosis:** Native agrees closely with vLLM on low-entropy positions (e.g., pos 3–10, 16, 18–20 within ~0.001 nats) and achieves **lower depth PPL** (`8.949` vs `9.039`), consistent with `llmp-runtime` defaulting to `fp4_activation_encoding="mxfp8"` (D-130) while vLLM runs W4A4 prefill activations with high run-to-run / geometry variance (`b1024` vs `b8192` itself diverges by `0.279` mean \|ΔNLL\| and 100 hard mismatches on a single-chunk 1,024-token prompt). Follow-up: evaluate against an unquantized-activation (`W4A16/W8A16` / BF16) truth forward on the same weights (per AGENTS.md rule 11) before approving in `approvals.cc`.

### 2.4 4-Slot Contamination Check (`f14-native-qgate3`, rc 0)

4 distinct 256-token prompts from `ids.i32` scored solo vs. concurrently in a 4-slot wave (`slots=4, context=2048, prompt_logprobs=5`):
- **Result:** `max_abs_nll_diff = 0.0` across all 4 slots × 255 targets (**PASS**).

---

## 3. Speed Gate (`f14-speed`, `--gpu --owner f14`, rc 0)

All speed cells (8K prefill/decode × 3 repeats with warmup, 1K C1/C2/C4 decode & wall × 3 repeats with solo greedy cross-check on repeat 0) ran in one exclusive `--gpu` job (`f14-speed`) on `spark-b` (`context=16384`, `max_slots=4`, `kv_cache_encoding="f16"` for native; `--max-model-len 16384 --max-num-seqs 4 --kv-cache-dtype bfloat16 --no-enable-prefix-caching --engram-config '{"disk_offload":true}'` for vLLM):

| Cell (3-repeat median) | `llmp-runtime` (`278be3ea…`) | `vLLM` (`vllm-ink`, NAS `disk_offload`*) | Notes |
| --- | ---: | ---: | --- |
| 8K prefill (tok/s) | **2,663.4** (`3.076 s`) | 55.0 (`148.91 s`)* | *vLLM PLE reads hit SMB `/mnt/llm` |
| 8K decode (tok/s, 128 tok) | **26.69** (26.64 / 26.69 / 27.20) | n/a* (`wall 20.93 s`) | *negative diff due to NAS 1-tok prefill |
| 8K wall (128 tok, s) | **7.824 s** (7.848 / 7.824 / 7.745) | 20.933 s* | |
| 1K C1 decode (tok/s) / wall (s) | **27.58** / **5.153 s** (`greedy_ok: true`) | 9.09 / 14.446 s* (`greedy_ok: true`) | 1K prefill warm: `0.542 s` vs `0.470 s` |
| 1K C2 decode (tok/s) / wall (s) | **44.17** / **6.634 s** (`greedy_ok: true`) | 10.90 / 24.055 s* (`greedy_ok: false`) | 1K prefill warm: `0.885 s` vs `0.755 s` |
| 1K C4 decode (tok/s) / wall (s) | **65.10** / **9.395 s** (`greedy_ok: true`) | 12.19 / 43.165 s* (`greedy_ok: false`) | 1K prefill warm: `1.598 s` vs `1.496 s` |
| Peak MemAvailable drop | **85.35 GiB** (74.36 GiB resident) | 91.20 GiB | Native: 17 CUDA graphs, 2,012 replayed, 0 refused |

**Honesty note on comparator speed:** `vLLM` ran with `--engram-config '{"disk_offload":true}'` directly against `/mnt/llm` because `spark-b` lacked space to stage the 102 GB raw checkpoint alongside the 104 GB imported artifact; random 4 KiB PLE reads over SMB severely throttled vLLM's 8K prefill and decode. Follow-up to close the speed gate fairly: re-run vLLM either without `disk_offload` (resident in 128 GiB unified memory) or against a locally staged NVMe checkpoint.

---

## 4. Spark-b Jobs Executed (`--owner f14`)

- `f14-build` (`--shared`, rc 0): built `llmp` and `llmp-runtime` (`spark-native`).
- `f14-vllm-ids` (`--shared`, rc 0): tokenized corpus into `prompts-short.json`, `prompts-depth.json`, `ids.i32`.
- `f14-import` (`--shared --mem 12G`, rc 0): imported `nvidia/Qwen3.8-Flash-Next-FP4-Local@b9ce18a6` → `278be3ea498042a07690ea458f427644a49b80297594b407dab586ba8fa68693`.
- `f14-vllm-qref` (`--gpu-functional --mem 85G`, timed-out after `b8192` short+depth completed).
- `f14-vllm-qref2` (`--gpu-functional --mem 85G`, timed-out after `b1024` short+depth and `b256` short completed).
- `f14-native-qgate` / `f14-native-qgate2` (`--gpu-functional --mem 96G`, rc 1; harness setup fixes: bypassed `speed_gate.py` reseal map KeyError and added `--anchor`).
- `f14-native-qgate3` (`--gpu-functional --mem 96G`, rc 0): native short+depth Q-gate and 4-slot contamination (`0.0` drift).
- `f14-speed` (`--gpu`, rc 0): all 8K and 1K C1/C2/C4 speed cells for `llmp-runtime` and `vLLM`.
