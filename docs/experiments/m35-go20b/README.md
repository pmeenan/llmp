<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# gpt-oss-20b MXFP4: Q-gate & speed gate (M3.5 slice GO-20B, 2026-11-22)

OpenAI's `gpt-oss-20b` (`ggml-org/gpt-oss-20b-GGUF@ef9b12f2`, MXFP4) imported
with the shared `gpt-oss` architecture mapping and gated against `llama.cpp`
v0.6.0 (`d8123504`) on `spark-b` (`spark-56f5`, GB10).

## Verdict

- **Import:** **Pass** — published artifact `c6e2d930fe69a23fc0e8d53f7c9be98a7924c7380c1ddf280f06b6f71c964465` (`go20b-build3`).
- **Quality gate (vs `llama.cpp` v0.6.0, pre-registered 5-geometry self-variance bounds):** **Pass** on both `short` (1,024 IDs, 1,023 targets) and `depth` (9,216 IDs, 9,215 targets) (`go20b-qgate`).
- **Speed gate (vs `llama-server` b11429, folded `--gpu` job with page cache dropped, medians of 3):** **Pass** across all measured cells:
  - **8K prefill:** 5,032.26 vs 4,345.54 tok/s (**1.158x**, +15.8%)
  - **8K decode (128 tokens):** 77.36 vs 70.35 tok/s (**1.100x**, +10.0%)
  - **C1 decode (1,024 prompt, 128 tokens):** 82.70 vs 71.75 tok/s (**1.153x**, +15.3%)
  - **C2 decode (1,024 prompt, 128 tokens):** 115.61 vs 95.04 tok/s (**1.216x**, +21.6%)
  - **C4 decode (1,024 prompt, 128 tokens):** 154.67 vs 122.44 tok/s (**1.263x**, +26.3%)
  - **Concurrency greedy-rule note:** `bench.py`'s 0.5-nat solo-agreement `greedy_ok` check fails at C2 (0/3 native, 0/3 `llama-server`) and C4 (0/3 native, 1/3 `llama-server`), matching `gpt-oss-120b` ([m35-gpt-oss-120b/README.md](../m35-gpt-oss-120b/README.md#L38-L41)); C1 passes 3/3 on both. Under AGENTS.md rule 11, solo/batched agreement is not an invariant when the reference exhibits the same batching drift.

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `ggml-org/gpt-oss-20b-GGUF@ef9b12f2ff56c69cf32153a02784e7a3c88bf524/gpt-oss-20b-MXFP4.gguf` (12,109,566,624 bytes, SHA-256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`, staged on `spark-b`) |
| Artifact | `c6e2d930fe69a23fc0e8d53f7c9be98a7924c7380c1ddf280f06b6f71c964465` |
| Native runtime | `llmp-runtime` SHA-256 `298f536c367120efb32db13f13e90d7eeb39f9e6de800fdc799343af8d96c464` (`spark-native` built from `ef814368` on `spark-b`, job `go20b-build3`) |
| Reference (logits) | `llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b` (`llama.cpp` v0.6.0 `d81235049384534c167caea52b85a694f6103d14`, b11429) |
| Reference (server) | `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f1c2e8d5c8b27d89fef727384d59e23c5b07e369cde5393820e0607db` (b11429) |
| Corpus | `m3-reference-corpus.txt`, SHA-256 `55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb` |
| IDs (`ids1`, `ids2`) | `collect_reference` (`cf81a624ce19325c3c47fc65070ca59396b6973809a5b25277565fda427c04ce`) `ids1/ids.i32` (40,000 IDs, SHA-256 `3512e3a358a424e432336ba9da26c0f4b3c15b3ade27ef09a61b59e72017bf95`); `ids2/ids.i32` (195,742 IDs, SHA-256 `9727bb91c13aadaf305e8dad5cc074d330ede93be780ad10698f21ef2cb5ed1d`) |
| Prompts | `prompts-short.json` (`a8fc1e1bab7e97f7dd86e142f8e08ac8c4dec3cb05d710b3f07a92e8a0ace216`), `prompts-depth.json` (`1b465c07248fb208e50e4b52d47f35c1f492d05ceef88143e91bd294e8165760`) |
| Host | `spark-b` (`spark-56f5`), GB10 |

## 1. Pre-registered quality bounds and gate (`go20b-ref-var2`, `go20b-ref-var3`, `go20b-qgate`)

Before any native dump ran, `llama.cpp` scored `short` and `depth` across five
geometries (`b512` FA on, `b8` FA on, `b64` FA on, `b2048` FA on, `b512` FA off).
From all 20 ordered pairs per phase (`qgate-prereg.json` rules):

- `short` ([bounds-short.json](bounds-short.json), SHA-256 `a171d03f9e2306580072440538a7c2b9442f613d135eeb8fcc705329d7b739f8`):
  worst self-variance hard 130, mean |ΔNLL| 0.46664, |PPLΔ| 26.1006% →
  bounds: `max_hard_mismatches = 390`, `max_mean_abs_nll_diff = 0.584`, `max_abs_ppl_delta_pct = 52.2011%`.
- `depth` ([bounds-depth.json](bounds-depth.json), SHA-256 `c42fe708a6d4d62403797de5185b09d1b51a20bec81a177814a04868ccb69a2e`):
  worst self-variance hard 1853, mean |ΔNLL| 0.52845, |PPLΔ| 29.8766% →
  bounds: `max_hard_mismatches = 5559`, `max_mean_abs_nll_diff = 0.661`, `max_abs_ppl_delta_pct = 59.7532%`.

Governing native comparison (`go20b-qgate`, `--gpu-functional --mem 24G`):

| Phase | Targets | Native PPL / Ref PPL | PPL Δ% (Limit) | Mean \|ΔNLL\| (Limit) | Hard (Limit) | Near ties | Top-1 agree | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `short` | 1,023 | 81.8288 / 73.0509 | +12.02% (52.20%) | 0.43629 (0.584) | 150 (390) | 72 | 78.30% | **Pass** |
| `depth` | 9,215 | 457.4344 / 337.8324 | +35.40% (59.75%) | 0.56260 (0.661) | 2,073 (5,559) | 713 | 69.77% | **Pass** |

Reference dump SHA-256s: `reference-short.jsonl` `270fa63185d434adf1db43a49196eec6cd4e859768db7edfe681f9cbca179872`,
`reference-depth.jsonl` `34ce023a1bb3a9ce6fc3d2404e5e1bde7d9eb4520aff0d7870a613006b21adf8`.
Native dump SHA-256s: `native-short-final.jsonl` `26d99ca57f11c2ca95045bc08f18d542f3ee519ee0130b14fa6a317911e5ab2c`,
`native-depth-final.jsonl` `fca320cb2cc8ad2bc27007b9c9a048ab12375fbf85edfb694726028a55872dda`.

## 2. Speed & concurrency gate (`go20b-speed`, `--gpu` on `spark-b`)

One folded `--gpu` job (`go20b-speed`) with page cache dropped (`MemFree 92.3G → 116.2G`, `Cached 24.0G → 0.2G`).

### 8K prompt (3 repeats, 128 generated tokens)

| Metric | `llmp-runtime` (3 repeats) | `llmp-runtime` median | `llama-server` (3 repeats) | `llama-server` median | Ratio |
| --- | --- | --- | --- | --- | --- |
| Prefill (tok/s) | 3141.44, 5032.26, 5038.35 | **5,032.26** | 4191.25, 4345.54, 4360.45 | **4,345.54** | **1.158x (+15.8%)** |
| Decode (tok/s) | 192.85*, 77.20, 77.36 | **77.36** | 74.08, 70.30, 70.35 | **70.35** | **1.100x (+10.0%)** |

*\*Repeat 0 included initial CUDA graph capture / plan setup in the 1-token prefill wall, inflating `(full - one)` decode tok/s; median is unaffected.*

### C1 / C2 / C4 batching (1,024-token prompt, 128 generated tokens, 3 rounds)

| Cell | `llmp-runtime` (3 rounds) | `llmp-runtime` median | `llama-server` (3 rounds) | `llama-server` median | Ratio | Greedy vs solo |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | 82.73, 82.48, 82.70 | **82.70 tok/s** | 70.69, 72.78, 71.75 | **71.75 tok/s** | **1.153x (+15.3%)** | Both pass (3/3) |
| C2 | 115.61, 116.43, 114.15 | **115.61 tok/s** | 95.04, 93.57, 96.43 | **95.04 tok/s** | **1.216x (+21.6%)** | Both `False` (0/3) |
| C4 | 153.80, 156.80, 154.67 | **154.67 tok/s** | 131.58, 122.44, 118.45 | **122.44 tok/s** | **1.263x (+26.3%)** | Native 0/3, llama 1/3 |

Peak `MemAvailable` drop during speed/batch runs: 26.35–26.65 GiB (`llmp-runtime`), 12.99–13.24 GiB (`llama-server`).
