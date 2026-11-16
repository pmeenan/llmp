<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# SelfArt: self-contained artifacts (M3.5, 2026-11-16)

Owner direction (2026-11-16, AGENTS.md rule 14, D-137): everything serving
needs goes into the artifact at import, so a source checkpoint can live only on
the NAS archive. Our engine never reads `~/.local/share/llmp/models/`; the
importer and reference engines read sources, staged on demand (each copy its
own `spark-job --shared` job before the GPU job; `tools/require-staged`).

## Audit (before the slice)

Where our engine read source-checkpoint files at serving or test time:

| Reader | What it read | Kind | Outcome |
| --- | --- | --- | --- |
| `runtime/model_settings.cc` `ReadChatAssets` | `tokenizer`/`chat_template` config paths, after the artifact's kept files | serving | config paths are now overrides; no kept tokenizer is refused |
| `runtime/component_build_pipeline.cc`, `engine_speech.cc` | `config.json`, `generation_config.json` (speech) | serving | already artifact `meta/` only |
| media, vision, audio processor values | mapping constants and the spec (folded at import) | serving | no source read; processor configs now also kept |
| `tools/speed_gate.py`, `k1_quality.py`, `swap_table.py` | Qwen3.8 `tokenizer.json`, `chat_template.jinja` under `models/Mia-AiLab/...@925d7be6` for `qwen3.8` and `qwen3.8-gguf` | gate harness | removed (dead for the GGUF, whose kv.gguf won) |
| `qwen38_engine_serving_gpu_test.cc` | the same two files (config, fixture hashes, presence guards) | test | read from the target's `meta/` |
| `tokenizer_models_test.cc` fixtures | `models/...` tokenizer files (Qwen3.8 NVFP4, Qwen-Image, DeepSeek 0731 GGUF, Gemma 2/3 27B) | tokenizer test | `artifact:<v1 name>/<meta path>`; Gemma 2/3 27B (no artifact) from `tokenizer-reference/` copies |
| `glm_chat_test.cc` | `models/unsloth/GLM-4.7-Flash-GGUF` prefix | chat test | the artifact's `meta/*.kv.gguf` |
| `gpt_oss_chat_test.cc` | `models/ggml-org/gpt-oss-120b-GGUF` 64 MiB prefix | chat test | open: gpt-oss has no published artifact (its tests import on every run) |
| `speech_prompt_test.cc`, `chat_kwargs_golden_test.cc` | NAS archive files | test vs reference | NAS, not staged; left |
| `tools/reference/*_golden.sh` | NAS archive (`/mnt/llm/checkpoints/hf`) | reference | allowed |
| `tools/reference/gpt_oss_forward.sh` | staged gpt-oss-120b | reference | `tools/require-staged` |
| `docs/experiments/*` configs naming `models/.../tokenizer.json` (t6a, d3a/d3b/g4 qgates, f11-2d, model-turns, hang-recovery, literal-batching, u3, tool-sampling-speed) | the same files, at the old target ID | finished-run records | left as recorded; a rerun drops the two keys |
| `packaging/llmp.example.toml` | commented example | docs | override wording |

Published artifacts that kept no tokenizer or template (both Sparks,
`u2-v1-artifacts`): the Qwen3.8 ModelOpt target `02354af1…` (`qwen38-modelopt`)
and the MLX target `9d322a6d…` (`qwen38-mlx`), both imported before the
safetensors reader kept tokenizer documents. Every other served alias keeps its
tokenizer and template: GGUF artifacts in `meta/<stem>.kv.gguf`, EXL3 and
Qwen3.5 safetensors in `meta/tokenizer.json`/`chat_template.jinja`, the
Qwen-Image composition in `meta/processor/`, the MTP drafter `bb49b7da…` too.
Artifacts without a tokenizer that need none: Qwen-Image transformer/VAE, the
Qwen-Image text encoder (its composition keeps it), Clef joint heads, the
DFlash2 drafter, the historical drafter `2cb4cdb8…`.

## Re-imports and state

`selfart-v1-artifacts` on `spark` is the next store generation: a hard-link
copy of `u2-v1-artifacts` plus the re-imports of
`Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6` and
`Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80` with this slice's importer
(job `selfart-reimport2`, `--metadata-mib 8192` as U7d's target import needed).
The `artifacts` link moves to it only when no other job reads the store.

## Results (2026-11-16)

| Checkpoint | Old v1 | New v1 | Payload |
| --- | --- | --- | --- |
| Mia NVFP4 `925d7be6` | `02354af1…` | `64c47e5e…` | 312 dense MXFP8 linears `split` → `scale_atoms` (U7d's import-time atoms; 313 of 66,262 chunks, 17 of 20 data files); every other resource, shard header and expert array identical; 3 data files hard-linked |
| MLX `dadefa80` | `9d322a6d…` | `a1cfd64e…` | index identical (all 65,944 chunks); all 22 data files hard-linked |

Both keep `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
`generation_config.json` and `preprocessor_config.json` (ModelOpt also
`video_preprocessor_config.json`); their receipts match the archive's
`llmp-archive.json`. The importer now records each checkpoint's own model
type (`qwen3_8_flash_next`, `qwen4_exp`); approval lookup accepts a source
dialect of the approval's mapping after the exact receipts match. Spec pins:
ModelOpt `02d130bc…`, MLX `f184c790…`, its MTP drafter composed with the new
target `0c9c8d33…`; the ModelOpt relayout record (`split`, 818 tensors, `250aa4d1…`) and inventory (`25706a4f…`) are re-pinned
and now checked by `approvals_models_test` for every text target.
Both stores: `selfart-v1-artifacts` on `spark` and `spark-b`.

## Matched speed check (spark, `--gpu`, 2026-11-16)

[speed-prereg.json](speed-prereg.json): old = main `d24ad481` refbuild serving
`02354af1…` with the staged tokenizer and template
([qwen38-old.toml](qwen38-old.toml)); new = SelfArt serving `64c47e5e…`; both
with the MTP drafter `bb49b7da…`, 2 blocks each (job `selfart-gpu2`). Change in
cost, new against old (negative is faster):

| Run | C1 decode | C2 decode | C4 decode | C1/C2/C4 prefill | C1/C2/C4 wall |
| --- | --- | --- | --- | --- | --- |
| sampled (`--sample 1`) | −10.43% | −7.86% | −6.27% | +0.17 / −0.46 / +0.10% | −5.33 / −2.66 / −1.97% |
| greedy | +0.22% | +2.36% | +0.47% | −1.43 / −0.45 / −0.58% | −0.72 / +0.34 / −0.31% |

Greedy is within the D-085 band in every cell (point estimates within ±2.4%;
speed_gate reports INCOMPLETE at 2 blocks, the C1 prefill upper bound +12.07%
on a 1.44% sd). Sampled requests now draw with the checkpoint's own top_k 20 /
top_p 0.95 (`generation_config.json`) instead of unrestricted sampling, and
decode 6–10% faster (more drafted tokens accepted on a narrower
distribution). Those defaults are the checkpoint's documented ones, so the
change is a quality alignment, not a trade; peak memory is unchanged
(114.2 GiB both).
