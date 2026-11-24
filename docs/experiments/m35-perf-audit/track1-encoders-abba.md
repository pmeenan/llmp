<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Encoders: Interleaved ABBA D-142 Qualification

Date: 2026-11-24  
Host: `spark-b` (`spark-56f5`, 0 running/queued `--gpu` jobs at launch; all 8 encoder artifacts staged in `~/.local/share/llmp/selfart-v1-artifacts/`)  
Jobs:
- `track1-encoders-abba` (`--gpu`, `--owner track1-encoders`, ticket 4271, `rc 0`, log `/home/pmeenan/.local/share/llmp/jobs/track1-encoders-abba/log`) — 7 of 8 encoders
- `track1-encoders-pixtral` (`--gpu`, `--owner track1-encoders`, ticket 4274, `rc 0`, log `/home/pmeenan/.local/share/llmp/jobs/track1-encoders-pixtral/log`) — `mistral-small-4-119b-vision-bf16` (re-run after fixing UTF-8 decoding of `llama.cpp` metadata stdout)

Comparators:
- GGUF `mmproj` encoders (7): `llama.cpp v0.6.0` `mtmd` (`llmp-llamacpp-reference:20261103`, `sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b`, `vocab_only = true`, `use_gpu = true`, `flash_attn_type = auto`)
- Safetensors audio encoder (`gemma-4-e4b-it-audio-safetensors`): `transformers 5.22.1` (`llmp-hf-reference:20261103`, `sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b`, `Gemma4AudioModel` + `Gemma4MultimodalEmbedder`, `bfloat16`, CUDA)

Candidate: `llmp_encoder_bench` (`cross` build at `a652dee5`, `rt::Server` + `rt::EnginePipeline::Run`)

## Protocol & Controls (D-142)

- **Interleaving:** `n = 3` ABBA blocks (`llmp`, `ref`, `ref`, `llmp` × 3 = 6 arms per engine, 12 arms total per encoder).
- **Per-arm schedule:** 3 un-timed warmup iterations followed by 5 timed encode iterations (30 timed iterations per engine per encoder), with exact same input file per encoder.
- **Quality verification:** First-run `float32` embeddings compared row-for-row against the reference (`mean_cos`, `min_cos`, `rel_rms`).
- **Gate evaluation:** `tools/parity_gate.py --json` with `phase = "prefill"`, `metric = "latency"` (`ratio = ref / llmp`, so `> 1.0000×` means `llmp` is faster; `n = 3` blocks, `df = 2`, `t_0.975 = 4.303`).

## Summary Results

| Encoder (`approvals.cc`) | Input (`rows × width`) | Reference | `llmp` mean ± std (ms) | `ref` mean ± std (ms) | Ratio (`ref/llmp`) [95% CI] | Spread | Quality (`mean_cos` / `min_cos` / `rel_rms`) | `parity_gate.py` Status / Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma-3-4b-it-qat-vision-f16` | `photo.jpg` (`256 × 2560`) | `llama.cpp v0.6.0 mtmd` | `839.916 ± 2.726` | `418.243 ± 1.056` | **0.4980×** `[0.4959, 0.5000]` | `0.0015` | `0.999167` / `0.990409` / `0.041728` | `slower` / **NOT_QUALIFIED** |
| `qwen3.8-27b-vision-bf16` | `photo-a.png` (`300 × 5120`) | `llama.cpp v0.6.0 mtmd` | `134.911 ± 1.427` | `59.411 ± 0.590` | **0.4404×** `[0.4328, 0.4481]` | `0.0061` | `0.999939` / `0.995885` / `0.016026` | `slower` / **NOT_QUALIFIED** |
| `clef-vision-bf16` | `photo-a.png` (`300 × 5120`) | `llama.cpp v0.6.0 mtmd` | `133.774 ± 1.133` | `59.359 ± 0.706` | **0.4437×** `[0.4402, 0.4472]` | `0.0027` | `0.999939` / `0.995885` / `0.016026` | `slower` / **NOT_QUALIFIED** |
| `gemma-4-e4b-it-vision-bf16` | `photo.jpg` (`130 × 2560`) | `llama.cpp v0.6.0 mtmd` | `39.675 ± 0.676` | `22.991 ± 0.344` | **0.5795×** `[0.5570, 0.6029]` | `0.0172` | `0.999394` / `0.998246` / `0.035254` | `slower` / **NOT_QUALIFIED** |
| `gemma-4-e4b-it-audio-bf16` | `forecast.wav` (`367 × 2560`) | `llama.cpp v0.6.0 mtmd` | `16.452 ± 0.550` | `12.869 ± 0.470` | **0.7821×** `[0.7300, 0.8380]` | `0.0399` | `0.996574` / `0.595953` / `0.082949` | `slower` / **NOT_QUALIFIED** |
| `gemma-4-e4b-it-audio-safetensors` | `forecast.wav` (`367 × 2560`) | `transformers 5.22.1 BF16` | `16.370 ± 0.620` | `15.851 ± 0.533` | **0.9684×** `[0.9454, 0.9920]` | `0.0187` | `0.999907` / `0.991058` / `0.013728` | `slower` / **NOT_QUALIFIED** |
| `mistral-small-4-119b-vision-bf16` | `photo.jpg` (`407 × 4096`) | `llama.cpp v0.6.0 mtmd` | `105.459 ± 0.939` | `55.650 ± 0.779` | **0.5277×** `[0.5196, 0.5358]` | `0.0058` | `0.999984` / `0.999501` / `0.005829` | `slower` / **NOT_QUALIFIED** |
| `llama-4-scout-17b-16e-vision-bf16` | `photo.jpg` (`720 × 5120`, 5 tiles) | `llama.cpp v0.6.0 mtmd` | `302.420 ± 8.876` | `243.005 ± 5.599` | **0.8037×** `[0.7902, 0.8173]` | `0.0108` | `0.991252` / `0.090215` / `0.109052` | `slower` / **NOT_QUALIFIED** |

All 8 encoders are reproducibly **`slower`** than their respective reference (`0.4404×` to `0.9684×`, 95% CI upper bounds all `< 1.0000×`) and therefore **`NOT_QUALIFIED`** under D-142 (`>= 1.000×` per phase).
