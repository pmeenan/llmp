<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: EXL3 MoE D-142 Qualification (`gpt-oss-120b-exl3`, `mimo-v2.6-flash-rl-exl3`) Post-`caac385e`/`706879cb`

**Date:** 2026-11-25  
**Host:** `spark` (NVIDIA DGX Spark GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)  
**Candidate:** `llmp-runtime` (`cross` build from `706879cb4fe2daae4287cd4b28742aad8961e57a`, binary sha256 `1a54e1a2f98e1ecd4bf5ba0d84e572b9c4bf60a3971b8a9b522fe6821edbd70c`)  
**Reference:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@31246ea7c9a8`)  
**Job:** `track1-exl3-moe-abba2` (`--gpu` exclusive, `n=3` interleaved ABBA blocks per model, `rc 0`): `/home/pmeenan/.local/share/llmp/jobs/track1-exl3-moe-abba2/log`

## Protocol & Controls (D-142)

- **Matched geometries:** `8k_c1` (`depth=8192`, `gen=128`, `conc=1`, `context=12288` native / `Cache(max_num_tokens=40960)` F16 K/V ref, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`, `context=12288` native / `max_batch_size=conc` ref, `ignore_eos=true` / `stop_conditions=[]`).
- **Interleaved ABBA (swap mode):** `A -> B` on even blocks (`b0`, `b2`), `B -> A` on odd block (`b1`); `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm (`A` and `B`).
- **Gate evaluation:** `tools/parity_gate.py` (95% two-sided Student-t CI; no offsetting across phases, depths, or concurrencies).

## Summary Verdict

| Model | Job ID | Blocks | `greedy_ok` | Cells `faster` | `slower` | `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `gpt-oss-120b-exl3` (4.02 bpw) | `track1-exl3-moe-abba2` | 3 | `true` (3/3) | 5/9 (1/5 req + 4/4 wall) | 3 (`8k_c1_decode`, `1k_c1_decode`, `1k_c4_decode`) | 1 (`1k_c2_decode`) | `NOT_QUALIFIED` | `kSlower` |
| `mimo-v2.6-flash-rl-exl3` (2.27 bpw) | `track1-exl3-moe-abba2` | 3 | `true` (3/3) | 6/9 (2/5 req + 4/4 wall) | 3 (`8k_c1_decode`, `1k_c1_decode`, `1k_c2_decode`) | 0 | `NOT_QUALIFIED` | `kSlower` |

---

## 1. `gpt-oss-120b-exl3` (`n=3`, `greedy_ok=true`)

- **Artifact:** `9395a08403fe34837c6775c9920989fdfa676ed28d5171cf24887c2621607f9f`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gpt-oss-120b-exl3@2afc5709f5cd74889dbf1ce0932b03f33edec515`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Per-block ratios (`b0`, `b1`, `b2`) | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `2371.39..2383.21` | `1543.73..1552.21` | **`1.5362×`** `[1.5312, 1.5413]` | `1.5342×`, `1.5383×`, `1.5361×` | 0.0041 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `52.72..52.88` | `54.10..54.28` | `0.9742×` `[0.9677, 0.9807]` | `0.9712×`, `0.9752×`, `0.9761×` | 0.0049 | `slower` |
| `8k_c1_wall` (s) | wall | `5.839..5.860` | `7.617..7.654` | **`1.3051×`** `[1.2992, 1.3111]` | `1.3023×`, `1.3067×`, `1.3063×` | 0.0043 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `56.25..56.48` | `57.72..57.90` | `0.9740×` `[0.9684, 0.9795]` | `0.9715×`, `0.9758×`, `0.9745×` | 0.0043 | `slower` |
| `1k_c1_wall` (s) | wall | `2.825..2.833` | `3.401..3.415` | **`1.2049×`** `[1.1967, 1.2131]` | `1.2014×`, `1.2079×`, `1.2054×` | 0.0065 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `76.37..77.00` | `77.06..77.29` | `0.9923×` `[0.9814, 1.0033]` | `0.9881×`, `0.9968×`, `0.9919×` | 0.0088 | `unresolved` |
| `1k_c2_wall` (s) | wall | `4.468..4.487` | `5.604..5.631` | **`1.2539×`** `[1.2426, 1.2653]` | `1.2488×`, `1.2576×`, `1.2553×` | 0.0088 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `96.44..96.95` | `99.31..99.77` | `0.9703×` `[0.9631, 0.9776]` | `0.9669×`, `0.9718×`, `0.9722×` | 0.0053 | `slower` |
| `1k_c4_wall` (s) | wall | `7.566..7.606` | `9.751..9.791` | **`1.2868×`** `[1.2773, 1.2964]` | `1.2827×`, `1.2903×`, `1.2874×` | 0.0076 | `faster` |

**Delta vs prior baseline ([GO-EXL3-SPEED](../m35-go-exl3-speed/README.md)):** `8k_c1_decode` improved `0.958× -> 0.9742×`, `1k_c2_decode` `0.975× -> 0.9923×`, `1k_c4_decode` `0.960× -> 0.9703×`, with all 4 wall cross-checks `1.2049–1.3051×` faster. Remains `kSlower` in `src/runtime/approvals.cc` due to the 2.6–3.0% decode gap on `8k_c1`, `1k_c1`, and `1k_c4`.

---

## 2. `mimo-v2.6-flash-rl-exl3` (`n=3`, `greedy_ok=true`)

- **Artifact:** `24ee7041f575e0625118c39a40e9bd58a35746974209add1ade316474dda79a5`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/benthecarman/MiMo-V2.6-Flash-RL-exl3@5ae87b830eb950c705967aea6130601a8e1f74a5`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Per-block ratios (`b0`, `b1`, `b2`) | Spread | Status |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `1043.22..1049.27` | `862.76..876.27` | **`1.2057×`** `[1.1852, 1.2267]` | `1.1974×`, `1.2141×`, `1.2057×` | 0.0167 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `29.55..29.72` | `29.96..30.03` | `0.9887×` `[0.9837, 0.9938]` | `0.9897×`, `0.9901×`, `0.9864×` | 0.0037 | `slower` |
| `8k_c1_wall` (s) | wall | `12.080..12.150` | `13.577..13.732` | **`1.1290×`** `[1.1154, 1.1428]` | `1.1239×`, `1.1349×`, `1.1281×` | 0.0109 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `30.26..30.44` | `30.84..30.96` | `0.9830×` `[0.9778, 0.9882]` | `0.9853×`, `0.9825×`, `0.9812×` | 0.0041 | `slower` |
| `1k_c1_wall` (s) | wall | `5.473..5.498` | `5.806..5.826` | **`1.0606×`** `[1.0585, 1.0628]` | `1.0609×`, `1.0613×`, `1.0597×` | 0.0017 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `42.05..42.08` | `42.61..42.75` | `0.9855×` `[0.9808, 0.9901]` | `0.9854×`, `0.9836×`, `0.9874×` | 0.0037 | `slower` |
| `1k_c2_wall` (s) | wall | `8.649..8.665` | `9.109..9.125` | **`1.0526×`** `[1.0501, 1.0551]` | `1.0532×`, `1.0515×`, `1.0531×` | 0.0018 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `58.61..58.86` | `58.07..58.30` | **`1.0095×`** `[1.0009, 1.0182]` | `1.0113×`, `1.0055×`, `1.0117×` | 0.0062 | `faster` |
| `1k_c4_wall` (s) | wall | `13.857..13.909` | `15.489..15.513` | **`1.1163×`** `[1.1128, 1.1199]` | `1.1178×`, `1.1149×`, `1.1163×` | 0.0029 | `faster` |

**Delta vs prior baseline ([MIMO-EXL3-SPEED](../m35-mimo-exl3-speed/README.md)):** `8k_c1_prefill` improved `1.150× -> 1.2057×`, `8k_c1_decode` `0.951× -> 0.9887×`, `1k_c1_decode` `0.960× -> 0.9830×`, `1k_c2_decode` `0.915× -> 0.9855×`, and `1k_c4_decode` flipped from `0.906×` to **`1.0095×` (`faster`)**, with all 4 wall cross-checks `1.0526–1.1290×` faster. Remains `kSlower` in `src/runtime/approvals.cc` due to the 1.1–1.7% decode gap on `8k_c1`, `1k_c1`, and `1k_c2`.
