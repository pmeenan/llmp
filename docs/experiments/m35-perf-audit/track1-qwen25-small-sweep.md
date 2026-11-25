<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Qwen2.5-0.5B & Qwen3.5-4B Small/Fast Models D-142 Qualification (`3774e76d`)

**Date:** 2026-11-25  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Candidate:** `llmp-runtime` (`cross` build from `3774e76d`, binary sha256 `d3abbe6f14364183c8ebd8d3963e2c67fb1305f47936335f9d8fa785c26c6d8d`)  
**Job:** `track1-qwen-small-qual-6` (`--gpu` exclusive, ticket `4418`, `--timeout 3600`, `15:44:48`–`16:02:49`, `rc 0`)  
**Log path:** `/home/pmeenan/.local/share/llmp/jobs/track1-qwen-small-qual-6/log`

## Protocol & Controls (D-142)

- **EXL3 models (`qwen2.5-0.5b-instruct-exl3-4.0bpw`, `qwen2.5-0.5b-instruct-exl3-4.5bpw`):**
  - **Reference:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`), `ext.count_match_tensor = lambda *args: 0`, `GreedySampler()`, `stop_conditions=[]`.
  - **Matched geometries:** `8k_c1` (`depth=7936` inside `max_context=8192`, `gen=128`, `conc=1`, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`, `context=4096` native / `max_batch_size=4` ref).
  - **Interleaved ABBA:** `n=5` blocks (`A -> B` on even blocks, `B -> A` on odd blocks); `sudo -n /usr/local/sbin/llmp-drop-caches` before every arm (`A` and `B`).
- **GGUF models (`qwen2.5-0.5b-instruct-fp16`, `qwen3.5-4b-nvfp4-gguf`):**
  - **Reference:** `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`).
  - **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0` (`-np 1` for `speed`, `-np 4` for `batch`), with `sudo -n /usr/local/sbin/llmp-drop-caches` before each model and `cache_prompt: false` / `timings.cache_n == 0` verified on every speed row (`cache_n_violations=0`).
- **Gate evaluation:** `tools/parity_gate.py` (95% two-sided Student-t CI; no offsetting across phases or concurrencies).

## Summary Verdict

| Model | Reference | Blocks | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells (D-142) | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `qwen2.5-0.5b-instruct-exl3-4.0bpw` | ExLlamaV3 `v1.6.6` | `5/5` | **`true`** | `0` | `3 / 6 / 0` | `8k_c1_prefill` (`0.6053×`), `8k_c1_wall` (`0.8660×`), `1k_c2_decode` (`0.5206×`), `1k_c2_wall` (`0.5634×`), `1k_c4_decode` (`0.4238×`), `1k_c4_wall` (`0.4957×`) | **`NOT_QUALIFIED`** | `kSlower` |
| `qwen2.5-0.5b-instruct-exl3-4.5bpw` | ExLlamaV3 `v1.6.6` | `5/5` | **`true`** | `0` | `3 / 6 / 0` | `8k_c1_prefill` (`0.6106×`), `8k_c1_wall` (`0.8906×`), `1k_c2_decode` (`0.5727×`), `1k_c2_wall` (`0.6124×`), `1k_c4_decode` (`0.4222×`), `1k_c4_wall` (`0.4919×`) | **`NOT_QUALIFIED`** | `kSlower` |
| `qwen2.5-0.5b-instruct-fp16` | `llama.cpp v1.0.0` | `5/5` | **`true`** | `0` | `5 / 1 / 2` | `prefill_7936` (`0.7336×`, `slower`), `c4_decode` (`1.1517×`, `unresolved`), `c4_wall_tok_s` (`1.1257×`, `unresolved`) | **`NOT_QUALIFIED`** | `kSlower` |
| `qwen3.5-4b-nvfp4-gguf` | `llama.cpp v1.0.0` | `5/5` | **`true`** | `0` | `6 / 1 / 1` | `prefill_8k` (`0.8032×`, `slower`), `c2_wall_tok_s` (`1.0059×`, `unresolved`) | **`NOT_QUALIFIED`** | `kSlower` |

---

## 1. `qwen2.5-0.5b-instruct-exl3-4.0bpw` (`n=5`, `greedy_ok=true`)

- **Artifact:** `cc8cd68227f00ab6a633b23f24a27a969b5ef8b1f0909f65f52a70fdf157f04f`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334dc77ad71f6a98d942d6df3ec64017f565`

| Cell | Phase | `llmp` mean ± std `[min..max]` | ExLlamaV3 `v1.6.6` mean ± std `[min..max]` | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `21642.49 ± 95.70` `[21523.23..21779.69]` | `35758.38 ± 345.07` `[35297.15..36223.60]` | `0.6053×` | `[0.5966, 0.6141]` | 0.0182 | `slower` |
| `8k_c1_decode` (tok/s) | decode | `289.11 ± 1.43` `[287.08..290.53]` | `266.81 ± 1.02` `[265.75..268.46]` | **`1.0836×`** | `[1.0731, 1.0942]` | 0.0213 | `faster` |
| `8k_c1_wall` (s) | wall | `0.81 ± 0.00` `[0.80..0.81]` | `0.70 ± 0.00` `[0.70..0.70]` | `0.8660×` | `[0.8601, 0.8719]` | 0.0100 | `slower` |
| `1k_c1_decode` (tok/s) | decode | `334.23 ± 8.87` `[327.99..349.64]` | `298.93 ± 1.03` `[297.81..300.21]` | **`1.1178×`** | `[1.0803, 1.1566]` | 0.0733 | `faster` |
| `1k_c1_wall` (s) | wall | `0.44 ± 0.01` `[0.42..0.44]` | `0.47 ± 0.00` `[0.46..0.47]` | **`1.0650×`** | `[1.0334, 1.0975]` | 0.0611 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `306.06 ± 3.10` `[304.12..311.30]` | `587.85 ± 1.62` `[586.24..589.88]` | `0.5206×` | `[0.5133, 0.5281]` | 0.0154 | `slower` |
| `1k_c2_wall` (s) | wall | `0.90 ± 0.01` `[0.89..0.91]` | `0.51 ± 0.00` `[0.51..0.51]` | `0.5634×` | `[0.5554, 0.5715]` | 0.0159 | `slower` |
| `1k_c4_decode` (tok/s) | decode | `474.10 ± 2.33` `[472.68..478.22]` | `1118.76 ± 3.26` `[1114.79..1122.49]` | `0.4238×` | `[0.4204, 0.4272]` | 0.0066 | `slower` |
| `1k_c4_wall` (s) | wall | `1.21 ± 0.00` `[1.21..1.22]` | `0.60 ± 0.00` `[0.60..0.60]` | `0.4957×` | `[0.4936, 0.4979]` | 0.0044 | `slower` |

---

## 2. `qwen2.5-0.5b-instruct-exl3-4.5bpw` (`n=5`, `greedy_ok=true`)

- **Artifact:** `37ecc9d898575879199b42db97e5cdfd2ec0241f41f896c2f89b7bc6275843b7`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.5bpw@030d3a4173c5a3e27e3c27dd7f6ab0fc00636d00`

| Cell | Phase | `llmp` mean ± std `[min..max]` | ExLlamaV3 `v1.6.6` mean ± std `[min..max]` | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `21610.88 ± 60.52` `[21547.54..21701.87]` | `35390.76 ± 216.75` `[35206.08..35739.18]` | `0.6106×` | `[0.6045, 0.6169]` | 0.0130 | `slower` |
| `8k_c1_decode` (tok/s) | decode | `284.50 ± 1.90` `[281.80..286.57]` | `253.80 ± 0.52` `[253.10..254.37]` | **`1.1209×`** | `[1.1133, 1.1286]` | 0.0141 | `faster` |
| `8k_c1_wall` (s) | wall | `0.81 ± 0.00` `[0.81..0.82]` | `0.72 ± 0.00` `[0.72..0.73]` | `0.8906×` | `[0.8857, 0.8955]` | 0.0097 | `slower` |
| `1k_c1_decode` (tok/s) | decode | `319.83 ± 1.28` `[318.29..321.58]` | `283.00 ± 0.75` `[282.17..283.85]` | **`1.1301×`** | `[1.1252, 1.1351]` | 0.0083 | `faster` |
| `1k_c1_wall` (s) | wall | `0.45 ± 0.00` `[0.45..0.46]` | `0.49 ± 0.00` `[0.49..0.49]` | **`1.0798×`** | `[1.0760, 1.0836]` | 0.0075 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `315.25 ± 1.37` `[313.46..317.21]` | `550.45 ± 1.51` `[549.10..552.84]` | `0.5727×` | `[0.5678, 0.5777]` | 0.0107 | `slower` |
| `1k_c2_wall` (s) | wall | `0.88 ± 0.00` `[0.87..0.88]` | `0.54 ± 0.00` `[0.54..0.54]` | `0.6124×` | `[0.6087, 0.6162]` | 0.0073 | `slower` |
| `1k_c4_decode` (tok/s) | decode | `443.45 ± 1.58` `[442.25..446.20]` | `1050.41 ± 2.67` `[1048.11..1053.64]` | `0.4222×` | `[0.4207, 0.4236]` | 0.0031 | `slower` |
| `1k_c4_wall` (s) | wall | `1.28 ± 0.00` `[1.28..1.29]` | `0.63 ± 0.00` `[0.63..0.63]` | `0.4919×` | `[0.4894, 0.4944]` | 0.0053 | `slower` |

---

## 3. `qwen2.5-0.5b-instruct-fp16` (`n=5`, `greedy_ok=true`, `cache_n_violations=0`)

- **Artifact:** `2a061cb5a6460ddf6f65fc36fd2c6abae026944cb84d14de652773dfbb4077ff`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-fp16.gguf`
- **Config:** `mode=dual`, `split_phases=true`, `max_context=8192`, `depth=7936`, `slots=4`, `blocks=5/5`

| Cell | Phase | `llmp` mean ± std `[min..max]` (tok/s) | `llama.cpp v1.0.0` mean ± std `[min..max]` (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | `21078.83 ± 145.66` `[20824.38..21262.14]` | `28742.35 ± 744.16` `[26663.40..29272.55]` | `0.7336×` | `[0.7176, 0.7500]` | 0.0333 | `slower` |
| `decode_7936` | decode | `554.63 ± 89.32` `[517.11..807.79]` | `172.09 ± 5.62` `[167.00..181.29]` | **`3.1944×`** | `[2.8118, 3.6290]` | 0.9010 | `faster` |
| `c1_decode` | decode | `333.04 ± 14.89` `[296.08..344.49]` | `169.33 ± 8.75` `[163.31..189.14]` | **`1.9671×`** | `[1.8861, 2.0516]` | 0.1603 | `faster` |
| `c2_decode` | decode | `425.06 ± 33.41` `[342.40..452.53]` | `277.84 ± 14.20` `[265.62..305.56]` | **`1.5270×`** | `[1.4117, 1.6516]` | 0.2426 | `faster` |
| `c4_decode` | decode | `522.99 ± 60.37` `[394.75..594.05]` | `451.42 ± 16.62` `[436.14..482.89]` | `1.1517×` | `[0.9872, 1.3435]` | 0.3052 | `unresolved` |
| `c1_wall_tok_s` | wall | `306.32 ± 12.77` `[274.80..316.27]` | `162.75 ± 8.09` `[156.99..180.95]` | **`1.8826×`** | `[1.8085, 1.9597]` | 0.1479 | `faster` |
| `c2_wall_tok_s` | wall | `382.10 ± 26.87` `[315.36..406.34]` | `260.94 ± 12.28` `[250.13..284.79]` | **`1.4622×`** | `[1.3654, 1.5659]` | 0.2108 | `faster` |
| `c4_wall_tok_s` | wall | `461.06 ± 47.08` `[359.15..514.59]` | `407.71 ± 13.64` `[394.26..433.95]` | `1.1257×` | `[0.9833, 1.2886]` | 0.2628 | `unresolved` |

---

## 4. `qwen3.5-4b-nvfp4-gguf` (`n=5`, `greedy_ok=true`, `cache_n_violations=0`)

- **Artifact:** `d73a66cd906c35d80bbb634ffa8a29b4e0b7f9e7c8f7ef8a2b42ece63162a519`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9ec432e38872ec9d9707183642cf885ad6/qwen3.5-4b-nvfp4.gguf`
- **Config:** `mode=dual`, `split_phases=true`, `context=10240`, `ref_context=40960`, `max_context=10240`, `depth=8192`, `slots=4`, `blocks=5/5`

| Cell | Phase | `llmp` mean ± std `[min..max]` (tok/s) | `llama.cpp v1.0.0` mean ± std `[min..max]` (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | `5900.73 ± 13.16` `[5882.52..5922.74]` | `7347.13 ± 87.20` `[7110.16..7417.80]` | `0.8032×` | `[0.7973, 0.8091]` | 0.0116 | `slower` |
| `decode_8k` | decode | `68.69 ± 0.27` `[68.26..69.25]` | `66.58 ± 0.53` `[66.15..67.53]` | **`1.0317×`** | `[1.0230, 1.0405]` | 0.0155 | `faster` |
| `c1_decode` | decode | `73.43 ± 0.22` `[73.00..73.74]` | `70.73 ± 1.11` `[68.48..72.46]` | **`1.0383×`** | `[1.0217, 1.0551]` | 0.0343 | `faster` |
| `c2_decode` | decode | `131.36 ± 0.45` `[130.23..131.88]` | `126.59 ± 2.42` `[124.10..130.92]` | **`1.0378×`** | `[1.0121, 1.0641]` | 0.0529 | `faster` |
| `c4_decode` | decode | `221.49 ± 0.93` `[220.13..223.13]` | `199.34 ± 3.11` `[195.31..204.04]` | **`1.1112×`** | `[1.0959, 1.1268]` | 0.0314 | `faster` |
| `c1_wall_tok_s` | wall | `66.34 ± 0.14` `[66.19..66.55]` | `65.02 ± 0.86` `[63.23..66.20]` | **`1.0204×`** | `[1.0078, 1.0332]` | 0.0271 | `faster` |
| `c2_wall_tok_s` | wall | `110.00 ± 0.58` `[108.40..110.50]` | `109.36 ± 1.81` `[106.63..112.20]` | `1.0059×` | `[0.9833, 1.0290]` | 0.0489 | `unresolved` |
| `c4_wall_tok_s` | wall | `166.51 ± 0.52` `[165.89..167.42]` | `159.12 ± 2.30` `[155.94..161.90]` | **`1.0466×`** | `[1.0332, 1.0602]` | 0.0294 | `faster` |
