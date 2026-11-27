<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2H D-142 Qualification — `gemma-4-31b-it-nvfp4`

## Provenance

- **Host:** `spark` (`spark-c4e2`, NVIDIA GB10, `sm_121`)
- **Job:** `t1-gemma4-nvfp4-4e22ce8a` (`--gpu` exclusive, `n=4` dual blocks, `--vllm-gpu-util 0.45`, `--equiv-bound 0.01`)
- **Runtime:** `llmp-runtime` built from `main` `4e22ce8a` (includes Track 2H `17b5b829` `Float16Vec256PdlKernel`), `sha256: 1e8ecd28f0ccd2df6a26809baaa3223a99f3f7ec7a351589ec6c2d2b5a688574`
- **Artifact:** `52782f78a71087ca890676fe015c8beff5c11c2ee071279c4f08c7af058e6a47` (`gemma-4-31b-it-nvfp4`)
- **Comparator:** `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`, `blocks=4/4`

## Results — `QUALIFIED` (8/8 `faster`, 0 `slower`)

| Cell | Phase | `llmp` mean ± std | `vLLM v0.33.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1-sided LB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 1779.63 ± 13.16 | 1349.39 ± 15.73 | **1.3189×** | [1.3109, 1.3269] | 1.3130 | 0.0115 | `faster` |
| `decode_8k` | decode | 6.85 ± 0.01 | 6.58 ± 0.07 | **1.0406×** | [1.0261, 1.0553] | 1.0299 | 0.0193 | `faster` |
| `c1_decode` | decode | 7.04 ± 0.01 | 6.73 ± 0.01 | **1.0462×** | [1.0451, 1.0473] | 1.0454 | 0.0016 | `faster` |
| `c2_decode` | decode | 13.69 ± 0.18 | 13.09 ± 0.02 | **1.0461×** | [1.0317, 1.0608] | 1.0354 | 0.0197 | `faster` |
| `c4_decode` | decode | 25.41 ± 0.02 | 24.90 ± 0.03 | **1.0204×** | [1.0192, 1.0217] | 1.0195 | 0.0018 | `faster` |
| `c1_wall_tok_s` | wall | 6.88 ± 0.00 | 6.59 ± 0.00 | **1.0445×** | [1.0433, 1.0458] | 1.0436 | 0.0016 | `faster` |
| `c2_wall_tok_s` | wall | 12.93 ± 0.02 | 12.51 ± 0.02 | **1.0338×** | [1.0304, 1.0372] | 1.0313 | 0.0051 | `faster` |
| `c4_wall_tok_s` | wall | 23.06 ± 0.03 | 22.74 ± 0.02 | **1.0142×** | [1.0124, 1.0161] | 1.0129 | 0.0028 | `faster` |
