<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2S Qualification: `gpt-oss-120b-exl3`

- **Date:** 2026-11-27
- **Commit:** `89225654` (`main`, including Track 2S `src/components/attention.cc` Q/V/K sibling fusion before `qkv_bias` `Add`)
- **Host:** `spark` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `t1-gptoss-exl3-89225654-2` (`n=4` ABBA vs `ExLlamaV3 v1.6.6`, `--equiv-bound 0.01`, `--ignore-eos`, `greedy_ok=true` on 4/4 native blocks)
- **Verdict:** **`QUALIFIED`** (`9/9 faster`, `0 slower`, `0 unresolved`)

| Cell | Required | Status | Ratio | 95% CI | 1-Sided 95% LB |
| --- | --- | --- | --- | --- | --- |
| `8k_c1_prefill` | yes | `faster` | `1.5427×` | `[1.5287, 1.5568]` | `1.5324×` |
| `8k_c1_decode` | yes | `faster` | `1.0651×` | `[1.0594, 1.0708]` | `1.0609×` |
| `8k_c1_wall` | no | `faster` | `1.3555×` | `[1.3473, 1.3638]` | `1.3494×` |
| `1k_c1_decode` | yes | `faster` | `1.0830×` | `[1.0759, 1.0901]` | `1.0777×` |
| `1k_c1_wall` | no | `faster` | `1.2948×` | `[1.2881, 1.3015]` | `1.2899×` |
| `1k_c2_decode` | yes | `faster` | `1.0686×` | `[1.0637, 1.0736]` | `1.0650×` |
| `1k_c2_wall` | no | `faster` | `1.3271×` | `[1.3208, 1.3334]` | `1.3225×` |
| `1k_c4_decode` | yes | `faster` | `1.0536×` | `[1.0406, 1.0669]` | `1.0440×` |
| `1k_c4_wall` | no | `faster` | `1.3569×` | `[1.3441, 1.3699]` | `1.3474×` |
