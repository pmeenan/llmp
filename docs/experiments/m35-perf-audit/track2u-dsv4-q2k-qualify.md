<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2U Qualification: `deepseek-v4-flash-0731-ud-q2_k_xl`

- **Date:** 2026-11-27
- **Commit:** `662bc6a5` (`main`, including Track 2U `0c5e8f22`: `Q4_K` 3..8-row rank-hijack fix, single-decode `Q2_K`/`IQ2_XXS` `DotMulti` `P=4` & `routed_p4`, DeepSeek V4 MQA `K==V, GQA=64, sinks` Split-K FlashDecoding with 3-stage `cp.async.cg` & `discard.global.L2`, and `mqa_fast`/`mqa_sparse` `pdl_lc()`)
- **Host:** `spark` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `t1-dsv4-q2k-662bc6a5-r2` (`n=4` swap ABBA vs `llama.cpp v1.0.0`, `--equiv-bound 0.01`, `--ignore-eos`, `-lm dio`, `greedy_ok=true`, `cache_n_violations=0`, elapsed 100m 39s with `fast_abba.py` swap server reuse)
- **Verdict:** **`QUALIFIED`** (`7 faster`, `1 parity`, `0 slower`, `0 unresolved`)

| Cell | Required | Status | Ratio | 95% CI | 1-Sided 95% LB | llmp mean | ref mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `prefill_8k` | yes | `faster` | `1.9965×` | `[1.9877, 2.0054]` | `1.9900×` | `854.38 tok/s` | `427.93 tok/s` |
| `decode_8k` | yes | `faster` | `1.1264×` | `[1.1083, 1.1447]` | `1.1130×` | `21.39 tok/s` | `18.99 tok/s` |
| `c1_decode` | yes | `faster` | `1.0851×` | `[1.0784, 1.0919]` | `1.0802×` | `21.10 tok/s` | `19.44 tok/s` |
| `c2_decode` | yes | `faster` | `1.0100×` | `[1.0059, 1.0141]` | `1.0070×` | `32.86 tok/s` | `32.54 tok/s` |
| `c4_decode` | yes | `parity` | `1.0119×` | `[0.9856, 1.0390]` | `0.9924×` | `47.71 tok/s` | `47.16 tok/s` |
| `c1_wall_tok_s` | no | `faster` | `1.1428×` | `[1.1350, 1.1506]` | `1.1370×` | `16.35 tok/s` | `14.31 tok/s` |
| `c2_wall_tok_s` | no | `faster` | `1.1231×` | `[1.1183, 1.1278]` | `1.1195×` | `22.73 tok/s` | `20.24 tok/s` |
| `c4_wall_tok_s` | no | `faster` | `1.1528×` | `[1.1411, 1.1645]` | `1.1441×` | `28.92 tok/s` | `25.08 tok/s` |
