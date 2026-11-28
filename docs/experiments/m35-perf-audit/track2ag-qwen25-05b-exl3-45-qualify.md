<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2AG: `qwen2.5-0.5b-instruct-exl3-4.5bpw` D-142 Qualification

- **Date:** 2026-11-28
- **Host:** `spark` (`spark-c4e2`, NVIDIA DGX Spark GB10 `sm_121`)
- **Job:** `t1-q25-exl3-c36d65ef` (`--gpu`, ticket `4785`, `rc 0`, wall `121.56 s`)
- **Binary:** `llmp-runtime` built from `main` @ `c36d65ef` (`sha256: 9229185a2e269077e5047f46ef85f68af033b07591c0a496ef176c840a9c8079`)
- **Artifact:** `37ecc9d898575879199b42db97e5cdfd2ec0241f41f896c2f89b7bc6275843b7` (`qwen2.5-0.5b-instruct-exl3-4.5bpw`)
- **Reference:** `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103`, fresh `Generator` per arm, `GreedySampler()`, `stop_conditions=[]`)
- **Protocol:** `n = 4` interleaved ABBA blocks (`A-B`, `B-A`, `A-B`, `B-A`), `llmp-drop-caches` before every arm, `depth_8k = 7936` (`context = 8192`, `slots = 1`), `1k` batch (`prompt = 1024`, `gen = 128`, `context = 4096`, `slots = 4`), `--equiv-bound 0.01`, `--ignore-eos`, `qwen25.i32` (`sha256: 5dbdbcf89d5885b51237d446a1809f5584b3a4fa9c2343813482186c57e63f1d`).

## Verdict

**`QUALIFIED`** (`8 faster`, `1 parity`, `0 slower`, `0 unresolved`, `greedy_ok = true`).

| Cell | Phase | Req | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-Sided 95% LB | Status |
| --- | --- | :---: | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | Y | `36926.57 ± 260.61` | `35429.82 ± 103.80` | **1.0422×** | `[1.0293, 1.0553]` | `1.0326×` | `faster` |
| `8k_c1_decode` (tok/s) | decode | Y | `293.14 ± 0.48` | `252.38 ± 1.69` | **1.1615×** | `[1.1491, 1.1740]` | `1.1523×` | `faster` |
| `8k_c1_wall` (s) | wall | N | `0.6482 ± 0.0018` | `0.7272 ± 0.0031` | **1.1220×** | `[1.1180, 1.1260]` | `1.1190×` | `faster` |
| `1k_c1_decode` (tok/s) | decode | Y | `365.21 ± 1.17` | `281.64 ± 0.82` | **1.2967×** | `[1.2914, 1.3021]` | `1.2928×` | `faster` |
| `1k_c1_wall` (s) | wall | N | `0.4027 ± 0.0011` | `0.4930 ± 0.0011` | **1.2242×** | `[1.2168, 1.2317]` | `1.2187×` | `faster` |
| `1k_c2_decode` (tok/s) | decode | Y | `606.16 ± 3.44` | `548.72 ± 3.10` | **1.1047×** | `[1.0959, 1.1135]` | `1.0982×` | `faster` |
| `1k_c2_wall` (s) | wall | N | `0.4851 ± 0.0020` | `0.5404 ± 0.0024` | **1.1139×** | `[1.1091, 1.1187]` | `1.1104×` | `faster` |
| `1k_c4_decode` (tok/s) | decode | Y | `1051.28 ± 6.77` | `1045.27 ± 2.68` | **1.0057×** | `[0.9925, 1.0192]` | `0.9959×` | `parity` |
| `1k_c4_wall` (s) | wall | N | `0.6132 ± 0.0018` | `0.6349 ± 0.0012` | **1.0354×** | `[1.0291, 1.0417]` | `1.0307×` | `faster` |

## Companion Control (`qwen2.5-0.5b-instruct-exl3-4.0bpw`)

In the same job (`116.61 s`, `greedy_ok = true`), `4.0bpw` improved to `7 faster, 1 slower, 1 unresolved` (`1k_c2_decode` flipped to `faster` at `1.0610×`; `1k_c4_decode` improved from `0.849×` to `0.9647×`, `1k_c4_wall 0.9968×`), remaining `kSlower` pending further C4 work.
