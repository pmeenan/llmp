<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W7 D-142 Qualification: `qwen3-tts-12hz-1.7b-base`

- **Date:** 2026-12-01
- **Host:** `spark-b` (NVIDIA GB10, `sm_121a`, exclusive `--gpu`)
- **Commit:** `d2a3e3c2` (speech HTTP micro-batch coalesce in `Server::Serve()`, 50 ms default window, zero C1 wait when no peer is in flight)
- **Reference:** `llmp-tts-reference:20261103` (`Qwen3-TTS 1.7B-Base BF16`)
- **Protocol:** `n=3` interleaved blocks (`llmp -> ref`, `ref -> llmp`, `llmp -> ref`), `tools/parity_gate.py --equiv-bound 0.01`
- **Verdict:** **`QUALIFIED`** (`6/6 faster`, 0 `slower`, 0 `unresolved`)

## Motivation

In M3.5 Track A (`docs/experiments/m35-perf-audit/qwen3-tts-variants-abba-qualify.md`), `qwen3-tts-12hz-1.7b-base` passed all 3 `inv_rtf` cells (`1.8795×` / `1.0392×` / `1.4212×`) and `c1`/`c4` wall latency (`1.7833×` / `1.3423×`), but missed `c2_wall_s` at `0.9425×` because concurrent `/v1/audio/speech` requests carrying large base64 `reference_audio` payloads arrived staggered and serialized instead of coalescing into a single GPU batch. Commit `d2a3e3c2` added event-driven speech HTTP micro-batch coalescing with RAII guards (`SpeechInflightGuard`, `HeadReadingGuard`), lifting live C2/C4 batch utilization without adding C1 latency.

## Results (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Metric | N | `llmp` range | `ref` range | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | --- | ---: | --- | --- | ---: | --- | ---: | --- |
| `c1_inv_rtf` | decode | throughput | 3 | 2.6271–2.6961 | 1.3854–1.4060 | **1.9151×** | [1.8712, 1.9600] | 0.0355 | `faster` |
| `c2_inv_rtf` | decode | throughput | 3 | 3.6368–3.8232 | 2.3782–2.4113 | **1.5591×** | [1.4901, 1.6313] | 0.0563 | `faster` |
| `c4_inv_rtf` | decode | throughput | 3 | 4.2271–4.7978 | 2.9851–3.0202 | **1.5307×** | [1.2865, 1.8211] | 0.1945 | `faster` |
| `c1_wall_s` | wall | latency | 3 | 5.4005–5.5422 s | 10.5261–10.6825 s | **1.9467×** | [1.9020, 1.9923] | 0.0361 | `faster` |
| `c2_wall_s` | wall | latency | 3 | 3.8293–4.1795 s | 5.8393–5.9204 s | **1.4624×** | [1.3312, 1.6066] | 0.1083 | `faster` |
| `c4_wall_s` | wall | latency | 3 | 3.2015–3.4634 s | 4.7944–4.8508 s | **1.4662×** | [1.3190, 1.6299] | 0.1178 | `faster` |

`c2_wall_s` improved from `0.9425×` to **`1.4624×`** (`[1.3312, 1.6066]`), and all 6 cells are reproducibly `faster` than `llmp-tts-reference:20261103`. `qwen3-tts-12hz-1.7b-base` flips from `PerformanceStatus::kSlower` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.
