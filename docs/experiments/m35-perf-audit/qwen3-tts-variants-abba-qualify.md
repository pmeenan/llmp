<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: Qwen3-TTS 12 Hz Variants (`0.6B-Base`, `1.7B-Base`, `1.7B-CustomVoice`, `1.7B-VoiceDesign`)

- **Date:** 2026-11-29
- **Commit:** `33d7ea1a` (`[M3.5] Add 1-step-ahead pipelined conditional CUDA-graph decode`)
- **Runtime SHA-256:** `7272c16217954a0c08a3e51713cab65c360f5730c48aa6a9d4a2e2db6ffa3b1b` (identical binary across all three jobs)
- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Reference:** `llmp-tts-reference:20261103` (upstream `Qwen3-TTS`, BF16, 4-utterance prompt suite at C1/C2/C4)
- **Jobs:**
  - `trackA-qwen3tts-abba3` (`--gpu` exclusive, page cache dropped): completed all 3 paired ABBA blocks (`llmp→ref, ref→llmp, llmp→ref`) for `qwen3-tts-12hz-0.6b-base` before exiting `rc=1` on a post-measurement CLI typo (`parity_gate.py --input` instead of positional `input`). Feeding the 3 recorded blocks directly into `tools/parity_gate.py --equiv-bound 0.01` yields **`QUALIFIED`** (`6/6 faster`).
  - `trackA-qwen3tts-abba17b` (`--gpu` exclusive, `rc=0`, page cache dropped): `n=3` interleaved ABBA for `1.7b-base`, `1.7b-customvoice`, and `1.7b-voicedesign`.
  - `trackA-qwen3tts-abba4-cv-vd` (`--gpu` exclusive, `rc=0`, page cache dropped): `n=4` additional interleaved ABBA blocks on the exact same binary (`7272c162…`) and reference for `1.7b-customvoice` and `1.7b-voicedesign` (pooled `n=7` to resolve bimodal C2/C4 scheduling variance).

## Summary of D-142 Verdicts (`tools/parity_gate.py --equiv-bound 0.01`)

| Variant | Job(s) | Blocks | Verdict | `c1_inv_rtf` | `c2_inv_rtf` | `c4_inv_rtf` | `c1_wall_s` | `c2_wall_s` | `c4_wall_s` |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `qwen3-tts-12hz-0.6b-base` | `trackA-qwen3tts-abba3` | 3 | **`QUALIFIED`** | `2.0578×` `faster` | `1.2786×` `faster` | `1.6100×` `faster` | `1.9999×` `faster` | `1.1134×` `faster` | `1.5024×` `faster` |
| `qwen3-tts-12hz-1.7b-base` | `trackA-qwen3tts-abba17b` | 3 | **`NOT_QUALIFIED` (`kSlower`)** | `1.8795×` `faster` | `1.0392×` `faster` | `1.4212×` `faster` | `1.7833×` `faster` | `0.9425×` `slower` | `1.3423×` `faster` |
| `qwen3-tts-12hz-1.7b-customvoice` | `abba17b` + `abba4-cv-vd` | 7 | **`QUALIFIED`** | `1.8817×` `faster` | `1.3585×` `faster` | `1.1398×` `parity` | `2.0729×` `faster` | `1.2806×` `faster` | `0.9706×` `unresolved` |
| `qwen3-tts-12hz-1.7b-voicedesign` | `abba17b` + `abba4-cv-vd` | 7 | **`QUALIFIED`** | `1.8521×` `faster` | `1.2888×` `faster` | `1.3331×` `faster` | `2.1770×` `faster` | `1.3402×` `faster` | `1.4469×` `faster` |

---

## 1. `qwen3-tts-12hz-0.6b-base` (`trackA-qwen3tts-abba3`, `n=3`) — **`QUALIFIED`**

### Parity Gate Table

| Cell | Phase | Metric | Required | Ratio | 95% CI | Spread | Status |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `c1_inv_rtf` | decode | throughput | yes | **`2.0578×`** | `[1.9795, 2.1391]` | `0.0609` | `faster` |
| `c1_wall_s` | wall | latency | no | **`1.9999×`** | `[1.9239, 2.0788]` | `0.0593` | `faster` |
| `c2_inv_rtf` | decode | throughput | yes | **`1.2786×`** | `[1.2344, 1.3243]` | `0.0324` | `faster` |
| `c2_wall_s` | wall | latency | no | **`1.1134×`** | `[1.0583, 1.1714]` | `0.0451` | `faster` |
| `c4_inv_rtf` | decode | throughput | yes | **`1.6100×`** | `[1.4458, 1.7928]` | `0.1245` | `faster` |
| `c4_wall_s` | wall | latency | no | **`1.5024×`** | `[1.2562, 1.7970]` | `0.1922` | `faster` |

### Per-Block Measurements

| Block | Order | `llmp` C1/C2/C4 wall (s) | `llmp` C1/C2/C4 inv_rtf | `ref` C1/C2/C4 wall (s) | `ref` C1/C2/C4 inv_rtf |
| ---: | --- | --- | --- | --- | --- |
| 1 | `llmp → ref` | `3.840 / 3.795 / 2.204` | `3.6877 / 3.7312 / 6.0990` | `7.816 / 4.319 / 3.432` | `1.7706 / 2.8711 / 3.6826` |
| 2 | `ref → llmp` | `3.936 / 3.958 / 2.492` | `3.6586 / 3.6379 / 5.6174` | `7.827 / 4.326 / 3.446` | `1.7681 / 2.8663 / 3.6675` |
| 3 | `llmp → ref` | `4.059 / 3.989 / 2.247` | `3.4886 / 3.5498 / 5.8749` | `8.021 / 4.426 / 3.539` | `1.7255 / 2.8014 / 3.5713` |

---

## 2. `qwen3-tts-12hz-1.7b-base` (`trackA-qwen3tts-abba17b`, `n=3`) — **`NOT_QUALIFIED` (`kSlower`)**

All three `inv_rtf` decode cells are reproducibly `faster` (`1.8795×`, `1.0392×`, `1.4212×`), but `c2_wall_s` is reproducibly `slower` (`0.9425×` `[0.9291, 0.9561]`) because `llmp` generated slightly longer audio (`17.20 s` vs `15.60 s`) and lacks an HTTP micro-batch coalesce window for concurrent base64 `reference_audio` requests. Kept at `PerformanceStatus::kSlower` in `src/runtime/approvals.cc` and carried to M3.7.

| Cell | Phase | Metric | Required | Ratio | 95% CI | 1-Sided 95% LB | Status |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `c1_inv_rtf` | decode | throughput | yes | **`1.8795×`** | `[1.8366, 1.9233]` | `1.8503×` | `faster` |
| `c1_wall_s` | wall | latency | no | **`1.7833×`** | `[1.7427, 1.8249]` | `1.7556×` | `faster` |
| `c2_inv_rtf` | decode | throughput | yes | **`1.0392×`** | `[1.0244, 1.0542]` | `1.0292×` | `faster` |
| `c2_wall_s` | wall | latency | no | **`0.9425×`** | `[0.9291, 0.9561]` | `0.9334×` | `slower` |
| `c4_inv_rtf` | decode | throughput | yes | **`1.4212×`** | `[1.3694, 1.4750]` | `1.3858×` | `faster` |
| `c4_wall_s` | wall | latency | no | **`1.3423×`** | `[1.2988, 1.3873]` | `1.3127×` | `faster` |

| Block | Order | `llmp` C1/C2/C4 wall (s) | `llmp` C1/C2/C4 inv_rtf | `ref` C1/C2/C4 wall (s) | `ref` C1/C2/C4 inv_rtf |
| ---: | --- | --- | --- | --- | --- |
| 1 | `llmp → ref` | `6.746 / 6.547 / 3.601` | `2.5498 / 2.6271 / 4.3317` | `11.914 / 6.145 / 4.848` | `1.3698 / 2.5385 / 3.0856` |
| 2 | `ref → llmp` | `6.560 / 6.444 / 3.551` | `2.6220 / 2.6691 / 4.4837` | `11.802 / 6.114 / 4.822` | `1.3828 / 2.5515 / 3.1027` |
| 3 | `llmp → ref` | `6.611 / 6.502 / 3.647` | `2.6017 / 2.6455 / 4.3867` | `11.799 / 6.113 / 4.826` | `1.3832 / 2.5518 / 3.1001` |

---

## 3. `qwen3-tts-12hz-1.7b-customvoice` (`abba17b` + `abba4-cv-vd`, pooled `n=7`) — **`QUALIFIED`**

| Cell | Phase | Metric | Required | Ratio | 95% CI | Spread | Status |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `c1_inv_rtf` | decode | throughput | yes | **`1.8817×`** | `[1.8462, 1.9179]` | `0.1035` | `faster` |
| `c1_wall_s` | wall | latency | no | **`2.0729×`** | `[2.0338, 2.1127]` | `0.1141` | `faster` |
| `c2_inv_rtf` | decode | throughput | yes | **`1.3585×`** | `[1.1558, 1.5968]` | `0.5591` | `faster` |
| `c2_wall_s` | wall | latency | no | **`1.2806×`** | `[1.0533, 1.5570]` | `0.5683` | `faster` |
| `c4_inv_rtf` | decode | throughput | yes | **`1.1398×`** | `[0.9652, 1.3461]` | `0.6157` | `parity` |
| `c4_wall_s` | wall | latency | no | **`0.9706×`** | `[0.7640, 1.2333]` | `0.7405` | `unresolved` |

| Block | Job | Order | `llmp` C1/C2/C4 wall (s) | `llmp` C1/C2/C4 inv_rtf | `ref` C1/C2/C4 wall (s) | `ref` C1/C2/C4 inv_rtf |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `abba17b` | `llmp → ref` | `5.888 / 5.657 / 3.164` | `2.5407 / 2.7717 / 4.7790` | `12.072 / 5.850 / 4.539` | `1.3651 / 2.3796 / 3.1370` |
| 2 | `abba17b` | `ref → llmp` | `5.855 / 5.575 / 3.508` | `2.5551 / 2.8125 / 4.3554` | `11.846 / 5.761 / 4.472` | `1.3912 / 2.4162 / 3.1845` |
| 3 | `abba17b` | `llmp → ref` | `5.905 / 5.813 / 4.570` | `2.5336 / 2.5737 / 3.3437` | `12.074 / 5.828 / 4.525` | `1.3649 / 2.3885 / 3.1466` |
| 4 | `abba4-cv-vd` | `llmp → ref` | `5.694 / 3.940 / 5.867` | `2.6275 / 3.8988 / 3.1363` | `12.039 / 5.843 / 4.524` | `1.3688 / 2.3822 / 3.1474` |
| 5 | `abba4-cv-vd` | `ref → llmp` | `5.826 / 3.931 / 5.072` | `2.5677 / 3.4798 / 2.8862` | `11.917 / 5.775 / 4.478` | `1.3830 / 2.4103 / 3.1796` |
| 6 | `abba4-cv-vd` | `llmp → ref` | `5.686 / 3.668 / 4.716` | `2.6312 / 3.7298 / 3.4778` | `11.927 / 5.762 / 4.474` | `1.3818 / 2.4160 / 3.1831` |
| 7 | `abba4-cv-vd` | `ref → llmp` | `5.608 / 3.772 / 6.496` | `2.6675 / 3.8385 / 3.6082` | `11.986 / 5.811 / 4.509` | `1.3749 / 2.3955 / 3.1582` |

---

## 4. `qwen3-tts-12hz-1.7b-voicedesign` (`abba17b` + `abba4-cv-vd`, pooled `n=7`) — **`QUALIFIED`**

| Cell | Phase | Metric | Required | Ratio | 95% CI | Spread | Status |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `c1_inv_rtf` | decode | throughput | yes | **`1.8521×`** | `[1.8432, 1.8610]` | `0.0253` | `faster` |
| `c1_wall_s` | wall | latency | no | **`2.1770×`** | `[2.1666, 2.1875]` | `0.0297` | `faster` |
| `c2_inv_rtf` | decode | throughput | yes | **`1.2888×`** | `[1.0979, 1.5130]` | `0.5240` | `faster` |
| `c2_wall_s` | wall | latency | no | **`1.3402×`** | `[1.1511, 1.5603]` | `0.5417` | `faster` |
| `c4_inv_rtf` | decode | throughput | yes | **`1.3331×`** | `[1.1182, 1.5894]` | `0.5775` | `faster` |
| `c4_wall_s` | wall | latency | no | **`1.4469×`** | `[1.1808, 1.7729]` | `0.7497` | `faster` |

| Block | Job | Order | `llmp` C1/C2/C4 wall (s) | `llmp` C1/C2/C4 inv_rtf | `ref` C1/C2/C4 wall (s) | `ref` C1/C2/C4 inv_rtf |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `abba17b` | `llmp → ref` | `5.344 / 5.271 / 3.292` | `2.5598 / 2.5954 / 3.9616` | `11.599 / 6.180 / 5.448` | `1.3863 / 2.3302 / 2.8046` |
| 2 | `abba17b` | `ref → llmp` | `5.387 / 4.044 / 2.948` | `2.5392 / 3.6003 / 4.3955` | `11.826 / 6.259 / 5.525` | `1.3597 / 2.3006 / 2.7655` |
| 3 | `abba17b` | `llmp → ref` | `5.392 / 5.139 / 3.303` | `2.5372 / 2.7243 / 4.3595` | `11.719 / 6.239 / 5.499` | `1.3721 / 2.3080 / 2.7785` |
| 4 | `abba4-cv-vd` | `llmp → ref` | `5.399 / 5.353 / 4.863` | `2.5337 / 2.5557 / 2.8459` | `11.692 / 6.205 / 5.468` | `1.3754 / 2.3206 / 2.7947` |
| 5 | `abba4-cv-vd` | `ref → llmp` | `5.387 / 5.337 / 4.815` | `2.5396 / 2.5631 / 3.0406` | `11.733 / 6.240 / 5.497` | `1.3705 / 2.3077 / 2.7798` |
| 6 | `abba4-cv-vd` | `llmp → ref` | `5.356 / 4.057 / 3.230` | `2.5543 / 3.3526 / 4.4588` | `11.726 / 6.203 / 5.469` | `1.3713 / 2.3215 / 2.7940` |
| 7 | `abba4-cv-vd` | `ref → llmp` | `5.388 / 3.641 / 4.618` | `2.5390 / 3.7792 / 3.3434` | `11.677 / 6.193 / 5.463` | `1.3771 / 2.3252 / 2.7972` |
