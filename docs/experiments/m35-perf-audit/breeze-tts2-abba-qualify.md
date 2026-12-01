<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-142 Qualification: `breeze-tts-2`

- **Date:** 2026-11-28
- **Commit:** `9159009e` (`[M3.5] Track2BN-Gemma4C4-VecQv13L2Stream-OwnerGroup2-And-CommonRead`)
- **Runtime SHA-256:** `5ac78b7fc5f5fcac71e1f375aeabf5fafbd65e7cf59e813d2656630368d93ddd`
- **Composition:** `a3a1d35b67fd386190ec30cce41f2f5ff6ef88fad67245db28232d1169be747f`
- **Host:** `spark-b` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Job:** `breeze-9159009e-abba` (`--gpu` exclusive, `n=4` interleaved ABBA `llmp→ref, ref→llmp, ref→llmp, llmp→ref` vs `llmp-tts-reference:20261103`, `--equiv-bound 0.01`, page cache dropped before run)
- **Sampling & Prompt Controls:** Checkpoint-default sampling `temperature=0.9`, `top_k=50`, `repetition_penalty=1.1`, `do_sample=True` across 8 distinct English prompts (`seed=42..49`). **0 runaways / 0 cap hits across all 192 timed utterances** (`llmp` 96 utterances: `46–76` frames / `3.68–6.08 s`, total `36.72–39.12 s` per 8-prompt cell; `ref` 96 utterances: `49–72` frames / `3.92–5.76 s`, total `36.00 s` per 8-prompt cell; 100% clean EOS termination).
- **Verdict:** **`QUALIFIED`** (`6/6 faster`, `0 parity`, `0 slower`, `0 unresolved`)

## Prompt Suite (8 Distinct Utterances, Seeds 42–49)

1. `"The morning train arrived early at the quiet coastal station."` (`seed=42`)
2. `"Engineers carefully tested every sensor before launching the weather balloon."` (`seed=43`)
3. `"Sunlight filtered through tall pine trees along the mountain trail."` (`seed=44`)
4. `"Clear communication helps distributed teams solve complex technical problems quickly."` (`seed=45`)
5. `"Fresh rain cooled the stone courtyard after a warm summer afternoon."` (`seed=46`)
6. `"Musicians tuned their instruments quietly before the evening concert began."` (`seed=47`)
7. `"Careful planning kept the small harbor running smoothly through winter storms."` (`seed=48`)
8. `"Bright lanterns guided travelers across the wooden bridge at dusk."` (`seed=49`)

## Parity Gate Summary (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | Metric | Required | Ratio (`llmp/ref`) | 95% CI | 1-Sided 95% LB | Spread | `llmp` range | `ref` range | Status |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| `c1_inv_rtf` | c1 | throughput | yes | **`1.6030×`** | `[1.5841, 1.6221]` | `1.5890×` | `0.0235` | `1.1425–1.1529` | `0.7096–0.7178` | `faster` |
| `c2_inv_rtf` | c2 | throughput | yes | **`1.7927×`** | `[1.4870, 2.1613]` | `1.5613×` | `0.3900` | `1.1507–1.4314` | `0.7093–0.7141` | `faster` |
| `c4_inv_rtf` | c4 | throughput | yes | **`2.7722×`** | `[2.6601, 2.8891]` | `2.6889×` | `0.1693` | `1.9066–2.0146` | `0.7085–0.7143` | `faster` |
| `c1_wall_s` | wall | latency | no | **`1.5283×`** | `[1.5103, 1.5464]` | `1.5149×` | `0.0224` | `32.752–33.050 s` | `50.150–50.733 s` | `faster` |
| `c2_wall_s` | wall | latency | no | **`1.7060×`** | `[1.4178, 2.0527]` | `1.4879×` | `0.3841` | `26.375–32.815 s` | `50.412–50.757 s` | `faster` |
| `c4_wall_s` | wall | latency | no | **`2.6209×`** | `[2.5452, 2.6988]` | `2.5647×` | `0.1165` | `18.981–19.721 s` | `50.400–50.812 s` | `faster` |

## Per-Block Measurements & Per-Utterance Durations

| Block | Order | Engine | Cell | Wall (s) | Audio (s) | Inv-RTF | Per-utterance durations (s) | Per-utterance frames |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `llmp → ref` | `llmp` | C1 | `33.050` | `37.760` | `1.1425` | `[3.76, 4.96, 3.76, 5.12, 4.24, 5.68, 4.48, 5.76]` | `[47, 62, 47, 64, 53, 71, 56, 72]` |
| 1 | `llmp → ref` | `llmp` | C2 | `32.561` | `37.760` | `1.1597` | `[3.76, 4.96, 3.76, 5.12, 4.24, 5.68, 4.48, 5.76]` | `[47, 62, 47, 64, 53, 71, 56, 72]` |
| 1 | `llmp → ref` | `llmp` | C4 | `19.299` | `38.240` | `1.9814` | `[3.76, 4.96, 4.32, 5.84, 4.24, 5.36, 6.08, 3.68]` | `[47, 62, 54, 73, 53, 67, 76, 46]` |
| 1 | `llmp → ref` | `ref` | C1/C2/C4 | `50.150 / 50.412 / 50.467` | `36.000` | `0.7178 / 0.7141 / 0.7133` | `[4.0, 5.76, 4.32, 4.72, 3.92, 5.28, 4.0, 4.0]` | `[50, 72, 54, 59, 49, 66, 50, 50]` |
| 2 | `ref → llmp` | `ref` | C1/C2/C4 | `50.431 / 50.441 / 50.400` | `36.000` | `0.7138 / 0.7137 / 0.7143` | `[4.0, 5.76, 4.32, 4.72, 3.92, 5.28, 4.0, 4.0]` | `[50, 72, 54, 59, 49, 66, 50, 50]` |
| 2 | `ref → llmp` | `llmp` | C1 | `32.752` | `37.760` | `1.1529` | `[3.76, 4.96, 3.76, 5.12, 4.24, 5.68, 4.48, 5.76]` | `[47, 62, 47, 64, 53, 71, 56, 72]` |
| 2 | `ref → llmp` | `llmp` | C2 | `27.329` | `39.120` | `1.4314` | `[3.76, 4.96, 4.24, 5.68, 4.80, 5.44, 4.48, 5.76]` | `[47, 62, 53, 71, 60, 68, 56, 72]` |
| 2 | `ref → llmp` | `llmp` | C4 | `19.145` | `38.240` | `1.9974` | `[3.76, 4.96, 4.32, 5.84, 4.24, 5.36, 6.08, 3.68]` | `[47, 62, 54, 73, 53, 67, 76, 46]` |
| 3 | `ref → llmp` | `ref` | C1/C2/C4 | `50.205 / 50.548 / 50.494` | `36.000` | `0.7171 / 0.7122 / 0.7130` | `[4.0, 5.76, 4.32, 4.72, 3.92, 5.28, 4.0, 4.0]` | `[50, 72, 54, 59, 49, 66, 50, 50]` |
| 3 | `ref → llmp` | `llmp` | C1 | `33.036` | `37.760` | `1.1430` | `[3.76, 4.96, 3.76, 5.12, 4.24, 5.68, 4.48, 5.76]` | `[47, 62, 47, 64, 53, 71, 56, 72]` |
| 3 | `ref → llmp` | `llmp` | C2 | `32.815` | `37.760` | `1.1507` | `[3.76, 4.96, 3.76, 5.12, 4.24, 5.68, 4.48, 5.76]` | `[47, 62, 47, 64, 53, 71, 56, 72]` |
| 3 | `ref → llmp` | `llmp` | C4 | `19.721` | `37.600` | `1.9066` | `[4.48, 4.24, 4.24, 5.28, 4.24, 5.36, 6.08, 3.68]` | `[56, 53, 53, 66, 53, 67, 76, 46]` |
| 4 | `llmp → ref` | `llmp` | C1 | `33.024` | `37.760` | `1.1434` | `[3.76, 4.96, 3.76, 5.12, 4.24, 5.68, 4.48, 5.76]` | `[47, 62, 47, 64, 53, 71, 56, 72]` |
| 4 | `llmp → ref` | `llmp` | C2 | `26.375` | `36.720` | `1.3922` | `[3.92, 5.28, 3.76, 5.12, 4.24, 5.68, 5.04, 3.68]` | `[49, 66, 47, 64, 53, 71, 63, 46]` |
| 4 | `llmp → ref` | `llmp` | C4 | `18.981` | `38.240` | `2.0146` | `[3.76, 4.96, 4.32, 5.84, 4.24, 5.36, 6.08, 3.68]` | `[47, 62, 54, 73, 53, 67, 76, 46]` |
| 4 | `llmp → ref` | `ref` | C1/C2/C4 | `50.733 / 50.757 / 50.812` | `36.000` | `0.7096 / 0.7093 / 0.7085` | `[4.0, 5.76, 4.32, 4.72, 3.92, 5.28, 4.0, 4.0]` | `[50, 72, 54, 59, 49, 66, 50, 50]` |
