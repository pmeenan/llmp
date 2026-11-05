<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Joined prefill for the qwen35 mapping (M3.5 slice J1, 2026-11-05)

`kDensePolicies` (`src/spec/mappings/rules.h`) sets `prompts_alone`, which
the `qwen35` mapping (Qwen3.8-27B chat, the Clef-Flash BF16 backbone) and the
Clef backbone mapping derived from it inherit. The P1 review found no Gated
DeltaNet reason for it (Qwen3.8 Flash Next, also `lllf`, joins its prompts in
production), and P1's experiment `p1-diag2` found joined decision prompts 1.2
to 1.6 times faster, but with answers that moved with their peers. This slice
gave `qwen35` (and Clef) its own policy without `prompts_alone`, built an
exact contamination test, measured the references' own batched spread, wrote
the gate from it, and ran the gate.

**Verdict: not adopted.** There is no cross-owner leak: a request's answers
are bit-equal under a peer of the same length and spans with other content,
in all six decision compositions, and every composition is bit-reproducible
at a fixed head geometry. Qwen3.8-27B chat passes its gate. But the
decision compositions fail the pre-registered joined-vs-solo bounds in 5 of
6 models. So `prompts_alone` stays set for `qwen35` (the final tree changes
no production code; a comment at the mapping records why), and
`MappingTest.Qwen35PromptsPrefillAlone` pins it.

## The gate (written before any joined native run)

1. The same composition is bit-reproducible (exact).
2. A request's answers do not depend on its peers' content at the same
   lengths and spans (exact).
3. Each request's joined-vs-solo difference is within its bound:
   `max(2 × the reference's own spread, 1e-3)` (`bounds.py`, written to
   `bounds-j1.json` in each P1 experiment directory).
4. The per-case quality bounds still pass: the Clef decision v4/v1 bounds,
   and Qwen3.8-27B's Q-gate (`../m35-qwen38-27b/bounds-short.json`,
   `bounds-depth-v2.json`).
5. Qwen3.8-27B chat C1/C2/C4, medians of five against llama.cpp
   (`bounds-chat.json`): not more than 10% slower (D-085); F1's greedy rule
   (0.5 nats) in every run; per request, the first step's |Δ log p|
   (the prompt's last row) within twice llama.cpp's own batched-vs-solo
   spread over its C2/C4 runs.

**What the references' batched spread turned out to be:**
- **llama.cpp's `/v1/systemone` does not batch decisions.** Its `clef` arch
  prefills a record as one encoder pass. With `-np 4` and the compositions
  posted at once (`tools/reference/clef_gguf_golden.sh … np1 np4`, jobs
  `j1-ref-{flash,clef}-{q4,q8}` with `j1-ref-clef-q8b` the rerun of a load
  timeout), each composition's wall time is the sum of its records'
  solo times (e.g. Flash Q4_K_M {0, 1}: 0.183 s against 0.184 s), and every
  answer equals its `-np 1` answer bit for bit (`golden/batched-j1.json`:
  0 for every request of all four GGUFs).
- So the GGUF spread takes llama.cpp's flash-attention on/off spread per
  request (`clef_gguf_golden.json`), the only geometry its decision arch
  lets vary. I2 used the same basis for the same reason
  (`../m35-i2-hidden-export/bounds-v2.json`).
- **BF16:** upstream over transformers, the golden's batched and
  reversed-batch runs against alone, per request.

The bounds files' SHA-256 (each test prints its hash first):

| File | SHA-256 |
| --- | --- |
| `m35-p1-clef-decision/bounds-j1.json` | `61adf2f153a17ae2c4046ca17d5fed5625a82ac56cf0694bf267b2d14dbb226c` |
| `m35-p1-clef-decision-clef/bounds-j1.json` | `3c38c4a42c09d392dabc9dbf9f10293777a9e2bc19b5c98c34212774d40f38ae` |
| `m35-p1-clef-decision-gguf-q4-k-m/bounds-j1.json` | `1f358209577ad7ed29ca5c150f5c553853f367e46d3999eb6adc6957eaa26388` |
| `m35-p1-clef-decision-gguf-q8-0/bounds-j1.json` | `a0b5704ca79ec1fd732632cdf91cb8c6711ca685d8a47938f5928d6cf4fd8c90` |
| `m35-p1-clef-decision-clef-gguf-q4-k-m/bounds-j1.json` | `db0f67946273d2fb027b24d5ce57c79a8fa732f4fb0523937d7e8cc3df19ed4b` |
| `m35-p1-clef-decision-clef-gguf-q8-0/bounds-j1.json` | `6adc70df6e6175bc7ed163eb99b07d37456b84592b4ca27d4a16d12b1c69b2ca` |
| `bounds-chat.json` | `37db48880ad83a7a40475af44695048a1963800bcfec2c93d80bf9fd3a564e9d` |

## Results (joined tree, runtime `5884d6e2…0e26`, spark)

### Decisions (`DecisionServingGpu`, jobs `j1-dec-flash`, `j1-dec-clef`)

Joined-vs-solo worst per-option |Δp| per request, over the compositions
{0,1}, {1,0}, {1,2,3,4}, {4,3,2,1}, {2,4,1,3}, {0,4}, {0,5} and {5,1,2,3};
**bold** exceeds its bound:

| Model | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Flash BF16 (bound) | 0.00048 (0.001) | 0.00059 (0.0054) | 0.00034 (0.0032) | **0.00209** (0.00139) | 0.00216 (0.0092) | 0.00005 (0.001) |
| Flash Q4_K_M | **0.0061** (0.0020) | **0.0052** (0.0037) | **0.0027** (0.0017) | 0.0455 (0.0592) | **0.0147** (0.0085) | 0.00024 (0.001) |
| Flash Q8_0 | 0.0022 (0.0054) | 0.0026 (0.0033) | 0.00060 (0.001) | **0.0220** (0.0035) | 0.0104 (0.0119) | 0.00005 (0.001) |
| Clef BF16 | 0.00015 (0.0017) | 0.0026 (0.0092) | 0.00082 (0.0015) | 0.0012 (0.0043) | 0.0028 (0.0137) | 0.00010 (0.0011) |
| Clef Q4_K_M | **0.0017** (0.001) | 0.0063 (0.0141) | **0.0072** (0.0049) | 0.0047 (0.0083) | **0.0285** (0.0143) | 0.00039 (0.0015) |
| Clef Q8_0 | 0.00076 (0.001) | **0.0068** (0.0055) | 0.0022 (0.0060) | 0.0067 (0.0157) | 0.0102 (0.0223) | 0.00048 (0.001) |

- **Quality** (solo against the reference truth): every case passes its
  v4 or v1 bound.
- **Content independence: passes everywhere.** In all six models, case 0's
  answers are bit-equal beside case 4 and beside case 4 with 476 token pairs
  swapped before its first span, in either order. The altered peer's own
  answers moved by 0.20 to 0.78.
- **Reproducibility.** The first version of the check re-ran each
  composition after the others, and it failed: cases differed by up to
  6.7e-5. A diagnostic run (`j1-diag-repro`, Flash BF16 and Q4_K_M) printed
  the head geometry of each rerun:
  - every rerun whose head geometry was its first run's was bit-equal;
  - every rerun twice in a row was bit-equal;
  - only reruns under another head geometry differed.

  That is the head's own arithmetic over padded rows
  (`EngineDecision::Decide` reuses the installed geometry when it holds the
  batch), which the token stage does not enter, and the check now compares
  at equal geometry.
- **Speed** (the test's "batching" line, best of three): one batch of
  cases 0–3 against the same records one at a time:

  | Model | Batch of 4 | One at a time |
  | --- | --- | --- |
  | Flash BF16 | 0.396 s | 0.571 s |
  | Flash Q4_K_M | 0.440 s | 0.521 s |
  | Flash Q8_0 | 0.443 s | 0.581 s |
  | Clef BF16 | 1.216 s | 1.789 s |
  | Clef Q4_K_M | 1.210 s | 1.482 s |
  | Clef Q8_0 | 1.215 s | 1.741 s |

**What the joined-vs-solo difference is.** Rows from several owners share
each product of a joined step, so a request's rows are computed by kernels
chosen for the step's total row count and at other row offsets: the
row-count sensitivity VQ measured for GGML's products
(`../m35-vq-verify-equivalence/`). The exact checks rule out cross-owner
state: a request's result is a deterministic function of its composition's
lengths, not of its peers' content. That includes GDN chunk padding taken
from a peer, or any other cross-owner read. HiddenExportGpu
(I2; it builds its runner with no serving policy, so it already joins) holds
the same backbone's batched hidden rows within llama.cpp's flash-attention
spread, with the same content-independence check.

The Clef decision heads amplify that hidden-state noise. P1's
`p1-diag2` saw the same magnitudes (its Q4_K_M worst, 0.0455, is case 3).
No kernel was attributed per request: the exact checks settle the
leak question, and the bound fails either way.

### Qwen3.8-27B chat (`chat.sh`, jobs `j1-chat-ref`, `j1-chat-nat`; `chat-gate.json`)

Twelve slots, 1,024-ID prompts, 128 greedy tokens; aggregate decode, the
median of five runs per cell. The native run joined its prompts (its
`serving final` line: `joined_prefill_steps` 20, rows 61,440).

| Cell | llmpalooza joined (tok/s) | llama.cpp (tok/s) | Native vs reference | Prefill wall native / llama.cpp |
| --- | --- | --- | --- | --- |
| C1 | 11.36 | 11.11 | +2.2% | 1.14 / 1.54 s |
| C2 | 20.67 | 19.15 | +7.9% | 2.24 / 2.66 s |
| C4 | 37.92 | 31.78 | +19.3% | 4.77 / 5.44 s |

- **Greedy rule:** holds in every run.
- **First-step |Δ log p| against the bounds:**

  | Request | Native | Bound |
  | --- | --- | --- |
  | 0 | 0.105 | 0.206 |
  | 1 | 0.072 | 0.310 |
  | 2 | 0.103 | 0.268 |
  | 3 | 0.070 | 0.138 |

- **Result: passes.**
- **Joining did not speed up chat at these lengths.** Native's C4 prefill
  wall is about four times C1's either way, because a 1,024-row prompt
  already fills the GPU. F1's +12.1% / +23.6% (prompts alone, `spark-b`, a
  different day) and this run's +7.9% / +19.3% (joined, `spark`) are within
  run-to-run and host spread of each other. This run had no same-session
  prompts-alone arm.

### Q-gate (job `j1-qgate`, `../m35-qwen38-27b/qgate.sh final` against F1's governing dumps)

The Q-gate is one sequence, so joining cannot enter it. Short passes
(−0.384%, mean |ΔNLL| 0.03217, 0 hard mismatches) and depth passes v2
(+0.052%, 0.04199, 2 hard). Every scored row is identical to F1's closing
dumps; only the header's engine pin differs.

## Files

- [bounds.py](bounds.py): writes `bounds-j1.json` in the six P1
  directories from the references' spreads.
- [chat.sh](chat.sh), [chat_gate.py](chat_gate.py), [bounds-chat.json](bounds-chat.json),
  [chat-gate.json](chat-gate.json): the chat cells, their gate and its
  result. `../m35-qwen38-27b/bench.py` now also records each run's
  first-step log probabilities.
- `tools/reference/clef_gguf_golden.{sh,py}`: the `np1 np4` variants and
  the `batched` step; `golden/batched-j1.json` in each GGUF reference
  directory.

Raw outputs are on `spark` under `~/.local/share/llmp/m35-j1/`, outside Git.
