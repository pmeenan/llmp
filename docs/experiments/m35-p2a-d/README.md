<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen3.8-27B MTP drafter follow-up: Q8_0/BF16 depth & C2/C4 and 230K plain control (M3.5 slice P2a-d, 2026-11-22)

Completes the remaining checks from [M3.5 slice P2a](../m35-qwen38-27b-mtp/README.md) on `spark-b` (GB10):

1. **Q8_0 and BF16 MTP depth (8K) draft-logit gates:** both **PASS** against bounds derived from llama.cpp v0.6.0's own geometry variance (`bounds-depth-q8_0.json` and `bounds-depth-bf16.json`).
2. **Q8_0 and BF16 MTP greedy equality (C1/C2/C4, 12 prompts × 3 cells = 36 requests):** both **PASS** (Q8_0: 19 equal, 17 near ties, max plain margin 0.105 nats, 0 failures; BF16: 21 equal, 15 near ties, max plain margin 0.105 nats, 0 failures).
3. **Q8_0 and BF16 MTP C1/C2/C4 decode & acceptance:** Q8_0 is `1.85× / 1.50× / 1.08×` plain (`20.54 / 30.90 / 40.79` tok/s, `-4.2% / +7.1% / -18.7%` vs llama.cpp); BF16 is `1.64× / 1.36× / 0.975×` plain (`18.23 / 27.95 / 36.76` tok/s, `+0.0% / +14.6% / -17.2%` vs llama.cpp). Both remain unapproved siblings (`Q4_0` remains the published default pair).
4. **230K plain control vs Q4_0 MTP (262,144 context, 1 slot, 16 tokens):** **PASS** — exact greedy equality (1/1 equal, 0 near ties, 0 failures); plain `332.6 s`, Q4_0 MTP `343.9 s` (4 verifies, 11/12 drafts accepted: `1.00 / 1.00 / 0.75`).

## Inputs, binaries, and hashes

| Item | Identity / SHA-256 |
| --- | --- |
| Tree & runtime | `llmp-runtime` `b0c6457ff293b02a1ded98a7b91777e667593daf54b4b571d0246e51b136353f` (`spark-native`, job `p2ad-build`) |
| Teacher-forced harness | `llmp_mtp_teacher_forced` `8534c08461538dbb42e4350653d09a830158412cfdea7871a43b8b67cfd84cd6` (`benchmarks/mtp_teacher_forced.cc` `2bdf0d54…`) |
| Reference dumper & server | `llama.cpp v0.6.0` (`llmp-llamacpp-reference:20261103`, `sha256:026eefe0…f0044b`); `mtp_logits` `8c9cb04b761615a7930e10c4c9131781b959044c67473142f7ee01ee63c6c8d6` |
| Target artifact | `Qwen3.8-27B-Q4_K_M` SelfArt v1 `8578e3358f71ab77b6e885242970cfc8e822cf7a1910e0959e02948adefb4a3b` |
| Q4_0 MTP drafter | SelfArt v1 `87f5882099d0c2a98cdc1d054002b9c6afab02d379bce11dede17df70c6d2970` |
| Q8_0 MTP drafter | Imported (`p2ad-import2`) `f8fa398db400c18d9bb14a5e005840f5412f60d8331817639f0280aa88f42d8e` |
| BF16 MTP drafter | Imported (`p2ad-import2`) `d6f038201e5abd6b6dfdb4236ce5868632bbcdf4753b064601c8d5e84c802069` |
| Depth prompt (9,216 IDs) | `prompts-depth.json` `e1fe8803736bba68a278c8dd24d50860ccc07454204000b2e6ebd0eda393d2eb` |
| Spec prompts (12 prompts) | `spec-prompts.json` `14f1db64b2ea1ce2a86a2ab52eab584f64f6911356d72cd9d136a76757a3b0d2` |
| Long prompt (230,000 IDs) | `long-prompts.json` `980790854e1d27bfb2d54049c2f851df0af069d7a2184ad81a418bd594379b9e` |
| Depth bounds (Q8_0 / BF16) | [`bounds-depth-q8_0.json`](../m35-qwen38-27b-mtp/bounds-depth-q8_0.json) (`7a16c5a0…`), [`bounds-depth-bf16.json`](../m35-qwen38-27b-mtp/bounds-depth-bf16.json) (`ff63a634…`) |

## 1. Depth (8K) draft-logit gate for Q8_0 and BF16

Reference self-variance across geometries (`512 FA-on` governing vs `64 FA-on`, `2,048 FA-on`, `512 FA-off`; jobs `p2ad-ref-prep`, `p2ad-ref-bf16`, 9,214 targets, positions `2..9215`):

| Drafter | Geometry | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| | Near ties | Hard | Top-20 overlap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 64-row batches | −0.2133% | 0.05162 | 1.527 | 252 | 3 | 0.9675 |
| Q8_0 | 2,048-row batches | −0.0661% | 0.05011 | 1.457 | 270 | 5 | 0.9678 |
| Q8_0 | flash attention off | −0.0395% | 0.04972 | 0.949 | 257 | 3 | 0.9679 |
| BF16 | 64-row batches | −0.2021% | 0.04610 | 1.443 | 242 | 3 | 0.9705 |
| BF16 | 2,048-row batches | −0.0826% | 0.04473 | 1.397 | 250 | 2 | 0.9710 |
| BF16 | flash attention off | +0.0156% | 0.04463 | 0.935 | 244 | 3 | 0.9708 |

Native `llmp_mtp_teacher_forced` (`chunk=128`, `context=10240`, job `p2ad-func`, `--gpu-functional --mem 40G`) against the governing reference dump (`reference-depth.jsonl`: Q8_0 `d94304c1…`, BF16 `88bc9473…`):

| Drafter | Targets | Native PPL | Reference PPL | PPL change (bound) | Mean \|ΔNLL\| (bound) | Max \|ΔNLL\| (pos) | Top-1 | Near ties | Hard (bound) | Top-20 | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q8_0 | 9,214 | 13.1985 | 13.1969 | +0.0116% (≤ 2.0%) | 0.04536 (≤ 0.0646) | 1.032 (1,777) | 97.51% | 225 | 4 (≤ 15) | 0.9699 | **PASS** |
| BF16 | 9,214 | 13.1820 | 13.1802 | +0.0139% (≤ 2.0%) | 0.03985 (≤ 0.0577) | 1.108 (1,777) | 97.68% | 210 | 4 (≤ 9) | 0.9730 | **PASS** |

## 2. Greedy equality, acceptance, and C1/C2/C4 decode (Q8_0 and BF16)

Job `p2ad-timing-c124-2` (`--gpu`, `spec.py serve` with `slots=4, context=16384, gen=128, cells=1,2,4` and `mtp.sh llama`):

### Greedy equality (against `llmp-runtime` plain C1, 0.5-nat near-tie rule)

| Comparison | Requests | Equal | Near ties (max plain margin) | Failures | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Q8_0 MTP (C1/C2/C4) vs plain C1 | 36 | 19 | 17 (0.105 nats) | 0 | **PASS** |
| BF16 MTP (C1/C2/C4) vs plain C1 | 36 | 21 | 15 (0.105 nats) | 0 | **PASS** |

### Decode throughput (aggregate tok/s) and acceptance per depth

| Drafter | Cell | llmp plain | llmp spec | Gain vs plain | llama.cpp spec | llmp vs llama.cpp | llmp verifies (2 / 3 drafts) | llmp depth 1 / 2 / 3 (full) | llama.cpp depth 1 / 2 / 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Q8_0 | C1 | 11.11 | 20.54 | 1.85× | 21.45 | −4.2% | 584 (372 / 212) | 0.798 / 0.575 / 0.481 (0.816 / 0.656 / 0.481) | 0.760 / 0.557 / 0.388 |
| Q8_0 | C2 | 20.59 | 30.90 | 1.50× | 28.85 | +7.1% | 600 (402 / 198) | 0.783 / 0.543 / 0.460 (0.818 / 0.631 / 0.460) | 0.763 / 0.550 / 0.369 |
| Q8_0 | C4 | 37.68 | 40.79 | 1.08× | 50.15 | −18.7% | 593 (391 / 202) | 0.771 / 0.556 / 0.455 (0.817 / 0.619 / 0.455) | 0.783 / 0.549 / 0.371 |
| BF16 | C1 | 11.11 | 18.23 | 1.64× | 18.22 | +0.0% | 585 (372 / 213) | 0.797 / 0.573 / 0.479 (0.812 / 0.648 / 0.479) | 0.759 / 0.554 / 0.388 |
| BF16 | C2 | 20.59 | 27.95 | 1.36× | 24.39 | +14.6% | 599 (401 / 198) | 0.785 / 0.546 / 0.460 (0.818 / 0.631 / 0.460) | 0.754 / 0.528 / 0.362 |
| BF16 | C4 | 37.68 | 36.76 | 0.975× | 44.41 | −17.2% | 589 (390 / 199) | 0.779 / 0.555 / 0.442 (0.819 / 0.608 / 0.442) | 0.749 / 0.539 / 0.384 |

At C1 and C2, both Q8_0 and BF16 are competitive with or faster than `llama.cpp`; at C4, both fall behind `llama.cpp` (−18.7% and −17.2%), and BF16 drops slightly below plain C4 (`0.975×`). This matches the `SpeedPolicy-1` open policy item in [m35-schedule.md](../../m35-schedule.md); `Q4_0` remains the approved default drafter.

## 3. Plain control at 230K

Job `p2ad-timing-230k` (`--gpu`, `slots=1, context=262144, gen=16, --single`, 230,000-ID prompt `long-prompts.json`):

| Arm | Wall (s) | Tokens | Acceptance | Greedy equality vs plain |
| --- | ---: | ---: | --- | --- |
| `llmp-runtime` plain 230K | 332.6 | 15 | — | — |
| `llmp-runtime` Q4_0 MTP 230K | 343.9 | 15 | 4 verifies (all 3-draft), 11/12 accepted (`1.00 / 1.00 / 0.75`) | **PASS** (1/1 exact equal, 0 near ties, 0 failures) |

## Spark-b jobs

- `p2ad-build` (`--shared`): `llmp`, `llmp-runtime`, `llmp_mtp_teacher_forced`, `mtp_logits`, `collect_reference`
- `p2ad-import2` (`--shared`): imported Q8_0 (`f8fa398d…`) and BF16 (`d6f03820…`) MTP drafters
- `p2ad-ref-prep` (`--gpu-functional`), `p2ad-ref-bf16` (`--gpu-functional`): corpus IDs, prompts, reference depth variance dumps
- `p2ad-func` (`--gpu-functional`): Q8_0 and BF16 native depth draft-logit gates
- `p2ad-timing-c124-2` (`--gpu`): plain, Q8_0 MTP, BF16 MTP (`llmp-runtime` & `llama-server`) C1/C2/C4 + greedy equality
- `p2ad-timing-230k` (`--gpu`): 230K plain control vs Q4_0 MTP + greedy equality
