<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-4: Llama 3.3 70B AWQ/GPTQ/CT approved; one act-order gather for gate and up

Slice F11-4 of M3.5 (2026-11-18). Part A approves the three Llama 3.3 70B 4-bit
artifacts whose gates had all passed ([F11](../m35-f11-llama33-70b/README.md) quality,
[F11-2a](../m35-f11-2a/README.md), [F11-3](../m35-f11-3/README.md) speed). Part B lands
lever F11-3b: one stored input order for an act-order gate and up of equal order. Bounds and
decision tree: [prereg.json](prereg.json), written before B's runs.

## A. Approvals (`src/runtime/approvals.cc`)

| Entry | Artifact (spark-b store) | Tensors | Inventory | Spec |
| --- | --- | ---: | --- | --- |
| `llama-3.3-70b-instruct-awq` | `951cb3a2…` | 1,843 | `db5101c8…` | `97f4793d…` |
| `llama-3.3-70b-instruct-gptq` | `b1e4f095…` | 2,403 | `e4043356…` | `37a8cdf7…` |
| `llama-3.3-70b-instruct-w4a16` (compressed-tensors) | `3b4e4a8a…` | 2,403 | `55bfbb98…` | `37a8cdf7…` |

- **Source receipts.** All files the importer stored (15 for AWQ, 14 for each act-order
  checkpoint), with sizes and SHA-256 equal to each archive's `llmp-archive.json` (checked
  file by file). Pinned revisions: `casperhansen/llama-3.3-70b-instruct-awq@64d25562`,
  `shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d`,
  `RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b`.
- **Envelope.** The gates' envelope: 10,240 context (the depth gate's) and four owners (the C4
  speed cell), not tied. Same rule as Phi-3.5 (F9a).
- **Pins.** The pins are the values ApprovalsModels reported from the stored artifacts. GPTQ and
  compressed-tensors execute the same spec. B's re-import keeps every ID, inventory and spec
  digest.
- **v1-ids.json.** The three IDs are in `v1-ids.json` (`llama33-70b-{awq,gptq,ct}`), as every
  served artifact is, so ApprovalsModels checks them.

## B. Shared act-order input order (lever F11-3b)

At import, act-order weights of one placement group whose input orders are equal entry for
entry, at one format, store the order once. The other weight becomes a tied alias with a
`dedupe-identical` record. `RunVectorGlu` sees one address and gathers x once, and the GLU reads
one input. In both act-order checkpoints, gate and up share their order in all 80 layers, and so
do k and v (160 records; 2,403 tensors over 2,243 resources). For k and v the gain is storage
only: they run as separate products. The artifact ID does not change, because identity excludes
the layout, so the re-import replaced both artifacts in place.

- **Fixed on the way.** The selected product's binding refused two operands that read one
  stored range ("selected product operand ranges overlap"), so every prefill on the first
  re-import failed. `Disjoint` now accepts an exact shared range between inputs; a partial
  overlap, or any overlap with the output, stays refused. Test:
  `DecodeGpuTest.SelectedGluBindsOneSharedInputOrder`, bit-equal to the two-copy run.

**Product level** (`llmp_decode_templates --case actorder`, spark-b `--gpu`, job `f11-4-bench`,
gate_up K8192 N28672, µs, median (low to high) of 7 batches):

| Rows | split (no order) | two orders | shared order | two / shared |
| ---: | --- | --- | --- | ---: |
| 4 | 2,298.0 (2,293.4-2,299.6) | 2,533.2 (2,529.7-2,534.2) | **2,293.3** (2,288.1-2,302.3) | **1.105**, disjoint |
| 1 | 1,065.1 (1,064.8-1,072.1) | 1,057.1 (1,056.7-1,067.1) | 1,062.2 (1,054.2-1,073.1) | 1.00, within range |

With a shared order, the act-order GLU costs what the unpermuted one does. (This harness's GLU is
not the tile form F11-3's table timed, so its absolute times differ; both arms run the same form.)

**End to end** (spark-b `--gpu`, job `f11-4-e2e2`, `m35-f11-3/run.sh` cells). New is this tree
on the lever's import (`--variant f11-3b`); main is refbuild af693772 on the old artifact. 3 runs
an arm, order new, main, main, new, new, main, page cache dropped before every start. Decode
tok/s, median (low to high):

| Format | Cell | new | main | new / main |
| --- | --- | ---: | ---: | ---: |
| GPTQ | C1 | 5.539 (5.537-5.542) | 5.529 (5.512-5.532) | 1.002 |
| GPTQ | C2 | 11.055 (11.042-11.071) | 11.030 (11.018-11.033) | 1.002 |
| GPTQ | C4 | **21.279** (21.234-21.286) | 20.868 (20.861-20.870) | **1.020** |
| GPTQ | 8K decode | 5.227 (5.225-5.239) | 5.215 (5.215-5.267) | 1.002 |
| GPTQ | 8K prefill | 402.6 (400.6-406.3) | 399.0 (397.7-399.5) | 1.009 |
| CT | C1 | 5.537 (5.532-5.538) | 5.513 (5.509-5.515) | 1.004 |
| CT | C2 | 11.041 (11.039-11.052) | 10.974 (10.973-11.002) | 1.006 |
| CT | C4 | **21.233** (21.224-21.249) | 20.823 (20.799-20.830) | **1.020** |
| CT | 8K decode | 5.233 (5.225-5.244) | 5.213 (5.210-5.215) | 1.004 |
| CT | 8K prefill | 405.7 (401.7-407.2) | 401.1 (398.3-403.0) | 1.012 |

- **Regressions.** None. No new median is below main's minimum, and every greedy check passed.
- **Verdict.** The paper-cut rule passes (decision-tree branch A). The part is 1.105x at the C4
  row count with disjoint ranges, and no end-to-end cell regresses. C4 gains 2.0% with disjoint
  ranges in both formats.
- **Against vLLM.** C4 is now 0.943 (GPTQ) and 0.941 (CT) of F11-3's same-host vLLM medians
  (22.574), up from 0.921 and 0.923.
