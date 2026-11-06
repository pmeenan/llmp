<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wide MMQ steps: stream-k tiles in column groups (M3.5 slice K1, 2026-11-05)

Slice J1b found that GGML's quantized tile product (`mul_mat_q`, MMQ) gets
slower per row as a prefill step gets wider. On Qwen3.8-27B Q4_K_M a 4,096-row
chunk ran about 10% slower per row than a 1,024-row chunk, and an
8,192-row joined step ran at 0.71 times the alone rate. J1c capped joined
steps at 2,048 rows to avoid this. The owner asked for the root cause to be
fixed in the kernel, so that every model with wide steps gains.

**Verdict:** the cause is the order in which stream-k MMQ visits its output
tiles. Patch `third_party/patches/ggml/0014-llmp-mmq-column-groups.patch`
changes that order for wide dense products, in column groups derived from
the device (a third of its SM count, once the activation sweep exceeds half
its L2). It meets its registered microbenchmark bar
([prereg-k1c.json](prereg-k1c.json)): no slower than upstream's order at any
width from 1,024 to 8,192 rows, 2,048 included, with the wide wins kept.
Qwen3.8-27B and Muse prefill at 4,096-row chunks runs 8.7% and 9.8% faster.
Speed gate: DeepSeek and Llama 3.2 1B pass tier 1. Qwen3.8 Flash Next GGUF
is **NOT PASSED** after the full six blocks, on C4 decode alone (+0.77%,
upper +1.59%). In that window both arms launch the same kernels, and a
same-binary A/A measured +0.86% there (section 6). Accepted as an exception
by the orchestrator (2026-11-06): the window runs MMVQ in both arms, which
K1 does not touch, and the miss lies within the A/A spread.

## 1. Root cause

GGML's stream-k kernel numbers its output tiles with the dst column tile
`jt` fastest under each src0 row tile `it` (`mmq.cuh`, the decode of
`kbc`, twice in `mul_mat_q` and once in `mul_mat_q_stream_k_fixup`). Every
config of these types on Volta and later is stream-k. A wave of 48 blocks
on the GB10 (48 SMs, 24 MiB L2) therefore reads one src0 tile and up to 48
different src1 (Q8_1 activation) tiles. One row tile's sweep reads all of
src1: `ne11 × ne10 × 1.125` bytes, 22.5 MiB at 4,096 rows × 5,120. Once
that sweep exceeds about half of the L2, which also holds src0 tiles and
dst, src1 tiles start to be read from DRAM again for every row tile
(at K = 5,120 the per-row cost rises between 3,072 and 4,096 rows).

- **The activation quantize is not the cause.** Its cost per row falls
  with width (`quant` in the microbenchmark).
- **Upstream shows the same slope.** The pinned release's own
  llama-bench (job `k1-up1`, image `c604ea4f…`, GGML `d8123504`) on
  Qwen3.8-27B Q4_K_M, `-p 8192 -b 8192`, ubatch 512 / 1,024 / 2,048 / 4,096
  / 8,192: 820 / 883 / 864 / 792 / 662 tok/s.

## 2. The fix

Patch 0014 decodes the same linear tile index in groups of column tiles:
`it` fastest across a group's rows, `jt` fastest within a group. A wave then
covers a patch of both operands. A dense product groups once one row tile's
sweep of the activations exceeds half the device's L2, in groups of a third
of the device's SM count in column tiles (16 on a GB10); section 3 derives
both from measurement ([prereg-k1c.json](prereg-k1c.json)).

- **A bijection on the tile space** (`mmq_llmp_tile_coords`), with a
  partial last group. The fixup kernel uses the same decode.
- **Each tile's arithmetic is unchanged.** Only which CUDA block computes a
  tile changes, and therefore where stream-k splits a tile between blocks.
- **Dense products only** (`mmq_llmp_column_group`: no `ids`, one channel
  and sample). Expert and batched products keep upstream's order. Their
  src0 tile changes with the channel, and they were not measured.
- **At most a group of column tiles (16 on a GB10), the order is
  upstream's exactly.** The decode reduces to upstream's when the group
  spans every column. GGML picks the
  smallest J that reaches the fewest column tiles the shared memory allows
  (`mul_mat_q_switch_J`): ⌈rows / 128⌉ tiles wherever J = 128 fits, so
  this covers steps up to 2,048 rows on a GB10.
  Measured directly on K1's first binary (job `k1-qg512`, `722f9208`; at 512 rows both rules keep upstream's order): Qwen3.8-27B's
  F1 short and depth dumps at chunk 512 are bit-identical with the default
  and with `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0` (`3e2ab4af…` and `508d2fe6…`
  in both arms).
- **The A/B switch.** `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP` (read once, before
  the first launch, in `LaunchContext`'s constructor;
  `ApplyMmqDiagnosticEnvironment` in `src/kernels/ggml/mul_mat_q.cu`): 0 is
  upstream's order, N sets the group. It is a diagnostic, not
  configuration.
- **Tests** (`tests/unit/ggml_ext_ops_test.cc`):
  - `GgmlExtOpsTest.WideTileProductsInColumnGroupsMatchTheReference` runs
    Q4_K, Q6_K and Q8_0 against the FP64 product of GGML's own dequantized
    weights, in upstream's order, groups of 8 and 3, one group of every
    tile, and the launcher's choice, alone and as a dense pair. Its three
    cases cover split tiles with the fixup, the fallback configuration, and
    a partial column tile and group. Where stream-k splits tiles, the
    grouped and upstream orders must differ in bits (the switch takes
    effect), and a group of every tile must be upstream's order bit for bit.
  - `GgmlExtOpsTest.TheLauncherGroupsWideDenseProductsByTheDevicesL2`
    checks the launcher's own choice on a 33-tile product. It must equal
    the rule applied to the device's own `QueryDeviceFacts` (L2 and SM
    count), so lost L2 plumbing fails the test. It must also give the bits
    of that group forced, and differ from upstream's order.
  - `GgmlMmqColumnGroup.TheRuleGroupsPastHalfTheL2InAThirdOfTheSms` tests
    the rule as a pure function (`MmqColumnGroupRule`):
    - the GB10 edge at K = 5,120: 17 tiles keep upstream's order, 18 take
      groups of 16;
    - the FP4 edge at 34 / 35 tiles;
    - no L2, products that are not dense, a third of the SMs under 2 tiles,
      and a group spanning the columns all keep upstream's order;
    - an 80-SM, 6 MiB device takes groups of 26;
    - the override replaces the rule.
  - `GgmlMmqDiagnostic.ColumnGroupValuesParseStrictly` and
    `ServiceDiagnostics.MmqColumnGroupArmIsRefusedWhenMalformed` (review
    S1): a malformed `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP` is refused (the
    runtime) or aborts (the kernel module's own read), so an A/B arm cannot
    silently run the default order.

## 3. Microbenchmark

`benchmarks/mmq_width_bench.cc` times one dense MulMatQ at fixed weights
across the step's rows M, with L2 flushed before each sample. The arms
are interleaved sample by sample, and each cell reports the median of the
per-sample paired ratio to the `upstream` arm (the override at upstream's
order), with its p10 and p90. `whole` is the launcher's own choice; `gN`
forces groups of N tiles; `quant` is the activation quantize alone.

### The adopted rule on the final binary

Job `k1d-micro` (`spark-b`, bench `8ddbe03a…`, runtime `ae98d3d5…`,
[prereg-k1c.json](prereg-k1c.json) `d4adf0dd…` printed first): two passes
in two processes, 31 samples per arm each
([adopt-k1c-summary.json](adopt-k1c-summary.json)). Each cell is `whole`
÷ `upstream`, the geometric mean of the two passes' medians. "=" marks a
cell where the rule keeps upstream's order (at most 16 column tiles), so
it is an A/A:

| Shape (K × N) | 1,024 | 1,536 | 2,048 | 3,072 | 4,096 | 8,192 |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K ffn_down 17,408 × 5,120 | 1.001= | 1.001= | 1.022= | 0.927 | 0.887 | 0.738 |
| Q4_K ffn_up 5,120 × 17,408 | 1.000= | 0.997= | 1.004= | 0.984 | 0.884 | 0.678 |
| Q6_K attn_out 6,144 × 5,120 | 1.001= | 1.000= | 1.001= | 0.983 | 0.936 | 0.806 |
| Q6_K ffn_down 17,408 × 5,120 | 1.005= | 0.993= | 0.999= | 1.003 | 0.944 | 0.855 |
| Q6_K ffn_up 5,120 × 17,408 | 1.006= | 1.002= | 1.001= | 0.974 | 0.951 | 0.780 |
| Q8_0 ffn_up 5,120 × 17,408 | 1.000= | 0.999= | 0.999= | 0.959 | 0.850 | 0.606 |
| Q8_0 gate 5,120 × 6,144 | 1.000= | 1.002= | 0.999= | 0.969 | 0.858 | 0.626 |
| Q8_0 q 5,120 × 12,288 | 1.003= | 1.001= | 0.998= | 0.962 | 0.846 | 0.619 |
| Q8_0 qkv 5,120 × 10,240 | 1.002= | 1.002= | 1.001= | 0.965 | 0.855 | 0.627 |
| Q8_0 ssm_out 6,144 × 5,120 | 1.000= | 1.006= | 0.999= | 0.941 | 0.847 | 0.645 |

- **The registered bar holds.** The worst cell is 1.022, an A/A cell (Q4_K
  ffn_down at 2,048 rows, upstream's order in both arms), within the band
  of 1.042. Every grouped cell is at most 1.003.
- **The wide wins are kept.** The ten-shape geometric mean is 0.885 at
  4,096 rows and 0.693 at 8,192. Forced groups of 8, K1's first rule, give
  0.874 and 0.682 in the same run, so the adopted rule is within 1.3% and
  1.6% of it (the bar: 2%). Groups of 12 / 16 / 17: 0.872 / 0.886 / 0.858
  at 4,096 and 0.687 / 0.695 / 0.669 at 8,192.
- **At 2,048 rows nothing changes.** Every shape is upstream's order there.
  The fixed 8 lost on Q6_K ffn_down at this width (below), and no group
  wins there.
- **Noise.** Single samples vary much more than cell medians: p10–p90 of
  the paired ratio is often ±10%. The registered band (4.2%) comes from the
  derivation run's 60 A/A pairs.

### Why the group is a third of the SM count (K1c's derivation)

K1 first used a fixed group of 8 tiles. Job `k1-micro2` showed the
problem the review raised (S3), and job `k1c-micro1` (`spark-b`, bench
`6d83b502…`, [derive-k1c-summary.json](derive-k1c-summary.json)) swept the
group: ten shapes × the six widths × groups 1, 2, 3, 4, 5, 7, 8, 10, 12,
14, 17, 21, 25, 28 and 34, with 31 samples each.

- **Groups of 8 lose on Q6_K ffn_down.** At 1,536–4,096 rows, Q6_K ffn_down
  (K = 17,408) is 1.058 / 1.056 / 1.039 / 1.024 times upstream's order with
  8-tile groups. Q6_K attn_out reaches 1.116 at 1,536 rows. No group helps
  Q6_K ffn_down at 2,048 rows: the best, 12, is 1.032.
- **A group sized from the L2 fails.** K1c's first candidate took as many
  tiles as fit a share of L2: 50% of 24 MiB is 5 tiles at K = 17,408 and
  17 at K = 5,120. Small groups are what Q6_K ffn_down cannot afford. It
  lost at every width to 4,096 rows (1.065–1.104). A sweep threshold cannot
  separate the cases either. Q6_K ffn_down at 2,048 rows (sweep 1.59 L2)
  must keep upstream's order, while every K = 5,120 shape at 4,096 rows
  (sweep 0.94 L2) gains 8–26%. No pair of sweep share (50–250%) and group
  share (25–125% of L2) kept every cell within the noise band and also kept
  more than a 5% gain at 4,096–8,192 rows. The best such pair (sweep
  > 200%, group 125%) gave up nearly all of it (geometric mean 0.951).
- **A group counted in tiles is flat across shapes.** Groups of 12–17
  tiles are within noise of the best group in every shape past 2,048 rows,
  Q6_K ffn_down included (3,072 rows: 12 0.997, 14 1.006, 17 1.009). At
  K = 5,120, groups of 21 and more give back part of the win at 8,192 rows
  (Q8_0 ffn_up: 17 0.570, 34 0.709).
- **Why SMs, not L2 bytes.** The stream-k grid is one CUDA block per SM,
  and SMs consecutive tile indices in group order are a patch of g column
  tiles by SMs/g row tiles. With g = SMs/3 that patch has the same shape on
  every device and for every K (three row tiles of 16 on a GB10). A group
  sized from L2 bytes instead shrinks as K grows, which is exactly where
  it must not. On the GB10's 48 SMs, the range that
  measured flat, 12–17, is SMs/4 to SMs/3, and 16 = SMs/3 lies inside it.
  The rule keeps upstream's order up to a group of tiles, so at most
  2,048 rows on a GB10. On an RTX 3080 Ti (sm_86, 80 SMs, 6 MiB L2) it
  would group 26 tiles: upstream's order up to 3,328 rows, groups past
  that. The 50% sweep test (3 MiB there) is nearly always met at those
  widths. This scaling is a hypothesis: the rule was measured only on a
  GB10.
- **The sweep threshold.** Every product past 2,048 rows in the sweep had
  a sweep of at least 0.70 L2, and all of them gained from groups. The data
  therefore bound the 50% threshold from above only. The threshold keeps
  upstream's order on a device whose L2 holds the sweep twice over.

### K1's first measurements (groups of 8, for the record)

Job `k1-micro2` (bench `b78390e7…`, median of nine): upstream's order cost
1.04–1.18 times the 1,024-row rate at 4,096 rows and 1.12–1.65 times at
8,192, while 8-tile groups held 0.90–1.03 of it. Splitting into 1,024-row
launches recovered about the same, slightly less. The first group sweep
(`k1-micro1`, [micro1-summary.json](micro1-summary.json)) tried 2, 4, 8 and
16 with two samples, too few to see the Q6_K ffn_down loss.

## 4. Whole models

`arms.py` serves one binary once per arm and chunk, with the arms in turn.
Each arm runs one warm wave, then five timed waves of distinct prompts
(literal completions, `max_tokens` 1). Each comparison ran two job steps
whose first arm alternated; the value is the median of ten waves, and
`summarize.py` pools them.

**One 8,192-ID prompt by prefill chunk, the final binary** (job
`k1d-models`, runtime `ae98d3d5…`, prereg-k1c printed first), time to
first token, upstream / grouped, then grouped ÷ upstream:

| Model | 2,048 | 4,096 |
| --- | --- | --- |
| Qwen3.8-27B Q4_K_M | 8.272 / 8.253 s (0.998) | 8.930 / 8.218 s (**0.920**; 917 → 997 tok/s, +8.7%) |
| Muse Glimmer 30B Q4_K_M | 8.029 / 8.020 s (0.999) | 8.862 / 8.072 s (**0.911**; 924 → 1,015 tok/s, +9.8%) |

- With grouped tiles, a 4,096-row chunk runs at the 2,048-row chunk's rate
  on both dense models. With upstream's order it was 8–9% slower.
- At 2,048 rows the rule keeps upstream's order on a GB10, so that column
  is an A/A (0.998, 0.999).

K1's first rule (groups of 8; binaries `08a2034f` and `9b6bfd89`, jobs
`k1-q27-*`, `k1-muse-*`, `k1-gptoss-*`) measured 1,024 / 2,048 / 4,096-row
ratios of 1.001 / 0.990 / 0.907 on Qwen3.8-27B and 0.997 / 0.998 / 0.911 on
Muse. gpt-oss-120b MXFP4 was neutral (1.002 / 0.996 / 0.996): its dense
products are small, and its experts keep upstream's order.

**Joined 8,192-row steps on Qwen3.8-27B** (chunk 4,096, unbounded joined
rows; the cap study's unbounded cells below, final binary): 2 × 4,096 IDs
11.006 / 8.257 s (0.750), 8 × 1,024 IDs 11.262 / 8.487 s (0.754).
K1's first rule measured 0.729–0.744 on the pre-merge tree (`k1-join-*`).

### The joined-step cap with K1 (J1c's 2,048 rows)

J1c caps a joined prompt step at 2,048 rows (`kQwen35Policies`,
`src/spec/mappings/qwen35.cc`) because of this slowdown. The cap study
re-measured it with K1 on, under [prereg-k1.json](prereg-k1.json)'s
unchanged cells and rule (`job.sh cap`, step 7 of `k1d-models`, the final
binary `ae98d3d5…`, both preregistrations' SHA-256 printed first).
Settings: Qwen3.8-27B Q4_K_M, chunk 4,096, 8 slots. Each arm ran one warm
wave and five timed waves. The cap is the internal
`LLMP_DIAGNOSTIC_JOINED_PROMPT_ROWS`, 0 meaning unbounded. Each cell is the
median wave wall (time to the last first token), grouped / upstream:

| Composition | 2 × 4,096 IDs | 8 × 1,024 IDs |
| --- | --- | --- |
| alone | 8.214 / 8.966 s | 7.956 / 7.916 s |
| joined, cap 2,048 (J1c) | 8.232 / 8.972 s | 8.163 / 8.160 s |
| joined, cap 4,096 | 8.224 / 9.014 s | 8.260 / 9.006 s |
| joined, unbounded | 8.257 / 11.006 s | 8.487 / 11.262 s |

- **Steps.** Every 4,096-row chunk already fills a 4,096-row cap, so
  2 × 4,096 joins only when unbounded (6 joined steps of 8,192 rows).
  8 × 1,024 runs as 2,048-row steps at cap 2,048 (upstream's order under
  the rule, hence 8.163 / 8.160), as 4,096-row steps at cap 4,096, and as
  8,192-row steps unbounded (the `serving final` counts).
- **K1 removes most of the width penalty.** Unbounded joined steps went
  from 1.38 times the 2,048 cap's time with upstream's order (11.262
  against 8.160 s) to 1.040 times with grouped tiles.
- **The cap stays 2,048.** Against cap 2,048 with K1, cap 4,096 is 0.999 and
  1.012 on the two waves, and unbounded is 1.003 and 1.040. Neither reaches
  the registered 0.97 on either wave, so the rule keeps 2,048, as it did
  on K1's first binary (`722f9208`: 0.998 / 1.010 and 1.002 / 1.036).
  `kQwen35Policies` and `spec_test` are unchanged; only the rule's comment
  now gives K1's reason. Because the cap did not change, the J1c quality
  runs were not repeated.
- **Why it stays.** With K1, wider joined steps are about as fast as 2,048
  rows, not faster. Alone, 8 × 1,024 is still 2.6% quicker than joined at
  2,048, as J1b measured (1.03).

## 5. Quality

The Q-gates of slices F1 (Qwen3.8-27B), F3 (Muse) and F4 (gpt-oss) were
rerun with K1's first rule (groups of 8), against their retained llama.cpp
reference dumps and unchanged bound files (`job.sh qgate`, which prints the
bounds' and the runtime's SHA-256 first). Each row gives targets, PPL Δ%,
mean |ΔNLL|, hard and near-tie mismatches:

| Model | Phase | Chunk 512 | Chunk 4,096 | Job, runtime |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B | short | pass: 1,023, −0.384, 0.0322, 0, 20 | pass: 1,023, −0.285, 0.0339, 0, 14 | `k1-qg-qwen27`, `08a2034f` |
| Qwen3.8-27B | depth (v2 bounds) | pass: 9,215, +0.052, 0.0420, 2, 201 | pass: 9,215, −0.021, 0.0409, 1, 215 | `k1-qg-qwen27`, `08a2034f` |
| Muse Glimmer 30B | short | pass: 1,023, +0.193, 0.0528, 0, 28 | pass: 1,023, +0.182, 0.0527, 1, 26 | `k1-qg-muse`, `722f9208` (first rule) |
| Muse Glimmer 30B | depth | pass: 9,215, −0.034, 0.0563, 0, 242 | pass: 9,215, −0.063, 0.0570, 2, 259 | `k1-qg-muse`, `722f9208` (first rule) |
| gpt-oss-120b | short | pass: 1,023, +8.75, 0.328, 81, 77 | pass: 1,023, +1.81, 0.255, 57, 74 | `k1-qg-gptoss`, `08a2034f` |
| gpt-oss-120b | depth | pass: 9,215, +24.8, 0.507, 1,590, 625 | **FAIL**: 9,215, +58.8, 0.652, 2,128, 578 | `k1-qg-gptoss`, `08a2034f` |

**On the final binary** (`k1d-models` steps 8–9, runtime `ae98d3d5…`,
the bounds' SHA-256 printed first, chunk 4,096 only; `K1_QG_ONLY=1`):

| Model | Phase | Chunk 4,096 |
| --- | --- | --- |
| Qwen3.8-27B | short | pass: 1,023, −0.285, 0.0339, 0, 14 |
| Qwen3.8-27B | depth (v2 bounds) | pass: 9,215, −0.129, 0.0412, 1, 207 |
| Muse Glimmer 30B | short | pass: 1,023, +0.182, 0.0527, 1, 26 |
| Muse Glimmer 30B | depth | pass: 9,215, −0.063, 0.0570, 2, 259 |

- Chunk 2,048 was not re-gated: the rule keeps upstream's order there on
  a GB10, which the chunk-512 and earlier gates cover.
- **Clef and Clef-Flash decisions:** all seven `DecisionServingGpu` tests
  pass against their references and unchanged bounds on the final tree
  (job `k1d-dec` on `spark`, runtime `b8e13076…`, the same sources as
  spark-b's `ae98d3d5…` built at another path, prereg-k1c printed first).
  Their joined steps of about 1,093 rows are 9 column tiles, which the
  derived rule keeps in upstream's order on a GB10; K1's first rule
  grouped them (`k1-dec`, `839303c4`, also 7/7).
- **gpt-oss's chunk-4,096 depth failure predates K1.** With
  `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0` (`k1-qg-gptoss-ab`, `9b6bfd89`) the
  depth dump is bit-identical to the grouped one (`4fe15fd5…` both) and
  fails the same way. Slice G1 owns it; K1 did not investigate it.
- **Chunk 512 is untouched by K1.** The bit-identity check above
  (`k1-qg512`) shows it. These dumps differ from F1's own of 2026-11-03
  (`98c8204d…`, `18684d6f…`), so that difference comes from other changes
  since F1, not from K1. They pass the same bounds with the same short and
  depth figures as the `k1-qg-qwen27` row above.

## 6. Speed gate

The rule is `docs/experiments/m36-final`'s tiered gate, unchanged
([prereg-k1c.json](prereg-k1c.json), as in prereg-k1.json). Both arms are
one binary, with the old arm at `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0`. Tier 1
is two ABBA blocks, and a family passes when every gated metric's two-block
mean slowdown is at most +0.5%. Otherwise the family runs `speed_gate.py`'s
full gate in the same directory (the 1% bound, a look after each block from
min to max blocks). Every block below is fresh, on the final binary
`ae98d3d5…`, from jobs that print prereg-k1c's and the runtime's SHA-256
first (`k1d-gate`, then one job a tier-2 block). Means are slowdowns,
positive when K1 is slower.

| Family | State | Gated metrics (two-block means unless noted) |
| --- | --- | --- |
| DeepSeek V4 Flash | **tier 1 PASS** | every mean ≤ 0: C1/C2/C4 prefill −0.41 / −0.77 / −0.94%, decode −0.26 / −1.39 / −0.37%, wall −0.37 / −0.96 / −0.74% |
| Llama 3.2 1B Q8_0 | **tier 1 PASS** | every mean ≤ 0: C1/C4 prefill −1.26 / −1.20%, decode −0.11 / −0.02%, wall −0.65 / −0.76% |
| Qwen3.8 Flash Next GGUF | tier 1 over (C4 decode +0.79%); full gate **NOT PASSED** at 6 blocks (the maximum; `k1d-g3` to `k1d-g6`) on C4 decode alone | six-block means: C4 decode +0.77% (upper +1.59%, sd 0.77%); every other metric PASS: C1/C2/C4 prefill −0.29 / −2.04 / −3.84%, C1/C2 decode −0.09 / −0.69%, C1/C2/C4 wall −0.22 / −1.55 / −2.81% |

- **Qwen GGUF's C4 decode is not a kernel difference this patch makes.**
  The decode window (after the last first token) runs only 4-row steps
  (4 slots, `speculative: false`, `verify_rows: 1` in the runtime's
  `serving final` line). At 4 rows `SelectMulMatQ`
  (`src/kernels/ggml/mul_mat_q.cu`) takes MMVQ, not MMQ:
  - dense products, because `ggml_cuda_should_use_mmvq` on a GB10 allows
    up to 8 rows, and up to 6 for Q2_K;
  - expert products, because 4 tokens are within every type's
    `get_mmvq_mmid_max_batch`, which is 4–6.

  Patch 0014 touches only MMQ, so the two arms launch the same kernels
  there. The per-run C4 decode
  rates are 74.5–77.2 tok/s across both arms, and the old arm's mean is
  the higher in four of six blocks.
- **The Qwen GGUF A/A** (job `k1d-qaa`, two ABBA blocks, both arms at
  upstream's order, same binary and protocol, hashes first) measured a
  C4 decode slowdown of +0.86% (upper +0.87%) with nothing different
  between the arms: the old arm's positions 0 and 3 ran faster in both
  blocks. The A/B's +0.77% lies within that same-binary spread. Under the
  registered rule the family is NOT PASSED; the orchestrator accepted it as
  an exception (2026-11-06), since C4 decode runs MMVQ in both arms.
- **Llama 3.2 A/A** (two blocks, both arms at upstream's order, `k1d-gate`):
  C4 decode +2.91% (upper +17.5%), C4 wall +1.49%, the rest within ±0.6%.
  This is the position effect K1's first gate ran into (C4 decode +2.59%):
  the first old run after priming is the fastest. It is not the kernels;
  decode at four rows takes MMVQ, which the patch does not touch.
- **S4 is settled by fresh blocks.** Two blocks of K1's first gate
  (`k1-sg-deepseek-02`, `k1-sg2-qwen38-gguf-02`) were queued before
  prereg-k1.json existed and did not hash it. None of those blocks counts
  now: every block above ran under prereg-k1c, in jobs that hash it first.
- **K1's first gate** (groups of 8, `722f9208`, prereg-k1.json): DeepSeek
  passed tier 1; Qwen GGUF (C1 prefill +0.69%) and Llama (C4 decode
  +2.59%) were CONTINUE at three blocks when the rule was replaced, and
  `k1-fg3` was killed unfinished.
- **Llama 3.2's 26 cached prompt tokens:** they are the chat template's own
  leading system segment, its date block, which the runtime keeps as a
  shared prefix by design ([retention-policy.md](../../retention-policy.md)).
  In every run the process's first request reported 0 and every later
  request exactly 26. `speed_gate.py` now gives a family
  `template_prefix_tokens` (26 for llama32, 0 for the rest), allows reuse
  up to it, and still records any reuse past it as a problem. Tested in
  `tools/tests/test_speed_gate.py`. The field is a tolerance, not a
  protocol constant, so it stays out of a run's `run_spec`.

## 7. Caveats

- The rule (SMs/3 tiles, sweep over 50% of L2) was measured only on a GB10.
  Its scaling to other SM counts and L2 sizes is reasoned, not measured.
- **Formats.** The microbenchmarks measured Q4_K, Q6_K and Q8_0 weights,
  all with Q8_1 activations. Every other MMQ weight type is grouped by the
  same rule without a measurement of its own: Q4_0, Q4_1, Q5_0, Q5_1,
  Q2_K, Q3_K, Q5_K, the IQ types, and MXFP4 and NVFP4. That includes
  Blackwell's native FP4 path, whose FP4 activations take half the bytes,
  so the sweep test fires there at twice the width. Whole-model coverage
  is DeepSeek's and Qwen3.8 Flash Next GGUF's mixes (speed gate) and
  gpt-oss's MXFP4 dense products (neutral, first rule, measured with FP4
  activations).
- **FP4 weights now default to Q8_1 activations (G2, D-130, owner
  2026-11-06).** `mmq_llmp_src1_bytes_per_128` reads the launch's
  `prec_src1`, which the patched `ggml_cuda_mmq_get_prec_src1` resolves to
  Q8 unless the product carries an explicit Q4 request
  (`fp4_activation_encoding = "fp4"`). So MXFP4 and NVFP4 dense products
  are sized as Q8_1 (144 bytes per 128 values) by default and group at the
  same width as the other types; only the opt-in keeps the FP4 sizing
  (72 bytes per 128) and the FP4 edge above. The grouping of FP4 weights
  under Q8_1 activations was not measured on its own; gpt-oss's speed
  under the new default is in
  [G2's report](../m35-g2-activation-precision/README.md).
- Expert and batched products keep upstream's order. They were not
  measured with groups.
- At 2,048 rows and below a GB10 keeps upstream's order, so the small
  2,048-row gains of K1's first rule (Qwen3.8-27B 0.990) are given up in
  exchange for never losing on large-K Q6_K products.

## Files

- [job.sh](job.sh): the supervised jobs (`micro`, `upstream`, `qgate`,
  `arms`, `cap`).
- [arms.py](arms.py), [summarize.py](summarize.py): the matched A/B and its
  medians.
- [prereg-k1.json](prereg-k1.json): the first rule's speed gate and the
  cap study's rules, registered before `k1-fg1` (frozen).
- [prereg-k1c.json](prereg-k1c.json): the derived rule, its derivation,
  noise band and adoption bar, and the final gate, registered before the
  `k1d-*` runs.
- [derive-k1c-summary.json](derive-k1c-summary.json) (`k1c-micro1`) and
  [adopt-k1c-summary.json](adopt-k1c-summary.json) (`k1d-micro`): the
  derivation sweep and the adoption run.
- [micro1-summary.json](micro1-summary.json): the first group-size sweep.
- `benchmarks/mmq_width_bench.cc`, `benchmarks/mmq_width_quant.{cu,h}`.

Raw outputs: `spark-b:~/.local/share/llmp/m35-k1/` and `m35-k1c/`, and
the `k1-*`, `k1c-*` and `k1d-*` job records (deleted when the slice
merges).
