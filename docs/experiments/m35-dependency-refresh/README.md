<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dependency refresh audit (2026-11-07, main 115a190f)

Read-only audit of the pinned third-party sources against their latest
upstreams, behind the plan's dependency-refresh items (D1 to D4; owner,
2026-11-07: product dependencies track latest and gate on quality, D-121).
Nothing from the upstream trees was run; patch application was tested with
the repo's strict applier (`tools/llmp_sources.py apply_patch`, no fuzz) and
`git apply --reject`. Landed since: T9 libjpeg-turbo, D1 (CUTLASS v4.8.1,
Humming 3f2fa22, ds4 1be6f1f), D2 (ExLlamaV3 v1.6.6). In flight: D3a. Open:
D3b, D3c, D4. No license changes upstream; a refresh still re-runs the D-057
audit of the kept and compiled set.

## ggml (llama.cpp) at v0.9.0 (2026-11-04); master is 80 commits further

Patches (`third_party/patches/ggml/`), rejected hunks at v0.9.0 / master:

| Patch | Hunks | State |
| --- | --- | --- |
| 0001 adaptations | 7/17, 8/17 | Still needed. Top-k hunk partly obsolete (71ad0590f); `mmq.cu` hunks moved (fc9ce6b9d, 8a1a9b512) |
| 0004 compact expert tiles | 9/9 | **Superseded on master by 69ee2ecc0** (`tile_spec` list of (expert, col_low, col_high), 2-4% upstream). On a base with it, drop 0004 if upstream's layout measures within noise on DeepSeek 2K-8K prefill |
| 0005 IQ2 compact-pair occ2 | 5/7 | Ours; re-express on the surviving tile layout |
| 0009 immutable MMVQ PDL | 0 | Applies, but 2744e48d1 (v0.8.0) rewrote the code around it: semantic re-audit plus `tools/pdl_audit.py` |
| 0014 MMQ column groups | 5/12, 11/12 | Not upstream; `launch_mul_mat_q` reworked (fc9ce6b9d, 4c1004c49, gate/up fusion, 69ee2ecc0). Rewrite; re-run K1's width measurement |
| 0015 MXFP8 activations | 3/14, 4/14 | Still needed (no upstream MXFP8 src1 path; `GGML_PREC_F8 = 35` does not collide with upstream's `GGML_TYPE_F8_E4M3 = 43`) |
| 0016 MMQ expert column groups | 3/3 | Encodes the per-expert bounds 69ee2ecc0 replaces; re-derive on the tile list or drop if upstream's order already gives the L2 reuse (G6b's protocol) |
| 0017 PDL ordered copies | 0 | Still needed, not fixed upstream |
| others (0002, 0003, 0006-0008, 0010-0013) | 0 to 1 | Apply; 0010 has a one-hunk `calc_launch_params` change; keep the int64 `nblocks` cast |

Local code derived from the pinned text that the counts miss:
`mul_mat_q.cu` (host arithmetic copies; breaks on fc9ce6b9d, 8a1a9b512,
69ee2ecc0), `mul_mat_q_glu.cuh` (our gate/up+GLU against upstream's fused MMQ
c49edf096, f5222f25c, 5ce06fc71: keep the faster), `fattn_mma_q16.cuh`
(verbatim copy of `fattn-mma-f16.cuh`; port the 1bb2b9fcb combine-race fix to
both trees), `fattn*.cu` launch records (`launch_fattn` KV_rows, 1b6935b22).

D3b (MMQ, on the first release containing 69ee2ecc0 and 5ce06fc71, likely
v0.10.0): 0004, 0005, 0014, 0015, 0016 and the parked G6c MMQ loop-pipeline patch (numbered 0018 in its worktree;
it takes a new number, since D3a's dense KV-row patch is now 0018; worktree
`/home/pmeenan/src/llmp-wt/g6c`, `HANDBACK.md`; write it after the rebase, it
lands in the same `mmq.cuh` region). Gates: DeepSeek V4 Flash prefill 2K/8K
(IQ2/Q2_K) quality and speed, Qwen3.8 GGUF mix and NVFP4/MXFP8 (D-130), gpt-oss
MXFP4 with MXFP8 activations, Llama 3.2 and Qwen2.5 dense prefill, Gemma26 MoE.

D3c (master-only, with that release):

- 1fa7f1c48 YaRN `truncate`: upstream carries it in `op_params[3]`
  (`ggml_rope_set_truncate`, and `ggml_rope_yarn_corr_dims` gains a `bool`);
  ours is `yarn_unrounded` in `op_params[12]` (`rope_scaled.cuh`, `qhead.cu`,
  `outa.cu`, `kv_quant.cc`, `norm_fused.cc`, `validate*.cc`). Move to the
  upstream word, re-gate gpt-oss on quality, update docs/upstream/ggml.md.
- 10d4846a5 topk-moe post-bias NaN guard (Gemma26 routing).
- 5d7d4aec1 lightning-indexer bank-conflict fix (DeepSeek).
- bbb02c93e view bounds: wide-stride views that reach past the source now
  assert; audit our view construction first.
- `GGML_OP_TOP_K_MASK` (v0.8.0) renumbers every later op: re-freeze recorded
  plans, launch records and digests holding raw op numbers.
- 5ce06fc71 NVFP4 GLU fusion (see the GLU comparison above).

## toml++ (D4)

No release since v3.4.0 (2023); we pin a commit. Head (8dabfea at the audit)
adds TOML 1.1.0 parsing (re-run the config tests), Chrono, fixes, and a "Perf
overhaul" committed 2026-11-07 for v4 prep. Take head after a few days of soak
(or the commit before the overhaul if its CI is red). Gates: config and
packaging tests only.

## Notes for the landed items

- ExLlamaV3 v1.6.6: native EXL3 measures 0.18-0.39x of the reference at the
  D2 sweep, against D-085's 0.90x ([D2 report](../m35-d2-exllamav3/README.md#against-the-reference-d-085)).
- The llama.cpp reference images (`tools/reference/images`, pinned v0.6.0) do
  not move with the product pin; re-pin only where a gate's comparator needs it.
