<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NORMW-6: the remaining non-EXL3 artifacts re-imported with import-time F32 norm scales

Follow-up of [NORMW-2](../m35-normw-2/README.md), [NORMW-3](../m35-normw-3/README.md) and
[NORMW-4/5](../m35-normw-4/README.md) (RE-086, RE-088). Pre-registration, written before any speed bound was
evaluated: [prereg.json](prereg.json). Tools are NORMW-3's (`scan_norms.py`, `index_diff.py`, `ident.sh`, `speed.sh`,
`summarize.py`, `mkids.py`) plus [swap.sh](swap.sh) (replace the old artifact in a host's shared store with the
re-import, optionally pushing it to the other Spark over the direct link).

Importer and runtime for both arms: main `a402bbb2` (worktree `m35/normw6`, uncommitted docs only), built by job
`n6-build` on each Spark; every import used the default options (the old artifacts' `options_sha256` is the empty
hash; the Flash Next NVFP4 import needed `--metadata-mib 16384`, the default 4 GiB metadata budget refused it with
"artifact metadata has not been funded"). Stable IDs are unchanged; content digests moved.

## What the scan listed and what was done

`scan_norms.py` over both shared stores (spark 103 artifacts, spark-b 97) listed 21 artifacts with plain BF16/F16
norm-like resources. Out of scope: EXL3 (`02f3dbc7` and `ccb6dc65` Gemma 4 26B, `04198a39` Muse Glimmer, `c6936380`
`40f14dee` `b322f515` Mistral Medium 3.5, `132ed6a0` `1eb70d53` Qwen3.8-27B, `37ecc9d8` `cc8cd682` Qwen2.5-0.5B: the
archive's `llmp-archive.json` source hashes identify each as a `turboderp`/`blockblockblock` EXL3 checkpoint).
The Qwen2, Gemma 4 E2B/26B/31B and Qwen-Image GGUF artifacts are not on the list: GGUF stores norm scales as F32.

| Artifact | Checkpoint | resources widened (bf16 -> f32) | old -> new content | identity | speed (old/new median, ratio) | installed |
| --- | --- | --- | --- | --- | --- | --- |
| `27d99644` | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9b` | 161 | `b12c5b6e` -> `4589060f` | byte-identical (671,922 B) | 8K 2720/2726 (1.002), C1 61.6/62.6 (1.016), C2 1.010, C4 0.998 | `spark` |
| `7a8d3e67` | `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac` | 257 (`ssm_dt.bias`, `ssm_norm` included) | `8fe905b0` -> `d16e608d` | byte-identical (674,089 B) | 8K 1028/1026 (0.998), C1 13.3/13.3 (1.003), C2 1.002, C4 1.006 | `spark` |
| `176167b2` | `openai/gpt-oss-120b@b5c939de` | 109 (36 router biases `ffn_gate_inp.bias` too) | `cf7e13df` -> `1792a014` | byte-identical (672,364 B) | 8K 1480/1485 (1.003), C1 31.4/31.5 (1.004), C2 1.006, C4 1.003 | both (below) |
| `538d5b31` | `Cloudflare/clef-flash@17f0b0ad` | 48 | `70ed76f2` -> `191ed774` | byte-identical (672,096 B) | 8K 3907/3921 (1.004), C1 14.1/14.1 (1.002), C2 1.000, C4 1.003 | both (below) |
| `39375ccf` | `Cloudflare/clef@2f3de3dd` | 96 | `10f14b5a` -> `fdbe99d4` | byte-identical (676,591 B) | 8K 1220/1223 (1.002), C1 4.5/4.5 (1.002), C2 1.000, C4 1.001 | both (below) |
| `c646a9c3` | `nvidia/Llama-4-Scout-17B-16E-Instruct-NVFP4@9417590c` | 97 | `2625ea04` -> `f1b4b45d` (spark's old was `29237a93`) | byte-identical (679,788 B) | 8K 2561/2578 (1.006), C1 19.6/19.6 (1.000), C2 1.001, C4 0.997 | both (below) |

`index_diff.py`: old against new, only `f32_read` tensors change (norm scales, router biases, GDN `ssm_dt.bias` and
`ssm_norm`; bytes x2); resource counts and every other format equal. Identity is `ident.sh` (1,024 IDs, chunk 512,
one slot, top-20, `--gpu-functional`). Speed is `speed.sh` (3 rounds, arms alternated, `--gpu`, page cache dropped
per arm, 4 slots, context 16,384) with `summarize.py`; every cell's new median was at or above the pre-registered
bound (old min less old range). gpt-oss C1's old range was 2.29% (over the 2% comparability line; new median 1.004x
old, so a rerun could not change the sign); Scout and clef-flash 8K prefill old ranges 1.85% and 1.7%.
Scout's tokenizer keeps no chat template, so its identity and speed arms set `chat_template` to a one-line file
through `F1_EXTRA_TOML` (the template is irrelevant to `/v1/completions`).

The two clef joint heads (`44c84ca7`, `f005b603`) re-import with identical content: their BF16 resources are not
`f32_read` roles, so the scan's "44" was a name match, not widenable norms; nothing to replace.
`fcd26f3d` (the Flash Next NVFP4 checkpoint imported under the older `qwen4exp` architecture name) is a stale
artifact of the same checkpoint; a fresh import publishes `3d39c092` (architecture `qwen3_8_flash_next`), so it was
not re-imported.

## Not installed: Gemma 4 E4B QAT w4a16 compressed-tensors (`0cf9d0bd`, `google/gemma-4-E4B-it-qat-w4a16-ct@6cd26aaa`)

The re-import widens 320 resources (norm scales 42 x 5, q/k norms 42, `layer_output_scale` 42, `per_layer_proj_norm`,
`output_norm`; content `8ee7d07c` -> `444f3f46`) and is not byte-identical: all 1,023 scored rows differ, mean
|dNLL| 0.0167, max 0.192, 5 argmax flips, mean NLL 4.99141 (old) against 4.99107 (new). Speed passes
(8K prefill 5,411 -> 5,523 tok/s, 1.021x; C1/C2/C4 46.0/46.4/46.5 -> 46.1/46.7/46.9, 1.003-1.008x). The decision tree
for a non-identical dump is a truth comparison against the HF reference on this checkpoint (rule written into
[prereg.json](prereg.json) `e4b_qat_truth` before the run: install only if new is no farther than old on mean |dNLL|,
hard mismatches and |PPL delta|, against transformers BF16). [hf-e4b.sh](hf-e4b.sh) (job `n6-hf`, `spark-b`,
transformers 5.22.1 in `llmp-quant-reference:20261104`, the staged `6cd26aaa` checkpoint, same 1,023 targets) gives:

| native arm | vs HF BF16 mean \|dNLL\| / hard / near / \|PPL\| % | vs HF FP32 |
| --- | --- | --- |
| old `8ee7d07c` | 0.05817 / 1 / 19 / 0.656 | 0.01661 / 0 / 3 / 0.212 |
| new `444f3f46` | 0.05909 / 1 / 22 / 0.622 | 0.01806 / 0 / 4 / 0.178 |

**Verdict: not installed.** New is farther on mean |dNLL| (0.05909 against 0.05817, and 0.01806 against 0.01661
against FP32), equal on hard mismatches, and closer only on |PPL delta|; the rule needs all three. The differences
are tiny (1.6% and 8.7% of the means, far inside E4B's own 0.029 HF BF16-versus-F32 spread), so this is a
no-gain, not a regression: the widening buys nothing here and the old artifact stays in both stores. Which widened
resource moves the logits was not bisected (it needs a scratch importer build per role; the candidates are the 42
`layer_output_scale` scalars and the PLE norms); recorded as open.

## Imported, identity byte-identical, speed and install pending (Qwen3.8 Flash Next)

`3d39c092` (Mia NVFP4, `--metadata-mib 16384`, 72 resources: 36 `ssm_dt.bias` and 36 `ssm_norm.weight`, content
`eee2c08a` -> `93adfbe3`) and `ca723508` (TensorFold MLX, 72 resources, `a1cfd64e` -> `6486e2fc`) sit in
`spark:~/.local/share/llmp/normw6/new`. Identity (`--gpu-functional --mem 112G`): both dumps byte-identical to the old
artifact's (675,631 and 666,082 bytes). Speed jobs `n6-sp-3d39c092` and `n6-sp-ca723508` (`spark`, `--gpu`, 3 rounds) were
queued; after a pass run `swap.sh PREFIX 10.100.208.1` on `spark` (both are also in `spark-b`'s store), then
`ApprovalsModels` on `spark-b` (these two are the approved ones; the pins are stable IDs, but the inventory digests may move).

## Not done

- DFlash2 drafter `890f2e57` (22 resources, 3.6 GB): `llmp import ... --component dflash2 --target <27B artifact ID>`;
  checkpoint staged on `spark` (`z-lab/Qwen3.8-27B-DFlash2@50307d4c`), plain import without `--component` fails
  ("no complete normalization table for this source").
- Stale `fcd26f3d` (see above).
