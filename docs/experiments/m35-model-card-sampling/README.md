<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Model-Card (`README.md`) Sampling Defaults Fallback at Import

This spike implements the model-card sampling defaults fallback at import from
`docs/plan.md` ("Small serving items from Flare", owner 2026-10-20;
`docs/flare-assessment.md` §11): when a Hugging Face safetensors checkpoint
carries neither `generation_config.json` nor structured sampling defaults in
`config.json`, `llmp import` scans `README.md` for model-card sampling parameters
(`temperature`, `top_p`, `top_k`, `min_p`, `do_sample`), records them in the
prepared artifact's `spec.sampling`, retains `meta/README.md` with its verified
source receipt in `manifest.json`, and keeps `temperature == 0` greedy without
clamping requests.

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-model-card-sampling.md`
(SHA-256 `c13bf2084cd345aad254b56ebb35e6d9c2f35cbed909c76871440fbd7c8985f5`)
governed the implementation and test matrix.

## Implementation overview

1. **Bounded $O(N)$ Model-Card Sampling Parser (`src/import/sampling_defaults.h`, `src/import/sampling_defaults.cc`)**:
   - `ParseModelCardSamplingDefaults(std::string_view text)` scans `README.md`
     using `std::from_chars` (no `<regex>`, locale-independent) across YAML
     frontmatter, Markdown bullet lists, Markdown tables, and inline
     `temperature=..., top_p=..., top_k=..., min_p=...` assignments.
   - Enforces the same domain bounds as structured `generation_config.json`:
     `temperature` finite in $[0, 2]$, `top_p` in $(0, 1]$, integer `top_k` in
     $[0, 2^{31}-1]$, `min_p` in $[0, 1]$, and `do_sample: false` setting
     `temperature = 0.0`.
2. **Conditional Source Retention & Anti-TOCTOU Verification (`src/import/readers/safetensors.cc`, `src/import/sampling_defaults.cc`, `src/import/writer.cc`)**:
   - `ReadHfDirectory` checks `README.md` only when `generation_config.json` is
     absent and `config.json` defines no sampling keys, and retains `README.md`
     in `sources` only when `ResolvesInside(*root, readme_path)` holds and at
     least one valid sampling parameter is parsed. Existing checkpoints with
     structured sampling defaults keep identical `source.files` and artifact IDs.
   - `SamplingDefaultsBound` and `ReadSamplingDefaults` prepay and verify the
     retained `README.md` file identity (`device`, `inode`, `bytes`) and SHA-256
     digest against TOCTOU modification, and `WriteArtifact` copies `README.md`
     into `meta/README.md`.

## Verification on `spark-b`

Built and verified natively on `spark-b` (`spark-native`):

| Suite | Result | Notes |
| --- | :---: | --- |
| `ImportWriterTest`, `ImportNormalizeTest`, `ImportReadersTest` | **88 / 88 PASS** | Includes 4 new `ModelCardSamplingDefaults*` and `StructuredGenerationConfigAndConfigJsonOverrideModelCard` tests |
| `ImportModelsTest` | **31 / 31 PASS** | Full model import suite on `spark-b` |
