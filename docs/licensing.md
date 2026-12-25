<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Licensing and provenance

Llmpalooza-authored code is Apache-2.0. [D-002, D-003, D-017, D-080 and
D-091](decisions.md) govern incorporation, optional modules, tools and
platform dependencies.

**What the core admits** (the owner, 2026-09-28; D-091). Any permissive
license (no copyleft or share-alike obligation, no field-of-use or
non-commercial restriction) may enter the core without a decision of its
own, beside MPL-2.0 with its file-level obligations. Copyleft code lives in
optional modules, which llmpalooza's own builds ship by default, with the
copyleft-disabled profile as the build-time opt-out (D-080). Unknown,
non-permissive or proprietary terms still need a decision. Every component
still gets its provenance record, and its notices and attribution still
ship. `CORE_LICENSES` in [tools/llmp_sources.py](../tools/llmp_sources.py)
lists the permissive SPDX identifiers recognized so far; adding one (or a
`LicenseRef-` for custom terms read and found permissive) needs no
decision, only the heavy-path review of the change. The source lock
refuses a core component outside the list, and packaging refuses a `src/`
file outside it, or under a license no source-lock component or shipped
provenance unit declares, that has no record (below).

The first three sections record how the repository declares licenses and
what the pinned toolchain puts into a llmpalooza binary (M1, checked
**2026-09-24**; D-071). The rest is the M0 reference inventory, checked on
**2026-09-22**: evidence for the first dense slice, early EXL3 proof and
later optional-backend design, not approval to import these repositories or
a license audit of their built containers. M2's incorporated sources are
audited in the [source lock](../third_party/sources.lock.json); the
[ExLlamaV3 GEMM kernels](#exllamav3-gemm-kernels-in-the-core-m2) have a
per-file record below.

## Repository license metadata

Every file follows the [REUSE specification 3.3](https://reuse.software/spec-3.3/)
(D-029, D-071):

- A file whose format has comments starts with `SPDX-FileCopyrightText` and
  `SPDX-License-Identifier` tags in a header comment. Llmpalooza's own files say
  `2026 llmpalooza contributors` and `Apache-2.0`; third-party material names its
  holders and actual license, as the patches with MIT upstream context do
  (GGML's and ExLlamaV3's in `third_party/patches/`, and two experiments').
- A file that cannot hold a comment (JSON, a patch, plain text, `NOTICE`, or
  `mise.lock`, which mise rewrites) has a `.license` sidecar with the same
  tags. There is no `REUSE.toml`: it could override a file's own header.
- [LICENSES/](../LICENSES/) holds the text of every license a file declares:
  Apache-2.0 (the same bytes as the root `LICENSE`), BSD-2-Clause, BSD-3-Clause,
  LGPL-2.1-or-later, MIT (SPDX License List 3.29.0), MIT-CMU, Unicode-3.0
  (the tokenizer's tables, below), and AGPL-3.0-or-later (for the external Mia
  fast-start recipe patch).
- [NOTICE](../NOTICE) carries llmpalooza's attribution and names the
  third-party material in the repository.

`mise run check` enforces this with two steps. `reuse` runs REUSE lint 6.2.0
from the SDK. `headers` ([tools/llmp_headers.py](../tools/llmp_headers.py))
checks what REUSE lint accepts but D-029 does not, against REUSE's own JSON
report. Each commentable file must carry its own header rather than a
sidecar, and REUSE must read exactly that header's license from the file
itself. A license or copyright tag anywhere in a file or its sidecar, read
as a person would see it, must repeat an expression and a holder REUSE
reads for that file, so no tag can show a reader a license REUSE skipped.
Every sidecar must have a file, REUSE must cover every file the check does,
and no file type may go unclassified.

## What builds llmpalooza

The M3 direct-product experiment also incorporates the MIT D2R unit from
Entrpi/ds4 at `1be6f1f26fc1027063862ec3ff37263a50184d7e` (the
batched-serving branch head; D1 moved it from `76d51ef8`, whose kept files
are byte-identical), through its
locked archive and reviewed patches for raw-Q2_K and the extracted original
token-tile HCA numerical helpers/core. The kept D2R source includes
the original IQ2/Q8 routines, guarded out of the native target by
`LLMP_DS4_RAW_Q2_ONLY`; it compiles the raw Q2_K down path and helpers,
with llmpalooza's preparation and completion. The HCA core uses native F16 cache
bytes with caller-owned mirror/record scratch; its original numerical source
is copied verbatim. The raw Q2_K D2R down product is now the fast DeepSeek
plan's default on its measured GB10 shape; the HCA core, also reached with
F16 queries through llmpalooza's own loader, remains opt-in and default off.
That loader's kernel (`src/kernels/ggml/ds4_attention.cu`, MIT AND
Apache-2.0) is a copy of the original token-tile core that reads F16 Q
rows, otherwise unchanged, over the original helpers and stages it calls
(`ds4_attention_core.cuh`, MIT); the files' headers name the ds4
authors and Entrpi. The DeepSeek output-A stage runs the original fused
own output-A core (`ds4_product_original.cuh`, MIT AND Apache-2.0,
verbatim). Each copy's ranges are in its companion provenance. The
complete-plan study's other original stages were removed after it.
The whole archive audit and
exact source scope are in the source lock. Packages carry the ds4 authors,
Entrpi, GGML and Marco Palaferri MIT notices; no ds4 runtime or cache
implementation is incorporated.

[toolchains/provenance.toml](../toolchains/provenance.toml) records every
locked SDK artifact, host prerequisite and mise tool with its D-017
category, license, what of it reaches a binary and the notices that follow;
a test fails when any of them lacks a record. Third-party source code is
recorded in the [source lock](../third_party/README.md) instead: GoogleTest
and Humming link into tests or benchmarks alone (`use: test`), and toml++ (MIT, D-073) and stb_image (MIT, its alternative A; the decoder of chat images, P3a) into the shipped binaries,
whose notices then carry its MIT text and Bjoern Hoehrmann's copyright line
from its UTF-8 decoder. libjpeg-turbo 3.2.2 (`BSD-3-Clause AND IJG AND
Zlib`; its libjpeg API decodes chat JPEGs, P3a-3c; the latest release, which
the lock tracks rather than the 3.1.4.1 Pillow 12.3.0 bundles, slice T9)
links into the shipped runtime as `llmp_libjpeg`, compiled from upstream's
`jpeg-static` sources by the lock's own `llmp/CMakeLists.txt` (Neon
intrinsics on aarch64, no SIMD on x86-64, where upstream's SIMD needs NASM).
Its libjpeg core is IJG, the Arm Neon code and SIMD dispatcher zlib, and
the build system's configuration templates 3-clause BSD. The TurboJPEG API
and its image readers and writers are not built: since 3.2 they bundle zlib
and libspng (`BSD-2-Clause` and `libpng-2.0` parts), and the PPM reader
carries Jef Poskanzer's PBMPLUS notice; none of those files is kept. IJG
was added to `CORE_LICENSES` under D-091 (as was HPND-Pbmplus, which no
component now uses). Packages carry its `LICENSE.md` (the BSD text) and
README.ijg's LEGAL ISSUES, and [NOTICE](../NOTICE) states that the
software is based in part on the work of the Independent JPEG Group (IJG
clause 2); the per-file audit is the lock's `license.evidence`. No repository file declares these
licenses, so LICENSES/ does not hold their texts. M5 adds four source-locked
core (`use: product`) components to the shipped binaries:
- **XGrammar** (`mlc-ai/xgrammar`, tag `v0.2.9`, commit `8f9a1279fdbed47739bd75b4099d1d059a1ce3e0`,
  `Apache-2.0 AND BSD-2-Clause`) links into `llmp-runtime` as static library
  `llmp_xgrammar` for constrained decoding (`src/grammar/`). Its C++ core is
  Apache-2.0 with vendored `3rdparty/picojson/picojson.h` under BSD-2-Clause
  (Cybozu Labs, Inc.; Kazuho Oku). Python/nanobind/torch/CUDA bindings,
  GoogleTest and cpptrace are excluded by `archive.keep`; the reviewed
  `-fno-exceptions` adaptation patch
  `third_party/patches/xgrammar/0001-llmp-no-exceptions-build.patch` compiles
  the C++ core under D-066. Packages carry XGrammar's `LICENSE`, `NOTICE` and
  PicoJSON's BSD-2-Clause header notice, and [NOTICE](../NOTICE) records the
  patch.
- **DLPack** (`dmlc/dlpack`, tag `v1.4`, commit `6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459`,
  `Apache-2.0`) provides the header-only `llmp_dlpack` target (`include/dlpack/dlpack.h`)
  required by `llmp_xgrammar`; packages carry its `LICENSE`.
- **OpenSSL** 3.5.10 LTS (tag `openssl-3.5.10`, commit `938b2b47eb2a7c2d12fd0f23aa14b560249883ca`,
  `Apache-2.0`, D-065) links statically (`libssl.a`, `libcrypto.a`, target
  `llmp_openssl`) via a build-only CMake wrapper patch
  (`third_party/patches/openssl/0001-llmp-build.patch`, no apps/tests/engines/legacy)
  for front-door TLS, the local name-constrained CA (`src/tls/`), and libcurl's
  HTTPS transport. Packages carry its `LICENSE.txt`.
- **curl** 8.24.0 (tag `curl-8_24_0`, commit `e84766b621302deca6061aa5687a24e73bfaabbe`,
  `curl` permissive MIT/X-derivative license, core under D-114/D-091) links
  statically (`libcurl.a`, target `llmp_curl`, `HTTP_ONLY=ON` against
  `llmp_openssl` and `llmp_zlib`) via a build-only CMake wrapper patch
  (`third_party/patches/curl/0001-llmp-build.patch`) into the `llmp` CLI only
  (`src/install/`), never `llmp-runtime`. Packages carry its `COPYING` notice.
Humming (Apache-2.0, tag `v0.1.21.post1`, commit `4d4bbbf`) headers are compiled into
the `llmp_humming_screen` benchmark only; neither `llmp` nor `llmp-runtime` links it.
GGML (MIT, D-077) links into the runtime's engine
as well as tests and benchmarks (D-096); the package carries its MIT text
and the YaRN attribution from its RoPE kernel.
`src/chat/image_preprocess.cc` ports llama.cpp mtmd's image resize
(`tools/mtmd/mtmd-image.cpp`, the ggml authors' MIT), itself adapted from
Pillow's `src/libImaging/Resample.c` (Secret Labs AB, Fredrik Lundh and
contributors, Jeffrey A. Clark and contributors; MIT-CMU, permissive, added
to `CORE_LICENSES` under D-091), and carries `MIT AND MIT-CMU AND
Apache-2.0`. The MIT-CMU text is in [LICENSES/MIT-CMU.txt](../LICENSES/MIT-CMU.txt);
packages carry Pillow's notice (`IN_TREE_UNITS` `pillow-resample`,
provenance.toml's `pillow` notice, `packaging/notices/Pillow-MIT-CMU.txt`);
NOTICE names the file. llama.cpp's own file omits Pillow's notice
([upstream](upstream/ggml.md#mtmd-pillows-notice-missing-from-the-ported-resize)).
`tools/reference/vision_preprocess_golden.py` ports llama.cpp mtmd's
`calc_size_preserved_ratio` into numpy float32 for the golden generator and
carries the ggml authors' copyright and `MIT AND Apache-2.0`.
`src/base/xxh3.h`, `src/base/xxh3.cc`, and `src/base/xxhash64.h` implement the
XXH3 (64-bit and 128-bit) and XXH64 hashing algorithms (xxHash, `Copyright (c)
2012-2026 Yann Collet`, `BSD-2-Clause`, permissive, core under D-091) for fast
in-memory, checkpoint, and spill integrity hashing (D-054, M3.5); all three
files carry Yann Collet's copyright and `BSD-2-Clause AND Apache-2.0`,
[LICENSES/BSD-2-Clause.txt](../LICENSES/BSD-2-Clause.txt) holds the license
text, packages carry the notice (`IN_TREE_UNITS` `xxh3`, `provenance.toml`'s
`xxhash` notice, `packaging/notices/xxHash-BSD-2-Clause.txt`), and
[NOTICE](../NOTICE) names the files.
`src/tokenizer/presets.cc` incorporates expression/alias data from the same
locked llama.cpp `src/llama-vocab.cpp`, retaining the 2023–2026 ggml authors'
copyright and `MIT AND Apache-2.0`. The source member's SHA-256 is
`18f624c7f5a64f6bd4458248d2cde0ba989cbd46c47b8007be1765e31486c938`;
[the tokenizer reference README](experiments/tokenizer-reference/README.md)
records the exact source/image and derived metadata provenance. Its independent
compiled regex engine and postprocessor implementation are Apache-2.0.
Llmpalooza's `src/kernels/ggml/ggml_support.cu`, adapted from GGML, and
`src/kernels/ggml/fattn.cu`, which instantiates GGML's vector
flash-attention case and copies `launch_fattn`'s host arithmetic, keep
GGML's notice in their headers, as do the M3 units that instantiate or
copy from GGML (`fattn_mma.cu` with `fattn.cu`'s sparse-mask kernel,
`fattn_mma_d256.cu`, `fattn_mma_d512.cu`, `fattn_mma_shape.cuh` with its
body `fattn_mma_shape_body.cuh`, `fattn_mma_common.cu`'s instances of GGML's
group-one MMA cases, patch 0013's opt-in post-MMA softcap policy,
patch 0014's grouped MMQ stream-k tile order, patch 0016's one-expert
column groups for expert MMQ products and patch 0017's PDL-ordered copy helper
(their sidecars keep GGML's notice beside Apache-2.0),
`fattn_owner_common.cu`'s owner-root launch and resource
arithmetic using those shared tiles, `fattn_owner_range.cuh`'s mask pre-pass
adapted from GGML's `flash_attn_mask_to_KV_max`, `fattn_vec_plan.h`'s recorded copy of `launch_fattn`'s
host arithmetic, `fattn_vec_quant.cu`'s instances of GGML's quantized vector
case, the lossy-KV units `kv_quant.cuh` (GGML's reference quantizers'
arithmetic as intrinsics), `kv_quant_rope.cu` (rope.cu's NEOX RoPE copied
into a quantizing store) and `kv_quant_store.cu` (set-rows.cu's
`k_set_rows_quant` index decomposition), `mul_mat_q.cu`, `ops_ext.cu`; the ds4 stage mechanisms' F16-Q copy of the
MMA flash attention and `launch_fattn`, `fattn_mma_q16.cuh` with
`fattn_mma_d512_q16.cu`, their copy of the compact MMQ kernel,
`mul_mat_q_glu.cu`, the HC post and RMS arithmetic in
`hc_norm.cu`, and `llmp_fused_gdn.cu` (split from `llmp_fused.cu`), whose `GdnColumnsKernel` is written from
llama.cpp v0.9.0's `gated_delta_net_cuda` (its lane segmentation and
per-column order, slice D3a; tagged in D3a-f)), and the ports of llama.cpp's DeepSeek V4
graph and compressor plan (`src/kernels/ggml/dsv4_graph.cc`, deleted in
M3.6 slice G4d with the legacy runner, and `src/model/dsv4.cc`, deleted in
slice 4b; llama.cpp is MIT like GGML, under the same copyright) and of its
Qwen3.8 graph (`qwen4exp.cpp`), QSA block tables and n-gram hash
(`src/kernels/ggml/qwen38_graph.cc`; `src/model/qwen38.cc`, deleted in slice
4b, whose hash the test oracle `tests/support/families/qwen.h` keeps under
the same tags).
The Gemma3 descriptor graph (`src/kernels/ggml/gemma3_graph.cc`) ported
llama.cpp v0.6.0/d81235049384534c167caea52b85a694f6103d14's Gemma3 text and
GeGLU build-FFN graph arithmetic, retaining MIT AND Apache-2.0 and the GGML
authors' copyright; its native state, binding and plan adapter were
llmpalooza-authored Apache-2.0. The file was deleted in M3.6 (slice G1d,
2026-10-10) with the Gemma 2 and Gemma 3 runners: the shared components
(`src/components/`) now describe the same graph as data and
`kernels/ggml/lower.cc` lowers it onto GGML's kernels.
The Gemma 4 descriptor graphs (`src/kernels/ggml/gemma4_graph.cc` and
`gemma4_assistant_graph.cc`) ported llama.cpp
b10964/b29c606e28a01b1bc8c1351026a0fa6e616bf6c4's `gemma4.cpp` text graph
with `build_ffn`/`build_moe_ffn` arithmetic and `gemma4-assistant.cpp`'s
Q-only pre/post-projection, sandwich-norm, GeGLU and shared-cache attention
graph, retaining MIT AND Apache-2.0 and the GGML authors' copyright; their
native state, binding, plan adapter, attention transform
(`gemma4_attention.cc`) and runner were llmpalooza-authored Apache-2.0. The
files were deleted in M3.6 (slice G2d, 2026-10-10) with the Gemma 4 runner:
the shared components now describe the same graphs as data and
`kernels/ggml/lower.cc` lowers them, the files that port the arithmetic
carrying the notice (below).

**Ports into llmpalooza's own classes** (the owner, 2026-10-10): "If we
basically reformatted/ported their code to our classes then it should carry
the MIT license as well. If the code is completely different but matches
the optimizations and outputs then it doesn't need to be copied." A file
that translates upstream code into llmpalooza's abstractions (IR builder
calls, components, lowering windows, CPU references), following it
statement by statement or written from the upstream function to replicate
it, carries `MIT AND Apache-2.0` and the upstream copyright line beside
llmpalooza's, as the ports above do; a file written independently that only
reproduces the same operation order or results stays Apache-2.0. Judged
file by file on 2026-10-10 against the pinned sources (llama.cpp
d81235049384534c167caea52b85a694f6103d14 and b29c606e2, ExLlamaV3 at its
lock pin):

- GGML and llama.cpp (`2023-2026 The ggml authors`):
  `src/components/moe.cc` (Gemma 4's router input from gemma4.cpp, and
  `build_moe_ffn`'s expert products, gate-up halves and
  `build_lora_mm_id`'s per-expert scale gather), `src/components/attention.cc`
  (the Q, K and V reshape, norm, rotation and scale sequence of llama.cpp's
  Gemma graphs as the retired ports recorded it, and `build_attn_mha`'s and
  the KV cache's store, view and permute steps), `src/components/blocks.cc`
  (borderline, tagged: gemma4-assistant.cpp's projected input and head
  projection, and the final softcap's scale, tanh and scale),
  `src/ir/decompose.cc` (`kRoute` and `kExpertReduce` as `build_moe_ffn`'s
  node sequence; the hyper-connection composites as deepseek4.cpp's
  `build_hc_pre`, `build_hc_post` and `build_hc_sinkhorn`),
  `src/kernels/ggml/lower.cc` (the routing and scaled-reduce windows, built
  from `build_moe_ffn`'s GGML calls), `src/kernels/ggml/capabilities.cc`
  (`MmvqRouted`, mmvq.cu's `ggml_cuda_should_use_mmvq` tables),
  `src/kernels/ggml/float_route.cc` (the locked NVIDIA branches of
  `ggml_cuda_should_use_mmf/mmvf`, with the 384-case compiled-selector
  parity control kept in `tests/unit/ggml_ext_ops_test.cc`; its header
  `float_route.h` only declares the entry point and is Apache-2.0 alone),
  `src/kernels/ggml/fusion.cc` (the fusion gates of ggml-cuda.cu, ggml.c and
  ggml-impl.h: `ggml_can_fuse_ext`, `ggml_can_fuse_subgraph_ext`,
  `ggml_cuda_should_fuse_mul_mat`, `ggml_cuda_should_fuse_rope_set_rows`),
  `src/components/rotation_reference.{h,cc}` (the scalar reference rotation
  of rope.cu's angle, YaRN ramp and section arithmetic),
  `src/kernels/reference/exec.cc` (rope.cu's YaRN rotation and
  multi-section angles, ggml.c's YaRN correction dims, the ALiBi slope) and
  `tests/unit/reference_exec_test.cc` (the same rotation as its expected
  values), and Qwen3.8's components from llama.cpp's qwen4exp graph:
  `src/components/gdn.cc` (`build_layer_attn_linear`, `build_conv_state_at`
  and `build_gdn_l2_norm`), `src/components/qsa.cc` (`build_layer_attn`,
  `build_attn_qsa`, `build_qsa_top_k` and its input's own-block bias),
  `src/components/hc.cc` (`build_hc_mix` and `build_hc_combine`) and
  `src/components/ple.cc` (`build_ple`, `llm_graph_input_ple`'s n-gram hash
  and gate, and the MTP pass), and DeepSeek V4's and DSpark's (slice G4a)
  from llama.cpp's deepseek4 and dflash graphs: `src/components/mqa.cc`
  (`build_attention_impl`, `build_csa_lid_attention`, the compressed-KV
  builders, `build_lid_top_k` and `dsv4_build_comp_plan`, and rope.cu's
  YaRN rotation for its references), `src/components/inject.cc`
  (dflash.cpp's `graph_dsv4` feature extraction and injection), and in the
  files above `hc.cc` (`build_hc_pre`, `build_hc_post`, `build_hc_head`),
  `moe.cc` (the √softplus and token-hash routing, the clamped SwiGLU) and
  `blocks.cc` (`build_dspark_markov_head`), and the GLU formulas of
  unary.cuh and unary.cu in `src/kernels/decode/fp8_glu.cu` (slice XM4). The packaged GGML MIT notice
  covers them.
- ExLlamaV3 (`2025 Turboderp`): `src/kernels/reference/decode_exl3.cc`
  (codebook.cuh's `decode_3inst`, exl3_dq.cuh's state extraction and
  reconstruct.cu's tile placement, on the CPU). Its library
  (`llmp_reference_kernels`) links only into tests and the import fuzz
  harness, so no package carries ExLlamaV3's notice for it yet; a shipped
  binary that links it must.
- Clef's `joint_schema_model.py` (Apache-2.0; `2026 Alibaba Cloud`, the
  only copyright line its releases' `LICENSE` states, inherited from the
  Qwen base; slice P1c): `src/components/decision_head.cc` (the joint
  schema head's graph) and `tests/support/clef_head_oracle.{h,cc}`
  (`encode_record` and `JointSchemaHead`). Both sides Apache-2.0, so the
  tag stays `Apache-2.0`; the releases carry no NOTICE.

Independent, Apache-2.0 only: the other component files (`ffn.cc`, whose
gated block is the arithmetic in llmpalooza's own emission order, the gate's
product first where `build_ffn` builds the up product first; `catalog.cc`,
`params.cc`, `step.cc`, `component.h`, `defs.h`, `moe.h`, `step.h`),
`src/planner/pattern.cc` (matchers over the IR's own match context), the
CPU decoders' `decode.cc` (it calls GGML's type traits rather than copying
them), `src/kernels/decode/` (block decoders written from the encodings'
definitions), `src/format/`, `src/spec/mappings/` (tensor names and keys as
data) and `src/import/readers/` (the GGUF reader is its own parser, more
permissive than gguf.cpp). A header that only declares llmpalooza's
interface stays Apache-2.0, as the retired `gemma4_graph.h` did. This incorporates no
upstream backend runtime or new archive members.

Llmpalooza's own kernels for Qwen3.8's formats (`src/kernels/ggml/llmp_ops.*`)
and its fusions of Qwen3.8's GGML nodes (`llmp_fused.cu`, which repeats
their arithmetic without their code) and its importer (`docs/experiments/artifact-layout/modelopt_qwen38.py`,
which applies llama.cpp's converter's value-head order and norm rules
without its code) are Apache-2.0 only. The M3 widening compiles more of the kept
tree (the lock's `license.scope` lists it); every added file is under the
root MIT license with no header of its own (checked 2026-09-28; the NVFP4
MMQ instance unit Qwen3.8 added, `template-instances/mmq-instance-nvfp4.cu`,
likewise, checked the same day; and the eight Qwen3.8's GGUF
quantizations added, `mmq-instance-{q4_0,q2_0,q3_k,iq1_s,iq2_s,iq3_s,iq4_nl,iq4_xs}.cu`,
each upstream's generated one-line `DECL_MMQ_CASE` unit with no header of
its own, checked 2026-10-02; the legacy Q4_1/Q5_0/Q5_1 instance units
are the same unchanged generated wrappers with no additional notice or
header closure, checked 2026-10-04). Llmpalooza's GGUF n-gram row lookup
(`llmp_ops.cu` `QRowsKernel`) calls GGML's `dequantize.cuh` functions
and reads its `kvalues_iq4nl` table through the include, copying neither.
Upstream's
`argsort.cu` and `top-k.cu` would include CUB directly, and llmpalooza's patch
builds them without it (bitonic argsort; top-k's radix select, upstream's
HIP path). D-080 cleared libcu++ only. CUB's own headers in the SDK's
CCCL are BSD-3-Clause, Apache-2.0 or Apache-2.0 WITH LLVM-exception, but
what `argsort.cu` and `top-k.cu` would include also reaches two BSL-1.0
Thrust headers, `thrust/detail/preprocessor.h` and `type_deduction.h`
(checked 2026-09-28). The owner approved CUB with those headers on
2026-09-28 (D-091), adopting it only if a measurement shows it faster; it
is not faster where it matters, so the build still leaves it out. On `spark-b` (CUDA 13.4.92,
CCCL 3.4.3, `sm_121a`, idle GPU, the two builds of the same pinned files
in one scratch binary, median of 7), upstream's CUB top-k
(`DeviceTopK::MaxPairs` once per row) took 8.4–13.2 µs a call in a
captured graph for one row of 1,024 to 262,144 columns, against 18–41 µs
now (bitonic at 1,024, the radix select beyond). Across a decode step that is 0.4% of DeepSeek V4
Flash's 48 ms at 4,096 positions (21 CSA layers, top 512 of 1,024) and
0.8% at 256K, reaching 1.1% only at 1M; Qwen3.8's QSA top-k runs only past
2,051 cells and would save 0.3–0.8% of its 40 ms. At two rows it is even,
at four and more slower, and a 512-row prefill chunk's top-k is 3.6–71×
slower (DeepSeek, 4,096 positions: 5.0 ms against 0.19 ms a layer, +7% a
chunk; Qwen3.8, 8,192 cells: +10%). Argsort is the same bitonic kernel
either way for rows of at most 1,024 (MoE routing: 256 and 512 experts;
bitwise-identical output). The selections were equal as index sets on
distinct values and as value multisets under ties; which tied index is
chosen differs. ExLlamaV3's audited kept kernels (MIT) now link into
production through the backend's selected-operation source. Shipped binaries
carry ExLlamaV3's MIT text
([below](#exllamav3-gemm-kernels-in-the-core-m2)). CUTLASS 4.9.0
(BSD-3-Clause, lock component `cutlass`, headers only; M3's Qwen3.8
prefill) is included by four llmpalooza units: `src/kernels/ggml/moe_cutlass.cu`,
which instantiates its SM120 block-scaled NVFP4 grouped GEMM for the routed
experts, `src/kernels/ggml/mxfp8_cutlass.cu`, its SM120 block-scaled MXFP8
GEMM for the dense products, and `src/kernels/ggml/nvfp4_cutlass.cu` (slice
F7c), its SM120 block-scaled NVFP4 GEMM for a checkpoint's declared-W4A4
dense products, each tagged `BSD-3-Clause AND Apache-2.0` with NVIDIA's
copyright line beside ours because its kernel configuration adapts CUTLASS
examples 79a, 79c and 79d (rule 12; text in `LICENSES/BSD-3-Clause.txt`),
and `llmp_ops.cc` (Apache-2.0), which reads only
`cutlass/version.h` to pin the version the expert layout follows. Since
D-096 the runtime links the engine and so GGML's and CUTLASS's kernels:
both are `use: product` in the lock, and the package carries GGML's MIT
text (with the YaRN line from `rope.cu`) and CUTLASS's BSD-3-Clause text in
its third-party notices, and ships cuBLAS (D-076, the `cublas` unit
below). Every
kept header was checked for its BSD-3-Clause SPDX line and NVIDIA's
copyright (the lock's `license.evidence`); the CuTe DSL, under NVIDIA's
EULA, is not kept. The routed experts' activation quantization
(`src/kernels/ggml/llmp_moe.cu`) copies GGML's
`nvfp4_native_scale_error` and repeats `quantize_mmq_nvfp4`'s scale
search, so that file keeps GGML's MIT notice.

| Unit (version) | Category | License | In a packaged binary |
| --- | --- | --- | --- |
| CMake 4.4.3, Ninja 1.13.2 | tool | BSD-3-Clause; Apache-2.0 | Nothing |
| Clang, LLD and the LLVM tools 22.1.8 | tool | Apache-2.0 WITH LLVM-exception (libz3: MIT) | Generated code |
| Clang's resource headers | platform (compiler support) | Apache-2.0 WITH LLVM-exception; `arm_neon.h` and `arm_fp16.h` carry an MIT text | Inline code and macros |
| compiler-rt | platform | Apache-2.0 WITH LLVM-exception | Nothing: sanitizer builds only; executables link libgcc, not its builtins |
| GCC 16.2.0 runtime (D-060) | platform | GPL-3.0-or-later WITH GCC-exception-3.1, with embedded code below | Every executable: libstdc++, libgcc, libgcc_eh, crtbeginS/crtendS. Not libatomic, which is not on the link line |
| glibc 2.39-0ubuntu8.9 (sysroot) | platform | LGPL-2.1-or-later | Start files and `libc_nonshared.a` members, under a linking exception; libc, libm and the loader stay dynamic |
| Linux UAPI headers 6.8.0-142.142 | platform | GPL-2.0-only WITH Linux-syscall-note | Constants and macros |
| CUDA 13.5.37 runtime and headers | platform | NVIDIA CUDA EULA | CUDA builds: `libcudart_static.a`, NVCC's host stubs and registration code, device code |
| CUDA driver link stub 13.5.37 (`cuda-driver-dev-13-5`) | platform | NVIDIA CUDA EULA | Nothing: CUDA builds need `libcuda.so.1`, which the driver supplies (D-072) |
| cuBLAS and cuBLASLt 13.10.0.20 (D-076, D-131) | platform | NVIDIA CUDA EULA | `llmp-runtime` (CUDA builds, since D-096) links `libcublas.so.13` and `libcublasLt.so.13` dynamically; the package ships both unmodified and unstripped (EULA Attachment A, section 2.3) in `/usr/lib/llmp`, which the runtime's run path names, carries the EULA notice and depends on `libgcc-s1`, which `libcublas.so.13` needs |
| CCCL 3.5.0, package 13.3.5.0.6 (libcu++, `nv/`) | platform | Apache-2.0 WITH LLVM-exception | Through CUDA headers such as `cuda_fp16.h` |
| NVCC, libNVVM, ptxas and the other CUDA tools | tool | NVIDIA CUDA EULA (internal use) | Generated code |
| REUSE lint 6.2.0 and nine wheels | tool | GPL-3.0-or-later and others (provenance.toml) | Nothing |
| GMP, MPFR, MPC, ISL and gettext (GCC's build inputs) | tool | LGPL-3.0-or-later (GMP also GPL-2.0-or-later), MIT, GPL-3.0-or-later | Nothing: none of their symbols are in the runtime |
| Host prerequisites, mise, Python | tool; host glibc is platform | Ubuntu package terms; MIT; PSF-2.0 | Nothing in a cross-built binary |

Embedded code in the static GCC runtime, as link maps show it (this
corrects and extends the [GCC 16.2 report](experiments/gcc16-static/README.md#provenance-and-use)):

- **Linked routinely.** HP and SGI STL code (headers, and `tree.o`,
  `list.o`); Ryu (Apache-2.0 OR BSL-1.0, taken under BSL-1.0) with *any*
  `<format>` or `<print>` use, not only floating point; libiberty's
  `cp-demangle.o` (GPL-2.0-or-later WITH GCC-exception-2.0) through the
  default terminate handler; glibc soft-fp comparison objects (LGPL-2.1 with
  a linking exception) on AArch64; and `<format>`'s tables generated from
  Unicode data.
- **Linked only when used.** fast_float (MIT) with floating-point
  `std::from_chars`; the tz database (public domain) with chrono time zones;
  IBM-HRL code with `ext/pb_ds`; Jeremy Siek's concept checks; `<barrier>`
  (Apache-2.0 WITH LLVM-exception). PSTL headers arrive through
  `<algorithm>`, `<memory>` and `<numeric>` but contribute code only with
  `<execution>`. libbacktrace never: the SDK has no `libstdc++exp.a`.

## What a packaged binary carries

For a CUDA-enabled arm64 `llmp`, cross-built by the SDK:

- **Always:** Llmpalooza's `LICENSE` and `NOTICE`; the HP and SGI permission
  notices, which ask to appear in supporting documentation; a statement that
  the CUDA runtime and NVCC-generated code are under the NVIDIA CUDA EULA,
  not Apache-2.0; and the CUDA headers' Disclaimer and U.S. Government End
  Users Notice, which their text requires in user documentation. The SBOM
  must also identify the GCC 16.2.0 runtime and glibc.
- **When the code is used:** the Unicode notice (any `<format>` or `<print>`,
  or the tokenizer's tables;
  shipped by default unless the owner decides otherwise), fast_float's MIT
  notice, Norbert Juffa's and SoftFloat's notices for CUDA device math, the
  MIT text of Clang's NEON headers, the IBM-HRL and Siek notices, and
  glibc's 4.4BSD notice for BSD header macros.
- **Not needed:** Ryu, cp-demangle, soft-fp, the glibc start files and
  `libc_nonshared.a`, the tz database, PSTL, `<barrier>`, libcu++, Clang's
  other headers and the kernel headers. Their exceptions or terms ask
  nothing of object code.

No source offer is owed for such a binary. The EULA lists
`libcudart_static.a` as redistributable (Attachment A) inside an
application with material additional functionality. `cudart_static.o`'s
`.comment` names GCC 8.3.0, and it references no C++ runtime, consistent with
the GCC exception's eligible compilation process. NVIDIA's build process
itself is unverified.

Three constraints follow:

- **Never publish the SDK**, its caches or a reference image populated with
  it. The CUDA tools are for internal use only under the EULA, the runtime
  archives would owe GPL and LGPL source, and `cmake-gui` statically links
  LGPL-3.0 Qt.
- **Release packages come from the `cross` profile.** `spark-native` links
  against the Spark's own, unpinned `libc6-dev`.
- **CUB or Thrust included directly is incorporated implementation**, not
  platform. Their licenses are permissive, so D-091 admits them (CUB by
  the owner's name), but `cccl`'s record must first name what is included
  and carry the notices that follow.

**How the package carries them** (D-074): `tools/llmp_package.py` writes
`/usr/share/doc/llmp/THIRD-PARTY-NOTICES` from the source lock's notices
and the text that each shipped unit's notices locate in
[provenance.toml](../toolchains/provenance.toml) (`extract`), including every
"when the code is used" notice and the whole CUDA EULA, whether or not the
build reaches the code; a Debian `copyright` file; and an SPDX 2.3 SBOM
naming the GCC 16.2.0 runtime, glibc and every other shipped unit. The
statement that NVIDIA code is under the EULA opens the notices.

**Decisions** (the owner's answers on 2026-09-24, for the Package item;
D-074):

1. Llmpalooza's CUDA sources do not carry the CUDA header notice; it ships in
   the documentation (`THIRD-PARTY-NOTICES`), which the headers' text also
   asks for. The headers ask for it "in the user documentation and internal
   comments to the code", and llmpalooza's `.cu` files are its own code.
2. The package ships the CUDA EULA's full text, and its `copyright` file
   names the NVIDIA code under `LicenseRef-NVIDIA-CUDA-EULA`. The reading
   that static linking and stripping do not "modify" the runtime object
   code (EULA §2.3) is an interpretation, not confirmed with NVIDIA.
3. The LGPL-2.1 §5 reading for glibc stands. The start files and
   `libc_nonshared.a` carry the linking exception. `csu/init.c` has none but
   contributes one constant, `_IO_stdin_used`. A §6 reading would clash with
   the EULA's ban on reverse engineering the embedded runtime.
4. The Unicode notice ships. The [first dense slice](#first-dense-slice-d-051)
   still treats Unicode-derived tables it would incorporate as needing their
   own provenance.
5. Clang's resource headers and CCCL reached through CUDA headers belong to
   D-017's platform family, as recorded, although D-017 does not name
   compiler headers or `Apache-2.0 WITH LLVM-exception`. This also covers
   libcu++ included directly by incorporated code (D-080).
6. The evidence above that `libcudart_static.a` meets the GCC exception's
   eligibility test is accepted, as D-060 asked.
7. Code compiled from CUDA headers that Attachment A does not list ships as
   object code under EULA §1.1.1's "as incorporated in object code format".
   Their own notice prohibits reproducing or disclosing them to third
   parties "notwithstanding" the EULA, and Attachment A names only some
   headers (the fp16, bf16 and fp8 family, `cuda_occupancy.h` and the
   runtime-compilation set). The inline code of `cuda_runtime.h`, the
   host-stub headers NVCC uses and the device math headers reach the binary
   only as object code. The reading is not confirmed with NVIDIA.

**Method.** Link probes cross-built with the SDK's `cross` flags (`base`
using `<vector>`, `<algorithm>`, `<memory>`, `<string>`, `<format>`,
`<print>`, `<expected>`, `<span>`, `<atomic>`, `<thread>`, `<mutex>` and
`<chrono>`; `double` printing; floating-point `from_chars`; time zones), plus
a relink of the cross-built CUDA contract test with the build's own link
line, all with lld link maps and `--why-extract`. License texts come from
the SDK's packages and files, from glibc's sources at `glibc-2.39` (Ubuntu's
`libc6` copyright file is stale at 2.23 and omits the start files'
exception), from the GCC 16.2.0 tarball, from the CUDA EULA (updated
2026-01-26; the packaged copy matches NVIDIA's page) and from SPDX License
List 3.29.0. The HP and SGI notices match `HPND-sell-variant` by manual
comparison; the IBM-HRL and Siek notices match no SPDX identifier. The
probes and maps stay outside the repository.

## First dense slice (D-051)

The [selection](first-slice.md) pins the official Qwen2.5-0.5B-Instruct FP16
GGUF, its base-metadata cross-check and the existing llama.cpp reference.
[Artifact/tool pins](experiments/first-slice/pins.json) and the
[bounded source-unit inventory](experiments/first-slice/source-audit.json)
record immutable revisions, file hashes, actual notices and adoption status.
Seventeen inspected upstream file hashes matched the immutable GitHub source.
The inventory is not clearance of the future compiled dependency closure.

| Unit and use | Category / observed terms / disposition |
| --- | --- |
| Official Qwen GGUF and base metadata/tokenizer files | External model/test data; both repositories supply the same Apache-2.0 license file. No weights redistributed; retain source terms and required notices with future derived artifacts. Exact source-to-GGUF conversion lineage is unverified |
| Pinned llama.cpp executable/libraries and GGUF Python inspector | External reference/inspection tools, root MIT and gguf-py MIT; actual container/runtime terms remain in the reference setup record. Used only outside llmpalooza serving |
| Selected GGML core, CPU/CUDA kernels; Qwen2 graph/tensor semantics; native GGUF reader | Future core implementation candidates, root MIT plus local MIT notices (including Mozilla llamafile SGEMM and YaRN authors). Preserve notices and audit the selected compiled closure before adoption. GGML allocator/workspace behavior still needs the M2 proof |
| Tokenizer implementation and generated Unicode tables | Root MIT implementation is not a blanket grant for derived data. `src/unicode-data.cpp`'s provenance was established on 2026-09-28: UCD 15.1.0 ([below](#tokenizer-unicode-tables-m3)). Not incorporated: llmpalooza's tokenizer generates its own tables from the pinned UCD files, admitted to the core by D-088 (accepted 2026-09-28) |
| Chat-template rendering | The pinned template is model data under its source terms. Future owned native rendering must pass exact byte/token fixtures for enabled branches. Full `common/jinja`, chat/parser and vendor closure is not adopted or cleared |
| HF converter and Python package closure | Inspected only; neither executed nor incorporated. The split converter has remote-code/legacy-checkpoint paths outside the selected model path. Any future use needs independently pinned/audited tools, allowlisted data formats and remote code disabled |
| CUDA, driver and standard runtimes; NumPy/GGUF Python packages | D-017 platform dependencies and external experiment tools, respectively; retain exact image/component identities and their own terms. No new platform exception or source dependency is approved |

The current [Unicode license](https://www.unicode.org/license.txt) is Unicode
License V3 with notice requirements. D-017 did not list that license;
D-088, which the owner accepted on 2026-09-28, amends its core allowlist to
admit Unicode-3.0 for data derived from Unicode's data files, not code
([below](#tokenizer-unicode-tables-m3)); D-091 has since admitted every
permissive license, which subsumes it.
No whole-vendor-tree, complete-image or redistribution clearance follows from
root MIT.

## GGML v0.9.0 refresh (D3a, M3.5)

Checked 2026-11-07: the native source lock advances from v0.6.0 to official
[v0.9.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.9.0), peeled
commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` (annotated tag `c4261a74`),
GGML 0.29.0. The commit archive is 39,051,525 bytes, SHA-256
`fbe74146a3cdc00f706773eb233bc4aedb7d8c3c7e2122440e492a99c1ec5a76` (two
downloads, identical); it holds 4,054 regular files. The root `LICENSE` is
byte-identical (SHA-256 `94f29bbe…`), no line added to the kept tree since
v0.6.0 carries a copyright, SPDX or license term, and the compiled set's only
third-party notice is still the YaRN one in `rope.cu` (lines 20-21). The
compiled set adds upstream's `gated-delta-net-mma.cu` (root MIT), which
`gated_delta_net.cu` now calls. Llmpalooza's local ports of GGML text
(`src/kernels/ggml/`) keep their `MIT AND Apache-2.0` tags.

## GGML release refresh (M3.5)

Checked 2026-10-06: the native source lock advances from llama.cpp b10964
(`b29c606e`) to official [v0.6.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.6.0),
peeled commit `d81235049384534c167caea52b85a694f6103d14`, GGML 0.26.0.
The commit archive is 37,887,730 bytes, SHA-256
`6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14`.
The shared source validator checks the whole archive before narrowing it;
its 3,687 regular files retain root MIT, local MIT/BSD/public-domain material
and permissive Apache/LLVM declarations in unused backends. UI dependency
metadata does not incorporate those packages. Only the locked native build
script executes, with the selected GGML tensor/CUDA closure and existing
notice obligations. The root MIT text and YaRN notice are unchanged.

The [integration report](experiments/ggml-release-refresh/README.md) records
patch migration, the updated F16-query derivative and focused checks. Native
graph ports and independent-owner outer loops retain their recorded b10964
origins; consuming updated helper headers does not change that provenance.
Historical reference images, scripts and numerical results retain their own
pins. New-release reference setup and model comparisons have separate
receipts; no whole-container redistribution clearance follows from this audit.

## FlashAttention-2's forward kernel in the core (XM2, M3.5)

`src/kernels/ggml/fa2_prefill_kernels.cu` ports FlashAttention-2's forward
kernel as vLLM 0.33 builds it (vllm-project/flash-attention
`9cd61de38763d712bb6ce56e2a02cc2bf718c89f`, `csrc/flash_attn/src/flash_fwd_kernel.h`
`compute_attn_1rowblock` and the tile choices of `flash_fwd_launch_template.h`);
`fa2_kernel_traits.h`, `fa2_utils.h`, `fa2_softmax.h`, `fa2_mask.h` (XM2b) and
`fa2_namespace_config.h` keep its traits, CuTe GEMM, softmax and local-mask headers with the edits
`src/kernels/ggml/fa2_source.json` lists (archive, file and LICENSE SHA-256s).
License: BSD-3-Clause ("Copyright (c) 2022, the respective contributors, as shown
by the AUTHORS file"), category implementation, tier core (D-091: permissive);
the files carry `BSD-3-Clause AND Apache-2.0` and the upstream copyright (rule
12), NOTICE reproduces the notice, LICENSES/BSD-3-Clause.txt the text. Its CuTe
headers come from the locked CUTLASS 4.9.0 (BSD-3-Clause). The archive is not a
lock component: nothing is compiled from it; the retained headers live in the
tree like the vLLM-adapted `fp8_gemm.cu` configuration.

## Tokenizer Unicode tables (M3)

The provenance record for the native tokenizer's Unicode data (D-017's
fields; checked 2026-09-28). D-088, which the owner accepted on 2026-09-28
("Unicode license accepted"), admits the Unicode License V3 (SPDX
`Unicode-3.0`) to D-017's core allowlist for data: the generated tables
below, not code. D-091 (2026-09-28), which admits every permissive
license, subsumes that admission; the record below stands.

**llama.cpp's tables, traced.** At the pinned `b29c606e`,
`src/unicode-data.cpp` says only "generated with
scripts/gen-unicode-data.py", which fetches
`https://www.unicode.org/Public/UCD/latest/ucd/UnicodeData.txt` and calls
Python's `unicodedata` for the NFD table. Its tables last changed in
llama.cpp commits `b43272af` (2024-05-17) and `37bef894` (2024-06-18); later
commits changed container types and a comment only. Rerunning the
generator's logic on UCD 15.0.0, 15.1.0, 16.0.0 and 17.0.0 (fetched from
unicode.org on spark-b; 15.1.0's files are hashed below) reproduces its category-flag
ranges (2,273), lowercase (1,433) and uppercase (1,450) maps from 15.1.0
only; 15.0.0 differs in 59 flag ranges, 16.0.0 and 17.0.0 in hundreds. Its
whitespace set equals PropList.txt's White_Space, and its NFD table equals
what 15.0.0 and 15.1.0 give alike, so it does not say which Python made it.
The tables are therefore UCD 15.1.0 data.

**What llmpalooza uses instead.** `tools/gen-unicode-tables` (llmpalooza's,
Apache-2.0; a developer-run build tool) generates
`src/tokenizer/unicode_data.cc` from six UCD 15.1.0 files and checks each:

| File | SHA-256 |
| --- | --- |
| UnicodeData.txt | `2fc713e6a31a87c4850a37fe2caffa4218180fadb5de86b43a143ddb4581fb86` |
| PropList.txt | `05672956317b6296bc2ec3d6cef1f6452b57ff4f2efc6dc55b0a19277d5fcfd1` |
| DerivedNormalizationProps.txt | `8875dccee2bc1a7c1fe568a3b502a9e78c9e0495afd96b6568b4294d0ed1f7e1` |
| SpecialCasing.txt | `55a477efd933a52cd27e6a9bf70265bb2d8814af31aab07767abc8eb421f27ef` |
| DerivedCoreProperties.txt | `f55d0db69123431a7317868725b1fcbf1eab6b265d756d1bd7f0f6d9f9ee108b` |
| CaseFolding.txt | `4e55acfdc32825a22e87670e9056a3bf94ad7c5400065778e9e10f8314372bcf` |
| NormalizationTest.txt (tests only) | `871238e37e3be0696ec2bd0891119a041b052da1a84485eda05a5438724b223e` |

| Field | Record |
| --- | --- |
| Role | Incorporated data: general categories, White_Space, NFC quick-check values, combining classes, canonical decompositions and compositions, the full case mappings and case properties (Lowercase, Uppercase, Cased, Case_Ignorable) that Python's str operations use, and the regex engine's default full case folds from CaseFolding.txt C/F records, compiled into `llmp_tokenizer` |
| Version | Unicode Character Database 15.1.0 (release 2023-09) |
| License | Unicode License V3 (SPDX `Unicode-3.0`; [LICENSES/Unicode-3.0.txt](../LICENSES/Unicode-3.0.txt)). The files point to unicode.org's terms of use, which (read 2026-09-28) place every data file under `/Public/` under that license |
| In a binary | Compiled into `llmp_tokenizer`, linked by the importer, runtime, tests and harnesses |
| Obligations | The copyright and permission notice, with the data or in associated documentation; no source offer. The repository carries it: [NOTICE](../NOTICE) names the file, its UCD version and Unicode's copyright, and [LICENSES/Unicode-3.0.txt](../LICENSES/Unicode-3.0.txt) holds the text. Every package carries it already: `THIRD-PARTY-NOTICES` includes the notice's full text ([provenance.toml](../toolchains/provenance.toml)'s `unicode` notice, `packaging/notices/Unicode-3.0.txt`, the same bytes as the LICENSES copy) whenever the GCC runtime ships, which is always (decision 4 above), and the package installs NOTICE unchanged. When a packaged executable is built from `unicode_data.cc`, `tools/llmp_package.py` also lists the data: `Unicode-3.0` in the copyright file's license and a Unicode Character Database 15.1.0 entry in the SBOM, its notice under its own heading in `THIRD-PARTY-NOTICES`; the package check requires them. Packaging stops if a file under `src/` declares a license outside the core's (`CORE_LICENSES`, D-091), one no source-lock component or shipped provenance unit declares, or Unicode-3.0, which only this record lists, without a record in the tool's `IN_TREE_UNITS`, if a recorded file is gone, or if Ninja cannot list the executables' inputs |
| Source file | `src/tokenizer/unicode_data.cc` declares `Apache-2.0 AND Unicode-3.0` and "1991-2023 Unicode, Inc."; [NOTICE](../NOTICE) names it |

**Chat templates' text.** The renderers write the format text their
templates print: DeepSeek's tool, reasoning-effort and DSML strings (from
`encoding_dsv4.py`, MIT, which Unsloth's template, declared Apache-2.0,
repeats) and Qwen3.8's tool and reasoning-effort instructions (from the
NVFP4 checkpoint's `chat_template.jinja`; the card declares Apache-2.0, the
base model the Qwen Community License 1.0). These are format constants a
compatible prompt must contain, recorded here as model-format data, like
the special-token strings. The owner confirmed that reading on 2026-09-28:
chat-template text is model data, so the renderers' embedded template
wording follows D-087's rule that model licenses are informational and
gate nothing.

**Reference tools** (run, never incorporated;
[tokenizer-reference](experiments/tokenizer-reference/README.md)): the
pinned llama.cpp image (MIT, as above), Hugging Face tokenizers 0.22.2 and
transformers 5.12.1 (Apache-2.0), Jinja2 3.1.6 (BSD-3-Clause), and DeepSeek's
`encoding_dsv4.py` at `7872f01b` (MIT). The sampling tests use Random123's
published Philox known-answer vectors (values, cited in the test).

**The template interpreter** (`src/chat/jinja*`, D-067 as amended
2026-10-02) is llmpalooza's own Apache-2.0 code, written from Jinja2's
documentation and its observed behaviour under transformers; no code of
Jinja2 (BSD-3-Clause), minja or llama.cpp's Jinja engine (MIT) is
incorporated. Its tests compare with transformers 5.12.1 and Jinja2 3.1.6,
run as reference tools like those above. Nine templates are committed as
test data with their own terms in `.license` sidecars
(`tests/unit/data/chat/templates/`): five pinned by native renderers'
fixtures (the 0731 GGUF's, Unsloth's, Apache-2.0 by its own notice with
the MIT format text it ports from `encoding_dsv4.py`, so `Apache-2.0 AND
MIT`; the community chat-v2 GGUF's, MIT; the Qwen3.8 NVFP4 checkpoint's,
Apache-2.0; Gemma 4's of `google/gemma-4-31B-it@842da379` and of
`google/gemma-4-E4B-it@ee0ef602`), and Google's four earlier Gemma 4
templates (`google/gemma-4-31B-it` at `419b2efe`, `e51e7dcd`, `145dc250`
and `fcf23027`), which test the choice of renderer. Each Gemma 4 template
is Apache-2.0: the repository declares `apache-2.0` at every one of those
revisions (Hugging Face's model card metadata, checked 2026-10-02).
Gemma 3's template comes from repositories under the Gemma terms, which
are not a permissive license, so it is not committed: its fixture
(`gemma-3.json`) holds only llmpalooza's own conversations rendered, and the
template text stays in the corpus. `tests/unit/data/chat/pycase-reference.json`
is Python 3.12.3's case data for every code point (from its Unicode
15.0.0 database) and its case operations on llmpalooza's strings: data
derived from the Unicode Character Database, under `Apache-2.0 AND
Unicode-3.0` in its sidecar, like `src/tokenizer/unicode_data.cc`. The
38-template corpus stays outside
the repository, fetched by `docs/experiments/chat-template-corpus/collect.py`
([README](experiments/chat-template-corpus/README.md)); template text is
model data under the owner's 2026-09-28 reading above.

## Early EXL3 companion (D-052)

The [bring-up contract](exl3-bringup.md) and
[artifact pins](experiments/exl3-reference/pins.json) select two small
third-party Qwen EXL3 conversions for M2. Their downloaded Apache-2.0 license
files match the base Qwen license. The [Spark baseline](experiments/exl3-reference/README.md)
verifies full weight digests, execution and tokenizer/template identity; exact
conversion/calibration lineage remains unknown. These are external model/test
data; no weights are redistributed. Any new quantization job needs cleared
calibration inputs and pinned converter/input provenance.

The external reference uses the ExLlamaV3 revision below, the pinned container
recipe, three additional hash-pinned wheels and recorded compiler/runtime
identities. Its [runtime inventory](experiments/exl3-reference/runtime.json)
records compiled translation units, loaded library hashes and package notice
identities. An ARM host-helper patch includes MIT source context and retains
Turboderp's notice in [UPSTREAM-NOTICE.txt](experiments/exl3-reference/UPSTREAM-NOTICE.txt).
It disables x86 CPU MoE/collective helpers; no device kernels are changed.
No MiaAI patches or calibration corpus are used by this reference.

Selected MIT device kernels are core-eligible implementation candidates
once their native selected-file and compiled-closure audit is recorded and
the owner accepts it; the GEMM kernels' audit is
[below](#exllamav3-gemm-kernels-in-the-core-m2), accepted on 2026-09-27
(D-080). The external
PyTorch/driver/toolkit stack is a declared reference tool/platform dependency,
not incorporated native implementation or clearance to redistribute its
whole container. Native wrappers must remove upstream allocator, stream and
scheduling ownership; their actual closure and notices must be audited anew.

**Resolved provenance question: the GEMV kernel.** On 2026-09-27 the owner
judged it not copyleft ("Sounds like GEMV isn't actually viral", D-080): it
is MIT-declared, and the scan below found no run of 20 or more tokens
shared with QTIP beyond identical PTX `mma` operand strings. The dense
GEMV kernel, its host wrapper and `exl3_gemv_half_inst.cu` are treated as
MIT and core-eligible, and the gate below closed on that judgment without
the structural comparison. It reopens if evidence of copied GPL code
appears. The record that led there follows.

At the pinned revision,
[`quant/exl3_gemv_kernel.cuh`](https://github.com/turboderp-org/exllamav3/blob/6b84a21b6f1e5da3f291b9e1019061f0de788279/exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh#L3-L4)
describes its small-m path as a "QTIP-style structure". It cites
Cornell-RelaxML/qtip `qtip-kernels/src/inference.cu`.

- The file carries no notice of its own. The same path, with the same QTIP
  reference, is among the nine headers GLM TP3 vendors from upstream
  `02aef45c` (below). That earlier version differs from the pinned file.
- QTIP's repository `LICENSE` at
  [`e90c6688c8dfae326a3a81b5eb032db7c6680ec0`](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0)
  (head on 2026-09-22) is the GPL-3.0 text. The cited file exists there.
- ExLlamaV3's README says EXL3 is based on QTIP and calls it a streamlined
  variant of QTIP.

**What the review scan found.** On 2026-09-22 a review compared both GEMV
versions with QTIP's kernel sources at that revision, by token sequence.
Apart from identical PTX `mma` operand strings, it found no shared run of
20 or more tokens. That is an observation, not the structural comparison
the gate asked for, and not clearance. This inventory draws no conclusion about
derivation.

**The same gate covers related files.** It applies to any file that
includes this header, directly or through another header, or follows its
body:

- upstream `quant/exl3_gemv.cu`, the host wrapper, which includes the header
  and creates its variants;
- upstream `quant/exl3_moe_coop_kernel.cuh`, and the files that include it
  (`quant/exl3_moe_coop.cu`, `comp_units/exl3_moe_coop_inst_*.cu`);
- upstream `comp_units/exl3_gemv_half_inst.cu`;
- the GLM, GLM TP3 and DeepSeek `cooperative_moe_kernel.cuh` derivatives.

The gate asked, before any of these entered a core-eligible module, for a
structural comparison with the cited file, its record, and the owner's
D-017 disposition. The owner's judgment (D-080) settles the dense GEMV
files; D-079's optional GEMV module is not created. The upstream MoE
cooperative files lose the QTIP question they inherited and had their
own audit in slice D2f-2 (the fused decode MoE, below; the fused prefill MoE
files, slice F8b, had the same audit), and the MiaAI derivatives keep their mixed provenance
([below](#file-specific-declarations-and-mixed-provenance)).

**Each selected kernel still needs its per-file audit.** None of them
cites QTIP or another third-party source in its own text. The remaining
QTIP comments sit in host files that dispatch to this path (`exl3_gemm.cu`,
`exl3_gemv.cuh`). The kernels' audit is recorded
([below](#exllamav3-gemm-kernels-in-the-core-m2)): the GEMM kernels' in P1,
accepted, and the GEMV, reconstruction, Hadamard and bias-add kernels' in
P3, when they were ported.

## ExLlamaV3 GEMM kernels in the core (M2)

The source lock's `exllamav3` component brings ExLlamaV3's kernels for the
native EXL3 linear into the core build (D-017 incorporated implementation,
core tier, MIT), as GGML entered (D-077): GitHub's archive of the reference
revision [`6b84a21b`][exl], hash-pinned, narrowed by `archive.keep`, with
four patches. Original subset checked **2026-09-27**: the GEMM kernels in
backend-proof P1, the GEMV, reconstruction, Hadamard and bias-add kernels
in P3.

**Status: cleared for the core** by this audit (owner, 2026-09-27, D-080;
the answers close this section). The files P3 added are classified by the
same rule: none states a license of its own, so the root MIT `LICENSE`
governs; the GEMV header's QTIP citation is the implication D-080 judged
not copyleft. R6 promotes exactly this audited kept set to `use: product`
for the production selected-operation source (owner authorization, 2026-10-17).
The archive pin, keep list, source patches, prepared tree and MIT terms are
unchanged. This promotion clears neither additional source files nor different
license terms. The package source closure now includes this component and its
root MIT notice.

U7d (2026-10-30) separately extends the kept set by the K2/K3 rate headers
and MCG instance units, plus patch 0004's build/lookup changes. Inspection
of these four files at the same pinned archive found only includes and
instance macros, no independent licenses or additional dependencies. Their
kernel bodies are the already audited headers; the root MIT license and
core tier still apply. This adds no new license permission or upstream pin.

The next U7d slice adds the three unchanged `exl3_comp_unit_2_cb0.cu`,
`_3_cb0.cu` and `_4_cb0.cu` units with patch 0005's explicit codebook
lookup. Each contains only includes and the same instantiation macro;
all included headers were already retained and audited. No per-file
license overrides the root MIT notice. The codebook-0 GEMV instance is
K4 only, matching upstream; reconstruction and packed instances are K2/K3/K4.

The mul1 U7d slice adds the eight unchanged integer cb2 units K1..8
and the K1/K7 rate headers through patch 0006. Inspection of all ten files
from the hash-verified pinned archive found only includes and instantiation/
extern macros, with no per-file license. Their kernel include closure is the
already audited MIT set. GEMV is K2/K3/K4 only; packed GEMM, multi-GEMM and
both reconstruction forms cover K1..8. The [source record](experiments/m35-exl3-mul1/README.md)
records every added upstream file hash, the patch and prepared-tree digest.

The complete-integer U7d slice adds the remaining seven unchanged integer
compilation units (`exl3_comp_unit_{1,5,6,7,8}_cb0.cu` and `exl3_comp_unit_{1,7}_cb1.cu`)
through patch 0007. Inspection of all seven files from the hash-verified pinned
archive found only includes and instantiation macros, with no per-file license.
Their kernel include closure is the already audited MIT set. All 24 integer
`(codebook, k_bits)` variants across 3inst, MCG, and mul1 K1..8 are compiled
and instantiated for packed GEMM, multi-GEMM, and both reconstruction forms;
GEMV remains K2/K3/K4 for MCG/mul1 and K4 for 3inst. The [source record](experiments/m35-exl3-integer-complete/README.md)
records every added upstream file hash, the patch and prepared-tree digest (`7dc4d2cd8cc4b895da49ffd4ea7690bd7d32bf458a73c126bd304046fc48d9fe`).

- **What is compiled.** In CUDA profiles only:
  - upstream's compilation units for all three codebooks (mcg, 3inst, mul1) at
    K = 1 to 8, with unchanged upstream kernel bodies. They instantiate
    `exl3_gemm_kernel` and `exl3_mgemm_kernel` for FP16 and FP32 outputs
    at tile shapes 1 to 7 (since v1.6.6, slice D2: the 16-row shapes 1 to 4
    and the 32-, 48- and 64-row shapes 5 to 7), and their two-blocks-per-SM
    entry points `exl3_gemm_kernel_2cta` and `exl3_mgemm_kernel_2cta` at
    shapes 8 and 9 (patch 0018);
  - Llmpalooza's instance unit (`llmp/llmp_exl3_kernels.cu`, patches 0002/0004/0005/0006/0007,
    Apache-2.0; `MIT AND Apache-2.0` since patch 0012, whose
    `llmp_reconstruct_live_kernel` ports `reconstruct_batch_kernel`), which includes the GEMV kernel's header and the three
    sources patch 0003 reduces to their kernels, and instantiates what the
    native linear launches: both reconstruction kernels across all 24 integer
    variants, the 3inst K4 and MCG/mul1 K2/K3/K4 GEMV, three Hadamard variants, and `add.cu`'s kernels as that
    file defines them.

  The production runtime, tests and benchmarks link them in CUDA profiles.
  In every profile llmpalooza includes `exl3_devctx.cuh` for the device context's sizes.
- **What is kept.** Exactly the files those units include, and the root `LICENSE`;
  `archive.keep` in the source lock is the current inventory. A test follows the
  includes of the prepared tree and fails if `keep` holds more or less
  (`tools/tests/test_sources.py`).
- **What is not kept.** Everything else:
  - the Python package, `setup.py` and `ext.py`;
  - the ATen host wrappers that remain whole (`exl3_gemm.cu`, which
    carries a QTIP comment, `exl3_kernel_map.cu`, `exl3_devctx.cu`,
    `exl3_gemv.cu`, `hgemm.cu`) and the headers declaring them, and
    `bits_k.cuh`'s c10 include (patch 0009 keeps the header without it). Llmpalooza's launchers
    (`src/kernels/exl3/`) replace them; the GEMV choice is a recorded
    copy (`upstream_gemv.cc`, MIT AND Apache-2.0);
  - other codebooks and rates, upstream's half-integer GEMV instance unit
    (`exl3_gemv_half_inst.cu`; llmpalooza's instance unit instantiates the
    H1/H2/H3 GEMV from the kept header itself) and the int8 GEMV;
  - the MoE kernels other than the fused decode MoE below, and the
    MiaAI cooperative derivatives;
  - the quantizer and the calibration corpora.

**Per-file record.** Paths are under `exllamav3/exllamav3_ext/` except
`LICENSE`; the SHA-256 prefix is of the upstream bytes at v1.6.6 (`bd1f5191`,
slice D2), identical to the commit's Git blobs. No file carries a license or copyright line of its own:
all fall under the root MIT `LICENSE` (Copyright (c) 2025 Turboderp). None
cites QTIP or any other source; the only links are to NVIDIA's PTX
documentation.

| File | SHA-256 | Holds |
| --- | --- | --- |
| `LICENSE` | `27a32b6263fcd96c` | MIT, Copyright (c) 2025 Turboderp |
| `quant/comp_units/exl3_comp_unit_{4,5,6,8}_cb1.cu` | `d7b2bd80d427c6f0`, `07c53ef89d7c12a4`, `564e1a8847568bdf`, `44497b3d7f670d94` | One macro each, instantiating the tables of kernels for its rate and cb 1 |
| `quant/comp_units/exl3_comp_unit_{4,5,6,8}.cuh` | `313d479451fe5ecb`, `f377ef4dd47edca5`, `11497c8618830b9e`, `3354be2f6db645bf` | The tables' `extern` declarations |
| `quant/exl3_gemm_kernel.cuh` | `217880b27dfb4dee` | The GEMM and multi-GEMM kernels: input Hadamard, tile loop, grid syncs |
| `quant/exl3_gemm_inner.cuh` | `1e5c025c38a7565b` | The tiled main loop: pipelined loads, dequantization, MMA, split-K reduction. **Patched** (0001) |
| `quant/exl3_dq.cuh` | `4e48a37af4811e8e` | Trellis bit extraction and dequantization to MMA fragments |
| `quant/codebook.cuh` | `de6606f17b5d29d6` | The procedural codebooks (3INST, mcg, mul1) |
| `quant/hadamard_inner.cuh` | `8d8e437aced88735` | 128-point Hadamard transforms by warp shuffle, and activations |
| `quant/exl3_kernel_map.cuh` | `92da1c479a6f6f89` | Kernel signatures, the seven-shape table (nine since patch 0018) and table macros, `SMEM_MAX` and the shared-memory accounting `exl3_gemm_smem_bytes()`; host selector declarations |
| `quant/exl3_devctx.cuh` | `18eedddaa67b0260` | Lock-area and workspace sizes; the device-context class, declared only |
| `ptx.cuh` | `d78de9b9eb23442c` | Inline PTX for MMA, `ldmatrix`, `cp.async`, barriers; a group barrier on libcu++'s `cuda::atomic_ref` |
| `util.cuh` | `a16b8c0c897b96a1` | Half vector types and helpers; CUDA and cuBLAS error checks that raise Torch errors, with their `<c10/util/Exception.h>` include. **Patched** (0001): both removed |
| `util.h` | `ba89ac6793bf31cf` | Min/max and debug macros; TORCH_CHECK wrappers, unused |
| `compat.cuh` | `dd6038fa6eb8b28d` | `tanh` approximation |
| `arch.cuh` | `02de42ead5036b86` | Architecture feature macros (`EXL3_SM75`) and the compile-time shared-memory size (v1.6.6) |
| `ptx_portable.cuh` | `faf499c117d1d1f8` | Plain C++ forms of six integer PTX instructions, used only under `USE_ROCM` (v1.6.6) |
| `quant/exl3_gemv_kernel.cuh` | `3de98e1405b29eb7` | The small-m GEMV kernel (P3). Its header comment calls the structure "QTIP-style" and names QTIP's `inference.cu`: an implication, not a license statement (D-080) |
| `quant/reconstruct.cu` | `9dceb44b29d175fb` | The reconstruction kernels, rotated and with both Hadamard transforms (P3). **Patched** (0003): ATen wrappers and instance tables removed, two `register`s dropped |
| `quant/hadamard.cu` | `4dfd3dde14d5fafc` | The 128-point Hadamard kernels (P3). **Patched** (0003): ATen wrappers removed |
| `add.cu` | `7b9cf5572f6144ce` | Element-wise adds, `add_kernel_hhh` among them, and two MoE bias adds (P3). **Patched** (0003): ATen wrappers removed |
| `quant/exl3_moe_coop_kernel.cuh` | `bdd49840d121bc9d` | The fused decode MoE's rotation, gate/up and down kernels (D2f-2). **Patched** (0009): `slot_info` reads an fp32 weight |
| `quant/exl3_moe_coop.cuh` | `eb906f6e0fc45337` | `MoeCoopParams` and the counter-length helper (D2f-2). **Patched** (0009): ATen include and host declarations removed; int32/fp32 routing |
| `quant/bits_k.cuh` | `14f8c19d5edf0724` | A rate's integer and half-bit parts (D2f-2). **Patched** (0009): c10 include and `TORCH_CHECK` removed |
| `quant/comp_units/exl3_moe_coop_instances.cuh` | `945a795386fc75f0` | The fused MoE's instance macros (D2f-2) |
| `quant/comp_units/exl3_moe_coop_inst_{k1..k8,h1..h3}.cu` | `78185620f7c27b74`, `2fcda0a89a398241`, `d2c9fd62d6241e93`, `7143583a3cc25df4`, `5ce1f131b9582675`, `b921007dd1170557`, `15700f69c7203fc1`, `fbcbb51e858555c4`, `6d6300ffa1a9890f`, `47a2a20adf20ec09`, `1325b06405bd872d` | One instance macro each, for its rate (D2f-2) |
| `quant/exl3_moe_kernel.cuh` | `29f2825196ff90ef` | The fused prefill MoE kernel (F8b). **Patched** (0011): an expert above the temp buffers' rows runs in row windows instead of being skipped |
| `quant/exl3_moe_common.cuh` | `739a547d63b0e0bb` | The fused prefill MoE's parameter and helper definitions (F8b) |
| `quant/comp_units/exl3_moe_instances.cuh` | `c4336e8e9fd219fe` | The fused prefill MoE's instance macros (F8b) |
| `quant/comp_units/exl3_moe_inst_common.cuh` | `a601649364636c72` | The instance units' shared includes (F8b) |
| `quant/comp_units/exl3_moe_inst_k0_{n128_cb1,n128_cb2,n128_cb2_m32,n128_cb2_m64,n256_cb1,n256_cb2}.cu` | `ec0a5fd1e8dbf2a5`, `6d574d4c2b24e05b`, `e86b1754a4bfe5a9`, `758a3daa1bad513f`, `3e10090f4b8950cb`, `f309c05766c823c7` | The k0 instances, in that order (F8b) |
| `quant/comp_units/exl3_moe_inst_k{1..8}_{cb1,cb2,cb2_m32,cb2_m64}.cu` | `8a147f896a03c404`, `eaa36a1416e7e9da`, `2a4e8c0a3fe0b239`, `906559e25a0150c4`, `01ab747394e96e89`, `65bb1f585280edb4`, `7480bcfd356958bc`, `81cacf345b77e090`, `261e397d233eceb5`, `c9db5cf5274989f1`, `1feca4545093d27b`, `b4f09a8791ace7e7`, `aca48ab6aee3b554`, `cf68f7e210b956ad`, `7623cda191486ad8`, `bd0ed6b79ed5486f`, `d47280f18efdd046`, `39bb15967a3612a4`, `85842c7c608726ca`, `67cba878690c1fa2`, `de5afd852530d3a4`, `72f4509d53914df8`, `2f06d0a781493fd6`, `0e0876e3428f06fb`, `b01d9ea8e06d1e74`, `faf31a03ccc26305`, `e525bd7c77e45dfa`, `70328cb3ba106dbc`, `f8248025594eca2f`, `a71a43d27f557200`, `bf51c9f10716a818`, `2baf24a3a1c94407` | One instance each, rate-major, in that variant order (F8b) |
| `quant/comp_units/exl3_moe_inst_h{1..3}_{cb2,cb2_m32,cb2_m64}.cu` | `fe2cbd41a8b8d1d3`, `d8a75d00661607ef`, `ef86479fb35ce4a8`, `e8f2fa45a70bacd5`, `88a9c08f0d00a3f8`, `56028a1b54bd79c1`, `13adbb630dc02c75`, `6dfecffb67230fb3`, `45e917f702b412cf` | One instance each, rate-major, in that variant order (F8b) |

**Patches** (`third_party/patches/exllamav3/`, `MIT AND Apache-2.0` with
Turboderp's copyright for `0001`, `0003`, `0009`, and `0011` to `0036`, which
carry upstream context or port upstream host launchers/kernels; `Apache-2.0`
for `0002`, `0004` to `0008`, and `0010`, llmpalooza's own files):
- `0001` removes `util.cuh`'s `cuda_check`, `gpu_assert`,
  `cublas_check` and `cublas_assert`, which printed and called `exit()` at
  the earlier pin and at v1.6.6 raise a Torch error, with the
  `<c10/util/Exception.h>` include v1.6.6 added for them (D-066). They are inline code in a header, so a guard macro could not
  keep them out of a unit that includes it without the macro; a tooling
  test refuses any kept file that can end the process (host exits, aborts
  and asserts; device traps and asserts). It also drops a no-op `register` from four
  arrays in `exl3_gemm_inner.cuh`: NVCC rejects it with a Clang host compiler.
- `0002` adds `llmp/CMakeLists.txt`, llmpalooza's build of the units, and
  `llmp/llmp_exl3_kernels.cu` and `.h`, llmpalooza's instance unit and its
  lookups.
- `0003` (MIT AND Apache-2.0) reduces `quant/reconstruct.cu`,
  `quant/hadamard.cu` and `add.cu` to their kernels: it removes their ATen,
  c10 and PyTorch-API includes, their host wrappers (which use ATen tensors
  and PyTorch's stream and end the process on a CUDA error) and
  `reconstruct.cu`'s tables instantiating every rate and codebook, and drops
  two no-op `register`s. The kernels' text is unchanged.

At the earlier pin (`6b84a21`) every ExLlamaV3 function the build held had
SASS identical to its namesake in the P0 reference's NVCC 13.4.92
extension, the 27 the P3 per-linear sweep launches among them
([report](experiments/backend-proof-p3/README.md#sass)). At v1.6.6 the
functions common to both pins are compared with the previous build's in
[m35-d2-exllamav3](experiments/m35-d2-exllamav3/README.md).
`0008` (Apache-2.0) updates the build's comments for the seven-shape table.

**The fused decode MoE (slice D2f-2, 2026-11-14).** Patch `0009`
retains upstream's `quant/exl3_moe_coop_kernel.cuh`,
`quant/exl3_moe_coop.cuh`, `quant/bits_k.cuh`,
`quant/comp_units/exl3_moe_coop_instances.cuh` and the eleven unchanged
instance units `comp_units/exl3_moe_coop_inst_{k1..k8,h1..h3}.cu`, and
adds `llmp/llmp_exl3_moe.cu` (`MIT AND Apache-2.0`, Turboderp's copyright:
it ports `exl3_moe_coop_launch` from `quant/exl3_moe_coop.cu`, which stays
dropped with the other ATen host wrappers). This is the per-file audit the
gate above asked of the upstream cooperative files: none of the retained
files carries a license, copyright or SPDX line of its own, none names
another source (no QTIP or other third-party citation), and the kernel
includes only already kept headers (`util.h`, `util.cuh`, `compat.cuh`,
`exl3_gemv_kernel.cuh`, whose QTIP question D-080 closed, and
`hadamard_inner.cuh`); the 66-token Hadamard butterfly it shares with
`hadamard_inner.cuh` is the latter's (above). Root MIT applies, core
(D-091). The MiaAI cooperative derivatives keep their mixed provenance.

**The fused prefill MoE (slice F8b, 2026-11-18).** Patch `0011` retains
upstream's `quant/exl3_moe_kernel.cuh` (patched: an expert above the temp
buffers' rows runs in row windows instead of being skipped),
`quant/exl3_moe_common.cuh`, `quant/comp_units/exl3_moe_instances.cuh`,
`quant/comp_units/exl3_moe_inst_common.cuh` and the 47 unchanged instance
units `comp_units/exl3_moe_inst_*.cu`, and adds
`llmp/llmp_exl3_moe_fused.cu` (`MIT AND Apache-2.0`, Turboderp's copyright:
it ports `exl3_moe` and `exl3_moe_gather` from `quant/exl3_moe.cu`, which
stays dropped with the other ATen host wrappers). Per-file audit as for
D2f-2: none of the retained files carries a license, copyright or SPDX line
of its own or names another source; root MIT applies, core (D-091).

**Kernel optimization patches `0016` to `0036` (M3.7, M3.8 and the GLM-5.3
EXL3 waves; rechecked 2026-12-15).** Each is `MIT AND Apache-2.0` with
Turboderp's and llmpalooza's copyright lines in its `.license` sidecar, as
are the 14 files they add. They edit kept upstream files in place
(`exl3_gemm_kernel.cuh`, `exl3_gemm_inner.cuh`, `exl3_kernel_map.cuh`,
`exl3_gemv_kernel.cuh`, `hadamard_inner.cuh`, the decode and prefill MoE
kernels, their common headers and instance macros, and nine `exl3_moe_inst_*`
units), add the prompt MoE units under `llmp/` (patch 0025) and one file under
the upstream tree: `quant/exl3_gemv_128_pdl.cuh` (patch 0020, extended by
later ones), llmpalooza's PDL decode GEMV, tagged `MIT AND Apache-2.0` with
Turboderp's copyright because it builds on the kept GEMV and dequantization
code. It includes only kept headers (`ptx.cuh`, `exl3_dq.cuh`,
`exl3_gemv_kernel.cuh`, `hadamard_inner.cuh`) and `llmp/llmp_exl3_kernels.h`.
No added line names another source, license or copyright holder (no QTIP,
MiaAI or other citation), so `archive.keep` gains no upstream file and the
root MIT notice still covers the upstream text. The closure test counts files
a patch adds (`--- /dev/null`) as llmpalooza's own, not kept ones, requires
their SPDX tags (Turboderp's copyright for any under the upstream tree), holds
them to the no-exit rule, and holds their kernels, with the `_2cta` GEMM entry
points and `exl3_moe_coop_a_fused_kernel`, to `src/kernels/exl3/launch_contract.h`.

**v1.6.6 (slice D2, 2026-11-07).** The root `LICENSE` is byte-identical.
The kept closure gains `arch.cuh` and `ptx_portable.cuh` (turboderp,
`da7983b` to `d68e8fb`), which carry no license, copyright or SPDX line
and name no other source; root MIT applies. The new text in kept files is
ROCm dispatch under `USE_ROCM` (never defined by llmpalooza's build; the
ROCm headers it names are not kept, and `tools/tests/test_sources.py`
skips only those two includes inside such branches), Turing fallbacks under
`EXL3_SM75`, the shared-memory accounting and the three row-tile shapes.
The QTIP token-run comparison above was made at the earlier pin and was
not repeated; at v1.6.6 only `quant/exl3_gemv_kernel.cuh` names QTIP, as
before.

**Comparison with QTIP and the GEMV kernel.** A token-run comparison (C
tokens, comments removed) set every kept file against QTIP's kernel sources
at `e90c6688` (`qtip-kernels/src/`: `inference.cu`, `inference.h`,
`qtip_torch.cu`, `test.cu`, `wrapper.cpp`) and against the pinned
`exl3_gemv_kernel.cuh` and `exl3_moe_coop_kernel.cuh`:
- **QTIP.** No shared run is longer than 11 tokens (include lists, loop
  headers, `asm volatile` operand lists), except one: `util.cuh`'s
  `gpu_assert` shares 32 tokens with QTIP's `gpuAssert` in `inference.h`.
  Both copy the common CUDA error-check idiom posted on Stack Overflow.
  Patch 0001 removes it. The four files P3 added, patched, share at most
  10 tokens with any QTIP source (an include list or a loop header; the
  GEMV kernel at most 7, a `reinterpret_cast`).
- **The GEMV kernel.** `exl3_gemm_kernel.cuh` shares a 103-token input
  Hadamard prologue with it, `exl3_dq.cuh` 91 tokens of bit extraction and
  `codebook.cuh` 62 tokens of mcg decoding. Upstream's history gives the
  direction:
  - each run is already in the kept file's version before the GEMV
    kernel's: the prologue at `df1a9690` (2026-05-01), the others at
    `0f2da5d6` (2025-10-12);
  - the GEMV kernel arrived at `377c8423` (2025-10-22) and was rewritten
    at `485fa6c0` (2026-07-08), and neither commit changed a file of the
    GEMM units;
  - two later commits changed both: `405028b7` added a missing `break;` to
    `hadamard_inner.cuh`, and `07b8a2e0` added half-integer rates to every
    kernel. Neither carries GEMV code into a GEMM unit's file.

  So the GEMV kernel reuses the GEMM kernels' code, not the reverse. None
  of the GEMM units' files follows the GEMV kernel's body. (The GEMV
  kernel itself is kept since P3; this comparison was made for the P1
  audit, before it was.)
- **The gated MoE kernel.** `exl3_moe_coop_kernel.cuh`, which includes
  the GEMV kernel, shares a 66-token Hadamard butterfly with
  `hadamard_inner.cuh`. The run is already in `hadamard_inner.cuh` before
  the MoE kernel arrived (`58d4d73`, 2026-09-13). The only commit that
  changed the MoE kernel and a kept file is `07b8a2e0` above, which leaves
  `hadamard_inner.cuh` alone.

That is an observation, not the structural comparison the GEMV gate
asked for, and not a finding that EXL3's format or GEMM owe nothing to
QTIP's ideas. Ideas are not what D-017 audits; incorporated code is.

**Platform code the kernels reach.** Through NVCC: CUDA's `cuda_fp16.h`,
`cuda_bf16.h`, `cooperative_groups.h` and `cublas_v2.h` (declarations only;
nothing links cuBLAS). `ptx.cuh` also includes libcu++'s `<cuda/atomic>`
directly, and the multi-GEMM kernel's group barrier compiles its
`cuda::atomic_ref` into device code. libcu++ is CCCL, recorded as platform
code under Apache-2.0 WITH LLVM-exception; decision 5 above covers it,
reached through CUDA headers or included directly (D-080).

**Obligations.** The production binary carries ExLlamaV3's root MIT text
and Turboderp copyright in generated third-party notices. The unchanged lock's
`notices` and `use: product` include it in the package closure. The copied
GEMV host selector and reviewed patches retain their MIT AND Apache-2.0 tags
and upstream copyright. No source offer is owed. The independent CPU reference
library remains test/fuzz-only; its own copied code retains its MIT attribution.

**The owner's answers** (2026-09-27, D-080: "It all sounds fine and
permissive with no viral code issues"):
1. This audit (the per-file record and the comparisons above) clears the
   GEMM kernels for the core; no structural comparison with QTIP is needed.
2. Decision 5's CCCL classification also covers libcu++ included directly
   by incorporated code, as `ptx.cuh` does: permissive either way.

## Reference instrumentation

The [fused-routes experiment](experiments/fused-routes/README.md) reads MoE
routes from the unmodified pinned llama.cpp image with llmpalooza-authored
Apache-2.0 harness code. It retains `route-outputs.patch`, a rejected
libllama change with MIT upstream context and The ggml authors' notice in
`UPSTREAM-NOTICE.txt`, only to reproduce a negative result. The runner does
not build it, and nothing from it enters llmpalooza.

## Additional reference candidates

The [Qwen-Image GGUF study](experiments/image-gguf/README.md) runs
stable-diffusion.cpp and its patched GGML fork (both MIT) as external
reference tools built from pinned sources; the GGUFs and Comfy-Org files
remain under the Qwen Research License, like the BF16 study. The
[MiMo reference](experiments/mimo-reference/README.md) uses the MIT-declared
checkpoint, the pinned SGLang (Apache-2.0) image and hash-pinned `torchcodec`
0.16.0 (BSD-3-Clause, Meta), plus one audited checkpoint configuration file
executed for config parsing only. The AGPL-3.0 MiaAI MiMo recipe was read as
documentation; none of its code or patches ran or entered this repository.
No weights are redistributed, and neither study clears a container's full
component closure or approves any of these for llmpalooza's core.

## Fast-swap models and baselines (M3, M4)

D-087's models and baselines. M3's are pinned and audited below (checked
**2026-09-28**); see the [M4 archive](#m4-archived-checkpoints) for later weight pins.
"Cleared" means confirmed from the license texts themselves; a declared
license is recorded as declared, and D-080's rule separates a project's
own code from included files that state a different license for
themselves. Nothing here is incorporated into llmpalooza: running a recipe
or engine as a baseline incorporates nothing, and any reuse of code is a
later decision with its own per-file record.

**Model weights are informational (owner, 2026-09-28; D-087).** Llmpalooza
never distributes model weights: users supply checkpoints, and artifacts
are made locally from them. A weight license therefore blocks no import,
execution, baseline or support; the rows below record it for information,
and the support matrix may note it for users. Code licenses (kernels,
runtimes, and scripts or recipes we incorporate or run) still follow
D-002, D-017, D-080 and D-091.

### M3 pins

Every file's size and SHA-256 (the LFS digest, or the hash of the bytes
for small files, with their Git blob) and the engines' digests are in
[experiments/fast-swap/pins.json](experiments/fast-swap/pins.json),
resolved from the Hugging Face, GitHub and registry APIs on 2026-09-28.

| Item | Pin | License (weights: informational) |
| --- | --- | --- |
| DeepSeek V4 Flash 0731 GGUF, UD-Q2_K_XL, 3 shards (96,832,508,352 B) and the DSpark drafter `dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf` (10,896,057,440 B) | `unsloth/DeepSeek-V4-Flash-0731-GGUF@fbbb5b93fb787c21338159b0af3318bb3f4d9768`; base `deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b` | Card MIT; the base's `LICENSE` is the MIT text, SHA-256 `f2c6c602…`, the same bytes as V4 Flash's in `full-pins.json`. Replaces `e3aa0d6a`, which stays on the Sparks |
| Qwen3.8 Flash Next NVFP4, 34 shards plus index, scales and tokenizer (105,935,742,983 B) | `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6c14c6c9442ef83e8f05b5a3c39304f69` | Card `apache-2.0`. Its README says it is a mirror of `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (card `other`; head `7c4f1bc1` on 2026-09-28), not Mia's quantization. The base `Qwen/Qwen3.8-Flash-Next@de4b8e4d` is under the Qwen Community License 1.0 (`a0dc4225…`); the base's terms are expected to govern (not a legal finding). The repo has no license file |
| Qwen-Image-2.1, BF16 diffusers pipeline (33,131,614,782 B) | `Qwen/Qwen-Image-2.1@790c92633540aa0cb11d9abf19eb46d861714758`, the revision the [BF16 study](experiments/image-reference/README.md) pinned and still the head | Qwen Research License (`LICENSE`, `8dc973f0…`), non-commercial research and evaluation |
| TensorFold's checkpoint, MLX affine 4-bit, group size 32 (`config.json`), with its MTP layer (113,233,046,214 B) | `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa8066e3be900a0d148d0f5a2f4eb1cf6534` | `LICENSE` is the Qwen Community License 1.0, byte-identical to the base's (`a0dc4225…`) |
| MiaAI single-Spark recipe | `MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark@b8439110eec0230facbe4ddf0dffe01b8f769be0` (main on 2026-09-28) | AGPL-3.0-or-later ([below](#miaai-single-spark-recipe)) |
| Mia fast-start reference: PLE override patch and `instanttensor` 0.2.0 | [Launcher and payload pin](experiments/fast-swap/mia-launch.json); base recipe unchanged | Recipe patch AGPL-3.0-or-later (sidecar and license text retained); installed loader METADATA declares Apache-2.0. External measurement dependency only; no llmpalooza execution/runtime linkage |
| Its default engine | `vllm/vllm-openai:qwen38-flash-next`, index `sha256:fc120ece…`, arm64 `sha256:3b0e188f…`; built 2026-08-26 as a local build (its labels give no vLLM commit); FlashInfer 0.6.17, CUDA 13.0.1, NCCL 2.30.7 | vLLM Apache-2.0; the image's full closure is not audited |
| Its opt-in lane (`start-v030.sh`) | `vllm/vllm-openai:v0.30.0`, index `sha256:8a69ffad…`, arm64 `sha256:4864d466…`; vLLM `ced6857a` (tag v0.30.0); FlashInfer 0.6.18.post1, CUTLASS v4.7.1, CUDA 13.0.2. It serves `nvidia/Qwen3.8-Flash-Next-NVFP4`, not pinned: only if this lane becomes a baseline | As above |
| TensorFold | `ashhart/TensorFold@71377a5373ed7b394f1b480ba2a6a3986b03af1c` (0.3.6.2, main on 2026-09-28; moved from `beddbb7b`, 0.3.5.1, the same day); runs in `nvcr.io/nvidia/pytorch:26.07-py3`, index `sha256:2140e699…` | MIT ([below](#tensorfold)) |
| llama.cpp, the GGUF oracle | `b29c606e` (build 10964), the source lock's pin and M0's image `ghcr.io/ggml-org/llama.cpp@sha256:837fc732…`. It has `deepseek4`, `dflash` (DSpark) and `qwen4exp`; the drafter's card needs b10269 or newer | MIT (recorded under the first dense slice) |

vLLM or SGLang as DeepSeek's cross-quantization comparator is not pinned:
Mia's recipe uses only vLLM, and the SGLang image on the Sparks
(`lmsysorg/sglang@sha256:9e1fb4c3…`) is the MiMo reference's. That choice
waits for the baselines item.

### MiaAI single-Spark recipe

Pinned at `b8439110`: **70 tracked files** (79 tree entries with the 9
directories; the 2026-09-27 survey's "93" is not reproduced at this
commit). The root `LICENSE` is the AGPL-3.0 text, byte-identical to
gnu.org's `agpl-3.0.txt` (SHA-256 `0d96a4ff…`); the README grants
"AGPL-3.0-or-later" and says the license covers the repository's files but
not vLLM, the container image or the checkpoints they act on. Every path:

| Paths | Declaration |
| --- | --- |
| `LICENSE` | The AGPL-3.0 text |
| `download.sh`, `start.sh`, `stop.sh`; `bench/mixed.py`, `bench/structured.py`, `bench/sweep.py`; `files/build_draft_vocab.py`, `files/build_ple_packed_table.py`, `files/memwatch.sh`; `scripts/alert.sh`, `health-probe.sh`, `heartbeat.sh`, `launch-lane.sh`, `maintenance-relaunch.sh`, `memwatch-rotate.sh`, `smoke-test.sh`, `start-memwatch.sh`, `supervise.sh`; `systemd/qwen38-flash-heartbeat.timer`, `qwen38-flash-maintenance.service`, `qwen38-flash-maintenance.timer`, `qwen38-flash-supervisor-failure@.service`, `qwen38-flash-supervisor.service` (23) | an SPDX tag for `AGPL-3.0-or-later` in the file, most with "Copyright (C) 2026 MiaAI Lab" |
| The patch generators `files/patch_block_drop.py`, `patch_determinism.py`, `patch_modelopt_mxfp8.py`, `patch_mtp_draft_vocab.py`, `patch_mtp_draft_vocab_v030.py`, `patch_ple_layer.py`, `patch_ple_mmap_v030.py`, `patch_ple_offload.py`, `patch_qsa_fp8_kv.py`, `patch_qsa_fp8_kv_v030.py` (10) | The same AGPL-3.0-or-later header. They hold vLLM source fragments as the old side of old-to-new replacement pairs, and at run time write modified copies of files `start.sh` extracts from the image; per the README those copies keep vLLM's Apache-2.0 headers. `patch_qsa_fp8_kv.py` credits its FP8-KV approach to `lancelind/qwen3.8-Flash-DGX` (Apache-2.0) as "reimplemented"; that project was not compared. What they generate is a combined work, not audited |
| `start-v030.sh`, `files/mtp_block.py`, `files/build_draft_vocab_extend.py`, `bench/audit-spanish.py`, `bench/structured-protocol.py`, `bench/verify-smoke.py`, and the 10 files in `tests/` (16) | No notice in the file; the repository default, AGPL-3.0-or-later |
| `README.md`, `CHANGELOG.md`, the 5 files in `docs/`, the 6 in `.github/`, `.env.sample`, `.gitignore`, `files/sysctl-spark3.conf`, `files/draft_vocab_en_code_47k.txt`, `files/draft_vocab_es_en_code_65k.txt` (18) | No notice; the repository default. The draft vocabularies are token-ID lists |
| `files/chat-template/chat_template.jinja` | No notice in the file. `.env.sample` and `.gitignore` name it froggeric's v22.5 template (`hf.co/froggeric/Qwen-Fixed-Chat-Templates`), Apache-2.0: a declaration by reference, not a statement in the file. Used only when `CHAT_TEMPLATE` is set; the default is the checkpoint's own template |
| `files/smoke-vision-fixture.jpeg` | No license; a screenshot of the model's release-countdown page, used by `smoke-test.sh` |

**Disposition** (owner, 2026-09-28): the scripts may be **run unmodified
as a baseline recipe**. Running them locally conveys nothing and
incorporates nothing into llmpalooza; the AGPL's section 13 applies to a
modified version offered over a network, which a local benchmark of the
unmodified recipe is not. No file here is a candidate for llmpalooza's code;
any later reuse starts from vLLM's or another upstream's own sources.

### TensorFold

Pinned at `71377a53` (0.3.6.2): 540 tracked files, 58 commits after the
first pin `beddbb7b` (0.3.5.1, 371 files), with commits by ten outside
contributors besides the author and no separate terms stated for them. The root `LICENSE`
is the MIT text, "Copyright (c) 2026 TensorFold contributors", unchanged
(SHA-256 `be6a9ee4…`), and `pyproject.toml` declares MIT. No file carries
an SPDX tag; five EXL3 files name ExLlamaV3 in their first line (below).
`THIRD_PARTY_NOTICES.md` names what is adapted or vendored and, since
0.3.6, carries the MIT permission text; `LICENSES/Apache-2.0.txt` ships the
Apache text (unchanged):

| Paths | Declaration |
| --- | --- |
| `src/tensorfold/drafters/vendor/z_lab_dflash/model_mlx.py` | Vendored unmodified from `z-lab/dflash`, MIT, Copyright (c) 2026 Z Lab: stated in its directory's `README.md` and the notices, not in the file. Unchanged since `beddbb7b` |
| The n-gram ID helpers in `src/tensorfold/families/qwen4_exp/model.py` and `cuda/ngram.py` | Translated from transformers' `modeling_qwen4_exp.py`, Apache-2.0, Copyright 2026 The Qwen Team and The HuggingFace Inc. team (per the notices) |
| `src/tensorfold/kernels/qwen/dense/v1/lane_gdn.py`, `lane_tree.py` | Adapt mlx-lm's `qwen3_5` and `gated_delta` math, MIT, Apple (per the notices) |
| EXL3 (new since `beddbb7b`): the shared module `src/tensorfold/cuda/exl3/` (15 files: trellis decoders, the row-invariant linear, grouped experts), GLM's `families/glm5_next/cuda/exl3.{py,cu}`, `exl3_mm.py`, and the Qwen loaders `families/qwen3_5/cuda/exl3_load.py`, `families/qwen4_exp/cuda/exl3.py` | Read ExLlamaV3's EXL3 format (trellis layout and bitstream, the 3inst, mcg and mul1 codebooks, fragment order, the n-gram row codec), MIT, Copyright (c) 2025 Turboderp. The notices call them "separate implementations, checked bit for bit against ExLlamaV3's dequantization"; `exl3/decode.cuh`, `exl3/experts_grouped.cuh`, `exl3/format.py`, `glm5_next/cuda/exl3.cu` and `exl3.py` say "after ExLlamaV3" with that notice in their first lines |
| `src/tensorfold/families/qwen4_exp/cuda/kvcache.py`, `kvquant.py` (new) | The int8 and int4 KV caches follow ExLlamaV3's `-cq 8` / `-cq 4` scheme (MIT, Turboderp); per the notices the quantizer and dequant are TensorFold's own code |
| GLM on Apple Silicon (new; Metal, not the CUDA path): `families/glm5_next/` MLX engine, `kernels/glm/flash/v1/` | Per the notices: follows mlx-vlm's `glm5_next` (PR #2030) as vendored by oMLX (Apache-2.0), "nothing imported"; `kda.py` and `sparse_attention.py` ported from mlx-vlm PRs #2105 and #2245 (MIT, Copyright (c) 2025 Prince Canuma); the hyper-connection kernel repeats mlx-vlm's `deepseek_v4` one (MIT, Copyright (c) 2026 Apple Inc.); row kernels repeat MLX 0.32's arithmetic (MIT, Apple) |
| Everything else | TensorFold's MIT. The notices say the CUDA DeltaNet kernel follows flash-linear-attention's numerics and the NCCL wrapper vLLM's stream convention, "without copying"; the GLM engine follows Mia's recipe "without including recipe code". The Mac-only `ssd` extra builds a small MLX extension with nanobind 2.15.0 (not on the CUDA path) |

**Status: cleared** to run as a baseline (at `beddbb7b`; the terms at
`71377a53` are the same MIT, so the owner's clearance is carried, not
re-granted), and its own code is core-eligible (MIT) if ever ported, with
the Apache-2.0 and MIT notices above kept for the files they cover. A port
of the EXL3 or KV-cache code would keep ExLlamaV3's MIT notice (Turboderp)
beside TensorFold's; a port of the Metal GLM kernels, mlx-vlm's and
Apple's. Its runtime (PyTorch, Triton) comes
from NVIDIA's container and is not audited. Its Qwen3.8 Flash Next family
reads groups of 32 (`families/qwen4_exp/cuda/qmm.py`), matching the
checkpoint; the 64 in [tensorfold-assessment.md](tensorfold-assessment.md)
is the dense Qwen3.8-27B family's.

### Mia's NVFP4 and MXFP8 path: vLLM, FlashInfer and CUTLASS

Identified at the v0.30 lane's pins (vLLM `ced6857a`, FlashInfer v0.6.17
`a0a6b019` and v0.6.18.post1 `8bc3b578`, CUTLASS v4.7.1 `cb424739`). The
default image, pulled on 2026-09-28, reports vLLM `0.1.dev20073+g8e685d198`
(commit `8e685d198`, abbreviated; not audited at that commit). Its engine
log on the GB10 selects vLLM's Marlin weight-only kernel for the NVFP4
linear layers (`MarlinNvFp4LinearKernel`; the drafter's MoE also uses
Marlin), FlashInfer's CUTLASS kernels for the MXFP8 linear layers and the
routed-expert NVFP4 MoE, and Triton/FLA and CUDA Gated DeltaNet kernels
([baselines](experiments/fast-swap/baselines.md#qwen38-flash-next-mias-vllm-nvfp4)).
Marlin's license is not recorded here yet. No reuse decision is made here.

| Part | What it does | License, as found |
| --- | --- | --- |
| vLLM `model_executor/layers/quantization/modelopt.py` | ModelOpt NVFP4, MXFP8 and mixed-precision configs; Mia's `patch_modelopt_mxfp8.py` patches it | Apache-2.0 (SPDX header, "Copyright contributors to the vLLM project"; root `LICENSE` the Apache text) |
| vLLM `model_executor/kernels/linear/{nvfp4,mxfp8}/` | The linear-kernel choice, in priority order on CUDA. MXFP8: FlashInfer CuTe-DSL, FlashInfer CUTLASS, Marlin, B12X, emulation, Humming, FlashInfer TRT-LLM. NVFP4: FlashInfer CuTe-DSL, FlashInfer CUTLASS, FlashInfer B12X, vLLM CUTLASS, then weight-only and fallbacks | Apache-2.0, as above |
| vLLM `model_executor/layers/fused_moe/oracle/nvfp4.py`, `experts/flashinfer_cutlass_moe.py` | NVFP4 routed experts through FlashInfer's CUTLASS fused MoE. The default lane always mounts Mia's copy of this file (its determinism patch), so it is very likely that lane's MoE backend; the engine log confirms it | Apache-2.0, as above |
| vLLM `csrc/libtorch_stable/quantization/fp4/` | vLLM's NVFP4 activation quantization and CUTLASS GEMMs, `nvfp4_scaled_mm_sm120_kernels.cu` among them | Apache-2.0: 9 files "Copyright (c) 2025, NVIDIA CORPORATION" with the Apache notice, 2 MXFP4 files vLLM's SPDX header |
| FlashInfer `csrc/fused_moe/cutlass_backend/`, `csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/`, `csrc/cute_sm120_mxfp8_groupwise/` (97 files) | The CUTLASS fused MoE and FP4 GEMMs, from TensorRT-LLM, and an sm_120 MXFP8 groupwise GEMM | Apache-2.0 notices, NVIDIA or FlashInfer team copyright. Root `LICENSE` Apache-2.0; `NOTICE` names NVIDIA and the FlashInfer community; `licenses/` holds CUTLASS's BSD-3-Clause, FlashAttention-3's, fmt's and spdlog's texts |
| FlashInfer `flashinfer/gemm/kernels/` CuTe-DSL kernels, `dense_blockscaled_gemm_sm120_b12x.py` among them | Block-scaled FP4 and FP8 GEMMs written in CUTLASS's Python DSL | BSD-3-Clause SPDX headers (NVIDIA); three cuTile files MIT. They compile through `nvidia-cutlass-dsl` 4.7.1, whose wheel is under NVIDIA's proprietary CUTLASS Python DSL license (PyPI "Other/Proprietary License"; [terms](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html)). Those terms are proprietary, not permissive, so reusing a CuTe-DSL kernel would need a decision (D-091) |
| CUTLASS C++ (vLLM fetches v4.7.1; FlashInfer's submodule `b46b16d0`) | Templates under both | BSD-3-Clause. Llmpalooza's source lock pins v4.9.0's headers (v4.8.1 until 2026-12-07; v4.7.1 until D1, 2026-11-07) for its own grouped and MXFP8 GEMMs ([above](#what-builds-llmpalooza)) |
| `humming-kernels` 0.1.12, the `b12x` extra | Other vLLM candidates | PyPI declares no license for `humming-kernels`; `b12x` not checked. Unknown until needed |
| Humming `v0.1.21.post1` (`vllm-project/humming@4d4bbbf72f855c312cf46f848ae736ddbb289918`; previously `3f2fa22`, screened at `5b500b4`) | Pinned in `third_party/sources.lock.json` for M3.5 sm_121a screening harness (`benchmarks/humming_screen_kernels.cu`, D-085). Kept tree is Apache-2.0 (`LICENSE` and headers under `humming/include/humming`), compiled only into `llmp_humming_screen` (`use: test`) | Apache-2.0 ("Copyright (c) 2026, The vLLM team") |

### M4 archived checkpoints

Checked 2026-12-24 (retrieval additions 2026-12-25) against the archived model cards, licenses and notices
under `/mnt/llm/checkpoints/hf`. These records cover weights for local use
and benchmarking (D-087). Recipe and kernel provenance is separate.

| Repository and revision | Archived evidence |
| --- | --- |
| `google/siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` | Card declares Apache-2.0 |
| `vidore/colqwen2.5-base@92908120384b7a2110c5beda3ab29cbdb2c08e49` | Card declares Apache-2.0 and identifies Qwen/Qwen2.5-VL-3B-Instruct as its base |
| `vidore/colqwen2.5-v0.2@dcbe8d9cede518bce830488364ba0e40c873645b` | Card declares MIT for the adapter. Its `adapter_config.json` requires the separate ViDoRe base above. Archived `README.md:157` states that the Qwen2.5-VL backbone is under the Qwen RESEARCH LICENSE AGREEMENT, conflicting with the base card’s Apache-2.0 tag. D-087 permits testing without resolving redistribution rights. |
| `Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw@d07468e7` | MIT, © 2026 Z.AI Co., Ltd |
| `incoai/GLM-5.3-Flash-DFlash2@bf582e4e` | Card declares CC BY-NC-ND 4.0. The 2026-11-10 comparison recorded byte-identical weights at `6cc6c481`, with only the card changed to Apache-2.0. The owner allowed artifact and benchmark use on 2026-09-28. |
| `nvidia/GLM-5.3-Flash-NVFP4@da920bb0` | MIT on the card |
| `local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD@dec48abd` | `LicenseRef-LIL-1.0`, © 2026 Local Inference Lab, Inc., plus upstream MIT |
| `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP@76add2a3` | MIT, © 2026 Z.AI Co., Ltd |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf39` | MIT, © 2023 DeepSeek |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaa` | MIT, © 2023 DeepSeek |
| `unsloth/DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef` | MIT on the card |

The earlier M4 baseline used `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw@64ba41b6`
(MIT). The 1214 revision above is a separate checkpoint.

The LIL archive's `LICENSE` and `NOTICE` permit evaluation and copies on
storage under our control. Do not reupload the work or substantially similar
copies (including conversions) without authorization. Link to the original
location. Covered project pages, including READMEs and model cards for a
project that runs the work, must begin with the attribution supplied in
`NOTICE`. Preserve notices, identifying marks and upstream terms. Breach
terminates the license. The earlier MIT-only revisions identified in
`NOTICE` do not include this pin.

### Still owed

| Item | Found | To do |
| --- | --- | --- |
| Qwen3.8 Dual repository | Our pin `d2f54b78` (below); HEAD `2c86a1d0` | Re-audit only if its configuration becomes a baseline |
| `MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks` (M4) | Recipe pinned below at `c1b7d4c9`, archived weights listed above | Re-audit the recipe if the baseline moves to `943912cd` or later |
| Kernels from Mia's recipes (M4) | E3 fat-expert and cooperative MoE: AGPL or mixed provenance (below) | Under D-080 once copyleft is confirmed; mixed provenance blocks until clarified |
| Wider GGML closure (M3) | llama.cpp MIT at the locked pin; widened for DeepSeek V4 Flash and Qwen3.8 Flash on 2026-09-28: the added ggml-cuda units carry no header of their own, and cite only upstream PRs, CCCL issues and the stream-k paper (arXiv 2301.03598) by reference | Done for these models' operations (lock `license.scope`), the NVFP4 MMQ instance unit Qwen3.8's A/B chose included; audit again for the image pipeline's operations. CUTLASS 4.7.1's headers became a lock component of their own for Qwen3.8's prefill ([above](#what-builds-llmpalooza)) |
| stable-diffusion.cpp graph code (M3) | MIT at `c92d73c4`; its GGML fork's patches are separate | Audit the ported code; audit the fork's patches before any is used |

## M3.10 entry checkpoint license audit (D-002, D-009, D-087)

Checked **2026-12-10** against the archived checkpoints under
`/mnt/llm/checkpoints/hf/` (`llmp-archive.json`, `README.md` frontmatter and
license sections, and every `LICENSE`, `LICENSE.txt` and `NOTICE.txt` file
present) for the 38-checkpoint M3.10 text LLM and drafter fleet in
[plan.md](plan.md).

Under D-087 ([above](#fast-swap-models-and-baselines-m3-m4)), model weight
licenses are recorded for information and block no import, execution, baseline
or support: llmpalooza never distributes weights. Under D-009, llmpalooza's
native importer reads weights and metadata only and never executes or
incorporates checkpoint Python files (`*.py`, present in four repos noted
below).

- **Already audited (1):** `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4@925d7be6c14c6c9442ef83e8f05b5a3c39304f69`
  is recorded in [M3 pins](#m3-pins); re-verified on 2026-12-10 (card
  `apache-2.0`, README states it is a mirror of
  `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`, base
  `Qwen/Qwen3.8-Flash-Next` under Qwen Community License 1.0, no local license
  file).
- **Newly audited (37):** 27 declare `hub.license=apache-2.0` and 10 declare
  `hub.license=other` (`lfm1.0` ×2, `openmdw-1.1` ×6,
  `nvidia-nemotron-open-model-license` ×1, `apache-license-2.0` ×1). All 37 are
  ungated (`hub.gated=false`).

Notable terms and caveats across the 37 newly audited checkpoints:

- **LFM Open License v1.0 (`lfm1.0`, 2 repos):** Apache-2.0-style license by
  Liquid AI, Inc. with a **Section 5 Commercial Use Limitation** capping
  commercial use at under USD 10 million annual revenue (qualified non-profit
  organizations exempt for non-commercial/research use). Both repos ship
  `LICENSE`; `4d28ca14…` (GGUF) and `9953509c…` (DSpark) differ by two blank
  lines only.
- **OpenMDW-1.1 (`openmdw-1.1`, 6 repos):** permissive model license
  (`https://openmdw.ai/license/1-1/`): retain the agreement and notices on
  redistribution, defensive patent/copyright termination, no restrictions on
  outputs, user responsible for clearing third-party rights. Four repos ship
  `LICENSE` locally (`8a0c5e23…` on both Bolt LiLiCorr repos and Lightning
  DSpark; `d7c8a9e5…` on Lightning NVFP4 adds a one-line NVIDIA 2026 copyright
  header and trailing newline).
- **NVIDIA Nemotron Open Model License (1 repo):**
  `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` links the external NVIDIA
  Nemotron Open Model License (`nvidia.com`) with no local `LICENSE` file; its
  README notes separate NVIDIA Software License Agreement / AI Product-Specific
  Terms only when used via NIM (llmpalooza does not use NIM).
- **Ternary Bonsai (`prism-ml/Ternary-Bonsai-27B-gguf`):** ships Apache-2.0
  `LICENSE.txt` (`69849221…`) and `NOTICE.txt` (`cef33f95…`, Copyright
  2026-present Prism ML, Inc., requested attribution `"Created using Bonsai by
  Prism ML."`, built from `Qwen/Qwen3.6-27B`, Copyright 2026 Alibaba Cloud,
  Apache-2.0).
- **Gemma 4 fleet (10 repos):** all 10 declare Apache-2.0 (`nvidia/Gemma-4-31B-IT-NVFP4`
  tags `hub.license=other` with `license_name=apache-license-2.0`; the other 9
  tag `hub.license=apache-2.0`), with no local license file. Both
  `nvidia/Gemma-4-*-NVFP4` cards link `https://ai.google.dev/gemma/apache_2`;
  all 8 `google/gemma-4-*` and `unsloth/gemma-4-*` cards link
  `https://ai.google.dev/gemma/docs/gemma_4_license`.
- **Checkpoint Python files (4 repos, never executed under D-009):**
  `ibm-granite/granite-4.2-8b-GGUF` (1 parser file),
  `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` (12 files),
  `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` (4 files), and
  `RadixArk/Qwen4-35B-A3B-NVFP4` (6 tokenizer/detector/test files). None are
  executed or incorporated by llmpalooza.

| Checkpoint (`repo@commit`) | Hub license (`license_name`) | Local license / notice files | Notes (base model, link, caveats) |
| --- | --- | --- | --- |
| `LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831707011e64d70b2ebd8462ba08d608434` | `other` (`lfm1.0`) | `LICENSE` (`4d28ca14…`, 10,574 B) | LFM Open License v1.0 (Section 5: commercial use < USD 10M revenue); base `LiquidAI/LFM2.5-8B-A1B` |
| `LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF@7ba04ee5ff05a4baf2681fe5ddda6d736581ccdf` | `other` (`lfm1.0`) | `LICENSE` (`9953509c…`, 10,572 B) | LFM Open License v1.0 (same text as above, −2 blank lines); base `LiquidAI/LFM2.5-8B-A1B-DSpark` |
| `openbmb/MiniCPM5-2B-GGUF@8ad02b786ab81e33d465e1c80562640c55ab2877` | `apache-2.0` | none | README links `OpenBMB/MiniCPM` Apache-2.0 `LICENSE` |
| `magnitudedev/MiniCPM5-2B-DSpark-GGUF@fbc306afa97f19283820af3089f9306f7b2051cb` | `apache-2.0` | none | Base `openbmb/MiniCPM5-2B-DSpark-GGUF` |
| `openbmb/MiniCPM5-15B-A2.5B-GGUF@9f0e57b2c67d789c4d746ea10090653fa37886c9` | `apache-2.0` | none | README links `OpenBMB/MiniCPM` Apache-2.0 `LICENSE` |
| `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF@fbb7871fae0a29ca526185497e6aafe15e024e99` | `apache-2.0` | none | README links `OpenBMB/MiniCPM` Apache-2.0 `LICENSE` |
| `ibm-granite/granite-4.2-8b-GGUF@40810e10af3567962da08f06a982d795f4238bd5` | `apache-2.0` | none | Base `ibm-granite/granite-4.2-8b`; ships `granite_thinking_parser.py` (not executed, D-009) |
| `mistralai/Mistral-Small-4-119B-2603-NVFP4@084d6258f872f17ebb2e0cd77bed0f1d5c1c1a73` | `apache-2.0` | none | Base `mistralai/Mistral-Small-4-119B-2603` |
| `mistralai/Mistral-Small-4-119B-2603-eagle@9a8ea22dca0161ff7af7879f4a0000f65314797d` | `apache-2.0` | none | Base `mistralai/Mistral-Small-4-119B-2603` (EAGLE drafter) |
| `unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff` | `apache-2.0` | none | Base `mistralai/Mistral-Small-4-119B-2603` |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB@c6cc2e8ffa353403213d6b9b18aaf8eb684d705a` | `other` (`openmdw-1.1`) | none | Link `https://openmdw.ai/license/1-1/`; base `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`; ships 12 `.py` files (not executed, D-009) |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF@e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246` | `other` (`openmdw-1.1`) | none | Link `https://openmdw.ai/license/1-1/`; base `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr@abd478065678ee83a93821c4b3f512da24e4cecb` | `other` (`openmdw-1.1`) | `LICENSE` (`8a0c5e23…`, 2,618 B) | OpenMDW-1.1 text + link; base `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF@182d2987939e12f458298b5d5f6ef98912f4ad6c` | `other` (`openmdw-1.1`) | `LICENSE` (`8a0c5e23…`, 2,618 B) | OpenMDW-1.1 text + link; base `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF` |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@bee7596271d1495f6992ae224aefde4410e816b8` | `other` (`openmdw-1.1`) | `LICENSE` (`d7c8a9e5…`, 2,693 B) | OpenMDW-1.1 text with NVIDIA 2026 copyright line + link |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark@8a0177116d138011e63103110f136ec0ca09ebbf` | `other` (`openmdw-1.1`) | `LICENSE` (`8a0c5e23…`, 2,618 B) | OpenMDW-1.1 text + link; base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f5493e25d631c9f12b5d55c674229923d02` | `other` (`nvidia-nemotron-open-model-license`) | none | Link `https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/`; ships 4 `.py` files (not executed, D-009) |
| `thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7` | `apache-2.0` | none | Link `https://www.apache.org/licenses/LICENSE-2.0` |
| `unsloth/Inkling-2-Mini-GGUF@8078d149286eec7193795413b9e0643da6d11fa1` | `apache-2.0` | none | Base `thinkingmachines/Inkling-2-Mini` |
| `unsloth/Inkling-2-Mini-GGUF@ea0c79b2ecd73669e774c8519b79bfabfddbc027` | `apache-2.0` | none | Base `thinkingmachines/Inkling-2-Mini` |
| `prism-ml/Ternary-Bonsai-27B-gguf@86e89f34c93201c3dfd5e5880fedb0022fc7e34d` | `apache-2.0` | `LICENSE.txt` (`69849221…`, 10,174 B), `NOTICE.txt` (`cef33f95…`, 411 B) | Apache-2.0; `NOTICE.txt` names Prism ML, Inc. and base `Qwen/Qwen3.6-27B` (Alibaba Cloud, Apache-2.0) |
| `ggml-org/Clef-Flash-GGUF@4a192915ef971886004b5b13294f2b4c7a7fc39d` | `apache-2.0` | none | Base `Cloudflare/clef-flash` |
| `ggml-org/Clef-GGUF@63840a1a68cb7084c88610cffc328509356b04cb` | `apache-2.0` | none | Base `Cloudflare/clef` |
| `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103d0413640b83981af5b9cb932fd0e6d53` | `apache-2.0` | `LICENSE` (`bbedc3fd…`, 11,544 B) | Apache-2.0 (`Copyright 2026 Alibaba Cloud`); base `Qwen/Qwen4-35B-A3B`; ships 6 `.py` files (not executed, D-009) |
| `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | `apache-2.0` | `LICENSE` (`233865af…`, 11,539 B) | Apache-2.0 (`Copyright 2026 RadixArk`); base `Qwen/Qwen4-35B-A3B` (DFlash2 adapter) |
| `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` | `apache-2.0` | none | Base `Qwen/Qwen4-35B-A3B` |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@5ad37d0645bfce69cab202c1077fad1243e25bed` | `apache-2.0` | none | Base `Qwen/Qwen4-35B-A3B` (GSQ-RCO `IQ3_XXS` quant) |
| `nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6` | `apache-2.0` (`apache-license-2.0`) | none | Link `https://ai.google.dev/gemma/apache_2`; base `google/gemma-4-26B-A4B-it` |
| `google/gemma-4-26B-A4B-it-assistant@6e5aaaf4c42b98394530b8fda2e95cadd65c151c` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license` (MTP assistant) |
| `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license`; base `google/gemma-4-26B-A4B-it` |
| `nvidia/Gemma-4-31B-IT-NVFP4@4135a98a9b728a548947683219633b25682223ac` | `other` (`apache-license-2.0`) | none | Link `https://ai.google.dev/gemma/apache_2`; card tags `license: other` despite Apache-2.0 name/link; base `google/gemma-4-31B-it` |
| `google/gemma-4-31B-it-assistant@627c5ec1458b9086b841a91e0512fd31fd2fbbf1` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license` (MTP assistant) |
| `unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license`; base `google/gemma-4-31B-it` |
| `google/gemma-4-12B-it-qat-q4_0-gguf@29d097773436b69ff9feafd636ab4cf873786537` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license`; base `google/gemma-4-12B-it-qat-q4_0-unquantized` |
| `unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license`; base `google/gemma-4-12B-it` |
| `unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license`; base `google/gemma-4-E4B-it` |
| `unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2` | `apache-2.0` | none | Link `https://ai.google.dev/gemma/docs/gemma_4_license`; base `google/gemma-4-E2B-it` |

## Audio test clips and decoders (slice P4)

- **The clips.** P4's clips (`docs/experiments/m35-p4-audio/inputs/*.wav`)
  are spoken by Kokoro-82M (`hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987`,
  Apache-2.0, voice `af_heart` from the same repository, run offline in
  `llmp-tts-reference`) from texts written for the slice. Its G2P, misaki
  0.9.4 (MIT) with its espeak-ng fallback (GPL-3.0), ran as tools only:
  their output, the phonemes, is not covered by their licenses, and no
  code of theirs is incorporated. Their 16 kHz
  copies were resampled by soxr. The audio is llmpalooza's own test data,
  tagged Apache-2.0 in `.license` sidecars; no third-party recording is
  incorporated.
- **The decoders.** The host decoder (`src/chat/audio.cc`) reads RIFF WAVE
  only and was written for the slice, so no dependency is added. FLAC,
  MP3 and Ogg were refused until a decoder was admitted to the source
  lock with its audit: FFmpeg, below (module `media`; the copyleft-disabled
  profile still refuses them).
- **The resampler.** It is llmpalooza's own Kaiser-windowed sinc. soxr
  (LGPL-2.1) and scipy are reference implementations only, run in the
  reference image, never linked or copied.

## FFmpeg, LAME and dav1d: the media module (MediaIn, D-136)

Optional module `media` (`"default": true`, so llmpalooza's builds ship it,
D-080; `--modules ''` is the core profile, which keeps stb_image and
libjpeg-turbo for PNG and JPEG and refuses the other formats). All three
components are `category: implementation`, `tier: optional`, `use: product`.
The audits are in the source lock (`license.scope`, `evidence`,
`obligations`); PNG and JPEG never go through them.

- **[LAME 3.100](https://lame.sourceforge.io/) (LGPL-2.0-or-later AND LGPL-2.1-or-later).**
  The SourceForge release includes the [GNU Library GPL v2](../LICENSES/LGPL-2.0-or-later.txt)
  in `COPYING` and grants the later-version option in the encoder sources.
  `libmp3lame/gain_analysis.{c,h}` require LGPL-2.1-or-later. In
  `libmp3lame/fft.c` Ron Mayer describes the FHT as a possible derivative of his
  own GPL routine, mentions possible FSF restrictions, Stanford project rights
  and employer claims on optimizations, and cites Stanford patents held by R.
  Bracewell (FHT) and O. Buneman (trig generator). Approved by owner
  (2026-12-25) for the optional `media` module under D-002/D-013.
  The CMake patch builds the scalar encoder into replaceable libavcodec.
  Ship its notices and acknowledgement, provide the corresponding sources
  and build patch alongside FFmpeg, and permit user modifications and
  reverse engineering for debugging them. Core builds omit LAME.
- **dav1d 1.5.5: BSD-2-Clause.** `COPYING` is the 2-clause BSD text; all 129
  files its build compiles carry it. Compiled by the lock's own CMake into a
  static library inside libavcodec (aarch64 Neon, dotprod, i8mm and SVE
  assembly; no assembly on x86-64, so `src/ext/x86/x86inc.asm` (ISC) is never
  compiled). The package's notices carry `COPYING`; no source offer is owed.
- **FFmpeg 9.1: LGPL-2.1-or-later.** Built from the pinned release archive
  with `third_party/patches/ffmpeg/0001-llmp-build.patch` (sidecar tagged
  `LGPL-2.1-or-later AND Apache-2.0`; [LICENSES/LGPL-2.1-or-later.txt](../LICENSES/LGPL-2.1-or-later.txt))
  as five shared libraries
  (libavformat, libavcodec, libswresample, libswscale, libavutil), configured
  `--disable-gpl --disable-version3 --disable-nonfree --disable-everything`
  with an allowlist of decoders, demuxers, parsers, native FLAC, Opus and
  AAC encoders, libmp3lame and their muxers. No GPL or non-free
  part is built. `libavutil/aarch64/crc.S` states GPL-2.0-or-later in its own
  header (LICENSE.md's GPL list does not name it); patch 0001 drops it from the
  Makefile and `--disable-arm-crc` keeps it out, so CRCs use the C tables. The
  other GPL-headed aarch64 files (`ac3dsp`) are compiled only with the AC-3
  DSP, which is off. The compiled set also holds files under other permissive
  texts, each reproduced in the notices (line ranges in the lock): Zlib
  (`libavutil/adler32.c`, `libavcodec/aarch64/fdctdsp_neon.S`), IJG
  (`libavcodec/jfdctfst.c`, `jfdctint_template.c`, `jrevdct.c`), ISC
  (`libavcodec/faandct.c`), MIT (`libavformat/oggdec.c`, `oggdec.h`,
  `oggparseogm.c`, `oggparsespeex.c`, `oggparsetheora.c`, `oggparsevorbis.c`,
  `libavutil/avsscanf.c`), BSD-3-Clause (`libavutil/fixed_dsp.c`, `fixed_dsp.h`,
  `softfloat_tables.h`, `uuid.c`), BSD-2-Clause
  (`libavcodec/aom_film_grain_template.c`) and BSL-1.0 (the Boost-derived
  Bessel functions in `libavutil/mathematics.c`).
- **LGPL obligations, met by dynamic linking and section 2(b) change notice.**
  The libraries ship as modified shared libraries in `/usr/lib/llmp` (the
  runtime's private directory, like cuBLAS) under their sonames, so a user can
  replace them with a build of the same sonames; llmpalooza's code is not a
  derivative of them. Pursuant to LGPL-2.1 section 2(b), FFmpeg 9.1 was
  modified by llmpalooza contributors on **2026-12-07** (originally 2026-11-14 on 9.0.2) in
  `third_party/patches/ffmpeg/0001-llmp-build.patch`:
  1. `libavformat/mov.c` hardens HEIF item parsing for untrusted input (`iloc`
     and `iinf` count bounds checked before allocation, `ipma` property re-parse
     bytes bounded by the `iprp` box size, and `ff_check_interrupt` polled in
     box, item and tile loops; [upstream](upstream/ffmpeg.md));
  2. `libavutil/aarch64/Makefile` removes `aarch64/crc.o` (whose source `crc.S`
     states GPL-2.0-or-later terms) so the build stays strictly LGPL-2.1-or-later.
  Both [NOTICE](../NOTICE) and the package's `THIRD-PARTY-NOTICES` carry this
  prominent change notice with the date. The package also
  carries the LGPL text and LICENSE.md in its third-party notices, with a
  statement that the libraries are LGPL and where the corresponding source is:
  the pinned archive (URL and SHA-256 in the lock and SBOM), `third_party/
  patches/ffmpeg/` and the lock's own CMake in the source repository, or a
  written offer. Nothing in llmpalooza's terms forbids modification for the
  user's own use or reverse engineering to debug such modifications. The
  IJG files ask that binary documentation say the software is based in part
  on the work of the Independent JPEG Group (already in NOTICE).
- **Not claimed.** The FFmpeg project's patent notices (codecs such as H.264,
  HEVC and AAC are patent-encumbered in some places) are not a copyright
  obligation and are not assessed here; the owner decides where the package is
  distributed.

## PDFium and its dependencies: the pdf module (DocIn-2)

Optional module `pdf` (`"default": true`, so llmpalooza's builds ship it,
D-080; `--modules ''` is the core profile, which refuses PDF documents).
Twelve components, each `category: implementation`, `tier: optional`,
`use: product`, all permissive; the audits (files read, license choice,
obligations) are in the source lock. They are linked statically into one
executable, the out-of-process extractor `llmp-pdf`, never into
`llmp-runtime`.

- **PDFium (commit f318eb2d, 2026-12-21): BSD-3-Clause**, plus **AGG 2.3**
  (`third_party/agg23`, 'Copyright (C) 2002-2005 Maxim Shemanarev'), whose
  `copying` text permits copying, use, modification, sale and distribution if
  the copyright notice appears in all copies, with no warranty. PDFium's
  README calls it MIT, but the text is AGG's original notice, so the lock
  records it as `LicenseRef-AGG-2.3`: permissive, no copyleft, no field-of-use
  restriction (D-091). **The owner may want to confirm this reading** (a
  non-SPDX permissive text; AGENTS.md says a `LicenseRef-` read and found
  permissive needs no decision). The archive is the lukas-w/pdfium GitHub
  mirror of a googlesource commit (compared identical; googlesource's own
  `+archive` tarballs are not byte-stable and chromium/pdfium is archived).
- **Page images (DocIn-2c) add no component and no license.** `llmp-pdf`
  draws a page with PDFium's own renderer (`FPDF_RenderPageBitmap`: AGG 2.3
  rasterizer and FreeType, both recorded above and already compiled for text
  extraction; the fonts a PDF does not embed come from PDFium's built-in
  Foxit base-14 data, which the same BSD-3-Clause notice covers). Its PNG is
  encoded by independent llmpalooza code (`src/pdf/pdf_png.cc`, Apache-2.0
  alone, rule 12) through the zlib already linked. The AGG reading above
  (a `LicenseRef-` permissive text, for the owner to confirm) now covers drawn
  output as well as the parser's tables, with nothing further owed.
- **FreeType 2.15.0: FTL** of the FTL-or-GPL-2.0 choice; binaries credit the
  project (obligation in the lock; the package's notices carry it).
  `fthash.h` adds an MIT notice, the PostScript hinter files Adobe's patent
  grant under the FTL.
- **zlib 1.4 (Zlib), Brotli 1.2.1 (MIT), Little CMS 2.20 (MIT), OpenJPEG
  2.5.4 (BSD-2-Clause), libyuv 21e4fed9 (BSD-3-Clause, with Google's patent
  grant `PATENTS`; the GitHub mirror lemenkov/libyuv, compared identical),
  Highway 1.4.0 (Apache-2.0 of its Apache-2.0-or-BSD-3-Clause), abseil
  20260817.0 (Apache-2.0; its `tzfile.h` is public domain), dragonbox 1.1.3
  (BSL-1.0 of its Apache-2.0-with-LLVM-exception-or-BSL-1.0), fast_float
  9.0.1 (MIT of Apache-2.0, MIT or BSL-1.0), ICU 79.1 common library
  (`Unicode-3.0 AND ICU`: Unicode License v3, `Copyright (c) 1991-2026
  Unicode, Inc.`, `LICENSE:1-42`, and the IBM ICU License — ICU 1.8.1 to ICU
  57.1, `Copyright (c) 1995-2016 International Business Machines Corporation
  and others`, `LICENSE:53-87`, carried by 337 compiled files in
  `source/common`; both notices ship in `THIRD-PARTY-NOTICES` and are named in
  [NOTICE](../NOTICE)).** ICU's data package is neither kept nor linked: PDFium's
  character-property and bidi calls use tables compiled into the library, so
  the dictionary and converter data with its other notices never ships.
- **libjpeg-turbo** is the core component (IJG), reused for PDFium's JPEG
  decoder. Not used from PDFium's DEPS: HarfBuzz (only the font subsetter,
  excluded), libpng and libtiff (XFA only), Skia, V8, simdutf, fp16,
  cpu_features, bigint.

## Pinned reference inventory

The links below identify the exact trees inspected; moving branch names are
not audit identities. All tracked paths were enumerated (including hidden
files), license files and declarations were inspected, and source notices
were checked separately from license strings embedded in test/patch payloads.
Counts include docs, data and configuration, not just implementation files.

| Key | Repository and immutable revision | Tracked paths |
| --- | --- | ---: |
| GLM | [MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks, c1b7d4c9f98c16af65640fef05fa493bbde52ccf][glm] | 252 |
| DeepSeek | [MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks, 6f7d1590ad49a2b8995188e45d7b9db31e677452][ds] | 96 |
| Qwen | [MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks, d2f54b78c0d2f9d74ac61aa56200e3c40fac3f22][qwen] | 226 |
| ExLlamaV3 | [turboderp-org/exllamav3, 6b84a21b6f1e5da3f291b9e1019061f0de788279][exl] | 743 |

The following is a **declared-license inventory and adoption disposition**.
A retained upstream notice establishes upstream terms; it does not alone
establish the terms of every downstream modification. Unresolved cases are
explicitly blocked from permissive-core incorporation under D-017. The
inventory is complete for this planning task; clearing a selected component's
history and full dependency closure remains an adoption-time requirement.

### Repository defaults and historical notices

| Scope | Observed declaration | Disposition |
| --- | --- | --- |
| GLM scripts, overlays and docs without a more specific declaration | README License section and root `LICENSE`: AGPL version 3 | Optional implementation tier if copied/adapted; no blanket MIT permission |
| DeepSeek launcher/overlay and other files without a more specific declaration | README and root `LICENSE`: AGPL version 3; README also mentions MIT files | Optional implementation tier; resolve file-specific exceptions below |
| Qwen files without a more specific declaration, including `tp1/` | README: `AGPL-3.0-or-later` | Optional implementation tier |
| GLM and DeepSeek root `LICENSE.MIT`; GLM `extensions/cooperative_moe/tp3/LICENSE.MIT` | Preface limits retained MIT notice to contributions before 2026-09-07 | Historical evidence only; not a dual-license offer for the current tree |
| Direct ExLlamaV3 upstream source | Root `LICENSE`: MIT, copyright Turboderp; `exllamav3/vendor/fla/LICENSE` separately retains MIT and its authors | Candidate for core-allowed implementation tier after selected-file/dependency audit; preserve actual notices |

GLM/DeepSeek say AGPL-3.0 without an explicit project-wide “or later” grant.
Do not infer that grant from the sample application notice at the end of the
standard license text. Record the literal declaration here; resolve the exact
SPDX expression for any adopted unit. Qwen explicitly provides “or later”.
For old MIT contributions, obtain a pinned historical version and verify the
actual code and notices before reuse; this audit did not clear old revisions.

### File-specific declarations and mixed provenance

Paths in a row are relative to its pinned repository. Unlisted MiaAI-Lab paths
retain the repository default above **for screening**, not a claim that
third-party material loses its original license. Full builds may combine
these categories.

| Repository and paths | Evidence and classification |
| --- | --- |
| GLM `overlay/ablit_runtime.py` | File starts with an MIT SPDX license identifier. Explicit MIT candidate; this does not cover its checkpoint inputs or the surrounding importer/launcher |
| GLM `overlay/exl3.py`, `overlay/dflash2_speculator.py`, `overlay/qwen3_dflash2.py` | File headers declare Apache-2.0; do not label these MIT merely because they integrate EXL3 |
| GLM `overlay/tp3/vllm/model_executor/parameter.py`, `overlay/tp3/vllm/model_executor/layers/vocab_parallel_embedding.py`, `overlay/tp3/vllm/model_executor/model_loader/weight_utils.py`, `overlay/tp3/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py` | Apache-2.0 headers with vLLM attribution; modified overlay provenance still needs review before adoption |
| GLM `tests/fixtures/flashinfer_mla_sparse_sm120-487ecf187.py.txt`, `tests/fixtures/kda-487ecf187.py.txt` | Apache-2.0 file headers; fixtures are also incorporated source if copied |
| GLM `tests/test_gen_defaults.py` | Describes an embedded vLLM fixture as Apache-2.0; that notice does not independently license the entire test harness |
| DeepSeek `overlay/exl3.py` | Apache-2.0 file header, distinct from the AGPL-default patch scripts and native overlays |
| Qwen `files/ple_layer_patched.py`; `files/ple_offload/{connector,ple_offload_layer,protocol,worker}.py`; `files/ple_offload/orig/{connector,ple_offload_layer,protocol,worker}.py`; `tp1/files/ple_offload/orig/{connector,ple_offload_layer,protocol,worker}.py` | Apache-2.0/vLLM headers; README expressly preserves file-specific SPDX terms under `files/`. Record headers, but audit modifications and the `tp1/` copies before adoption |
| Qwen `bench/sweep.py`, `files/build_draft_vocab.py`, `files/evict_page_cache.py`, `files/patch_qsa_fp8_kv.py` | Explicit AGPL-3.0-or-later headers; `files/patch_mtp_draft_vocab.py` also attributes an AGPL-3.0-or-later origin |
| GLM/DeepSeek `overlay/exl3_fat_gemm.{cu,cuh}`, `overlay/exl3_fat_moe.{cu,cuh}`, `overlay/build_exl3_fat_moe_ext.py`; DeepSeek `overlay/e3v2/exl3_fat_moe.{cu,cuh}`, `overlay/row_store.cpp`, `overlay/engram_{file_backend,layout}.py` | No separate permissive grant found for these current files; use AGPL-default optional classification. Including MIT ExLlamaV3 headers does not make these files MIT |
| GLM/DeepSeek `extensions/cooperative_moe/native/{cooperative_moe.cu,cooperative_moe_kernel.cuh,exl3_moe_coop.cuh}` and GLM TP3 counterparts plus `tp3/native/dispatch.cu` | Modified native implementations with retained `LICENSE.exllamav3` and documented MIT upstream origin. Downstream specialization is not proven MIT by that notice. Treat as mixed provenance, optional/blocked for permissive-core reuse pending clarification; preserve MIT notices in any permitted combined work. `cooperative_moe_kernel.cuh` (native and TP3) includes and follows the GEMV kernel, whose QTIP question D-080 closed |
| GLM `extensions/cooperative_moe/tp3/vendor/exllamav3_ext/` headers listed below | Nine byte-identical upstream MIT headers verified against the pinned upstream tree; separable MIT candidates, not evidence that the surrounding TP3 module is MIT. `quant/exl3_gemv_kernel.cuh`'s QTIP provenance question, in [Early EXL3 companion](#early-exl3-companion-d-052), is closed by D-080 |
| GLM `overlay/patch_sparse_mla_slice.py` | Attributes a patch to punkjazz-labs under MIT, but does not provide a separate whole-file license declaration. Resolve source revision, copied portion and later changes; do not promote the entire script to MIT |
| GLM `overlay/patch_flashkda_tp3.py` and `docs/licenses/Apache-2.0-FlashKDA.txt` | Script names external adaptation and vLLM origins; accompanying Apache license text does not prove every adaptation is Apache. External origin and modifications remain adoption blockers for a permissive classification |
| ExLlamaV3 `exllamav3/conversion/standard_cal_data/*.utf8` | Calibration corpora contain third-party text, not just upstream-authored implementation. In `code.utf8`, embedded source carries GPL-2.0 SPDX notices and a separate All Rights Reserved notice. These do not license the entire corpus under either term, and the root MIT grant does not clear the embedded material. Corpus use or redistribution needs its own provenance review; no corpus is cleared here |

The Apache/MIT headers above are observed declarations, not a finding that all
modifications have independently verified grants. In particular GLM and
DeepSeek combine blanket AGPL descriptions with inherited Apache headers;
selecting a file requires resolving that scope against its history. Prefer
retrieving the needed permissive implementation directly from a verified
upstream revision when downstream changes are not required.

`overlay/patch_dflash2.py`, tests such as `test_suppress_stops.py`, and other
patch/fixture builders contain SPDX strings **inside generated content**.
Those strings do not license the enclosing script. Copied patch payloads,
generated source, headers and native binaries follow their actual provenance;
a generator is not an escape from D-017's implementation audit.

The ExLlamaV3 calibration-data exception also matters when packaging: its
`pyproject.toml` includes `conversion/standard_cal_data/*.utf8` as package
data, and `exllamav3/conversion/calibration_data.py` loads that corpus. An
audit of selected MIT kernels does not clear the whole upstream package or
its calibration inputs.

### Verified ExLlamaV3 boundary

The cooperative-kernel READMEs identify upstream kernel origin
[`58d4d7322a1b3bd70aae8412487b21cc5e205cf4`][kernel-origin]. The GLM build
script and DeepSeek archive helper instead pin support headers to
[`02aef45cd681b960a00afcd0749a4ab99e6c1bfe`][header-origin]. These are different
identities. Both revisions' root licenses were fetched and checked as MIT.
The source kernel family is
`exllamav3/exllamav3_ext/quant/exl3_moe_coop.{cu,cuh}` and
`exl3_moe_coop_kernel.cuh`; downstream fixed-shape specializations must not
be represented as unchanged upstream files.

GLM TP3 `PROVENANCE.json` names the header pin and nine SHA-256 hashes.
All nine vendored files matched both those recorded hashes and the actual
upstream Git blobs under `exllamav3/exllamav3_ext/`:

- `compat.cuh`, `util.cuh`, `ptx.cuh`, `util.h`;
- `quant/codebook.cuh`, `quant/hadamard_inner.cuh`, `quant/exl3_dq.cuh`,
  `quant/exl3_gemv_kernel.cuh`, `quant/exl3_kernel_map.cuh`.

The vendored `LICENSE.exllamav3` retains the MIT notice. This comparison proves
identity of those files, not the validity of every archive hash or the whole
TP3 provenance chain. TP3 also ships `LICENSE.upstream-AGPL-3.0` and a
historical `LICENSE.MIT`; those must not be dropped when considering the
combined module. GLM/DeepSeek's Dockerfiles pin other ExLlamaV3 revisions
(`c5d9c657966ffeeaa9353f0cc899f18629da4a13` and
`e648f1a131365aae15920073e761a3fa5a527654`, respectively); their built images
and transitive dependencies were not audited here.

## AGPL in a served process

[AGPLv3 section 13][agpl13] requires a modified covered program that supports
remote network interaction to prominently offer interacting users its
Corresponding Source, with free access through a customary network copying
mechanism. A served modified runtime must account for that obligation even
when no binary is distributed. [Section 1][agpl1] defines the source scope,
including relevant build/install/run scripts and covered dependencies;
[sections 4–6][agpl4] separately govern conveying source and object code.

**Shipping (D-080).** Llmpalooza's own builds and packages include its
optional copyleft modules by default; the copyleft-disabled profile is the
build-time opt-out. A component counts as copyleft only once that is
confirmed; a provenance suspicion alone does not. A project's declared
license covers its own code; an included library or file that directly
states a different license for itself (its own license file, an SPDX tag
or license text) is classified by that statement, and an implied origin
(a citation, "based on", "QTIP-style") is not a statement. A package with
a confirmed-GPL module is conveyed under its terms as a whole; an AGPL one
also owes the network source offer below.

For a future enabled AGPL backend, review the **actual combined program** and
provide source for the covered version and build, preserving MIT/Apache and
other required notices too. A C ABI, shared library, optional build flag,
sidecar or reverse proxy does not by itself settle whether works are separate
or limit the required source to one kernel. Do not interpret “network” as
only public Internet access. Choose and verify the user-facing source-offer
mechanism before serving that configuration; this inventory does not add an
API or approve an optional-module boundary.

This does not relicense independently authored llmpalooza source files. It means
the combined configuration must meet its applicable terms. The copyleft-disabled
profile must exclude the optional implementation's entire source/header/
generator/generated-code/binary closure from fetching and building, while
retaining an independently useful scheduler and allocator (D-002/D-017).
Tools and platform runtimes are recorded separately under D-017, and model
weights remain user-supplied and outside project licensing scope per D-002;
since 2026-09-28 (D-087) a weight license gates nothing in llmpalooza and is
recorded for information only.

## TileKernels Engram source-only audit

The M3.5 audit pinned `deepseek-ai/TileKernels` at
`c1cf914a82e6901c679445f872051ce44ac2cc63`, recorded its MIT source license
and notice requirement, and documented sourced hash and gate formulas. No
source was copied, and package dependencies were identified but not license
audited. See the [TileKernels source audit](tilekernels-audit.md) for the
revision-pinned links, fetched-file hashes and upstream gate-semantics caveat.

## XGrammar source-only audit (M3.5) and M5 adoption

The M3.5 audit pinned `mlc-ai/xgrammar` at
`614ab01d2af3fdfdde73ae3e4171a7f36db45c23`, recorded the Apache-2.0 root
license, the BSD-2-Clause terms in the vendored PicoJSON header and the
Apache-2.0 DLPack submodule. At M3.5, the unpatched C++ core did not compile
with `-fno-exceptions` because it contained `throw` and `try`/`catch` syntax,
so adoption was deferred and optional Python, test and cpptrace dependency
closures were not audited. In M5, the audited C++ core (`xgrammar`,
`Apache-2.0 AND BSD-2-Clause`) and `dlpack` (`Apache-2.0`) were adopted as
source-locked core components with the reviewed `-fno-exceptions` patch
`third_party/patches/xgrammar/0001-llmp-no-exceptions-build.patch` (excluding
all Python, nanobind, torch, CUDA, GoogleTest and cpptrace files via
`archive.keep`); see [What builds llmpalooza](#what-builds-llmpalooza) and the
[XGrammar source audit](xgrammar-audit.md).

## Adoption gate and verification handoff

Before selecting any of these units, record its exact upstream path/revision,
license and copyright notices, modifications, implementation/tool/platform
role, dependency closure, and shipped notice/source obligations. Resolve the
mixed-provenance cases above or use a verified alternative; neither the EXL3
format name nor a repository's top-level license clears all implementations.
M1 builds the provenance tooling; D-052 advances selected upstream EXL3
integration to M2. Other optional recipes remain future work under D-028.
The early proof changes scheduling, not D-017's license policy.

Builder verification on the x86-64 workstation: clean initial working tree;
read-only Git snapshots of all four listed revisions; tracked-path and notice
inspection; fetched both cooperative upstream revisions; nine header hash
and byte-identity comparisons passed. Documentation links and whitespace were
checked. No runtime behavior changed, so no application tests, builds, Spark
runs or upstream recipe execution were needed. Upstream raw snapshots remain
outside the repository. All changes remain uncommitted for human review.

Independent review on the x86-64 workstation covered the complete uncommitted
documentation change against D-017 and the M0 inventory task. The reviewer
rechecked all four checkout identities and tracked-path counts, scanned
tracked files for SPDX/copyright/license notices, inspected the repository
defaults and historical MIT prefaces, and compared the network-source wording
with the pinned AGPL section 13. This found and fixed an omitted ExLlamaV3
calibration-corpus exception; package-data inclusion and its loader were
checked too. No remaining findings for this planning scope. The separate
adversarial pass challenged historical MIT, modified native files, embedded
SPDX strings, the AGPL service boundary and nine-header upstream identity.
Neither pass clears complete dependency closures, corpus rights, old MIT
revisions or built containers. No runtime tests or Spark runs were warranted
for these documentation-only changes.

[glm]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks/tree/c1b7d4c9f98c16af65640fef05fa493bbde52ccf
[ds]: https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/tree/6f7d1590ad49a2b8995188e45d7b9db31e677452
[qwen]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks/tree/d2f54b78c0d2f9d74ac61aa56200e3c40fac3f22
[exl]: https://github.com/turboderp-org/exllamav3/tree/6b84a21b6f1e5da3f291b9e1019061f0de788279
[kernel-origin]: https://github.com/turboderp-org/exllamav3/tree/58d4d7322a1b3bd70aae8412487b21cc5e205cf4
[header-origin]: https://github.com/turboderp-org/exllamav3/tree/02aef45cd681b960a00afcd0749a4ab99e6c1bfe
[agpl13]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks/blob/c1b7d4c9f98c16af65640fef05fa493bbde52ccf/LICENSE#L540-L559
[agpl1]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks/blob/c1b7d4c9f98c16af65640fef05fa493bbde52ccf/LICENSE#L101-L140
[agpl4]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks/blob/c1b7d4c9f98c16af65640fef05fa493bbde52ccf/LICENSE#L185-L328

## Optional RoCE provider (M4)

The CUDA build can use the system rdma-core libibverbs driver interface
(D-017 platform dependency, permissive core path). Spark packages
`libibverbs-dev` and `libibverbs1` were 50.0-2ubuntu0.2 on 2026-12-24.
The installed `infiniband/verbs.h` offers the OpenIB.org BSD option,
which we select. The library is dynamically linked and supplied by the
host. Retain the upstream copyright, conditions and disclaimer with any
redistribution of the header or binaries containing its implementation.

## Silero VAD v5.1.2

Optional runtime weights, permissive tier, MIT, copyright (c) 2020-present
Silero Team. The [upstream license](https://github.com/snakers4/silero-vad/blob/6478567951ae5c9979ad7b234185b5515f4be7a1/LICENSE)
must accompany copies of the [official ONNX file](https://github.com/snakers4/silero-vad/blob/6478567951ae5c9979ad7b234185b5515f4be7a1/src/silero_vad/data/silero_vad.onnx).
Both are archived outside Git under
`/mnt/llm/checkpoints/github/snakers4/silero-vad/6478567951ae5c9979ad7b234185b5515f4be7a1/`
because the source is a GitHub release outside the Hugging Face catalog.
Stage `LICENSE` alongside `silero_vad.onnx` (2,327,524 bytes, SHA-256
`2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f`).
The independently implemented Apache-2.0 CPU evaluator reads only the fixed
16 kHz tensor ranges after validating the entire file. No upstream code,
weights or ONNX runtime are linked into the server.

## Qwen text classifiers (M4.1-F2)

The NAS archive holds the following unmodified Hugging Face checkpoints.
The weights are user-installed, never bundled with the runtime.

- [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473)
  declares Apache-2.0 in the model card. The pair prompt and yes/no scoring
  protocol come from that card's Transformers example.
- [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B/tree/fada3b2f655b89601929198343c94cd2f64d93cc)
  includes the Apache-2.0 LICENSE. The single-user prompt in
  `src/runtime/service_classification.cc` adapts the user branch of its
  tokenizer_config.json template. The runtime inserts tokenized input
  directly and does not execute checkpoint code.

Both templates are permissive core material under Apache-2.0. Retain the
license and attribution on redistribution. Transformers and PyTorch run
only in the reference container.

## BGE reranker v2 M3

The [pinned BAAI model card](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e/README.md)
declares Apache-2.0. The NAS archive verified all 13 selected files at
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, including the 2,271,071,852-byte
FP32 safetensors file and SentencePiece tokenizer. These are external model
inputs under D-087. No upstream implementation code or weights are bundled.
