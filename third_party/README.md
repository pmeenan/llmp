<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Third-party sources

Every third-party source component a llmpalooza build may use is recorded in
[sources.lock.json](sources.lock.json) (D-017, D-057): its exact bytes, where
they came from, how its license was classified and how it builds. Nothing
else enters the build. [source-dependencies.md](../docs/source-dependencies.md)
explains the mechanism and why it was chosen.

It holds fourteen core components and fourteen optional ones (module `media`: FFmpeg, LAME and dav1d; module `pdf`: PDFium and ten dependencies), twenty-eight in all. The core added in M5 OpenSSL (D-065), libcurl and zlib (`llmp install`, D-064), and XGrammar with DLPack (constrained output; [licensing.md](../docs/licensing.md)) to GoogleTest, toml++, stb_image (chat image decoding),
libjpeg-turbo (chat JPEG decoding through its libjpeg API, statically linked as `llmp_libjpeg`), GGML (D-077),
ExLlamaV3's kernels for the native EXL3 linear, CUTLASS's headers for
Qwen3.8's NVFP4 grouped GEMM, ds4's MIT D2R and token-tile HCA units, and
Humming's headers for the M3.5 sm_121a kernel screen. toml++, stb_image,
libjpeg-turbo, GGML, CUTLASS, ds4 and the same D-080-audited ExLlamaV3 kept kernels ship
(`use: product`: the runtime links the engine's kernels and selected sources);
GoogleTest and Humming link only into tests or benchmarks (`use: test`). All
but GoogleTest and toml++ are adapted sources: each is its upstream archive narrowed by
`archive.keep`, with the reviewed
patches in [patches/](patches/)`<id>/` that add llmpalooza's build of the files
it compiles (and, for GGML, link only the quantized kernels of the types it
compiles and build without CUB; for ExLlamaV3, reduce three of them to
their kernels; for CUTLASS, name its header trees as one interface
target, compiling nothing; for ds4, add a raw-Q2 loader to the D2R unit and
extract only the original token-tile HCA numerical helpers/core with narrow
launchers; for Humming, define interface target `llmp_humming_headers` over
its kept headers; for stb, define interface target `llmp_stb_image`; for
libjpeg-turbo, whose own CMake refuses `add_subdirectory()`, compile the
sources of upstream's `jpeg-static` target (the libjpeg API library, without
the TurboJPEG API and the zlib and libspng it bundles since 3.2) into static
library `llmp_libjpeg`, with its configure-time probes fixed for llmpalooza's
64-bit Linux targets). GGML's build compiles the operations of the
backend proof's models and of M3's DeepSeek V4 Flash and Qwen3.8 Flash,
plus checked standalone Gemma routing and scaled expert reduction from the
unchanged pinned `topk-moe.cu` and `moe-weighted-reduction.cu` units. These
units retain the original fast-math flags; the bounded Gemma26 serving recipe
selects them through llmpalooza's graph plan. It does not compile all of GGML (the lock's `license.scope` lists the files).
Patch 0001, among its adaptations, changes one precision choice under
`GGML_LLMP`: MMQ's `ggml_cuda_mmq_get_prec_src1` packs the activations of
MXFP4 and NVFP4 weights to FP4 (Blackwell's W4A4) only on an explicit
`GGML_PREC_Q4` source request, and to Q8_1 otherwise, where upstream
defaults to FP4 on Blackwell. Llmpalooza's lowering makes that request only
where D-130 says: the per-alias `fp4_activation_encoding = "fp4"`, and
drafter stages while the alias leaves it unset
(docs/experiments/m35-g2-activation-precision/).
Patch 0022 makes the tensor-core flash attention accumulate P·V in F32, as
every attention node asks (`Accumulate::kF32`; RE-068, D-134): float VKQ tiles,
thin 8-column tiles for head sizes of 256 and up, and a DV split across a
column's warps at D512 decode, and an F32 combine of the warps' partial sums
(docs/experiments/m35-g4-fa-accumulation/).
`LLMP_FATTN_VKQ_F32=0` rebuilds upstream's F16 accumulators.
Patch 0021 (formerly 0005) adds an IQ2 expert-pair kernel specialization for
the measured GB10 shape over upstream's expert tile list; ordinary MMQ
configurations remain unchanged.
Patch 0009 extends the prepared ordinary MMVQ entry point with explicit
immutable-weight metadata: PDL-capable kernels may prefetch only those weights
before waiting, then signal after the unchanged dot loop. Other callers and
pre-Hopper images retain their ordinary scheduling.
Patch 0011 (dropped at `b13046`, superseded by upstream `#32387`) previously
admitted same-type BF16 indexed stores in the tensor constructor and CUDA
dispatcher.
Patch 0012 dispatches F32 + F16 into F32 through the existing typed broadcast
kernel, including the fused broadcast entry point. It reads half operands with
their actual two-byte strides instead of interpreting them as F32 bytes.
Patch 0014 takes the MMQ stream-k kernel's tiles of dense products in
column groups (its main and fixup kernels decode the same bijection), so a
wave shares both operands' tiles through L2 at wide steps (slice K1,
docs/experiments/m35-k1-mmq-width/). A product groups once one row tile's
activation sweep exceeds half the device's L2, in groups of a third of its
SM count (16 tiles on a GB10). Each tile's arithmetic is unchanged; up to
one group of column tiles, for expert and batched products, and on a device
whose L2 is unknown, the order is upstream's.
Patch 0016 gives expert (ids) products on the same stream-k path column
groups of one expert's column tiles, so an expert's row tiles run together
and share its activations through L2 instead of every row tile re-reading
every expert's from DRAM (slice G6b, docs/experiments/m35-g6b-mmq-loop/).
Each tile's arithmetic is unchanged.
Patch 0017 (dropped at `b13046`, superseded by upstream `#33384`, which moved
`GGML_CUDA_RESTRICT` onto `ggml_cuda_memcpy_1` itself) previously added
`ggml_cuda_memcpy_1_ordered` for vector flash-attention query loads under PDL.
Patch 0032 adds `one_token_launch` to the fused RMSNorm-mul-RoPE launcher,
whose block size otherwise follows the token count (256 threads for one token,
64 for several at D ≤ 256, a different reduction order): a row-invariant
plan's launch (D-092's exact verify, joined owners) takes the one-token
configuration at every token count, so each token's row equals its one-token
step's bit for bit.
FFmpeg 9.1 (LGPL-2.1-or-later), LAME 3.100 (LGPL-2.0-or-later AND LGPL-2.1-or-later) and dav1d 1.5.5 (BSD-2-Clause) form the
optional module `media` (D-136), which is `"default": true`. All three are
unmodified archives plus one patch each that adds `llmp/CMakeLists.txt`.
dav1d is compiled by CMake from the sources of upstream's `libdav1d` target
into static library `llmp_dav1d` (aarch64 GNU-syntax assembly; no assembly on
x86-64, upstream's being NASM-only). FFmpeg builds with its own configure and
GNU make, run out of tree by ExternalProject (the prepared tree is never
written) with the SDK's compiler and flags (host programs too, `--host-cc`):
shared libavformat, libavcodec, libswresample, libswscale and libavutil as
interface target `llmp_ffmpeg`, with only LGPL parts (`--disable-gpl
--disable-version3 --disable-nonfree --disable-autodetect`) and
`--disable-everything` plus an allowlist of decoders, demuxers, parsers and
bitstream filters, speech encoders and muxers. The static PIC target
`llmp_lame` supplies libavcodec's MP3 encoder. `libavutil/aarch64/crc.S`'s header states
GPL-2.0-or-later, so `--disable-arm-crc --disable-pmull --disable-eor3` and
the patch (which drops `crc.o` from that directory's Makefile) keep it out;
x86-64 builds without NASM kernels. The patch also hardens
`libavformat/mov.c`'s HEIF item parsing for untrusted input (counts checked
against their boxes before allocation, `ipma` re-parsing bounded, the
interrupt callback polled; [upstream/ffmpeg.md](../docs/upstream/ffmpeg.md)). The build needs GNU make and pkg-config on the host
([toolchains/prerequisites/](../toolchains/prerequisites/)). The libraries
are linked dynamically: `src/chat` links them into `build/<preset>/lib/llmp`
and the runtime finds them through its `$ORIGIN/../../lib/llmp` run path, as
in the package's `/usr/lib/llmp`.
[licensing.md](../docs/licensing.md) records their audits.

The optional module `pdf` (DocIn-2, `"default": true`) is PDFium at commit
f318eb2d and the third-party code its GN build takes from Chromium's DEPS,
at each project's latest release, compiled by CMake into one static library
(`llmp_pdfium`) that the out-of-process extractor `llmp-pdf` (src/pdf) links;
libjpeg-turbo comes from the core. PDFium has no CMake build, so the pdfium
patch adds `llmp/CMakeLists.txt` with the `.c`/`.cpp` lists of the GN targets
evaluated for 64-bit Linux with V8, XFA, Skia and the Rust decoders off (the
list is regenerated by evaluating the commit's BUILD.gn files; HarfBuzz, the
font subsetter's only user, is left out), the 18 FreeType units built with
PDFium's own `ftoption.h` and the `build/build_config.h` Chromium's `//build`
would supply. zlib, Brotli's decoder, lcms2, OpenJPEG, Highway, libyuv and
ICU's common library are built by one patch each (`llmp/CMakeLists.txt`);
dragonbox and fast_float are headers (the latter reached as
`third_party/fast_float/src` through a generated link, as PDFium names it);
abseil builds with its own CMake and no patch; FreeType's patch only names the
tree for PDFium's build. ICU's data package is neither kept nor linked.
Archives of PDFium and libyuv are GitHub mirrors of googlesource commits (its
`+archive` tarballs are not byte-stable), compared with the originals.
[licensing.md](../docs/licensing.md) records the audits.

| Step | Where | Does |
| --- | --- | --- |
| Prepare | `mise run prepare` ([tools/prepare-sources](../tools/prepare-sources)); `mise run setup` runs it after the SDK | Validates the lock, selects the profile's closure, then fetches each archive into the persistent cache (`~/.cache/llmp/downloads/<sha256>/`, shared with the SDK and re-verified on every use). One parser, Python's `tarfile`, both checks and unpacks it (D-078): it refuses an archive with anything but plain files and directories at safe paths, two members at one path or a member inside a file member, then writes the checked members through tarfile's `data` filter, stripping a single top-level directory and keeping only the `archive.keep` paths if the lock names any. The unpacked tree must hold only directories and singly linked regular files. It then applies the recorded patches and checks the tree digest before the tree appears as `build/sources/<id>-<tree>` |
| Configure | [cmake/LlmpSources.cmake](../cmake/LlmpSources.cmake) | Validates the whole lock with the same Python code ([tools/inspect-sources](../tools/inspect-sources)), selects the build's CPU/CUDA closure, checks each selected prepared tree's digest, and only then adds the components as `SYSTEM`, `EXCLUDE_FROM_ALL` subprojects with their locked options. It never downloads. It rejects `FETCHCONTENT_SOURCE_DIR_*`, dependency providers and project-include hooks, makes FetchContent population of a declared dependency fail inside components (whatever their policy level), and fails on any `find_package()` lookup the lock does not declare |
| Build | [cmake/sources/verify.cmake](../cmake/sources/verify.cmake) | Checks each tree on every build before anything that uses it compiles, so an edit after configure (an added file, a mode change, an edit that keeps the timestamp) fails the build |
| Receipt | `build/<preset>/llmp-receipt.json` | Records what configure used: the lock's digest, the SDK identity, the license profile and modules, and each component's version, license, archive digest, patches, tree, options and source directory. It is official only when no component came from an override |

`--dry-run` shows what `prepare` would do, and `--check` validates the whole
lock, every patch file included; `prepare` and configure read only the patch
files of the selected closure. A missing tree stops configure with the
command that prepares it. A modified tree stops configure and `prepare`
alike: remove the tree and prepare again, or use an override (below). The
`sources.*` tests check the lock, the receipt, and the compile and link
inventory recorded by Ninja against the receipt. The inventory accepts a
build-tree file only if a current build rule or a selected component's
build directory produced it. No compiled or linked object or archive outside
the SDK may contain exception support (D-066). Nothing the package ships
(`llmp`, `llmp-runtime`, and every object, archive and header they are
built from) may come from a `use: test` component, whose notices the
package does not carry. See [tests/sources/](../tests/sources/).

## Profiles

The **default** profile is the core components plus the modules the lock
marks `"default": true` (D-080 ships optional modules by default; today
`media`, D-136, and `pdf`): `--modules` of `prepare` and `tools/build --locked`, and
`-DLLMP_MODULES`, default to `default`. The **core** profile is the
copyleft-disabled profile of D-002, the lock's `core` components only: name it
with an empty value (`mise run prepare -- --modules ''`, `-DLLMP_MODULES=`);
the reference-container build uses it. A comma list names modules exactly:
`mise run prepare -- --modules <m>`, then configure with `-DLLMP_MODULES=<m>`. Neither step fetches, reads or builds another
module's sources. A build directory that has built a module never builds a
profile without it: configure refuses, because the module's payloads could
be anywhere in that tree. It keeps that history in
`llmp-modules-built.txt` and also refuses a directory that has component
outputs but no such record. Build the other profile in a new directory. The
record guards against mistakes, not a deliberate edit; a module's leftover
that a later build uses still fails the inventory check. `tests/sources/`
checks all of this on a synthetic module.

Preparation keeps the CPU/CUDA superset of the selected license profile.
Configure excludes a component marked `requires_cuda: true` when
`LLMP_CUDA` is off, before executing that component's CMake. A missing
condition or `false` selects it in either build. The receipt records the
actual CUDA setting, selected components and the full source-lock digest;
the receipt and compile/link inventory checks must both agree with that
selection. Dependencies on excluded components fail. DS4 and Humming are CUDA-only:
all fourteen core components (and, by default, the three of `media` and the eleven of `pdf`) are prepared,
while CPU builds select twelve core components and CUDA builds fourteen. The components' pins and license tier are unchanged.

## What the checks cannot see

Component build scripts run with the user's rights; CMake has no sandbox.
Configure blocks the ways a component could substitute a dependency that
CMake exposes: declared FetchContent population, source overrides,
dependency providers and package lookups. It cannot stop a script that
downloads with `file(DOWNLOAD)` or a tool, or copies host files into its own
build directory, which the inventory check accepts as that component's
output. So:

- auditing a component covers everything its build scripts read, write and
  run, and `license.scope` records that;
- the network-denied build (D-061's `check:full`, in the reference
  container with `--network none`) stops any download a build attempts.

Preparation unpacks with the same parser that checked the archive
(D-078), so what the check saw is what is written; an extractor that
parsed the archive differently could have written members the check never
saw.

## The lock (schema 1)

`modules` names each optional module with a `description` and an optional boolean `default` (false if absent): the modules `default` selects. Each entry of
`components` is keyed by a lowercase id and has:

| Field | Meaning |
| --- | --- |
| `version`, `upstream` | The release, its repository, tag and full commit |
| `kind` | `archive`, a hash-pinned upstream archive. Adapted sources come as an archive with patches (D-077); vendored units (`third_party/<id>/` in Git) are not supported |
| `category`, `tier`, `module` | D-017's classification. `implementation` is incorporated code. `core` needs a license in `CORE_LICENSES` (`tools/llmp_sources.py`: any recognized permissive license, and MPL-2.0; D-017, D-091); `optional` needs a `module`. A core component never depends on an optional one |
| `use` | `test` if only test executables link it (never shipped; `sources.closure` refuses a shipped executable built from it), else `product` |
| `machine` | `target`: built with the profile's target toolchain. Build-host tools and generators are not supported until the first one needs a host build |
| `requires_cuda` | Optional boolean, default `false`. `true` excludes the component from a CUDA-free build's configure and receipt; preparation retains it. It is a build condition, independent of the license tier |
| `archive` | `file`, `urls` (https), `sha256` and `size`. Bytes that change under the same URL are an error, not a lock update. A tar archive, plain or gzip-, xz- or bzip2-compressed, judged by its leading bytes. Members must be plain files and directories, one per path, none inside a file member. Optional `keep`: the paths (files or directories, relative to the unpacked tree, sorted, none inside another) that preparation keeps; the rest is never written and never reaches the tree digest, configure or the build. Every kept path must hold a file; a discarded member's name need only be printable ASCII without `\`. `keep` narrows the tree, not the license review: an archive holding implementation outside the component's tier still cannot be fetched and filtered ([source-dependencies.md](../docs/source-dependencies.md)) |
| `patches` | Ordered `path` (relative to this directory, conventionally `patches/<id>/`) and `sha256`, applied exactly: git-style unified diffs of text files with no fuzz, renames, mode changes or binary hunks. Text before the first file and git's signature are skipped; any other line between files is an error |
| `tree_sha256` | The prepared tree's digest: SHA-256 over one `<sha256> <x or -> <path>` line per file, sorted by path, where `x` marks an owner-executable file. Symbolic links, special files and empty trees are refused |
| `depends` | Other components that must be added first |
| `cmake` | `subdirectory` holding the project, `options` set for it alone, the `platform_packages` it may look up with `find_package()` (D-017's declared platform), and the `targets` llmpalooza links. Option values are plain words, never paths. Names may not start with `_`, `CMAKE_`, `LLMP_` or `FETCHCONTENT_`, or be `BUILD_SHARED_LIBS` |
| `license` | `expression` (SPDX identifiers joined by ` AND `), the license `files` in the tree, shipped `notices` (paths in the tree, whole or `path:FIRST-LAST` lines, which the package's third-party notices reproduce), the audited `scope` (what is compiled and executed), the `evidence`, and the `obligations` |
| `verification` | How the pin was checked |

## Adding or changing a component

1. Choose the release and confirm the archive is immutable. Download it and
   record its SHA-256 and size. Compare it with the tagged commit where you can.
2. Audit what the build compiles, includes, generates and executes, and
   what its scripts read, write and download: license headers, bundled
   code, generators and `find_package()` calls. Record the result under
   `license` and `verification`. A new dependency's handoff note names its
   D-017 category and tier. A decision entry is needed where AGENTS.md
   rule 1 calls for one.
3. Add the entry and lock every option the project declares, turning off
   tests, examples, installers and downloads. Where the build uses only part
   of the archive, `archive.keep` limits the prepared tree to that part (and
   the license files). `mise run prepare` then reports the tree digest to
   record. Review that tree before recording it.
4. Build and test every workstation preset.

## Local development overrides

To build a component from edited source, point
`LLMP_SOURCE_OVERRIDE_<ID>` (the id in upper case, `-` as `_`) at a copy
of its tree. Configure warns, and the receipt records the override and
whether it differs from the lock, and is marked unofficial.
`LLMP_REQUIRE_LOCKED_SOURCES=ON`, for check and release builds, rejects
any override.
