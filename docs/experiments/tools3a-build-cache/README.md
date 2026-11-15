<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Compiler cache and reference builds (tools3a)

What the compiler cache and `tools/refbuild` save, measured once on
`spark-b` (GB10, 20 cores) on 2026-11-12. The setup is described in
[workflow.md](../../workflow-reference.md#compiler-cache-and-reference-builds) and
D-132.

## Setup

One supervised `spark-job --shared` job. It ran the slice's tree
(`m35/tools3a` on `7227082d`) in four source copies, each synced with
`rsync -rlpc`, so none had Git metadata: A, B (a second copy of A), C (A
plus a two-line change to `src/base/check.cc`, which every executable
links, and `src/runtime/main.cc`) and N. Every build is
`mise run build -- spark-native --locked` into an empty `build/spark-native`
with prepared sources, on SDK `aarch64-ac94915f1e9a427a` (ccache 4.14.3).
The host compiler cache started empty. The first two builds ran beside
another builder's shared build (load average about 45); the rest did not.

## Build times

| Build | Cache | Wall time |
| --- | --- | --- |
| N, fresh tree | disabled (`CCACHE_DISABLE=1`) | 934 s (beside another build) |
| A, fresh tree | empty: 1,020 misses | 944 s (beside another build) |
| B, a second fresh tree of the same sources | 1,019 direct hits, 1 miss | **52 s** |
| C, a fresh tree with a small change | 1,017 hits, 3 misses | **50 s** |
| B again from an empty build directory, every compile forced to miss (`CCACHE_RECACHE=1`) | 1,020 compiled and stored | 431 s (alone) |

The cold build with the cache took 944 s and the one without it 934 s.
Both ran beside another builder's build, so the pair is not matched and
says only that the cache's cold overhead is small. The cold build that
ran alone took 431 s. A warm fresh tree builds in under a
minute, almost all of it linking. The one miss in B and the third miss in C
is `tests/support/golden.cc`, which compiles in its own tree's path
(`LLMP_GOLDEN_SOURCE_ROOT`), so ccache rightly recompiles it. A full
build's cache entries take 0.53 GB compressed; the 20 GB bound
(`LLMP_COMPILER_CACHE_SIZE`) holds about 40 such builds.

## Reference builds

`tools/refbuild export 7227082d --host spark-b` copied and recorded the
commit's sources in 4 s. On the Spark, `refbuild build 7227082d --target
llmp-runtime` then took 266 s: digest check, the commit's own setup, and
a cold build, because commits before tools3a do not use the cache. A second
`build` and a `path` returned in under 0.05 s. The entry took 2.9 GB.

## Does a hit change a binary?

`compare.py` hashed all 332 ELF executables in `build/spark-native`: first
the whole file, then without debug information, then stripped.

- **A (all misses) against B (hits of A's objects):** 303 are identical.
  The other 29 are the test executables that link `llmp_test_golden`,
  which embeds its tree's path (see above). B compiled that one object
  itself, so the difference is correct and is not a hit. `llmp-runtime` is
  byte-identical (`91aa17dd…`).
- **A cold against B cold (forced misses in tree B):** 188 identical; 144
  differ, all of them executables with CUDA objects, plus the 29 above.
  NVCC names internal-linkage device symbols
  `_INTERNAL_<hash>_<file>_<hash>`, and the first hash comes from the
  source file's absolute path. For `ggml-cuda/set-rows.cu` it is `cf8143db`
  in A and `6a0dace5` in B. Two compiles of that file in tree A gave
  identical output, so the name depends on the path and is deterministic.
  These names appear in the cubins (compressed in `.nv_fatbin`, so its size
  changes by a few bytes), in the host stubs' registration strings
  (`.rodata`), in the symbol tables, and in what those offsets move
  (`.rela.dyn`, `.eh_frame`, the build ID). `llmp-runtime`'s `.text` is
  identical between the two cold builds.

A hit from another tree therefore gives a CUDA object whose internal-name
uniquifier was derived from that tree's path rather than this one's. Every
reference inside the object is consistent, and the name stays unique per
source file. Executable code is identical. The C++ objects are the same
bytes either way, because ccache passes paths inside the tree to the
compiler relative to the build directory and the project sets
`-fdebug-compilation-dir=.`. Without the cache (N), objects also embed the
tree's absolute paths in `__FILE__` and `std::source_location` strings, so
two fresh trees never produced identical binaries before tools3a either.
Build receipts and version derivation are unchanged.

## Confirmation on CUDA 13.5 (after D5)

The rebased tree (main `06ee4ad4` plus tools3a) was built on `spark` with
SDK `aarch64-deb566c1b3e8c436` (CUDA 13.5.37, ccache 4.14.3), job
`tools3a-confirm`, starting from an empty cache namespace:

| Build | Cache | Wall time |
| --- | --- | --- |
| A, fresh tree | 1,021 misses | 502 s (another builder's shared build ran beside it at first) |
| B, a second fresh tree of the same sources | 1,020 direct hits, 1 miss (`golden.cc`) | **28 s** (alone) |

`llmp-runtime` is byte-identical in A and B (`6341abfc…`): NVCC 13.5's
objects are served from the cache the same way 13.4's were.
