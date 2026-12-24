<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experimental prepared-artifact formats v0 and v1

Version 0 is the bring-up encoding and layout ABI chosen for open question 5
(D-056). It implements D-009's prepared artifacts and D-035's import-time
repacking. Artifact formats remain **experimental** under D-018 and D-121:
until the first version ships, migration and backward compatibility are not
requirements. Change formats and re-import or regenerate artifacts as needed
for the better architecture, preserving source provenance and validating the
results. The executable reference for v0 is the M0 prototype in
[experiments/artifact-layout](experiments/artifact-layout/README.md). It
built, verified and page-checked real artifacts from the D-051/D-052 fixtures
and Gemma 4, and planned three more MoE models. It is not the native C++
importer (M3.6, D-109) or the verifier (M5); until the importer lands it
writes the artifacts (D-087).

**Version 1 (M3.6, D-108, D-109, D-113).** The native C++ importer
(`llmp import`) replaces the prototype and the per-checkpoint scripts and
writes [version 1](#version-1): `format_version = 1`, the same directory,
container, profile, groups, chunks and page-in, with each tensor's format
(encoding, layout and shape, named independently of any kernel library) and part
in the index, the model spec stored as a hashed document of its own
(`spec.json`, D-113), the folds (`folds`) and relayouts (`relayouts`) the
importer applied, and its identity in the manifest. The artifact and composition readers
(`artifact/artifact.h`, `composition.h`) and runtime serving are **strictly
v1-only** (D-118; the v0 reader and `spark-v0` profile name were retired in
M3.5 U2 under D-121): `Open` refuses v0 artifacts and compositions
(`jitllm-artifact`, `jitllm-composition`); re-import any v0 source checkpoint
with `llmp import`, as nothing migrates in place
([engine-components.md](engine-components.md#weight-and-state-formats)).
The sections up to [Version 1](#version-1) describe v0 as historical background,
and v1 where it does not say otherwise.

## Native writer

`llmp import SOURCE --store DIRECTORY [--metadata-mib N]` writes version 1
for source/container combinations described by registered `spec::Mapping`
data. The importer derives its source-normalization view from that mapping;
there is no independent `SourceMapping` registry or per-model normalizer.
It embeds `spec.json`, retains source metadata, preserves
weight encodings and derives layer, row-table, head, global and expert groups
from the spec's bindings. Source-converter folds stay in the spec; copying
such bytes does not claim an importer-applied fold.

Each reader records SHA-256 over the exact header/configuration prefix it
parsed. The writer streams each source file with a 1 MiB buffer, checks that
prefix receipt, hashes the complete file and writes its selected ranges.
An archive manifest supplies an additional required complete-file identity.
Changed identity, size, parsed bytes or archive hash abandons the private
staging directory. Sparse zero padding is included in shard and chunk hashes.
After the streams, one read of each written shard computes its SHA-256 and,
as the same bytes pass, its groups' chunk digests; shards are read and synced
in parallel (up to eight workers; a worker thread the system cannot create
aborts the import, which publishes nothing, D-116 as amended). After structural and embedded-spec
verification, the writer syncs the staged files and directories and publishes
by one rename. New store ancestors and archive catalog/event directories are
synced along with their containing directories before reporting durable
publication. An existing artifact of the ID with the content digest the
import computed is reused after structural verification (its listed sizes,
shard headers, index and stored spec) without re-reading its payload: its
manifest lists exactly the file and chunk digests the import computed from
the bytes it wrote, and payload deep verification is install-time work
(D-054). One with other content is replaced (below). The writer serializes
publication with `.staging/native-import.lock`, which `llmp import` takes
before it plans and holds through every publication of the import (an image
pipeline's components and composition), so a second import into the store
fails at once; incomplete private staging directories are never installed
artifacts. Its orphan sweep removes abandoned job directories only after
acquiring their locks.

### Identity, content and replacement (StableID, D-138, owner 2026-11-17)

One model and quant has one artifact per store, under one ID that survives
re-imports. The ID is the SHA-256 of an identity document built from the
manifest (`src/artifact/identity.h`): for an artifact, `model.architecture`,
`container` and `expert_count`; `layout.profile` and `profile_version`;
`importer.mapping_architecture`, `options_sha256` (the options that select
what is published: a drafter's draft head, a component) and `variant`; and
the (name, SHA-256) set of the source's weight files (`.safetensors`,
`.gguf`, `.bin`, `.pt`, `.pth`, `.ckpt`, `.npz`, `.exl3`, `.fitq`, `.tffp6`,
`.tfq6`; every source entry
when none is one). For a composition: `model.architecture`,
`importer.options_sha256` and `variant`, and its (role, component ID) list.
Importer version and build, mapping version, transformations (relayouts,
folds), produced file and chunk digests and kept metadata files are not
identity. Another quant, another revision of the weights, another drafter
head or component, another profile or another variant tag is another ID.

The canonical-manifest digest (D-120: build read as `"unknown"`) is the
**content digest**, the artifact's version. The writer records it as
`content.sha256` (64 hex characters and a newline) beside `manifest.json`;
every open recomputes both digests and refuses (`identity`) a directory
whose name is not the identity digest or whose record is not the
manifest's content digest. `OpenOptions::expected_content` (and
`OpenComposition`'s third argument) additionally require a content digest
held from elsewhere: the import's own write, D-054's session.

Publishing an ID that exists: the same content digest (and a structural
open) is reused as before; anything else (an earlier importer's content, a
damaged directory) is replaced. The staged job directory and the published
one swap names in one `renameat2(RENAME_EXCHANGE)`, so the ID is never
absent and never partial; the previous directory moves to
`.staging/replaced-<id>-<job>` and is deleted at once unless a process holds
a file or mapping beneath it (a scan of `/proc/*/fd` and `/proc/*/maps`,
which sees the caller's own processes and others' only with privilege; the
runtime and imports run as one service user). A held one stays until the
sweep of a later import's lock, which skips any held `job-*` or
`replaced-*` directory. A runtime that opened the earlier artifact keeps
paging from it (it reopens shards beneath its directory descriptor) and
reads the new content when it next opens the ID. A filesystem without the
exchange falls back to rename aside, rename in; a crash between leaves the
ID absent until re-imported. `llmp import` prints `published <id>` and
notes the replacement and the new content digest on standard error.

An import A/B tags one side: `llmp import --variant TAG` (a plain name)
records `importer.variant`, which enters the identity, so the tagged and
the untagged artifact coexist; delete the loser afterwards
(`rm -r <store>/<id>` while nothing runs it).

### Resealing a store (StableID-2, D-138)

`llmp store reseal --store DIR --map OUT.json [--dry-run] [--events
ARCHIVE/catalog/events]` renames a store's pre-D-138 directories (named by
the content digest, no `content.sha256`) to their stable IDs without
re-importing (`src/import/reseal.h`). It holds the store's import lock
(a dry run takes nothing and writes only the map). A directory is resealed
only when its name is its canonical manifest's content digest and the full
reader accepts it in that form (`Artifact::OpenLegacy`, used by nothing
else). A manifest without `importer.mapping_architecture` (artifacts before
2026-10-22) gets it, with `mapping_version`, only when
`FindImportMapping(container, architecture)` resolves to the one
(architecture, version) every registered mapping that could have produced
the manifest's model architecture from its container records (a dialect's
execution name included), and no configured component mapping accepts the
architecture as a source class (a diffusers pipeline's component keeps its
class name and records the pipeline's image mapping, which reseal cannot
prove). A draft-head drafter (its options digest predates
`draft_head_sha256`), an unprovable mapping, a linked root, anything
unrecognized, a composition whose component is not resealed together with
all of its pre-D-138 components (it still names them), and every directory
of an ID whose existing directory does not open are listed under
`needs_reimport` and left untouched.

The pre-D-138 directory is never modified: the resealed copy is built in
`.staging/job-reseal-<old>` from hard links to its files plus the new
`manifest.json` and `content.sha256`, synced, opened by the ordinary reader
at its new ID and content, then renamed in without replacing anything (or
exchanged with an older directory of the ID); only then is each old
directory renamed into staging and removed. Compositions, their
`components[].artifact` rewritten through the map, publish before
artifacts, so an interruption leaves the unfinished artifacts in their
pre-D-138 form and a rerun recomputes the same IDs; a leftover old
directory whose ID now holds the same content is dropped as a duplicate.
Several directories of one ID: equal content is dropped as a duplicate;
different content keeps the newest (this host's archive catalog import
event, keyed by content, else the manifest's modification time) and reports the
dropped ones under `dropped`. The map (`{"artifacts":{old:new},
"derived":[...],"dropped":[...],"needs_reimport":[...],...}`) is written
before the first rename and again at the end, and a rerun reads back an
existing one's pairs (those whose old directory is gone and stable ID
present); `"complete": true` marks a finished run, the only map
`tools/reseal-apply-map MAP FILE...` accepts to rewrite the v1 ID tables'
values (`artifacts` values and composition pairs; never keys).

### Historical ModelOpt publication evidence (M3.6)

The following checkpoint-specific implementation and publication evidence
predates the generic route in D-125; current targets and drafters use the
registered mapping and both carry stored specs.

The former writer API also consumed closed native ModelOpt target multipart plans.
It routes whole source members into canonical parts and contiguous expert
slices, preserving the source encoding through numeric gathers and planned
head permutations. Its metadata payment includes route cursors and all
expanded expert placements. Semantic parameter receipts are checked again
from the same authenticated source stream. Planned transformations become
applied-fold receipts only after complete source and destination coverage;
publication and verified reuse use the same path as copy-only plans.
The pinned target passed actual publication on a Spark (2026-10-12): all
38 source-file hashes authenticated, 103,797,070,596 weight bytes preserved,
and all 25 files and 66,261 chunks verified. Every byte of all 468 permuted
parts matched an independent destination-order oracle. The CLI selects this normalizer only for safetensors with architecture
`qwen3_8_flash_next` and quantization `modelopt MIXED_PRECISION`; the complete
source contract must then pass normalization. Rejection does not fall back to
another mapping. Ordinary and archived inputs share the existing writer,
verified-reuse and archive-event flow, with no new flags. This dispatch does
not admit a runtime model. Actual CLI evidence covers metadata funding
refusal at 1 MiB and 512 MiB without store creation and funded ordinary-source
publication at the default 4 GiB metadata ceiling. Published receipts match
all 38 pinned complete source hashes; all canonical bindings and the complete
468-part permutation oracle passed under the 8 GiB, zero-swap hard domain.
The ordinary-source control compares pins after publication; archive inputs
also require their supplied hashes during streaming.

The native ModelOpt target's manifest names its mapping's architecture,
`qwen4exp` (2026-10-15; earlier imports named `config.json`'s
`qwen3_8_flash_next`, which no mapping or admission profile matches; the
MLX target likewise, not `qwen4_exp`). A row table of several parts (its
n-gram table's NVFP4 codes, block scales and tensor scale) gets a group a
part, since a row-paged part owns its group alone; one-part tables keep one
group, so no earlier artifact's layout changes.

Since 2026-10-15 the ModelOpt target and drafter carry the converted
form's expert and n-gram layouts in v1 (engine-components.md, "The scale-atom layout and
the importer's expert relayout"). Their routed experts are relaid out
from `split` into `scale_atoms`, recorded as one `relayout` from `split`
over every layer's `blk.L.ffn_gate_up_exps.weight` (codes, gate's 640 rows
then up's, `stacked` 2) and `.weight_scale` (block scales in atoms) and
`blk.L.ffn_down_exps.weight` and `.weight_scale`; each projection's
per-expert tensor scales are a resource, `blk.L.ffn_{gate,up,down}_exps.weight_scale_2`
(F32 `[512]`, gathered by the indexed assembly's `kScalars`). In each expert
group the stacked table's codes and scales come first, then down's, back
to back (the grouped GEMM's slot; the writer orders a group's stacked
tables first, and admission checks the offsets). The n-gram table is
relaid out too, into `row_interleaved` (each row's 80 code bytes, then its
10 scales: one read a paged row, as the converter wrote it), its 128 split
row blocks routed lane by lane (`PartRoutePlan::Strided`), recorded in the
same `relayout` with its tensor scale. Besides the head reorder, the
target carries the importer's parameter folds (D-108 as amended:
small per-channel parameters may be stored derived, in F32, when that
removes run-time work; bulk weights never widen), chosen by the role each
tensor binds (`import/parameter_folds.h`), never by architecture:
`norm.plus_one` over the 148 norms its components read zero-centered
(1 + w) and `ssm.a_neg_exp` over the 36 layers' A (-exp(A_log), computed
in double and rounded once, under the head reorder), recorded as applied
folds; the mapping's zero-centered and `a_log` flags then do not apply
(`ParamRule::unless_fold`). They add 2,069,888 bytes (about 0.002% of
the weights). Every other byte count is the source's. Native ModelOpt
targets and drafters imported before these relayouts and folds must be
re-imported: their inventories, admission profiles and spec digests
changed.

`llmp import SOURCE --store DIRECTORY --target TARGET_ID --component mtp [--draft-head IDS]`
publishes the same checkpoint's MTP drafter instead of its target, validating
the composition against the stored target artifact selected by `--target`
(`import/modelopt_qwen38.h` `NormalizeModelOptDrafter`; historical M3
implementation, superseded by the generic mapping importer): architecture
`qwen4exp-mtp`, container `safetensors`, no `spec.json` (a drafter that
reads its target, D-113; serving composes it with the target's spec), one
fold (`norm.plus_one` over its nine norms, by role as the target's) and
one relayout. Its sources are the checkpoint's configuration
documents (`config.json`, `hf_quant_config.json`,
`model.safetensors.index.json`) and the shard holding every `mtp.*`
tensor; no other shard is read or listed. Its tensors keep their source
encodings under the drafter's converted names (`qwen4exp-mtp`'s, below):
BF16 linears; its norms' 1 + w in F32, as the converted drafter's; the
shared expert's gate reshaped to `[2560]`; and the routed experts relaid
out as the native target's (above): `blk.0.ffn_gate_up_exps.weight` and
`.weight_scale`, `blk.0.ffn_down_exps.weight` and `.weight_scale` in
`scale_atoms` (one recorded `relayout` from `split`), and the three
`blk.0.ffn_{gate,up,down}_exps.weight_scale_2` vectors. With `--draft-head IDS` the drafter also
holds a selected head: IDS is untrusted input read whole (one decimal token
ID a line, strictly ascending, each below the 248,320-token vocabulary, at
most that many lines, `\n` or `\r\n` line ends; a safe file name that is
no checkpoint file's), the head's BF16 rows are gathered from
`lm_head.weight` in the list's order as `draft_output.weight`
(`[2560, n]`), and the token map is `draft_output.ids` (I32 `[1, n]`),
which the writer derives from the list file after streaming it against its
whole-content receipt. Such a drafter lists the head's shard and the list
file among its sources, and its importer's `options_sha256` is the SHA-256
of `{"component":"mtp","draft_head":"<file name>","draft_head_sha256":"<its
SHA-256>"}`, so the artifact ID (D-138, which takes the options digest but
not a non-weight source's) changes with the list's name and bytes. Without a head, the options are empty, as every
other import's. The runtime admits a drafter with Mia's 47,172-ID list
by its approval row (`runtime/approvals.cc`): the pinned files above with
the head's shard and that list, its complete tensor inventory, the fold
over exactly its nine norms and the relayout over exactly its four expert
tables (their records' digests) and their slot, and its composition with
the approved native target; the map's content is checked when it is read.
Another list's drafter, or one without a head, has no approval yet. Every
published tensor, the expert tables' slices and the folded norms included,
equaled the v0 drafter `8600a998…`'s byte for byte (a check retired with v0
serving in slice 4b; a re-import reproduces its ID, `verified`). It serves with its approved v1 target
([qwen-modelopt-v1](experiments/m36-numerical-audit/qwen-modelopt-v1.md)).
The importer refuses a source outside the closed domain, a missing or
mismatched `mtp.*` descriptor, a head without `lm_head.weight`, and a list
that is not strictly ascending within the vocabulary.

The explicit metadata budget covers normalization plus writer working
storage, excluding the container readers' bounded input storage. It is an
allocation ceiling, not process or runtime memory admission. Re-import and
execution qualification remain N5; producing a valid artifact does not claim
a newly admitted checkpoint.

*2026-10-11:* actual Gemma 2 Q8_0 import and verified reuse matched all
288 tensor payloads (2,778,448,896 bytes), 1,340 chunks and the same artifact ID;
79 focused tests and the final combined checks passed: 2,530 native,
1,985 CPU, all 114 model tests and quality gates, with no skips. Main build, 43 integration checks and quality gates passed.

## Terms

- **Artifact.** One directory holding one model representation, named by
  its identity (D-138); its content, named by the content digest, is
  immutable, and a re-import replaces it as a whole.
- **Group.** A dependency group: bytes that page in together. Examples are
  one dense layer's tensors, one expert's private weights in one layer, a
  row table or the output head. A group is **one contiguous file range**
  whose start and stored length are multiples of the profile's file
  alignment (4 KiB). A group never spans shards.
- **Chunk.** A group-relative 2 MiB slice of a group: `[k·2 MiB, min((k+1)·2 MiB,
  stored))`. Chunks are the unit for integrity records, closures and
  independent backing handles. They are **not** a read size: reads are
  contiguous file runs that may cover many chunks and groups.
- **Resource.** A named logical byte range inside a group, with a
  representation descriptor. Expert slices are resources that an expert
  array expands.
- **Profile.** The fixed alignment and container parameters. v0 has one,
  `spark-v0`. The manifest's `layout` object must equal it exactly.

D-035's "2 MiB aligned payload extent" now lives only in memory: when backing
uses independent 2 MiB handles, each chunk gets its own handle. On disk,
groups start at 4 KiB, so no file space pays for 2 MiB padding (D-056).

## Directory, identity and publication

```text
<installed store>/<artifact-id>/        artifact-id = identity digest (D-138)
  manifest.json                         root: versions, profile, sources, file list
  content.sha256                        the content digest (D-120 canonical manifest digest)
  index.json                            resource index (groups, resources, chunk hashes)
  data/00000.safetensors ...            immutable payload shards
  meta/...                              source metadata: tokenizer, config, template
```

An artifact is self-contained (owner, 2026-11-16): import carries everything
serving needs, so the source checkpoint may stay only on the NAS archive or be
deleted. Kept by role, whatever the model: tokenizer files and maps
(`tokenizer.json`, `tokenizer_config.json`, `tokenizer.model`,
`special_tokens_map.json`, `added_tokens.json`; `vocab.json` and `merges.txt`
when there is no `tokenizer.json`), generation defaults, chat templates and
processor or media configs (`preprocessor_config.json`,
`processor_config.json`, `image_processor_config.json`,
`video_preprocessor_config.json`, `feature_extractor_config.json`). GGUF keeps
`meta/<stem>.kv.gguf` (tokenizer and template inside); a composition keeps
`meta/<role>/<name>` per role (v2).

- Import writes into a private `.staging/job-<digest>` directory under the
  store, holding an exclusive `flock` on `job-<digest>.lock` throughout.
  Source identity covers every input file: checkpoint files, the
  `config.json` that decides a safetensors architecture, and every metadata
  file kept in the artifact. A kept file is a verbatim source file published
  under its own name, and the verifier checks that coverage: each
  `meta/<name>` must match the size and digest of the source entry `<name>`,
  and each `meta/<stem>.kv.gguf` needs a source `<stem>.gguf`. The
  content digest covers source and metadata content and the converter; the
  ID only the identity (D-138), so a different import of the same identity
  replaces the published one. A restarted import of the same inputs
  replaces its own leftovers. A startup sweep removes only leftovers whose
  lock is free, and refuses a symlinked `.staging`. Released lock files
  stay behind; they are harmless. The job checks the sources against the
  identities recorded at download (D-054), re-confirms planned ties on the
  bytes being imported, and re-parses the hashed sources, requiring the
  plan's tensor table and metadata. In the same reads that hash each file,
  the identity pass also digests:
  - each exact header range the planner parsed (which must match the digest
    recorded at parse time);
  - each kept key/value range;
  - every byte range to be copied, and every tie candidate.

  Every copy is checked against its digest, and the sources are hashed again
  after writing. So the
  published bytes are exactly those the recorded source identity covers.
  Source parts must agree on every metadata key other than `split.*`.
  It then verifies the complete staged artifact exactly as an installer
  would, flushes every file and the `data/`, `meta/` and job
  directories, publishes with one `rename` to the artifact ID, and flushes
  `.staging` and the store. If the ID already exists, that copy is reused
  only if it opens with the same content digest; otherwise it is replaced by
  an atomic exchange ([above](#identity-content-and-replacement-stableid-d-138-owner-2026-11-17)).
  A published name is exactly 64 lowercase hex characters. Staging
  directories are never listed, loaded or archived, so an interrupted
  multi-shard import never appears installed. The unit tests simulate a
  crash after the first shard. In the runtime, a job renames only after
  the runtime grants it, and conflicting publication and removal of one ID
  never overlap
  ([job rules](architecture.md#import-install-and-archive-jobs)).
- Removal renames `<id>` to `.staging/remove-<id>-<generation>` while
  holding `remove-<id>-<generation>.lock`, flushes `.staging` and the
  store, then deletes that directory. A crash therefore leaves either the
  published artifact or a leftover that the startup sweep removes once its
  lock is free.
- The artifact ID is the digest of the identity document (D-138); the
  content digest is that of the canonical manifest with `importer.build`
  set to `"unknown"` (D-120), not the exact stored manifest bytes. Import is
  deterministic: canonical JSON (sorted keys, no insignificant whitespace,
  one trailing newline, lists in a defined order), no timestamps and no host
  paths. Every string is ASCII from a fixed pattern that excludes `"` and
  `\`, so the canonical bytes don't depend on a JSON library's escaping. Lists are ordered: `source` by
  name, `files` by path, `transformations` by their canonical JSON,
  `resources` by (group, offset), `expert_arrays` by (first group, offset),
  and alias roles after the canonical name, sorted.
  Each shard header is fully determined by the index. The same sources,
  converter and options give the same content digest, so one content has
  one digest; the same identity gives the same ID whatever the converter.
  D-054's archive and peer replication key on the ID and the content
  digest; both travel over the authenticated session, the received manifest
  is verified against both and the bytes against the manifest.
- The directory holds exactly the files that `manifest.json` lists plus
  `manifest.json` and `content.sha256`, and only
  the `data/` and `meta/` subdirectories. Files are regular; there are no
  symlinks inside the artifact and no other directories. The root itself
  may be reached through a link and files may have other hard links (an
  artifact kept on another drive, a deduplicated store; D-056 as amended
  on 2026-10-09: who may change the store is the filesystem's business).
  Paths match `index.json`, `data/NNNNN.safetensors` or `meta/<safe name>`.

## Container: safetensors shards

The data shards are valid safetensors files, so standard tools can list,
hash and read every stored tensor. The pinned upstream reader (0.8.0) reads
every entry of the built artifacts, pads included, byte-for-byte. Shard
rules:

- The 8-byte header length plus the JSON header are padded with trailing
  spaces so that the data section starts at a multiple of 4 KiB. Upstream
  explicitly allows whitespace padding for aligning the data section. The
  header must stay under the upstream 100,000,000-byte limit. The largest
  planned shard header is 0.97 MB (Qwen3.8), with a 4 GiB shard target.
- The header is exactly the one the index implies: compact ASCII JSON with
  `__metadata__` first (`{"format": "jitllm-shard", "format_version": "0"}`),
  then entries in offset order, with a single pad per gap numbered in order,
  followed by spaces up to the smallest 4 KiB-aligned data offset. The
  verifier rebuilds these bytes from the index and compares them.
- Entries are contiguous and cover the data section, as upstream requires.
  Each resource is one entry named by its resource name. Expert slices are
  named `<source tensor>#<expert>`. Gaps, including backend over-read
  ranges, are explicit zero entries named `~pad.<n>` with dtype `U8` and
  shape `[length]`. Resource names match `[A-Za-z0-9_][A-Za-z0-9_.-]*`, so
  they cannot collide with `~pad.` or `__metadata__`.
- Types that safetensors expresses natively (F32, F16, BF16, I8, I16, I32,
  I64, F64) keep their dtype and shape; GGML shapes are reversed into
  row-major order. GGML block-quantized payloads are `U8[bytes]`. **The
  llmpalooza index, not the container dtype, is the authority** for
  representation (D-052).

Why safetensors over GGUF (D-056): both are reusable, and both require
contiguous entries. The pinned GGML reader (`gguf.cpp:780`) checks that each
tensor starts at the running, alignment-padded sum. safetensors wins on four
counts:

- Its header is the smallest parser surface: a length plus JSON, and llmpalooza
  needs a JSON parser for its APIs anyway.
- Its reference validation is linear. The pinned GGUF reader checks for
  duplicate names in O(n²) (`gguf.cpp:655`), and Qwen3.8 would have 124,227
  entries.
- It explicitly supports aligning the data section.
- EXL3 sources and the Hugging Face ecosystem already use it.

GGUF's typed GGML blocks would give tools nicer listings. They would also
be a second, GGML-only type authority, which D-052 rejects. GGUF remains the
**source-metadata** carrier (below).

## manifest.json

Keys are strict at every level: unknown or missing keys, wrong JSON types
(`false` is not `0`), floats, non-finite numbers, duplicate keys, a BOM or
non-UTF-8 text, and non-canonical formatting are rejected. No valid string
needs a JSON escape, so the native reader refuses any escape outright
(`canonical`). The prototype refuses it too, under the first rule it
reaches: `json` for an invalid escape or a later syntax error, a check
made before canonical form, `canonical`, or the field's rule.

| Key | Content |
| --- | --- |
| `format`, `format_version` | `"jitllm-artifact"`, `0`. Readers accept exactly the versions they implement; anything else is `unsupported-version` → re-import |
| `experimental` | Must be `true` until D-018's gate records a compatibility policy |
| `layout` | `{profile: "spark-v0", profile_version: 0, file_alignment: 4096, chunk_bytes: 2097152, member_alignment: 256, container: "safetensors", byte_order: "little"}`; any difference is `unsupported-profile` → re-import. A node checks provider compatibility with the profile before accepting an artifact (D-054). `member_alignment` 256 is load-bearing: the Qwen-Image pipeline's cuBLAS products take weights in place and rely on 256-byte operands (`kernels/ggml/mul_mat_cublas.cu`; the M3 `kernels/image/` library this note first cited was retired in M3.6), so the importer must keep guaranteeing it (owner, 2026-09-29) |
| `model` | Architecture, expert count (equals every expert array's count), sorted representation families present (`ggml`, `exl3`, `plain`), which must equal the families the index uses |
| `source` | Every source file's name, size and SHA-256. They must match the identity recorded at download (D-054) |
| `transformations` | Lossless import transformations: `dedupe-identical` (resource, role, and the digest that proved identity) and `expert-slice` (tensor, count). They must describe the index exactly: one per tied role, one per expert array |
| `converter` | Importer name and version; M5 adds its build identity and an options digest |
| `files` | Path, role (`index`, `shard`, `source-metadata`), size and SHA-256 of every other file; exactly one `index.json` |

## index.json

| Key | Content |
| --- | --- |
| `format`, `format_version`, `file_alignment`, `chunk_bytes`, `member_alignment` | Must match the manifest profile |
| `shards[]` | `path`, `data_offset` (4 KiB multiple), `data_bytes`, `header_sha256` over the bytes before the data section |
| `groups[]` | `kind` (`table`, `layer`, `expert`, `global`, `head`), `layer` (integer for `layer`/`expert`, otherwise null), `expert` (integer for `expert`, otherwise null), `shard`, `offset` within the shard data section, `used_bytes` (end of the last readable range), `stored_bytes` = `used_bytes` rounded up to 4 KiB, `first_chunk`. Groups tile each shard's data in order, and chunks are numbered in group order |
| `resources[]` | `name`, `group` (never an expert group), `offset` (256-byte multiple within the group), `bytes` (must equal the size `repr` implies), `readable_bytes` (the backend over-read rule below, exactly), `roles` (canonical name first, then tied aliases; every role bound once), `repr`, optional `access: "rows"` |
| `expert_arrays[]` | One record per sliced 3D expert tensor per layer: `name`, `layer`, `count` (= `model.expert_count`), `first_group`, `group_offset`, `slice_bytes`, `readable_bytes`, `repr` of one 2D slice. All arrays of a layer share the same `count` consecutive expert groups, in expert order and of equal size, at the same offset in each; every expert group is covered, and each (layer, expert) appears once |
| `chunk_sha256[]` | One digest per chunk, over its stored bytes (last chunk ≤ 2 MiB) |

Readable ranges of resources never overlap, and bytes between `bytes` and
`readable_bytes` are zero pad. Representation descriptors:

- **GGML:** `{family: "ggml", type, ne}` with a known type, 1–4 positive
  `ne`, and `ne[0]` a multiple of the block. For an expert slice, `ne` is the
  2D per-expert shape. **Over-read:** pinned GGML CUDA allocates, zeroes and
  may read `row_size(512 − ne[0] mod 512)` bytes past a quantized tensor whose
  `ne[0]` is not a multiple of 512 (`common.cuh:186`, `ggml-cuda.cu:763-771`,
  `ggml-cuda.cu:917-921`). v0 therefore sets `readable_bytes` to include it
  and reserves those bytes as zero padding inside the same group. Each
  expert slice gets its own, so an over-read never reaches another expert's
  chunk. The planned library carries 1.54 MB of this padding in Gemma 4 and
  5.35 MB in Qwen3.8; the other five models need none.
- **EXL3:** `{family: "exl3", role, dtype, shape}`. A trellis (`I16`,
  `[k/16, n/16, 16·K]`) adds `k_bits` (K), `in_features`, `out_features` and
  `codebook`, taken from marker presence, never from the marker's value.
  Rates are per tensor; there is no global bitrate. v0 accepts only what the
  fixtures cover: codebook `mcg` with K ∈ {4, 5, 6, 8}, full-length FP16
  `suh`/`svh` side vectors, and a 4-byte `I32` `mcg` marker, kept so the
  source maps losslessly. Every trellis must have its `suh` (length
  `in_features`), `svh` (length `out_features`) and marker, and no side
  vector or marker may appear without its trellis. Packed-sign `su`/`sv`,
  other codebooks and other rates are rejected by the importer and the
  verifier until their own fixtures exist (exl3-bringup.md). **Over-read:**
  none, so `readable_bytes` = `bytes`. Backend-proof P3 ran every
  projection of both fixtures, on every path upstream takes (packed GEMM
  and GEMV, fused gate/up, reconstruction and its fused form) at its
  forced plans, with each trellis, side vector, bias and activation flush
  against an unmapped VMM granule on either side: no kernel faulted, and
  every output was upstream's
  ([report](experiments/backend-proof-p3/README.md#placements-alignment-and-over-read)).
  A GPU unit test extends the probe, with random weights at every linear
  shape and rate of both fixtures, to the packed variants those plans
  never launched: the GEMV's wide configuration and its two-to-eight-row
  mode, every GEMM and multi-GEMM tile shape each shape takes (tile
  shape 4 takes none of them, so it ran on a synthetic 896 × 1,024) and
  grids below the co-resident limit. Other rates, codebooks, kernels or
  shapes need their own probe.
- **Plain:** `{family: "plain", dtype, shape}`, for non-quantized EXL3-side
  tensors (BF16 embedding, norms). A name ending in an EXL3 part suffix
  (`.trellis`, `.suh`, `.svh`, `.su`, `.sv`, `.mcg`, `.mul1`) must have the
  `exl3` family.
- **Row tables:** a resource with `access: "rows"` must be 2D. Its row
  count and row size come from `repr`, never from the caller, and lookups
  reject out-of-range row IDs.

## Import layout rules (v0 importer policy)

These rules produced the measured layouts. The verifier enforces the
structural rules above: alignment, tiling, bounds, no overlap, sizes
implied by representation, over-read, EXL3 closure and expert-array
structure. Grouping choices are importer policy and can change without an
ABI change. A group's `kind` and `layer` are placement labels: the runtime
binds tensors by role and representation, never by these labels.

1. **Dense layers:** all of a layer's non-expert tensors form one group, in
   source order, 256-byte aligned. Norms, biases, routers, shared experts
   and hash tables pack between the large matrices. No tensor is padded to
   2 MiB.
2. **Routed experts:** a 3D GGML expert tensor (`ffn_{gate,up,gate_up,down}_exps.weight`
   with `ne[2]` = expert count) is sliced along its outer axis. Each slice
   is contiguous in the source. All projections of expert *e* in layer *L*
   form one group, so an expert's closure is **one contiguous 4 KiB-aligned
   file range**. Small expert-axis vectors that kernels index by expert,
   such as Gemma's per-expert `ffn_down_exps.scale`, stay whole in the
   layer group.
3. **Row tables:** token and per-layer embeddings are their own groups with
   `access: "rows"`. A tied embedding that is also the output head goes in
   the head group.
4. **Ties:** candidate head/embedding pairs with equal type, shape and size
   are hashed. Byte-identical ones are stored once, with both roles and a
   `dedupe-identical` transformation. Equal names or shapes alone never
   imply a tie.
5. **Globals:** the final norm, RoPE factors and similar tensors pack into
   the head group, or into a small `global` group when there is no stored
   head.
6. **Shards:** groups are placed in execution order into shards of at most
   4 GiB of data (a larger group gets its own shard). Shards are a transfer
   and filesystem unit, not a paging boundary.
7. **Source metadata:** for a GGUF source, the original header through its
   key/value section is kept with `n_tensors` set to 0. That is a valid,
   zero-tensor GGUF carrying the tokenizer, template and hyperparameters
   byte-for-byte; upstream `gguf-py` read every field of the Qwen2.5 and
   Gemma sources identically (only `tensor_count` differs, by design). The
   verifier checks that its `general.architecture` and expert count agree
   with the manifest. For safetensors sources, the importer keeps the
   metadata files it is given (the prototype's `--meta`; the EXL3 builds
   passed `config.json`, tokenizer files and the quantization config)
   verbatim. `config.json` is also part of the hashed source identity. The
   native importer keeps `tokenizer.json`, standalone `tokenizer.model`,
   `tokenizer_config.json` and chat-template files as source metadata. The
   runtime reads supported tokenizer pipelines natively, preferring JSON
   when present, and applies the kept special-token configuration; it does
   not require a conversion or a configuration override. See
   [tokenizer.md](tokenizer.md) for the reader contracts.

### Qwen3.8 Flash Next (ModelOpt NVFP4 and MXFP8)

M3's importer for this checkpoint (`artifact-layout/modelopt_qwen38.py`)
writes the same container, index and groups, but not the source's bytes
verbatim: it repacks them, losslessly, into what the kernels read, and its
converter version names the module's SHA-256. No transformation is
recorded for a repack (the manifest's kinds are the two above); the
converter identity is the record. Resources are named as llama.cpp's
`qwen4exp` tensors.

- **Routed experts:** ModelOpt NVFP4 (codes with element 2i in a byte's low
  nibble, E4M3 scales per 16 elements in a separate tensor, one F32 global
  scale), one expert group per expert, in the CUTLASS layout
  ([below](#executable-views)): four expert arrays of GGML `I8` bytes
  packed from the group's start, `blk.L.ffn_gate_up_exps.codes`
  (`[w/2, 2f]`: gate's f rows then up's, ModelOpt's code bytes verbatim),
  `blk.L.ffn_gate_up_exps.scales` (`[512, atoms]`: their E4M3 scales in
  CUTLASS's swizzled 512-byte atoms), then `blk.L.ffn_down_exps.codes`
  (`[f/2, w]`) and `.scales`. The global scales are F32 `[experts]` vectors
  in the layer group (`…_exps.weight_scale_2`), applied after each product.
  The first Qwen3.8 import (`67617f87…`, still readable) wrote GGML
  `NVFP4` slices instead (`block_nvfp4`: 64 elements, 4 scale bytes, then
  32 code bytes, byte j of a 16-element sub-block holding elements j and
  j + 8), as expert arrays `blk.L.ffn_{gate,up,down}_exps.weight`; the
  M3 runtime bound either (v0 serving ended with slice 4b, D-118).
- **MXFP8 matrices** (attention, linear attention, the shared expert, the
  indexer's fused q/k projection) stay in the checkpoint's layout as plain
  resources: `X.weight` (F8_E4M3 `[out, in]`) and `X.weight_scale` (U8, E8M0,
  `[out, in/32]`).
- **The n-gram table:** its 128 shards concatenated into one row table,
  `per_layer_token_embd.weight` (plain U8 `[320,001,536, 90]`, `access:
  "rows"`), each row its 80 code bytes then its 10 E4M3 scales, so one row
  is one contiguous read; its global scale is a plain F32 `[1]`. The hash's
  constants are plain I64 resources of the n-gram layer.
- **Linear attention** reorders its value heads from grouped to tiled order
  (llama.cpp's converter's rule), rows or column blocks moving whole with
  their MXFP8 scales.
- **Everything else:** BF16 matrices keep their bytes as GGML `BF16`; norms
  become F32 with the model's (1 + w) folded in (all but linear attention's
  gated norm); A becomes −exp(A_log), and dt_bias and the convolution
  kernels F32.

### Qwen3.8 Flash Next (GGUF)

A GGUF quantization of the same model (unsloth's UD builds,
ISTA-DASLab's GSQ-RCO and others; llama.cpp's `qwen4exp` tensors) needs no
importer of its own: `import_m3.py build` takes it through layout.py's
GGUF path verbatim, as DeepSeek's GGUF. Every tensor keeps its GGML type
and bytes; each layer's `ffn_{gate,up,down}_exps.weight` is sliced into
one expert group per expert (rule 2; the down slices' 640-value rows
reserve GGML's over-read); `per_layer_token_embd.weight` (the 28.8 GB
n-gram table, IQ4_NL `[160, 320,001,536]` in UD-IQ3_XXS, 90 bytes a row)
is a row table (rule 3); and the first shard's header is kept as
`meta/<stem>.kv.gguf` (rule 7). The M3 runtime bound it as Qwen3.8's GGUF
form, detected by that table being a GGML representation (v0 serving
ended with slice 4b, D-118):

| Role | GGUF tensors (UD-IQ3_XXS's types) | What the binding takes |
| --- | --- | --- |
| Attention, linear attention, shared expert, PLE projections, mixers | `attn_{q,k,v,output}`, `attn_qkv`, `attn_gate`, `ssm_out`, `ffn_{gate,up,down}_shexp`, `ple_{key,value}`, `hc_*_{down,up}` (Q6_K, Q8_0) | Any GGML type, its shape exact; the graph refuses a type this build's products do not take |
| Indexer projection | `indexer.q_proj` `[2560, 512]`, `indexer.k_proj` `[2560, 128]` (BF16): llama.cpp's converter splits the checkpoint's fused one | Two linears (the ModelOpt form's fused `indexer.qk_proj` is one) |
| Router, β/α, HC inject, shared gate | `ffn_gate_inp`, `ssm_{beta,alpha}`, `hc_*_inject`, `ffn_gate_inp_shexp` (F32) | Any type; the shared gate F32 or BF16 |
| Routed experts | `ffn_{gate,up,down}_exps` expert arrays (IQ2_S gate/up, IQ3_S on one layer, IQ4_NL down) | GGML's layout at the slab's uniform stride, no global scales |
| Norms, convolutions, recurrence | `*_norm`, `ssm_conv1d`, `ple_conv1d`, `ssm_dt.bias`, `ssm_a` (F32, (1 + w) folded, A = −exp(A_log), value heads tiled) | F32, exactly as the ModelOpt importer writes them (it follows the same converter) |
| Token table, head | `token_embd`, `output` (Q6_K) | Any type |
| n-gram table | `per_layer_token_embd` (IQ4_NL) | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 or IQ4_NL (`llmp.qrows.get_rows`), F32, F16 or BF16, or a 256-value block type GGML's `get_rows` takes |
| n-gram hash | **metadata**, not tensors: `qwen4exp.ple.layer_multipliers`, `.head_offsets`, `.head_vocab_sizes` | Read from the kept `.kv.gguf` (`artifact/gguf_metadata.h`, the prototype verifier's `_check_kv_gguf` rules), with every hyperparameter the shapes do not fix checked against the compiled profile |

The kept metadata is the first native reader of a `.kv.gguf`'s values
beyond the tokenizer, so it applies the rules above (magic, version 3,
zero tensors, unique non-empty keys, no arrays of arrays, the
`general.*` and `*.expert_count` types, no trailing bytes) and checks
every length against the bytes left.

## Page-in contract

- **Closure.** A resource needs every chunk its `[offset, offset+readable_bytes)`
  touches. A row lookup needs the chunks containing its row, deduplicated.
  An incomplete closure blocks launch (architecture invariants 1–2).
- **Reads.** Missing chunks of the same shard that are adjacent in the file
  coalesce into one direct read. The read is **vectored**: one iovec per
  chunk, each 4 KiB-aligned, into that chunk's own admitted, protected
  destination (a separate 2 MiB handle or a slab slot). A run breaks at a
  resident chunk (never overwritten to bridge a gap), at a shard boundary,
  at a bounded request size, and at the kernel's iovec limit (`IOV_MAX`,
  1,024 on both hosts). This replaces D-035's rule that disk adjacency alone
  never permits one read into scattered destinations: it may, when each
  destination is separately admitted and protected. The run size is a
  tuning value (64 MiB in the prototype), not ABI. In the Python harness,
  fewer, longer requests loaded Gemma faster. D-034's native io_uring
  already reached about 15 GB/s with four 2 MiB reads in flight, and
  natively coalescing brought no gain: the runtime's reader (BP-P1)
  loaded the FP16 fixture 2–7% slower with 64 MiB spans than with one
  read per chunk, at depth 4 through the zone, in ~30% fewer requests
  ([backend proof](experiments/backend-proof/README.md#bp-p1-coalesced-reads)).
  So the reader reads one chunk per request by default, and coalescing
  is an option; the run size stays a tuning value for M3's swap path.
- **No hashing at page-in.** Integrity is established when a file enters
  the installed store: at import/publish, at install from an archive or a
  peer, and by explicit `verify` (D-054). After that it rests on the local
  filesystem's access control, which is the node owner's (D-073 as
  amended on 2026-10-09). A chunk is usable when its read has completed with
  the full length and its destination generation is still current.
  Measured SHA-256 on Spark runs at 2.49 GB/s per Cortex-X925 core and
  2.12 GB/s per Cortex-A725 core, so hashing every read would take about 6
  cores at D-034's ~15 GB/s. Chunk hashes exist so a verify can locate a
  corrupt chunk and so replication can resume.
- **Row reads below a chunk (a runner's path, not the format's).** A plain
  row table may be read by rows instead of whole chunks: M3's Qwen3.8
  runner reads the n-gram table's rows on demand
  ([swap](experiments/fast-swap/swap.md#qwen38-flash-next-on-the-paged-node)).
  The format needs nothing new for it: a row's bytes are its resource's
  offset plus the row index times the row size, the group's chunks are
  consecutive in one shard (the runner refuses a table otherwise), and each
  read is 4 KiB-aligned inside the group's stored range, so it reads only
  bytes the chunks store. What changes is the reader's contract, which
  D-035 asks to be explicit: rows are fetched per chunk of tokens into
  fixed, charged buffers, used by that chunk's job alone and never
  resident as extents, so there is no row residency to validate or evict;
  there is no hashing, as for chunks. The runtime's own reader stays
  chunk-granular (D-056).

## Executable views

Addresses are rebuilt at load and never serialized.

- **Dense GGML / EXL3 / plain:** a resource's view is its backing base plus
  its group offset. That base is contiguous VA over the group's chunks,
  whether they are separate handles mapped side by side or one slab slot.
  A tensor crossing a chunk boundary is contiguous in VA; paging only needs
  both chunks.
- **Routed GGML experts.** Upstream `mul_mat_id` takes one 3D tensor and
  computes expert *i*'s address as `base + i·nb[2]`, with `nb[2]/block_bytes`
  as an integer stride (`mmq.cu:124`, `mmvq.cu:1496`, `mmf.cu:39`,
  `mmvf.cu:689` at the pin). There are two options:
  - **Pointer table (recommended).** Llmpalooza passes a per-expert base-pointer
    table through a build-time kernel patch (D-053). Each expert group can
    then live in any slot or handle. VA equals the backing actually used.
  - **Uniform stride, stock kernels.** Each expert group is remapped at
    `base + e·S`, where `S` is a multiple of 2 MiB and of every projection's
    block size. With Q4_K (144 B) and Q6_K (210 B) blocks in one expert,
    `S` = 630 MiB. That needs 93.5 GiB–37.0 TiB of VA per model
    (table below). One Spark process could reserve 128 TiB in one range and
    about 255 TiB in total, so this is possible but wasteful, and it only
    works with independently mapped handles.

  The artifact supports both: slices sit at the same group offset in every
  expert group, and expert groups are uniform per layer.

  **M3's resident GGML layout** (every expert resident, copied into device
  memory through the landing zone, D-081): uniform stride over a slab,
  stock kernels. Each layer's expert groups are placed in one device
  allocation at `slab + e·S`, `S` the group's stored bytes rounded up to a
  multiple of every expert projection's block size and 16 bytes; the three
  `mul_mat_id` weights are views at `slab + group_offset` with `nb[2] = S`.
  Because the groups are copied, not mapped, `S` need not be a multiple of
  2 MiB: DeepSeek V4 Flash's `S` is 8,064,224 bytes (IQ2_XS and IQ3_XXS
  blocks, 3,296 bytes over the group) on 41 layers, 10,888,976 and
  9,309,200 on the two MXFP4 layers, 37.9 MB (0.04%) over the groups in
  all. The pointer table would need a kernel patch and gives a resident
  model nothing, so it waits for demand-paged dispatch (M7); every layer's
  routed products over the slab equal the reference layout's bit for bit
  ([dsv4-native](experiments/dsv4-native/README.md)). Qwen3.8 Flash Next's
  NVFP4 experts take the same layout: `S` is 2,768,976 bytes on every
  layer (80 bytes over the group), 1.97 MB in all. Its down projection's
  640-element rows are not whole 512-element steps; GGML's products read
  past a row up to the next step, into the next row or, after the last
  expert's last row, into the readable bytes the slice reserves inside its
  group, which the slab holds; the graph marks those weights as padded
  (`kernels/ggml/validate_ext.h`), and their products over the slab equal
  the packed reference's bit for bit ([qwen38-native](experiments/qwen38-native/README.md)).
- **Routed NVFP4 experts, CUTLASS layout.** CUTLASS's block-scaled grouped
  GEMM reads E2M1 codes with element 2i in the low nibble and its E4M3
  scales in a swizzled layout (128-row by 4-scale atoms of 512 bytes), not
  GGML's `block_nvfp4` (four scales, then codes interleaved by 8). The
  Qwen3.8 importer writes each expert group in that layout
  (`kernels/ggml/moe_layout.h`): gate and up as one block of 2f rows, then
  down, codes then scales, 2,764,800 bytes (675 × 4 KiB, so the group is
  stored with no padding and `S` is 2,764,800), which the runtime copies
  or pages in as they are, with no rewrite at load. ModelOpt's codes are
  already CUTLASS's; the scales are a permutation, so the import is
  lossless, and what it writes equalled the harness's former load-time
  conversion of the GGML-layout artifact byte for byte (unit-tested on
  synthetic experts while that conversion existed; every logit of the six
  prompts' 32 steps equal between the two,
  [qwen38-native](experiments/qwen38-native/README.md)). The load-time
  conversion is retired: a relayout happens at import only (AGENTS.md
  rule 11).
  The slab serves CUTLASS's grouped GEMM (prefill) and llmpalooza's vector
  products over the same layout (decode), not GGML's `mul_mat_id`. The
  arrays are GGML `I8` bytes, so the container and both readers are
  unchanged; the binder checks their shapes and that they are packed
  from each group's start.
- **Row tables:** rows keep their source stride, so a `get_rows` view is
  unchanged. Some rows straddle two chunks (below); their lookups need both.

## Worked examples (measured plans of real files)

`Group bytes` is the sum of `used_bytes`: payload, 256-byte alignment gaps
and reserved over-read. `Disk padding` is the share of stored bytes above
that, from 4 KiB group alignment. `Handle padding` is the share of backing
bytes above it if every chunk gets its own 2 MiB handle, which is also what
2 MiB-aligned groups on disk would have stored. Byte counts are exact.
Sources are the pinned files named in the experiment report.

| Model | Groups | Chunks | Group bytes | Disk padding | Handle padding | Shards | Container entries (pads) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B FP16 (tied, deduped) | 25 | 490 | 988,208,640 | 0.001% | 3.834% | 1 | 315 (25) |
| Qwen2.5-0.5B EXL3 4.0 bpw | 26 | 292 | 588,909,056 | 0.016% | 3.831% | 1 | 992 (194) |
| Qwen2.5-0.5B EXL3 4.5 bpw | 26 | 302 | 611,215,872 | 0.016% | 3.493% | 1 | 992 (194) |
| Gemma 4 26B-A4B UD-Q4_K_M | 3,872 | 9,059 | 16,933,382,416 | 0.037% | 10.868% | 4 | 16,194 (7,916) |
| Ornith 1.5 35B Q4_K_M | 10,539 | 11,316 | 21,702,479,872 | 0.001% | 8.549% | 6 | 32,219 (101) |
| Qwen3.8 Flash Next UD-IQ3_XXS | 24,627 | 41,000 | 81,957,145,030 | 0.083% | 4.682% | 14 | 124,227 (49,419) |
| DeepSeek V4 Flash UD-Q2_K_XL | 11,053 | 48,171 | 96,827,192,840 | 0.000% | 4.152% | 23 | 34,419 (196) |

**Dense layer (Qwen2.5 FP16, layer 0).** One group of 29,830,656 used bytes,
stored in 29,831,168 bytes and 15 chunks. The 3,584-byte `attn_norm` shares
chunk 0 with the start of `ffn_down` (8,716,288 bytes, chunks 0–4). The
biases and `attn_k` share chunk 12 with the ends of `ffn_up` and `ffn_norm`.
Consequences:

- **Leased tensor sharing a chunk.** Leasing `attn_norm` protects all of
  chunk 0, so that chunk cannot be reclaimed even if `ffn_down` would
  otherwise be evictable.
- **Chunk-boundary read.** A tensor crossing a boundary, such as
  `attn_output` over chunks 12–13, needs both chunks.
- **Resident holes between misses.** If chunks 0–4 and 8–12 are missing
  but 5–7 are resident, the reads are two runs. The resident chunks are
  never re-read into live backing.

**Tied weights (Qwen2.5 FP16).** `output.weight` and `token_embd.weight`
are byte-identical (SHA-256 `d74257dc…`). They are stored once as
`token_embd.weight` with roles `[token_embd.weight, output.weight]`, in the
head group after `output_norm`: 272,272,896 bytes in 130 chunks. That saves
272,269,312 bytes, 21.6% of the source's tensor payload. The EXL3 fixtures
are not tied: the embedding is BF16 and the head is a K=8 trellis, so both
are stored. Tying is content identity, never a name rule.

**Routed expert (Ornith, layer 0, expert 7).** One group holds `down#7`
(Q6_K, 860,160 B), `gate#7` (Q4_K, 589,824 B) and `up#7` (Q4_K,
589,824 B). That is 2,039,808 bytes stored exactly (a 4 KiB multiple) in
one chunk, and it is one contiguous direct read. Every layer-0 expert group
has the same offsets.

Expert closure sizes across the library (closure bytes include the
reserved over-read of Gemma's and Qwen3.8's slices):

| Model | Closure bytes × layers | Chunks each | Handle padding |
| --- | --- | ---: | ---: |
| Gemma 4 | 3,717,520 × 29; 4,337,296 × 1 | 2; 3 | 11.4%; 31.1% |
| Ornith | 2,039,808 × 21; 1,769,472 × 20 | 1; 1 | 2.7%; 15.6% |
| Qwen3.8 | 1,971,456 × 47; 2,329,856 × 1 | 1; 2 | 6.0%; 44.5% |
| DeepSeek V4 | 8,060,928 × 41; 9,306,112 × 1; 10,878,976 × 1 | 4; 5; 6 | 3.9%; 11.3%; 13.5% |

Expert-view VA per model:

| Model | Uniform stride, one array | Uniform stride, per projection | Pointer table, 2 MiB handles | Pointer table, slots |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 | 103.5 GiB | 93.5 GiB | 15.2 GiB | 13.4 GiB |
| Ornith | 3,397.5 GiB | 1,561.5 GiB | 20.5 GiB | 18.7 GiB |
| Qwen3.8 | 17,838 GiB | 4,396 GiB | 49.0 GiB | 45.4 GiB |
| DeepSeek V4 | 37,897.5 GiB | 2,624.5 GiB | 87.5 GiB | 83.6 GiB |

**Sparse rows (Qwen3.8 `per_layer_token_embd`).** IQ4_NL, 320,001,536 rows
of 90 bytes (28.8 GB), in 13,733 chunks, 23,301.69 rows per chunk. Rows 0
and 1 need chunk 0, row 23,301 straddles chunks 0 and 1, and row 5,000,000
needs chunk 214. 13,427 rows straddle a boundary. An isolated lookup reads
2 MiB for 90 useful bytes (23,302×). This remains D-035's default until
evidence supports smaller reads. The token embeddings amplify
700.9–1,820.4× per isolated row.

**Final tail.** In these plans no group ends exactly on a chunk boundary,
though the format allows it. Mean last-chunk fill is 1.57–1.94 MB for the
MoE models. The smallest is Gemma's 4,096-byte `global` group. Gemma stores no separate head tensor: its output reuses
`token_embd`, which stays a row-table group, so the final norms get their
own group. On disk the tail is padded only to 4 KiB. With 2 MiB handles,
memory holds the rest of the handle. It is charged but never read.

## Compositions

A model of several components, such as an image pipeline's text encoder,
denoiser and VAE, is one ordinary artifact per component and a
**composition** that names them (D-089). Components keep this format
unchanged; nothing is copied between artifacts, so a component two
compositions share is one artifact, stored and verified once.

```text
<installed store>/<composition-id>/     composition-id = SHA-256 of manifest.json bytes
  manifest.json                         format "jitllm-composition", version 0
  meta/model_index.json ...             the pipeline's metadata, verbatim
```

| Key | Content |
| --- | --- |
| `format`, `format_version`, `experimental` | `"jitllm-composition"`, `0`, `true` |
| `model` | `{architecture}`: the pipeline's, model_index.json's `_class_name` |
| `components` | 1–16 of `{role, artifact, architecture}`, sorted by role: the model_index.json entry (`[a-z][a-z0-9_]{0,63}`), the component artifact's ID and its manifest's `model.architecture` |
| `source` | Every kept file's name, size and SHA-256, as recorded at download |
| `converter` | As an artifact's |
| `files` | Every kept file, `meta/<name>` with role `source-metadata`; model_index.json is required |

The rules are an artifact manifest's where they apply: strict canonical
JSON, the directory named by the manifest digest, regular files and no
links inside it, lists in canonical order, each kept file a verbatim recorded source
(and each source kept), the 64 MiB and 128 MiB metadata caps. A
composition has no `index.json` and no `data/`. Its kept files are small,
so opening one always checks their digests. Each component is opened as an
artifact by its ID and its architecture compared with the recorded one.
D-054's installer (M5) is to refuse removing a component a composition
names, and installing or replicating a composition without its
components; nothing enforces that yet.

**Qwen-Image-2.1** (imported on `spark`, 2026-09-28,
[qwen-image-native](experiments/qwen-image-native/README.md)): composition
`eca21baa…` binds `text_encoder` (`qwen3_vl`, 38 groups, 17.53 GB in 5
shards: the token table, 36 layers, and a head group holding the vision
tower and `lm_head`, which the text-to-image path never reads),
`transformer` (`QwenImage21Transformer2DModel`, 33 groups: 32 blocks and a
global group, 14.23 GB in 4 shards) and `vae` (`AutoencoderKLQwenImage21`,
F32 as the checkpoint stores it, 6 groups: the decoder's up blocks and a
global group with the encoder, 1.35 GB), and keeps model_index.json, the
scheduler's config and the processor's nine files. The importer's grouping
policy per component (the prototype's layer pattern and row tables) is
`import_m3.py`'s, and the layout rules above are otherwise unchanged.
Its native v1 import (`llmp import`, 2026-10-16; re-stamped for `"profile":
"spark"` in M3.5 U2; flow/VAE geometry templates re-imported in U8 on
2026-10-22) is composition
`62497918…`: each component keeps the tensors text to image runs (the
text encoder's token table and 36 layers, 15.14 GB in 37 groups; the
denoiser's globals and 32 blocks, 14.23 GB in 33; the VAE decoder's up
blocks and the rest of its decoder, 1.01 GB in 6), and the composition
stores the family spec (`spec/image_family.h`) as its `spec.json`.

## Verification and rejection

`verify` treats the artifact as untrusted input. It parses every document
from the same bytes it hashes, and it fails closed with a named rule on any
of:

- a version or profile mismatch (`unsupported-version`, `unsupported-profile`:
  re-import);
- JSON that isn't strict, typed and canonical (`json`, `canonical`,
  `schema`): unknown or missing keys, wrong types, floats, duplicate keys,
  a BOM or non-UTF-8 text, non-ASCII or unpatterned strings, lists out of
  canonical order or duplicated;
- an artifact name that isn't the manifest digest (`identity`);
- a symlink inside the artifact, a non-regular file, an
  unexpected directory, or a file that is listed but missing or present but
  unlisted (`file-type`, `file-set`, `path`);
- a size that differs from the manifest, checked before any read in both
  deep and shallow mode (`file-size`); a file, header, chunk or
  dedupe-digest mismatch (`hash`, `chunk-hash`); a kept `.kv.gguf` that is
  not a complete zero-tensor GGUF (`meta`);
- groups that don't tile shards, chunk numbering errors, or a resource
  that is misaligned, overlapping or out of its group by its readable
  range (`bounds`, `alignment`, `overlap`);
- a representation that is unknown, unsupported (EXL3 variants above),
  incomplete (EXL3 closure), or implies a different size or over-read than
  recorded (`repr`); any bound name (resource, alias role or expert array)
  with an EXL3 part suffix but not the `exl3` family, or reserved; roles
  bound twice, bound to an expert array's name, or `roles[0]` not the
  name;
- expert groups that are orphaned, duplicated or not uniform, or arrays
  that disagree with each other or with `model.expert_count`
  (`expert-array`);
- a shard header that differs from the one the index implies (`container`),
  or a non-zero pad (`pad`).

Deep verification streams the data in chunk-sized pieces, so its memory
does not grow with group size. Unexpected exceptions become `malformed`,
and I/O errors become `io`, rather than crashing; this is a safety net, and
the typed checks are meant to make that path unreachable. Before anything
is expanded per expert, the prototype verifier caps resources plus expert slices at
2^18 per artifact and each shard header at the upstream 100,000,000 bytes.
Manifests and indexes must be pure ASCII (canonical `dumps` output always
is). Before any JSON is parsed, a linear, copy-free scan bounds nesting depth
(8), bracket balance, arrays/objects (2^19), values (2^21 separators) and
strings (their sum plus one), failing as soon as a cap is exceeded. Its
string matcher cannot backtrack or retry within a string, so escape-heavy
or unterminated strings stay linear; `manifest.json` may not exceed 1 MiB,
`index.json` 64 MiB and kept metadata 64 MiB. The caps are independent and an
artifact must satisfy all of them. Qwen3.8, the largest planned model, uses
about 75,000 entries, 29,000 containers and 460,000 values in a 6.33 MB
index. Kept metadata is checked before the index is parsed; for kept GGUF
keys the type is checked before any value is used, and
`general.architecture` may not exceed 200 bytes. All kept metadata together
may not exceed 128 MiB. Files are opened
non-blocking, so a FIFO swapped in mid-walk cannot stall verification. Raising a cap is a format-version change. Together these keep a small
document from demanding unbounded memory or time. Kept GGUF metadata follows
the pinned `gguf.cpp` rules: no arrays of arrays, non-empty unique keys, and
`general.alignment` a u32 power of two, `general.architecture` a string,
every `*.expert_count` a u32, and every array element type valid even when
the array is empty. In every kept `.kv.gguf` file, an architecture must equal
the manifest's, and any `*.expert_count` must be the manifest architecture's
key with exactly the manifest's count. The native artifact reader (`src/artifact/artifact.h`)
does not parse kept `.kv.gguf` files when it opens an artifact: it checks
only their caps and source coverage, so it accepts one these rules
refuse. Their readers apply the rules when they read the contents:
`artifact/gguf_metadata.h` (a GGUF Qwen3.8 artifact's hash and
hyperparameters) applies them all but the manifest comparisons, which
its caller makes for the keys it reads (the architecture `qwen4exp` and
`qwen4exp.expert_count` the profile's; another architecture's
`*.expert_count` is only type-checked); the tokenizer's reader
(`tokenizer/gguf.h`) applies its own subset. Each resource may carry at most 8
alias roles. The native reader and writer allow up to 2^19 resources,
alias roles and expanded expert part slices combined (D-056, C5). The
limits on unexpanded resources plus arrays, groups and fold bindings
remain 2^18 each. The writer checks the chunk count after packing
the parts in their groups, before allocating the hash table.
Unkept arrays are skipped without being built.
Single links are checked for every file in both modes. The prototype's 104 unit
tests cover each rule with a negative case: the classes found by ten
adversarial rounds (the last clean) and two reviews, plus determinism, the interrupted
import, staging locks and sweep, source and tie re-checks, over-read
reservation, EXL3 variants and closure, closure and row bounds, and
coalescing limits. The oracle is exact because Python integers do not
overflow; the C++ verifier must check every product and sum for overflow
(for example, a shape of `[2^32, 2^32+1]` wraps in unchecked 64-bit
arithmetic). The M5 C++ verifier (the standalone verification tool in
features.md) must match these accept/reject decisions. The importer (native
from M3.6, D-109) must also apply D-009's input validation to the source. Page-in helpers reject
out-of-range groups, chunks, byte ranges and row IDs: token IDs are
untrusted input.

**Re-import.** An experimental artifact is re-imported, never migrated in
place, when:

- its format or profile is unsupported;
- a provider rejects its profile;
- the importer declares its converter version incompatible;
- verification fails.

Re-import creates a new ID. D-054's installer quiesces users of the old
one and removes it. The source must remain available (D-018).

## Version 1

The native importer's format (D-113; D-108's formats, D-109's spec in
the artifact). Experimental under D-018 like v0. Since M3.5 U2, the reader
(`artifact/artifact.h`, `composition.h`) accepts only v1 artifacts
(`llmp-artifact`, `llmp-index`) and v1/v2 compositions (`llmp-composition`),
refusing v0 (`jitllm-*`) as `format` and any other version as `unsupported-version`
(D-118, D-121), while keeping the same groups, chunks, placements, row lookups
and read plans that v0 introduced.

**What stays v0's.** The directory layout, staging and one-rename publication, the walk's rules
(only `data/` and `meta/`, regular files, no links inside, exactly the
listed files), the safetensors shards and their header rules, the
layout geometry (`file_alignment` 4096, `chunk_bytes` 2097152, `member_alignment` 256, renamed from `"profile": "spark-v0", "profile_version": 0` to `"profile": "spark", "profile_version": 1` in M3.5 U2), groups tiling each shard,
4 KiB group alignment, 2 MiB chunks numbered in group order, 256-byte
resource alignment, over-read reserved inside a resource's own group,
tied resources stored once, expert arrays over uniform expert groups,
chunk digests, kept metadata and its source coverage, and every cap.
Native manifests additionally admit safe UTF-8 filenames with minimal JSON
quoting (identifiers keep their narrower patterns). Identity follows D-120:
hash the canonical manifest with only `importer.build` set to `"unknown"`;
the stored manifest keeps the actual build. Legacy v1 raw-manifest IDs are not
accepted; artifacts must use the canonical identity above. What changes:

```text
<installed store>/<artifact-id>/        artifact-id = SHA-256 of the D-120 canonical manifest
  manifest.json                         format "llmp-artifact", format_version 1
  spec.json                             the model spec (optional), hashed in the manifest
  index.json                            format "llmp-index", format_version 1
  data/00000.safetensors ...            __metadata__ {"format":"llmp-shard","format_version":"1"}
  meta/...                              kept source metadata, as v0
```

### manifest.json (v1)

| Key | Content |
| --- | --- |
| `format`, `format_version` | `"llmp-artifact"`, `1`. Any other format (including v0's `jitllm-artifact`, D-118 / M3.5 U2) is `format`; any version of `llmp-artifact` other than `1` is `unsupported-version`, the error's item the version found: a later one needs a later runtime, an earlier one a re-import |
| `experimental`, `layout` | `true`, and `{profile: "spark", profile_version: 1, file_alignment: 4096, chunk_bytes: 2097152, member_alignment: 256, container: "safetensors", byte_order: "little"}` (renamed from v0's `spark-v0` profile in M3.5 U2, D-121) |
| `model` | `{architecture, container, expert_count}`: the architecture and expert count as v0's; `container` the reader the importer read the checkpoint with, one of `exl3`, `fitq`, `gguf`, `mlx`, `pytorch_zip` and `safetensors` (a table, not a pattern: a mapping's folds depend on the container, so one this build does not know is `schema`, never read as another). `.fitq` (FITQ 1.0) and `fitq_manifest.json` + `.safetensors` (FITQ 2.0) both record `container: "fitq"` and identify weight sources by `.fitq` or `.safetensors` (D-138). No representation families |
| `source` | As v0, with safe UTF-8 plain filenames (no separators, dot entries or control characters), JSON-quoted |
| `transformations` | v0's `dedupe-identical` (ties, and shared input orders below) and `expert-slice`, which must describe the index exactly; and `fold` / `source-fold` `{kind, fold, tensors}` and `relayout` `{kind, from, tensors}` (below). In canonical order by each record's canonical JSON |
| `importer` | `{name, version, build, options_sha256}`: what made the artifact (text fields as v0's converter's; the SHA-256 of the options it ran with), so content and semantics determine the ID while the actual build remains provenance (D-120) |
| `files` | As v0, plus at most one `spec.json` with role `spec` |

**Folds and relayouts.** A `fold` record names a fold catalog entry
(spec.h's `Folds()`: `norm.plus_one`, `ssm.a_neg_exp`,
`gdn.value_heads_tiled`, `attn.softplus_scale` (log(1 + exp(w)) of a
Gemma 4 audio tower's `per_dim_scale`, binary64 and rounded once to F32), and N3's additions; dot-separated
`[a-z][a-z0-9_]*` words, at most 64 characters) and the tensors the
importer applied it to. A `source-fold` has the same keys and records a fold
already present in the source, established by the selected import dialect. Each
fold appears at most once per origin; their tensor sets must be disjoint for the
same fold. Neither record performs work at load time. A `relayout` record
names the layout the tensors were losslessly relaid out from (a layout
name, each once) into the one their format records. Tensors are named
by resource name (never a tied alias, so one content has one manifest)
or expert array name, at least one, sorted and unique, 2^18 in all;
a tensor is relaid out from one layout at most, which is not its own and
which holds its format (refused as `repr` otherwise). The artifact
reader checks these rules; the spec module (`spec/stored.h`) refuses a
fold outside the catalog, whose meaning it would not know, one not among
the folds of every stage that runs from the artifact, which a component
would then apply a second time, and one that names no tensor the spec's
stages bind from the artifact. Folds are a stage's, not the model's: each
stage runs from one artifact, and a composition's stages may come from
different containers (a GGUF target and a safetensors drafter), so a
stage lists its own source's folds only, the same as every other stage
of its artifact. A fold the source's own
converter applied (GGUF's `(1 + w)` norms) is not the importer's: it
requires its own `source-fold` receipt. The union of both origins must exactly
equal each stage's folds. Component admission checks complete governed
tensor-role and encoded-part coverage, resolving tied aliases and borrowed
stage bindings. It does not infer conversion from source-container names or
import mappings. An older artifact missing a source-fold receipt needs
republication; an older reader rejects the new transformation kind under
D-113. Source identities, importer provenance and spec bytes retain their
existing meaning. Ties and
expert slicing keep v0's records; of the transforms N3's fold catalog
plans, those that only change the tensor's layout between two
`format::Layout`s of one format (NVFP4 scale atoms) are `relayout`
records, and everything else is a `fold` record: whatever changes a
tensor's meaning or which row or value means what (`(1 + w)`,
`−exp(A_log)`, value-head tiling, a fused q/k projection split, a merged MLA
`kv_b` stored as its `k_b` (each head's K block transposed) and `v_b` roles
(`mla.kv_b_split`; dense matrices only), and a
permutation of linear attention's heads, which keeps its layout and so
cannot be a relayout). A spec synthesized from a v1 artifact without one
(`spec::SourceOf`, then its mapping) lists, on the stage made of it, the
importer's folds with its container's.

Dense MXFP8 resources may also record `split`→`scale_atoms` in the existing
v1 relayout record. Their logical shape and E4M3/E8M0 encoding are unchanged;
whole 128-row/four-scale atoms preserve the payload byte count. Source head
permutations precede the relayout, and source authentication and output part
hashes cover the same publication path. Partial atoms and declared lookup
tables (including copied/tied embeddings) remain `split`.

An NVFP4 resource or expert array whose checkpoint declares it W4A4 (a
ModelOpt `<name>.weight` with `<name>.input_scale` beside it, or a stacked
expert projection `<m>.<p>` with `<m>.<p>_input_scale`; every source of a
table must declare it) records that per-linear fact as its format's
`"fp4_inputs":true` parameter (NVFP4 only; engine-components.md, "Dense
NVFP4 linears"). The runtime reads any such weight as the stage's `product
declared_fp4_inputs` (D-130's carve-out), and the W4A4 implementations
take only weights that carry it. Declared dense NVFP4 resources keep the
`split` layout like every other dense NVFP4 matrix (the W4A4 GEMM moves
their scales into atoms in its own per-call workspace).

An `fp8_scaled` weight whose checkpoint declares its activations FP8,
quantized at run time per row and 128-value group (HF FineGrainedFP8's
`quant_method: fp8` with `activation_scheme: "dynamic"`, or no
`activation_scheme`, which transformers takes as dynamic), records it as its
format's `"fp8_inputs":true` parameter (`fp8_scaled` only; slice FP8P). The
block-FP8 prefill GEMM (`llmp.decode.fp8_gemm.fp8_scaled.split`, sm_121a)
takes only weights that carry it, and only where the stage's policy names it
(`product declared_fp8_inputs`, which the runtime sets unless the alias's
`fp8_activation_encoding` is `"bf16"`): it is that checkpoint's own W8A8
arithmetic, not a lossy mode. A weight without it keeps the BF16 tile
products (W8A16). ModelOpt's per-tensor FP8 (a `MIXED_PRECISION` module
with `quant_algo` `FP8`, one scale a matrix) whose module writes its static
`input_scale` records the same parameter (slice NV4P, D-130 as amended): the
GEMM reads its one block a projection as a grid of 128 x 128 blocks of that
scale, and quantizes the input per row and 128-value group as for
FineGrainedFP8 (finer than the declared static scale).

### spec.json

The model spec ([engine-components.md](engine-components.md#the-model-spec)),
`spec::ToJson`'s canonical bytes, kept as a document of its own and not
as a manifest member:

- the spec already uses all eight levels of the strict JSON's nesting
  cap (root, stages, a stage, layers, a layer, a component, its weights,
  a binding), and that cap bounds every document, so it stays as it is;
- the artifact module comes before the spec module in the layers: the
  reader checks `spec.json` as a document (listed size and SHA-256, at
  most 4 MiB, the spec's own cap, strict canonical JSON, an object) and
  `spec/stored.h` reads its schema;
- the spec's JSON being canonical, the file's SHA-256 *is* the spec's
  digest (`ModelSpec::Digest`), from which kept-state layouts and plan
  keys derive (with the bound artifacts' IDs, `BoundDigest`), and the
  manifest, and so the artifact ID, covers it;
- the manifest keeps its 1 MiB cap whatever the spec's size.

A standalone target carries its spec with artifact index 0. A drafter
carries a two-stage stored interface: its target is artifact index 0 and
the drafter is artifact index 1. Serving composes this interface with the
actual target stored spec and validates the resulting bindings. A model of
several artifacts carries its composed spec in its composition (below).
Other component artifacts may carry their own spec, such as a text encoder
usable alone.

### index.json (v1)

`format` `"llmp-index"`, `format_version` 1; the header, `shards`,
`groups` and `chunk_sha256` as v0's. Resources and expert arrays name a
**format** and a **part** in place of v0's `repr`:

| Key | Content |
| --- | --- |
| `resources[]` | `name`, `group`, `offset`, `bytes`, `readable_bytes`, `roles`, optional `access: "rows"` as v0's; `format`; `part` |
| `expert_arrays[]` | `name`, `layer`, `count`, `first_group`, `group_offset`, `slice_bytes`, `readable_bytes` as v0's; `format` (one slice's, at most two dimensions); `part`. For heterogeneous MoE projections whose experts carry mixed bit-widths/codes or per-expert offsets without widening (D-108), two optional paired keys appear: `slice_formats` (1 to `count` canonical, sorted, deduplicated `TensorFormat` objects sharing `{encoding, layout, ne, stacked}`, every entry referenced at least once) and `slices` (length `count`, each `{format, group_offset, readable_bytes, slice_bytes}` with `format` indexing `slice_formats` and sizes matching `format::PartsOf`). The top-level summary (`format`, `group_offset`, `slice_bytes`, `readable_bytes`) matches `slices[0]`, and uniform `stored_bytes` across expert groups is relaxed on any layer carrying a heterogeneous array |
| `format` | `{encoding, layout, ne, params, stacked}`: the names of `format::Info` (`q4_k`, `nvfp4`, `exl3_trellis`, `fitq_trellis`, `fp8_scaled`; `ggml_blocks`, `split`, `scale_atoms`, `permuted_split` (D-133), `fitq_tiles`), the logical shape in GGML's order (0 to 4 positive integers, its length the rank), the stacked matrices (1 to 255), and in `params` exactly the encoding parameters that differ from their zero defaults (`k_bits`, `codebook` `mcg`/`mul1`/`3inst`, `tensor_scale: true`, `bits`, `group`, `scale` `f16`/`bf16`/`f32`, `zero_point: true`, `block_rows`, `block_cols`, `fitq_code` `t2`..`t6`/`fq2`..`fq6`/`plain8`, `fitq_scale` `f16`/`f32`, `rot_in`, `rot_out`, `unit_bits`, `fitq_input_major: true`, `fitq_a16_only: true`; one written at its default is non-canonical). For `fitq_trellis` trellis codes, `unit_bits` must be a non-zero positive finite IEEE-754 binary32 bit pattern; for `plain8` it is omitted (0) |
| `part` | The part of the format the entry holds (`data`, `codes`, `block_scales`, `tensor_scale`, `input_signs`, `output_signs`, `codebook_marker`, `biases`, `zeros`, `input_order`) |
| `external_tables[]` | Optional (omitted when empty), sorted strictly by `name`: content-addressed immutable external paired row tables (such as DeepSeek-V4.1's `layers.{1,14}.engram.embed` tables shared across checkpoints without copying 189 GiB into `data/`). Each entry carries `name`, `shard_filename`, `file_bytes`, `file_sha256`, `rows`, `row_data_offset`, `row_data_bytes`, `data_encoding`, `data_row_bytes`, `scale_offset`, `scale_bytes`, `scale_encoding`, `scale_row_bytes`, and `block_size`. Currently validates `f8_e4m3` + `e8m0` (`data_row_bytes == scale_row_bytes * block_size`), non-overlapping overflow-safe byte ranges within `file_bytes`, and stores no host paths. Opening resolves only content-addressed candidates (`<store>/shared-tables/<file_sha256>` or `<root>/<file_sha256>`), never by plain `shard_filename` alone (DeepSeek-V4.1 `1017` and `1214` share identical filenames and sizes). |

Rules, in place of v0's representation rules:

- **Block FP8.** `fp8_scaled` uses `split`, E4M3FN `codes` and F32
  multiplicative `block_scales`. Both positive `block_rows` and `block_cols`
  are required and are illegal on other encodings. For logical
  `[K,N,M2,M3]` and `S=stacked`, the scale grid is
  `[ceil(K/block_cols), S*ceil((N/S)/block_rows), M2, M3]` in GGML order.
  Codes occupy one byte per element; scales occupy four bytes per grid entry.
  Edge blocks may be partial, and scale blocks never cross independently
  stacked projection or matrix boundaries. A row range cannot independently
  address shared scale blocks when `block_rows>1`. Plain `f8_e4m3` remains
  an unscaled dense element encoding. A checkpoint's BF16 or F16 block
  scales (Qwen3.8-27B-FP8's `weight_scale_inv`) are widened exactly to these
  F32 scales at import (F17c): the scales are 1/16,384 of a 128 x 128-block
  matrix's code bytes, not a bulk weight, and the decode kernels read one
  scale type.
- **The size rule.** The format must be one `format::PartsOf` takes (a
  known encoding and layout that holds it, its parameters, whole blocks
  a row), and the entry's `bytes` and `readable_bytes` are exactly what
  it gives the part: GGML's over-read for GGML's block layouts as in v0,
  nothing past any other. An unknown name, a format the rule refuses and
  a part the format lacks are `repr`; keys and ranges `schema`.
- **Parts.** A tensor stored in several parts is one entry per part,
  each carrying the tensor's format: an MXFP8 matrix's codes and block
  scales, an affine matrix's codes, scales and biases, an EXL3 trellis's
  codes, sign vectors and codebook marker, an NVFP4 tensor's tensor
  scale. Which entries make one tensor is the spec's weight binding
  (role, tensor, part), which the component catalog checks
  (`components::ValidateSpec`); the index has no closure rule of its own
  (v0's EXL3 closure and suffix rules do not apply). An expert array's
  part may also be a resource of the layer: NVFP4 experts' tensor scales,
  `[matrix][stacked]` F32 values over every expert, are one resource with
  the stacked 3-D format and part `tensor_scale`, which v0 kept as one
  resource per stacked matrix.
- **Shared input orders** (F11-3b). Act-order weights of one layer group
  whose `input_order` parts are equal entry for entry, at one format (a
  GPTQ or compressed-tensors checkpoint's gate and up, separate `g_idx`
  tensors giving one order), store the order once: the tensor first by
  name keeps the resource, each other's part is a tied alias role of it
  with a `dedupe-identical` record (the digest of the shared bytes). The
  importer proves equality by comparing the two orders it routes, never by
  names, shapes or architecture; each alias's route still re-reads its own
  `g_idx` and writes the same bytes over the shared range. Spec bindings
  are unchanged (each weight names its own part), and the runtime binds
  both to one extent, so a GLU product sees one address and gathers its
  input once (kernels/decode/products.cc `RunVectorGlu`). Expert arrays,
  row tables and folded or relaid-out outputs never share. Weights of
  different shapes have different formats and keep their own (Llama 3.3
  70B: q keeps its own; k and v share one, storage only, as they run as
  separate products). The selected product's binding accepts two input
  operands reading one stored range exactly (F11-4).
- **Expert slices** are of any format of at most two dimensions (v0: a
  2-D GGML matrix); a source of the spec sees the array's format with the
  expert count as `ne[2]`.
- **Row tables** (`access: "rows"`): one matrix (at most two dimensions)
  whose part has addressable rows (`format::RowBytes`): `ne[1]` rows of
  that many bytes.
- **The container entry** is informational, as in v0: a dense tensor's
  data part keeps its safetensors dtype and its shape outermost first;
  every other part, and a dense encoding safetensors has no dtype for
  (E8M0), is `U8 [bytes]`. The reader rebuilds every shard header from
  the index with these, as for v0.

### Compositions (v1)

`format` `"llmp-composition"`, `format_version` 1 (or version 2's scoped
metadata extension below; other versions are refused), `importer` in place of `converter`, and v0's
other rules, except that the kept files are whatever the pipeline has,
possibly none (v0 requires `model_index.json`; a target and its drafter
keep nothing), and that it may list `spec.json` (role `spec`), checked as
an artifact's. That spec is the model the composition makes (an image
pipeline's is its family spec, `spec/image_family.h`): its stages'
artifact indexes count the components in their (role) order, and
`spec::StoredSpec(composition, components)` checks them against the
opened components, whose IDs and architectures must be the recorded ones
and whose importers' folds must each be among the folds of every stage
that runs from that component. Every component is a v1 artifact.

### Scoped compositions (v2)

A native composition with scoped metadata uses `format_version: 2` (D-120).
It retains all v1 fields and spec rules, and keeps each source under its
relative name: `meta/<name>` or `meta/<role>/<name>`. The source receipt's
`name` omits `meta/` and matches exactly. Roles are validated identifiers,
leaves are safe plain UTF-8 filenames, and nesting stops after one role.
For example, `tokenizer/tokenizer.json` and `tokenizer_2/tokenizer.json`
remain distinct. A flat composition is still written as v1. Runtime serving
reads both native composition versions and uses scoped names for v2.

All names, duplicates and aggregate metadata bounds are checked before any
component is published. Reopening a kept file rechecks its size, device,
inode and any parsed-prefix receipt, and refuses changes during streaming.
Each role directory is independently opened without following
links, and the same per-file and total byte caps apply. Identity uses the
same D-120 build-provenance rule as v1 artifacts. Published v1 compositions
remain readable at their existing IDs.

### Versions

The format version changes for anything a reader of the previous version
would misread: keys, meaning, order, caps, the container or the profile's
rules. New vocabulary in a field matched against the reader's tables (an
encoding, layout, part, codebook, source container, transformation kind;
a fold, against the spec module's catalog) needs no new version: an
older reader refuses such an artifact naming the rule (`repr`, `schema`,
or the spec module's refusal) and never misreads it. Every other string
in the manifest and index is a name, a path checked against its role, a
digest or informational text (the importer's identity, source names). A runtime refuses a version it
does not implement as `unsupported-version`, naming the version found;
nothing is migrated in place.

### Worked example

The reader's test fixture (`artifact_v1_test`'s full plan, made by the
test-only writer `tests/support/artifact_writer.h`): a toy model with
four experts, eight groups of 77,824 stored bytes in two shards. Its manifest, laid out
here for reading (on disk it is one line of canonical JSON, and the
digests are shortened):

```json
{"experimental": true,
 "files": [
  {"bytes": 77824, "path": "data/00000.safetensors", "role": "shard", "sha256": "3c088d52…"},
  {"bytes": 8192, "path": "data/00001.safetensors", "role": "shard", "sha256": "cbcb9d52…"},
  {"bytes": 5993, "path": "index.json", "role": "index", "sha256": "2ed43164…"},
  {"bytes": 12, "path": "meta/tokenizer.json", "role": "source-metadata", "sha256": "bf424d8d…"},
  {"bytes": 69, "path": "spec.json", "role": "spec", "sha256": "127533c4…"}],
 "format": "llmp-artifact", "format_version": 1,
 "importer": {"build": "test", "name": "llmp-import-test", "options_sha256": "e3b0c442…",
              "version": "1"},
 "layout": {"byte_order": "little", "chunk_bytes": 2097152, "container": "safetensors",
            "file_alignment": 4096, "member_alignment": 256, "profile": "spark",
            "profile_version": 1},
 "model": {"architecture": "toy", "container": "safetensors", "expert_count": 4},
 "source": [{"bytes": 14, "name": "model.safetensors", "sha256": "2ac572d2…"},
            {"bytes": 12, "name": "tokenizer.json", "sha256": "bf424d8d…"}],
 "transformations": [
  {"count": 4, "kind": "expert-slice", "tensor": "blk.1.ffn_gate_up_exps.codes"},
  {"count": 4, "kind": "expert-slice", "tensor": "blk.1.ffn_gate_up_exps.scales"},
  {"fold": "norm.plus_one", "kind": "fold",
   "tensors": ["blk.0.attn_norm.weight", "output_norm.weight"]},
  {"from": "split", "kind": "relayout",
   "tensors": ["blk.1.ffn_gate_up_exps.codes", "blk.1.ffn_gate_up_exps.scales"]},
  {"kind": "dedupe-identical", "resource": "token_embd.weight", "role": "output.weight",
   "sha256": "60bb7d25…"}]}
```

From its index, layer 0's MXFP8 matrix (K 64, N 32) as two parts, and
layer 1's NVFP4 gate and up (K 64, 128 rows each, stacked) as two expert
arrays in CUTLASS's scale atoms, with their tensor scale as one resource
of the layer:

```json
{"bytes": 2048, "format": {"encoding": "mxfp8", "layout": "split", "ne": [64, 32],
  "params": {}, "stacked": 1}, "group": 1, "name": "blk.0.attn_k.weight", "offset": 1792,
  "part": "codes", "readable_bytes": 2048, "roles": ["blk.0.attn_k.weight"]}
{"bytes": 64, "format": {"encoding": "mxfp8", "layout": "split", "ne": [64, 32],
  "params": {}, "stacked": 1}, "group": 1, "name": "blk.0.attn_k.weight_scale",
  "offset": 3840, "part": "block_scales", "readable_bytes": 64,
  "roles": ["blk.0.attn_k.weight_scale"]}
{"bytes": 32, "format": {"encoding": "nvfp4", "layout": "scale_atoms",
  "ne": [64, 256, 4], "params": {"tensor_scale": true}, "stacked": 2}, "group": 2,
  "name": "blk.1.ffn_gate_up_exps.weight_scale_2", "offset": 0, "part": "tensor_scale",
  "readable_bytes": 32, "roles": ["blk.1.ffn_gate_up_exps.weight_scale_2"]}
{"count": 4, "first_group": 3, "format": {"encoding": "nvfp4", "layout": "scale_atoms",
  "ne": [64, 256], "params": {"tensor_scale": true}, "stacked": 2}, "group_offset": 0,
  "layer": 1, "name": "blk.1.ffn_gate_up_exps.codes", "part": "codes",
  "readable_bytes": 8192, "slice_bytes": 8192}
{"count": 4, "first_group": 3, "format": {"encoding": "nvfp4", "layout": "scale_atoms",
  "ne": [64, 256], "params": {"tensor_scale": true}, "stacked": 2}, "group_offset": 8192,
  "layer": 1, "name": "blk.1.ffn_gate_up_exps.scales", "part": "block_scales",
  "readable_bytes": 1024, "slice_bytes": 1024}
```

The sizes are the size rule's: MXFP8's 64 one-byte codes and two E8M0
scales a row; NVFP4's 32 code bytes a row of 256 rows, and four E4M3
scales a row in two 512-byte atoms of 128 rows; a tensor scale of 4
bytes a stacked matrix, two a matrix, four matrices. Each expert group
holds one slice of each array at the same offset (9,216 bytes used,
12,288 stored); the relayout says the importer moved the scales out of
the checkpoint's split layout into the atoms (the codes are the same
bytes in both). A layer 0 Q4_K matrix of
K 256 reserves GGML's over-read (1,152 bytes, 1,296 readable), as in v0.

The `spec.json` of `spec_stored_test`'s fixture, another artifact (a
target over its token table, tied output, one norm and an MXFP8 expert
array), as a single-artifact model carries it:

```json
{"pipeline": "llm",
 "stages": [{"artifact": 0, "context": 0,
   "embedding": {"kind": "embedding.token", "params": {}, "version": 1,
                 "weights": [{"part": "data", "role": "table", "tensor": "token_embd.weight"}]},
   "folds": ["norm.plus_one"],
   "heads": {"mtp": [], "output": {"kind": "head.linear", "params": {}, "version": 1,
             "weights": [{"part": "data", "role": "weight", "tensor": "output.weight"}]}},
   "layers": [[{"kind": "norm.rms", "params": {}, "version": 1,
                "weights": [{"part": "data", "role": "weight", "tensor": "blk.0.attn_norm.weight"}]},
               {"kind": "ffn.moe", "params": {}, "version": 1,
                "weights": [{"experts": true, "part": "codes", "role": "gate",
                             "tensor": "blk.0.ffn_exps.codes"},
                            {"experts": true, "part": "block_scales", "role": "gate",
                             "tensor": "blk.0.ffn_exps.scales"}]}]],
   "name": "target", "reads": [], "role": "target", "side": [],
   "stream": {"streams": 1, "width": 64},
   "taps": [{"layer": 0, "name": "features", "point": "layer_out"}]}],
 "version": 1}
```

The `ffn.moe` component's `gate` role binds two parts, codes and block
scales, of the same format; the stage's fold `norm.plus_one` covers the
importer's record, which names the norm the stage binds, so
`spec::StoredSpec` accepts it.

## Reads spanning multiple ranges

A 2 MiB device page can draw on several aligned reads, including reads of
different shard files. Each command describes up to four copies. Each copy
is either linear or describes a rectangle by byte width, source and destination
pitches and row count. A load retains its slot until the copy fence allows
reuse. A short read invalidates the entire page. Only the final copy can
signal a waiting group. Page data in the catalog is keyed by the artifact
content, verified index digest and whole or rank-local representation.

On 2026-12-24 on spark-b, a functional probe read a 256 MiB file four
times per arm with synchronous direct I/O. The 1, 2, 2, 1 MiB arms
measured 7.694, 9.282, 9.488 and 8.147 GB/s respectively. A separate
device-memory gather probe copied 256 MiB into alternating stripes for
32 iterations after warmup. Payload throughput was 111.998 GB/s at
512 bytes and 114.301 GB/s at 8192 bytes. These are functional-job
observations, without exclusive timing or end-to-end qualification.

## Flexible cell index (v2)

The default writer keeps the v1 manifest envelope and writes a v2 index.
Each entry of `cells` has `layer`, `kind` (`shared`, `dense` or `moe`),
`band`, `expert_half` and `shards`. Nullable coordinates are absent from
the cell name. A cell owns one shard in index order. Expert groups split
at the layer's midpoint and keep 4 KiB alignment. The manifest's
`coverage` string has one bit per cell in the same order. All file
receipts remain in the manifest, including those for uncovered cells.
Opening and deep verification require exactly the covered files. The
publisher hardlinks immutable files where possible and copies otherwise.
Deep verification permits those links by default for cell artifacts.

The first band owns the resource or array descriptor. `mirrors` pairs its
shard number with the second band's shard number. Both have identical
member geometry, with independent file and chunk digests. Each cut member
has a `slice` giving `band` 0, `bands` 2, `dim`, `stacked` and
`global_shape`. The reader verifies both group sequences. The physical
view is for verification. A whole view uses the format's stripe geometry
to map a virtual group onto both files. Read `BandRuns` before interpreting
a logical group offset as a physical file offset. A cut along dimension 1
can group an encoded matrix into several logical projections (such as
Q, K and V). In this case `slice.stacked` describes the cut while
`format.stacked` remains the encoding's count, including on uncut parts
such as shared input signs. Zero-width runs clear
readable padding, including pages containing only padding. Small replicated
parts of a split expert group occur in both bands. A whole view reads one
copy. Incompatible layouts and unsplittable groups stay whole.

`llmp import SOURCE --store STORE --shard tp2|ep2|pp2|hybrid --rank R|all`
stages the full data set to compute every receipt and publishes the selected
files under each subset's content digest. Allow scratch space for both the
full staging area and the selected copies. `import::PruneArtifact` uses
the same publication path offline. The original index is byte-identical
in every subset. The coverage mask changes the manifest's digest, stored
in `content.sha256`. A mode requiring an absent cell fails before paging.

Activation uses the composed spec when a drafter borrows target tensors.
An independently planned reader needs the owner's full tensor, so a
target split that would compact that tensor to one band is ineligible.
For example, TP2 can split the feed-forward layers while replicating
the output head read by a drafter.

## Model-parallel rank artifacts

For a single text stage, `llmp import SOURCE --store STORE --tp 2 --rank all`
places the stage on both devices and publishes one directory per rank at
`STORE/<content_digest>`. Select `--rank R` to produce only zero-based rank R.
The default is all ranks. Each result line prints the publication status,
rank identity and content digest, in rank order. Each output has its own shard headers, chunk hashes,
index, spec, metadata and content record. The importer streams the checkpoint
once and scatters each transformed run into its local destinations. A selected
rank opens and verifies independently of peer directories.

`--tp N` requests a single group of N devices numbered from zero, with a
symmetric RoCE cost model (25 GB/s, 2 µs per link, no memory constraint).
These are planning assumptions. On a traffic tie between feasible MoE
splits, `--tp` prefers column shards so each rank works on every selected
expert without masking foreign slots. With `--topology FILE`, traffic
ties follow declaration order (experts first for `ffn.moe`). The execution
cost model prefers columns on ties. The topology file is a JSON object with `devices` in rank order (integer `id` and `memory` in bytes)
and undirected `links` (integer `a`, `b`, `bytes_per_s` and `latency_ns`).
The planner chooses component splits and replication within that group.

The optional manifest `partition` object contains the following fields.

- `base_model_id` is the unchanged single-node identity digest, including
  the model's global expert count. Without a partition the artifact ID is
  this digest and the identity document stays byte-for-byte unchanged.
- `assignment` records the ordered device IDs, the planner digest `plan`
  (device discriminator zero) and `choices` ordered by component ordinal.
  Each choice records `component`, split `option` (255 for whole) and ordered
  `devices`. `assignment_sha256` hashes this canonical JSON object without a
  trailing newline.
- `rank` and `world_size` are unsigned 32-bit integers with
  `0 <= rank < world_size` and at least two ranks. The rank identity document
  is the canonical object containing both digests and both integers with a
  final newline. Peers must agree on both digests and world size and have
  distinct ranks.

A split resource or expert array carries a `slice` (TensorSliceRecord) with
`dim`, `band`, `bands`, `stacked` and `global_shape` in innermost-first order.
The stored format is local. Opening recomputes the local shape with
`SliceFormat`. Each band of a stacked output contributes its own contiguous
rank stripe. Row-interleaved codes and scales can only split along whole
rows or outer dimensions. A split FITQ packed row must keep complete
256-value rings on each rank. GGML readable tails are independently
zero-filled. Heterogeneous expert arrays cannot carry a uniform `slice`.
Expert arrays
also give `first_expert` and `global_expert_count` and use local group numbers.

The optional `external_tables[].segments[]` records `first_head`, `head_count`,
`first_row`, `valid_rows`, `sha256` of the backing shard and `offsets`.
A whole table can describe both head ranges in the original shared object
without copying or padding it. Each segment's offsets are local,
strictly increasing from zero to the exclusive end `valid_rows`. In a rank-local slice, data and
scale rows each have zero padding through the group's longest row count.
For these tables `global_shape` describes the padded, uniformly divisible
planning shape. The original row ranges come from the side component's
offsets and vocabulary sizes or the authenticated Engram token map.
Both parts of a rank-local table carry a dimension-1 slice. Import verifies the entire source shard against its recorded
SHA-256 while extracting the rank's rows.
The slice has its own size and SHA-256 under `STORE/shared-tables/`.
The original checkpoint shard name remains provenance. When moving a rank,
copy its referenced shared objects alongside the artifact directory.
The writer rejects a split across a heterogeneous expert array whose
members carry different physical formats.

## Deliberately open

- **Backing strategy (M2, D-035 comparison).** Independent 2 MiB handles
  avoid external fragmentation but pay the handle padding above in memory.
  Slab slots pay none, but a swap must find a hole for the incoming group,
  for example 3.72 MB for a Gemma expert or 8.06 MB for DeepSeek. Options:
  - evict a contiguous run of cold residents regardless of their individual
    value;
  - size classes, or a hybrid;
  - **activity-sorted compaction (owner proposal):** track expert activity
    and relocate hot groups together so cold ones can be shed as contiguous
    runs.

  Compaction is a catalog move: copy into admitted backing, wait for the
  copy to complete, publish the new location and generation at a boundary
  where no lease holds the group, and free the old slot after its last
  consumer retires. With pointer-table dispatch no VA remap is needed. The
  copy uses memory bandwidth instead of storage, but on unified memory it
  competes with decode, which is itself bandwidth-bound, so it is scheduled
  and measured, not assumed free. The file format serves all of these. The
  comparison should use the closure size distribution above and a
  cross-model swap trace.
- **Expert dispatch:** pointer-table patch versus uniform-stride remapping.
  The initial binding is chosen per format in M3, where resident repacked
  expert groups need views that GGML's `mul_mat_id` and the NVFP4 grouped
  GEMM accept, proven bit-identical to the reference layout on one layer.
  Compaction and demand-paged dispatch stay with the M7 GGML proof. The
  dense EXL3 proof is M2.
- **Companion artifacts** (D-068). A pipeline of text encoder, denoiser
  and decoder is settled as a composition ([above](#compositions), D-089).
  A speculative drafter that uses its target's embedding table is to be a
  composition of its own artifact and its target's, binding the shared
  table from the target's artifact. DeepSeek V4's DSpark import settled
  the binding: the drafter's own artifact holds no copy of the tables, and
  at load it binds the target artifact's `token_embd.weight` and
  `output.weight` by name (the drafter mapping's target-tensor rules); such a pair's composition
  document is [version 1's](#compositions-v1), which needs no
  model_index.json and carries the pair's spec (D-089, D-113); none is
  written until the importer writes version 1.
  Stored MTP layers are ordinary tensors in their checkpoints. Qwen3.8's is
  imported the same way as DSpark: as its own drafter artifact
  (architecture `qwen4exp-mtp`, `modelopt_qwen38.py` `plan_mtp`), binding
  the target's `token_embd.weight` and `output.weight`, so the target's
  artifact is neither re-imported nor changed
  ([qwen38-mtp](experiments/qwen38-mtp/README.md#import)).
  The experimental importer accepts a selected draft vocabulary with
  `--draft-vocab-ids FILE`: ascending original decimal token IDs, one per
  line. It packs the corresponding BF16 target-head rows as
  `draft_output.weight` (dimensions `[hidden, selected]`) and an I32
  `draft_output.ids` map (dimensions `[1, selected]`) in the drafter.
  Both tensors must be present together; binding checks their shapes,
  and load checks map bounds and strict ordering before unchecked device
  indexing. The list is a hashed source with a metadata copy; the command
  requires its size and SHA-256 in the supplied pins file. Without them the drafter uses the
  target head's first 65,536 rows. These are ordinary v0 tensors, not a
  container-schema change; list selection and its license are the
  importer's responsibility. Version 1's native importer takes the same
  list as `llmp import SOURCE --store DIRECTORY --target TARGET_ID --component mtp --draft-head IDS`
  ([above](#native-writer)), its drafter in source encodings (its experts
  relaid out) and without a spec of its own.
- **Backing reuse beyond a chunk.** A 2 MiB handle holding a chunk
  shorter than 2 MiB has bytes that reloads never write. They may host
  other data only under the general suballocation rules (architecture.md):
  union protection, content generation and lifetime, never as an
  unprotected pool. Small state blocks never inherit the 2 MiB chunk size.
- **Page-in policy tuning:** max run size, in-flight depth and 128 KiB
  device splits (`max_sectors_kb`) are measured with native asynchronous I/O
  in M2 and M3.
- **Out of scope:** mutable spill (D-055/M6), alternative layouts per resource
  (deferred to M9), row-granular reads in the runtime's reader (a runner
  reads Qwen3.8's n-gram rows so, [above](#page-in-contract), with no
  format change), packed-sign EXL3 derivation, a
  binary index. The largest planned index is Qwen3.8's at 6.33 MB, which
  the prototype's strict Python parser loads in 0.048–0.050 s (3 runs). The
  C++ parser cost is not measured.
