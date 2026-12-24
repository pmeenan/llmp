<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Wave 5E-3 live placement, concurrency and media diagnostics

2026-12-24 on GB10, base `9732957809e019a1a782d8c6e19e9e7c7fc743da`
plus the fixes and diagnostic probes described below. These are single observations.
No independent quality gate, interleaved comparator, confidence interval,
speed policy change or D-142 qualification follows from them.

## Protocol

Both machines built `llmp` and `llmp-runtime` with spark-local. Imports
used `llmp import SOURCE --store ~/.local/share/llmp/m4-pair-store
--no-archive-event`, without a topology for full coverage. Vision was a
separate `--component vision` import. Sizes are apparent bytes from
`du -sb`, including directory entries. Published directory names are
artifact IDs. The content receipt can differ.

The first 2.5 bpw import failed publication. A diagnostic build located
the disagreement at layer zero, attention.kda, qkv. The logical Q/K/V
split had changed the encoded stack count of the cut weight and output
signs while shared input signs retained their original format. The writer
now records that geometry on the slice. Whole views preserve the encoding,
and validation applies the projection count to the cut. The first 4 bpw attempt
was stopped before publication to use the corrected writer.

Requests used loopback streaming chat completions with usage, temperature
zero, a client barrier and one connection per owner. Short prompts asked
“What is the capital of France? Reply with the name only.” The 48-token
limit includes reasoning. A short response can end before final content.
Decode is (completion tokens minus one) / first-to-last nonempty streamed
delta interval. Aggregate rates sum those numerators over the common
interval from earliest first to latest last delta. Speculative bursts,
buffering and invisible tokens can bias this estimate. RAM is node-wide
MemTotal minus MemAvailable in GiB sampled every 150 ms, including other
system use. Temporary probes in the Spark copies recorded committed
token IDs, wave sizes, phase times and proposal counts. ID fingerprints
are the first 12 SHA-256 hex digits of the Python decimal list including
spaces. They compare runs, without asserting quality.

## Single Spark

On spark-b the staged Mia-AiLab GLM-5.3-Flash-EXL3-2.5bpw at
`f286c77acef9b5bfe7db601b137a4c496afd6bd8` occupied 103,971,351,094
bytes. The text artifact
`33ab64b14f1b30b874836a58ab29a0024327d6eaf878f225372d33c52a00f476`
occupied 103,168,033,678 bytes, with receipt
`1bab61acac7410cddeead365c0e3364390266f63ca7d18efbd6e7aa4e79fd085`.
The vision artifact
`42091527935b49dd373c76fde6be761aad909d31e60ab20d1042944c91d697ea`
occupied 1,163,857,320 bytes.

DFlash2 used [the W5D import](m4-wave5d-roofline.md)
`6bcdc19a025f26823a9a62219e6063ca737182531dfd0b771d9c089c9c719166`,
four slots, context 2048, chunk 256, speculative wave form. No prompt
cache hits. All requests processed 25 prompt tokens and generated 48.

| Width | First delta s | Aggregate tok/s | Per owner tok/s | Accepted / drafted | Peak GiB | ID fingerprint |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Cold C1 | 29.937 | 39.490 | 39.490 | 35/53 | 116.080 | a4c217d8527a |
| C1 | 0.229 | 58.042 | 58.042 | 40/53 | 116.260 | 97e6f5da27a6 |
| C2 | 1.134 | 82.766 | 41.390, 41.387 | 68/78 | 116.332 | 97e6f5da27a6 |
| C4 | 1.604 | 140.876 | 35.229, 35.229, 35.234, 35.224 | 136/144 | 116.697 | a4c217d8527a |

The runtime counted 26 joined waves and 78 joined units, with 13 waves
each at widths two and four. Owners agreed within each wave. Exact
repeatability failed even across the two C1 requests. Both responses
identified Paris but differed at “What” versus “what” in the reasoning.

## GLM media

One slot, context 8192, no drafter, user text “Describe what you see in
detail.” with a data URL, 160 generated tokens. Inputs came from the local
Chromium test corpus.

* `original-cat-420-629x473.jpg`, SHA-256
  `2d721f07c155f9d7538b4e27ef8b4baa3779c98f79835d216552270ca39ebe35`.
  The 629 × 473 image gives a 644 × 476 canvas by bottom-right padding to
  multiples of 28, or 23 × 17 = 391 visual rows by the recipe. The live
  prompt had 412 tokens. At chunk 512 the model described “a simple,
  hand-drawn doodle of a cat” and “two slanted eyes (drawn as angled
  lines/dashes) and a frowning mouth”. First delta 27.722 s.
* `teddy1_avc_320x180_7fps.mp4`, SHA-256
  `442148b043ecae7f20668e2e07423e8bb6db556063b4c99316a436ad786a3266`.
  The ordinary route returned HTTP 400 `video not yet qualified`. A
  temporary gate build called `SetVideoQualifiedForGate(true)` at
  registration. With chunk 1024 the actual decoder and tower processed
  320 × 180 at 2 fps, fitted to 336 × 196, two frames per span.
  The probe recorded 13 spans stamped 0.0 through 12.0 seconds, each
  with 84 visual rows, 1,092 total, in a 1,191-token prompt. First delta
  2.227 s after the image. The model said “The video shows a pink teddy
  bear” and “It seems to be swaying or dancing slightly, moving its arms
  and body back and forth.” These are model observations. G4 remains open.

## Paired artifacts and startup

Both ranks used schema 2, the same alias, `[dev_pair]` enabled, RDMA,
world size 2, ranks 0 and 1 on 10.100.208.2 and 10.100.208.1 respectively,
port 18858 and a 120 s readiness timeout. Rank 0 received the HTTP
requests on port 18854. Each placement used a fresh data directory and
runtime process. The store was shared across runs on each node. Each
exclusive job dropped page cache at entry, not between placements.

The complete G=2 directories were published once on spark, then pulled
by spark-b with `rsync -rlpc --whole-file` over the direct link. No
mode-specific import, pruning or copy of the source on spark-b.

| GLM-5.3 Flash | Source bytes | Artifact bytes | Ratio | Allocated spark / spark-b | Import | Transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EXL3 v2 4 bpw | 161047368636 | 160247361251 | 0.9950 | 160248324096 / 160248127488 | 23m50s | 5m45s |
| NVFP4 | 204476297602 | 188486908364 | 0.9218 | 188488081408 / 188487708672 | 30m11s | 7m39s |

These compare the complete checkpoint directory to a text artifact,
excluding the separately imported vision component and drafter. They are
not compression ratios for identical tensor sets.

* `Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw@d07468e7a82c6e9949cdb6c2a81eae530fa89d74`
  published `209ab5498e6c29f965340bafe3c59f1c6614db7ddb635081456f67e2726dff3a`
  with receipt `7eefcb87d02b1d48aea83ece4820c1714fa766f4bca7f16ce753a88e4b882892`.
* `nvidia/GLM-5.3-Flash-NVFP4@da920bb0b9f4a06727223a349e55468e38352348`
  published `6be97b22204c71393a23c4603153b8b4411bdab895a5a5ed0c25257b15c44131`
  with receipt `ad1fe5c05a6d05630120739c57dfcffbf99556a6a8ceb4ea979ac39022a31403`.
* DFlash2 occupied 2342947834 bytes, receipt
  `bf9672a867307c88bd686f192b8b56c6da132962552c884ab0b23ad335d441af`.
  The single-node GLM vision receipt was
  `f1cc509c53a99ce41447fa9efaa9003db3648102918ced85e9af43d3a71c0d67`.

Startup originally looked up stage state in the prepared whole artifact,
which could abort on a missing map entry. The runtime now retains and
uses the activated partition for state and Engram lookup. On NVFP4 the
first lowering then refused `mul f32[4,512,1,1] bf16[1,1,1,1]`. The
shared Sinkhorn path now uses the component's small-parameter conversion
for scale and base before arithmetic or slicing. The measurements below
use the corrected paths.

DeepSeek used the W5D TP2 directories for
`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635`.
Rank 0 `879098b6ec8131cc81fc288064582b89a2be829834b3bf1346818e143e4ecf6d`
occupied 103877505830 bytes and rank 1
`527ba34573a455bdb8f513435e9f9bd5b4906e64fe3aaac4c8675ca7b29e2c99`
103877505848 bytes, excluding shared external tables. The W5E reader
rejects the earlier external-table and slice keys. A temporary reader
in the measurement builds interpreted the old head offsets as a single
segment and mapped part/parts onto band/bands. Placement `auto` reproduced
the stored TP assignment. Explicit TP2 selected a different assignment.
The store was untouched. Re-import for normal serving. No compatibility
reader is included here.

## Paired sweep

Each arm used four slots, context 9216 and chunk 256. First run one
short C1 to activate, then short C1/C2/C4 followed by 8K C1/C2/C4.
The long prompts prepend repeated “ test” and a newline for exactly
8192 reported tokens per owner, eight generated. No cached prompt
tokens. TTFT is the slowest owner's first nonempty delta. 8K throughput
is total prompt tokens divided by TTFT, including preparation, graph
capture and first-token work. Width counts are short decode waves at the
requested concurrency. RAM in this table is rank 0 short / 8K.

The labels ex and nv mean GLM EXL3 and NVFP4 respectively, with the
placement as suffix. exspec was TP2 with DFlash2 before the shared-head
fix (no proposals). exfixed is the corrected run. ds4 is plain
DeepSeek. A configured drafter alone does not establish speculation.

| Arm | C | Short TTFT s | Aggregate tok/s | Per request tok/s | Width count | 8K TTFT s | 8K tok/s | Peak GiB |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| extp2 | 1 | 0.163 | 31.233 | 31.233 | 47 | 12.632 | 648.5 | 87.409 / 89.225 |
| extp2 | 2 | 0.871 | 46.879 | 23.44, 23.442 | 47 | 18.228 | 898.8 | 87.784 / 89.888 |
| extp2 | 4 | 0.973 | 81.625 | 20.41, 20.411, 20.41, 20.408 | 47 | 28.012 | 1169.8 | 88.448 / 90.917 |
| exep2 | 1 | 0.394 | 24.151 | 24.151 | 47 | 70.932 | 115.5 | 88.021 / 89.926 |
| exep2 | 2 | 1.413 | 27.542 | 15.411, 14.254 | 37 | 78.773 | 208.0 | 88.407 / 90.559 |
| exep2 | 4 | 2.859 | 38.335 | 9.584, 9.584, 9.584, 9.584 | 47 | 91.909 | 356.5 | 89.083 / 91.635 |
| expp2 | 1 | 0.264 | 19.629 | 19.629 | 47 | 12.460 | 657.5 | 79.607 / 80.705 |
| expp2 | 2 | 0.644 | 33.788 | 16.895, 16.895 | 47 | 17.446 | 939.1 | 79.821 / 80.984 |
| expp2 | 4 | 0.704 | 53.704 | 13.427, 13.719, 13.72, 13.426 | 47 | 27.710 | 1182.5 | 80.159 / 81.525 |
| exspec | 1 | 0.174 | 17.484 | 17.484 | 47 | 9.896 | 827.8 | 90.621 / 92.668 |
| exspec | 2 | 0.883 | 17.318 | 8.659, 8.659 | 47 | 15.371 | 1065.9 | 91.015 / 93.303 |
| exspec | 4 | 0.999 | 23.85 | 5.963, 5.963, 5.963, 5.963 | 47 | 24.760 | 1323.4 | 91.835 / 94.387 |
| exfixed | 1 | 0.175 | 42.309 | 42.309 | 11 | 9.912 | 826.5 | 90.966 / 93.394 |
| exfixed | 2 | 0.921 | 24.794 | 13.612, 11.988 | 15 | 15.382 | 1065.1 | 91.497 / 93.964 |
| exfixed | 4 | 1.018 | 45.134 | 11.284, 11.285, 11.285, 11.285 | 15 | 24.708 | 1326.2 | 92.594 / 94.978 |
| nvtp2 | 1 | 0.288 | 17.137 | 17.137 | 47 | 19.654 | 416.8 | 100.935 / 102.778 |
| nvtp2 | 2 | 1.084 | 24.12 | 12.061, 12.06 | 47 | 27.467 | 596.5 | 101.327 / 103.469 |
| nvtp2 | 4 | 1.504 | 36.332 | 9.085, 9.084, 9.084, 9.083 | 47 | 44.062 | 743.7 | 101.995 / 104.628 |
| nvep2 | 1 | 0.321 | 13.076 | 13.076 | 47 | 23.496 | 348.7 | 102.785 / 104.753 |
| nvep2 | 2 | 1.246 | 19.574 | 9.787, 9.787 | 47 | 33.452 | 489.8 | 103.171 / 105.47 |
| nvep2 | 4 | 1.570 | 28.67 | 7.168, 7.168, 7.168, 7.168 | 47 | 54.469 | 601.6 | 103.893 / 106.633 |
| ds4 | 1 | 0.261 | 26.278 | 26.278 | 22 | 37.468 | 218.6 | 115.747 / 115.826 |
| ds4 | 2 | 1.323 | 30.212 | 15.107, 15.108 | 22 | 52.652 | 311.2 | 115.814 / 115.046 |
| ds4 | 4 | 1.299 | 51.157 | 12.791, 12.792, 12.79, 12.791 | 22 | 77.256 | 424.1 | 115.866 / 114.946 |

Activation measured each rank's PrepareActivate entry through local
readiness on the first request. This includes page-in and other startup
work. Subsequent widths reuse the active model. Peaks span the entire
process, including startup and teardown. ds4s used context 1024.
dspark and dswarms are the two long speculative runs below, dsplain the
matched baseline, dsv5 the image request.

| Arm | Activation seconds 0 / 1 | Peak GiB 0 / 1 |
| --- | ---: | ---: |
| extp2 | 6.414 / 6.360 | 91.067 / 88.329 |
| exep2 | 15.156 / 15.081 | 91.789 / 89.051 |
| expp2 | 14.917 / 16.367 | 81.602 / 94.173 |
| exspec | 6.597 / 6.545 | 94.513 / 91.971 |
| exfixed | 6.641 / 6.580 | 95.119 / 92.721 |
| nvtp2 | 7.283 / 6.738 | 104.778 / 102.038 |
| nvep2 | 10.544 / 9.944 | 106.787 / 104.043 |
| ds4 | 8.047 / 8.130 | 115.866 / 114.433 |
| ds4s | 8.058 / 8.077 | 113.15 / 112.977 |
| dspark | 8.731 / 8.950 | 121.805 / 121.668 |
| dsv5 | 8.195 / 8.246 | 115.473 / 115.011 |
| dsplain | 8.044 / 8.065 | 112.771 / 112.744 |
| dswarms | 8.736 / 8.752 | 121.415 / 121.287 |

Both GLM formats ran with two-band expert reconstruction in EP2.
Relative to TP2, rank 0 took an extra 8.742 s on EXL3 and 3.261 s
on NVFP4. This exercises the landing gather and both storage layouts.
The deltas also include different placement and I/O work. They cannot
isolate the GPU copy cost. PP2 ran all three widths, with more memory
on the second stage. There was no pipeline refusal.

### Distinct committed ID fingerprints per wave

| Arm | C | Short | 8K |
| --- | ---: | --- | --- |
| extp2 | 1 | c9625f03a216 | 4b5c325946eb |
| extp2 | 2 | c9625f03a216 | 4b5c325946eb, 052629c8ea08 |
| extp2 | 4 | c9625f03a216 | 052629c8ea08, 4b5c325946eb |
| exep2 | 1 | c9625f03a216 | 4b5c325946eb |
| exep2 | 2 | 2219d186888d, c9625f03a216 | 4b5c325946eb |
| exep2 | 4 | c9625f03a216 | 4b5c325946eb |
| expp2 | 1 | c9625f03a216 | 903e39eb4763 |
| expp2 | 2 | c9625f03a216 | 903e39eb4763, 052629c8ea08 |
| expp2 | 4 | 32eee0486a6d, c9625f03a216 | 052629c8ea08, 903e39eb4763 |
| exspec | 1 | c9625f03a216 | 052629c8ea08 |
| exspec | 2 | c9625f03a216 | 052629c8ea08 |
| exspec | 4 | c9625f03a216 | 4b5c325946eb, 052629c8ea08 |
| exfixed | 1 | c9625f03a216 | 052629c8ea08 |
| exfixed | 2 | cd9238be8972, c9625f03a216 | 052629c8ea08 |
| exfixed | 4 | c9625f03a216 | 4b5c325946eb, 903e39eb4763 |
| nvtp2 | 1 | c63d03dd3c98 | 052629c8ea08 |
| nvtp2 | 2 | ad437e336bf3 | 052629c8ea08, 903e39eb4763 |
| nvtp2 | 4 | 528b2279a0f0, b324ea215b81, c63d03dd3c98 | 4b5c325946eb |
| nvep2 | 1 | ed7d2a783c34 | 903e39eb4763 |
| nvep2 | 2 | c63d03dd3c98 | 052629c8ea08, 4b5c325946eb |
| nvep2 | 4 | 32eee0486a6d, b94c1701ae19, c63d03dd3c98 | 052629c8ea08 |
| ds4 | 1 | 92146761b3f0 | 3505b8db9c68 |
| ds4 | 2 | 92146761b3f0 | 3505b8db9c68 |
| ds4 | 4 | 92146761b3f0 | 3505b8db9c68 |

Plain DeepSeek matched at every width for both prompts. EXL3 TP2
matched across short widths. EP2 C2 split after 37 joined decode
waves, leaving ten single-owner waves. PP2 C4 also diverged. Both
NVFP4 placements reproduced their respective short C1 IDs cold and
warm. Each correctly identified Paris in the reasoning, with TP2
saying “no extra text” and EP2 “no additional text”. Neither placement
was invariant across widths. The 8K GLM continuations also differed.
These results do not establish exact verification or independent
numerical quality.

### C1 useful bandwidth estimate

For plain TP2 count first-band resource payload bytes except token
embedding, with the output codes and output signs or dense head
halved for the vocabulary split. Add
one band of expert array payloads weighted by active fraction. Both
GLM indices contained 305 cells and 129 mirrors. For example layer
3 down codes split on dim 0, gate and up on dim 1. NVFP4 includes
a fused gate/up and block scales. This counts the index's logical
first band once. DeepSeek uses the W5D estimate.

| TP2 | Dense including output | Expert bytes × fraction | Useful GB/s | % of 235 GB/s |
| --- | ---: | ---: | ---: | ---: |
| GLM EXL3 | 3174995204 | 76473186048 × 8/288 | 165.51 | 70.4 |
| GLM NVFP4 | 8261107744 | 85614133248 × 8/288 | 182.33 | 77.6 |
| DeepSeek | 3347102944 | 99114024960 × 6/384 | 128.65 | 54.7 |

Multiply by warm short C1 tok/s per rank. This is a useful-byte
model against the W5D reference ceiling, without hardware counters,
padding, KV, activations, external tables or redundant reads.
Shared reads, expert overlap and pipeline imbalance make direct
scaling by concurrent throughput misleading.

## Paired DFlash2

The original exspec process recorded 410 speculative units, but zero
proposals. At both 256 and 1024 chunk sizes a refusal probe showed
`catalog coverage: a step's weight of 475791360 bytes`. TP2 had
cut the target output matrix along vocabulary, while the replicated
drafter requested the full matrix. The check prevented an out-of-range
read. Planning now takes the composed model during activation and
excludes cuts through tensors borrowed by another stage. Other TP
layer choices remain available. No catalog guard was changed.

The corrected run used four slots, chunk 256, context 9216,
`wave_form = "speculative"`, `history_rows = 0` and `draft_rows = 7`.
The cold C1 request took 7.901 s to first delta and accepted 36 of 47.
Warm short C1 accepted 36/49 in 11 draft/verify pairs. C2 accepted
59/88 in 15 joined pairs and two single-owner tails. C4 accepted
128/156 in 15 joined pairs. C1 and C4 matched the short plain target.
One C2 owner differed. New graph records in the warm short sequence
were 5, 10 and 6. Speculation improved C1 and lost aggregate throughput
at C2 and C4 in these samples. This is a scheduling and correctness
diagnostic, with no recommendation to enable a slower path.

For the 8K waves C1/C2/C4 accepted 4/8, 8/18 and 17/30, respectively.

## DeepSeek long reply and media

The TP2 target ran at context 9216, one slot, chunk 256. DSpark
`cc02d2fe61af4cc53a29c14df4b21e733e0794c6c1ed3905461625f5ff1bf62a`
occupied 7979272776 bytes with receipt
`ce3604a4d053eb9f59d7441927de6a101496474a3965cfa757c88663cc233ebd`.
After a short request each process repeated “List the first 100 positive
integers and their squares, one per line.”, 45 tokens in and 192 out.
Draft and verify times sum rank 0 synchronous paired phase calls.
They include control and waiting, exclude transaction work outside
the phase and are not kernel times. Captures count new rank 0 graph
records during each request.

| Process and reply | tok/s | Accepted / proposed | Draft calls / s | Verify calls / s | Plain steps / s | Captures | IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Plain 1 | 24.939 | — | — | — | 191 / 7.622 | 0 | 9771b949e4a9 |
| Plain 2 | 24.948 | — | — | — | 191 / 7.620 | 0 | 9771b949e4a9 |
| DSpark A1 | 45.777 | 147/183 | 43 / 0.572 | 43 / 2.840 | 1 / 0.328 | 1 | e2318e483dce |
| DSpark A2 | 52.406 | 148/188 | 43 / 0.565 | 43 / 2.876 | — | 0 | 9771b949e4a9 |
| DSpark B1 | 51.061 | 147/186 | 44 / 0.620 | 44 / 2.890 | — | 0 | e2318e483dce |
| DSpark B2 | 45.727 | 147/185 | 43 / 0.602 | 43 / 2.811 | 1 / 0.295 | 1 | 9771b949e4a9 |
| DSpark B3 | 50.528 | 146/193 | 44 / 0.610 | 44 / 2.897 | 1 / 0.040 | 0 | 9771b949e4a9 |

A2 and B3 accepted 78.7% and 75.6%. The warm speedup over plain
was 2.10× and 2.03× on this highly predictable task. Verify dominated
the phase time. The W5D short-run loss does not generalize to this
workload. Capture alone cannot explain the difference, since output
length and acceptance changed too. Both first speculative replies
diverged from plain even though B1 captured no graphs. One additional
four-slot check at context 1024 gave 25.798 / 30.462 / 51.336 aggregate
short tok/s, the same short IDs and 25.025 tok/s on the second long reply.

For the DeepSeek image, the full-source vision import timed out. The
checkpoint index located all vision and aligner weights in the unmodified
last shard, `model-00041-of-00041.safetensors`, SHA-256
`2d73598405be2fb168aa5fa8cb5fad3041f7a75bd44cdf6f34bee5cce06c5e95`.
Importing it as `model.safetensors` alongside the original config on
spark-b yielded vision artifact
`75ccb2b306bebb9f4a6a5121edd8377ec7642ff241561562c1d0ee81a4629e81`,
970993430 bytes, receipt
`b3e2b95954364c75671e7f29bc0cff3907552cf4b39372be0fb82955249f4420`.

The renderer initially exceeded its projection budget because the
request charged it before binding the image block separator. With that
charge corrected, the real GPU tower and 3 × 3 aligner processed the
same 629 × 473 cat at 630 × 476 and emitted 194 × 5120 values, within
the 1024-row limit. The output hash was
`30ebae2dcb3364da3fb7967711172ab20e78c6c041f6f4aeb823d381a72bf36b`.
The paired path refused the resulting embedded prefill at chunk 0
with `unsupported paired inputs`.

A temporary, single-image diagnostic build sent the offset and all
194 × 5120 FP32 values bit-for-bit in the otherwise unused target
feature-position vector. It preserved negative media keys within the
span and committed the media history on the follower, separately from
the step's placeholder tokens. Committing placeholders instead had
failed the next paired phase. Context 9216, chunk 1024, one slot.
The same image and question then completed streaming chat with 232
prompt tokens, 160 generated, first delta 10.634 s, peak rank 0
116.555 GiB. The model identified “A simple, hand-drawn cartoon cat”,
“Two pointed triangular ears on top of the head” and “Two small black
slanted dashes for eyes”. This proves the GPU tower and language path
on this input. The transfer was a fixture specific to this diagnostic,
removed from the builds. Production paired media still needs an
explicit protocol, validation and memory accounting.

## Regression checks

Restored the uninstrumented sources on both Sparks, including the
ordinary artifact reader, paired protocol and video gate. Built
`llmp-runtime` and the targeted tests with the spark-local configuration.
Direct planner test launch initially lacked `LLMP_TEST_DATA`. With
the test data and scratch directories from the CTest configuration,
both hosts passed the following suites without skips.

| Test | Passed per host |
| --- | ---: |
| chat_test | 55 |
| planner_partition_test | 62 |
| import_writer_test | 92 |
| part_slicer_test | 11 |
| artifact_partition_test | 1 |
| components_dsv4_test | 26 |
| pair_protocol_test | 5 |
| pair_conductor_test | 16 |
| pair_swap_test | 18 |
| component_admission_test | 116 |
| component_bindings_test | 11 |
| component_startup_gpu_test | 9 |

Workstation checks used pinned clang-format with `--dry-run --Werror`,
`python3 tools/llmp_boundaries.py` (1296 files) and `git diff --check`.
These focused checks exclude a full shared suite and all-model sweep.

A final uninstrumented short C1/C2/C4 run of the same published
directories completed on both ranks. The GLM EXL3 TP2 drafter accepted
228 of 280 proposals with 30 joined waves. NVFP4 TP2 and EP2 each
recorded 94 joined waves. All nine waves returned a Paris answer in
the sampled reasoning. C1 included cold startup. The instrumented
NVFP4 sweep above had the temporary DeepSeek reader compiled in,
though the GLM directories use the new schema. The clean repeat
confirmed both NVFP4 placements also ran with the ordinary reader.

Both hosts retained the pair store. The two GLM content receipts
matched again after deleting the temporary builds and experiment job
directories. The cleanup jobs trimmed 108603535360 bytes on spark and
134252048384 bytes on spark-b.
