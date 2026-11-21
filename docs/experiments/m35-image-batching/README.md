<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 IMGB: image generation batches

Slice IMGB of M3.5's C8 (AGENTS.md rule 11: every model batches concurrent
requests, a FIFO queue is not an implementation, batching lives in the shared
skeleton). Before it, Qwen-Image-2.1 generated one image at a time:
concurrent `/v1/images/generations` requests queued behind each other, and an
`n`-image request (slice C8-N) ran `n` full denoising runs in turn.

## Design (written before the first measurement)

**What joins.** Images of one output size and step count denoise as one
*wave*: the images of every concurrent request to the model (the
dispatcher takes the queued requests to the same model, as decisions and
speech do) and the `n` images of each. Each image keeps its own prompt,
seed (image `i` of a request is seed base + `i`, as C8-N) and output. Size
and step count are the grouping key: they fix the latent rows and the
flow-matching schedule (its shift depends on the latent rows), so every
image of a wave is at the same timestep on every step. Images of another
key run in their own wave, after.

**Where it lives.** In the shared staged-execution skeleton and the
spatial components, not in a family's code:

- *Images axis.* A wave is one owner of the denoiser graph whose tensors
  carry the batch on the spatial images axis (`SpatialShape::images`, WHCN's
  N): its products, norms, modulation and residuals are row-local, so they
  see every image's rows as rows (one product a weight a step for the whole
  wave, the weight read once); the stateless attention (`attention.dense`'s
  explicit-mask path) reshapes its queries, keys and values to
  `[dim, rows, heads, images]` so each image attends only its own rows,
  under its own mask plane (`F32 [joint, joint, 1, images]`); `condition.rows`
  repeats its selected modulation over the images. Positions are every
  image's rows, image after image (`I32 [images · joint, 3]`). One image is
  exactly the single image's graph (the same nodes; the pixel pin stands).
- *Prompts of different lengths.* A wave's text rows are its longest
  member's; a shorter member's padding rows are zero, its latent rows'
  mask hides them, and they attend only themselves (finite, never read).
  The text encoder runs once a distinct prompt length (one text stage of
  the geometry each, its members its owners, `StagedProgram::pipeline_stage`
  naming the text stage for its plans and numerical grants), each owner
  writing its member's part of the wave's text port.
- *Port views.* `StagedPort::view_of`/`view_offset`: a member's text rows
  and its latent are views into the wave's text and latent ports, so the
  text owners write their parts and the decoder (one owner a member, its
  outputs observed together, `observe_all`) reads each latent, with no copy.
- *Memory.* A wave's geometry is installed with the measured admission
  every geometry has (its workspace and ports); a refusal for room halves
  the wave and tries again (`NodeBackend::GenerateImagesBatch`), so the
  bound is the node's memory. A wave holds at most the typed graph's owners
  (16, `components::kMaxSpatialOwners`, the decoder's and text stages'
  owners), the one structural bound.
- *Serving.* `Image::PrepareBatch` / `batch_capacity`, `EngineImage`'s
  `prepare_batch`, `NodeBackend::GenerateImagesBatch` (waves, admission
  with the batch's work, one swap, a member's cancellation answered 499
  while its wave goes on, a member refused alone answered alone) and the
  dispatcher's image batch. `LLMP_DIAGNOSTIC_IMAGE_BATCH=N` caps a wave at
  N images (1: the sequential arm); it is a measurement diagnostic, never
  configuration.

**What is measured** (written before the runs): images/s and each request's
latency at C1, C2 and C4 single-image requests and one n = 4 request, at
1024×1024 and 20 steps (the API's default steps) and at 512×512, against
the same binary with `LLMP_DIAGNOSTIC_IMAGE_BATCH=1` (the sequential path)
and against diffusers BF16 (the recorded comparator,
[baselines](../fast-swap/baselines.md#qwen-image-21-diffusers-bf16)), run
batched at the same cells. Bounds (D-085): a batched cell may not be slower
in images/s than the sequential arm beyond the run-to-run spread (three
passes per cell); where the wave is not at least 1.05× the sequential
arm's images/s, that is recorded as such (AGENTS.md rule 11, speed-only
features) and the policy question is answered from the numbers.

**Quality gate** (rule 11, quality not agreement): at a fixed composition
a batched image must equal its solo image's pixels or stay within the
solo path's own measured distance to the Qwen-Image reference: each image
of a wave against its solo image (PSNR, SSIM), and the wave's first image
against the retained diffusers reference under the image_generation test's
floors (32 dB, SSIM 0.98).

## Results (2026-11-21)

Composition `b237b421…` (content `c2185934…`; components `1e75f4c7…`,
`4c08e5f9…`, `9489c58e…`), 20 steps. Ours on `spark-b`, both arms the same
binary (`tools/image_bench.py`, three passes a cell; warm passes shown,
images/s); diffusers BF16 on `spark` (`diffusers_batch.py`, the
image-reference container; the checkpoint is staged there only), three
passes, spread under 1%.

| Cell | 1024² sequential | 1024² batched | diffusers | 512² sequential | 512² batched | diffusers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 (1×1) | 0.0564 | 0.0542 | 0.0387 | 0.1066 | 0.1068 | 0.178 |
| C2 (2×1) | 0.0562 | 0.0552 | 0.0396 | 0.1066 | 0.0644 | 0.164 |
| C4 (4×1) | 0.0561 | 0.0551 | 0.0341 | 0.1056-0.1062 | 0.0721 | 0.156 |
| n=4 (1×4) | 0.0558 | 0.0550 | 0.0394 | 0.1065 | 0.0662 | 0.163 |

Mean request latency, 1024² C4: sequential 44.4 s, batched 54.4-58.9 s;
n=4: 71.6 s / 72.8 s. 512² C4: 23.6 s / 44.0 s.

**The speed gate fails.** A wave is never 1.05× the sequential arm: at
1024² it is 1-4% slower (the products are compute-bound at 4,096+ rows, so
reading the weights once a step buys nothing), and at 512² it is 32-40%
slower, which batching should not cost and is a defect not yet diagnosed
(open; suspects: the per-image mask planes' attention path, `condition.rows`'
repeat, the products' exact-shape numerical grants and recorded graphs at the
wave's shapes). Against diffusers BF16 the batched arm is 1.39-1.62× at
1024² and 0.39-0.60× at 512² (the sequential arm 0.60-0.68× at 512²: the
512² gap predates this slice).

**Quality.** At a fixed composition every batched image stays within its
solo image's bound (≥ 39.46 dB, the solo path's own distance from the
reference): n = 3 at 49.40-50.09 dB, three concurrent members of three
prompt lengths (padded) at 43.94-51.50 dB (`ImageGenerationServing`, 256²,
4 steps, real weights); a batch repeats byte for byte; the single image's
frozen pixels are unchanged (`PublishedCompositionMatchesFrozenPixels`).

## Second round: causes and fixes (written before its runs, 2026-11-21)

**Census** (nsys, `spark-b`, 512², 8 steps, C2, both arms the same binary;
GB10 nsys keeps the eager runs' kernels, not every graph node's, so shares
are read, not totals). Two causes:

- *The 512² decoder ran the direct convolution.* The tiled F32 convolution
  (im2col + GEMM) was admitted only for an exact list of the 1024² decoder's
  shapes (`measured_ranks.h` `IsQualifiedSpatialTiledShape`); at 512² every
  3×3 convolution fell to GGML's `conv2d_kernel`, 250-290 ms a call at the
  large shapes, about 5.4 s an image of 21.6 s of the trace's 28.2 s of
  kernels. Both arms, so this is the 512² gap against diffusers, not the
  batch's. Fix: on the GB10 a 3×3 shape of one image within the screened envelope (at least 64×64 pixels, 64 input and 4 output channels) takes the tiled
  convolution (other devices where tuned, as before). NORMW-7 lowered the floor to 32×32: the 512²
  decoder's latent is 32×32 (spatial factor 16), so its 1,152-channel convolutions stayed direct
  ([NORMW-7](../m35-normw-7/README.md)).
- *The batch lost the denoiser's fusions.* At images > 1 the attention
  (`kQkAttention`: BF16 flash with the query norm and rotation, 0.32 s in
  the sequential trace) did not match and decomposed into F32 GEMMs and
  `soft_max_f32` (8.8 s), and the row-split modulation
  (`GatedResidualLayerNormModulateRows*`) into `k_bin_bcast`/`norm_f32`/copies
  (1.8 s against 0.25 s). Fix (shared pattern, layout and kernels): both
  take the images axis (grid z over images, a mask plane an image; the
  split repeats with a period of the joint rows); one image keeps its graph.
  The FA2 prefill kernel also takes ggml's ne[3] (independent attentions, a
  mask plane each), for attention that is not the fused form.

**Gate** (bounds before the runs, D-085 and AGENTS.md rule 11): images/s at
C1, C2, C4 and n = 4, 512² and 1024², 20 steps, three passes a cell (one
cold, two warm; the warm ones read), batched against
`LLMP_DIAGNOSTIC_IMAGE_BATCH=1` on the same binary, then against diffusers
BF16 (the first round's numbers). A wave is adopted for a cell only where
it is at least 1.05× the sequential arm (or smaller with disjoint ranges);
elsewhere the serving policy must cap it at one image, so the shipped arm is
never slower than the sequential one beyond its spread. The tiled
convolution is a speed-only change in both arms: the 512² sequential arm
must be at least 1.05× the first round's 0.1066 images/s, and 1024² (whose
decoder already took it) within the 1.10× band. Quality: ImageGenerationServing
and PublishedCompositionMatchesFrozenPixels unchanged in their bounds.

## Second-round results (2026-11-21)

Composition `b237b421…` (components as above, unchanged through the runs),
`spark-b`, 20 steps, warm passes (images/s), the same binary for both arms
(`LLMP_DIAGNOSTIC_IMAGE_BATCH=1` against `=16`, a forced wave):

| Cell | 512² seq | 512² wave | ratio | 1024² seq | 1024² wave | ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 0.2559-0.2564 | 0.2498-0.2499 | 0.98 | 0.0551-0.0552 | 0.0544-0.0555 | 1.00 |
| C2 | 0.2552-0.2553 | 0.2065-0.2496 | 0.81-0.98 | 0.0549 | 0.0566 | 1.03 |
| C4 | 0.2495-0.2499 | 0.2055-0.2251 | 0.82-0.90 | 0.0551-0.0552 | 0.0529-0.0531 | 0.96 |
| n=4 | 0.2529-0.2531 | 0.2252-0.2256 | 0.89 | 0.0545-0.055 | 0.0578-0.0581 | 1.06 |

- *Tiled convolution:* 512² sequential 0.2559 against the first round's
  0.1066 (2.40×; passes the 1.05× bound); 1024² sequential 0.0551 against
  0.0562-0.0564 (0.98×, inside the 1.10× band). Against diffusers BF16
  (first round, and its profile: 512² 5.67 s an image, 266 ms a transformer
  step, VAE 245 ms; 1024² 25.7 s, 1,233 ms a step, VAE 967 ms): 512² 1.44×
  (C1), 1.56-1.60× at C2-C4; 1024² 1.42-1.62×. The 512² gap is closed.
- *Fusions over images:* the forced wave went from 0.60-0.68× to 0.81-0.98×
  of in turn at 512² and from 0.96-0.98× to 0.96-1.06× at 1024². A wave wins
  the 1.05× bound only at 1024² n = 4 (one prompt; 1.06×, disjoint ranges):
  the denoiser is compute-bound from 512² on the GB10 (one image's step about
  160 ms against about 150 ms to read its weights), so reading the weights
  once a wave buys almost nothing, and a padded wave (C4, prompts of several
  lengths) pays its padding rows. The remaining 512² wave loss (to 0.81×,
  with run-to-run swings inside the forced arm) is not diagnosed (open).
- *Policy:* measured (`image_wave_policy.h`), so the shipped arm runs a size
  in turn wherever its wave does not win; the policy arm at 512² (no
  diagnostic, five passes) learns and settles: C2 0.190, 0.209 (learning),
  then 0.2482-0.2513 (in turn, 0.97-0.98× of the forced sequential arm's
  0.2553 while it still explored a second width; that exploration is now
  bounded to one losing width).

## Re-time after the NORMW-4/5 merge (bounds before the run, 2026-11-21)

Rebased onto NORMW-4/5 (`fused.qk_attention` reads an F32 or BF16 query
norm weight; the text encoder and DiT re-imported with F32 norm scales,
content `76866760…` / `75427940…`, composition `b237b421…` unchanged), the
fused attention takes both weight types over the images axis. The DiT's
per-step kernels differ from the gated binary's, so one cell pair is
re-timed on `spark-b`, same harness, three passes (one cold, two warm):
1024² n = 4 forced wave and in turn, 512² C1 in turn. Bounds (D-085,
coarse): each arm at least the second round's low warm pass / 1.10 (512²
C1 in turn ≥ 0.2326 images/s; 1024² n = 4 in turn ≥ 0.0495, wave ≥
0.0525). NORMW-4/5 measured the new artifacts at 0.97× the old time, so
both arms may be a few percent faster; the 1024² n = 4 wave's ratio to in
turn is recorded (the policy is measured, so a ratio under 1.05 changes only
what it learns, not the bound).

### Re-time results (`spark-b`, `--gpu`, 20 steps, warm passes, images/s)

| Cell | Bound | Read | Verdict |
| --- | ---: | ---: | --- |
| 1024² n = 4 in turn | ≥ 0.0495 | 0.0558-0.0559 | pass |
| 1024² n = 4 forced wave | ≥ 0.0525 | 0.0581-0.0582 (1.04× in turn) | pass |
| 512² C1 in turn | ≥ 0.2326 | 0.2269-0.2273, then 0.2283-0.2300 (4 jobs, 62-69 °C) | **fail (0.89×)** |

Temperatures: the 512² job `imgb-f-time2` ran at 62 °C (65 °C after, SM clock
2,405 MHz); the A/B below at 62-69 °C. Heat is not the cause: the cell does not
come back above the bound at 62 °C. The 1024² cells' temperatures were not
logged.

**512² C1 in turn against main (bounds written before the runs):** the 0.2559
that set the bound was measured on the old BF16-norm artifacts, so the right
comparison is IMGB against main `a402bbb2` (a refbuild on `spark-b`, the same
installed F32-norm artifacts, the same harness, 20 steps, 3 rounds a side;
IMGB with `LLMP_DIAGNOSTIC_IMAGE_BATCH=1`, main without: it has no wave
diagnostic). Bound: IMGB at least main's low warm pass minus main's range
(0.1063 - 0.0007 = 0.1056). Main (jobs `imgb-ab512b`): 0.1068-0.1070,
0.1070, 0.1063-0.1065 (9.35-9.41 s an image). IMGB (`imgb-ab512`): 0.2294-0.2297,
0.2298-0.2300, 0.2283-0.2286 (4.35-4.38 s). IMGB is **2.14×** main (pass): main
has no tiled 512² decode, so IMGB is not the cause of the drop.

Where the 0.2559 went (4 steps against 20, same cell, one pass pair each):

| Arm | 4 steps | 20 steps | per step | fixed (text encoder, VAE, ...) |
| --- | ---: | ---: | ---: | ---: |
| IMGB | 1.44 s | 4.37 s | 183 ms | 0.71 s |
| main | 6.40 s | 9.35 s | 184 ms | 5.66 s (direct-convolution decode) |

IMGB and main step identically (183 against 184 ms), so IMGB changes nothing
per step at one image. The earlier IMGB number implies about 160 ms a step,
so the per-step cost at 512² rose about 14% when NORMW-4/5 installed the
F32-norm text encoder and DiT artifacts (NORMW-4/5 timed the artifacts at 1024²
only, 0.97×). It belongs to those artifacts, not to this slice, and is open in
plan.md (F32 norm scales at 512²: find the kernel that costs more per step;
suspect the modulation or norm kernels' F32 weight reads, small shapes).
**Correction (NORMW-7):** the step cost did not rise. Same binary, the two artifact sets step alike
(182-184 ms), and so does `928db059`. The 0.47 s went to the decoder's 32 x 32 convolutions, which this
slice's 64 x 64 floor left direct; NORMW-7 lowered the floor
([report](../m35-normw-7/README.md)). The shipped 512² C1 figure here, before that fix, is 0.229 images/s (4.37 s an image against diffusers BF16's 5.67 s, 1.30×).
