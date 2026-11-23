<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# P5: video input through MediaIn, Gemma 4 frames

Slice P5 serves video content parts (`video_url`, inline `data:` URLs) on
the chat route for Gemma 4 26B-A4B and 31B: the first video stream is
demuxed and decoded by MediaIn's FFmpeg (H.264, HEVC, VP8, VP9, AV1 in
MP4/MOV and Matroska/WebM), sampled as transformers' `Gemma4VideoProcessor`
samples it, each frame fitted and run through the gemma4v tower as an image
of its own, with the processor's `MM:SS` text before each frame's wrap.
The bounds were written before any run: [bounds.json](bounds.json) (G1–G3,
controls, speed, NVDEC) and [bounds-g4.json](bounds-g4.json) (G4 made
concrete).

| | |
| --- | --- |
| Reference | transformers 5.22.1 `Gemma4Processor`/`Gemma4VideoProcessor` (`llmp-hf-reference:20261103`) on frames decoded by PyAV 19.0.2 (`llmp-media-reference:20261114`), the processor's config from `google/gemma-4-26B-A4B-it@4d7ae498` |
| Fixtures | 18 clips: MediaIn's 8 committed clips (`tests/unit/data/media/inputs/video`) and 10 made by `video_gemma4_golden.py inputs` (H.264, HEVC, VP9 at 320×240, 321×241 4:4:4 and 4:2:0, 1920×1080, a 75 s clip, an NTSC-rate clip, 64 frames in Matroska). The image has no AV1 encoder, so AV1 is covered by the committed clips only ([inputs.json](golden/inputs.json)) |
| Goldens | [golden/index.json](golden/index.json) (sampled indices, timestamps, frame size, rows, prompt ids' digests); the trimmed copy for the committed clips is `tests/unit/data/media/golden/video-gemma4.json`. The clips, the processor's fitted frames (`<clip>.ref.png`), the truth frames resized by the processor's own resize (`<clip>.truth.png`) and the prompt ids (`<clip>.ids.i32`) stay on both Sparks under `~/.local/share/llmp/references/m35-p5/` |
| Tests | `unit.VideoReference.*` (G1 on the committed clips), `unit.VideoReferenceModels.*` (`models`: G1 and G2 on all 18), `VisionServingGpuGemma4.AVideoPromptRendersAsTheProcessors` (G3 and the frame cap), `VisionServingGpuGemma4.AVideoPromptScoresWithinTheBounds` (G4; runs only with `LLMP_VIDEO_G4=1`; gated on P5b's clips, P5's printed), `VisionServingGpuGemma4.AVideoIsFittedOffTheDriver` (P5b's media worker), `unit.MediaDecode.Video*` |

## G1: sampling (invariant)

Our header (`media::InspectVideo`: the stream's stated frame count, or its
packets counted in Matroska; its average rate) and `chat::SampleVideo`
equal the processor's sampled indices, `MM:SS` text, fitted frame size and
rows on all 18 clips (32 frames of 432×336, 63 rows, or 528×288, 66 rows,
at 1080p; 25 frames for the 25-frame clips).

## G2: frame pixels (quality)

Each fitted frame's PSNR against the truth frame (the source frame resized
by the processor's own resize), ours against the processor's, worst frame
of each clip; and ours against the processor's frames, mean.

The first run failed on every 4:2:0 clip (worst margins −1.3 to −5.8 dB,
agreement 30–36 dB) and refused the 1080p H.264 and HEVC clips ("changes its
picture size mid-stream"). Diagnosis on the reference's own decoded frames:
the resize is not the cause (Pillow's antialiased bicubic, which
`ResizeImage` implements, agrees with the processor's torchvision resize at
72–75 dB with no margin to truth); the chroma upsampling is. swscale's
`rgb24` conversion (PyAV's `to_ndarray`) replicates each chroma sample over
its luma pair, and for a 4:2:0 frame of odd size stretches the chroma plane
over the luma's extent; MediaIn's sited bilinear upsampling (gated for
stills against libheif) is 1.5 to 5 dB further from these clips' source
frames, whose chroma was made by swscale the same way. The 1080p refusal
was the decoder's coded size (1088 rows) left uncropped.

Fixed per the decision tree (the candidate closer to truth is adopted):
video frames are converted with replicated chroma, or stretched chroma for
a subsampled odd size (`Upsampling::kBlock`/`kScaled` in
`media_decode_ffmpeg.cc`), and decoded with cropping applied (its bound the
coded size). Result on all 18 clips:

| | worst margin to truth | agreement with the processor |
| --- | --- | --- |
| 4:2:0 even sizes (15 clips) | −0.020 to +0.001 dB | 52.3–52.9 dB |
| 4:2:0 odd size (VP9 321×241) | −0.000 dB | 67.2 dB |
| 4:4:4 odd size (H.264, HEVC) | −0.001 dB | 68.2 dB |
| bound | ≥ −0.5 dB | ≥ 35 dB |

Controls: the dropped-frames control's worst margin is −8.3 to −21.6 dB on
every clip, and the grey control fails both statistics: both fall outside.

## G3: prompt ids (invariant)

A `video_url` body through `ParseChatRequest` and `PrepareChat` gives the
processor's `input_ids` outside the frames' rows, every frame's 63 or 66
rows where the processor put its video tokens, on six clips (320×240,
1080p, VP9 321×241 4:2:0, the 75 s clip, a 25-frame clip, AV1 in
Matroska), on 26B-A4B and 31B. Frame cap: with 1,200 tokens of room the
320×240 clip takes 16 of its 32 frames (1,171 tokens), and one more would
not fit; with 20 tokens of room the request is refused.

## G4: reply scores (quality) — not passed on P5's clips (see [P5b](#p5b))

Truth: HF F32 26B-A4B (peak 104.4 GB on the GB10, device-resident) on the
processor's video, teacher-forced on the HF BF16 greedy reply
([g4-*.reply.json](golden/)); spread: the BF16 forward against it. The
reference is our gemma26 + gemma26-vision fed the processor's fitted frames
(ref.png); ours is the chat route. Gate per bounds-g4.json:

| clip (rows) | statistic | ours − reference | 2 × spread | |
| --- | --- | --- | --- | --- |
| 1080p (48) | mean / p99 \|Δ target logprob\| | 0.026 / 0.394 | 0.168 / 1.387 | pass |
| 1080p (48) | mean / p99 worst top-32 | 0.162 / 1.303 | 2.934 / 7.003 | pass |
| 1080p (48) | hard mismatches | 5 vs 4 | +8 | pass |
| 320×240 (12) | mean / p99 \|Δ target logprob\| | 0.169 / **1.816** | 0.191 / 1.252 | **p99 fails** |
| 320×240 (12) | mean / p99 worst top-32 | 0.704 / 1.012 | 2.736 / 4.540 | pass |
| 320×240 (12) | hard mismatches | 2 vs 2 | +4 | pass |

Controls: the grey control is far outside on both clips (mean 3.04 and
1.40 against the reference's 0.21 and 0.08). The dropped-frames control is
**inside** on both (mean −0.037 and +0.052 against the 0.19 and 0.17
bound): on these clips neighbouring sampled frames are 1–2 source frames
apart and the reply ("a yellow circle moves across…") does not depend on
them, so the gate is blind to frame dropping. 31B (smoke, scored against
the 26B truth): ours and the reference agree (mean 0.59/0.54, 0.76/0.76).

The 320×240 reply is 12 tokens (BF16 stops early), so its p99 is its worst
row; ours and the reference differ only by the frames' 52 dB pixel
difference, so that row is sensitive to the frame bits rather than to the
video path. Per the decision tree the statistic must be strengthened (a
clip and prompt whose answer depends on frame order and count; more rows)
before any served claim; video is not claimed served.

## P5b

Slice P5b re-ran G4 on clips that can tell frames apart, moved the decode
off the driver and closed P5's intake gaps.

### G4 on frame-order and frame-count clips — passed on 26B-A4B

Pre-registered in [bounds-g4b.json](bounds-g4b.json) before any clip was
encoded or scored: two 640×480 H.264 clips of 32 frames at 4 fps
([clips/](clips/), `video_gemma4_golden.py events`), every frame sampled,
whose events sit on odd frames only: `g4b-order` (four coloured shapes on
frames 3, 11, 19, 27; "list every shape with its colour in order, then the
count") and `g4b-count` (a black disc on six frames; "how many times, when,
the total"). Truth: HF F32 26B-A4B teacher-forced on the HF BF16 greedy
reply (at most 128 tokens; [golden/g4-g4b-*](golden/)); spread: HF BF16
against it; the gate, per statistic, ours − reference ≤ 2 × spread. The
dropped-frames control replaces every odd frame by its even neighbour, so
every event is gone. Run `p5b-g4-26` on `spark` (gemma26 UD-Q4_K_M +
gemma26-vision, `LLMP_VIDEO_G4=1`):

| clip (rows) | statistic | ours − reference | 2 × spread | |
| --- | --- | --- | --- | --- |
| order (38) | mean / p99 \|Δ target logprob\| | −0.004 / −0.116 | 0.021 / 0.308 | pass |
| order (38) | mean / p99 worst top-32 | 0.047 / 0.073 | 1.640 / 4.232 | pass |
| order (38) | hard mismatches | 0 vs 0 | +0 | pass |
| count (59) | mean / p99 \|Δ target logprob\| | 0.000 / −0.114 | 0.014 / 0.241 | pass |
| count (59) | mean / p99 worst top-32 | 0.119 / 0.706 | 2.040 / 4.518 | pass |
| count (59) | hard mismatches | 1 vs 1 | +2 | pass |

Controls, mean \|Δ target logprob\| minus the reference's, against the
0.021 (order) and 0.014 (count) bound: grey 0.534 / 0.189, dropped 0.540 /
0.199, reversed 0.589 (order, required) / 0.048 (count, reported): all
outside, so the gate sees frame content, order and count on both clips.
P5's two clips, rerun with the same test, are reported, not gated (their
dropped control was inside). 26B-A4B's video is served
(`kVideoQualifiedWidths` in `src/runtime/engine_vision.cc`, by the width
its rows enter the LLM at).

**31B: not qualified (a control inside).** Truth: HF F32 31B with the
layers past the GB10's memory offloaded to disk (`p5b-hf31` on
`spark-b`, [golden/g4-31b-*](golden/)); run `p5b-g4-31` on `spark`
(gemma31 UD-Q4_K_XL + gemma31-vision):

| clip (rows) | statistic | ours − reference | 2 × spread | |
| --- | --- | --- | --- | --- |
| order (39) | mean / p99 \|Δ target logprob\| | 0.002 / 0.049 | 0.008 / 0.104 | pass |
| order (39) | mean / p99 worst top-32 | −0.006 / −0.306 | 0.643 / 1.045 | pass |
| order (39) | hard mismatches | 0 vs 0 | +0 | pass |
| count (64) | mean / p99 \|Δ target logprob\| | −0.000 / −0.001 | 0.160 / 0.025 | pass |
| count (64) | mean / p99 worst top-32 | 0.071 / 0.429 | 1.406 / 3.917 | pass |
| count (64) | hard mismatches | 1 vs 1 | +2 | pass |

Controls (minus the reference's mean, against 2 × spread): order: grey
0.676, dropped 0.559, reversed 0.694 against 0.008, outside; count: grey
**0.085** and dropped **0.081** against **0.160**, inside. 31B's count
spread has its mean (0.080) above its p99 (0.012): one row's BF16 forward
differs from F32 by about 5 nats (its one hard mismatch), which sets the
mean bound. By the pre-registered rule a control inside means the gate is
blind on that clip, so 31B's video stays refused, no statistic changed
after the run. Ours and the reference agree closely on both clips (count
mean 0.092 each). The G4 test asserts that its verdict agrees with the
served qualification (a qualified model passes every check, an
unqualified one fails one).

### Decode off the driver

On the cohort path a video member waits in `kMedia` while the node's media
worker (`runtime::MediaWorker`: one host thread, a bounded queue, jobs
polled for cancellation at every packet) decodes, samples and fits it; its
memory (fitted frames, rows, the decode's peak) is charged on the driver
before the job is queued. `AVideoIsFittedOffTheDriver` checks that a
video's Start returns before its fit, that a generating text peer runs
units while the video decodes, that a member cancelled mid-decode retires
in less than a fit's time, and that the answers equal the serial path's.
A cancelled member whose job is still queued is dropped by its waiter at
once (it never waits out the decode ahead of it); the worker's destructor
cancels the running job too. Two limits remain: each queued video's decode
peak is charged from its submission, though the worker decodes one at a
time, so several queued videos can be refused (`503`) where serial
decoding would fit; and the header's inspection (its first frame decoded,
a Matroska file's packets counted) and the video's content digest still
run on the driver at Start, bounded by the bytes. A decode stuck inside
one libav call (it polls cancellation at every packet and read) is not
recovered, as on the serial path. Measured on the final tree
(`p5b-g4v-gemma26v`, 1080p clip, 32 frames): the fit takes 5.08 s alone
and the cohort's Start 0.026 s; the text peer's reply grew by 44 bytes over 15 units
while the video decoded; a member cancelled mid-decode retired in
0.009 s. The tower's encoding of the 32 frames is still one driver unit
(the longest unit beside the peer, 4.59 s).

### Intake

- Frame rate: a stream stating none takes its packets' mean interval over
  the whole stream (`fps_from_timestamps`). Measured against PyAV
  (`video_gemma4_golden.py vfr`, [vfr.json](vfr.json)): on a constant-rate
  WebM with its `DefaultDuration` removed, PyAV's `average_rate` (after
  `avformat_find_stream_info`) is 25/1, as ours; on a variable-rate WebM
  (20 frames 40 ms apart, then 20 frames 100 ms apart) PyAV states no
  average rate at all (0/0; guessed 50/1), so the reference has no rate to
  sample by, while a mean (14.13 fps) would label frame 20, at 0.86 s, as
  00:01. So a rate is taken from timestamps only when every packet
  interval is within 10% of the mean (room for a millisecond time base's
  rounding up to 60 fps), and a variable-rate stream stating no rate is
  refused (`400`), as the reference has no rate for it.
  `avformat_find_stream_info` is not adopted: it adds nothing PyAV's rate
  would match.
- Size: the frames' size is the first decoded frame's (the bitstream's
  cropping); the container's stated size is carried beside it, and the
  decoder's bound and the decode's charged peak take per axis the larger
  of the two. The header's first-frame decode is charged to the request
  memory while it runs (`VideoInspect::hold`).
- An earlier turn's video keeps the frames it was given (the fit memo); new
  videos drop frames before new images shrink; MP4 item tables in a video
  are read as a still's extra items, at most 1,024.

## NVDEC

Not adopted here, owed. FFmpeg is built with `--disable-hwaccels`; NVDEC
needs a new locked source (nv-codec-headers, MIT), the `nvdec`/`cuvid`
configure switches for the aarch64 and x86-64 builds, and a hardware-frame
path in `DecodeVideoFrames` (a CUDA device context, `get_format`, frame
transfer or device-side conversion). That is not a small build change, so
per bounds.json the 1080p/4K median-of-5 comparison is owed with it.
MediaIn's measurement (320×240, CLI) found NVDEC slower than one CPU
thread; a 32-frame 1080p sample decodes on the CPU in well under the
tower's time.

## P5c: Qwen3-VL video

Slice P5c adds Qwen3-VL / Qwen3.5 video (`video_url`) on top of P5b's video
intake (`MediaWorker`, `DecodeVideoFrames`, fit memo) and P3b-1's Qwen3-VL
tower (`qwen3vl_merger`, interleaved M-RoPE) in shared components (D-107):

- **Temporal-patch-2 paired convolution** (`image.input` + `conv.spatial`
  `paired`): dynamic `image.input` accepts 1 or 2 frames (`[W, H, 3, images]`),
  and `conv.spatial` (`paired=true`) on 2 distinct frames concatenates
  `kernel` and `kernel2` in F32 along `in_channels` and reshapes WHCN
  `[W, H, 3, 2]` to `[W, H, 6, 1]` so one `Conv2d` computes
  `frame0 * k0 + frame1 * k1 + bias -> [pw, ph, D, 1]`, matching HF
  `Qwen3_5VisionPatchEmbed` (`Conv3d(3, D, (2,16,16), (2,16,16))`) without
  changing downstream blocks or re-importing `qwen38-vision`.
- **Sampling, resize, timestamps, and M-RoPE**: `chat::SampleVideo`
  implements `Qwen3VLVideoProcessor` (`fps=2`, `min_frames=4`, `max_frames=768`,
  `LinspaceFrameIndices`, odd-frame last-repeat padding to `temporal_patch=2`,
  `SmartResizeVideo` with `cap_pixels_per_frame=True` at `max_video_tokens=768`
  and the encoder's 2,304-cell cap, and `<t.t seconds>` pair-mean timestamps
  with outer `<|vision_start|>...<|vision_end|>` wrap matching
  `Qwen3VLProcessor.replace_video_token`). `engine::RotaryGrid` generalizes to
  3D `(t, h, w)` (default `t=1`); because Qwen3.5 separates each temporal pair
  with text timestamps, `Qwen3_5Model.get_rope_index` splits `video_grid_thw`
  into `T` `[1, h, w]` grids, matching `RotaryGrid` exactly.

### G3 and G4 on Qwen3.8-27B + `qwen38-vision` — passed

Pre-registered before any run in
[bounds-p5c-qwen3vl.json](bounds-p5c-qwen3vl.json) (SHA-256
`0024103b02e31235668d063178d1094bc6bc756de36fd1c9f5a0ea92e82eb0ac`): two
640×480 H.264 clips of 16 frames at 2 fps (`p5c-order.mp4`: four coloured
shapes on odd frames 1, 5, 9, 13; `p5c-count.mp4`: black dot on odd frames
1, 3, 7, 9, 11, 15; generated by `tools/reference/video_qwen3vl_golden.py events`
in `llmp-media-reference:20261114`). Every event sits on the second frame of a
temporal pair `(even, odd)`, so the dropped-frames control (replacing each odd
frame by its even neighbour) simultaneously tests frame sampling and that
`conv.spatial` (`paired`) convolves frame 1 with `kernel2`.

- **HF F32 truth and BF16 spread** (`Qwen/Qwen3.8-27B-FP8@017b9c7a` dequantized
  on GPU in `llmp-hf-reference:20261103`, `Qwen3VLProcessor` with
  `cap_pixels_per_frame=True`, `enable_thinking=False`, teacher-forced on HF
  BF16 greedy replies): jobs `p5c-hf-ref3` (`p5c-order.mp4`, 59 rows; BF16 vs
  F32 spread mean 0.0126, p99 0.0967, top-32 mean 0.4164, p99 0.8180, 0 hard)
  and `p5c-hf-count` (`p5c-count.mp4`, 75 rows; spread mean 0.0078, p99 0.0464,
  top-32 mean 0.3306, p99 0.8246, 0 hard).
- **G3 (`QwenVisionLlmGpu.AVideoPromptRendersAsTheProcessors`)**: 0 token
  differences against `Qwen3VLProcessor`'s `input_ids` on both clips (2,512 and
  2,505 tokens, 8 temporal spans × 300 rows), context budget frame cap verified,
  and pre-qualification `400` refusal verified.
- **G4 (`QwenVisionLlmGpu.AVideoPromptScoresWithinTheBounds`, `LLMP_VIDEO_G4=1`)**:
  jobs `p5c-g4-qwen2` (pre-qualification check) and `p5c-g4-qwen3` (after
  adding 5120 to `kVideoQualifiedWidths`) on `spark` (`qwen38-27b-q4_k_m` +
  `qwen38-vision`, top-32 floored at −20 nats):

| clip (rows) | statistic | ours − reference | 2 × spread | |
| --- | --- | --- | --- | --- |
| `p5c-order.mp4` (59) | mean / p99 \|Δ target logprob\| | −0.0020 / −0.0603 | 0.0251 / 0.1933 | pass |
| `p5c-order.mp4` (59) | mean / p99 worst top-32 | −0.0008 / −0.1532 | 0.8328 / 1.6359 | pass |
| `p5c-order.mp4` (59) | hard mismatches | 3 vs 3 | +0 | pass |
| `p5c-count.mp4` (75) | mean / p99 \|Δ target logprob\| | 0.0000 / 0.0000 | 0.0156 / 0.0927 | pass |
| `p5c-count.mp4` (75) | mean / p99 worst top-32 | 0.0000 / 0.0000 | 0.6612 / 1.6492 | pass |
| `p5c-count.mp4` (75) | hard mismatches | 6 vs 6 | +0 | pass |

Controls (mean \|Δ target logprob\| minus reference, required > 0.0251 on
`p5c-order` and > 0.0156 on `p5c-count`): grey `0.2784` / `0.0531`, dropped
`0.2340` / `0.0197`, reversed `0.0736` (required, outside) / `0.0080`
(reported). Every required control is outside, so `qwen38-vision` on
Qwen3.8-27B (recipe `kSeconds`, width `5120`, artifact-pinned in
`VideoQualified` in `src/runtime/engine_vision.cc`) is qualified, while other
5120-wide `qwen3vl_merger` towers such as `clef-vision` remain refused (`400`)
until their own G4 passes.
