<!--
SPDX-FileCopyrightText: 2026 llmpalooza contributors
SPDX-License-Identifier: Apache-2.0
-->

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
| Tests | `unit.VideoReference.*` (G1 on the committed clips), `unit.VideoReferenceModels.*` (`models`: G1 and G2 on all 18), `VisionServingGpuGemma4.AVideoPromptRendersAsTheProcessors` (G3 and the frame cap), `VisionServingGpuGemma4.AVideoPromptScoresWithinTheBounds` (G4; runs only with `LLMP_VIDEO_G4=1`, fails on gemma26v), `unit.MediaDecode.Video*` |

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

## G4: reply scores (quality) — not passed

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
