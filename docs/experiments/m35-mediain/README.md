<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MediaIn: media intake on FFmpeg

Slice MediaIn (owner direction, 2026-11-13; [plan](../../plan.md)). FFmpeg 9.0.2
(LGPL-2.1-or-later, `--disable-everything` plus an allowlist) and dav1d 1.5.4
decode WebP, HEIF, AVIF, GIF (first frame), TIFF and BMP stills and MP3, AAC,
FLAC, Opus and Vorbis audio, as the default-shipped optional module `media`
(D-136). PNG and JPEG stay on stb_image and libjpeg-turbo in every profile, so
their pixels are today's by construction. The copyleft-disabled profile refuses
the other formats with `400`, by name.

Bounds were written before the first run: [bounds.json](bounds.json). The
reference is Pillow 12.3.0 (libwebp 1.6.0, libavif 1.4.2, libtiff 4.7.1),
pillow-heif 1.8.1 (libheif 1.23.6) and soundfile 0.14.0 in
`llmp-media-reference:20261114`
(`tools/reference/media_golden.sh`, fixtures and goldens in
`tests/unit/data/media/`). The test is `tests/unit/media_decode_test.cc`.

## Stills

Lossless fixtures (WebP lossless, GIF, TIFF raw/LZW/PackBits/orientation 6,
BMP 24/32-bit, odd sizes) are bit-equal to Pillow's decode, and the lossless
WebP equals `source.png`.

Lossy fixtures, gated on quality against the encoders' input (PSNR in dB,
ours ≥ reference − 0.5):

| file | ours vs truth | Pillow vs truth | ours vs Pillow |
| --- | --- | --- | --- |
| webp-lossy.webp | 28.591 | 28.582 | 52.6 |
| webp-lossy-odd.webp (77×51) | 26.290 | 26.290 | 52.6 |
| webp-exif6.webp | 28.591 | 28.582 | 52.6 |
| photo.heic | 30.915 | 30.914 | 62.9 |
| photo-odd.heic (clap 78×52 → 77×51) | 25.751 | 25.751 | 61.9 |
| heic-orient6.heic (irot) | 30.915 | 30.914 | 62.9 |
| photo.avif | 29.269 | 29.255 | 52.0 |
| photo-odd.avif | 26.776 | 26.763 | 51.6 |

The YUV planes are bit-exact by the codec specifications; the conversion to
RGB decides the rest. swscale's (FFmpeg 9.0.2) failed the gate on odd sizes
(24.74 against 26.29 dB on webp-lossy-odd: it scales the chroma by
ceil(w/2)/w, drifting across the image) and, with accurate rounding, on HEIC
(28.35 against 30.91). So planar YUV converts in llmpalooza's own code
(`YuvToRgb`): chroma upsampled as each format's reference library does by
default, which the gate chose: bilinear at the frame's siting for WebP and
AVIF (libwebp's and libavif's "fancy" upsampling), the nearest sample of the
pixel's 2×2 block for HEIF (libheif; bilinear scored 28.35–29.69 dB there).
RGB, palette and grey frames still go through swscale.

## Audio

| file | samples (ours / reference) | SNR vs truth, ours / reference |
| --- | --- | --- |
| mono16k.flac | 32000 / 32000 | bit-equal to soundfile |
| mono16k.mp3 | 32000 / 32000 | 25.925 / 25.925 |
| mono16k.vorbis.ogg | 32000 / 32000 | 32.606 / 32.606 |
| mono16k.aac (no independent reference) | 33792 | 27.498 (bound ≥ 15) |
| mono16k.m4a (no independent reference) | 33024 | 27.498 (bound ≥ 15) |
| mono16k.opus.ogg (48 kHz) | 96000 / 96000 | 139.6 against soundfile |

## Untrusted input

Bounds come before any decode (D-102): bytes, then the header's pixels and the
plan's peak memory (a HEIF clean aperture's coded size counted), then, in the
decoder, `max_pixels` from the header; audio is counted within the memory its
samples would take. Demuxers are chosen by llmpalooza's sniffing (no probing),
with an empty protocol whitelist (no protocols are compiled), `io_open`
refused and network off. HEIF item tables are bounded twice: FFmpeg's
`mov.c` is patched (an `iloc`/`iinf` count past its box made `mov_read_iloc`
allocate 2 GB from 87 bytes; 100,000 items took 9.4 s in its quadratic lookup;
`ipma` re-parsed a 90 KB file's properties for 27.6 s; none of it could be
cancelled) to check counts against their boxes before allocating, bound the
re-parsed bytes and poll the interrupt callback
([upstream/ffmpeg.md](../../upstream/ffmpeg.md)); and llmpalooza's own walk
of the boxes refuses item counts an image's pixel bound does not admit (audio
holds none). Reads poll the request's cancellation. Grid tiles are one size
within the image. Three adversarial review rounds (opus) found these; their
inputs now finish in under 2 s and 20 MB.

Fuzzing (`benchmarks/media_fuzz.cc`, seeds: the fixtures): 600 s under ASan
and UBSan on the workstation, 2,254,444 mutations, and 300 s of the
spark-native build on the GB10, 2,643,323 mutations: no finding after fixing
one (an out-of-range `AVColorSpace` read: FFmpeg copies container values into
enum fields unchecked). The opus review's hostile inputs are regression tests
(`MediaDecode.ItemTablesAreCheckedBeforeTheDemuxer`).

## NVDEC on the GB10 (rule 3; not adopted)

Driver 580.178.04, nv-codec-headers n13.0.19.1, FFmpeg 9.0.2 CLI with
`--enable-nvdec --enable-cuvid` (scratch build). NVDEC works for H.264, HEVC,
VP9 and AV1 (`-hwaccel cuda`). On the 320×240 clips looped to 2,550 frames,
median of 5:

| codec | CPU, 1 thread | NVDEC, frames on GPU | NVDEC, downloaded |
| --- | --- | --- | --- |
| H.264 | 0.470 s | 1.038 s | 1.535 s |
| HEVC | 0.412 s | 1.036 s | 1.535 s |
| VP9 | 0.361 s | 1.039 s | 1.790 s |
| AV1 | (no software decoder in that build) | 0.540 s | 0.791 s |

NVDEC's process start costs 0.29 s, and the loop restarts the decoder 51 times,
so these toy sizes favour the CPU; a fair comparison needs a 1080p clip (P5).
Stills: the GB10's HEVC decoder refuses widths below 144 (the 96×64 HEIC fell
back to software), and AVIF did not decode through NVDEC. CPU decodes the
HEIC in 2 ms. The `*_cuvid` decoders took ~5 ms a frame. Decode stays on the
CPU.

## Not done here

Open from the reviews: the total of a grid's `dimg` tile references is bounded
only by bytes (the lookup is quadratic but cancellable); the chat intake's
audio count is bounded by memory but takes no cancellation; an `ipma` budget
of 16 × `iprp` + 1 MiB would refuse a property of N bytes shared by more than
about 16 + 1 MiB / N items (no real file of 248 checked comes within 6%).

Video intake (P5) uses this layer's demuxers and decoders (H.264, HEVC, VP9,
AV1 in MP4/MOV and WebM/MKV are built); its frame sampling, bounds and tests
are P5's. No grid, 10-bit, 4:2:2, ALAC or Matroska-audio fixture exists yet.
