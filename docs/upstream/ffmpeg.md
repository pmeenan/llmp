<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FFmpeg

Pinned: FFmpeg 9.1 (`ffmpeg-9.1.tar.xz`, tag `n9.1`, commit
`74e4393595cf2b5857f0da925c4e0dd74ea306e5`), built by
`third_party/patches/ffmpeg/0001-llmp-build.patch` (rebased onto 9.1 on
2026-12-07; originally slice MediaIn,
[report](../experiments/m35-mediain/README.md)).

## HEIF item parsing in the ISO-BMFF demuxer trusts its counts

`libavformat/mov.c`, 9.0.2. Found by slice MediaIn's adversarial reviews.

- `mov_read_iloc` reads `item_count` (32 bits from version 2) and
  `av_realloc_array`s and memsets that many item pointers before reading one
  item: an 87-byte file (`ftyp`, `meta{iloc v2, item_count 0x0FFFFFF0}`)
  allocates ~2 GB. `mov_read_iinf` does the same with `entry_count`. Both
  boxes are dispatched by type wherever `mov_read_default` runs (`tref`,
  `ilst`, a `hoov` taken for `moov`, `mov_read_meta`'s scan for `hdlr`), so a
  caller cannot pre-filter them reliably.
- The item lookups in `mov_read_iloc` and `mov_read_infe` and the tile lookup
  in `mov_parse_tiles` are quadratic (100,000 items in a 1 MB file: 9.4 s).
- `mov_read_iprp` re-runs `mov_read_default` over the whole property box for
  every `ipma` association, from memory: a 90 KB file (an `ipco` property with
  10,000 empty children, named by 10,200 associations) took 27.6 s CPU.
- None of these loops polls `AVFormatContext.interrupt_callback`, and the
  in-memory re-parse never calls the caller's read callback, so
  `avformat_open_input` cannot be cancelled.

Llmpalooza's patch (in `0001-llmp-build.patch`): refuse an `iloc` count above
`atom.size / 6` and an `iinf` count above `atom.size / 12` before allocating;
bound the bytes `ipma` associations re-parse to 16 × the `iprp` box plus 1 MiB;
call `ff_check_interrupt` in `mov_read_default`'s loop and the `iloc`, `iinf`,
`ipma` and tile loops. To send upstream: the count checks and interrupt polls
as they are; for the re-parse, parsing each property once and sharing the
result per association would remove the amplification. The repro inputs are
`MediaDecode.ItemTablesAreCheckedBeforeTheDemuxer` in
`tests/unit/media_decode_test.cc`.

## libavutil/aarch64/crc.S states GPL terms

`libavutil/aarch64/crc.S` (9.0.2; Zhao Zhili 2025, Shreesh Adiga 2026) carries
a GPL-2.0-or-later header, but `LICENSE.md` does not list it among the GPL
parts, and an LGPL build (`--disable-gpl`) still compiles it on aarch64
(`ARMV8-OBJS += aarch64/crc.o`). Llmpalooza drops it from the Makefile and
configures `--disable-arm-crc --disable-pmull --disable-eor3` (crc.h's PMULL
path calls into it). Upstream should relicense the file to LGPL-2.1-or-later
or list it as GPL and make it depend on `--enable-gpl`.

## swscale's 4:2:0 chroma drifts on odd sizes

swscale 10.1.102: converting `yuv420p` 77×51 to RGB scales the chroma plane
from ceil(77/2) = 39 to 77 columns, so chroma drifts across the image
(PSNR 24.74 dB against 26.29 for libwebp on the same planes); with
`SWS_ACCURATE_RND` a full-range `yuvj420p` HEIC also scored 28.35 against
30.91. Llmpalooza converts planar YUV itself (`YuvToRgb` in
`src/chat/media_decode_ffmpeg.cc`). Not yet reduced to a standalone repro.

## `--disable-unstable` leaves `ff_sws_chroma_pos` undefined

9.0.2 configured with `--disable-unstable` fails to link `libswscale.so`:
`graph.c` calls `ff_sws_chroma_pos`, defined in `format.c` only with
`CONFIG_UNSTABLE`. Llmpalooza builds with the unstable code (LGPL).

## MP3 Xing delay at MPEG-2 rates (9.1)

With libmp3lame 3.100, encoding 12,000 samples of 24 kHz mono and decoding
the resulting seekable MP3 returned 12,529 samples. In
`libavcodec/audio_frame_queue.c`, `ff_af_queue_remove` splits the 1,105
initial samples across 576-sample packets. In `libavformat/mp3enc.c`,
`mp3_write_audio_packet` only takes the first nonzero delay and subtracts
529, losing the next packet's 529 samples. Accumulate the leading skips
before subtracting the decoder delay. Llmpalooza supplies the complete
initial skip once for the Xing writer, preserving the trailing discard.
Reproduce with `MediaDecode.SpeechRoundTrip`.
