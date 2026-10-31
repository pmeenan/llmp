<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 32: M3.5 Image Size Adjustment, Rectangular 3-Axis RoPE, RGBA PNG Encoding & Pre-Decode Media Header Bounds (`m35-image-size-and-media-intake`)

## Protocol & Provenance
- **Prospective Protocol Hash (SHA-256):** `4012fd45d054ecabfd346ca643922afb1d249286302e3690fc2bf454d63dfab5`
- **Governing Decisions & Plan Requirements:**
  - `docs/plan.md` lines 2263–2286: Ming-Image-0.1-Design image dimension adjustments rather than refusal: non-multiples of granule (16) rounded down to a multiple (at least one granule); sizes past maximum side or pixel-count limits scaled down by a single factor keeping aspect ratio, logged, and only non-positive/malformed dimensions refused.
  - `docs/plan.md` lines 2219–2226 & 2404–2406: Pre-decode bounds checking for media intake; inputs exceeding byte or pixel bounds refused before any decode.
  - `docs/m35-families.md` lines 1025–1047: Ming-Image-0.1-Design 3-axis RoPE (`32/48/48` axes, $\theta = 256.0$), 4-channel RGBA VAE output.

## Design & Implementation

1. **Image Size Adjustment (`AdjustImageSize` & `ParseAndAdjustImageSize`):**
   - Implemented in `src/model/image_pipeline.h` and `src/model/image_pipeline.cc`.
   - `ImageSizeLimits`: configurable `granule = 16`, `max_side = 8192`, `max_pixels = 4194304` ($2048^2$), `default_width = 1024`, `default_height = 1024`.
   - `AdjustedImageSize`: records `requested_width`, `requested_height`, resulting `width`, `height`, boolean `adjusted`, and human-readable `log_message` on adjustment.
   - Refuses `granule == 0` or non-positive requested dimensions (`<= 0`). If both requested dimensions are zero (`0, 0`), defaults to `default_width` and `default_height`.
   - When `max_side` or `max_pixels` are exceeded, scales both sides down by $s = \min(\text{max\_side} / \max(w, h), \sqrt{\text{max\_pixels} / (w \cdot h)})$, preserving aspect ratio ($w' = \lfloor w \cdot s \rfloor$, $h' = \lfloor h \cdot s \rfloor$).
   - Rounds down to multiples of `granule`, clamped to at least one granule:
     $W = \max(\text{granule}, (\lfloor w' \rfloor / \text{granule}) \times \text{granule})$.
   - `ParseAndAdjustImageSize`: parses case-insensitive `"WxH"` strings (refusing negative/zero dimensions, non-digits, extra separators, or overflow) and calls `AdjustImageSize`; empty string falls back to default `(0, 0)`.

2. **Rectangular & Profile-Driven 3-Axis Denoiser RoPE (`ImageDenoiserRotaryRect`):**
   - Generalized complex rotary frequencies over joint sequence $[text\_rows + height \cdot width, \text{head\_dim} / 2, 2]$ for rectangular $height \times width$ latent grids.
   - Profile-driven axes support: uses arbitrary `p.rope_axes` (e.g. Qwen-Image `16/56/56` and Ming-Image `32/48/48`) with `p.rope_theta`.
   - `ImageDenoiserRotary(p, text_rows, grid)` delegates to `ImageDenoiserRotaryRect(p, text_rows, grid, grid)`.

3. **RGB / RGBA PNG Encoder (`EncodePng`):**
   - Native host-side PNG encoder supporting 3-channel RGB (PNG color type 2) and 4-channel RGBA (PNG color type 6 for transparency).
   - Generates 8-byte PNG signature, standard 13-byte `IHDR` chunk, `IDAT` chunk with RFC 1950 zlib wrapper and RFC 1951 uncompressed/stored DEFLATE blocks (up to 65535 bytes per block, filter type 0 None per scanline), Adler-32 checksum, and `IEND` chunk.
   - Validates IEEE 802.3 CRC-32 for all chunks.

4. **Pre-Decode Media Header Bounds Inspection (`InspectImageHeader`):**
   - Pre-decode inspection extracting `format` (`"png"`, `"jpeg"`, or `"webp"`), `width`, `height`, and `channels` without decoding pixel payloads.
   - Checks `max_bytes` before reading; checks `max_pixels` immediately after reading geometry before decode.
   - PNG: validates signature and reads `IHDR` dimensions and color types.
   - JPEG: scans markers (skipping `0xFF` padding, standalone markers, and metadata segments safely) to extract `SOF0`, `SOF1`, or `SOF2` geometry.
   - WebP: validates RIFF `WEBP` container, parsing `VP8 ` (lossy start code `0x9D 0x01 0x2A`), `VP8L` (lossless signature `0x2F`), and `VP8X` (extended canvas dimensions and alpha flag).
   - Refuses corrupt/truncated headers, zero dimensions, or inputs exceeding configured bounds.

## Verification & Test Results

The suite in `tests/unit/image_pipeline_test.cc` validates 25 distinct test cases across 5 test suites:
- `ImageSizeTest`: default dimensions, exact granule multiples, rounding non-multiples down, clamping to at least one granule, aspect-ratio-preserving downscaling on `max_side` and `max_pixels`, bound selection, and invalid parameter refusals.
- `ParseAndAdjustImageSizeTest`: empty string defaults, valid dimensions, case-insensitivity, and refusal of malformed/overflowed inputs.
- `RotaryTest`: bit-for-bit parity of `ImageDenoiserRotaryRect` with `ImageDenoiserRotary` on square grids, and correct frequency table generation on Ming-Image `32/48/48` axes ($\theta = 256.0$).
- `EncodePngTest`: RGB and RGBA encoding, multi-block DEFLATE spans (> 65535 uncompressed bytes), and parameter/size refusals.
- `InspectImageHeaderTest`: header inspection round-trip for PNG, synthetic JPEG SOF markers and fill bytes, WebP lossy VP8, lossless VP8L, extended VP8X, and refusals past `max_bytes` or `max_pixels`.

Test command output:
```
[==========] Running 25 tests from 5 test suites ran. (2 ms total)
[  PASSED  ] 25 tests.
boundary check: 763 files, 0 problem(s)
```
Existing `qwen_image_test` passed without regression.
