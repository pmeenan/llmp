// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chat image decoding (M3.5 P3a, P3a-3c; D-102): a PNG or JPEG payload
// decoded to 8-bit RGB as transformers' load_image reads it with Pillow
// (ImageOps.exif_transpose, then convert("RGB")): a PNG by stb_image
// (third_party/sources.lock.json `stb`; its pixels are Pillow's, a lossless
// format), a JPEG by libjpeg-turbo's libjpeg API (`libjpeg-turbo`, its
// latest release, with Pillow's settings, so its pixels are Pillow 12.3.0's
// byte for byte (image_preprocess_test); stb_image's JPEG IDCT differs by a
// level or two, which the Gemma 4 tower amplifies on large images), optionally at a
// reduced DCT scale (ImageDecodeOptions), then turned upright by its EXIF
// orientation (ImageOrientation). Every bound is checked before a pixel is
// decoded:
//   - the payload's bytes;
//   - the header's dimensions and pixels (the format's own header and
//     stb_image's or libjpeg's header parse, which must agree);
//   - a PNG's zlib stream inflated, before the decode, into exactly the
//     bytes its rows hold (each row's filter byte and samples, over the
//     Adam7 passes when interlaced): one that inflates past them or short
//     of them is refused (stb_image itself grows its buffer up to 2 GiB);
//     and its raw bytes at most deflate's 1032:1 over its IDAT bytes;
//   - a PNG's first chunk its IHDR (so Apple's CgBI variant, a CgBI chunk
//     first with raw deflate, is refused; stb_image would accept it);
//   - a JPEG's frame and first scan read as libjpeg reads its header
//     (bytes between segments discarded, as libjpeg and Pillow discard
//     them): one frame, before the first scan, coded baseline, sequential
//     or progressive Huffman with 8-bit samples (arithmetic, lossless and
//     hierarchical frames and other precisions are refused), and its
//     headers well-formed; libjpeg's own header parse must agree with it
//     (size, precision, coding and components);
//   - the decode's peak memory (PeakBytes: libjpeg's whole-image
//     coefficient buffer, exactly as it allocates it, whenever its first
//     scan does not code every component or the frame is progressive),
//     which the caller's allowance must hold; libjpeg's own share of it
//     (the peak less the output, CMYK and upright buffers, which are ours)
//     is its max_memory_to_use, a long never narrowed to an int.
// The scans after the first are libjpeg's to read: what it recovers from
// with a warning (missing or garbled entropy data, an APP segment inside a
// scan, a progressive scan repeated, extraneous bytes before a marker) is
// not a refusal, since Pillow decodes those images too, to the same pixels;
// what it cannot decode (an unknown marker inside a scan, a Huffman table
// with more codes than its lengths hold, a second scan of a sequential
// frame that buffers none) is its error, which Pillow refuses as well. A
// stream that ends before its EOI marker is refused as truncated, as
// Pillow refuses it. A decode's CPU is linear in the stream's scans times
// the frame's blocks (each scan visits its blocks once); it has no time or
// scan cap (D-102): the decode polls the caller's cancellation
// (ImageDecodeOptions::cancelled) between rows of blocks in every scan, and
// every output row. Nothing past the plan's bounded inflate is allocated
// before these pass. WebP and every other format are refused (no WebP
// decoder is in the build: the reference decodes WebP only through
// ffmpeg). The plan's pixel and memory bounds are the decode's only caps.

#ifndef LLMP_CHAT_IMAGE_DECODE_H_
#define LLMP_CHAT_IMAGE_DECODE_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::chat {

// Interleaved 8-bit RGB, row-major from the top-left pixel.
struct RgbImage {
  std::uint32_t width = 0, height = 0;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::uint8_t> rgb = {};  // width * height * 3
};

// The decoder and fit a request's pixels come from, by version: part of a
// media prompt's key (runtime::MediaDigest), so state kept across an
// upgrade that decodes or fits differently never aliases. Changed with the
// `stb` or `libjpeg-turbo` entry of third_party/sources.lock.json, the
// orientation's reading or the fit's arithmetic (chat/image_preprocess.h).
inline constexpr std::string_view kImagePixelsIdentity =
    "png: stb_image v2.31 1da9ade1e66195252114f5da497f244704a6c58d; jpeg: libjpeg-turbo 3.2.2 "
    "islow fancy; exif orientation (Pillow 12.3.0 exif_transpose); llmp fit v2";

// Every bound is required (D-102: a decode is bounded by the caller's real
// resources): a zero one is refused, and a designated initializer that
// omits one does not compile under the build's warnings.
struct ImageDecodeBounds {
  std::uint64_t max_bytes;   // the encoded payload
  std::uint64_t max_pixels;  // width * height
  // The most bytes the decode may hold at its peak (the plan's peak_bytes):
  // the caller's memory allowance for it.
  std::uint64_t max_decode_bytes;
};

// A reduced-scale JPEG decode (P3a-3c): libjpeg-turbo's DCT scaling at the
// scale Pillow's draft takes for this least size (the size the image is
// resized to next, upright; chat::PlanFit): the largest of 1/8, 1/4 and
// 1/2 at most each stored side over the least one (floored), else full
// scale. So a reduced decode then resized is Pillow's draft then resize.
// Lossy against a full decode and resize (the reference's), so it is a
// per-model option, off by default (the quality gate: docs/experiments/
// m35-p3a-vision/README.md, P3a-3c). Zero: full scale. PNGs ignore it.
struct ImageDecodeOptions {
  std::uint32_t least_width = 0, least_height = 0;
  // Polled between a JPEG's rows of blocks, in every scan and output pass
  // (libjpeg's progress monitor): true stops the decode, which is refused
  // as cancelled. Null: never.
  const std::function<bool()>* cancelled = nullptr;
  // When true, composite PNG alpha over white (255, 255, 255) instead of
  // dropping the alpha channel (matches mistral-common `image.py`).
  bool white_alpha_bg = false;
};

// An image's EXIF orientation (1 to 8, TIFF tag 0x0112), as Pillow 12.3.0's
// getexif reads it for ImageOps.exif_transpose: a JPEG's APP1 Exif
// segments before its first scan (joined, the first one's TIFF header
// heading them), else the tiff:Orientation of its last XMP segment; a PNG's
// last eXIf chunk. The TIFF directory is untrusted input (D-109): every
// offset and count is checked against the bytes, and a malformed one reads
// as no orientation (1), where Pillow may raise instead. Not read: a PNG's
// XMP or text-chunk EXIF (Pillow reads both; rare in practice).
struct ImageShape {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view format = {};         // "png", "jpeg", "webp", ...
  std::uint32_t width = 0, height = 0;  // as shown: its orientation applied
  std::uint32_t orientation = 1;        // 5 to 8 swap the stored sides
};
// base::InspectImageHeader with the orientation: the size the image is
// shown at, which its fit and rows are computed from.
std::expected<ImageShape, std::string> InspectImage(std::span<const std::uint8_t> bytes,
                                                    std::uint64_t max_bytes,
                                                    std::uint64_t max_pixels);

// What a decode is, from its header alone.
struct ImageDecodePlan {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view format = {};         // "png" or "jpeg"
  std::uint32_t width = 0, height = 0;  // the source's, as shown (upright)
  std::uint64_t peak_bytes = 0;         // PeakBytes, the transposition's copy included
  std::uint32_t orientation = 1;        // ImageShape's
  // The decoded image's size, upright: the source's, or a JPEG's at its
  // reduced scale (1 / scale_denominator, each stored side rounded up).
  std::uint32_t decoded_width = 0, decoded_height = 0;
  std::uint32_t scale_denominator = 1;
};

// Every bound above on the header alone, without decoding: the decode it
// would be, or why it is refused.
std::expected<ImageDecodePlan, std::string> PlanImageDecode(std::span<const std::uint8_t> bytes,
                                                            const ImageDecodeBounds& bounds,
                                                            const ImageDecodeOptions& options = {});

// The plan's checks, then the decode at the plan's size (any alpha
// dropped, grayscale or palette expanded and CMYK converted, as Pillow's
// convert("RGB") does; a 16-bit PNG's samples narrowed to their high byte,
// stb_image's narrowing, which Pillow's agrees with except for 16-bit
// grayscale, whose I;16 mode it clips instead), turned upright by its
// orientation. Refused if the decoded size is not the plan's, a JPEG's
// stream ends early, or the caller cancels it.
std::expected<RgbImage, std::string> DecodeImage(std::span<const std::uint8_t> bytes,
                                                 const ImageDecodeBounds& bounds,
                                                 const ImageDecodeOptions& options = {});

}  // namespace llmp::chat

#endif  // LLMP_CHAT_IMAGE_DECODE_H_
