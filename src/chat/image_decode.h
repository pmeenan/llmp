// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chat image decoding (M3.5 P3a; D-102): a PNG or JPEG payload decoded to
// 8-bit RGB by stb_image (third_party/sources.lock.json `stb`, the decoder
// llama.cpp mtmd's reference build vendors byte for byte), after every bound
// is checked before a pixel is decoded:
//   - the payload's bytes;
//   - the header's dimensions and pixels (the format's own header and
//     stb_image's header parse, which must agree);
//   - a PNG's zlib stream inflated, before the decode, into exactly the
//     bytes its rows hold (each row's filter byte and samples, over the
//     Adam7 passes when interlaced): one that inflates past them or short
//     of them is refused (stb_image itself grows its buffer up to 2 GiB);
//     and its raw bytes at most deflate's 1032:1 over its IDAT bytes;
//   - a PNG's first chunk its IHDR (so Apple's CgBI variant, a CgBI chunk
//     first with raw deflate, is refused; stb_image would accept it);
//   - a JPEG's scans consistent with its frame (ITU T.81): no scan codes
//     nothing; a sequential frame codes each component in one scan with at
//     least a bit for each block's DC and end-of-block codes; a progressive
//     frame codes each coefficient's bits once, from the top, one bit at a
//     time. stb_image zero-fills a missing scan and decodes every block
//     again per scan, so this bounds its work by the frame's content;
//   - the decode's peak memory, which the caller's allowance must hold.
// Nothing past the plan's bounded inflate is allocated before these pass. WebP and every other
// format are refused (no WebP decoder is in the build: the reference decodes
// WebP only through ffmpeg).

#ifndef LLMP_CHAT_IMAGE_DECODE_H_
#define LLMP_CHAT_IMAGE_DECODE_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::chat {

// Interleaved 8-bit RGB, row-major from the top-left pixel.
struct RgbImage {
  std::uint32_t width = 0, height = 0;
  std::vector<std::uint8_t> rgb{};  // width * height * 3
};

// Every bound is required (D-102: a decode is bounded by the caller's real
// resources): a zero one is refused, and a designated initializer that
// omits one does not compile under the build's warnings.
// The decoder and fit a request's pixels come from, by version: part of a
// media prompt's key (runtime::MediaDigest), so state kept across an
// upgrade that decodes or fits differently never aliases. Changed with the
// `stb` entry of third_party/sources.lock.json or the fit's arithmetic
// (chat/image_preprocess.h).
inline constexpr std::string_view kImagePixelsIdentity =
    "stb_image v2.30 013ac3beddff3dbffafd5177e7972067cd2b5083; llmp fit v1";

struct ImageDecodeBounds {
  std::uint64_t max_bytes;   // the encoded payload
  std::uint64_t max_pixels;  // width * height
  // The most bytes the decode may hold at its peak (the plan's peak_bytes):
  // the caller's memory allowance for it.
  std::uint64_t max_decode_bytes;
};

// What a decode is, from its header alone.
struct ImageDecodePlan {
  std::string_view format{};  // "png" or "jpeg"
  std::uint32_t width = 0, height = 0;
  std::uint64_t peak_bytes = 0;  // DecodePeakBytes
};

// Every bound above on the header alone, without decoding: the decode it
// would be, or why it is refused.
std::expected<ImageDecodePlan, std::string> PlanImageDecode(std::span<const std::uint8_t> bytes,
                                                            const ImageDecodeBounds& bounds);

// The plan's checks, then the decode (any alpha dropped, 16-bit samples
// narrowed and grayscale or palette expanded as stb_image does with three
// requested channels). Refused if the decoded size is not the header's.
std::expected<RgbImage, std::string> DecodeImage(std::span<const std::uint8_t> bytes,
                                                 const ImageDecodeBounds& bounds);

}  // namespace llmp::chat

#endif  // LLMP_CHAT_IMAGE_DECODE_H_
