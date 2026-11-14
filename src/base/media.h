// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared untrusted-input media and Base64 codecs (Design 2: one parser per
// untrusted format):
// - Base64 decoded-byte bound, decode (with pre-allocation max_bytes check),
//   and encode.
// - Pre-decode header inspection for PNG/JPEG/WebP/GIF/BMP/TIFF/HEIF/AVIF
//   images (with their display orientation), RIFF/WAVE audio, and
//   ISO-BMFF/MP4 video.
// - PNG 8-bit RGB/RGBA encoding and RGB8 decoding (stored deflate blocks).
// - WAV PCM16/24/32 and IEEE Float32 mono decoding and 16-bit PCM WAV encoding.

#ifndef LLMP_BASE_MEDIA_H_
#define LLMP_BASE_MEDIA_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace llmp::base {

// ---------------------------------------------------------------------- base64

// Upper bound on the decoded byte length of `input` before allocating output
// storage. Ignores ASCII whitespace and accounts for trailing '=' padding.
std::uint64_t Base64DecodedByteBound(std::string_view input) noexcept;

// Decodes standard ('+', '/') or URL-safe ('-', '_') Base64, ignoring ASCII
// whitespace. If `max_bytes > 0`, refuses inputs whose decoded byte length
// exceeds `max_bytes` before allocating the output buffer.
std::expected<std::vector<std::uint8_t>, std::string> Base64Decode(std::string_view input,
                                                                   std::uint64_t max_bytes = 0);

// Encodes `data` into standard RFC 4648 Base64 with '=' padding.
std::string Base64Encode(std::span<const std::uint8_t> data);

// ----------------------------------------------------------------------- image

struct ImageHeaderInfo {
  std::string_view format;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t channels = 0;
  std::uint64_t pixels() const noexcept { return std::uint64_t{width} * height; }
};
using PngHeaderInfo = ImageHeaderInfo;

// Inspects image header metadata without decoding pixel payloads, supporting
// PNG (IHDR), JPEG (SOF markers), WebP (RIFF with VP8 /VP8L/VP8X chunks),
// GIF (the logical screen, grown to the first image's extent as Pillow
// grows it), BMP (BITMAPCOREHEADER and BITMAPINFOHEADER to V5, top-down too),
// classic TIFF (IFD0's ImageWidth/ImageLength; BigTIFF refused) and
// ISO-BMFF HEIF/AVIF (the primary item's 'ispe': an 'hvc1' or 'av01' item,
// or a 'grid' of one of them; HEIF's size is after its 'clap' crop, see
// HeifCrop). `format` is "png", "jpeg", "webp", "gif", "bmp", "tiff",
// "heif" (HEVC-coded) or "avif" (AV1-coded); the size is the stored one,
// before any orientation. Refuses inputs exceeding `max_bytes`
// or `max_pixels`, zero dimensions, or truncated/corrupt headers.
std::expected<ImageHeaderInfo, std::string> InspectImageHeader(std::span<const std::uint8_t> bytes,
                                                               std::uint64_t max_bytes = 0,
                                                               std::uint64_t max_pixels = 0);

// The EXIF orientation (1..8) that Pillow 12.3.0's ImageOps.exif_transpose
// applies to an image whose header InspectImageHeader read as `format`:
// - "webp": the VP8X file's EXIF chunk (when VP8X flags it, as libwebp's
//   demuxer requires), else its XMP chunk's tiff:Orientation;
// - "tiff": IFD0's Orientation (274), else its XMP tag's (700);
// - "heif" and "avif": the primary item's 'irot'/'imir' properties as the
//   equivalent orientation (pillow-heif and Pillow's AVIF plugin apply them
//   and drop EXIF's): HEIF's in their 'ipma' order, AVIF's rotation first
//   (libavif's model);
// - "gif", "bmp" and anything else (JPEG and PNG included: chat's
//   InspectImage reads theirs), 1.
// A malformed source reads as 1; nothing outside `bytes` is read.
std::uint32_t ImageOrientation(std::span<const std::uint8_t> bytes, std::string_view format);

// A rectangle within an image's stored pixels.
struct ImageCrop {
  std::uint32_t left = 0;
  std::uint32_t top = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  // The coded 'ispe' image the rectangle lies in.
  std::uint32_t coded_width = 0;
  std::uint32_t coded_height = 0;
};

// A HEIF primary item's clean aperture ('clap') as the crop libheif 1.23
// applies before rotating or mirroring: a rectangle within the coded
// 'ispe' image (whose cropped size InspectImageHeader reports). Nullopt
// when there is none, for AVIF (Pillow's AVIF plugin does not crop), and
// for input InspectImageHeader refuses.
std::optional<ImageCrop> HeifCrop(std::span<const std::uint8_t> bytes);

// An EXIF block's Orientation (IFD0 tag 0x0112) as Pillow 12.3.0's
// Image.Exif.load reads it: leading "Exif\0\0" headers dropped, a classic
// TIFF header, IFD0's entries in order. Nullopt when it has none (then
// Pillow reads XMP's). The same rules as chat's TiffOrientation.
std::optional<std::uint32_t> ExifOrientation(std::span<const std::uint8_t> exif);

// XMP's orientation as Pillow's getexif falls back to it: the first
// `tiff:Orientation="d` or `tiff:Orientation>d` (one digit).
std::optional<std::uint32_t> XmpOrientation(std::span<const std::uint8_t> xmp);

// Encodes interleaved 8-bit RGB (`channels == 3`) or RGBA (`channels == 4`)
// pixels into a valid PNG byte stream using RFC 1950/1951 stored deflate
// blocks, Adler-32, and CRC-32.
std::expected<std::vector<std::uint8_t>, std::string> EncodePng(
    std::span<const std::uint8_t> pixels, std::uint32_t channels, std::uint32_t height,
    std::uint32_t width);

struct DecodedPngImage {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t channels = 0;
  std::vector<std::uint8_t> pixels;
};

// Decodes an 8-bit PNG image into interleaved RGB8 (`channels == 3`,
// `pixels.size() == width * height * 3`), enforcing `max_bytes` and
// `max_pixels` before allocating pixel buffers.
std::expected<DecodedPngImage, std::string> DecodePngRgb8(std::span<const std::uint8_t> bytes,
                                                          std::uint64_t max_bytes = 0,
                                                          std::uint64_t max_pixels = 0);

// Estimates peak memory bytes required during PNG decompression/unfiltering +
// float RGB expansion, returning std::nullopt on integer overflow.
std::optional<std::uint64_t> EstimatePngDecodePeakBytes(const PngHeaderInfo& info) noexcept;

template <typename HeaderT>
  requires(!std::is_same_v<std::remove_cvref_t<HeaderT>, PngHeaderInfo>)
inline std::optional<std::uint64_t> EstimatePngDecodePeakBytes(const HeaderT& info) noexcept {
  return EstimatePngDecodePeakBytes(PngHeaderInfo{
      .format = info.format,
      .width = info.width,
      .height = info.height,
      .channels = info.channels,
  });
}

// ----------------------------------------------------------------------- audio

struct WavHeaderInfo {
  std::string_view format = "wav";
  std::uint32_t sample_rate = 0;
  std::uint32_t channels = 0;
  std::uint32_t bits_per_sample = 0;
  std::uint16_t audio_format = 0;  // 1 = PCM, 3 = IEEE Float
  std::uint64_t num_frames = 0;
  std::size_t data_offset = 0;
  std::size_t data_bytes = 0;

  double duration_seconds() const noexcept {
    if (sample_rate == 0) return 0.0;
    return static_cast<double>(num_frames) / static_cast<double>(sample_rate);
  }
};

// Inspects RIFF/WAVE audio headers without decoding sample payloads, enforcing
// `max_bytes` and `max_duration_seconds` bounds before any sample allocation.
std::expected<WavHeaderInfo, std::string> InspectWavHeader(std::span<const std::uint8_t> bytes,
                                                           std::uint64_t max_bytes = 0,
                                                           double max_duration_seconds = 0.0);

inline std::expected<WavHeaderInfo, std::string> ParseWavSummary(
    std::span<const std::uint8_t> bytes, std::uint64_t max_bytes = 0,
    double max_duration_seconds = 0.0) {
  return InspectWavHeader(bytes, max_bytes, max_duration_seconds);
}

// Inspects WAV, FLAC, OGG, or MP3 audio headers without arbitrary minimum-size
// rejection (< 64 bytes), enforcing `max_bytes` and `max_duration_seconds`.
std::expected<WavHeaderInfo, std::string> InspectAudioHeader(std::span<const std::uint8_t> bytes,
                                                             std::uint64_t max_bytes = 0,
                                                             double max_duration_seconds = 0.0);

// Validates the WAV header against `max_bytes` and `max_duration_seconds` and
// decodes PCM16/24/32 or IEEE Float32 frames into mono float samples in
// [-1.0, 1.0]. Optionally writes the parsed header into `*out_header`.
std::expected<std::vector<float>, std::string> DecodeWavMonoF32(
    std::span<const std::uint8_t> bytes, std::uint64_t max_bytes = 0,
    double max_duration_seconds = 0.0, WavHeaderInfo* out_header = nullptr);

// Encodes normalized float samples in [-1.0, 1.0] into a 16-bit PCM RIFF/WAVE
// byte stream.
std::expected<std::vector<std::uint8_t>, std::string> EncodeWavPcm16(
    std::span<const float> samples, std::uint32_t sample_rate = 24000, std::uint32_t channels = 1);

// ----------------------------------------------------------------------- video

struct Mp4HeaderInfo {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  double duration_seconds = 0.0;
};

// Inspects ISO-BMFF / MP4 `moov`/`mvhd`/`tkhd` boxes without decoding media
// frames, enforcing `max_bytes` if positive.
std::expected<Mp4HeaderInfo, std::string> InspectMp4Header(std::span<const std::uint8_t> bytes,
                                                           std::uint64_t max_bytes = 0);

inline std::expected<Mp4HeaderInfo, std::string> ParseMp4Summary(
    std::span<const std::uint8_t> bytes, std::uint64_t max_bytes = 0) {
  return InspectMp4Header(bytes, max_bytes);
}

}  // namespace llmp::base

#endif  // LLMP_BASE_MEDIA_H_
