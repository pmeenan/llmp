// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/mp4_encode.h"

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#include <jpeglib.h>
#pragma clang diagnostic pop

namespace llmp::chat {
namespace {

struct JpegErrorMgr {
  jpeg_error_mgr pub{};
  std::jmp_buf setjmp_buf{};
  std::array<char, JMSG_LENGTH_MAX> message{};
};

void JpegErrorExit(j_common_ptr cinfo) {
  auto* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, err->message.data());
  // NOLINTNEXTLINE(modernize-avoid-setjmp-longjmp) -- libjpeg-turbo C error_exit callback
  std::longjmp(err->setjmp_buf, 1);
}

struct JpegMemOut {
  unsigned char* data = nullptr;
  unsigned long size = 0;
};

std::expected<std::vector<std::uint8_t>, std::string> EncodeJpegFrame(const std::uint8_t* rgb,
                                                                      std::uint32_t width,
                                                                      std::uint32_t height,
                                                                      int quality) {
  jpeg_compress_struct cinfo{};
  JpegErrorMgr jerr{};
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = JpegErrorExit;
  JpegMemOut out{};
  JpegMemOut* const volatile out_ptr = &out;

  // libjpeg-turbo C error handling (-fno-exceptions)
  if (setjmp(jerr.setjmp_buf) != 0) {  // NOLINT(modernize-avoid-setjmp-longjmp)
    jpeg_destroy_compress(&cinfo);
    std::free(out_ptr->data);
    return std::unexpected(std::string("libjpeg encode failed: ") + jerr.message.data());
  }

  jpeg_create_compress(&cinfo);
  jpeg_mem_dest(&cinfo, &out.data, &out.size);
  cinfo.image_width = width;
  cinfo.image_height = height;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  jpeg_set_quality(&cinfo, std::clamp(quality, 1, 100), TRUE);
  // 4:4:4 chroma subsampling preserves sharp RGB detail for video frames.
  cinfo.comp_info[0].h_samp_factor = 1;
  cinfo.comp_info[0].v_samp_factor = 1;
  cinfo.comp_info[1].h_samp_factor = 1;
  cinfo.comp_info[1].v_samp_factor = 1;
  cinfo.comp_info[2].h_samp_factor = 1;
  cinfo.comp_info[2].v_samp_factor = 1;

  jpeg_start_compress(&cinfo, TRUE);
  const std::size_t row_stride = static_cast<std::size_t>(width) * 3;
  while (cinfo.next_scanline < cinfo.image_height) {
    auto* row =
        const_cast<JSAMPROW>(rgb + (static_cast<std::size_t>(cinfo.next_scanline) * row_stride));
    jpeg_write_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);

  std::vector<std::uint8_t> result(out.size);
  if (out.size > 0 && out.data != nullptr) {
    std::memcpy(result.data(), out.data, out.size);
  }
  std::free(out.data);
  return result;
}

class BoxWriter {
 public:
  void U8(std::uint8_t v) { buf_.push_back(static_cast<std::byte>(v)); }
  void U16(std::uint16_t v) {
    U8(static_cast<std::uint8_t>(v >> 8U));
    U8(static_cast<std::uint8_t>(v & 0xFFU));
  }
  void U32(std::uint32_t v) {
    U8(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
    U8(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
    U8(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    U8(static_cast<std::uint8_t>(v & 0xFFU));
  }
  void U64(std::uint64_t v) {
    U32(static_cast<std::uint32_t>(v >> 32U));
    U32(static_cast<std::uint32_t>(v & 0xFFFFFFFFU));
  }
  void FourCc(std::string_view cc) {
    for (std::size_t i = 0; i < 4; ++i) U8(static_cast<std::uint8_t>(cc[i]));
  }
  void Zeros(std::size_t n) { buf_.resize(buf_.size() + n, std::byte{0}); }
  void Bytes(std::span<const std::uint8_t> data) {
    const std::size_t at = buf_.size();
    buf_.resize(at + data.size());
    if (!data.empty()) std::memcpy(buf_.data() + at, data.data(), data.size());
  }
  void Bytes(std::span<const std::byte> data) { buf_.insert(buf_.end(), data.begin(), data.end()); }
  void PatchU32(std::size_t pos, std::uint32_t v) {
    buf_[pos + 0] = static_cast<std::byte>((v >> 24U) & 0xFFU);
    buf_[pos + 1] = static_cast<std::byte>((v >> 16U) & 0xFFU);
    buf_[pos + 2] = static_cast<std::byte>((v >> 8U) & 0xFFU);
    buf_[pos + 3] = static_cast<std::byte>(v & 0xFFU);
  }
  std::size_t BeginBox(std::string_view type) {
    const std::size_t start = buf_.size();
    U32(0);
    FourCc(type);
    return start;
  }
  void EndBox(std::size_t start) {
    const auto len = static_cast<std::uint32_t>(buf_.size() - start);
    PatchU32(start, len);
  }
  void WriteUnityMatrix() {
    U32(0x00010000U);
    U32(0);
    U32(0);
    U32(0);
    U32(0x00010000U);
    U32(0);
    U32(0);
    U32(0);
    U32(0x40000000U);
  }
  std::size_t size() const { return buf_.size(); }
  std::vector<std::byte> Take() { return std::move(buf_); }

 private:
  std::vector<std::byte> buf_;
};

}  // namespace

std::expected<std::vector<std::byte>, std::string> EncodeMp4Rgb8WithPcm16(
    std::span<const std::uint8_t> rgb8_frames, std::uint32_t width, std::uint32_t height,
    std::uint32_t num_frames, std::uint32_t fps, std::optional<Mp4AudioPcm16> audio,
    int jpeg_quality) {
  if (width == 0 || height == 0 || num_frames == 0 || fps == 0) {
    return std::unexpected("mp4 encode requires positive width, height, num_frames, and fps");
  }
  if (width > std::numeric_limits<std::uint16_t>::max() ||
      height > std::numeric_limits<std::uint16_t>::max()) {
    return std::unexpected("mp4 encode width and height must fit in 16-bit ISO-BMFF fields");
  }
  if (fps > std::numeric_limits<std::uint32_t>::max() / 1000U ||
      num_frames > std::numeric_limits<std::uint32_t>::max() / 1000U) {
    return std::unexpected("mp4 encode fps or num_frames exceeds 32-bit timescale/duration limit");
  }
  const bool has_audio = audio.has_value() && !audio->samples.empty();
  std::uint32_t audio_sample_frames = 0;
  std::uint64_t audio_bytes = 0;
  if (has_audio) {
    if (audio->channels == 0 || audio->channels > 8) {
      return std::unexpected("mp4 audio channels must be in [1, 8]");
    }
    if (audio->sample_rate == 0 || audio->sample_rate > std::numeric_limits<std::uint16_t>::max()) {
      return std::unexpected(
          "mp4 audio sample_rate must be positive and fit in 16.16 fixed-point field");
    }
    if ((audio->samples.size() % audio->channels) != 0) {
      return std::unexpected("mp4 audio sample count must be a multiple of channels");
    }
    const std::uint64_t frames64 = audio->samples.size() / audio->channels;
    if (frames64 > std::numeric_limits<std::uint32_t>::max()) {
      return std::unexpected("mp4 audio sample count exceeds 32-bit ISO-BMFF limit");
    }
    audio_sample_frames = static_cast<std::uint32_t>(frames64);
    audio_bytes = static_cast<std::uint64_t>(audio->samples.size()) * sizeof(std::int16_t);
  }
  std::uint64_t pixels = 0;
  std::uint64_t frame_bytes = 0;
  std::uint64_t total_rgb_bytes = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(height),
                             &pixels) ||
      __builtin_mul_overflow(pixels, std::uint64_t{3}, &frame_bytes) ||
      __builtin_mul_overflow(frame_bytes, static_cast<std::uint64_t>(num_frames),
                             &total_rgb_bytes) ||
      total_rgb_bytes != rgb8_frames.size()) {
    return std::unexpected(
        "mp4 encode rgb8 buffer size does not match width * height * 3 * num_frames");
  }

  std::vector<std::vector<std::uint8_t>> jpegs;
  jpegs.reserve(num_frames);
  std::uint64_t video_mdat_payload = 0;
  for (std::uint32_t f = 0; f < num_frames; ++f) {
    auto encoded = EncodeJpegFrame(rgb8_frames.data() + (static_cast<std::size_t>(f) * frame_bytes),
                                   width, height, jpeg_quality);
    if (!encoded) return std::unexpected(encoded.error());
    if (__builtin_add_overflow(video_mdat_payload, static_cast<std::uint64_t>(encoded->size()),
                               &video_mdat_payload)) {
      return std::unexpected("mp4 encode payload exceeds 64-bit size limit");
    }
    jpegs.push_back(std::move(*encoded));
  }
  std::uint64_t total_mdat_payload = video_mdat_payload;
  if (has_audio && __builtin_add_overflow(total_mdat_payload, audio_bytes, &total_mdat_payload)) {
    return std::unexpected("mp4 encode payload exceeds 64-bit size limit");
  }

  const std::uint32_t timescale = fps * 1000U;
  const std::uint32_t video_duration = num_frames * 1000U;
  std::uint32_t audio_movie_duration = 0;
  if (has_audio) {
    const std::uint64_t scaled =
        (static_cast<std::uint64_t>(audio_sample_frames) * timescale + (audio->sample_rate / 2U)) /
        audio->sample_rate;
    audio_movie_duration = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(scaled, std::numeric_limits<std::uint32_t>::max()));
  }
  const std::uint32_t movie_duration = std::max(video_duration, audio_movie_duration);
  std::uint64_t bits = 0;
  std::uint64_t bits_per_sec_num = 0;
  std::uint32_t avg_bitrate = std::numeric_limits<std::uint32_t>::max();
  if (!__builtin_mul_overflow(video_mdat_payload, std::uint64_t{8}, &bits) &&
      !__builtin_mul_overflow(bits, static_cast<std::uint64_t>(fps), &bits_per_sec_num)) {
    avg_bitrate = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        bits_per_sec_num / num_frames, std::numeric_limits<std::uint32_t>::max()));
  }

  BoxWriter w;
  // 1. ftyp
  {
    const auto b = w.BeginBox("ftyp");
    w.FourCc("isom");
    w.U32(0x00000200U);
    w.FourCc("isom");
    w.FourCc("iso2");
    w.FourCc("mp41");
    w.EndBox(b);
  }

  // 2. moov (fast-start before mdat; stco patched once moov size is known)
  std::size_t stco_entries_pos = 0;
  std::size_t audio_stco_pos = 0;
  {
    const auto moov = w.BeginBox("moov");
    // mvhd
    {
      const auto mvhd = w.BeginBox("mvhd");
      w.U32(0);  // version 0, flags 0
      w.U32(0);  // creation_time
      w.U32(0);  // modification_time
      w.U32(timescale);
      w.U32(movie_duration);
      w.U32(0x00010000U);  // rate 1.0
      w.U16(0x0100U);      // volume 1.0
      w.Zeros(10);         // reserved
      w.WriteUnityMatrix();
      w.Zeros(24);                 // pre_defined
      w.U32(has_audio ? 3U : 2U);  // next_track_ID
      w.EndBox(mvhd);
    }
    // video trak
    {
      const auto trak = w.BeginBox("trak");
      // tkhd
      {
        const auto tkhd = w.BeginBox("tkhd");
        w.U32(0x00000003U);  // version 0, flags = enabled | in_movie
        w.U32(0);            // creation_time
        w.U32(0);            // modification_time
        w.U32(1);            // track_ID
        w.U32(0);            // reserved
        w.U32(video_duration);
        w.Zeros(8);  // reserved
        w.U16(0);    // layer
        w.U16(0);    // alternate_group
        w.U16(0);    // volume (0 for video)
        w.U16(0);    // reserved
        w.WriteUnityMatrix();
        w.U32(width << 16U);
        w.U32(height << 16U);
        w.EndBox(tkhd);
      }
      // mdia
      {
        const auto mdia = w.BeginBox("mdia");
        // mdhd
        {
          const auto mdhd = w.BeginBox("mdhd");
          w.U32(0);  // version 0, flags 0
          w.U32(0);  // creation_time
          w.U32(0);  // modification_time
          w.U32(timescale);
          w.U32(video_duration);
          w.U16(0x55C4U);  // "und"
          w.U16(0);
          w.EndBox(mdhd);
        }
        // hdlr
        {
          const auto hdlr = w.BeginBox("hdlr");
          w.U32(0);  // version 0, flags 0
          w.U32(0);  // pre_defined
          w.FourCc("vide");
          w.Zeros(12);  // reserved
          static constexpr std::string_view kName = "VideoHandler";
          for (char c : kName) w.U8(static_cast<std::uint8_t>(c));
          w.U8(0);
          w.EndBox(hdlr);
        }
        // minf
        {
          const auto minf = w.BeginBox("minf");
          // vmhd
          {
            const auto vmhd = w.BeginBox("vmhd");
            w.U32(0x00000001U);  // version 0, flags 1
            w.U16(0);            // graphicsmode
            w.Zeros(6);          // opcolor
            w.EndBox(vmhd);
          }
          // dinf -> dref -> url
          {
            const auto dinf = w.BeginBox("dinf");
            const auto dref = w.BeginBox("dref");
            w.U32(0);  // version 0, flags 0
            w.U32(1);  // entry_count
            const auto url = w.BeginBox("url ");
            w.U32(0x00000001U);  // self-contained
            w.EndBox(url);
            w.EndBox(dref);
            w.EndBox(dinf);
          }
          // stbl
          {
            const auto stbl = w.BeginBox("stbl");
            // stsd -> mp4v -> esds (objectTypeIndication = 0x6C = JPEG)
            {
              const auto stsd = w.BeginBox("stsd");
              w.U32(0);  // version 0, flags 0
              w.U32(1);  // entry_count
              const auto mp4v = w.BeginBox("mp4v");
              w.Zeros(6);   // reserved
              w.U16(1);     // data_reference_index
              w.Zeros(16);  // pre_defined + reserved
              w.U16(static_cast<std::uint16_t>(width));
              w.U16(static_cast<std::uint16_t>(height));
              w.U32(0x00480000U);  // 72 dpi horiz
              w.U32(0x00480000U);  // 72 dpi vert
              w.U32(0);            // reserved
              w.U16(1);            // frame_count
              w.Zeros(32);         // compressorname
              w.U16(0x0018U);      // depth 24-bit
              w.U16(0xFFFFU);      // pre_defined = -1
              // esds
              {
                const auto esds = w.BeginBox("esds");
                w.U32(0);  // version 0, flags 0
                // ES_Descriptor: tag 0x03, len 21
                w.U8(0x03U);
                w.U8(21U);
                w.U16(1U);    // ES_ID
                w.U8(0x00U);  // flags
                // DecoderConfigDescriptor: tag 0x04, len 13
                w.U8(0x04U);
                w.U8(13U);
                w.U8(0x6CU);  // objectTypeIndication: JPEG (ISO 10918-1)
                w.U8(0x11U);  // streamType: visual (4 << 2 | 1)
                w.U8(0);
                w.U8(0);
                w.U8(0);  // bufferSizeDB
                w.U32(avg_bitrate);
                w.U32(avg_bitrate);
                // SLConfigDescriptor: tag 0x06, len 1, predefined 2
                w.U8(0x06U);
                w.U8(1U);
                w.U8(0x02U);
                w.EndBox(esds);
              }
              w.EndBox(mp4v);
              w.EndBox(stsd);
            }
            // stts
            {
              const auto stts = w.BeginBox("stts");
              w.U32(0);
              w.U32(1);
              w.U32(num_frames);
              w.U32(1000U);
              w.EndBox(stts);
            }
            // stsc
            {
              const auto stsc = w.BeginBox("stsc");
              w.U32(0);
              w.U32(1);
              w.U32(1);  // first_chunk
              w.U32(1);  // samples_per_chunk
              w.U32(1);  // sample_description_index
              w.EndBox(stsc);
            }
            // stsz
            {
              const auto stsz = w.BeginBox("stsz");
              w.U32(0);
              w.U32(0);  // variable sample size
              w.U32(num_frames);
              for (const auto& j : jpegs) w.U32(static_cast<std::uint32_t>(j.size()));
              w.EndBox(stsz);
            }
            // stco (placeholder offsets, patched right after moov closes)
            {
              const auto stco = w.BeginBox("stco");
              w.U32(0);
              w.U32(num_frames);
              stco_entries_pos = w.size();
              for (std::uint32_t f = 0; f < num_frames; ++f) w.U32(0);
              w.EndBox(stco);
            }
            w.EndBox(stbl);
          }
          w.EndBox(minf);
        }
        w.EndBox(mdia);
      }
      w.EndBox(trak);
    }
    // optional audio trak (16-bit signed little-endian PCM, FourCC 'sowt')
    if (has_audio) {
      const auto trak = w.BeginBox("trak");
      // tkhd
      {
        const auto tkhd = w.BeginBox("tkhd");
        w.U32(0x00000003U);  // version 0, flags = enabled | in_movie
        w.U32(0);            // creation_time
        w.U32(0);            // modification_time
        w.U32(2);            // track_ID
        w.U32(0);            // reserved
        w.U32(audio_movie_duration);
        w.Zeros(8);      // reserved
        w.U16(0);        // layer
        w.U16(0);        // alternate_group
        w.U16(0x0100U);  // volume 1.0 for audio
        w.U16(0);        // reserved
        w.WriteUnityMatrix();
        w.U32(0);  // width
        w.U32(0);  // height
        w.EndBox(tkhd);
      }
      // mdia
      {
        const auto mdia = w.BeginBox("mdia");
        // mdhd
        {
          const auto mdhd = w.BeginBox("mdhd");
          w.U32(0);  // version 0, flags 0
          w.U32(0);  // creation_time
          w.U32(0);  // modification_time
          w.U32(audio->sample_rate);
          w.U32(audio_sample_frames);
          w.U16(0x55C4U);  // "und"
          w.U16(0);
          w.EndBox(mdhd);
        }
        // hdlr
        {
          const auto hdlr = w.BeginBox("hdlr");
          w.U32(0);  // version 0, flags 0
          w.U32(0);  // pre_defined
          w.FourCc("soun");
          w.Zeros(12);  // reserved
          static constexpr std::string_view kSoundName = "SoundHandler";
          for (char c : kSoundName) w.U8(static_cast<std::uint8_t>(c));
          w.U8(0);
          w.EndBox(hdlr);
        }
        // minf
        {
          const auto minf = w.BeginBox("minf");
          // smhd
          {
            const auto smhd = w.BeginBox("smhd");
            w.U32(0);  // version 0, flags 0
            w.U16(0);  // balance
            w.U16(0);  // reserved
            w.EndBox(smhd);
          }
          // dinf -> dref -> url
          {
            const auto dinf = w.BeginBox("dinf");
            const auto dref = w.BeginBox("dref");
            w.U32(0);  // version 0, flags 0
            w.U32(1);  // entry_count
            const auto url = w.BeginBox("url ");
            w.U32(0x00000001U);  // self-contained
            w.EndBox(url);
            w.EndBox(dref);
            w.EndBox(dinf);
          }
          // stbl
          {
            const auto stbl = w.BeginBox("stbl");
            // stsd -> sowt (16-bit signed little-endian PCM)
            {
              const auto stsd = w.BeginBox("stsd");
              w.U32(0);  // version 0, flags 0
              w.U32(1);  // entry_count
              const auto sowt = w.BeginBox("sowt");
              w.Zeros(6);  // reserved
              w.U16(1);    // data_reference_index
              w.Zeros(8);  // reserved (version=0, revision=0, vendor=0)
              w.U16(audio->channels);
              w.U16(16U);  // sample_size (bits)
              w.U16(0);    // pre_defined
              w.U16(0);    // reserved
              w.U32(audio->sample_rate << 16U);
              w.EndBox(sowt);
              w.EndBox(stsd);
            }
            // stts
            {
              const auto stts = w.BeginBox("stts");
              w.U32(0);
              w.U32(1);
              w.U32(audio_sample_frames);
              w.U32(1U);
              w.EndBox(stts);
            }
            // stsc
            {
              const auto stsc = w.BeginBox("stsc");
              w.U32(0);
              w.U32(1);
              w.U32(1);                    // first_chunk
              w.U32(audio_sample_frames);  // samples_per_chunk
              w.U32(1);                    // sample_description_index
              w.EndBox(stsc);
            }
            // stsz (constant sample size = channels * 2 bytes)
            {
              const auto stsz = w.BeginBox("stsz");
              w.U32(0);
              w.U32(static_cast<std::uint32_t>(audio->channels) * 2U);
              w.U32(audio_sample_frames);
              w.EndBox(stsz);
            }
            // stco (single chunk offset, patched once moov closes)
            {
              const auto stco = w.BeginBox("stco");
              w.U32(0);
              w.U32(1);
              audio_stco_pos = w.size();
              w.U32(0);
              w.EndBox(stco);
            }
            w.EndBox(stbl);
          }
          w.EndBox(minf);
        }
        w.EndBox(mdia);
      }
      w.EndBox(trak);
    }
    w.EndBox(moov);
  }

  // 3. mdat (verify ftyp + moov + 8-byte mdat header + payload fits in 32-bit box/stco offsets)
  const std::uint64_t mdat_header_end = static_cast<std::uint64_t>(w.size()) + 8ULL;
  if (static_cast<std::uint64_t>(w.size()) > std::numeric_limits<std::uint32_t>::max() - 8ULL ||
      total_mdat_payload > std::numeric_limits<std::uint32_t>::max() - mdat_header_end) {
    return std::unexpected("mp4 encode total size exceeds 32-bit ISO-BMFF box/stco limit");
  }
  const auto mdat = w.BeginBox("mdat");
  std::uint64_t offset = w.size();
  for (std::uint32_t f = 0; f < num_frames; ++f) {
    w.PatchU32(stco_entries_pos + (static_cast<std::size_t>(f) * 4),
               static_cast<std::uint32_t>(offset));
    w.Bytes(jpegs[f]);
    offset += jpegs[f].size();
  }
  if (has_audio) {
    w.PatchU32(audio_stco_pos, static_cast<std::uint32_t>(offset));
    for (const std::int16_t sample : audio->samples) {
      const auto u = static_cast<std::uint16_t>(sample);
      w.U8(static_cast<std::uint8_t>(u & 0xFFU));
      w.U8(static_cast<std::uint8_t>((u >> 8U) & 0xFFU));
    }
  }
  w.EndBox(mdat);
  return w.Take();
}

std::expected<std::vector<std::byte>, std::string> EncodeMp4Rgb8(
    std::span<const std::uint8_t> rgb8_frames, std::uint32_t width, std::uint32_t height,
    std::uint32_t num_frames, std::uint32_t fps, int jpeg_quality) {
  return EncodeMp4Rgb8WithPcm16(rgb8_frames, width, height, num_frames, fps, std::nullopt,
                                jpeg_quality);
}

}  // namespace llmp::chat
