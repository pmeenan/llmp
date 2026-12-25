// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// media_decode.h through FFmpeg (the media module; D-080). See the header for
// what is decoded and how untrusted input is bounded.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/media.h"
#include "chat/media_decode.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/avutil.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
#include <math.h>
}

namespace llmp::chat::media {
namespace {

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

std::string AvError(int code) {
  std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
  av_strerror(code, text.data(), text.size());
  return text.data();
}

// FFmpeg's log is process-global: off once, before any decode (it could
// quote content, D-014).
void Quiet() {
  static std::once_flag once;
  std::call_once(once, [] { av_log_set_level(AV_LOG_QUIET); });
}

// The fixed state a still decode holds beside its frames: the codec and
// demuxer contexts, dav1d's and HEVC's tables, the packet (bounded by bytes,
// counted by the caller) and swscale's filters.
constexpr std::uint64_t kItemTile = 64;  // a HEIF item's tile edge, for the items bound
constexpr std::uint64_t kStillStateBytes = std::uint64_t{64} << 20;
// The widest frame a decoder in the allowlist produces: 16-bit 4:4:4 with
// alpha.
constexpr std::uint64_t kMostFrameBytesAPixel = 8;

// Items an image file may hold beyond its tiles (thumbnails, Exif, XMP,
// depth and alpha planes).
constexpr std::uint64_t kMostExtraItems = 1024;
// The columns libavcodec's size check may add by aligning a width.
constexpr std::uint64_t kStrideSlack = 64;
// How far an image item's coded picture may exceed its stated size: one
// coding tree unit, HEVC's and AV1's largest (64).
constexpr std::uint64_t kCodedSlack = 64;

struct CodecDeleter {
  void operator()(AVCodecContext* c) const { avcodec_free_context(&c); }
};
struct FrameDeleter {
  void operator()(AVFrame* f) const { av_frame_free(&f); }
};
struct PacketDeleter {
  void operator()(AVPacket* p) const { av_packet_free(&p); }
};
struct SwsDeleter {
  void operator()(SwsContext* s) const { sws_free_context(&s); }
};
using CodecPtr = std::unique_ptr<AVCodecContext, CodecDeleter>;
using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;
using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;
using SwsPtr = std::unique_ptr<SwsContext, SwsDeleter>;

bool Stop(const std::function<bool()>* cancelled) { return cancelled != nullptr && (*cancelled)(); }

// A decoder for `id`, single-threaded (a still's memory stays the plan's),
// refusing any frame larger than `width` x `height` before allocating it, and refusing
// on a bitstream error instead of concealing it.
std::expected<CodecPtr, std::string> OpenDecoder(AVCodecID id, const AVCodecParameters* par,
                                                 std::uint64_t width, std::uint64_t height,
                                                 int threads = 1, bool crop = false) {
  const AVCodec* codec = avcodec_find_decoder(id);
  if (codec == nullptr) return Refused(std::format("no decoder for {}", avcodec_get_name(id)));
  CodecPtr ctx(avcodec_alloc_context3(codec));
  if (!ctx) return Refused("out of memory for a decoder");
  if (par != nullptr && avcodec_parameters_to_context(ctx.get(), par) < 0)
    return Refused("the stream's parameters do not open a decoder");
  ctx->thread_count = threads;
  if (threads > 1) ctx->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
  // A HEIF clean aperture is cropped as libheif does; a video's frames are
  // the stream's cropped size (H.264's 1080 rows of 1088 coded), as PyAV's.
  ctx->apply_cropping = crop ? 1 : 0;
  // libavcodec checks a frame's size with its width aligned to the stride
  // (decode.c, FFALIGN(width, STRIDE_ALIGN), at most 64): the header's rows
  // of its width plus that alignment's columns. 0 x 0: audio, no bound.
  if (width != 0 && height != 0) {
    // libdav1d takes the bound as an unsigned frame_size_limit (libdav1d.c),
    // where 0 is none: one at 2^32 or past it is refused, not wrapped.
    std::uint64_t w_slack = 0;
    std::uint64_t most = 0;
    if (__builtin_add_overflow(width, kStrideSlack, &w_slack) ||
        __builtin_mul_overflow(w_slack, height, &most) || most >= (std::uint64_t{1} << 32))
      return Refused("the image is larger than the decoder takes");
    ctx->max_pixels = static_cast<std::int64_t>(most);
  }
  // Bitstream errors refuse rather than conceal, except TIFF's: its decoder
  // also "explodes" on any tag it does not know (Orientation, XMP, ...),
  // which Pillow reads past; damaged strips still fail there.
  if (id != AV_CODEC_ID_TIFF) ctx->err_recognition = AV_EF_EXPLODE;
  if (int rc = avcodec_open2(ctx.get(), codec, nullptr); rc < 0)
    return Refused(std::format("the {} decoder does not open: {}", codec->name, AvError(rc)));
  return ctx;
}

// One frame from one packet (and a flush): what still decoders produce.
std::expected<FramePtr, std::string> DecodeOne(AVCodecContext* ctx, const AVPacket* packet) {
  FramePtr frame(av_frame_alloc());
  if (!frame) return Refused("out of memory for a frame");
  int rc = avcodec_send_packet(ctx, packet);
  if (rc < 0) return Refused(std::format("the image does not decode: {}", AvError(rc)));
  rc = avcodec_receive_frame(ctx, frame.get());
  if (rc == AVERROR(EAGAIN)) {
    rc = avcodec_send_packet(ctx, nullptr);
    if (rc < 0) return Refused(std::format("the image does not decode: {}", AvError(rc)));
    rc = avcodec_receive_frame(ctx, frame.get());
  }
  if (rc < 0) return Refused(std::format("the image does not decode: {}", AvError(rc)));
  return frame;
}

constexpr unsigned kSwsFlags = SWS_BILINEAR | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT;

// An enum field's stored value: FFmpeg copies container values (an 'nclx'
// matrix, a VUI range) into its enum fields unchecked, so one may hold a
// value the enum does not name; it is read as the integer it is.
template <typename E>
int Stored(const E& field) {
  static_assert(sizeof(E) == sizeof(int));
  int value = 0;
  std::memcpy(&value, &field, sizeof value);
  return value;
}

// How subsampled chroma becomes a pixel's: each format's own reference
// library's default, which the truth gate judged (docs/experiments/
// m35-mediain): libwebp's and libavif's bilinear ("fancy") upsampling at the
// frame's siting, libheif's nearest sample of the pixel's block.
// kBilinear: chroma interpolated at its sited position. kBlock: each chroma
// sample replicated over its luma pair. kScaled: interpolated with the chroma
// plane stretched over the luma's extent (ceil(n/2) samples over n), as
// swscale converts a 4:2:0 frame of odd size (and FFmpeg encoders' inputs
// were made the same way).
enum class Upsampling { kBilinear, kBlock, kScaled };

// Planar YUV (8 to 16 bits, 4:2:0, 4:2:2 or 4:4:4; alpha ignored) to RGB8,
// written in place: chroma upsampled as `upsampling` says, then the frame's
// matrix and range (swscale is not used for these: its chroma drifts on odd
// sizes, scaled by ceil(w/2)/w). False when the format is not one of these.
bool YuvToRgb(const AVFrame* src, RgbImage& out, std::uint32_t x0, std::uint32_t y0,
              std::uint32_t sx, std::uint32_t sy, std::uint32_t w, std::uint32_t h,
              Upsampling upsampling) {
  const auto format = static_cast<AVPixelFormat>(src->format);
  const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(format);
  if (d == nullptr || (d->flags & AV_PIX_FMT_FLAG_RGB) || !(d->flags & AV_PIX_FMT_FLAG_PLANAR) ||
      (d->flags & (AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_FLOAT |
                   AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BAYER)) ||
      d->nb_components < 3 || d->log2_chroma_w > 1 || d->log2_chroma_h > 1)
    return false;
  const int depth = d->comp[0].depth;
  for (int c = 0; c < 3; ++c)
    if (d->comp[c].depth != depth || d->comp[c].plane != c || d->comp[c].shift != 0 ||
        d->comp[c].offset != 0 || d->comp[c].step != (depth > 8 ? 2 : 1))
      return false;
  if (depth < 8 || depth > 16) return false;
  // The matrix (Kr, Kb) and the range.
  double kr = 0.299;
  double kb = 0.114;  // BT.601, the default of WebP, JPEG and HEIF
  switch (Stored(src->colorspace)) {
    case AVCOL_SPC_BT709:
      kr = 0.2126;
      kb = 0.0722;
      break;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
      kr = 0.2627;
      kb = 0.0593;
      break;
    case AVCOL_SPC_FCC:
      kr = 0.30;
      kb = 0.11;
      break;
    case AVCOL_SPC_SMPTE240M:
      kr = 0.212;
      kb = 0.087;
      break;
    default:
      break;
  }
  const bool full = Stored(src->color_range) == AVCOL_RANGE_JPEG || format == AV_PIX_FMT_YUVJ420P ||
                    format == AV_PIX_FMT_YUVJ422P || format == AV_PIX_FMT_YUVJ444P;
  const auto top = static_cast<double>((1 << depth) - 1);
  const auto scale = static_cast<double>(1 << (depth - 8));
  const double y_off = full ? 0 : 16 * scale;
  const double y_span = full ? top : 219 * scale;
  const double c_mid = 128 * scale;
  const double c_span = full ? top : 224 * scale;
  const double kg = 1 - kr - kb;
  const double rv = 2 * (1 - kr);
  const double bu = 2 * (1 - kb);
  const double gu = -bu * kb / kg;
  const double gv = -rv * kr / kg;
  // Chroma sample i sits at luma position i * 2 + offset: centred (0.5) or,
  // for left / top-left siting, on the first luma sample (0).
  const bool sub_w = d->log2_chroma_w == 1;
  const bool sub_h = d->log2_chroma_h == 1;
  const int loc = Stored(src->chroma_location);
  double off_x = 0.0;  // sample positions of chroma siting (the centre unless left-sited)
  if (sub_w && loc != AVCHROMA_LOC_LEFT && loc != AVCHROMA_LOC_TOPLEFT &&
      loc != AVCHROMA_LOC_BOTTOMLEFT) {
    off_x = 0.5;
  }
  double off_y = 0.0;
  if (sub_h) {
    if (loc == AVCHROMA_LOC_TOPLEFT || loc == AVCHROMA_LOC_TOP) {
      off_y = 0.0;
    } else if (loc == AVCHROMA_LOC_BOTTOMLEFT || loc == AVCHROMA_LOC_BOTTOM) {
      off_y = 1.0;
    } else {
      off_y = 0.5;
    }
  }
  const int cw = AV_CEIL_RSHIFT(src->width, d->log2_chroma_w);
  const int ch = AV_CEIL_RSHIFT(src->height, d->log2_chroma_h);
  auto sample = [&](int plane, int sx, int sy) -> double {
    const std::uint8_t* row =
        src->data[plane] + (static_cast<std::ptrdiff_t>(sy) * src->linesize[plane]);
    if (depth == 8) return row[sx];
    std::uint16_t v = 0;
    std::memcpy(&v, row + (static_cast<std::ptrdiff_t>(sx) * 2), 2);
    return v;
  };
  // Each axis' two chroma neighbours and the second one's weight.
  struct Tap {
    int a, b;
    double t;
  };
  auto taps = [upsampling](int luma, bool sub, double offset, int count, int extent) {
    if (!sub) return Tap{luma, luma, 0};
    if (upsampling == Upsampling::kBlock) {
      const int a = std::min(luma / 2, count - 1);
      return Tap{a, a, 0};
    }
    double u = upsampling == Upsampling::kScaled ? ((luma + 0.5) * count / extent) - 0.5
                                                 : (luma - offset) / 2;
    u = std::clamp(u, 0.0, static_cast<double>(count - 1));
    const int a = static_cast<int>(u);
    return Tap{a, std::min(a + 1, count - 1), u - a};
  };
  auto to8 = [](double v) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0), 0L, 255L));
  };
  std::vector<Tap> cols(w);
  for (std::uint32_t i = 0; i < w; ++i)
    cols[i] = taps(static_cast<int>(i + sx), sub_w, off_x, cw, src->width);
  for (std::uint32_t j = 0; j < h; ++j) {
    const Tap r = taps(static_cast<int>(j + sy), sub_h, off_y, ch, src->height);
    std::uint8_t* dst = out.rgb.data() + (((std::size_t{y0 + j} * out.width) + x0) * 3);
    for (std::uint32_t i = 0; i < w; ++i) {
      const Tap& c = cols[i];
      auto chroma = [&](int plane) {
        const double top_row =
            (sample(plane, c.a, r.a) * (1 - c.t)) + (sample(plane, c.b, r.a) * c.t);
        const double low_row =
            (sample(plane, c.a, r.b) * (1 - c.t)) + (sample(plane, c.b, r.b) * c.t);
        return ((top_row * (1 - r.t)) + (low_row * r.t) - c_mid) / c_span;
      };
      const double yy =
          (sample(0, static_cast<int>(i + sx), static_cast<int>(j + sy)) - y_off) / y_span;
      const double u = chroma(1);
      const double v = chroma(2);
      dst[(i * 3) + 0] = to8(yy + (rv * v));
      dst[(i * 3) + 1] = to8(yy + (gu * u) + (gv * v));
      dst[(i * 3) + 2] = to8(yy + (bu * u));
    }
  }
  return true;
}

// Converts `src` into `out`'s RGB8 rows at (x, y), clipped to `out`: the
// pixels land in place (no intermediate image). Alpha is dropped.
// `sx`, `sy`: the source's first column and row shown (a crop).
std::expected<void, std::string> ToRgb(const AVFrame* src, RgbImage& out, std::uint32_t x,
                                       std::uint32_t y, Upsampling upsampling, std::uint32_t sx = 0,
                                       std::uint32_t sy = 0, std::uint32_t most_w = UINT32_MAX,
                                       std::uint32_t most_h = UINT32_MAX) {
  if (src->width <= 0 || src->height <= 0) return Refused("the decoder produced an empty frame");
  if (x >= out.width || y >= out.height) return {};
  if (std::cmp_greater_equal(sx, src->width) || std::cmp_greater_equal(sy, src->height))
    return Refused("the image's crop lies outside its coded picture");
  // At most `most_w` x `most_h` of the source (a tile's stated size).
  const auto w = std::min({static_cast<std::uint32_t>(src->width) - sx, out.width - x, most_w});
  const auto h = std::min({static_cast<std::uint32_t>(src->height) - sy, out.height - y, most_h});
  if (YuvToRgb(src, out, x, y, sx, sy, w, h, upsampling)) return {};
  // Other formats (RGB, palette, grey, packed YUV) through swscale: the
  // clipped part of the source: a cropped view of the same frame.
  FramePtr view(av_frame_clone(src));
  if (!view) return Refused("out of memory for a frame");
  view->crop_left = sx;
  view->crop_top = sy;
  view->crop_right = static_cast<std::size_t>(src->width) - sx - w;
  view->crop_bottom = static_cast<std::size_t>(src->height) - sy - h;
  if (av_frame_apply_cropping(view.get(), AV_FRAME_CROP_UNALIGNED) < 0)
    return Refused("the frame does not crop");
  FramePtr dst(av_frame_alloc());
  if (!dst) return Refused("out of memory for a frame");
  dst->format = AV_PIX_FMT_RGB24;
  dst->width = static_cast<int>(w);
  dst->height = static_cast<int>(h);
  dst->color_range = AVCOL_RANGE_JPEG;
  dst->data[0] = out.rgb.data() + (((std::size_t{y} * out.width) + x) * 3);
  dst->linesize[0] = static_cast<int>(out.width * 3);
  SwsPtr sws(sws_alloc_context());
  if (!sws) return Refused("out of memory for the conversion");
  sws->flags = kSwsFlags;
  sws->threads = 1;
  if (int rc = sws_scale_frame(sws.get(), dst.get(), view.get()); rc < 0)
    return Refused(std::format("the {} frame does not convert to RGB: {}",
                               av_get_pix_fmt_name(static_cast<AVPixelFormat>(src->format)),
                               AvError(rc)));
  return {};
}

// An AVIOContext over the request's bytes: read and seek only, nothing
// written, nothing else opened.
struct Cursor {
  std::span<const std::uint8_t> bytes;
  std::size_t at = 0;
  // Polled at every read and by the demuxer's interrupt callback: a parse
  // that loops long over a box's entries stops at its next read.
  const std::function<bool()>* cancelled = nullptr;
};
int CursorInterrupt(void* opaque) { return Stop(static_cast<Cursor*>(opaque)->cancelled) ? 1 : 0; }
int CursorRead(void* opaque, std::uint8_t* buf, int size) {
  auto* c = static_cast<Cursor*>(opaque);
  if (Stop(c->cancelled)) return AVERROR_EXIT;
  const std::size_t n =
      std::min<std::size_t>(static_cast<std::size_t>(size), c->bytes.size() - c->at);
  if (n == 0) return AVERROR_EOF;
  std::memcpy(buf, c->bytes.data() + c->at, n);
  c->at += n;
  return static_cast<int>(n);
}
std::int64_t CursorSeek(void* opaque, std::int64_t offset, int whence) {
  auto* c = static_cast<Cursor*>(opaque);
  const auto size = static_cast<std::int64_t>(c->bytes.size());
  std::int64_t to = 0;
  switch (whence & ~AVSEEK_FORCE) {
    case AVSEEK_SIZE:
      return size;
    case SEEK_SET:
      to = offset;
      break;
    case SEEK_CUR:
      to = static_cast<std::int64_t>(c->at) + offset;
      break;
    case SEEK_END:
      to = size + offset;
      break;
    default:
      return AVERROR(EINVAL);
  }
  if (to < 0 || to > size) return AVERROR(EINVAL);
  c->at = static_cast<std::size_t>(to);
  return to;
}
// Every other file a demuxer asks for (an external data reference, a
// playlist entry) is refused.
int RefuseOpen(AVFormatContext* /*s*/, AVIOContext** /*pb*/, const char* /*url*/, int /*flags*/,
               AVDictionary** /*options*/) {
  return AVERROR(EPERM);
}

// FFmpeg's ISO-BMFF demuxer allocates an item table from a box's stated
// count before reading it ('iloc', 'iinf': mov_read_iloc, mov_read_iinf,
// av_realloc_array of item_count entries) and looks items up quadratically.
// Before it sees the bytes, every such box (at any depth of the containers
// mov.c descends) must hold the entries it counts: each 'iloc' item takes at
// least 6 bytes, each 'iinf' entry (an 'infe' box) at least 12, each 'ipma'
// association at least 3 bytes. And no more than `most_items` items: the
// demuxer's lookups are quadratic in them, so their count follows from the
// image's pixel bound (a tile at least 64 x 64, with room for thumbnails and
// metadata items), and audio carries none.
std::expected<void, std::string> CheckIsobmffItems(std::span<const std::uint8_t> b,
                                                   std::uint64_t most_items) {
  auto be = [&](std::size_t at, int n) {
    std::uint64_t v = 0;
    for (int i = 0; i < n; ++i) v = v << 8 | b[at + static_cast<std::size_t>(i)];
    return v;
  };
  auto four = [](const char* t) {
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(t[0])) << 24 |
           static_cast<std::uint32_t>(static_cast<std::uint8_t>(t[1])) << 16 |
           static_cast<std::uint32_t>(static_cast<std::uint8_t>(t[2])) << 8 |
           static_cast<std::uint32_t>(static_cast<std::uint8_t>(t[3]));
  };
  struct Range {
    std::size_t begin, end;
    int depth;
  };
  std::vector<Range> pending{{0, b.size(), 0}};
  std::size_t boxes = 0;
  std::uint64_t samples = 0;  // the sample tables' counts, every track's
  while (!pending.empty()) {
    const Range r = pending.back();
    pending.pop_back();
    std::size_t at = r.begin;
    while (at + 8 <= r.end) {
      if (++boxes > b.size()) return Refused("the file's boxes do not parse");
      std::uint64_t size = be(at, 4);
      const auto type = static_cast<std::uint32_t>(be(at + 4, 4));
      std::size_t head = 8;
      if (size == 1) {
        if (at + 16 > r.end) return Refused("a truncated ISO-BMFF box");
        size = be(at + 8, 8);
        head = 16;
      } else if (size == 0) {
        size = r.end - at;
      }
      if (size < head || size > r.end - at) return Refused("an ISO-BMFF box overruns its parent");
      const std::size_t body = at + head;
      const std::size_t end = at + static_cast<std::size_t>(size);
      const std::size_t payload = end - body;
      auto full = [&](std::size_t extra) { return payload >= 4 + extra; };
      if (type == four("iloc")) {
        if (!full(2)) return Refused("a truncated 'iloc' box");
        const auto version = b[body];
        const std::size_t count_at = body + 4 + 2;
        const int count_bytes = version < 2 ? 2 : 4;
        if (count_at + static_cast<std::size_t>(count_bytes) > end)
          return Refused("a truncated 'iloc' box");
        const std::uint64_t items = be(count_at, count_bytes);
        if (items * 6 > end - count_at)
          return Refused("an 'iloc' box counts more items than it holds");
        if (items > most_items)
          return Refused(std::format("the file holds {} items, more than {} its size admits", items,
                                     most_items));
      } else if (type == four("iinf")) {
        if (!full(2)) return Refused("a truncated 'iinf' box");
        const int count_bytes = b[body] == 0 ? 2 : 4;
        if (body + 4 + static_cast<std::size_t>(count_bytes) > end)
          return Refused("a truncated 'iinf' box");
        const std::uint64_t entries = be(body + 4, count_bytes);
        if (entries * 12 > payload)
          return Refused("an 'iinf' box counts more entries than it holds");
        if (entries > most_items)
          return Refused(std::format("the file holds {} items, more than {} its size admits",
                                     entries, most_items));
      } else if (type == four("ipma")) {
        if (!full(4)) return Refused("a truncated 'ipma' box");
        if (be(body + 4, 4) * 3 > payload)
          return Refused("an 'ipma' box counts more items than it holds");
      } else if (type == four("stsz") || type == four("stz2") || type == four("trun") ||
                 type == four("stts")) {
        // Sample tables (slice P5): mov.c sizes its index by the counts
        // stated here (mov_build_index, about 24 bytes a sample, and the
        // time-to-sample merge), not by the samples present. Every sample
        // holds at least a byte of the file, so the counts together are
        // at most its bytes; past that a few hundred bytes would allocate
        // gigabytes before any bound of ours is read.
        std::uint64_t count = 0;
        if (type == four("stsz") || type == four("stz2")) {
          if (!full(8)) return Refused("a truncated sample size box");
          count = be(body + 8, 4);
        } else if (type == four("trun")) {
          if (!full(4)) return Refused("a truncated 'trun' box");
          count = be(body + 4, 4);
        } else {
          if (!full(4)) return Refused("a truncated 'stts' box");
          const std::uint64_t entries = be(body + 4, 4);
          if (entries * 8 > payload - 8)
            return Refused("an 'stts' box counts more entries than it holds");
          std::uint64_t stated = 0;
          for (std::uint64_t e = 0; e < entries && stated <= b.size(); ++e)
            stated += be(body + 8 + (static_cast<std::size_t>(e) * 8), 4);
          count = stated;
          // stts's counts are a track's, as stsz's are: kept apart from them.
          if (count > b.size())
            return Refused(std::format("the file's time table counts {} samples in {} bytes", count,
                                       b.size()));
          count = 0;
        }
        samples += count;
        if (samples > b.size())
          return Refused(
              std::format("the file's sample tables count more than {} samples in {} bytes",
                          samples, b.size()));
      }
      // The containers mov.c parses children of (meta is a full box).
      static constexpr std::array kContainers = {"moov", "trak", "mdia", "minf", "stbl", "udta",
                                                 "dinf", "edts", "mvex", "moof", "traf", "iprp",
                                                 "ipco", "meta", "iref", "sinf", "schi", "wave"};
      if (r.depth < 32)
        for (const char* c : kContainers)
          if (type == four(c)) {
            const std::size_t skip = type == four("meta") || type == four("iref") ? 4 : 0;
            if (payload >= skip) pending.push_back({body + skip, end, r.depth + 1});
          }
      at = end;
    }
  }
  return {};
}

// A demuxer named by our sniffing over `bytes`, headers read, nothing
// decoded (no avformat_find_stream_info).
class Demux {
 public:
  Demux() = default;
  Demux(const Demux&) = delete;
  Demux& operator=(const Demux&) = delete;
  Demux(Demux&&) = delete;
  Demux& operator=(Demux&&) = delete;
  ~Demux() {
    if (fmt_ != nullptr) avformat_close_input(&fmt_);
    if (io_ != nullptr) {
      av_freep(static_cast<void*>(&io_->buffer));
      avio_context_free(&io_);
    }
  }
  std::expected<void, std::string> Open(std::span<const std::uint8_t> bytes, const char* name,
                                        const std::function<bool()>* cancelled,
                                        std::uint64_t most_items = 0) {
    cursor_.bytes = bytes;
    cursor_.cancelled = cancelled;
    if (std::string_view(name) == "mov") {
      if (auto items = CheckIsobmffItems(bytes, most_items); !items)
        return std::unexpected(items.error());
    }
    const AVInputFormat* format = av_find_input_format(name);
    if (format == nullptr) return Refused(std::format("no {} demuxer", name));
    // Small reads, so a cancellation lands soon in a long parse.
    constexpr int kIoBuffer = 1 << 12;
    auto* buffer = static_cast<unsigned char*>(av_malloc(kIoBuffer));
    if (buffer == nullptr) return Refused("out of memory for the demuxer");
    io_ = avio_alloc_context(buffer, kIoBuffer, 0, &cursor_, &CursorRead, nullptr, &CursorSeek);
    if (io_ == nullptr) {
      av_free(buffer);
      return Refused("out of memory for the demuxer");
    }
    fmt_ = avformat_alloc_context();
    if (fmt_ == nullptr) return Refused("out of memory for the demuxer");
    fmt_->pb = io_;
    fmt_->flags |= AVFMT_FLAG_CUSTOM_IO;
    fmt_->io_open = &RefuseOpen;
    fmt_->interrupt_callback = {.callback = &CursorInterrupt, .opaque = &cursor_};
    AVDictionary* options = nullptr;
    av_dict_set(&options, "format_whitelist", name, 0);
    av_dict_set(&options, "protocol_whitelist", "", 0);
    int rc = avformat_open_input(&fmt_, nullptr, format, &options);
    av_dict_free(&options);
    if (rc < 0) {
      fmt_ = nullptr;  // freed by avformat_open_input
      if (Stop(cancelled)) return Refused("cancelled");
      return Refused(std::format("the {} container does not open: {}", name, AvError(rc)));
    }
    return {};
  }
  AVFormatContext* get() const { return fmt_; }

 private:
  Cursor cursor_;
  AVIOContext* io_ = nullptr;
  AVFormatContext* fmt_ = nullptr;
};

// The first packet of every stream in `wanted` (indices), read in file order.
std::expected<std::vector<PacketPtr>, std::string> FirstPackets(
    AVFormatContext* fmt, const std::vector<int>& wanted, const std::function<bool()>* cancelled) {
  std::vector<PacketPtr> packets(wanted.size());
  std::size_t have = 0;
  PacketPtr packet(av_packet_alloc());
  if (!packet) return Refused("out of memory for a packet");
  while (have < wanted.size()) {
    if (Stop(cancelled)) return Refused("cancelled");
    int rc = av_read_frame(fmt, packet.get());
    if (rc < 0) return Refused(std::format("the image's items do not read: {}", AvError(rc)));
    auto it = std::ranges::find(wanted, packet->stream_index);
    const auto slot = static_cast<std::size_t>(it - wanted.begin());
    if (it != wanted.end() && !packets[slot]) {
      packets[slot].reset(av_packet_clone(packet.get()));
      if (!packets[slot]) return Refused("out of memory for a packet");
      ++have;
    }
    av_packet_unref(packet.get());
  }
  return packets;
}

std::expected<RgbImage, std::string> DecodeIsobmff(std::span<const std::uint8_t> bytes,
                                                   const StillRequest& request) {
  std::uint64_t pixels = 0;
  std::uint64_t rgb_bytes = 0;
  if (__builtin_mul_overflow(std::uint64_t{request.width}, std::uint64_t{request.height},
                             &pixels) ||
      __builtin_mul_overflow(pixels, std::uint64_t{3}, &rgb_bytes) ||
      rgb_bytes > std::numeric_limits<std::size_t>::max()) {
    return Refused("the image's dimensions overflow the RGB output buffer size");
  }
  if (request.max_pixels != 0 && pixels > request.max_pixels) {
    return Refused("the image's pixels exceed the decode pixel bound");
  }
  if (request.max_decode_bytes != 0 &&
      (rgb_bytes > request.max_decode_bytes ||
       StillPeakBytes(request.width, request.height) > request.max_decode_bytes)) {
    return Refused("the image's decode size exceeds the decode memory bound");
  }
  Demux demux;
  const std::uint64_t most_items = (pixels / (kItemTile * kItemTile)) + kMostExtraItems;
  if (auto opened = demux.Open(bytes, "mov", request.cancelled, most_items); !opened)
    return std::unexpected(opened.error());
  AVFormatContext* fmt = demux.get();
  RgbImage out{.width = request.width, .height = request.height};
  out.rgb.assign(static_cast<std::size_t>(rgb_bytes), 0);

  // A HEIF item's clean aperture, as libheif crops it (base::HeifCrop; the
  // decoders' own cropping is off): the shown image within the coded one,
  // the item's 'ispe' (coded_w x coded_h), which the plan's bounds count.
  const auto crop = request.format == "heif" ? base::HeifCrop(bytes) : std::nullopt;
  if (crop && (crop->width != request.width || crop->height != request.height))
    return Refused("the image's clean aperture is not its header's size");
  const std::int64_t crop_x = crop ? crop->left : 0;
  const std::int64_t crop_y = crop ? crop->top : 0;
  const std::uint64_t coded_w = crop ? crop->coded_width : request.width;
  const std::uint64_t coded_h = crop ? crop->coded_height : request.height;
  // The primary item: a grid (a stream group) or one coded item (a stream).
  const AVStreamGroup* grid = nullptr;
  for (unsigned i = 0; i < fmt->nb_stream_groups; ++i) {
    const AVStreamGroup* g = fmt->stream_groups[i];
    if (g->type == AV_STREAM_GROUP_PARAMS_TILE_GRID && (g->disposition & AV_DISPOSITION_DEFAULT))
      grid = g;
  }
  std::vector<int> streams;
  // Every tile's (or the one item's) stated size, and the most a decoded
  // frame may exceed it by (whole coding units; the top-left is shown).
  std::uint64_t tile_w = coded_w;
  std::uint64_t tile_h = coded_h;
  if (grid != nullptr) {
    const AVStreamGroupTileGrid* tiles = grid->params.tile_grid;
    if (tiles->width <= 0 || tiles->height <= 0 || std::cmp_not_equal(tiles->width, coded_w) ||
        std::cmp_not_equal(tiles->height, coded_h) || tiles->horizontal_offset != 0 ||
        tiles->vertical_offset != 0 || tiles->nb_tiles == 0)
      return Refused("the image's grid is not its header's size");
    for (unsigned t = 0; t < tiles->nb_tiles; ++t) {
      if (tiles->offsets[t].idx >= grid->nb_entries) return Refused("a grid tile names no item");
      const AVStreamGroupEntry* entry = grid->entries[tiles->offsets[t].idx];
      if (entry == nullptr || entry->type != AV_STREAM_GROUP_ENTRY_STREAM ||
          entry->stream == nullptr)
        return Refused("a grid tile names no stream");
      const AVStream* st = entry->stream;
      // Tiles are of one size (ISO/IEC 23008-12, 6.6.2.3), no larger than
      // the image a coding unit over, and the canvas they make covers the
      // image by less than one tile: so a tile's frame is within the plan.
      const auto w = static_cast<std::uint64_t>(std::max(st->codecpar->width, 0));
      const auto h = static_cast<std::uint64_t>(std::max(st->codecpar->height, 0));
      if (t == 0) {
        tile_w = w;
        tile_h = h;
      }
      if (w == 0 || h == 0 || w != tile_w || h != tile_h || w > coded_w + kCodedSlack ||
          h > coded_h + kCodedSlack)
        return Refused("the image's grid tiles are not of one size within the image");
      streams.push_back(st->index);
    }
    if (static_cast<std::uint64_t>(tiles->coded_width) >= coded_w + tile_w ||
        static_cast<std::uint64_t>(tiles->coded_height) >= coded_h + tile_h ||
        std::cmp_less(tiles->coded_width, coded_w) || std::cmp_less(tiles->coded_height, coded_h))
      return Refused("the image's grid canvas does not fit its tiles");
  } else {
    for (unsigned i = 0; i < fmt->nb_streams; ++i)
      if (fmt->streams[i]->disposition & AV_DISPOSITION_DEFAULT) {
        streams.push_back(static_cast<int>(i));
        break;
      }
    if (streams.empty()) return Refused("the image has no primary item the decoder reads");
  }
  // Each distinct tile stream once, in order.
  std::vector<int> unique = streams;
  std::ranges::sort(unique);
  unique.erase(std::ranges::unique(unique).begin(), unique.end());
  auto packets = FirstPackets(fmt, unique, request.cancelled);
  if (!packets) return std::unexpected(packets.error());

  const AVCodecID want = request.format == "avif" ? AV_CODEC_ID_AV1 : AV_CODEC_ID_HEVC;
  for (std::size_t t = 0; t < streams.size(); ++t) {
    if (Stop(request.cancelled)) return Refused("cancelled");
    const auto slot =
        static_cast<std::size_t>(std::ranges::lower_bound(unique, streams[t]) - unique.begin());
    const AVStream* st = fmt->streams[streams[t]];
    if (st->codecpar->codec_id != want)
      return Refused(std::format("the {} image's item is coded as {}", request.format,
                                 avcodec_get_name(st->codecpar->codec_id)));
    auto ctx = OpenDecoder(want, st->codecpar, tile_w + kCodedSlack, tile_h + kCodedSlack);
    if (!ctx) return std::unexpected(ctx.error());
    auto frame = DecodeOne(ctx->get(), (*packets)[slot].get());
    if (!frame) return std::unexpected(frame.error());
    const auto fw = static_cast<std::uint64_t>((*frame)->width);
    const auto fh = static_cast<std::uint64_t>((*frame)->height);
    if (fw < tile_w || fh < tile_h || fw > tile_w + kCodedSlack || fh > tile_h + kCodedSlack)
      return Refused("the decoded image's size is not its header's");
    // Where the tile's top-left lands in the shown image (negative: cut).
    std::int64_t x = -crop_x;
    std::int64_t y = -crop_y;
    if (grid != nullptr) {
      x += std::int64_t{grid->params.tile_grid->offsets[t].horizontal};
      y += std::int64_t{grid->params.tile_grid->offsets[t].vertical};
    }
    if (x <= -static_cast<std::int64_t>(tile_w) || y <= -static_cast<std::int64_t>(tile_h))
      continue;  // wholly cut
    const auto sx = static_cast<std::uint32_t>(std::max<std::int64_t>(-x, 0));
    const auto sy = static_cast<std::uint32_t>(std::max<std::int64_t>(-y, 0));
    if (auto put =
            ToRgb(frame->get(), out, static_cast<std::uint32_t>(std::max<std::int64_t>(x, 0)),
                  static_cast<std::uint32_t>(std::max<std::int64_t>(y, 0)),
                  request.format == "heif" ? Upsampling::kBlock : Upsampling::kBilinear, sx, sy,
                  static_cast<std::uint32_t>(tile_w) - sx, static_cast<std::uint32_t>(tile_h) - sy);
        !put)
      return std::unexpected(put.error());
  }
  return out;
}

std::expected<RgbImage, std::string> DecodeSinglePacket(std::span<const std::uint8_t> bytes,
                                                        const StillRequest& request, AVCodecID id) {
  if (bytes.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max()) - AV_INPUT_BUFFER_PADDING_SIZE)
    return Refused("the image is larger than the decoder takes");
  std::uint64_t pixels = 0;
  std::uint64_t rgb_bytes = 0;
  if (__builtin_mul_overflow(std::uint64_t{request.width}, std::uint64_t{request.height},
                             &pixels) ||
      __builtin_mul_overflow(pixels, std::uint64_t{3}, &rgb_bytes) ||
      rgb_bytes > std::numeric_limits<std::size_t>::max()) {
    return Refused("the image's dimensions overflow the RGB output buffer size");
  }
  if (request.max_pixels != 0 && pixels > request.max_pixels) {
    return Refused("the image's pixels exceed the decode pixel bound");
  }
  if (request.max_decode_bytes != 0 &&
      (rgb_bytes > request.max_decode_bytes ||
       StillPeakBytes(request.width, request.height) > request.max_decode_bytes)) {
    return Refused("the image's decode size exceeds the decode memory bound");
  }
  auto ctx = OpenDecoder(id, nullptr, request.width, request.height);
  if (!ctx) return std::unexpected(ctx.error());
  // The decoders read past the data by up to the padding: the one copy of
  // the encoded bytes the API needs.
  PacketPtr packet(av_packet_alloc());
  if (!packet || av_new_packet(packet.get(), static_cast<int>(bytes.size())) < 0)
    return Refused("out of memory for the image's packet");
  std::memcpy(packet->data, bytes.data(), bytes.size());
  auto frame = DecodeOne(ctx->get(), packet.get());
  if (!frame) return std::unexpected(frame.error());
  packet.reset();
  if (std::cmp_not_equal((*frame)->width, request.width) ||
      std::cmp_not_equal((*frame)->height, request.height))
    return Refused("the decoded image's size is not its header's");
  RgbImage out{.width = request.width, .height = request.height};
  out.rgb.resize(static_cast<std::size_t>(rgb_bytes));
  if (auto put = ToRgb(frame->get(), out, 0, 0, Upsampling::kBilinear); !put)
    return std::unexpected(put.error());
  return out;
}

// Samples of one frame, as audio.cc reads WAV: integers over 2^(bits-1) (8-bit
// offset by 128), floats as they are; channels averaged.
std::expected<void, std::string> AppendMono(const AVFrame* f, std::vector<float>* mono) {
  const auto format = static_cast<AVSampleFormat>(f->format);
  const int channels = f->ch_layout.nb_channels;
  const bool planar = av_sample_fmt_is_planar(format) != 0;
  const AVSampleFormat packed = av_get_packed_sample_fmt(format);
  if (packed != AV_SAMPLE_FMT_U8 && packed != AV_SAMPLE_FMT_S16 && packed != AV_SAMPLE_FMT_S32 &&
      packed != AV_SAMPLE_FMT_FLT && packed != AV_SAMPLE_FMT_DBL)
    return Refused(std::format("the decoder produced {} samples, which are not read",
                               av_get_sample_fmt_name(format)));
  // A count keeps no samples (finiteness is the decode's check, at fit).
  if (mono == nullptr) return {};
  for (int i = 0; i < f->nb_samples; ++i) {
    double sum = 0;
    for (int c = 0; c < channels; ++c) {
      const std::uint8_t* base = planar ? f->extended_data[c] : f->extended_data[0];
      const std::size_t at =
          planar ? static_cast<std::size_t>(i)
                 : (static_cast<std::size_t>(i) * static_cast<std::size_t>(channels)) +
                       static_cast<std::size_t>(c);
      double v = 0;
      switch (packed) {
        case AV_SAMPLE_FMT_U8:
          v = (static_cast<double>(base[at]) - 128.0) / 128.0;
          break;
        case AV_SAMPLE_FMT_S16: {
          std::int16_t s = 0;
          std::memcpy(&s, base + (at * 2), 2);
          v = s / 32768.0;
          break;
        }
        case AV_SAMPLE_FMT_S32: {
          std::int32_t s = 0;
          std::memcpy(&s, base + (at * 4), 4);
          v = s / 2147483648.0;
          break;
        }
        case AV_SAMPLE_FMT_FLT: {
          float s = NAN;
          std::memcpy(&s, base + (at * 4), 4);
          v = s;
          break;
        }
        case AV_SAMPLE_FMT_DBL: {
          double s = NAN;
          std::memcpy(&s, base + (at * 8), 8);
          v = s;
          break;
        }
        default:
          return Refused(std::format("the decoder produced {} samples, which are not read",
                                     av_get_sample_fmt_name(format)));
      }
      if (!std::isfinite(v)) return Refused("the audio holds a sample that is not a finite number");
      sum += v;
    }
    if (mono != nullptr) mono->push_back(static_cast<float>(sum / channels));
  }
  return {};
}

// ------------------------------------------------------------------ video

constexpr std::array kVideoCodecs = {AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_VP8,
                                     AV_CODEC_ID_VP9,  AV_CODEC_ID_AV1,  AV_CODEC_ID_MJPEG};

// Threads a video decode takes: frame threading holds a frame a thread
// beside the references (VideoDecodePeakBytes counts them).
constexpr int kVideoThreads = 4;
// The references a video decoder holds at most (H.264's and HEVC's DPB of
// 16, AV1's 8 slots) plus its threads' frames and the output.
constexpr std::uint64_t kVideoHeldFrames = 16 + kVideoThreads + 2;

const char* VideoDemuxer(std::string_view container) {
  if (container == "mp4") return "mov";
  if (container == "matroska") return "matroska";
  return nullptr;
}

// The first video stream of an opened demuxer, its codec one of ours.
std::expected<int, std::string> VideoStream(AVFormatContext* fmt, std::string_view container) {
  for (unsigned i = 0; i < fmt->nb_streams; ++i) {
    const AVCodecParameters* par = fmt->streams[i]->codecpar;
    if (par->codec_type != AVMEDIA_TYPE_VIDEO) continue;
    // Cover art (an attached picture) is not the video.
    if ((fmt->streams[i]->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0) continue;
    if (std::ranges::find(kVideoCodecs, par->codec_id) == kVideoCodecs.end())
      return Refused(std::format("{} video is not decoded", avcodec_get_name(par->codec_id)));
    return static_cast<int>(i);
  }
  return Refused(std::format("the {} file holds no video", container));
}

}  // namespace

bool Available() noexcept { return true; }

namespace {
// Seekable memory output lets MOV and FLAC finalize sizes in place. Never
// open a URL or temporary file. The caller accounts for the output bound.
struct AudioSink {
  std::vector<std::uint8_t> bytes;
  std::size_t offset = 0;
  AVFormatContext* mux = nullptr;
  AudioSink() = default;
  AudioSink(const AudioSink&) = delete;
  AudioSink(AudioSink&&) = delete;
  AudioSink& operator=(const AudioSink&) = delete;
  AudioSink& operator=(AudioSink&&) = delete;
  ~AudioSink() {
    if (!mux) return;
    if (mux->pb) {
      av_freep(static_cast<void*>(&mux->pb->buffer));
      avio_context_free(&mux->pb);
    }
    avformat_free_context(mux);
  }
  static int Write(void* opaque, const std::uint8_t* data, int size) {
    auto& sink = *static_cast<AudioSink*>(opaque);
    if (size < 0 || std::cmp_greater(size, sink.bytes.capacity() - sink.offset))
      return AVERROR(ENOSPC);
    auto end = sink.offset + static_cast<std::size_t>(size);
    if (end > sink.bytes.size()) sink.bytes.resize(end);
    std::memcpy(sink.bytes.data() + sink.offset, data, static_cast<std::size_t>(size));
    sink.offset = end;
    return size;
  }
  static std::int64_t Seek(void* opaque, std::int64_t pos, int whence) {
    auto& sink = *static_cast<AudioSink*>(opaque);
    whence &= ~AVSEEK_FORCE;
    if (whence == AVSEEK_SIZE) return static_cast<std::int64_t>(sink.bytes.size());
    std::int64_t base = 0;
    if (whence == SEEK_CUR)
      base = static_cast<std::int64_t>(sink.offset);
    else if (whence == SEEK_END)
      base = static_cast<std::int64_t>(sink.bytes.size());
    else if (whence != SEEK_SET)
      return AVERROR(EINVAL);
    if (__builtin_add_overflow(base, pos, &pos) || pos < 0 ||
        std::cmp_greater(pos, sink.bytes.size()))
      return AVERROR(EINVAL);
    sink.offset = static_cast<std::size_t>(pos);
    return pos;
  }
};

std::expected<std::vector<float>, std::string> ResampleSpeech(
    std::span<const float> samples, std::uint32_t rate, const std::function<bool()>& keep_going) {
  const AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
  SwrContext* raw = nullptr;
  int rc = swr_alloc_set_opts2(&raw, &mono, AV_SAMPLE_FMT_FLT, 48000, &mono, AV_SAMPLE_FMT_FLT,
                               static_cast<int>(rate), 0, nullptr);
  const auto release = [](SwrContext* ptr) { swr_free(&ptr); };
  std::unique_ptr<SwrContext, decltype(release)> swr(raw, release);
  if (rc >= 0) rc = swr_init(swr.get());
  if (rc < 0) return Refused("speech resampler: " + AvError(rc));
  const auto total = ((samples.size() * 48000) + rate - 1) / rate;
  std::vector<float> output;
  output.reserve(total);
  std::array<float, 1024> input{};
  std::array<float, 8192> chunk{};
  while (output.size() < total) {
    if (keep_going && !keep_going()) return Refused("speech encoding cancelled");
    const auto n = std::min(samples.size(), input.size());
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(samples[i])) return Refused("non-finite speech sample");
      input[i] = std::clamp(samples[i], -1.F, 1.F);
    }
    // Give the filter enough history for even a one-sample utterance.
    // Discard any output beyond the original duration.
    auto count = n;
    if (n && n == samples.size() && n < 256) {
      std::fill(input.begin() + static_cast<std::ptrdiff_t>(n), input.end(), input[n - 1]);
      count = input.size();
    }
    const auto* src = reinterpret_cast<const std::uint8_t*>(input.data());
    auto* dst = reinterpret_cast<std::uint8_t*>(chunk.data());
    rc = swr_convert(swr.get(), &dst, static_cast<int>(chunk.size()), n ? &src : nullptr,
                     static_cast<int>(count));
    if (rc < 0) return Refused("speech resampling: " + AvError(rc));
    if (!n && !rc) break;
    samples = samples.subspan(n);
    const auto produced = std::min(total - output.size(), static_cast<std::size_t>(rc));
    output.insert(output.end(), chunk.data(), chunk.data() + produced);
  }
  if (output.empty()) return Refused("speech resampler produced no samples");
  return output;
}
}  // namespace

std::expected<std::vector<std::uint8_t>, std::string> EncodeAudio(
    std::span<const float> samples, std::uint32_t rate, std::string_view format,
    const std::function<bool()>& keep_going, bool streaming) {
  Quiet();
  const bool mp3 = format == "mp3";
  const bool opus = format == "opus" || format == "ogg";
  const bool flac = format == "flac";
  if ((!mp3 && !opus && !flac && format != "aac" && format != "m4a") || samples.empty() ||
      rate < 7350 || rate > 192000)
    return Refused("unsupported speech format or rate");
  AudioSink sink;
  sink.bytes.reserve(AudioOutputBound(samples.size(), rate));
  std::vector<float> converted;
  static constexpr auto kAacRates = std::to_array<std::uint32_t>(
      {96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350});
  static constexpr auto kMp3Rates =
      std::to_array<std::uint32_t>({48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000});
  const bool supported =
      mp3 ? std::ranges::contains(kMp3Rates, rate) : std::ranges::contains(kAacRates, rate);
  if (!flac && rate != 48000 && (opus || !supported)) {
    auto result = ResampleSpeech(samples, rate, keep_going);
    if (!result) return Refused(result.error());
    converted = std::move(*result);
    samples = converted;
    rate = 48000;
  }
  const char* container = format == "aac" ? "adts" : "ipod";
  const char* encoder = "aac";
  if (mp3) {
    container = "mp3";
    encoder = "libmp3lame";
  } else if (opus) {
    container = "ogg";
    encoder = "opus";
  } else if (flac) {
    container = "flac";
    encoder = "flac";
  }
  if (avformat_alloc_output_context2(&sink.mux, nullptr, container, nullptr) < 0)
    return Refused("speech muxer unavailable");
  auto* mux = sink.mux;
  constexpr int kBuffer = 32768;
  auto* buffer = static_cast<std::uint8_t*>(av_malloc(kBuffer));
  if (!buffer) return Refused("audio buffer allocation failed");
  mux->pb =
      avio_alloc_context(buffer, kBuffer, 1, &sink, nullptr, AudioSink::Write, AudioSink::Seek);
  if (!mux->pb) {
    av_free(buffer);
    return Refused("audio output allocation failed");
  }
  mux->flags |= AVFMT_FLAG_CUSTOM_IO;
  const auto* codec = avcodec_find_encoder_by_name(encoder);
  if (!codec) return Refused("speech encoder unavailable");
  CodecPtr ctx(avcodec_alloc_context3(codec));
  FramePtr frame(av_frame_alloc());
  PacketPtr packet(av_packet_alloc());
  auto* stream = avformat_new_stream(mux, nullptr);
  if (!ctx || !stream || !frame || !packet) return Refused("speech encoder allocation failed");
  ctx->sample_rate = static_cast<int>(rate);
  ctx->time_base = stream->time_base = {1, ctx->sample_rate};
  ctx->ch_layout = AV_CHANNEL_LAYOUT_MONO;
  ctx->sample_fmt = flac ? AV_SAMPLE_FMT_S16 : AV_SAMPLE_FMT_FLTP;
  if (!flac) ctx->bit_rate = 64000;
  if (opus) ctx->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
  if (mux->oformat->flags & AVFMT_GLOBALHEADER) ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  int rc = avcodec_open2(ctx.get(), codec, nullptr);
  if (rc < 0) return Refused("opening speech encoder: " + AvError(rc));
  if (ctx->frame_size <= 0) return Refused("speech encoder has no fixed frame size");
  rc = avcodec_parameters_from_context(stream->codecpar, ctx.get());
  // A streamed sentence is a run of MPEG frames. An ID3 or per-file
  // duration header in the middle would break concatenation.
  AVDictionary* options = nullptr;
  if (mp3 && streaming && rc >= 0) {
    rc = av_dict_set(&options, "id3v2_version", "0", 0);
    if (rc >= 0) rc = av_dict_set(&options, "write_xing", "0", 0);
  }
  if (rc >= 0) rc = avformat_write_header(mux, &options);
  av_dict_free(&options);
  if (rc < 0) return Refused("speech header: " + AvError(rc));
  bool first_packet = true;
  auto send = [&](AVFrame* input) -> int {
    int status = avcodec_send_frame(ctx.get(), input);
    if (status < 0) return status;
    while ((status = avcodec_receive_packet(ctx.get(), packet.get())) >= 0) {
      // FFmpeg 9.1's audio frame queue splits encoder delay across packets
      // at low MP3 rates. Its Xing writer reads only the first nonzero
      // skip. Give it the full delay once, preserving end padding.
      if (mp3 && !streaming && ctx->initial_padding > ctx->frame_size) {
        std::size_t size = 0;
        auto* skip = av_packet_get_side_data(packet.get(), AV_PKT_DATA_SKIP_SAMPLES, &size);
        if (skip && size >= 10) {
          AV_WL32(skip, first_packet ? static_cast<std::uint32_t>(ctx->initial_padding) : 0U);
          first_packet = false;
        }
      }
      av_packet_rescale_ts(packet.get(), ctx->time_base, stream->time_base);
      status = av_write_frame(mux, packet.get());
      av_packet_unref(packet.get());
      if (status < 0) return status;
    }
    return status == (input ? AVERROR(EAGAIN) : AVERROR_EOF) ? 0 : status;
  };
  for (std::size_t offset = 0; offset < samples.size();) {
    if (keep_going && !keep_going()) return Refused("speech encoding cancelled");
    const auto n = std::min(samples.size() - offset, static_cast<std::size_t>(ctx->frame_size));
    av_frame_unref(frame.get());
    frame->format = ctx->sample_fmt;
    frame->sample_rate = ctx->sample_rate;
    frame->ch_layout = AV_CHANNEL_LAYOUT_MONO;
    frame->nb_samples = static_cast<int>(n);
    frame->pts = static_cast<std::int64_t>(offset);
    rc = av_frame_get_buffer(frame.get(), 0);
    if (rc < 0) return Refused(AvError(rc));
    for (std::size_t i = 0; i < n; ++i) {
      const float x = samples[offset + i];
      if (!std::isfinite(x)) return Refused("non-finite speech sample");
      const auto value = std::clamp(x, -1.F, 1.F);
      if (flac)
        reinterpret_cast<std::int16_t*>(frame->data[0])[i] =
            static_cast<std::int16_t>(std::lrint(value * 32767.F));
      else
        reinterpret_cast<float*>(frame->data[0])[i] = value;
    }
    rc = send(frame.get());
    if (rc < 0) return Refused("speech frame: " + AvError(rc));
    offset += n;
  }
  rc = send(nullptr);
  if (rc >= 0) rc = av_write_trailer(mux);
  if (rc >= 0) rc = mux->pb->error;
  if (rc < 0) return Refused("speech trailer: " + AvError(rc));
  return std::vector<std::uint8_t>(sink.bytes.begin(), sink.bytes.end());
}

std::string_view Identity() noexcept {
  static const std::string identity = std::format(
      "ffmpeg {} (lavc {}.{}.{}, lavf {}.{}.{}, sws {}.{}.{} bilinear accurate "
      "full-chroma for RGB and palette frames), dav1d 1.5.4; llmp yuv-to-rgb/1 "
      "(bilinear webp avif, block heif)",
      av_version_info(), LIBAVCODEC_VERSION_MAJOR, LIBAVCODEC_VERSION_MINOR,
      LIBAVCODEC_VERSION_MICRO, LIBAVFORMAT_VERSION_MAJOR, LIBAVFORMAT_VERSION_MINOR,
      LIBAVFORMAT_VERSION_MICRO, LIBSWSCALE_VERSION_MAJOR, LIBSWSCALE_VERSION_MINOR,
      LIBSWSCALE_VERSION_MICRO);
  return identity;
}

bool DecodesStill(std::string_view format) noexcept {
  return format == "webp" || format == "gif" || format == "tiff" || format == "bmp" ||
         format == "heif" || format == "avif";
}

std::uint64_t StillPeakBytes(std::uint32_t width, std::uint32_t height) noexcept {
  // The RGB output, one decoded frame (its coded size at most a coding unit
  // past the image's, its rows aligned) and the state.
  // (A grid's tile may exceed the image by a coding unit, and its frame
  // the tile by another.)
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t w_pad = 0;
  std::uint64_t h_pad = 0;
  std::uint64_t coded = 0;
  std::uint64_t pixels = 0;
  std::uint64_t rgb_bytes = 0;
  std::uint64_t frame_bytes = 0;
  std::uint64_t sum = 0;
  if (__builtin_add_overflow(std::uint64_t{width}, (2 * kCodedSlack) + kStrideSlack, &w_pad) ||
      __builtin_add_overflow(std::uint64_t{height}, 2 * kCodedSlack, &h_pad) ||
      __builtin_mul_overflow(w_pad, h_pad, &coded) ||
      __builtin_mul_overflow(std::uint64_t{width}, std::uint64_t{height}, &pixels) ||
      __builtin_mul_overflow(pixels, std::uint64_t{3}, &rgb_bytes) ||
      __builtin_mul_overflow(coded, kMostFrameBytesAPixel, &frame_bytes) ||
      __builtin_add_overflow(rgb_bytes, frame_bytes, &sum) ||
      __builtin_add_overflow(sum, kStillStateBytes, &sum)) {
    return kMax;
  }
  return sum;
}

std::expected<RgbImage, std::string> DecodeStill(std::span<const std::uint8_t> bytes,
                                                 const StillRequest& request) {
  Quiet();
  if (request.width == 0 || request.height == 0)
    return Refused("a still decode needs the header's size");
  if (Stop(request.cancelled)) return Refused("cancelled");
  if (request.format == "heif" || request.format == "avif") return DecodeIsobmff(bytes, request);
  if (request.format == "webp") return DecodeSinglePacket(bytes, request, AV_CODEC_ID_WEBP);
  if (request.format == "gif") return DecodeSinglePacket(bytes, request, AV_CODEC_ID_GIF);
  if (request.format == "tiff") return DecodeSinglePacket(bytes, request, AV_CODEC_ID_TIFF);
  if (request.format == "bmp") return DecodeSinglePacket(bytes, request, AV_CODEC_ID_BMP);
  return Refused(std::format("{} images are not decoded", request.format));
}

std::expected<DecodedAudio, std::string> DecodeAudio(std::span<const std::uint8_t> bytes,
                                                     const AudioRequest& request) {
  Quiet();
  const std::string_view container = SniffAudio(bytes);
  if (container.empty()) return Refused("the audio's container is not one this build reads");
  static constexpr auto kDemuxers =
      std::to_array<std::pair<std::string_view, const char*>>({{"mp3", "mp3"},
                                                               {"aac", "aac"},
                                                               {"flac", "flac"},
                                                               {"ogg", "ogg"},
                                                               {"mp4", "mov"},
                                                               {"matroska", "matroska"}});
  const char* demuxer = nullptr;
  for (const auto& [name, demux] : kDemuxers)
    if (name == container) demuxer = demux;
  Demux demux;
  if (auto opened = demux.Open(bytes, demuxer, request.cancelled); !opened)
    return std::unexpected(opened.error());
  AVFormatContext* fmt = demux.get();
  int index = -1;
  for (unsigned i = 0; i < fmt->nb_streams; ++i)
    if (fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
      index = static_cast<int>(i);
      break;
    }
  if (index < 0) return Refused(std::format("the {} file holds no audio", container));
  const AVStream* st = fmt->streams[index];
  const AVCodecParameters* par = st->codecpar;
  static constexpr std::array kCodecs = {
      AV_CODEC_ID_MP3,       AV_CODEC_ID_AAC,       AV_CODEC_ID_FLAC,      AV_CODEC_ID_OPUS,
      AV_CODEC_ID_VORBIS,    AV_CODEC_ID_ALAC,      AV_CODEC_ID_PCM_U8,    AV_CODEC_ID_PCM_S16LE,
      AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S24LE, AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S32LE,
      AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_F32LE, AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F64LE,
      AV_CODEC_ID_PCM_F64BE, AV_CODEC_ID_PCM_ALAW,  AV_CODEC_ID_PCM_MULAW};
  if (std::ranges::find(kCodecs, par->codec_id) == kCodecs.end())
    return Refused(std::format("{} audio is not decoded", avcodec_get_name(par->codec_id)));
  // The container's stated duration, before a sample is decoded.
  double stated = 0.0;
  if (fmt->duration != AV_NOPTS_VALUE) {
    stated = static_cast<double>(fmt->duration) / AV_TIME_BASE;
  } else if (st->duration != AV_NOPTS_VALUE) {
    stated = static_cast<double>(st->duration) * av_q2d(st->time_base);
  }
  if (request.max_seconds > 0 && stated > request.max_seconds)
    return Refused(std::format("the audio states {:.1f} s, more than its bound of {:.1f} s", stated,
                               request.max_seconds));
  // Set at the first frame: raw streams (MP3, ADTS, FLAC) state their rate
  // and channels in the frames, not the container.
  std::uint64_t most = request.max_frames;
  auto ctx = OpenDecoder(par->codec_id, par, 0, 0);
  if (!ctx) return std::unexpected(ctx.error());
  (*ctx)->pkt_timebase = st->time_base;

  DecodedAudio out;
  out.header.container = std::string(container);
  std::vector<float>* mono = request.count_only ? nullptr : &out.mono;
  PacketPtr packet(av_packet_alloc());
  FramePtr frame(av_frame_alloc());
  if (!packet || !frame) return Refused("out of memory for the audio decode");
  bool format_seen = false;
  auto drain = [&]() -> std::expected<void, std::string> {
    for (;;) {
      int rc = avcodec_receive_frame(ctx->get(), frame.get());
      if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return {};
      if (rc < 0) return Refused(std::format("the audio does not decode: {}", AvError(rc)));
      if (!format_seen) {
        if (std::cmp_less(frame->sample_rate, kLeastAudioRate) ||
            std::cmp_greater(frame->sample_rate, kMostAudioRate) ||
            frame->ch_layout.nb_channels <= 0 || frame->ch_layout.nb_channels > 255)
          return Refused(std::format("the audio's {} Hz, {} channels are outside what is decoded",
                                     frame->sample_rate, frame->ch_layout.nb_channels));
        out.header.rate = static_cast<std::uint32_t>(frame->sample_rate);
        out.header.channels = static_cast<std::uint16_t>(frame->ch_layout.nb_channels);
        if (request.max_seconds > 0) {
          const auto by_time =
              static_cast<std::uint64_t>(std::ceil(request.max_seconds * frame->sample_rate));
          most = most == 0 ? by_time : std::min(most, by_time);
        }
        const auto f = static_cast<AVSampleFormat>(frame->format);
        out.header.bits = static_cast<std::uint16_t>(av_get_bytes_per_sample(f) * 8);
        const AVSampleFormat p = av_get_packed_sample_fmt(f);
        out.header.floating = p == AV_SAMPLE_FMT_FLT || p == AV_SAMPLE_FMT_DBL;
        format_seen = true;
      }
      if (std::cmp_not_equal(frame->sample_rate, out.header.rate) ||
          std::cmp_not_equal(frame->ch_layout.nb_channels, out.header.channels))
        return Refused("the audio changes its rate or channels mid-stream");
      out.header.frames += static_cast<std::uint64_t>(frame->nb_samples);
      if (most != 0 && out.header.frames > most) {
        if (request.frame_limit_hit) *request.frame_limit_hit = true;
        return Refused(std::format("the audio decodes to more than its bound of {} samples", most));
      }
      if (auto put = AppendMono(frame.get(), mono); !put) return put;
      av_frame_unref(frame.get());
    }
  };
  for (;;) {
    if (Stop(request.cancelled)) return Refused("cancelled");
    int rc = av_read_frame(fmt, packet.get());
    if (rc == AVERROR_EOF) break;
    if (rc < 0) return Refused(std::format("the audio does not read: {}", AvError(rc)));
    if (packet->stream_index == index) {
      rc = avcodec_send_packet(ctx->get(), packet.get());
      av_packet_unref(packet.get());
      if (rc < 0) return Refused(std::format("the audio does not decode: {}", AvError(rc)));
      if (auto d = drain(); !d) return std::unexpected(d.error());
    } else {
      av_packet_unref(packet.get());
    }
  }
  avcodec_send_packet(ctx->get(), nullptr);
  if (auto d = drain(); !d) return std::unexpected(d.error());
  if (out.header.frames == 0) return Refused("the audio holds no samples");
  return out;
}

std::string_view SniffVideo(std::span<const std::uint8_t> b) noexcept {
  auto at = [&](std::size_t offset, const char* tag) {
    const std::size_t n = std::strlen(tag);
    return b.size() >= offset + n && std::memcmp(b.data() + offset, tag, n) == 0;
  };
  // ISO-BMFF and QuickTime: a file-type box, or QuickTime's older first boxes.
  if (at(4, "ftyp") || at(4, "moov") || at(4, "mdat") || at(4, "wide") || at(4, "free"))
    return "mp4";
  if (b.size() >= 4 && b[0] == 0x1A && b[1] == 0x45 && b[2] == 0xDF && b[3] == 0xA3)
    return "matroska";
  return {};
}

std::uint64_t VideoDecodePeakBytes(std::uint32_t width, std::uint32_t height) noexcept {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t w_pad = 0;
  std::uint64_t h_pad = 0;
  std::uint64_t coded = 0;
  std::uint64_t frame_bytes = 0;
  std::uint64_t held_bytes = 0;
  std::uint64_t sum = 0;
  if (__builtin_add_overflow(std::uint64_t{width}, (2 * kCodedSlack) + kStrideSlack, &w_pad) ||
      __builtin_add_overflow(std::uint64_t{height}, 2 * kCodedSlack, &h_pad) ||
      __builtin_mul_overflow(w_pad, h_pad, &coded) ||
      __builtin_mul_overflow(coded, kMostFrameBytesAPixel, &frame_bytes) ||
      __builtin_mul_overflow(frame_bytes, kVideoHeldFrames, &held_bytes) ||
      __builtin_add_overflow(held_bytes, kStillStateBytes, &sum)) {
    return kMax;
  }
  return sum;
}

std::expected<VideoHeader, std::string> InspectVideo(std::span<const std::uint8_t> bytes,
                                                     const VideoInspect& request) {
  Quiet();
  VideoHeader out;
  out.container = std::string(SniffVideo(bytes));
  const char* demuxer = VideoDemuxer(out.container);
  if (demuxer == nullptr) return Refused("the video's container is not one this build reads");
  if (Stop(request.cancelled)) return Refused("cancelled");
  Demux demux;
  // A video's item tables (an MP4 'meta' box with a thumbnail or Exif item)
  // hold no tiles: at most the extra items a still may carry.
  if (auto opened = demux.Open(bytes, demuxer, request.cancelled, kMostExtraItems); !opened)
    return std::unexpected(opened.error());
  AVFormatContext* fmt = demux.get();
  auto index = VideoStream(fmt, out.container);
  if (!index) return std::unexpected(index.error());
  AVStream* st = fmt->streams[*index];
  const AVCodecParameters* par = st->codecpar;
  out.codec = avcodec_get_name(par->codec_id);
  if (par->width <= 0 || par->height <= 0 || par->width > 65536 || par->height > 65536)
    return Refused(std::format("the video states a {} x {} picture", par->width, par->height));
  if (request.max_pixels != 0 && std::uint64_t{static_cast<std::uint32_t>(par->width)} *
                                         static_cast<std::uint32_t>(par->height) >
                                     request.max_pixels)
    return Refused(std::format("the video's {} x {} frames pass the bound of {} pixels", par->width,
                               par->height, request.max_pixels));
  out.stated_width = static_cast<std::uint32_t>(par->width);
  out.stated_height = static_cast<std::uint32_t>(par->height);
  for (unsigned i = 0; i < fmt->nb_streams; ++i)
    if (std::cmp_not_equal(i, *index)) fmt->streams[i]->discard = AVDISCARD_ALL;
  // The first frame's decode is charged before the decoder opens (at a
  // whole decode's peak of the stated size, its bound below), held until
  // this returns.
  std::shared_ptr<void> held;
  if (request.hold != nullptr && *request.hold) {
    held = (*request.hold)(VideoDecodePeakBytes(out.stated_width, out.stated_height));
    if (held == nullptr)
      return Refused("the memory for decoding the video's first frame is not free");
  }
  // The frames' size is the first decoded frame's, cropped as the
  // bitstream's own cropping states it (H.264's SPS frame cropping, HEVC's
  // conformance window), as PyAV's frames have it: a container's stated
  // size may be the coded one (1088 rows for 1080) or another. A frame
  // larger than the stated size (plus a coding unit's alignment) is
  // refused by the decoder's bound before it allocates.
  auto ctx = OpenDecoder(par->codec_id, par, static_cast<std::uint64_t>(par->width) + kCodedSlack,
                         static_cast<std::uint64_t>(par->height) + kCodedSlack, 1, /*crop=*/true);
  if (!ctx) return std::unexpected(ctx.error());
  (*ctx)->pkt_timebase = st->time_base;
  FramePtr frame(av_frame_alloc());
  PacketPtr packet(av_packet_alloc());
  if (!packet || !frame) return Refused("out of memory for a packet");
  bool sized = false;
  const auto take_frame = [&]() -> std::expected<void, std::string> {
    if (sized) return {};
    const int rc = avcodec_receive_frame(ctx->get(), frame.get());
    if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return {};
    if (rc < 0) return Refused(std::format("the video does not decode: {}", AvError(rc)));
    if (frame->width <= 0 || frame->height <= 0)
      return Refused("the video's first frame has no picture");
    out.width = static_cast<std::uint32_t>(frame->width);
    out.height = static_cast<std::uint32_t>(frame->height);
    sized = true;
    av_frame_unref(frame.get());
    return {};
  };
  // The stream's rate as its container states it (PyAV's average_rate,
  // without find_stream_info's estimate), or, where it states none (a
  // MediaRecorder WebM without DefaultDuration), the packets' own
  // timestamps: (packets - 1) frame intervals over the span from the first
  // presentation time to the last (the frames' mean interval; the stated
  // rate exactly for a constant-rate stream).
  const AVRational rate = st->avg_frame_rate;
  const bool rate_stated =
      rate.num > 0 && rate.den > 0 && std::isfinite(av_q2d(rate)) && av_q2d(rate) > 0;
  const bool count_stated = st->nb_frames > 0;
  if (count_stated) out.frames = static_cast<std::uint64_t>(st->nb_frames);
  out.frames_counted = !count_stated;
  std::uint64_t packets = 0;
  std::int64_t first_pts = AV_NOPTS_VALUE;
  std::int64_t last_pts = AV_NOPTS_VALUE;
  // The packets' intervals in decode order (dts, else pts): a rate taken
  // from timestamps needs them constant.
  std::int64_t prev_ts = AV_NOPTS_VALUE;
  std::int64_t min_step = 0;
  std::int64_t max_step = 0;
  bool steps_seen = false;
  bool steps_ordered = true;
  for (;;) {
    // Every packet is read only where the container states no count or no
    // rate; otherwise only until the first frame decodes.
    if (sized && count_stated && rate_stated) break;
    if (Stop(request.cancelled)) return Refused("cancelled");
    const int rc = av_read_frame(fmt, packet.get());
    if (rc == AVERROR_EOF) break;
    if (rc < 0) return Refused(std::format("the video does not read: {}", AvError(rc)));
    if (packet->stream_index != *index) {
      av_packet_unref(packet.get());
      continue;
    }
    ++packets;
    const std::int64_t pts = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
    if (pts != AV_NOPTS_VALUE) {
      if (first_pts == AV_NOPTS_VALUE || pts < first_pts) first_pts = pts;
      if (last_pts == AV_NOPTS_VALUE || pts > last_pts) last_pts = pts;
    }
    const std::int64_t ts = packet->dts != AV_NOPTS_VALUE ? packet->dts : packet->pts;
    if (ts != AV_NOPTS_VALUE) {
      if (prev_ts != AV_NOPTS_VALUE) {
        std::int64_t step = 0;
        // A crafted container's timestamps may be far apart: an overflow is
        // no constant rate.
        if (__builtin_sub_overflow(ts, prev_ts, &step) || step <= 0) steps_ordered = false;
        min_step = steps_seen ? std::min(min_step, step) : step;
        max_step = steps_seen ? std::max(max_step, step) : step;
        steps_seen = true;
      }
      prev_ts = ts;
    }
    if (!sized) {
      const int sent = avcodec_send_packet(ctx->get(), packet.get());
      if (sent < 0) {
        av_packet_unref(packet.get());
        return Refused(std::format("the video does not decode: {}", AvError(sent)));
      }
      if (auto got = take_frame(); !got) {
        av_packet_unref(packet.get());
        return std::unexpected(got.error());
      }
    }
    av_packet_unref(packet.get());
    if (!count_stated && request.max_frames != 0 && packets > request.max_frames) break;
  }
  if (!sized) {
    avcodec_send_packet(ctx->get(), nullptr);
    if (auto got = take_frame(); !got) return std::unexpected(got.error());
  }
  if (!sized) return Refused("the video holds no frames");
  if (!count_stated) out.frames = packets;
  if (out.frames == 0) return Refused("the video holds no frames");
  if (request.max_frames != 0 && out.frames > request.max_frames)
    return Refused(
        std::format("the video holds more than its bound of {} frames", request.max_frames));
  if (rate_stated) {
    out.fps = av_q2d(rate);
  } else {
    const AVRational tb = st->time_base;
    std::int64_t pts_span = 0;
    if (packets < 2 || first_pts == AV_NOPTS_VALUE || last_pts <= first_pts || tb.num <= 0 ||
        tb.den <= 0 || __builtin_sub_overflow(last_pts, first_pts, &pts_span))
      return Refused("the video states no frame rate, and its timestamps give none");
    const double span = static_cast<double>(pts_span) * av_q2d(tb);
    out.fps = static_cast<double>(packets - 1) / span;
    if (!std::isfinite(out.fps) || out.fps <= 0)
      return Refused("the video states no frame rate, and its timestamps give none");
    // Only a constant rate: every interval within 10% of the mean (room
    // for a millisecond time base's rounding up to 60 fps, 16/17 ms). A
    // variable-rate stream gets no rate from PyAV either (its average_rate
    // is 0/0: docs/experiments/m35-p5-video/vfr.json), and a mean would
    // label its frames' MM:SS away from their times: refused.
    // (Matroska states no dts, so a B-frame stream's pts out of decode
    // order is refused here too: fails closed.)
    const double mean_step = static_cast<double>(pts_span) / static_cast<double>(packets - 1);
    if (!steps_seen || !steps_ordered || static_cast<double>(min_step) < 0.9 * mean_step ||
        static_cast<double>(max_step) > 1.1 * mean_step)
      return Refused(
          "the video states no frame rate, and its timestamps are not at a constant rate");
    out.fps_from_timestamps = true;
  }
  out.duration_seconds = static_cast<double>(out.frames) / out.fps;
  return out;
}

namespace {
// A 4:2:0 or 4:2:2 frame whose subsampled axis is odd.
bool OddSubsampled(const AVFrame* f) {
  const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(f->format));
  return d != nullptr && ((d->log2_chroma_w == 1 && (f->width & 1) != 0) ||
                          (d->log2_chroma_h == 1 && (f->height & 1) != 0));
}
}  // namespace

std::expected<std::vector<RgbImage>, std::string> DecodeVideoFrames(
    std::span<const std::uint8_t> bytes, const VideoRequest& request) {
  Quiet();
  if (request.indices.empty()) return std::vector<RgbImage>{};
  if (request.width == 0 || request.height == 0)
    return Refused("a video decode needs the header's size");
  for (std::size_t i = 1; i < request.indices.size(); ++i)
    if (request.indices[i] <= request.indices[i - 1])
      return Refused("a video's sampled frames are not ascending");
  const std::string_view container = SniffVideo(bytes);
  const char* demuxer = VideoDemuxer(container);
  if (demuxer == nullptr) return Refused("the video's container is not one this build reads");
  Demux demux;
  if (auto opened = demux.Open(bytes, demuxer, request.cancelled, kMostExtraItems); !opened)
    return std::unexpected(opened.error());
  AVFormatContext* fmt = demux.get();
  auto index = VideoStream(fmt, container);
  if (!index) return std::unexpected(index.error());
  const AVStream* st = fmt->streams[*index];
  // Every other stream's packets are discarded by the demuxer.
  for (unsigned i = 0; i < fmt->nb_streams; ++i)
    if (std::cmp_not_equal(i, *index)) fmt->streams[i]->discard = AVDISCARD_ALL;
  // The bound is the coded size: per axis the larger of the frames' and the
  // stated size (InspectVideo's), plus the codec's alignment.
  const std::uint64_t bound_w = std::max(request.width, request.stated_width);
  const std::uint64_t bound_h = std::max(request.height, request.stated_height);
  auto ctx = OpenDecoder(st->codecpar->codec_id, st->codecpar, bound_w + kCodedSlack,
                         bound_h + kCodedSlack, kVideoThreads, /*crop=*/true);
  if (!ctx) return std::unexpected(ctx.error());
  (*ctx)->pkt_timebase = st->time_base;
  std::vector<RgbImage> out;
  if (request.sink == nullptr) out.reserve(request.indices.size());
  PacketPtr packet(av_packet_alloc());
  FramePtr frame(av_frame_alloc());
  if (!packet || !frame) return Refused("out of memory for the video decode");
  std::uint64_t ordinal = 0;
  std::size_t next = 0;
  const std::uint64_t last = request.indices.back();
  auto drain = [&]() -> std::expected<void, std::string> {
    for (;;) {
      if (next == request.indices.size()) return {};
      const int rc = avcodec_receive_frame(ctx->get(), frame.get());
      if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return {};
      if (rc < 0) return Refused(std::format("the video does not decode: {}", AvError(rc)));
      if (std::cmp_not_equal(frame->width, request.width) ||
          std::cmp_not_equal(frame->height, request.height))
        return Refused("the video changes its picture size mid-stream");
      if (ordinal == request.indices[next]) {
        RgbImage image{.width = request.width, .height = request.height};
        image.rgb.resize(std::size_t{request.width} * request.height * 3);
        // Chroma as swscale's rgb24 converts it (PyAV's to_ndarray):
        // replicated, or stretched for a subsampled odd size. On P5's clips
        // that is 1.5 to 5 dB closer to the source frames than sited
        // bilinear (docs/experiments/m35-p5-video, G2).
        if (auto put = ToRgb(frame.get(), image, 0, 0,
                             OddSubsampled(frame.get()) ? Upsampling::kScaled : Upsampling::kBlock);
            !put)
          return std::unexpected(put.error());
        if (request.sink != nullptr) {
          if (auto taken = (*request.sink)(next, std::move(image)); !taken)
            return std::unexpected(taken.error());
        } else {
          out.push_back(std::move(image));
        }
        ++next;
      }
      ++ordinal;
      av_frame_unref(frame.get());
    }
  };
  while (next < request.indices.size()) {
    if (Stop(request.cancelled)) return Refused("cancelled");
    const int rc = av_read_frame(fmt, packet.get());
    if (rc == AVERROR_EOF) break;
    if (rc < 0) return Refused(std::format("the video does not read: {}", AvError(rc)));
    if (packet->stream_index == *index) {
      const int sent = avcodec_send_packet(ctx->get(), packet.get());
      av_packet_unref(packet.get());
      if (sent < 0) return Refused(std::format("the video does not decode: {}", AvError(sent)));
      if (auto d = drain(); !d) return std::unexpected(d.error());
    } else {
      av_packet_unref(packet.get());
    }
  }
  if (next < request.indices.size()) {
    avcodec_send_packet(ctx->get(), nullptr);
    if (auto d = drain(); !d) return std::unexpected(d.error());
  }
  if (next < request.indices.size())
    return Refused(
        std::format("the video ends at frame {}, before its sampled frame {}", ordinal, last));
  return out;
}

}  // namespace llmp::chat::media
