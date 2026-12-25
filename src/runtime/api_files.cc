// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/api_files.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <ranges>
#include <set>

#include "base/json.h"
#include "base/media.h"
#include "chat/media_intake.h"
#include "runtime/api_server_internal.h"
#include "runtime/pdf_extract.h"

namespace llmp::runtime::api {
namespace {
using namespace std::string_view_literals;
using base::json::Value;
using detail::Quoted;
using server_detail::Refusal;
auto Fail(int status, std::string message) {
  return std::unexpected(Refusal(status, std::move(message)));
}
std::string_view Field(Value v, std::string_view key) {
  auto f = v.find(key);
  return f ? f->string() : ""sv;
}
std::string Id(std::string prefix) { return prefix + server_detail::RequestId().substr(9); }
std::string Nullable(const std::string& id) { return id.empty() ? "null" : Quoted(id); }
struct File {
  std::string id, scope, purpose, name, mime;
  std::int64_t created = std::time(nullptr);
  bool generated = false;
  std::size_t bytes = 0;
  http::Fd fd;
  std::string Json() const {
    return std::format(
        R"({{"id":{},"object":"file","bytes":{},"created_at":{},"filename":{},"purpose":{},"status":"processed"}})",
        Quoted(id), bytes, created, Quoted(name), Quoted(purpose));
  }
  std::expected<Upload, Error> Read(RequestMemory& memory, MemoryCharge& charge, bool media) const {
    if (media && purpose.starts_with("batch"))
      return Fail(400, "batch file_id cannot be used as media");
    const auto cost = bytes * (media ? 4U : 1U) + name.size() + mime.size() + 128;
    if (!charge.Add(memory, cost)) return std::unexpected(MemoryRefusal(memory, cost, "file_id"));
    Upload out{name, mime, std::string(bytes, '\0')};
    for (std::size_t n = 0; n < bytes;) {
      auto got = ::pread(fd.get(), out.data.data() + n, bytes - n, static_cast<off_t>(n));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) return Fail(500, "file read failed");
      n += static_cast<std::size_t>(got);
    }
    return out;
  }
};
struct Part {
  std::string_view name, mime, data;
};
std::string_view Trim(std::string_view v) {
  while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1);
  return v;
}
std::string_view Param(std::string_view h, std::string_view key) {
  while (h.contains(';')) {
    h.remove_prefix(h.find(';') + 1);
    bool quoted = false;
    std::size_t end = 0;
    for (; end < h.size(); ++end) {
      if (quoted && h[end] == '\\' && end + 1 < h.size())
        ++end;
      else if (h[end] == '"')
        quoted = !quoted;
      else if (!quoted && h[end] == ';')
        break;
    }
    auto p = Trim(h.substr(0, end));
    h.remove_prefix(end);
    if (Trim(p.substr(0, p.find('='))) != key || !p.contains('=')) continue;
    auto v = Trim(p.substr(p.find('=') + 1));
    if (v.starts_with('"')) {
      if (v.size() < 2 || !v.ends_with('"')) return {};
      return v.substr(1, v.size() - 2);
    }
    return v;
  }
  return {};
}
std::expected<Part, Error> Multipart(std::string_view type, std::string_view body,
                                     std::string& purpose) {
  auto invalid = Fail(400, "expected multipart file and purpose");
  auto b = Param(type, "boundary");
  if (b.empty() || b.size() > 70) return invalid;
  std::string marker = "--" + std::string(b);
  Part file;
  bool seen = false;
  while (body.starts_with(marker)) {
    body.remove_prefix(marker.size());
    if (body == "--" || body == "--\r\n") {
      if (!seen || purpose.empty()) return invalid;
      return file;
    }
    if (!body.starts_with("\r\n")) return invalid;
    body.remove_prefix(2);
    auto end = body.find("\r\n\r\n");
    if (end == body.npos || end > 16384) return invalid;
    auto headers = body.substr(0, end);
    body.remove_prefix(end + 4);
    std::string_view disposition, mime;
    while (!headers.empty()) {
      auto nl = headers.find("\r\n");
      auto line = headers.substr(0, nl);
      auto colon = line.find(':');
      if (colon == line.npos) return invalid;
      std::string key(line.substr(0, colon));
      for (auto& c : key)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
      auto value = Trim(line.substr(colon + 1));
      if (key == "content-disposition") {
        if (!disposition.empty()) return invalid;
        disposition = value;
      }
      if (key == "content-type") mime = Trim(value.substr(0, value.find(';')));
      if (nl == headers.npos) break;
      headers.remove_prefix(nl + 2);
    }
    if (Trim(disposition.substr(0, disposition.find(';'))) != "form-data") return invalid;
    auto field = Param(disposition, "name");
    std::string delim = "\r\n" + marker;
    std::size_t pos = 0;
    for (;;) {
      pos = body.find(delim, pos);
      if (pos == body.npos) return invalid;
      auto rest = body.substr(pos + delim.size());
      if (rest.starts_with("\r\n") || rest == "--" || rest == "--\r\n") break;
      ++pos;
    }
    auto data = body.substr(0, pos);
    body.remove_prefix(pos + 2);
    if (field == "purpose" && purpose.empty() && !data.empty() && data.size() <= 64 &&
        data.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == data.npos)
      purpose = data;
    else if (field == "file" && !seen) {
      auto name = Param(disposition, "filename");
      if (name.size() > 1024 || mime.size() > 128 || base::json::FirstInvalidUtf8(name) ||
          base::json::FirstInvalidUtf8(mime))
        return invalid;
      file = {name.empty() ? "upload"sv : name, mime, data};
      seen = true;
    } else
      return invalid;
  }
  return invalid;
}
struct Batch {
  std::string id, scope, input, endpoint, metadata = "null", status = "in_progress", output, error;
  std::int64_t created = std::time(nullptr), finished = 0;
  std::size_t total = 0, completed = 0, failed = 0, offset = 0;
  std::size_t next_offset = 0;
  std::chrono::milliseconds backoff{20};
  Clock::time_point retry{};
  MemoryCharge charge, custom_charge;
  std::string lines, success, errors, custom;
  bool Done() const { return finished != 0; }
  std::string Json() const {
    return std::format(
        R"({{"object":"batch","id":{},"input_file_id":{},"endpoint":{},"completion_window":"24h","metadata":{},"status":{},"created_at":{},"in_progress_at":{},"expires_at":{},"completed_at":{},"cancelled_at":{},"failed_at":{},"request_counts":{{"total":{},"completed":{},"failed":{}}},"output_file_id":{},"error_file_id":{}}})",
        Quoted(id), Quoted(input), Quoted(endpoint), metadata, Quoted(status), created, created,
        created + 86400, status == "completed" ? std::to_string(finished) : "null",
        status == "cancelled" ? std::to_string(finished) : "null",
        status == "failed" ? std::to_string(finished) : "null", total, completed, failed,
        Nullable(output), Nullable(error));
  }
};
std::string_view NextLine(std::string_view lines, std::size_t& offset) {
  auto line = lines.substr(offset);
  auto end = line.find('\n');
  offset += end == line.npos ? line.size() : end + 1;
  return line.substr(0, end);
}
}  // namespace

struct Server::Local {
  // Only the ordinary parser thread mutates the registry. Parsers pin an open descriptor
  // under the registry lock, then read without holding it.
  std::mutex mutex;
  std::vector<std::shared_ptr<File>> files;
  std::size_t used = 0, reserved_slots = 0;
  void Expire(const ServerOptions& options) {
    const std::scoped_lock lock(mutex);
    std::erase_if(files, [&](const auto& f) {
      if (!f->generated || std::time(nullptr) - f->created < options.file_retention.count())
        return false;
      used -= f->bytes;
      return true;
    });
  }
  std::deque<Batch> batches;
  std::shared_ptr<File> Find(std::string_view scope, std::string_view id) {
    const std::scoped_lock lock(mutex);
    for (auto& f : files)
      if (f->scope == scope && f->id == id) return f;
    return {};
  }
  std::expected<std::shared_ptr<File>, Error> Save(const ServerOptions& options,
                                                   const std::string& scope, std::string purpose,
                                                   Part part, MemoryCharge* response = nullptr,
                                                   RequestMemory* memory = nullptr) {
    if (part.data.size() > options.max_file_bytes) return Fail(413, "file too large");
    Expire(options);
    if (files.size() + reserved_slots >= options.max_files ||
        part.data.size() > options.max_files_bytes - used)
      return Fail(507, "file quota exhausted");
    auto f = std::make_shared<File>();
    f->id = Id("file-");
    f->scope = scope;
    f->purpose = std::move(purpose);
    f->name = part.name;
    f->mime = part.mime;
    f->bytes = part.data.size();
    f->generated = response == nullptr;
    if (response) {
      auto bytes = f->Json().capacity();
      if (!response->Add(*memory, bytes))
        return std::unexpected(MemoryRefusal(*memory, bytes, "file metadata"));
    }
    // Unlink immediately, including on crash. Neither public ID nor filename
    // ever participates in filesystem lookup.
    std::error_code ec;
    auto root = options.file_spill_dir;
    if (root.empty()) root = std::filesystem::temp_directory_path(ec);
    if (ec) return Fail(507, "no temporary directory");
    auto dir = (root / "llmp-files-XXXXXX").string();
    if (!::mkdtemp(dir.data())) return Fail(507, "cannot create file directory");
    auto path = std::string(dir) + "/payload";
    f->fd = http::Fd(::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600));
    const bool anonymous = f->fd.valid() && ::unlink(path.c_str()) == 0;
    (void)::rmdir(dir.c_str());
    if (!anonymous) return Fail(507, "cannot create private file");
    while (!part.data.empty()) {
      auto n = ::write(f->fd.get(), part.data.data(), part.data.size());
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return Fail(507, "file storage full");
      part.data.remove_prefix(static_cast<std::size_t>(n));
    }
    const std::scoped_lock lock(mutex);
    used += f->bytes;
    files.push_back(f);
    return f;
  }
};

std::expected<Upload, Error> FileScope::Read(std::string_view id, MemoryCharge& charge) {
  if (id.empty()) return Fail(400, "missing file_id");
  if (!current_ || !*current_)
    return Fail(400, "file_id is not supported without an active file store");
  return (*current_)(id, charge);
}
void Server::BindFiles(Parse& parse) {
  if (!local_) local_ = std::make_shared<Local>();
  parse.files = [local = local_, scope = parse.principal_scope, memory = memory_](
                    std::string_view id, MemoryCharge& charge) -> std::expected<Upload, Error> {
    auto f = local->Find(scope, id);
    if (!f) return Fail(404, "unknown file_id");
    return f->Read(*memory, charge, true);
  };
}
std::expected<chat::MessagePart, Error> ParseVisualPart(const base::json::Value& part,
                                                        const std::string& where, bool video,
                                                        RequestMemory* memory,
                                                        MemoryCharge& charge) {
  const auto field = video ? "video_url" : "image_url";
  auto media = part.find(field);
  auto id = part.find("file_id");
  auto level = part.find("detail");
  std::string_view url;
  if (media && media->is_object()) {
    if (auto nested = media->find("file_id"); nested && !nested->is_null()) {
      if (id && !id->is_null()) return detail::Bad("ambiguous file_id", where);
      id = nested;
    }
    if (auto nested = media->find("detail"); nested && !nested->is_null()) {
      if (level && !level->is_null() &&
          (!level->is_string() || !nested->is_string() || level->string() != nested->string()))
        return detail::Bad("conflicting detail", where);
      level = nested;
    }
    if (auto value = media->find("url"); value && value->is_string()) url = value->string();
  } else if (media && media->is_string())
    url = media->string();
  auto fit = chat::ImageDetail::kAuto;
  if (level && !level->is_null()) {
    const auto value = level->is_string() ? level->string() : std::string_view{};
    if (value == "low")
      fit = chat::ImageDetail::kLow;
    else if (value == "high")
      fit = chat::ImageDetail::kHigh;
    else if (value != "auto") {
      auto path = where;
      if (media && media->is_object() && media->find("detail")) path += std::string(".") + field;
      path += ".detail";
      return detail::Bad(path + " must be auto, low or high", path);
    }
  }
  if (id && !id->is_null()) {
    if (!url.empty() || !id->is_string())
      return detail::Bad("invalid or ambiguous file_id and url", where);
    if (!video) return FileImage(id->string(), charge, fit);
    auto file = FileScope::Read(id->string(), charge);
    if (!file) return std::unexpected(file.error());
    const auto& data = file->data;
    if (data.empty() || data.size() > chat::MediaIntakeBounds{}.max_video_bytes)
      return detail::Bad("invalid video file size", where);
    const auto encoded = (data.size() + 2) / 3 * 4;
    if (memory && !charge.Add(*memory, encoded))
      return std::unexpected(MemoryRefusal(*memory, encoded, "encoded video file"));
    // The serving decoder validates the container from the bytes, as for inline video.
    return chat::VideoPart{.media_type = "video/mp4",
                           .source = base::Base64Encode(
                               {reinterpret_cast<const std::uint8_t*>(data.data()), data.size()}),
                           .detail = fit};
  }
  if (url.empty()) return detail::Bad(where + " requires a url or file_id", where + "." + field);
  const auto bound = url.size() * 3 / 4 + 64;
  if (memory && !charge.Add(*memory, bound))
    return std::unexpected(MemoryRefusal(*memory, bound, "visual content part"));
  const chat::MediaIntakeBounds limits;
  auto parsed =
      chat::ParseMediaSource(url, video ? "video/mp4" : "image/png",
                             video ? limits.max_video_bytes : limits.max_image_bytes, false);
  if (!parsed) return detail::Bad(where + "." + field + ": " + parsed.error(), where + "." + field);
  if (video)
    return chat::VideoPart{
        .media_type = std::move(parsed->media_type), .source = std::string(url), .detail = fit};
  return chat::ImagePart{
      .media_type = std::move(parsed->media_type), .source = std::string(url), .detail = fit};
}

std::expected<chat::ImagePart, Error> FileImage(std::string_view id, MemoryCharge& charge,
                                                chat::ImageDetail detail) {
  auto f = FileScope::Read(id, charge);
  if (!f) return std::unexpected(f.error());
  auto& data = f->data;
  std::string mime;
  if (data.starts_with("\x89PNG\r\n\x1a\n"))
    mime = "image/png";
  else if (data.starts_with("\xff\xd8\xff"))
    mime = "image/jpeg";
  else if (data.starts_with("RIFF") && data.size() >= 12 && data.compare(8, 4, "WEBP") == 0)
    mime = "image/webp";
  else if (data.starts_with("GIF87a") || data.starts_with("GIF89a"))
    mime = "image/gif";
  else
    return Fail(400, "file_id is not an image");
  auto source =
      "data:" + mime + ";base64," +
      base::Base64Encode({reinterpret_cast<const std::uint8_t*>(data.data()), data.size()});
  auto parsed = chat::ParseMediaSource(source, mime, 64ULL << 20, false);
  if (!parsed) return Fail(400, parsed.error());
  return chat::ImagePart{.media_type = mime, .source = std::move(source), .detail = detail};
}
std::expected<std::vector<chat::DocumentPart>, Error> FileDocument(std::string_view id,
                                                                   RequestMemory* memory,
                                                                   MemoryCharge& charge,
                                                                   chat::DocumentFields fields,
                                                                   bool page_images) {
  auto f = FileScope::Read(id, charge);
  if (!f) return std::unexpected(f.error());
  fields.filename = f->filename;
  fields.media_type = f->mime;
  if (f->mime.starts_with("image/") || f->mime.starts_with("audio/") ||
      f->mime.starts_with("video/"))
    return Fail(400, "expected a document file_id");
  if (f->data.starts_with("%PDF-")) fields.media_type = "application/pdf";
  if (chat::IsPdfDocument(fields)) {
    auto pdf = chat::ReadPdfDocument(
        fields, {reinterpret_cast<const std::uint8_t*>(f->data.data()), f->data.size()},
        DerivePdfLimits(memory, f->data.size(), page_images && chat::PdfPageImagesWanted()));
    if (!pdf) return PdfRefusal(pdf.error(), "file_id", "file_id");
    return std::move(*pdf);
  }
  auto text = chat::FrameTextDocument(fields, f->data);
  if (!text) return Fail(400, text.error());
  std::vector<chat::DocumentPart> parts;
  parts.push_back({.text = std::move(*text), .png = {}});
  return parts;
}
namespace {
template <class Range, class Get>
std::expected<std::string, Error> List(const Range& entries, Get get, std::string_view target,
                                       std::string_view scope) {
  std::string_view order = "desc", purpose, after;
  std::size_t limit = 20;
  if (target.contains('?'))
    for (auto item : target.substr(target.find('?') + 1) | std::views::split('&')) {
      std::string_view pair(item);
      auto eq = pair.find('=');
      if (eq == pair.npos) return Fail(400, "invalid query");
      auto key = pair.substr(0, eq), v = pair.substr(eq + 1);
      if (key == "order")
        order = v;
      else if (key == "after")
        after = v;
      else if (key == "purpose")
        purpose = v;
      else if (key == "limit") {
        auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), limit);
        if (ec != std::errc{} || end != v.data() + v.size() || limit == 0 || limit > 10000)
          return Fail(400, "invalid limit");
      }
    }
  if (order != "asc" && order != "desc") return Fail(400, "invalid order");
  bool ready = after.empty(), more = false;
  std::string data, first, last;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& entry = get(entries[order == "asc" ? i : entries.size() - i - 1]);
    if (entry.scope != scope) continue;
    if (!ready) {
      ready = after == entry.id;
      continue;
    }
    if constexpr (requires { entry.purpose; })
      if (!purpose.empty() && entry.purpose != purpose) continue;
    if (!limit) {
      more = true;
      break;
    }
    --limit;
    if (data.empty())
      first = entry.id;
    else
      data += ',';
    last = entry.id;
    data += entry.Json();
  }
  if (!ready) return Fail(400, "invalid after cursor");
  return std::format(R"({{"object":"list","data":[{}],"first_id":{},"last_id":{},"has_more":{}}})",
                     data, Nullable(first), Nullable(last), more);
}
std::expected<Batch, Error> CreateBatch(std::string_view body, const std::string& scope,
                                        RequestMemory& memory, const ServerOptions& options,
                                        auto& local) {
  MemoryCharge scratch;
  auto cost = base::json::ParseWorkingBytes(body);
  if (!scratch.Add(memory, cost)) return std::unexpected(MemoryRefusal(memory, cost, "batch"));
  auto doc = base::json::Parse(body);
  if (!doc || !doc->root().is_object()) return Fail(400, "expected a batch object");
  auto root = doc->root();
  auto endpoint = Field(root, "endpoint");
  if (endpoint != "/v1/chat/completions" && endpoint != "/v1/responses" &&
      endpoint != "/v1/embeddings")
    return Fail(400, "unsupported batch endpoint");
  if (Field(root, "completion_window") != "24h") return Fail(400, "expected completion_window 24h");
  auto input = Field(root, "input_file_id");
  if (input.empty()) return Fail(400, "missing input_file_id");
  auto file = local.Find(scope, input);
  if (!file) return Fail(404, "unknown input_file_id");
  if (file->purpose != "batch") return Fail(400, "input_file_id requires purpose batch");
  Batch b;
  b.id = Id("batch_");
  b.input = input;
  b.endpoint = endpoint;
  b.scope = scope;
  if (auto metadata = root.find("metadata"); metadata && !metadata->is_null()) {
    if (!metadata->is_object() || metadata->size() > 16) return Fail(400, "invalid metadata");
    for (std::size_t i = 0; i < metadata->size(); ++i)
      if (metadata->key(i).size() > 64 || !metadata->member(i).is_string() ||
          metadata->member(i).string().size() > 512)
        return Fail(400, "invalid metadata member");
    b.metadata.clear();
    base::json::AppendValue(*metadata, b.metadata);
  }
  auto upload = file->Read(memory, b.charge, false);
  if (!upload) return std::unexpected(upload.error());
  b.lines = std::move(upload->data);
  b.lines.resize(b.lines.find_last_not_of(" \t\r\n") + 1);
  if (b.lines.empty()) return Fail(400, "empty JSONL input");
  std::set<std::string> ids;
  for (std::size_t offset = 0; offset < b.lines.size();) {
    if (++b.total > options.max_batch_items)
      return Fail(413, std::format("too many batch items at line {}", b.total));
    auto line = NextLine(b.lines, offset);
    MemoryCharge work;
    cost = base::json::ParseWorkingBytes(line);
    if (!work.Add(memory, cost) || !scratch.Add(memory, 128 + line.size()))
      return std::unexpected(MemoryRefusal(memory, cost, "JSONL"));
    auto parsed = base::json::Parse(line);
    if (!parsed) return Fail(400, std::format("invalid JSONL at line {}", b.total));
    auto item = parsed->root();
    auto id = Field(item, "custom_id");
    auto request = item.find("body");
    if (id.empty() || !ids.emplace(id).second || Field(item, "method") != "POST" ||
        Field(item, "url") != endpoint || !request || !request->is_object())
      return Fail(400,
                  std::format("invalid batch item or duplicate custom_id at line {}", b.total));
    std::string encoded;
    base::json::AppendValue(*request, encoded);
    if (encoded.size() > options.intake.max_body)
      return Fail(413, std::format("body too large at line {}", b.total));
  }
  return b;
}
}  // namespace

void Server::QueueLocal(std::unique_ptr<Parse> task) {
  {
    const std::scoped_lock lock(parse_mutex_);
    parse_in_.push_back(std::move(task));
  }
  parse_ready_.notify_one();
}
void Server::LocalRequest(Connection& c, http::Request incoming, MemoryCharge body,
                          std::string principal) {
  if (!local_) local_ = std::make_shared<Local>();
  auto task = std::make_unique<Parse>();
  task->channel = c.channel;
  task->connection = c.id;
  task->body_charge = std::move(body);
  task->local_request = std::move(incoming);
  task->local_work = [this, scope = std::move(principal)](Parse& work) {
    auto& request = *work.local_request;
    auto& local = *local_;
    local.Expire(options_);
    std::string_view path = request.path;
    bool binary = false;
    MemoryCharge response;
    auto handle = [&]() -> std::expected<std::string, Error> {
      if (path == "/v1/files") {
        if (request.method == "GET")
          return List(
              local.files, [](auto& f) -> const File& { return *f; }, request.target, scope);
        std::string purpose;
        auto part = Multipart(*request.Find("content-type"), request.body, purpose);
        if (!part) return std::unexpected(part.error());
        auto saved =
            local.Save(options_, scope, std::move(purpose), *part, &response, memory_.get());
        if (!saved) return std::unexpected(saved.error());
        return (*saved)->Json();
      }
      if (path.starts_with("/v1/files/")) {
        auto id = path.substr(10);
        binary = id.ends_with("/content");
        if (binary) id.remove_suffix(8);
        auto f = local.Find(scope, id);
        if (!f) return Fail(404, "unknown file_id");
        if (request.method == "DELETE") {
          if (binary) return Fail(405, "delete the file by id");
          auto reply = std::format(R"({{"id":{},"object":"file","deleted":true}})", Quoted(id));
          if (!response.Add(*memory_, reply.capacity()))
            return std::unexpected(MemoryRefusal(*memory_, reply.capacity(), "file deletion"));
          const std::scoped_lock lock(local.mutex);
          std::erase(local.files, f);
          local.used -= f->bytes;
          return reply;
        }
        if (!binary) return f->Json();
        auto read = f->Read(*memory_, response, false);
        if (!read) return std::unexpected(read.error());
        return std::move(read->data);
      }
      if (path == "/v1/batches") {
        if (request.method == "GET")
          return List(
              local.batches, [](auto& b) -> const Batch& { return b; }, request.target, scope);
        auto& jobs = local.batches;
        auto old = std::ranges::find_if(
            jobs, [&](const Batch& b) { return b.Done() && b.scope == scope; });
        if (jobs.size() >= options_.max_batches && old == jobs.end())
          return Fail(507, "batch capacity exhausted");
        auto job = CreateBatch(request.body, scope, *memory_, options_, local);
        if (!job) return std::unexpected(job.error());
        if (options_.max_files - local.files.size() - local.reserved_slots < 2)
          return Fail(507, "batch output slots exhausted");
        auto reply = job->Json();
        if (!response.Add(*memory_, reply.capacity()))
          return std::unexpected(MemoryRefusal(*memory_, reply.capacity(), "batch creation"));
        local.reserved_slots += 2;
        if (jobs.size() >= options_.max_batches) {
          jobs.erase(old);
        }
        jobs.push_back(std::move(*job));
        return reply;
      }
      auto id = path.substr(12);
      if (request.method == "POST") {
        if (!id.ends_with("/cancel")) return Fail(404, "unknown batch");
        id.remove_suffix(7);
      }
      for (auto& b : local.batches)
        if (b.scope == scope && b.id == id) {
          if (request.method == "POST") {
            if (b.Done()) return Fail(400, "batch has ended");
            auto previous = std::exchange(b.status, "cancelling");
            auto reply = b.Json();
            if (!response.Add(*memory_, reply.capacity())) {
              b.status = std::move(previous);
              return std::unexpected(
                  MemoryRefusal(*memory_, reply.capacity(), "batch cancellation"));
            }
            return reply;
          }
          return b.Json();
        }
      return Fail(404, "unknown batch");
    };
    auto result = handle();
    if (result && !binary && !response.bytes() && !response.Add(*memory_, result->capacity()))
      result = std::unexpected(MemoryRefusal(*memory_, result->capacity(), "local API response"));
    work.inspection = std::move(result);
    work.inspection_charge = std::move(response);
    work.local_done = [this, binary,
                       kick = path.starts_with("/v1/batches") &&
                              request.method == "POST"](Parse& done) {
      if (kick) batch_due_ = Clock::now();
      auto it = connections_.find(done.connection);
      if (it == connections_.end() || it->second->dead || it->second->channel != done.channel)
        return;
      auto& connection = *it->second;
      auto& reply = *done.inspection;
      if (!reply) {
        Refuse(connection, reply.error());
        return;
      }
      {
        const std::scoped_lock lock(mutex_);
        done.channel->PutHead(200, binary ? "application/octet-stream" : server_detail::kJson,
                              reply->size(), {"X-Content-Type-Options: nosniff"});
        done.channel->body = std::move(*reply);
        done.channel->response = std::move(done.inspection_charge);
        done.channel->PutEnd();
      }
      Flush(connection);
    };
  };
  QueueLocal(std::move(task));
}

// One synthetic connection across all jobs. It has no socket or credentials.
// Its endpoint was allowlisted on submission. It enters the normal parse,
// admission, scheduling and serialization paths with the submitting scope.
void Server::PumpBatch() {
  if (batch_pending_ || !local_) return;
  if (Clock::now() < batch_due_) {
    if (!batch_connection_ || !batch_waiting_) return;
    const std::scoped_lock lock(mutex_);
    if (!batch_connection_->channel->ended) return;
  }
  batch_pending_ = true;
  batch_waiting_ = false;
  batch_due_ = Clock::time_point::max();
  auto task = std::make_unique<Parse>();
  if (batch_connection_) task->channel = batch_connection_->channel;
  task->local_work = [this](Parse& work) { RunBatch(work); };
  QueueLocal(std::move(task));
}
void Server::RunBatch(Parse& task) {
  task.local_done = [this](Parse&) { batch_pending_ = false; };
  auto& jobs = local_->batches;
  auto at = std::ranges::find_if(jobs, [](const Batch& b) { return !b.Done(); });
  if (at == jobs.end()) return;
  // A queued cancellation must not wait behind another job's inference.
  for (auto later = std::next(at); later != jobs.end(); ++later) {
    if (later->Done()) continue;
    if (later->status != "cancelling" && std::time(nullptr) < later->created + 86400) continue;
    later->status = later->status == "cancelling" ? "cancelled" : "expired";
    local_->reserved_slots -= 2;
    later->finished = std::time(nullptr);
    std::string().swap(later->lines);
    later->charge.Reset();
  }
  auto& b = *at;
  auto complete = [&](Clock::time_point due, bool keep = false, bool waiting = false) {
    if (waiting) due = Clock::now() + std::chrono::seconds(b.created + 86400 - std::time(nullptr));
    task.local_done = [this, due, keep, waiting](Parse& done) {
      batch_waiting_ = waiting;
      batch_pending_ = false;
      batch_due_ = std::min(batch_due_, due);
      if (!keep) batch_connection_.reset();
      if (done.local_request) {
        batch_connection_ = std::make_unique<Connection>();
        batch_connection_->id = ++next_id_;
        batch_connection_->body = std::move(done.body_charge);
        batch_connection_->batch_scope = std::move(done.principal_scope);
        OnRequest(*batch_connection_, std::move(*done.local_request));
        WakeIo();
      }
    };
  };
  auto defer = [&](bool keep) {
    ready_.Signal();
    b.retry = Clock::now() + b.backoff;
    b.backoff = std::min(b.backoff * 2, std::chrono::milliseconds(1000));
    complete(b.retry, keep);
  };
  auto finish = [&](std::string status) {
    local_->reserved_slots -= 2;
    auto publish = [&](std::string& data, std::string& id) {
      if (data.empty()) return;
      auto saved = local_->Save(options_, b.scope, "batch_output",
                                {b.id + ".jsonl", "application/jsonl", data});
      if (saved)
        id = (*saved)->id;
      else
        status = "failed";
    };
    publish(b.success, b.output);
    publish(b.errors, b.error);
    b.status = std::move(status);
    b.finished = std::time(nullptr);
    std::string().swap(b.lines);
    std::string().swap(b.success);
    std::string().swap(b.errors);
    std::string().swap(b.custom);
    b.custom_charge.Reset();
    b.charge.Reset();
    complete(Clock::now());
  };
  const bool stop = b.status == "cancelling" || std::time(nullptr) >= b.created + 86400;
  if (!stop && Clock::now() < b.retry) {
    complete(b.retry, task.channel != nullptr);
    return;
  }
  if (auto channel = task.channel) {
    int status = 0;
    std::size_t size = 0;
    {
      const std::scoped_lock lock(mutex_);
      if (!channel->ended) {
        if (!stop) {
          complete({}, true, true);
          return;
        }
        CancelChannelLocked(channel);
      } else {
        status = channel->response_status;
        size = channel->body.empty() ? channel->out.size() : channel->body.size();
      }
    }
    // Both statuses carry x-should-retry on the interactive route.
    if (status == 429 || status == 503) {
      if (!stop) {
        defer(false);
        return;
      }
    } else if (status) {
      bool ok = status == 200;
      auto& dest = ok ? b.success : b.errors;
      auto cost = size + b.custom.size() + 512;
      if (cost - 512 > options_.max_file_bytes || cost * 2 > memory_->capacity()) {
        finish("failed");
        return;
      }
      MemoryCharge scratch;
      if (!scratch.Add(*memory_, cost * 2)) {
        if (std::time(nullptr) >= b.created + 86400)
          finish("expired");
        else
          defer(true);
        return;
      }
      std::string result;
      server_detail::OutputQueue out;
      {
        const std::scoped_lock lock(mutex_);
        result = std::move(channel->body);
        out = std::move(channel->out);
      }
      auto flat = result.empty() ? out.Flatten() : std::string{};
      std::string_view payload = result.empty() ? flat : result;
      auto row = std::format(
          R"({{"id":{},"custom_id":{},"response":{{"status_code":{},"request_id":{},"body":{}}},"error":null}})",
          Quoted(Id("batch_req_")), b.custom, status, Quoted(channel->id),
          payload.empty() ? "null"sv : payload);
      row += '\n';
      if (row.size() > options_.max_file_bytes - dest.size()) {
        finish("failed");
        return;
      }
      if (!b.charge.Add(*memory_, row.size())) {
        {
          const std::scoped_lock lock(mutex_);
          channel->body = std::move(result);
          channel->out = std::move(out);
        }
        if (std::time(nullptr) >= b.created + 86400)
          finish("expired");
        else
          defer(true);
        return;
      }
      dest += row;
      if (ok)
        ++b.completed;
      else
        ++b.failed;
      b.offset = b.next_offset;
      b.backoff = std::chrono::milliseconds(20);
      std::string().swap(b.custom);
      b.custom_charge.Reset();
    }
  }
  if (stop || b.offset == b.lines.size()) {
    finish(!stop ? "completed" : b.status == "cancelling" ? "cancelled" : "expired");
    return;
  }
  b.next_offset = b.offset;
  auto line = NextLine(b.lines, b.next_offset);
  MemoryCharge work;
  if (!work.Add(*memory_, base::json::ParseWorkingBytes(line)) ||
      !task.body_charge.Add(*memory_, line.size() * 2 + 256)) {
    defer(false);
    return;
  }
  auto doc = base::json::Parse(line);
  if (!doc) {
    finish("failed");
    return;
  }
  std::string().swap(b.custom);
  b.custom_charge.Reset();
  if (!b.custom_charge.Add(*memory_, line.size() + 32)) {
    defer(false);
    return;
  }
  // The custom ID lives through inference, independently of the parse.
  b.custom = Quoted(Field(doc->root(), "custom_id"));
  http::Request req;
  req.path = b.endpoint;
  req.target = b.endpoint;
  req.method = "POST";
  req.headers.push_back({"content-type", "application/json"});
  base::json::AppendValue(*doc->root().find("body"), req.body);
  req.body_bytes = req.body.size();
  if (req.body_bytes > options_.intake.max_body) {
    finish("failed");
    return;
  }
  task.principal_scope = b.scope;
  task.local_request = std::move(req);
  complete({}, false, true);
}
}  // namespace llmp::runtime::api
