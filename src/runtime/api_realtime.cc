// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "base/json.h"
#include "base/media.h"
#include "chat/media_decode.h"
#include "runtime/api_server_internal.h"

namespace llmp::runtime::api {
namespace {
using base::json::Value;
using detail::Quoted;
using server_detail::RequestId;

std::string JsonValue(Value value) {
  std::string out;
  base::json::AppendValue(value, out);
  return out;
}
std::string_view Field(Value value, std::string_view key) {
  auto v = value.find(key);
  return v ? v->string() : std::string_view{};
}
std::string Event(std::string_view type, const std::string& fields = {}) {
  return R"({"event_id":)" + Quoted("evt_" + RequestId().substr(9)) + R"(,"type":)" + Quoted(type) +
         fields + "}";
}
std::string Failure(std::string_view code, std::string_view message, std::string_view event = {}) {
  return Event("error", R"(,"error":{"type":"invalid_request_error","code":)" + Quoted(code) +
                            R"(,"message":)" + Quoted(message) + R"(,"event_id":)" +
                            (event.empty() ? "null" : Quoted(event)) + "}");
}
std::string Done(std::string_view id, std::string_view status, std::uint32_t input = 0,
                 std::uint32_t output = 0, const std::string& items = {}) {
  return Event("response.done",
               R"(,"response":{"object":"realtime.response","id":)" + Quoted(id) + R"(,"status":)" +
                   Quoted(status) +
                   (status == "incomplete"
                        ? R"(,"status_details":{"type":"incomplete","reason":"max_output_tokens"})"
                        : "") +
                   R"(,"output":[)" + items + R"(],"usage":{"input_tokens":)" +
                   std::to_string(input) + R"(,"output_tokens":)" + std::to_string(output) +
                   R"(,"total_tokens":)" + std::to_string(std::uint64_t{input} + output) + "}}");
}
std::string ChatMessageJson(std::string_view role, std::string_view text) {
  return R"({"role":)" + Quoted(role) + R"(,"content":)" + Quoted(text) + "}";
}
bool UpdateVad(RealtimeSettings& settings, Value fields) {
  if (fields.is_null()) {
    settings.vad.reset();
    return true;
  }
  if (!fields.is_object() ||
      ((!settings.vad || fields.find("type")) && Field(fields, "type") != "server_vad"))
    return false;
  if (!settings.vad) settings.vad.emplace();
  auto& v = *settings.vad;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto key = fields.key(i);
    auto x = fields.member(i);
    if (key == "type") continue;
    if (key == "threshold" && x.float64().value_or(-1) >= 0 && *x.float64() <= 1)
      v.threshold = *x.float64();
    else if (key == "prefix_padding_ms" && x.uint64() && *x.uint64() <= UINT32_MAX)
      v.prefix_padding_ms = static_cast<std::uint32_t>(*x.uint64());
    else if (key == "silence_duration_ms" && x.uint64() && *x.uint64() <= UINT32_MAX)
      v.silence_duration_ms = static_cast<std::uint32_t>(*x.uint64());
    else if (key == "create_response" && x.is_bool())
      v.create_response = x.boolean();
    else if (key == "interrupt_response" && x.is_bool())
      v.interrupt_response = x.boolean();
    else
      return false;
  }
  return true;
}
bool Update(RealtimeSettings& s, Value fields, bool session = false) {
  if (!fields.is_object()) return false;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto key = fields.key(i);
    auto v = fields.member(i);
    if (key == "modalities") {
      if (!v.is_array() || v.size() == 0 || v.size() > 2) return false;
      for (std::size_t j = 0; j < v.size(); ++j)
        if ((v.at(j).string() != "text" && v.at(j).string() != "audio") ||
            (j && v.at(j).string() == v.at(0).string()))
          return false;
      s.modalities = JsonValue(v);
    } else if (key == "instructions" && v.is_string()) {
      s.instructions = v.string();
    } else if (key == "voice" && !v.string().empty()) {
      s.voice = v.string();
    } else if (key == "tools" && v.is_array()) {
      for (std::size_t j = 0; j < v.size(); ++j) {
        auto tool = v.at(j);
        auto description = tool.find("description");
        auto parameters = tool.find("parameters");
        if (Field(tool, "type") != "function" || Field(tool, "name").empty() ||
            (description && !description->is_string()) || !parameters || !parameters->is_object())
          return false;
      }
      s.tools = JsonValue(v);
    } else if (key == "tool_choice" &&
               (v.string() == "auto" || v.string() == "none" || v.string() == "required" ||
                (Field(v, "type") == "function" && !Field(v, "name").empty()))) {
      s.choice = JsonValue(v);
    } else if (key == "temperature" && v.float64().value_or(-1) >= 0.6 &&
               v.float64().value_or(2) <= 1.2) {
      s.temperature = v.number();
    } else if ((key == "max_response_output_tokens" || key == "max_output_tokens") &&
               (v.string() == "inf" ||
                (v.uint64().value_or(0) > 0 && v.uint64().value_or(0) <= 4096))) {
      s.limit = JsonValue(v);
    } else if (key == "input_audio_format" &&
               (v.string() == "pcm16" || v.string() == "wav" ||
                (chat::media::Available() &&
                 (v.string() == "mp3" ||
                  (!SpeechMime(v.string()).empty() && v.string() != "pcm"))))) {
      s.input_format = v.string();
    } else if ((key == "output_audio_format" && v.string() == "pcm16") ||
               (key == "turn_detection" && (session ? UpdateVad(s, v) : v.is_null())) ||
               (key == "input_audio_transcription" && v.is_null())) {
      continue;
    } else {
      return false;
    }
  }
  return !s.vad || s.input_format == "pcm16";
}
}  // namespace

std::string RealtimeTurn::ErrorEvent(const Error& error) {
  return Failure(error.code.empty() ? error.type : error.code, error.message);
}
std::string RealtimeTurn::Failed(std::string_view id) { return Done(id, "failed"); }
std::string RealtimeTurn::AudioDelta(std::span<const std::uint8_t> bytes) const {
  return Event(beta ? "response.audio.delta" : "response.output_audio.delta",
               audio_part + R"(,"delta":)" + Quoted(base::Base64Encode(bytes)));
}
std::string RealtimeSession::History() const {
  std::string out;
  for (std::size_t i = 0; i < history.size();) {
    if (!out.empty()) out += ",";
    const auto& response = history[i].response;
    if (response.empty()) {
      out += history[i++].message;
      continue;
    }
    std::string_view content = R"("")";
    std::string calls;
    do {
      const auto& item = history[i++];
      if (item.call.empty()) {
        content = item.message;
      } else {
        if (!calls.empty()) calls += ",";
        calls += item.message;
      }
    } while (i < history.size() && history[i].response == response);
    out += R"({"role":"assistant","content":)";
    out += content;
    if (!calls.empty()) out += R"(,"tool_calls":[)" + calls + "]";
    out += "}";
  }
  return out;
}

std::string RealtimeSession::SessionEvent(std::string_view type) const {
  auto json = settings.Json();
  json.insert(1, R"("object":"realtime.session","id":)" + Quoted(id) + R"(,"model":)" +
                     Quoted(model) + ",");
  return Event(type, R"(,"session":)" + json);
}

std::string RealtimeSettings::Json() const {
  std::string detection = "null";
  if (vad)
    detection = std::format(
        R"({{"type":"server_vad","threshold":{},"prefix_padding_ms":{},"silence_duration_ms":{},"create_response":{},"interrupt_response":{}}})",
        vad->threshold, vad->prefix_padding_ms, vad->silence_duration_ms, vad->create_response,
        vad->interrupt_response);
  return R"({"modalities":)" + modalities + R"(,"instructions":)" + Quoted(instructions) +
         R"(,"voice":)" + Quoted(voice) + R"(,"tools":)" + tools + R"(,"tool_choice":)" + choice +
         R"(,"temperature":)" + temperature + R"(,"max_response_output_tokens":)" + limit +
         R"(,"input_audio_format":)" + Quoted(input_format) +
         R"(,"output_audio_format":"pcm16","turn_detection":)" + detection + "}";
}
std::string RealtimeSettings::Chat(std::string_view model, std::string_view history) const {
  std::string body = R"({"model":)" + Quoted(model) + R"(,"messages":[)";
  if (!instructions.empty())
    body += ChatMessageJson("system", instructions) + (history.empty() ? "" : ",");
  body += history;
  body += R"(],"temperature":)" + temperature;
  if (limit != R"("inf")") body += R"(,"max_tokens":)" + limit;
  if (tools != "[]") {
    body += R"(,"tools":[)";
    auto doc = base::json::Parse(tools);
    for (std::size_t i = 0; i < doc->root().size(); ++i) {
      auto tool = doc->root().at(i);
      auto parameters = tool.find("parameters");
      if (!parameters) return {};
      if (i) body += ",";
      body += R"({"type":"function","function":{"name":)" + Quoted(Field(tool, "name")) +
              R"(,"description":)" + Quoted(Field(tool, "description")) + R"(,"parameters":)" +
              JsonValue(*parameters) + "}}";
    }
    body += "]";
  }
  if (choice.front() == '{')
    body += R"(,"tool_choice":{"type":"function","function":{"name":)" +
            Quoted(Field(base::json::Parse(choice)->root(), "name")) + "}}";
  else if (choice != R"("auto")")
    body += R"(,"tool_choice":)" + choice;
  return body + "}";
}

// Only the socket thread mutates session state. The driver owns a snapshot
// and hands back the completed turn with the channel's final frame.
void Server::DrainVad(Connection& c) {
  auto& rt = *c.ws->realtime;
  if (c.channel || !rt.incoming.empty()) return;
  const bool superseded = rt.settings.vad && rt.settings.vad->interrupt_response &&
                          (!rt.speech_id.empty() || !rt.segments.empty());
  if (std::exchange(rt.auto_create, false) && !superseded) {
    RealtimeInput(c, R"({"type":"response.create"})", true);
    if (c.dead || c.ws->closing || c.channel) return;
  }
  if (rt.segments.empty()) return;
  RealtimeInput(c, R"({"type":"input_audio_buffer.commit"})", true);
  if (c.dead || c.ws->closing || !c.channel) return;
  const bool newer_speech = rt.settings.vad && rt.settings.vad->interrupt_response &&
                            (!rt.speech_id.empty() || rt.segments.size() > 1);
  rt.auto_create = rt.segments.front().create && !newer_speech;
  rt.segments.pop_front();
}

void Server::ProcessVad(Connection& c) {
  auto& rt = *c.ws->realtime;
  if (rt.incoming.empty()) {
    if (rt.backlog.empty()) return;
    auto next = std::move(rt.backlog.front());
    rt.backlog.pop_front();
    RealtimeInput(c, next.event, false, true);
    return;
  }
  auto emit = [&](const std::string& event) {
    if (rt.events.size() > options_.intake.stream_buffer ||
        !rt.events_charge.Add(*memory_, 2 * (event.size() + 10), true)) {
      CloseSocket(c, 1013);
      return;
    }
    rt.events += WebSocketFrame(1, event);
  };

  const auto cap = std::min<std::uint64_t>(options_.intake.max_body, std::uint64_t{16} << 20);
  constexpr std::size_t frame = 1536;
  constexpr std::size_t frames_per_tick = 16;
  constexpr std::size_t batch = frames_per_tick * frame;
  const auto count = std::min({rt.incoming.size() - rt.offset, cap - rt.pcm.size(), batch});
  auto need = rt.pcm.size() + count;
  if (need > rt.pcm.capacity()) {
    auto capacity = std::min<std::size_t>(cap, std::max(need, rt.pcm.capacity() * 2));
    MemoryCharge replacement;
    if (!replacement.Add(*memory_, capacity, true)) {
      CloseSocket(c, 1013);
      return;
    }
    rt.pcm.reserve(capacity);
    rt.audio_charge = std::move(replacement);
  }
  auto bytes = std::span(rt.incoming).subspan(rt.offset, count);
  rt.pcm.insert(rt.pcm.end(), bytes.begin(), bytes.end());
  rt.offset += count;
  rt.received += count;

  if (!rt.settings.vad) {
    CloseSocket(c, 1011);
    return;
  }
  const auto& vad = *rt.settings.vad;
  // Byte positions in the original PCM stream. Keep incomplete frames and
  // pre-roll across arbitrary WebSocket packet boundaries.
  constexpr std::size_t per_ms = 48;
  const auto prefix = std::size_t{vad.prefix_padding_ms} * per_ms;
  std::size_t discard = 0;
  for (unsigned n = 0; n < frames_per_tick && rt.pcm.size() - rt.processed >= frame; ++n) {
    auto start = rt.processed;
    float probability =
        vad_->PredictPcm24(rt.vad_state, std::span(rt.pcm).subspan(start).first<frame>());
    rt.processed += frame;
    auto origin = rt.received - rt.pcm.size();
    if (probability >= vad.threshold) {
      rt.silent_ms = 0;
      if (rt.speech_id.empty()) {
        rt.speech_id = "item_" + RequestId().substr(9);
        emit(Event("input_audio_buffer.speech_started",
                   R"(,"item_id":)" + Quoted(rt.speech_id) + R"(,"audio_start_ms":)" +
                       std::to_string((origin + discard) / per_ms)));
        if (c.dead || c.ws->closing) return;
        if (vad.interrupt_response) {
          rt.auto_create = false;
          if (!rt.segments.empty()) rt.segments.back().create = false;
        }
        if (vad.interrupt_response && c.channel && !c.channel->realtime->transcription) {
          RealtimeInput(c, R"({"type":"response.cancel"})", true);
          if (c.dead || c.ws->closing) return;
        }
      }
    } else if (!rt.speech_id.empty()) {
      rt.silent_ms += 32;
    } else if (rt.processed > prefix) {
      discard = std::max(discard, rt.processed - prefix);
    }
    if (!rt.speech_id.empty() && ((rt.silent_ms && rt.silent_ms >= vad.silence_duration_ms) ||
                                  rt.processed - discard > cap - frame)) {
      emit(Event("input_audio_buffer.speech_stopped",
                 R"(,"item_id":)" + Quoted(rt.speech_id) + R"(,"audio_end_ms":)" +
                     std::to_string((origin + rt.processed) / per_ms)));
      if (c.dead || c.ws->closing) return;
      auto& segment = rt.segments.emplace_back();
      if (!segment.charge.Add(
              *memory_, rt.processed - discard + sizeof(segment) + rt.speech_id.size(), true)) {
        CloseSocket(c, 1013);
        return;
      }
      segment.id = std::exchange(rt.speech_id, {});
      segment.create = vad.create_response;
      segment.pcm.assign(rt.pcm.data() + discard, rt.pcm.data() + rt.processed);
      discard = rt.processed;
    }
  }
  rt.pcm.erase(rt.pcm.begin(), rt.pcm.begin() + static_cast<std::ptrdiff_t>(discard));
  rt.processed -= discard;

  if (rt.offset == rt.incoming.size() && rt.pcm.size() - rt.processed < frame) {
    std::vector<std::uint8_t>().swap(rt.incoming);
    rt.incoming_charge.Reset();
    rt.offset = 0;
    DrainVad(c);
  }
}

void Server::UpdateRealtimeModels(Connection& c, bool connected) {
  if (!c.ws || !c.ws->realtime) return;
  auto& rt = *c.ws->realtime;
  std::set<std::string> next;
  if (connected && !c.ws->closing) {
    next.insert(ResolveRealtimeModel(rt.model));
    if (!rt.asr.empty()) next.insert(rt.asr);
    if (rt.settings.Audio() && !rt.tts.empty()) next.insert(rt.tts);
    // Per-response audio can override the session modalities. Keep the
    // in-flight model too if aliases change before the turn drains.
    if (c.channel && c.channel->realtime) {
      next.insert(c.channel->model);
      const auto& tts = c.channel->realtime->tts;
      if (!tts.empty()) next.insert(tts);
    }
  }
  if (next == rt.pinned_models) return;
  for (const auto& name : rt.pinned_models) {
    auto it = realtime_clients_.find(name);
    if (--it->second == 0) realtime_clients_.erase(it);
  }
  rt.pinned_models = std::move(next);
  for (const auto& name : rt.pinned_models) ++realtime_clients_[name];
  std::vector<std::string> models;
  models.reserve(realtime_clients_.size());
  for (const auto& entry : realtime_clients_) models.push_back(entry.first);
  backend_.SetRealtimePinnedModels(std::move(models));
}

void Server::RealtimeInput(Connection& c, std::string_view input, bool automatic, bool replay) {
  auto& rt = *c.ws->realtime;
  auto emit = [&](const std::string& event) {
    if (rt.events.size() > options_.intake.stream_buffer ||
        !rt.events_charge.Add(*memory_, 2 * (event.size() + 10), true)) {
      CloseSocket(c, 1013);
      return;
    }
    rt.events += WebSocketFrame(1, event);
  };
  std::string_view event_id;
  auto error = [&](std::string_view code = "invalid_event",
                   std::string_view message = "Invalid or unsupported Realtime event") {
    emit(Failure(code, message, event_id));
  };
  MemoryCharge scratch;
  if (!scratch.Add(*memory_, base::json::ParseWorkingBytes(input) + (input.size() * 3), true)) {
    CloseSocket(c, 1013);
    return;
  }
  auto doc = base::json::Parse(input);
  if (!doc || !doc->root().is_object()) {
    error();
    return;
  }
  auto root = doc->root();
  event_id = Field(root, "event_id");
  auto type = Field(root, "type");
  if (!automatic && type == "response.create" && !c.channel) rt.auto_create = false;
  if (type == "response.cancel") {
    if (!c.channel || c.channel->realtime->transcription ||
        (root.find("response_id") && Field(root, "response_id") != c.channel->id)) {
      error("response_cancel_not_active");
      return;
    }
    {
      const std::scoped_lock lock(mutex_);
      auto& ch = *c.channel;
      if (!ch.ended) {
        auto& turn = *ch.realtime;
        ch.interrupted = true;
        std::erase_if(queue_, [&](const Pending& p) { return p.channel == c.channel; });
        ch.queued = false;
        if (!turn.partial.empty()) {
          RealtimeItem item;
          item.id = std::move(turn.partial_id);
          item.message = ChatMessageJson("assistant", turn.partial);
          item.charge = std::move(turn.partial_charge);
          item.audio_bytes = ch.audio_offset;
          turn.history.clear();
          turn.history.push_back(std::move(item));
        }
        if (automatic) {
          ch.out.Append(rt.events);
          std::string().swap(rt.events);
          rt.events_charge.Reset();
          ch.unread.Force(*memory_, ch.out.capacity());
        }
        ch.PutBody(Done(ch.id, "cancelled"));
        ch.PutEnd();
        drained_.notify_all();
        return;
      }
    }
    if (!automatic) {
      error("response_cancel_not_active");
      return;
    }
    return;
  }
  const auto cap = std::min<std::uint64_t>(options_.intake.max_body, std::uint64_t{16} << 20);
  if (!automatic && !replay && type != "input_audio_buffer.clear" &&
      (!rt.incoming.empty() || !rt.backlog.empty())) {
    auto& pending = rt.backlog.emplace_back();
    if (!pending.charge.Add(*memory_, sizeof(pending) + input.size(), true)) {
      CloseSocket(c, 1013);
      return;
    }
    pending.event = input;
    pending.audio = type == "input_audio_buffer.append";
    return;
  }
  auto valid_voice = [&](const RealtimeSettings& settings) {
    if (settings.voice.empty()) return rt.tts.empty();
    auto model = std::ranges::find(models_, rt.tts, &ModelInfo::name);
    return model != models_.end() && model->speech_sample_rate == 24000 &&
           std::ranges::contains(model->speech_voices, settings.voice);
  };
  if (type == "input_audio_buffer.clear") {
    std::vector<std::uint8_t>().swap(rt.pcm);
    rt.audio_charge.Reset();
    rt.segments.clear();
    std::erase_if(rt.backlog, [](const auto& entry) { return entry.audio; });
    rt.received += rt.incoming.size() - rt.offset;
    std::vector<std::uint8_t>().swap(rt.incoming);
    rt.incoming_charge.Reset();
    rt.offset = 0;
    rt.ResetVad();
    emit(Event("input_audio_buffer.cleared"));
    return;
  }
  if (type == "input_audio_buffer.append") {
    const auto data = Field(root, "audio");
    if (data.empty() || (!rt.settings.vad && rt.pcm.size() >= cap)) {
      error("invalid_audio_buffer");
      return;
    }
    auto decoded = base::Base64Decode(data, rt.settings.vad ? cap : cap - rt.pcm.size());
    if (!decoded || decoded->empty() ||
        (rt.settings.input_format == "pcm16" && decoded->size() % 2)) {
      error("invalid_audio_buffer");
      return;
    }
    if (rt.settings.vad) {
      if (!rt.incoming_charge.Add(*memory_, decoded->capacity(), true)) {
        CloseSocket(c, 1013);
        return;
      }
      rt.incoming = std::move(*decoded);
      if (!std::exchange(rt.scheduled, true)) vad_ready_.push_back(c.id);
      return;
    }
    auto need = rt.pcm.size() + decoded->size();
    if (need > rt.pcm.capacity()) {
      auto capacity = std::min<std::size_t>(cap, std::max(need, rt.pcm.capacity() * 2));
      MemoryCharge replacement;
      if (!replacement.Add(*memory_, capacity, true)) {
        CloseSocket(c, 1013);
        return;
      }
      rt.pcm.reserve(capacity);
      rt.audio_charge = std::move(replacement);
    }
    rt.pcm.insert(rt.pcm.end(), decoded->begin(), decoded->end());
    rt.received += decoded->size();

    return;
  }
  if (type == "session.update") {
    if (!scratch.Add(*memory_, rt.settings_charge.bytes(), true)) {
      CloseSocket(c, 1013);
      return;
    }
    auto settings = rt.settings;
    auto update = root.find("session");
    if (!update || !Update(settings, *update, true)) {
      error();
      return;
    }
    if (!rt.pcm.empty() && settings.input_format != rt.settings.input_format) {
      error("invalid_audio_buffer");
      return;
    }
    if (settings.vad &&
        (cap < 1536 || (std::uint64_t{settings.vad->prefix_padding_ms} * 48) > cap - 1536)) {
      error("invalid_prefix_padding");
      return;
    }
    if (settings.vad && !vad_) {
      error("vad_model_unavailable", "Configure a valid Silero VAD v5.1.2 model");
      return;
    }
    if (settings.vad && rt.asr.empty()) {
      error("audio_transcription_unavailable");
      return;
    }
    if (!valid_voice(settings)) {
      error("invalid_voice");
      return;
    }
    if (settings.Audio() && rt.tts.empty()) {
      error("audio_output_unavailable", "No speech synthesis model configured");
      return;
    }
    const auto bytes = settings.Json().size();
    MemoryCharge charge;
    if (!charge.Add(*memory_, 2 * bytes, true)) {
      CloseSocket(c, 1013);
      return;
    }
    auto check =
        ParseChatRequest(settings.Chat(rt.model, ChatMessageJson("user", "check")), memory_.get());
    if (!check) {
      error("invalid_session", check.error().message);
      return;
    }
    if (settings.vad.has_value() != rt.settings.vad.has_value()) rt.ResetVad();
    rt.settings = std::move(settings);
    UpdateRealtimeModels(c, true);
    rt.settings_charge = std::move(charge);
    emit(rt.SessionEvent("session.updated"));
    return;
  }
  const bool edit = type == "conversation.item.delete" || type == "conversation.item.truncate";
  if (!edit && type != "conversation.item.create" && type != "response.create" &&
      type != "input_audio_buffer.commit") {
    error();
    return;
  }
  if (c.channel) {
    if (type == "conversation.item.create" || edit ||
        (type == "response.create" && c.channel->realtime->transcription && !rt.pending_create)) {
      if (!rt.deferred_charge.Add(*memory_, input.size() + (2 * sizeof(std::string)), true)) {
        CloseSocket(c, 1013);
        return;
      }
      rt.deferred.emplace_back(input);
      if (type == "response.create") {
        rt.auto_create = false;
        rt.pending_create = rt.deferred.size() - 1;
      }
      return;
    }
    error("conversation_already_has_active_response", "A turn is active");
    return;
  }
  if (edit) {
    auto id = Field(root, "item_id");
    auto it = std::ranges::find(rt.history, id, &RealtimeItem::id);
    if (it == rt.history.end()) {
      error("item_not_found");
      return;
    }
    auto fields = R"(,"item_id":)" + Quoted(id);
    if (type == "conversation.item.delete") {
      if (!it->call.empty() &&
          std::ranges::find(rt.history, it->call, &RealtimeItem::result) != rt.history.end()) {
        error("delete_function_output_first");
        return;
      }
      rt.history.erase(it);
      emit(Event("conversation.item.deleted", fields));
      return;
    }
    auto end = root.find("audio_end_ms");
    auto index = root.find("content_index");
    auto ms = end ? end->uint64() : std::nullopt;
    if (!it->audio_bytes || !index || index->uint64() != 0 || !ms || *ms > it->audio_bytes / 48) {
      error();
      return;
    }
    it->audio_bytes = *ms * 48;
    // No word timings are available. Never retain a transcript beyond the cutoff.
    it->message = it->response.empty() ? ChatMessageJson("assistant", "") : R"("")";
    emit(Event("conversation.item.truncated",
               fields + R"(,"content_index":0,"audio_end_ms":)" + std::to_string(*ms)));
    return;
  }
  if (type == "conversation.item.create") {
    auto item = root.find("item");
    if (!item || !item->is_object()) {
      error();
      return;
    }
    std::string message;
    if (Field(*item, "type") == "message") {
      auto role = Field(*item, "role");
      auto content = item->find("content");
      if ((role != "user" && role != "assistant" && role != "system") || !content ||
          !content->is_array() || !content->size()) {
        error();
        return;
      }
      std::string text;
      for (std::size_t i = 0; i < content->size(); ++i) {
        auto part = content->at(i);
        auto kind = Field(part, "type");
        auto value = part.find("text");
        if ((kind != "input_text" && kind != "text" && kind != "output_text") || !value ||
            !value->is_string()) {
          error();
          return;
        }
        text += Field(part, "text");
      }
      message = ChatMessageJson(role, text);
    } else if (auto output = item->find("output"); Field(*item, "type") == "function_call_output" &&
                                                   !Field(*item, "call_id").empty() && output &&
                                                   output->is_string()) {
      message = R"({"role":"tool","tool_call_id":)" + Quoted(Field(*item, "call_id")) +
                R"(,"content":)" + Quoted(Field(*item, "output")) + "}";
    } else {
      error();
      return;
    }
    RealtimeItem entry;
    entry.id = item->find("id") ? std::string(Field(*item, "id")) : "item_" + RequestId().substr(9);
    if (entry.id.empty() ||
        std::ranges::find(rt.history, entry.id, &RealtimeItem::id) != rt.history.end()) {
      error("invalid_item_id");
      return;
    }
    if (Field(*item, "type") == "function_call_output") {
      entry.result = Field(*item, "call_id");
      if (std::ranges::find(rt.history, entry.result, &RealtimeItem::call) == rt.history.end() ||
          std::ranges::find(rt.history, entry.result, &RealtimeItem::result) != rt.history.end()) {
        error("invalid_call_id");
        return;
      }
    }
    if (!entry.charge.Add(
            *memory_, 2 * (sizeof(entry) + message.size() + entry.id.size() + entry.result.size()),
            true)) {
      CloseSocket(c, 1013);
      return;
    }
    entry.message = std::move(message);
    auto json = JsonValue(*item);
    if (!item->find("id")) json.insert(1, R"("id":)" + Quoted(entry.id) + ",");
    rt.history.push_back(std::move(entry));
    emit(Event("conversation.item.created", R"(,"item":)" + json));
    return;
  }
  Pending p;
  p.route = Route::kRealtime;
  auto ch = p.channel = std::make_shared<Channel>();
  auto& turn = *(ch->realtime = std::make_unique<RealtimeTurn>());
  turn.beta = rt.beta;
  ch->connection = c.id;
  ch->websocket = ch->keep_alive = ch->queued = true;
  ch->queued_at = Clock::now();
  std::string start;
  if (type == "input_audio_buffer.commit") {
    if (rt.asr.empty()) {
      error("audio_transcription_unavailable", "No transcription model configured");
      return;
    }
    const auto& pcm = automatic ? rt.segments.front().pcm : rt.pcm;
    if (pcm.empty()) {
      error("input_audio_buffer_commit_empty");
      return;
    }
    if (!p.charge.Add(*memory_, pcm.size() + 44, true)) {
      CloseSocket(c, 1013);
      return;
    }
    auto& req = turn.transcription.emplace();
    req.model = rt.asr;
    p.request.model = rt.asr;
    req.tier = ServiceTier::kRealtime;
    req.principal_scope = rt.principal;
    if (rt.settings.input_format != "pcm16") {
      std::string_view expected = rt.settings.input_format;
      if (expected == "opus") expected = "ogg";
      if (expected == "m4a") expected = "mp4";
      if (expected == "wav") {
        if (!chat::media::SniffAudio(pcm).empty() || !chat::InspectAudio(pcm)) {
          error("invalid_audio_buffer");
          return;
        }
      } else if (chat::media::SniffAudio(pcm) != expected) {
        error("invalid_audio_buffer");
        return;
      }
      req.audio = std::make_shared<const std::vector<std::uint8_t>>(pcm);
    } else {
      req.duration_seconds = static_cast<double>(pcm.size()) / 48000;
      // Preserve every signed little-endian sample. Only the RIFF header is new.
      auto wav = std::make_shared<std::vector<std::uint8_t>>();
      wav->reserve(pcm.size() + 44);
      auto word = [&](std::size_t n, unsigned bytes = 4) {
        for (unsigned i = 0; i < bytes; ++i)
          wav->push_back(static_cast<std::uint8_t>(n >> (8 * i)));
      };
      auto tag = [&](std::string_view name) { wav->insert(wav->end(), name.begin(), name.end()); };
      tag("RIFF");
      word(pcm.size() + 36);
      tag("WAVEfmt ");
      word(16);
      word(1, 2);
      word(1, 2);
      word(24000);
      word(48000);
      word(2, 2);
      word(16, 2);
      tag("data");
      word(pcm.size());
      wav->insert(wav->end(), pcm.begin(), pcm.end());
      req.audio = std::move(wav);
    }
    ch->model = rt.asr;
    ch->id = automatic ? rt.segments.front().id : rt.speech_id;
    if (ch->id.empty()) ch->id = "item_" + RequestId().substr(9);
    start = Event("input_audio_buffer.committed", R"(,"item_id":)" + Quoted(ch->id));
  } else if (type == "response.create") {
    if (!scratch.Add(*memory_, rt.settings_charge.bytes(), true)) {
      CloseSocket(c, 1013);
      return;
    }
    auto settings = rt.settings;
    if (auto overrides = root.find("response"); overrides && !Update(settings, *overrides)) {
      error();
      return;
    }
    if (!valid_voice(settings)) {
      error("invalid_voice");
      return;
    }
    if (settings.Audio() && rt.tts.empty()) {
      error("audio_output_unavailable", "No speech synthesis model configured");
      return;
    }
    auto bytes = settings.Json().size();
    for (const auto& item : rt.history) bytes += item.message.size() + 64;
    if (!scratch.Add(*memory_, 2 * bytes, true)) {
      CloseSocket(c, 1013);
      return;
    }
    auto parsed =
        ParseChatRequest(settings.Chat(rt.model, rt.History()), memory_.get(), rt.principal);
    if (!parsed) {
      error("invalid_request", parsed.error().message);
      return;
    }
    parsed->model = ResolveRealtimeModel(rt.model);
    const auto model = std::ranges::find(models_, parsed->model, &ModelInfo::name);
    if (model == models_.end() || !model->chat) {
      error("model_not_found");
      return;
    }
    ch->model = parsed->model;
    if (!p.charge.Add(*memory_, RequestBytes(*parsed) + settings.voice.size(), true)) {
      CloseSocket(c, 1013);
      return;
    }
    p.request = std::move(*parsed);
    if (settings.Audio()) turn.tts = rt.tts;
    turn.voice = settings.voice;
    ch->id = "resp_" + RequestId().substr(9);
    start =
        Event("response.created", R"(,"response":{"object":"realtime.response","id":)" +
                                      Quoted(ch->id) + R"(,"status":"in_progress","output":[]})");
  } else {
    error();
    return;
  }
  if (backend_.CheckRegistrationReady(ch->model) ||
      (!turn.tts.empty() && backend_.CheckRegistrationReady(turn.tts))) {
    error("model_unavailable");
    return;
  }
  p.request.retain = rt.retain;
  p.request.tier = ServiceTier::kRealtime;
  p.request.stream = true;
  // Speech boundary events precede the corresponding commit, even when
  // the transcription driver completes before the next socket write.
  if (automatic) ch->out.Append(rt.events);
  ch->PutBody(start);
  if (turn.transcription)
    ch->PutBody(Event(
        "conversation.item.created",
        R"(,"item":{"id":)" + Quoted(ch->id) +
            R"(,"type":"message","role":"user","content":[{"type":"input_audio","transcript":null}]})"));
  if (!ch->unread.Add(*memory_, ch->out.capacity(), true)) {
    CloseSocket(c, 1013);
    return;
  }
  ch->head_sent = ch->stream = true;
  ch->last_out = ch->queued_at;
  {
    const std::unique_lock lock(mutex_);
    std::uint64_t queued = p.charge.bytes() + video_jobs_.QueuedRequestBytes();
    for (const auto& waiting : queue_) queued += waiting.charge.bytes();
    const auto grant = std::max(memory_->grant(), memory_->used());
    if (!stopping_ && (!options_.stall_fails || watchdog_.health().healthy) &&
        queued <= grant - (grant / kQueueHeadroomShare) &&
        (!options_.max_queued || queue_.size() < *options_.max_queued)) {
      c.channel = ch;
      c.state = Connection::State::kBusy;
      UpdateRealtimeModels(c, true);  // Publish only after admission, before the driver wakes.
      AdmitTierLocked(p);
      queue_.push_back(std::move(p));
      ++enqueued_;
      drained_.notify_all();
      ready_.Signal();
    }
  }
  if (!c.channel) {
    error("queue_full");
    return;
  }
  if (automatic) {
    std::string().swap(rt.events);
    rt.events_charge.Reset();
  }
  if (!automatic && type == "input_audio_buffer.commit") {
    rt.ResetVad();
    std::vector<std::uint8_t>().swap(rt.pcm);
    rt.audio_charge.Reset();
  }
}
namespace {
// Preserve the driver's watchdog while encoding only
// Realtime events (no SSE role, reasoning, or completion frames).
class RealtimeExchange final : public Exchange {
 public:
  RealtimeExchange(Exchange& driver, std::function<bool(const std::string&)> send,
                   std::string_view id, RealtimeTurn& turn, RequestMemory& pool,
                   std::function<bool(std::string_view, std::string_view)> partial)
      : driver_(driver),
        send_(std::move(send)),
        response_(R"(,"response_id":)" + Quoted(id)),
        audio_(!turn.tts.empty()),
        beta_(turn.beta),
        partial_(std::move(partial)),
        pool_(pool) {}
  bool Admit(const Admission& a) override {
    if (!admitted_) prompt = a.prompt_tokens;
    admitted_ = true;
    return driver_.Admit(a);
  }
  bool Next(Phase phase, std::uint64_t size) override { return driver_.Next(phase, size); }
  bool Continue() override { return !failed && driver_.Continue(); }
  bool Reasoning(std::string_view /*text*/) override { return Continue(); }
  bool TranscriptDelta(std::string_view /*unused*/) override { return Continue(); }
  void Generated() override { driver_.Generated(); }
  bool Content(std::string_view delta) override {
    if (delta.empty()) return Continue();
    if (!Fund((delta.size() * 12) + 32)) return false;
    if (item_.empty()) {
      item_ = "item_" + RequestId().substr(9);
      text_index_ = index_++;
      text_offset_ = items.size();
      if (!send_(Event("response.output_item.added",
                       Index(text_index_) + R"(,"item":)" + TextItem(false))) ||
          !send_(Event("conversation.item.created", R"(,"item":)" + TextItem(false))) ||
          !send_(Event("response.content_part.added", Part() + R"(,"part":)" + PartValue(""))))
        return false;
    }
    if (!partial_(item_, delta)) return false;
    text += delta;
    return send_(Event(Name("delta"), Part() + R"(,"delta":)" + Quoted(delta)));
  }
  bool ToolCall(const chat::ToolUsePart& part) override {
    if (!Fund((12 * (part.input_json.size() + part.name.size() + part.id.size())) + 1024))
      return false;
    auto call = part.id.empty() ? "call_" + RequestId().substr(9) : part.id;
    auto id = "item_" + RequestId().substr(9);
    auto index = Index(index_++);
    auto prefix = R"({"type":"function_call","id":)" + Quoted(id) + R"(,"call_id":)" +
                  Quoted(call) + R"(,"name":)" + Quoted(part.name);
    auto fields = index + R"(,"item_id":)" + Quoted(id) + R"(,"call_id":)" + Quoted(call);
    auto args = Quoted(part.input_json);
    auto item = prefix + R"(,"status":"completed","arguments":)" + args + "}";
    RealtimeItem entry;
    entry.id = id;
    entry.call = call;
    entry.message = R"({"type":"function","id":)" + Quoted(call) + R"(,"function":{"name":)" +
                    Quoted(part.name) + R"(,"arguments":)" + args + "}}";
    if (!Reserve(entry)) return false;
    history.push_back(std::move(entry));
    if (!items.empty()) items += ",";
    items += item;
    return send_(Event(
               "response.output_item.added",
               index + R"(,"item":)" + prefix + R"(,"status":"in_progress","arguments":""})")) &&
           send_(Event("conversation.item.created", R"(,"item":)" + item)) &&
           send_(Event("response.function_call_arguments.delta", fields + R"(,"delta":)" + args)) &&
           send_(Event("response.function_call_arguments.done",
                       fields + R"(,"name":)" + Quoted(part.name) + R"(,"arguments":)" + args)) &&
           send_(Event("response.output_item.done", index + R"(,"item":)" + item));
  }
  bool FinishText(Backend& backend, RealtimeTurn& turn, std::string& failure) {
    if (item_.empty()) return true;
    if (!send_(Event(Name("done"),
                     Part() + (audio_ ? R"(,"transcript":)" : R"(,"text":)") + Quoted(text))))
      return false;
    if (audio_) {
      AudioSpeechRequest req;
      req.input = text;
      req.voice = turn.voice;
      req.model = turn.tts;
      req.tier = ServiceTier::kRealtime;
      req.response_format = "pcm";
      auto pcm = backend.SynthesizeSpeech(req, *this);
      if (!pcm) {
        failure = pcm.error().message;
        return false;
      }
      waveform = std::move(speech_charge);
      waveform.ReduceTo(pcm->capacity());
      if (pcm->empty() || pcm->size() % 2 ||
          !waveform.Add(pool_, pcm->capacity() - waveform.bytes())) {
        failure = "Invalid or oversized speech waveform";
        return false;
      }
      audio = std::move(*pcm);
      terminal.push_back(
          Event(beta_ ? "response.audio.done" : "response.output_audio.done", Part()));
    }
    RealtimeItem entry;
    entry.id = item_;
    entry.message = Quoted(text);
    entry.audio_bytes = audio.size();
    if (!Reserve(entry)) {
      failure = "Insufficient conversation memory";
      return false;
    }
    history.insert(history.begin() + text_index_, std::move(entry));
    terminal.push_back(
        Event("response.content_part.done", Part() + R"(,"part":)" + PartValue(text)));
    auto item = TextItem(true);
    if (text_index_ == 0)
      items = item + (items.empty() ? "" : "," + items);
    else
      items.insert(text_offset_, "," + item);
    terminal.push_back(
        Event("response.output_item.done", Index(text_index_) + R"(,"item":)" + item));
    return true;
  }
  std::string AudioPart() const { return Part(); }
  bool Reserve(RealtimeItem& item) {
    if (!item.charge.Add(
            pool_, 2 * (sizeof(item) + item.message.size() + item.id.size() + item.call.size())))
      failed = true;
    return !failed;
  }
  std::uint32_t prompt = 0;
  std::string text, items;
  std::vector<RealtimeItem> history;
  std::vector<std::string> terminal;
  std::vector<std::uint8_t> audio;
  MemoryCharge waveform;
  MemoryCharge held;
  bool failed = false;

 private:
  bool Fund(std::size_t n) {
    if (!held.Add(pool_, n)) failed = true;
    return !failed;
  }
  std::string Index(unsigned i) const {
    return response_ + R"(,"output_index":)" + std::to_string(i);
  }
  std::string Part() const {
    return Index(text_index_) + R"(,"content_index":0,"item_id":)" + Quoted(item_);
  }
  std::string TextItem(bool done) const {
    const auto* content = audio_ ? R"({"type":"audio","transcript":)" : R"({"type":"text","text":)";
    return R"({"type":"message","role":"assistant","id":)" + Quoted(item_) +
           (done ? R"(,"status":"completed","content":[)" + std::string(content) + Quoted(text) +
                       "}]}"
                 : R"(,"status":"in_progress","content":[]})");
  }
  Exchange& driver_;
  std::function<bool(const std::string&)> send_;
  std::string response_, item_;
  bool audio_, beta_, admitted_ = false;
  std::function<bool(std::string_view, std::string_view)> partial_;
  std::string PartValue(std::string_view value) const {
    return std::string(audio_ ? R"({"type":"audio","transcript":)" : R"({"type":"text","text":)") +
           Quoted(value) + "}";
  }
  std::string Name(std::string_view suffix) const {
    return std::string(beta_ ? "response." : "response.output_") +
           (audio_ ? "audio_transcript." : "text.") + std::string(suffix);
  }
  RequestMemory& pool_;
  unsigned index_ = 0, text_index_ = 0;
  std::size_t text_offset_ = 0;
};
}  // namespace

void Server::ServeRealtime(Pending& p, Stream& stream) {
  auto& ch = *p.channel;
  auto& turn = *ch.realtime;
  auto send = [&](const std::string& event) {
    return stream.MediaWrite("application/json", event);
  };
  auto partial = [&](std::string_view id, std::string_view delta) {
    const std::scoped_lock lock(mutex_);
    if (ch.ended || ch.gone) return false;
    if (!turn.partial_charge.Add(*memory_, (12 * delta.size()) + (turn.partial.empty() ? 512 : 0),
                                 true))
      return false;
    turn.partial_id = id;
    turn.partial += delta;
    return true;
  };
  RealtimeExchange exchange(stream, send, ch.id, turn, *memory_, partial);
  std::string last;
  std::string failure;
  if (turn.transcription) {
    auto result = backend_.TranscribeAudio(*turn.transcription, exchange);
    if (!result) {
      failure = result.error().message;
    } else {
      auto& entry = exchange.history.emplace_back();
      entry.id = ch.id;
      entry.message = ChatMessageJson("user", result->text);
      if (!exchange.Reserve(entry)) failure = "Insufficient conversation memory";
      last = Event("conversation.item.input_audio_transcription.completed",
                   R"(,"item_id":)" + Quoted(ch.id) + R"(,"content_index":0,"transcript":)" +
                       Quoted(result->text));
    }
  } else {
    auto result = backend_.Complete(p.request, exchange);
    if (!result) {
      failure = result.error().message;
    } else if (exchange.failed || !exchange.Continue() ||
               !exchange.FinishText(backend_, turn, failure)) {
      if (failure.empty()) failure = "Generation interrupted";
    } else {
      last = Done(ch.id, result->stopped ? "completed" : "incomplete", exchange.prompt,
                  result->completion_tokens, exchange.items);
    }
  }
  if (!failure.empty()) {
    exchange.history.clear();
    exchange.terminal.clear();
    exchange.audio.clear();
    if (turn.transcription) {
      last = Failure("audio_transcription_failed", failure);
    } else {
      send(Failure("response_failed", failure));
      last = Done(ch.id, "failed", exchange.prompt);
    }
  }
  // Publish the terminal event and completion together so a late cancel
  // cannot report a second outcome for the same response.
  {
    const std::scoped_lock lock(mutex_);
    blocked_ = false;
    RemoveRunning(p.channel);
    if (ch.gone || ch.ended) return;
    if (!turn.transcription)
      for (auto& item : exchange.history) item.response = ch.id;
    turn.history = std::move(exchange.history);
    if (!exchange.audio.empty()) {
      turn.audio_part = exchange.AudioPart();
      ch.audio = std::move(exchange.audio);
      ch.response = std::move(exchange.waveform);
      turn.terminal = std::move(exchange.terminal);
      turn.terminal.push_back(std::move(last));
      turn.terminal_charge = std::move(exchange.held);
    } else {
      for (const auto& event : exchange.terminal) ch.PutBody(event);
      ch.PutBody(last);
      stream.ChargeUnreadLocked();
      ch.PutEnd();
    }
    if (!ch.dirty) {
      ch.dirty = true;
      dirty_.push_back(ch.connection);
    }
  }
  WakeIo();
}
}  // namespace llmp::runtime::api
