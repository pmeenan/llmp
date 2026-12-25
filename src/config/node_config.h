// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's configuration (D-063, D-073): one logical document of strict
// TOML 1.1, a main file plus the fragments in its drop-in directory, in
// cluster-design.md's node-local schema version 2 extended with [storage]
// and the models the node serves ([models.<name>], D-096).
//
// Loading reads the files (opened as any file is, links followed: who may
// change them is the filesystem's business, D-073 as amended on
// 2026-10-09), parses each on its own, merges them so that every key has
// exactly one owning file, and validates the result against the schema.
// Every problem found is reported, not just the first: a file that does
// not parse contributes its syntax error, and the rest are still checked.

#ifndef LLMP_CONFIG_NODE_CONFIG_H_
#define LLMP_CONFIG_NODE_CONFIG_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "base/surface_versions.h"

namespace llmp::config {

inline constexpr std::int64_t kSchemaVersion = surface::kConfigSchemaVersion;
// The merged document's size limit (cluster-design.md).
inline constexpr std::size_t kDocumentLimit = std::size_t{1} << 20;
inline constexpr std::string_view kDefaultConfigFile = "/etc/llmp/llmp.toml";
// The enrollment anchor's fixed path when packaged (D-063).
inline constexpr std::string_view kDefaultAnchor = "/var/lib/llmp/enrollment";
inline constexpr std::string_view kDefaultDataDir = "/var/lib/llmp";
inline constexpr std::string_view kLimitsProfile = "initial-v2";
// At most this many fragments form the document.
inline constexpr std::size_t kDropInLimit = 256;
// At most this many problems are reported, then a count of the rest.
inline constexpr std::size_t kDiagnosticLimit = 100;

// The storage roles (D-054, D-055, D-063), as absolute paths in normal
// form: relative values resolved against data_dir, or long_term for
// archive. Nothing here has touched the filesystem.
struct Storage {
  std::filesystem::path data_dir;
  std::filesystem::path installed;
  std::filesystem::path spill;
  std::filesystem::path state;
  std::filesystem::path checkpoints;
  std::optional<std::filesystem::path> long_term;
  std::optional<std::filesystem::path> archive;
};

// A local interface selector: "ifname:<name>" or
// "port:<phys_switch_id>/<phys_port_name>" (cluster-design.md).
struct Control {
  std::uint16_t port = 0;
  // Empty means "auto": the validated interconnects.
  std::vector<std::string> interfaces;
  // Member UUID to a local interface selector.
  std::map<std::string, std::string> peer_scopes;
};

struct Credentials {
  std::filesystem::path ca_file;
  std::filesystem::path certificate_file;
  std::filesystem::path private_key_file;
};

// The keys a cluster member adds; a standalone node has none of them.
struct Membership {
  std::filesystem::path cluster_file;
  std::string node_id;
  Credentials credentials;
  Control control;
};

// The models a node serves (D-096): `[models.<name>]`, one table a model,
// as many as the configuration names (the library may exceed memory,
// D-102).
inline constexpr std::size_t kMaxModelName = 64;
// The most encoders one model names (its media kinds: images, audio).
inline constexpr std::size_t kMaxEncoders = 4;
// A model's conversation state, in tokens: the default, and its least.
// There is no generic ceiling (D-102): registration checks each
// checkpoint's own (runtime/model_settings.h); a 32-bit count is the type's.
inline constexpr std::uint32_t kDefaultContext = 262144;
inline constexpr std::uint32_t kMinContext = 512;
// A prefill chunk's rows, when a model's are configured.
inline constexpr std::uint32_t kMaxPrefillChunk = 262144;
// The throughput floors, in tokens a second, that the chat route figures a
// model's work at (docs/runtime-serving.md#progress-and-deadlines): the
// defaults, and the bounds of a configured one.
inline constexpr std::uint32_t kDefaultPrefillFloor = 100;
inline constexpr std::uint32_t kMaxPrefillFloor = 1'000'000;
inline constexpr std::uint32_t kDefaultDecodeFloor = 5;
inline constexpr std::uint32_t kMaxDecodeFloor = 100'000;
// A model's concurrent request slots, when configured: at most the joined
// products' sixteen rows (engine/request_cohort.h kMaxRequestSlots;
// docs/runtime-serving.md#request-slots).
inline constexpr std::uint32_t kMaxModelSlots = 16;
// wave_costs' widths: 1 (a lone request) to 8, a speculative model's widest
// costed wave (execution/adaptive_wave_mode.h kMaxWidth).
inline constexpr std::size_t kMaxWaveCostWidths = 8;

// How a speculative model steps a wave of concurrent requests
// (docs/runtime-serving.md): chosen per wave from counted acceptance, or
// always draft-verify, or always plain decode (exactness controls).
enum class WaveForm : std::uint8_t { kAuto, kSpeculative, kPlain };

// A model's settings (D-103): every one resolves at registration as a
// default derived from the artifact, a calibration on this machine, or the
// owner's override in [models.<name>] (runtime/model_settings.h). The
// override's value as its table wrote it, checked against its key's schema
// (ModelKeys); a real key's integer is read as a real.
using SettingValue = std::variant<bool, std::int64_t, double, std::string, std::vector<double>>;

// What a [models.<name>] key is: its value's type, and for a setting its
// range. The table below (ModelKeys) is the whole schema of a model's
// table: a key not in it is refused, and so is one the model's kind does
// not take.
enum class ModelKeyType : std::uint8_t {
  kId,       // 64 lowercase hex digits: an installed artifact or composition
  kPath,     // an absolute path in normal form
  kBool,     // true or false
  kInteger,  // least to most, a multiple of `multiple`, a power of two if `power_of_two`
  kReal,     // real_least (exclusive if real_open) to real_most; an integer is a real
  kChoice,   // one of `choices`
  kReals,    // 1 to most_items reals, each real_least to real_most
  kText,     // a string of at most `most` bytes, printable, without control characters
};

// Which models take a key: an artifact's (an LLM), a composition's (a
// pipeline), or both.
inline constexpr std::uint8_t kArtifactModels = 1;
inline constexpr std::uint8_t kCompositionModels = 2;

// Designated initializers in the table may omit any member (NOLINT).
// NOLINTBEGIN(readability-redundant-member-init)
struct ModelKeySpec {
  std::string_view key{};
  ModelKeyType type = ModelKeyType::kInteger;
  std::uint8_t kinds = kArtifactModels;
  // False for what names a model's files (artifact, composition, drafter,
  // tokenizer, chat_template); true for a setting the runtime resolves.
  bool setting = true;
  std::int64_t least = 0;
  std::int64_t most = 0;
  std::int64_t multiple = 1;
  bool power_of_two = false;
  double real_least = 0;
  double real_most = 0;
  bool real_open = false;  // real_least itself excluded
  std::size_t most_items = 0;
  std::span<const std::string_view> choices{};
  std::string_view unit{};  // for messages: " tokens", " rows", ...
  // What it sets, in a few words (the settings command's listing).
  std::string_view summary{};
};
// NOLINTEND(readability-redundant-member-init)

// Every [models.<name>] key, in the order the settings command lists them.
std::span<const ModelKeySpec> ModelKeys();
const ModelKeySpec* FindModelKey(std::string_view key);

// Model switching (D-069; docs/runtime-serving.md, "Switching policies"):
// when a model's running cohort pauses, at a completed unit, for a request
// for another model. [client]'s keys, which a model's [models.<name>] table
// may override for its own cohorts:
//   switching_policy  "priority_aware" (default: an interactive request
//                    pauses background work after the minimum run; one class
//                    takes turns at the quantum), "run_to_completion" or
//                    "time_slicing" (any waiting request, at the quantum)
//   model_turn_seconds  the quantum, of resident work: 1 to kMaxClientSeconds,
//                    default 30 (a policy setting, not a measured knee)
//   minimum_run_seconds  resident work before a policy pause: 0 to
//                    starvation_bound_seconds, default 5
//   max_switch_pauses  how often the policy sets one request aside at most;
//                    a cohort pauses as a unit, so one with a member at it
//                    pauses only at the starvation bound: 0 (default, no
//                    cap) to 2^32-1
// Under every policy and setting, [client] starvation_bound_seconds
// (node-wide) pauses the running cohort, a request at its cap included,
// once another model's request has waited that long (rule 11).
enum class SwitchingPolicy : std::uint8_t { kPriorityAware, kRunToCompletion, kTimeSlicing };
std::string_view ToString(SwitchingPolicy policy);
std::optional<SwitchingPolicy> SwitchingPolicyOf(std::string_view text);
inline constexpr std::uint32_t kDefaultModelTurnSeconds = 30;
inline constexpr std::uint32_t kDefaultMinimumRunSeconds = 5;
struct Switching {
  SwitchingPolicy policy = SwitchingPolicy::kPriorityAware;
  std::uint32_t model_turn_seconds = kDefaultModelTurnSeconds;
  std::uint32_t minimum_run_seconds = kDefaultMinimumRunSeconds;
  std::uint32_t max_switch_pauses = 0;  // 0: no cap
};

// One model: the name the CLI (and later the API) asks for, and what the
// installed store holds for it. Nothing here has touched the store.
struct ModelEntry {
  // 1-64 characters of [a-z0-9._-], starting with a letter or digit.
  std::string name;
  // Exactly one of: an installed artifact's ID (a model of one component),
  // or an installed composition's ID (a pipeline, D-089). Each is 64
  // lowercase hex digits, the directory's name under storage.installed.
  std::optional<std::string> artifact;
  std::optional<std::string> composition;
  // With an artifact: its speculative drafter's artifact (DSpark, MTP;
  // D-089's drafter binding). Speculation is then the default decode.
  std::optional<std::string> drafter;
  // With an artifact: its vision encoder's component artifact (a GGUF
  // mmproj import, the clip mapping's encoder stage; D-129): the model is
  // served as one LLM with a typed encoder stage, taking chat images. With
  // a decision composition (slice P1c): its token stage's encoder, taking
  // the records' images. Several (an array in the configuration, at most
  // kMaxEncoders): one model taking each one's media kind (AUDIO-3: an image
  // encoder beside an audio one), each kind at most once.
  std::vector<std::string> encoders;
  // With an artifact whose kept metadata has no tokenizer or chat template
  // (M3's Qwen3.8 import kept config.json only): the checkpoint's
  // tokenizer.json and chat template, absolute paths the runtime reads
  // as regular files, as it reads the configuration.
  std::optional<std::filesystem::path> tokenizer;
  std::optional<std::filesystem::path> chat_template;
  // Whether this model is enabled for serving (default true).
  bool enabled = true;
  // Every setting its table sets, by key (ModelKeys' settings): the
  // owner's overrides (D-103), each of its key's type and in its range.
  std::map<std::string, SettingValue, std::less<>> overrides;
  // Its cohorts' switching: [client]'s, with this table's overrides
  // (resolved as the configuration is read).
  Switching switching;
  // `max_request_class = "background"`: every request for it is background
  // (D-069's cap on the client's class hint, D-042); default "interactive".
  bool background_only() const { return Text("max_request_class") == "background"; }

  // An override's value, if set (of the key's type, as ModelKeys says).
  std::optional<bool> Bool(std::string_view key) const;
  std::optional<std::int64_t> Integer(std::string_view key) const;
  std::optional<double> Real(std::string_view key) const;
  std::optional<std::string> Text(std::string_view key) const;
  std::optional<std::vector<double>> Reals(std::string_view key) const;
};

// The chat route's listener (M3's minimal /v1/chat/completions; D-097 as
// the owner amended it on 2026-09-28): `[client]`.
//   bind             a string or an array of 1 to 16 strings, each
//                    "loopback" (127.0.0.1 and [::1]), "tailscale" (the
//                    node's tailnet addresses, found at startup) or an
//                    address with an optional port: "192.168.1.5",
//                    "0.0.0.0:8114", "[::]", "[fd00::5]:9000". Default
//                    ["loopback", "tailscale"]. Any address is accepted;
//                    none needs authentication (D-014's owner note), and
//                    one that is neither loopback nor the tailnet is named
//                    at startup as served without it.
//   port             the port of "loopback", "tailscale" and an address
//                    written without one: 1-65535, default 8114
//   mdns             advertise on listening IPv4 LAN interfaces (default false)
// Every other key is a limit, permissive by default (D-102): absent, a
// count or time limit does not apply and a byte limit follows the host's
// memory (runtime/intake_limits.h). An owner may set a stricter one.
//   max_connections  open connections, idle ones included: absent, the
//                    open-file hard limit less the runtime's own files
//   max_queued       requests waiting behind the active ones: absent, no
//                    count (memory and descriptors bound them)
//   queue_wait_seconds  how long a non-streaming request may wait in the
//                    queue before a 429: absent, no limit
//   stall_seconds    how long the backend may make no progress before the
//                    watchdog reports a stall: default 120
//   stall_action     "report" (default: log, health, service status) or
//                    "fail" (the stalled requests end, what is queued and
//                    what arrives gets 503 until the backend moves)
//   mid_conversation_system_policy  how to handle mid-conversation system
//                    messages (index >= 1) when a model's chat template
//                    rejects or drops them: "rewrite" (default: rewrite to
//                    a `<system>...</system>` user turn) or "refuse" (return
//                    400 invalid_request_error)
//   deadline_cap_seconds  set, a non-streaming request's deadline: its
//                    scaled work (watchdog.h), at most this; absent, none
//   idle_seconds     a kept-alive connection idle between requests: 60
//   request_inactivity_seconds  a request's head or body with no byte
//                    arriving for this long gets a 408: default 60
//   write_inactivity_seconds  a client that takes no output for this long is
//                    dropped so stalled clients cannot hold an execution
//                    slot forever (D-050): default 60; 0 disables (backpressure
//                    only)
//   api_keys         optional array of inference API keys (D-045, D-014);
//                    empty by default (anonymous access). Never logged.
//   api_key_file     optional absolute path to a file of newline-separated
//                    inference API keys (blank lines and '#' comments ignored).
//   cors_allowed_origins  optional array of allowed cross-origin browser
//                    origins ("http(s)://host[:port]" or "*"); wildcard "*"
//                    is allowed only on a loopback-only binding with API-key
//                    auth configured (D-045).
//   hang_seconds     no progress of any kind (a unit's end, a lane's
//                    completion: a fence, a read or write, a VMM
//                    operation) while work is under way for this long,
//                    past the unit's own allowance, is a confirmed hang,
//                    which is recovered (runtime/hang_ladder.h: the work
//                    cancelled, the model reset, the process restarted
//                    only when nothing less frees it); absent, the larger
//                    of 600 s and five stall times; at least 60
//   switching_policy, model_turn_seconds, minimum_run_seconds,
//   max_switch_pauses  model switching (Switching, above): when a pending
//                    other model pauses a cooperative cohort at its next
//                    completed unit. One substitute cohort ends, then this
//                    cohort resumes ahead of later arrivals. No response
//                    length limit.
//   starvation_bound_seconds  calibrated unit time a waiting request (within
//                    a model's cohort, or another model's) waits before it
//                    goes next: default 60 (D-102)
//   request_memory_bytes  the most the request memory may hold (bodies,
//                    parses, queued requests, renderings, stop matchers,
//                    unread stream output, responses); absent, the floor
//                    set apart at the start (256 MiB) and the state room
//                    the budget leaves beside the largest model, charged
//                    to the budget as requests grow (runtime/intake_limits.h)
//   max_body_bytes, stream_buffer_bytes  a request body's most and a
//                    stream's unread output before its request pauses:
//                    absent, from the request memory (and the largest
//                    context)
// Seconds are 1 to kMaxClientSeconds (hang_seconds from kMinHangSeconds),
// counts 1 to 2^32-1, bytes from their least to the type's.
inline constexpr std::uint16_t kDefaultClientPort = 8114;
inline constexpr std::uint32_t kDefaultStallSeconds = 120;
inline constexpr std::uint32_t kDefaultIdleSeconds = 60;
inline constexpr std::uint32_t kDefaultRequestInactivitySeconds = 60;
inline constexpr std::uint32_t kDefaultWriteInactivitySeconds = 60;
inline constexpr std::uint32_t kDefaultMaxQueued = 256;
inline constexpr std::uint32_t kDefaultStarvationBoundSeconds = 60;
inline constexpr std::size_t kMaxApiKeys = 64;
inline constexpr std::size_t kMaxApiKeyBytes = 1024;
inline constexpr std::size_t kMaxCorsOrigins = 64;
inline constexpr std::size_t kMaxCorsOriginBytes = 256;
inline constexpr std::size_t kMaxTlsExtraNames = 64;
// A confirmed hang's least time: under it, a slow but healthy unit (a swap
// from a slow disk) could pass for one.
inline constexpr std::uint32_t kMinHangSeconds = 60;
// Thirty days: the watchdog's arithmetic bound on an allowance
// (runtime/watchdog.cc), and far past any wait a person means.
inline constexpr std::uint32_t kMaxClientSeconds = 2'592'000;
// The JSON parser's 32-bit offsets bound one request body (base/json.h).
inline constexpr std::uint64_t kMaxBodyCeiling = 0xFFFF'FFFFULL;
inline constexpr std::size_t kMaxBindEntries = 16;

enum class StallAction : std::uint8_t { kReport, kFail };
enum class MidConversationSystemPolicy : std::uint8_t { kRewrite, kRefuse };

struct ClientEndpoint {
  std::string address;  // canonical text, as inet_ntop writes it ("127.0.0.1", "::1")
  bool ipv6 = false;
  std::uint16_t port = 0;
};

struct BindEntry {
  enum class Kind : std::uint8_t { kLoopback, kTailscale, kAddress };
  Kind kind = Kind::kLoopback;
  // kAddress: the address, and its port (0: [client] port).
  ClientEndpoint endpoint;
};

struct ClientConfig {
  std::vector<BindEntry> bind = {{.kind = BindEntry::Kind::kLoopback, .endpoint = {}},
                                 {.kind = BindEntry::Kind::kTailscale, .endpoint = {}}};
  std::uint16_t port = kDefaultClientPort;
  std::optional<std::uint32_t> max_connections;
  std::optional<std::uint32_t> max_queued = kDefaultMaxQueued;
  std::optional<std::uint32_t> queue_wait_seconds;
  std::uint32_t stall_seconds = kDefaultStallSeconds;
  StallAction stall_action = StallAction::kReport;
  MidConversationSystemPolicy mid_conversation_system_policy =
      MidConversationSystemPolicy::kRewrite;
  std::optional<std::uint32_t> deadline_cap_seconds;
  std::uint32_t idle_seconds = kDefaultIdleSeconds;
  std::uint32_t request_inactivity_seconds = kDefaultRequestInactivitySeconds;
  std::optional<std::uint32_t> write_inactivity_seconds = kDefaultWriteInactivitySeconds;
  std::optional<std::uint32_t> hang_seconds;
  Switching switching;
  // Calibrated unit time (seconds) concurrent requests wait on a resident
  // model before throughput-first batching yields to them, and another
  // model's request waits before the running cohort pauses for it (D-102).
  std::uint32_t starvation_bound_seconds = kDefaultStarvationBoundSeconds;
  std::optional<std::uint64_t> request_memory_bytes;
  std::optional<std::uint64_t> max_body_bytes;
  std::optional<std::uint64_t> stream_buffer_bytes;
  // Optional inference API keys and key file (D-045, D-014); empty = anonymous.
  std::vector<std::string> api_keys;
  std::optional<std::filesystem::path> api_key_file;
  bool mdns = false;
  // Optional CORS allowed origins (D-045); loopback origins on listening ports
  // are always allowed by default.
  std::vector<std::string> cors_allowed_origins;
  // Optional default model or alias name when a request omits/uses default.
  std::string default_model;
  // Optional alias -> target model name map (e.g. fast = "model-a").
  std::map<std::string, std::string> aliases;
  // Optional extra Host header allowlist entries for the client listener.
  std::vector<std::string> allowed_hosts;
};

// Physical-memory mode for a node (features.md): dedicated node pool vs shared-machine mode.
enum class MemoryMode : std::uint8_t { kDedicated, kShared };
std::string_view ToString(MemoryMode mode);

// A configuration setting with its value and whether it was explicitly set.
template <typename T>
struct Setting {
  T value{};
  bool set = false;

  constexpr Setting() = default;
  constexpr Setting(T v) : value(std::move(v)) {}
  constexpr Setting(T v, bool s) : value(std::move(v)), set(s) {}

  constexpr operator const T&() const noexcept { return value; }
  constexpr const T& operator*() const noexcept { return value; }
  constexpr const T* operator->() const noexcept { return &value; }
  constexpr bool operator==(const Setting&) const = default;
};

// Conversation state under memory pressure ([memory]; D-055 as amended
// 2026-10-02): how long an idle conversation's state, resident or spilled,
// and its turn checkpoints stay reusable, and how much spilled state the
// spill directory may hold before the least recently used is deleted.
inline constexpr std::uint32_t kDefaultRetentionHours = 168;
inline constexpr std::uint32_t kMaxRetentionHours = 8760;
inline constexpr std::uint32_t kDefaultSpillBudgetGib = 128;
inline constexpr std::uint32_t kMaxSpillBudgetGib = 1048576;

struct MemoryConfig {
  std::uint32_t retention_hours = kDefaultRetentionHours;
  // 0: idle conversations are never kept spilled (dropped instead).
  std::uint32_t spill_budget_gib = kDefaultSpillBudgetGib;
  // Conversations wholly on disk survive a restart of the service (D-105):
  // their tokens and state stay in owner-only files beneath the spill role
  // until retention or the budget removes them. false: nothing outlives the
  // process (the spill files stay unnamed, as before D-105).
  bool keep_across_restart = true;
  // The spill write budget's refill, in GiB a day (D-055 as amended
  // 2026-12-17; memory/spill_budget.h). Unset (`set` false): 2% of the
  // spill filesystem's capacity a day. 0: spill writes are disabled (idle
  // state is dropped instead of spilled).
  Setting<std::uint64_t> spill_write_gib_per_day{0};
  // M_state's soft cap, in GiB (D-055; retention-policy.md "Bounds and
  // defaults"): the most resident state retained entries hold, within the
  // dynamic ceiling the budget leaves beside the largest supported request.
  // 0: no entry holds resident state (an entry with no state blocks is still kept).
  Setting<std::uint64_t> retained_state_gib{16};

  // Unset (`set` false), the device chooses (runtime/memory_policy.h):
  // dedicated where its memory is the host's (the GB10's), shared on a
  // discrete GPU; `value` is then only a placeholder.
  Setting<MemoryMode> mode{MemoryMode::kDedicated};
  // The most the execution budget may be, in GiB (0: what the start
  // measures available, the host's MemAvailable less what its guard sets
  // apart and, on a discrete GPU, at most the device's free memory).
  Setting<std::uint64_t> budget_gib{0};
  // Shared mode only: the working set released after this long without a
  // request, in seconds (0 disables). Dedicated mode keeps its working set.
  Setting<std::uint64_t> idle_release_seconds{300};
  // Host pressure trim thresholds (runtime/pressure_trim.h).
  Setting<std::uint64_t> pressure_low_mib{512};
  Setting<std::uint64_t> pressure_headroom_mib{1024};
  Setting<double> pressure_stall_percent{5.0};
  Setting<std::uint64_t> pressure_first_backoff_ms{1000};
  Setting<std::uint64_t> pressure_max_backoff_ms{60000};
  Setting<std::uint64_t> pressure_log_interval_seconds{60};
};

// Parses one bind entry ("loopback", "tailscale", "127.0.0.1:8114",
// "[::]", ...); the error says what is wrong. A port is 1-65535, in
// decimal; an IPv6 address is bracketed; IPv4-mapped IPv6 is refused.
std::expected<BindEntry, std::string> ParseBindEntry(std::string_view text);

// Front-door TLS (D-065): `[tls]` and `[[tls.certificate]]`.
inline constexpr std::uint32_t kDefaultTlsExpiryWarningDays = 14;
inline constexpr std::uint32_t kMaxTlsExpiryWarningDays = 365;

struct TlsCertificateConfig {
  // Lowercase DNS names or canonical IP literals served by this certificate.
  std::vector<std::string> names;
  // Either `pem` (combined private key + full chain) OR both `cert` and `key`.
  std::optional<std::filesystem::path> pem;
  std::optional<std::filesystem::path> cert;
  std::optional<std::filesystem::path> key;
};

struct TlsConfig {
  bool local_ca = true;
  std::uint32_t expiry_warning_days = kDefaultTlsExpiryWarningDays;
  std::vector<std::string> extra_names;
  std::vector<TlsCertificateConfig> certificates;
};

// Tailscale integration settings: `[tailscale]`.
enum class TailscaleMode : std::uint8_t { kOff, kServe, kCert };
std::string_view ToString(TailscaleMode mode);
std::optional<TailscaleMode> TailscaleModeOf(std::string_view text);
inline constexpr std::uint16_t kDefaultTailscaleHttpsPort = 443;

struct TailscaleConfig {
  TailscaleMode mode = TailscaleMode::kOff;
  std::uint16_t https_port = kDefaultTailscaleHttpsPort;
  // Optional Tailscale Service name for `serve --service=svc:<name>`.
  // Validated as `[a-z0-9][a-z0-9-]{0,62}`.
  std::string service;
};

// Service lifecycle & update settings: `[service]`.
enum class UpdateChannel : std::uint8_t { kBeta, kStable };
std::string_view ToString(UpdateChannel channel);
std::optional<UpdateChannel> UpdateChannelOf(std::string_view text);

struct ServiceConfig {
  bool auto_update = true;
  UpdateChannel update_channel = UpdateChannel::kBeta;
};

// Local management API listener (D-064): `[management]`.
//   bind             a string or an array of 1 to 16 bind entries; defaults to
//                    ["127.0.0.1:8115"] (loopback only). Any non-loopback
//                    binding requires auth_token_file (D-014, D-064).
//   port             default port when a bind entry omits one: 1-65535,
//                    default 8115.
//   auth_token_file  optional absolute path to a bearer token file (secrets
//                    never inline, D-063). Required for non-loopback binds.
//   allowed_hosts    optional array of additional configured Host names
//                    accepted by the DNS-rebinding guard (D-064).
inline constexpr std::uint16_t kDefaultManagementPort = 8115;

struct ManagementConfig {
  std::vector<BindEntry> bind = {
      {.kind = BindEntry::Kind::kAddress,
       .endpoint = {.address = "127.0.0.1", .ipv6 = false, .port = kDefaultManagementPort}}};
  std::uint16_t port = kDefaultManagementPort;
  std::optional<std::filesystem::path> auth_token_file;
  std::vector<std::string> allowed_hosts;
};

// Hugging Face Hub client settings (D-114): `[hub]`.
//   token_file       optional absolute path to a credential file holding the
//                    HF token (secrets never inline, D-063).
//   endpoint         optional Hub base URL (default "https://huggingface.co").
inline constexpr std::string_view kDefaultHubEndpoint = "https://huggingface.co";

struct HubConfig {
  std::optional<std::filesystem::path> token_file;
  std::string endpoint{kDefaultHubEndpoint};
};

// Development only (D-087). The direct link is trusted and unencrypted.
struct DevPair {
  bool enabled = false;
  std::uint32_t rank = 0;
  std::uint32_t world_size = 2;
  std::string listen;
  std::string peer;
  std::vector<std::string> rails;
  std::string backend = "rdma";
  std::uint32_t ready_timeout_seconds = 30;
};

struct NodeConfig {
  DevPair dev_pair;
  std::optional<Membership> membership;
  // Where and how the service listens for the chat route.
  ClientConfig client;
  // Local management API listener (D-064).
  ManagementConfig management;
  // Hugging Face Hub settings for `llmp install` (D-114).
  HubConfig hub;
  MemoryConfig memory;
  TlsConfig tls;
  TailscaleConfig tailscale;
  ServiceConfig service;
  std::string limits_profile{kLimitsProfile};
  Storage storage;
  // Sorted by name.
  std::vector<ModelEntry> models;
  // The files the document was formed from, in the order read. Empty when
  // the built-in defaults apply.
  std::vector<std::filesystem::path> files;
};

// One problem, located where the document allows: a file (empty for the
// document as a whole) and a 1-based line and column (0 when unknown).
struct Diagnostic {
  std::string file;
  std::uint32_t line = 0;
  std::uint32_t column = 0;
  std::string message;
};

// "file:line:column: message", with what is unknown left out.
std::string FormatDiagnostic(const Diagnostic& diagnostic);

// One file's text and the name its diagnostics use.
struct SourceText {
  std::string name;
  std::string text;
};

// Parses, merges and validates files already read, in order; the anchor
// is the enrollment anchor's path, which no storage role may equal,
// contain or lie inside. No files at all yields the built-in defaults.
std::expected<NodeConfig, std::vector<Diagnostic>> ParseNodeConfig(
    std::span<const SourceText> files, const std::filesystem::path& anchor);

struct LoadOptions {
  // The main file; its drop-in directory is the same path with ".toml"
  // replaced by ".d". It must end in ".toml".
  std::filesystem::path main_file{kDefaultConfigFile};
  // Only the default main file may be absent (its fragments alone, or
  // nothing at all, then form the document; D-063): its reader says so.
  bool main_file_optional = false;
  std::filesystem::path anchor{kDefaultAnchor};
};

// Reads the main file and every "*.toml" file in the drop-in directory,
// in bytewise order, skipping other names and not recursing (each must be
// a regular file, through links or not), then parses them as
// ParseNodeConfig does.
std::expected<NodeConfig, std::vector<Diagnostic>> LoadNodeConfig(const LoadOptions& options);

}  // namespace llmp::config

#endif  // LLMP_CONFIG_NODE_CONFIG_H_
