// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/confidence_budget.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

namespace llmp::execution {

std::expected<std::vector<float>, std::string> ExtractDraftConfidences(
    std::span<const std::byte> outputs, std::uint32_t rows, bool device_tokens,
    std::size_t logit_width) {
  if (rows == 0) return std::vector<float>{};
  std::size_t prefix_bytes = 0;
  if (device_tokens) {
    prefix_bytes = std::size_t{rows} * sizeof(std::int32_t);
  } else {
    std::size_t elems = 0;
    if (__builtin_mul_overflow(std::size_t{rows}, logit_width, &elems) ||
        __builtin_mul_overflow(elems, sizeof(float), &prefix_bytes)) {
      return std::unexpected("draft confidence prefix size overflows");
    }
  }
  const std::size_t conf_bytes = std::size_t{rows} * sizeof(float);
  std::size_t required_bytes = 0;
  if (__builtin_add_overflow(prefix_bytes, conf_bytes, &required_bytes)) {
    return std::unexpected("draft confidence total size overflows");
  }
  if (outputs.size() < required_bytes) {
    return std::unexpected(
        std::format("outputs buffer too small for draft confidences (got {} bytes, need {} bytes)",
                    outputs.size(), required_bytes));
  }
  std::vector<float> conf(rows);
  std::memcpy(conf.data(), outputs.data() + prefix_bytes, conf_bytes);
  for (std::size_t i = 0; i < rows; ++i) {
    const float c = conf[i];
    if (!std::isfinite(c) || c < 0.0F || c > 1.0F) {
      return std::unexpected(
          std::format("confidence score at row {} out of [0, 1] bounds or non-finite: {}", i, c));
    }
  }
  return conf;
}

std::uint32_t AdmitDraftsByConfidence(std::span<const float> row_confidences, float threshold) {
  const double th = std::clamp(static_cast<double>(threshold), 0.0, 1.0);
  double cum = 1.0;
  std::uint32_t admitted = 0;
  for (const float c : row_confidences) {
    if (!std::isfinite(c) || c < 0.0F || c > 1.0F) break;
    cum *= static_cast<double>(c);
    if (cum < th) break;
    ++admitted;
  }
  return admitted;
}

std::vector<std::uint32_t> ChooseWaveConfidenceBudgets(
    std::span<const std::span<const float>> slot_confidences,
    std::span<const double> wave_row_costs, float min_cumulative_confidence) {
  const std::size_t slots = slot_confidences.size();
  std::vector<std::uint32_t> budgets(slots, 0);
  if (slots == 0 || wave_row_costs.empty() || !(wave_row_costs[0] > 0.0)) return budgets;
  const double floor = std::clamp(static_cast<double>(min_cumulative_confidence), 0.0, 1.0);
  // Each slot's admissible cumulative confidences, a non-increasing prefix.
  std::vector<std::vector<double>> cumulative(slots);
  for (std::size_t s = 0; s < slots; ++s) {
    double p = 1.0;
    for (const float c : slot_confidences[s]) {
      if (!std::isfinite(c) || c < 0.0F || c > 1.0F) break;
      p *= static_cast<double>(c);
      if (p < floor) break;
      cumulative[s].push_back(p);
    }
  }
  // The rows in the order they are added: the highest next cumulative of any
  // slot (each slot's are non-increasing, so every prefix of this order is
  // the r rows of most expected tokens under the prefix rule).
  std::vector<std::uint32_t> next(slots, 0);
  std::vector<std::size_t> order;
  for (;;) {
    std::size_t pick = slots;
    for (std::size_t s = 0; s < slots; ++s) {
      if (next[s] < cumulative[s].size() &&
          (pick == slots || cumulative[s][next[s]] > cumulative[pick][next[pick]]))
        pick = s;
    }
    if (pick == slots || order.size() + 1 >= wave_row_costs.size()) break;
    order.push_back(pick);
    ++next[pick];
  }
  double tokens = static_cast<double>(slots);
  double best = tokens / wave_row_costs[0];
  std::size_t best_rows = 0;
  std::ranges::fill(next, 0U);
  for (std::size_t r = 1; r <= order.size(); ++r) {
    const std::size_t s = order[r - 1];
    tokens += cumulative[s][next[s]++];
    const double cost = wave_row_costs[r];
    if (!(cost > 0.0)) continue;
    if (tokens / cost > best) {
      best = tokens / cost;
      best_rows = r;
    }
  }
  for (std::size_t r = 0; r < best_rows; ++r) ++budgets[order[r]];
  return budgets;
}

std::vector<double> BudgetCostsByTotalRows(
    std::span<const std::pair<std::uint32_t, double>> points) {
  if (points.empty()) return {};
  std::vector<std::pair<std::uint32_t, double>> at(points.begin(), points.end());
  for (const auto& [rows, cost] : at)
    if (!(cost > 0.0) || !std::isfinite(cost)) return {};
  std::ranges::sort(at);
  for (std::size_t i = 1; i < at.size(); ++i)
    if (at[i].first == at[i - 1].first) return {};
  std::vector<double> costs(std::size_t{at.back().first} + 1);
  for (std::uint32_t r = 0; r < costs.size(); ++r) {
    if (r <= at.front().first) {
      costs[r] = at.front().second;
      continue;
    }
    const auto hi = std::ranges::lower_bound(at, r, {}, &std::pair<std::uint32_t, double>::first);
    const auto lo = hi - 1;
    const double t =
        static_cast<double>(r - lo->first) / static_cast<double>(hi->first - lo->first);
    costs[r] = lo->second + (t * (hi->second - lo->second));
  }
  return costs;
}

std::expected<std::vector<std::vector<double>>, std::string> ParseBudgetCostTable(
    std::string_view text, std::size_t max_width) {
  std::vector<std::vector<double>> costs(max_width + 1);
  const std::string_view all = text;
  const auto bad = [all] {
    return std::unexpected(
        std::format("the confidence budget table \"{}\" is not W:R=cost,...;...", all));
  };
  if (text.empty() || text.back() == ';') return bad();
  while (!text.empty()) {
    const std::size_t end = std::min(text.find(';'), text.size());
    const std::string_view part = text.substr(0, end);
    text.remove_prefix(std::min(end + 1, text.size()));
    const std::size_t colon = part.find(':');
    std::uint32_t width = 0;
    if (colon == std::string_view::npos || colon == 0 ||
        std::from_chars(part.data(), part.data() + colon, width).ptr != part.data() + colon ||
        width == 0 || width > max_width || !costs[width].empty())
      return bad();
    std::vector<std::pair<std::uint32_t, double>> points;
    std::string_view rest = part.substr(colon + 1);
    if (!rest.empty() && rest.back() == ',') return bad();
    while (!rest.empty()) {
      const std::size_t comma = std::min(rest.find(','), rest.size());
      const std::string_view point = rest.substr(0, comma);
      rest.remove_prefix(std::min(comma + 1, rest.size()));
      const std::size_t eq = point.find('=');
      std::uint32_t rows = 0;
      double cost = 0;
      if (eq == std::string_view::npos || eq == 0 || eq + 1 == point.size() ||
          std::from_chars(point.data(), point.data() + eq, rows).ptr != point.data() + eq ||
          std::from_chars(point.data() + eq + 1, point.data() + point.size(), cost).ptr !=
              point.data() + point.size())
        return bad();
      points.emplace_back(rows, cost);
    }
    costs[width] = BudgetCostsByTotalRows(points);
    if (costs[width].empty()) return bad();
  }
  return costs;
}

std::string FormatDraftCalibrationRecord(const DraftCalibrationRecord& record) {
  std::string out = std::format(
      R"({{"slot":{},"wave":{},"us":{},"width":{},"pos":{},"accepted":{},"judged":{},"sampled":{},"c":[)",
      record.slot, record.wave, record.micros, record.wave_width, record.position, record.accepted,
      record.judged, record.sampled ? "true" : "false");
  for (std::size_t i = 0; i < record.confidences.size(); ++i) {
    const float c = record.confidences[i];
    if (i != 0) out += ',';
    // A non-finite score is written as null (JSON has no NaN); 9 significant
    // digits read back every F32 exactly.
    out += std::isfinite(c) ? std::format("{:.9g}", c) : std::string("null");
  }
  out += "]}";
  return out;
}

std::expected<std::unique_ptr<DraftCalibrationLog>, std::string> DraftCalibrationLog::Open(
    const std::filesystem::path& path) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): POSIX open
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open the draft calibration log {}: {}",
                                       path.string(), std::strerror(errno)));
  }
  std::FILE* file = ::fdopen(fd, "a");
  if (file == nullptr) {
    const int error = errno;
    ::close(fd);
    return std::unexpected(std::format("cannot open the draft calibration log {}: {}",
                                       path.string(), std::strerror(error)));
  }
  return std::unique_ptr<DraftCalibrationLog>(new DraftCalibrationLog(file));
}

DraftCalibrationLog::~DraftCalibrationLog() {
  if (file_ != nullptr) (void)std::fclose(file_);
}

bool DraftCalibrationLog::Write(const DraftCalibrationRecord& record) {
  if (failed_ || file_ == nullptr) return false;
  std::string line = FormatDraftCalibrationRecord(record);
  line += '\n';
  if (std::fwrite(line.data(), 1, line.size(), file_) != line.size() || std::fflush(file_) != 0) {
    failed_ = true;
    return false;
  }
  ++written_;
  return true;
}

}  // namespace llmp::execution
