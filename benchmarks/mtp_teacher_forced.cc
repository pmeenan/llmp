// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Teacher-forced full-vocabulary scores of an MTP drafter composed with its
// target (tests/support/mtp_teacher_forced.h): the D-gate's draft-logit
// check (docs/experiments/m35-qwen38-27b-mtp). Writes one JSON line a scored
// position in the reference dumper's row format
// (tools/reference/mtp_logits.cc), which mtp.sh wraps as an llmp-logits/1
// dump, and the effective settings as JSON on stdout. Manual, never CTest.
//
// usage: llmp_mtp_teacher_forced STORE TARGET DRAFTER IDS.i32 OUT.jsonl CHUNK TOPK CONTEXT

#include "mtp_teacher_forced.h"

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  namespace mtp = llmp::test_support::mtp;
  umask(0077);
  if (argc != 9 && argc != 10) {
    std::cerr << "usage: llmp_mtp_teacher_forced STORE TARGET DRAFTER IDS.i32 OUT.jsonl CHUNK "
                 "TOPK CONTEXT [ARCHITECTURE]\n";
    return 2;
  }
  std::vector<std::int32_t> ids;
  {
    std::ifstream in(argv[4], std::ios::binary);
    std::vector<char> raw;
    if (in) raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (!in || raw.size() % 4 != 0 || raw.size() < 12) {
      std::cerr << "IDS.i32 is not three or more int32 IDs\n";
      return 2;
    }
    ids.resize(raw.size() / 4);
    std::memcpy(ids.data(), raw.data(), raw.size());
  }
  const mtp::Options options{.store = argv[1],
                             .target = argv[2],
                             .drafter = argv[3],
                             .architecture = argc == 10 ? argv[9] : "qwen35",
                             .chunk = static_cast<std::uint32_t>(std::stoul(argv[6])),
                             .context = static_cast<std::uint32_t>(std::stoul(argv[8])),
                             .top_k = std::stoi(argv[7]),
                             .scratch = std::filesystem::path(argv[5]).parent_path()};
  std::FILE* out = std::fopen(argv[5], "wx");
  if (out == nullptr) {
    std::cerr << "OUT.jsonl must be new\n";
    return 2;
  }
  const auto rows = mtp::TeacherForced(options, ids);
  if (rows) {
    for (const auto& row : *rows) {
      std::fprintf(
          out, "{\"document\":0,\"position\":%zu,\"target\":%d,\"target_logprob\":%.17g,\"top\":[",
          row.position, row.target, row.target_logprob);
      for (std::size_t t = 0; t < row.top.size(); ++t)
        std::fprintf(out, "%s[%d,%.17g]", t ? "," : "", row.top[t].first, row.top[t].second);
      std::fprintf(out, "]}\n");
    }
  }
  const bool closed = std::fclose(out) == 0;
  if (!rows || !closed) {
    std::cerr << "REFUSAL " << (!rows ? rows.error() : "OUT.jsonl write failed") << '\n';
    return 1;
  }
  std::cout << "{\"chunk\":" << options.chunk << ",\"context\":" << options.context
            << ",\"first_drafter_position\":1,\"log_softmax\":\"float64\"}\n";
  return 0;
}
