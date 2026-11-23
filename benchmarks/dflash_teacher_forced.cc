// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Teacher-forced draft scores and selector walks of a DFlash2 drafter
// composed with its target (tests/support/dflash_teacher_forced.h): the
// D-gate's draft-logit check (docs/experiments/m35-qwen38-27b-dflash2).
// Writes one JSON line a scored block row in the reference dumper's row
// format (tools/reference/dflash_logits.cc: document = depth - 1), which
// dflash.sh wraps as an llmp-logits/1 dump, one line an anchor's walk, and
// the effective settings as JSON on stdout. Manual, never CTest.
//
// usage: llmp_dflash_teacher_forced STORE TARGET DRAFTER IDS.i32 ROWS.jsonl WALK.jsonl
//            FIRST LAST MASK BLOCK CHUNK CONTEXT

#include "dflash_teacher_forced.h"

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
  namespace dflash = llmp::test_support::dflash;
  umask(0077);
  if (argc != 13 && argc != 15) {
    std::cerr << "usage: llmp_dflash_teacher_forced STORE TARGET DRAFTER IDS.i32 ROWS.jsonl "
                 "WALK.jsonl FIRST LAST MASK BLOCK CHUNK CONTEXT [ARCH CONTAINER]\n";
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
  const dflash::Options options{.store = argv[1],
                                .target = argv[2],
                                .drafter = argv[3],
                                .architecture = argc == 15 ? argv[13] : "qwen35",
                                .container = argc == 15 ? argv[14] : "gguf",
                                .chunk = static_cast<std::uint32_t>(std::stoul(argv[11])),
                                .context = static_cast<std::uint32_t>(std::stoul(argv[12])),
                                .block = static_cast<std::uint32_t>(std::stoul(argv[10])),
                                .mask = static_cast<std::int32_t>(std::stol(argv[9])),
                                .first = std::stoul(argv[7]),
                                .last = std::stoul(argv[8]),
                                .top_k = 20,
                                .scratch = std::filesystem::path(argv[5]).parent_path()};
  std::FILE* out = std::fopen(argv[5], "wx");
  std::FILE* walk = std::fopen(argv[6], "wx");
  if (out == nullptr || walk == nullptr) {
    std::cerr << "ROWS.jsonl and WALK.jsonl must be new\n";
    return 2;
  }
  const auto result = dflash::TeacherForced(options, ids);
  if (result) {
    for (const auto& row : result->rows) {
      std::fprintf(out,
                   "{\"document\":%u,\"position\":%zu,\"target\":%d,\"target_logprob\":%.17g,"
                   "\"top\":[",
                   row.depth - 1, row.position, row.target, row.target_logprob);
      for (std::size_t t = 0; t < row.top.size(); ++t)
        std::fprintf(out, "%s[%d,%.17g]", t ? "," : "", row.top[t].first, row.top[t].second);
      std::fprintf(out, "]}\n");
    }
    for (const auto& w : result->walks) {
      std::fprintf(walk, "{\"anchor\":%zu,\"rows\":[", w.anchor);
      for (std::size_t i = 0; i < w.tokens.size(); ++i)
        std::fprintf(walk, "%s{\"token\":%d}", i ? "," : "", w.tokens[i]);
      std::fprintf(walk, "]}\n");
    }
  }
  const bool closed = std::fclose(out) == 0 && std::fclose(walk) == 0;
  if (!result || !closed) {
    std::cerr << "REFUSAL " << (!result ? result.error() : "an output write failed") << '\n';
    return 1;
  }
  std::cout << "{\"chunk\":" << options.chunk << ",\"context\":" << options.context
            << ",\"block\":" << options.block << ",\"mask\":" << options.mask
            << ",\"first\":" << options.first << ",\"last\":" << options.last
            << ",\"target_steps\":\"one row a step from the first anchor\","
               "\"log_softmax\":\"float64\"}\n";
  return 0;
}
