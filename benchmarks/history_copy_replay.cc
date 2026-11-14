// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Replays history-copy proposals (execution/history_drafts.h) over recorded
// greedy transcripts and prints acceptance and accepted length per category.
// Under greedy decoding the replay is exact: a proposal is accepted exactly
// when it equals the token the model produced there, so no model runs here
// (docs/experiments/m35-history-copy-drafts/).
//
// Input, one transcript a line: `<category> <prompt_tokens> <id> <id> ...`
// (prompt ids, then the generated ids). Usage:
//   llmp_history_copy_replay TRANSCRIPTS.txt [--widths=1,2,3,7] [--min-ngram=2,3,4,6]

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "execution/history_drafts.h"

namespace {

namespace ex = llmp::execution;

struct Transcript {
  std::string category;
  std::size_t prompt = 0;
  std::vector<std::int32_t> ids;
};

struct Tally {
  std::size_t generated = 0, steps = 0, proposing_steps = 0, proposed = 0, accepted = 0;
  std::size_t full_runs = 0;  // proposing steps whose every proposal was accepted
  std::map<std::size_t, std::size_t> accepted_len;  // proposing steps by accepted length
};

std::vector<std::size_t> ParseList(const std::string& s) {
  std::vector<std::size_t> out;
  std::stringstream in(s);
  std::string item;
  while (std::getline(in, item, ',')) out.push_back(static_cast<std::size_t>(std::stoul(item)));
  return out;
}

Tally Replay(const Transcript& t, std::size_t width, std::size_t min_ngram) {
  Tally tally;
  tally.generated = t.ids.size() - t.prompt;
  std::size_t pos = t.prompt;
  const std::span<const std::int32_t> all(t.ids);
  ex::HistoryIndex index;
  while (pos < t.ids.size()) {
    ++tally.steps;
    // The history is every token before `pos`; the model's next token is ids[pos].
    // The serving rule (HistoryIndex) at its n-gram bounds; other minimums
    // scan the whole context with every occurrence's agreement.
    const auto history = all.subspan(0, pos);
    std::vector<ex::DraftProposal> proposals;
    if (min_ngram == ex::HistoryIndex::kMinNgram) {
      index.Sync(history);
      proposals = index.Propose(history, width);
    } else {
      proposals = ex::ProposeHistoryCopyDrafts(history, width, history.size(), 8, min_ngram);
    }
    std::size_t ok = 0;
    for (std::size_t d = 0; d < proposals.size(); ++d) {
      if (pos + d < t.ids.size() && proposals[d].token == t.ids[pos + d]) {
        ++ok;
      } else {
        break;
      }
    }
    if (!proposals.empty()) {
      ++tally.proposing_steps;
      tally.proposed += proposals.size();
      tally.accepted += ok;
      ++tally.accepted_len[ok];
      if (ok == proposals.size()) ++tally.full_runs;
    }
    pos += 1 + ok;
  }
  return tally;
}

void Add(Tally& into, const Tally& from) {
  into.generated += from.generated;
  into.steps += from.steps;
  into.proposing_steps += from.proposing_steps;
  into.proposed += from.proposed;
  into.accepted += from.accepted;
  into.full_runs += from.full_runs;
  for (const auto& [k, v] : from.accepted_len) into.accepted_len[k] += v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s TRANSCRIPTS.txt [--widths=..] [--min-ngram=..]\n", argv[0]);
    return 2;
  }
  std::vector<std::size_t> widths = {1, 2, 3, 7};
  std::vector<std::size_t> ngrams = {2, 3, 4, 6};
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.starts_with("--widths=")) widths = ParseList(a.substr(9));
    if (a.starts_with("--min-ngram=")) ngrams = ParseList(a.substr(12));
  }
  std::ifstream file(argv[1]);
  if (!file) {
    std::fprintf(stderr, "cannot read %s\n", argv[1]);
    return 2;
  }
  std::vector<Transcript> transcripts;
  std::string line;
  while (std::getline(file, line)) {
    std::stringstream in(line);
    Transcript t;
    if (!(in >> t.category >> t.prompt)) continue;
    std::int64_t id = 0;
    while (in >> id) t.ids.push_back(static_cast<std::int32_t>(id));
    if (t.ids.size() > t.prompt) transcripts.push_back(std::move(t));
  }

  // Cross-check: the production replay helper agrees with this loop at its defaults.
  for (const auto& t : transcripts) {
    const auto helper = ex::EvaluateHistoryCopyTranscript(t.ids, t.prompt, 3);
    const auto mine = Replay(t, 3, 4);
    if (helper.verification_steps != mine.steps || helper.total_accepted_tokens != mine.accepted) {
      std::fprintf(stderr, "replay disagrees with EvaluateHistoryCopyTranscript on %s\n",
                   t.category.c_str());
      return 1;
    }
  }

  std::printf("transcripts=%zu\n", transcripts.size());
  std::printf(
      "category,width,min_ngram,generated,steps,tokens_per_step,coverage,proposed,"
      "accepted,accept_rate,mean_accepted_per_proposing_step,full_run_rate\n");
  for (const std::size_t width : widths) {
    for (const std::size_t n : ngrams) {
      std::map<std::string, Tally> by;
      Tally all;
      for (const auto& t : transcripts) {
        const Tally r = Replay(t, width, n);
        Add(by[t.category], r);
        Add(all, r);
      }
      by["ALL"] = all;
      for (const auto& [cat, r] : by) {
        const double steps = static_cast<double>(r.steps);
        const double prop = static_cast<double>(r.proposed);
        const double ps = static_cast<double>(r.proposing_steps);
        std::printf("%s,%zu,%zu,%zu,%zu,%.4f,%.4f,%zu,%zu,%.4f,%.4f,%.4f\n", cat.c_str(), width, n,
                    r.generated, r.steps, static_cast<double>(r.generated) / steps, ps / steps,
                    r.proposed, r.accepted, prop > 0 ? static_cast<double>(r.accepted) / prop : 0.0,
                    ps > 0 ? static_cast<double>(r.accepted) / ps : 0.0,
                    ps > 0 ? static_cast<double>(r.full_runs) / ps : 0.0);
      }
    }
  }
  return 0;
}
