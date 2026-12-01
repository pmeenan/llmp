// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `llmp store reseal` (slice StableID-2, D-138): renames a store's pre-D-138
// artifacts and compositions, named by their content digest, to their stable
// IDs without re-importing them (docs/artifact-format.md "Resealing a store").
//
// A store directory is resealed only when it is provably a pre-D-138 one:
// its name is its canonical manifest's content digest, it carries no
// content.sha256, and the full reader accepts it in that form
// (Artifact::OpenLegacy). Its identity is completed only where provable:
// a missing importer.mapping_architecture (manifests before 2026-10-22) is
// derived when every registered mapping that could have produced the
// manifest's architecture from its container records one (architecture,
// version), FindImportMapping resolves to it and no image pipeline could have
// made it (its components record the pipeline's mapping); a draft-head
// drafter (its options digest predates draft_head_sha256) and anything
// unprovable is listed for re-import and left untouched, and so is every
// pre-D-138 component of a composition that is not resealed, and every
// directory of an ID whose existing directory does not open.
//
// The pre-D-138 directory is never modified. A resealed copy is built in
// the store's staging directory from hard links to its files and a new
// manifest.json and content.sha256, verified by the ordinary reader at its
// new ID and content, and renamed into place without replacing anything
// (or exchanged with an older one of its ID); only then is the old directory
// moved into staging and removed. Component artifacts publish before
// compositions, so an interrupted run never leaves a published composition
// pointing at an unrenamed component ID, and a rerun with the saved map's
// known pairs finishes publishing the compositions (a leftover old directory
// whose ID now exists with the same content is dropped as a duplicate).
//
// Several directories of one stable ID (re-imports by different importer
// versions): the same content is a duplicate and dropped; different content
// keeps the newest (the archive catalog's import event time, else the
// manifest's modification time) and drops the others, reported.

#ifndef LLMP_IMPORT_RESEAL_H_
#define LLMP_IMPORT_RESEAL_H_

#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "import/error.h"

namespace llmp::import {

struct ResealReport;

// NOLINTBEGIN(readability-redundant-member-init)
struct ResealOptions {
  std::filesystem::path store{};
  // Plan and report only; nothing in the store is written, not even its
  // lock or staging directory.
  bool dry_run = false;
  // The archive catalog's events directory (`<archive>/catalog/events`), for
  // import times; empty: modification times only.
  std::filesystem::path events{};
  // Pairs an earlier, interrupted run reported (its map's "artifacts"), for
  // compositions whose components it already resealed.
  std::map<std::string, std::string> known{};
  // Called once the plan is final and staged, before the first rename, with
  // the report as it will stand; false stops the run with nothing renamed.
  std::function<bool(const ResealReport&)> before_renames{};
};

struct ResealRefusal {
  std::string id{};
  std::string reason{};
};
struct ResealDrop {
  std::string id{};      // the directory removed (pre-D-138, or the replaced stable one)
  std::string kept{};    // the stable ID that stays
  std::string reason{};  // "duplicate", or why another content was kept
};
struct ResealReport {
  bool dry_run = false;
  // Every rename done (never in a dry run): only a complete map may be
  // applied to ID tables (tools/reseal-apply-map).
  bool complete = false;
  // Pre-D-138 ID -> stable ID, for every pre-D-138 directory resealed or
  // dropped beside its ID's kept content (and the known pairs carried over).
  std::map<std::string, std::string> artifacts{};
  std::vector<ResealRefusal> needs_reimport{};
  std::vector<ResealDrop> dropped{};
  // Pre-D-138 IDs whose mapping_architecture was derived.
  std::vector<std::string> derived{};
  std::size_t stable = 0;    // directories already named by their stable ID
  std::size_t resealed = 0;  // renamed to a stable ID (or would be, dry run)
};
// NOLINTEND(readability-redundant-member-init)

std::expected<ResealReport, Error> Reseal(const ResealOptions& options);

// The map document `llmp store reseal --map` writes:
// {"artifacts":{old:new},"complete":b,"derived":[...],"dropped":[...],
//  "dry_run":b,"needs_reimport":[...],"resealed":n,"stable":n}, canonical
// JSON and a newline.
std::string ResealMapJson(const ResealReport& report);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_RESEAL_H_
