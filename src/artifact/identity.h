// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Artifact identity and content (slice StableID, owner 2026-11-17; D-138,
// docs/artifact-format.md "Identity and content"). Two digests describe a
// published artifact or composition:
//
// - Its ID, the store directory's name and what configurations, tests,
//   catalogs and peers name: the SHA-256 of its identity document, built
//   from the manifest's model/quant identity alone. For an artifact: the
//   model's architecture, container and expert count, the layout profile
//   and its version, the importer's mapping architecture, its options digest
//   and variant tag, and the (name, SHA-256) set of the source's weight
//   files. For a composition: its architecture, options digest, variant tag
//   and (role, component ID) list. The importer's version and build, the
//   mapping version, transformations (relayouts), kept metadata files and
//   the produced files' digests are not part of it, so a re-import after an
//   importer change keeps the ID and replaces the earlier content.
// - Its content digest, the artifact's version: the SHA-256 of the canonical
//   manifest with `importer.build` read as "unknown" (D-120). The manifest
//   lists every produced file's and chunk's digest, so the content digest
//   names the exact bytes. It is recorded beside the manifest in
//   `content.sha256`, checked on every open, and is what D-054's archive
//   and replication verify bytes against, together with the ID.

#ifndef LLMP_ARTIFACT_IDENTITY_H_
#define LLMP_ARTIFACT_IDENTITY_H_

#include <optional>
#include <string>
#include <string_view>

#include "artifact/json.h"
#include "base/sha256.h"

namespace llmp::artifact {

// The record of the content digest in an artifact's or composition's root:
// 64 lowercase hex characters and a newline.
inline constexpr std::string_view kContentRecord = "content.sha256";

// Whether a source file name is a weight file (it holds tensors): the
// identity's sources. Kept metadata (configs, tokenizers, templates) is not.
struct IdentityPartition {
  std::string base_model_id{}, assignment_sha256{};
  std::uint32_t rank = 0, world_size = 0;
};
std::optional<IdentityPartition> ReadIdentityPartition(json::Value manifest);
bool IsWeightSourceName(std::string_view name);

// The canonical identity document of a manifest (artifact or composition),
// or nullopt when the manifest does not carry the identity's members with
// their expected kinds. Exposed so tests and tools can show what an ID hashes.
std::optional<std::string> IdentityDocument(json::Value manifest);

// The ID: SHA-256 of IdentityDocument, as 64 lowercase hex characters.
std::optional<std::string> StableId(json::Value manifest);

// The content digest (D-120's canonical-manifest digest), as hex.
std::string ContentDigestHex(json::Value manifest);

// What `content.sha256` holds for a content digest.
std::string ContentRecord(std::string_view content_hex);

}  // namespace llmp::artifact

#endif  // LLMP_ARTIFACT_IDENTITY_H_
