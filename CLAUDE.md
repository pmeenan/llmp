<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

@AGENTS.md

## Claude model tiers (Claude Code only)

AGENTS.md and docs/ name model tiers, not families, because other harnesses
and model families also work in this repo. In Claude Code they map to:

- **Frontier model** (heavy-path builders: kernels, lowering, graphs, paging,
  numerics; adversarial reviews; debugging): Opus.
- **Worker model** (ordinary slices: serving, API, config, importer mappings,
  tools, docs, reference scripts, gate runs; log and diff triage): Sonnet.
- **Cheapest model** (mechanical helpers: searches, inventories, reruns):
  Haiku or Sonnet at low effort.
- **Strongest available frontier agent** (rule 13's escalation when a parity
  gap resists): Fable at high effort.

Effort follows rule 13 (low mechanical, medium otherwise, high only after a
medium attempt failed); set it explicitly on every agent.
