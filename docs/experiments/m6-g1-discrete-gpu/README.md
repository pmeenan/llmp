<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Discrete-GPU A→B→A, partial retention, and entry spill (M6 G1)

Secondary target check (D-082; not an M6 exit criterion) on the workstation's
discrete NVIDIA GeForce RTX 3080 Ti (12 GiB VRAM, `sm_86`, driver `595.112.07`,
CUDA 13.2, 62 GiB host RAM; `x86_64`, narrow `-DLLMP_CUDA_ARCHITECTURES=86`
build of `be5d3754b` plus the fix below). Zero Spark usage.

## Artifacts and configuration

Real v1 artifacts already staged in `~/.local/share/llmp/artifacts/`:

- **`qwen8`**: `df49cfd0ea1337f6c81f0e22a8dbce0104084141634f20eb1c7e45a5c2eaca8b`
  (`Qwen_Qwen3-8B-Q4_0`, 2,291 weight extents, `4.78 GB` / `4,804,575,232 B`)
- **`gemma4`**: `e264d9bce63e81f6c115528d4dfe7d85c5ef200aaecc2ad7e1cc115deabd45fa`
  (`gemma-4-E2B-it-Q4_K_M`, 1,493 weight extents, `3.08 GB` / `3,131,047,936 B`)

Note: `~/.local/share/llmp/artifacts/48b0b695…` (`Llama-3.2-1B-Instruct-Q4_K_M`)
is a pre-SelfArt directory rejected at startup (`identity: the artifact name is
not its identity's digest`).

Common settings: `[memory] mode = "shared"`, `spill_budget_gib = 16`,
`keep_across_restart = true`, `retention_hours = 168`, `context = 8192`,
`max_slots = 2`. Under a user shell without systemd `RLIMIT_MEMLOCK`, zone
buffer registration fell back to unregistered I/O (`Cannot allocate memory`).

## Discrete-GPU bug found and fixed

Setting `[memory] budget_gib` below the host `StartupBootstrapBytes` parser
loan (~9 GiB) refused startup on discrete GPUs:

- `budget_gib = 6`: `invalid startup host allowance or execution cap`
- `budget_gib = 10`: `model gemma4: compiler admission exceeds the node cap`

Cause: `Server::Start()` (`src/runtime/serving.cc`) clamped the **host**
`startup_cap_` by `config_.memory.budget_gib` before checking
`QueryDeviceFacts()`. On discrete GPUs, `budget_gib` bounds device VRAM while
the startup parser loan and compiler metadata live in host RAM.

Fix:

- Added `StartupHostExecutionCap()` in `src/runtime/memory_policy.{h,cc}`:
  applies `budget_gib` to the host startup cap only when `unified` is true
  (preserving unified-memory behavior and explicit diagnostic caps).
- Applied `budget_gib` to `device_startup_cap_` in `src/runtime/serving.cc`
  alongside `budget_` so discrete startup residency decisions respect the
  configured VRAM budget.
- Regression test: `MemoryPolicy.StartupHostExecutionCapDoesNotClampDiscreteHostLoanByVramBudget`
  in `tests/unit/memory_modes_test.cc` (`memory_modes_test`: 47/47 passed).

## Measurements

### 1. Bounded `swap-table` (`budget_gib = 8`, `history_rows = 0`, 2,048 context tokens, 32 continued)

`budget = 8,589,934,592 B` (`8.00 GiB`), `dynamic_budget = 12,804,054,280 B`
(`11.92 GiB`), `fixed = 2,062,441,736 B` (`1.92 GiB`), `memory_mode = "shared"`,
`reserve_available = 0`, `created_backings = 3,463`, `released_backings = 429`,
`live_backings = 3,034`, `problems = []` (all **12/12** rows `exact = true`,
`state_exact = true`).

| Pair | Transition | Total (s) | Evict (s) | Restore (s) | Page-in (s) | Read (GB) | Rate (GB/s) | Spilled (MB) | Retained in / out (GB) | Displaced wt (GB) | Handed off | First out (s) | Graphs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `qwen8 ↔ gemma4` | A→B first (2048) | 0.850 | 0.261 | 0.000 | 0.453 | 3.08 | 6.80 | 301.99 | 0.00 / 2.72 | 2.09 | 1,228 | 0.136 | 0 |
| `qwen8 ↔ gemma4` | B→A first (2048) | 0.380 | 0.003 | 0.044 | 0.296 | 2.41 | 7.12 | 0.00 | 2.69 / 0.52 | 2.61 | 1,243 | 0.037 | 1 cap, 30 replay |
| `qwen8 ↔ gemma4` | A→B prepared (2048) | 0.674 | 0.258 | 0.000 | 0.402 | 2.71 | 6.73 | 301.99 | 0.37 / 2.69 | 2.12 | 1,243 | 0.013 | 0 |
| `qwen8 ↔ gemma4` | B→A prepared (2048) | 0.365 | 0.003 | 0.043 | 0.298 | 2.41 | 7.08 | 0.00 | 2.69 / 0.52 | 2.61 | 1,243 | 0.020 | 31 replay |
| `qwen8 ↔ gemma4` | A→B prepared (0) | 0.422 | 0.004 | 0.000 | 0.402 | 2.71 | 6.73 | 0.00 | 0.37 / 2.69 | 2.12 | 1,314 | 0.016 | 0 |
| `qwen8 ↔ gemma4` | B→A prepared (0) | 0.356 | 0.003 | 0.000 | 0.297 | 2.11 | 7.10 | 0.00 | 2.69 / 0.83 | 2.30 | 1,098 | 0.055 | 1 eager |
| `gemma4 ↔ qwen8` | A→B first (2048) | 0.386 | 0.032 | 0.000 | 0.320 | 2.27 | 7.10 | 31.46 | 2.52 / 0.71 | 2.42 | 1,171 | 0.033 | 0 |
| `gemma4 ↔ qwen8` | B→A first (2048) | 0.388 | 0.003 | 0.005 | 0.351 | 2.40 | 6.75 | 0.00 | 0.71 / 2.54 | 2.27 | 1,171 | 0.028 | 1 cap, 30 replay |
| `gemma4 ↔ qwen8` | A→B prepared (2048) | 0.371 | 0.033 | 0.000 | 0.320 | 2.27 | 7.10 | 31.46 | 2.52 / 0.71 | 2.42 | 1,171 | 0.017 | 0 |
| `gemma4 ↔ qwen8` | B→A prepared (2048) | 0.369 | 0.003 | 0.006 | 0.350 | 2.40 | 6.75 | 0.00 | 0.71 / 2.54 | 2.27 | 1,171 | 0.009 | 31 replay |
| `gemma4 ↔ qwen8` | A→B prepared (0) | 0.351 | 0.004 | 0.000 | 0.323 | 2.27 | 7.03 | 0.00 | 2.52 / 0.71 | 2.42 | 1,176 | 0.023 | 0 |
| `gemma4 ↔ qwen8` | B→A prepared (0) | 0.396 | 0.004 | 0.000 | 0.352 | 2.37 | 6.74 | 0.00 | 0.71 / 2.57 | 2.24 | 1,155 | 0.040 | 1 eager |

State-restore rate (SSD → host staging → device VMM over PCIe) for `qwen8`'s
`301,989,888 B` (`288 MiB`): **`7.02 GB/s`** (`0.043 s`, prepared). Weight
page-in rate: **`6.73–7.12 GB/s`**.

*(Auto-budget control, `11.83 GiB`, `qwen8 ↔ gemma4`: both models' weights fit
resident together; `B→A` prepared took `0.063 s` with `0 B` weights re-read and
`state_exact = true`. With default `history_rows = 15` on `qwen8`, `state_exact`
remained `true` and all 32 tokens matched (`5/26/26` vs `5/26/26`), but 31/32
raw logit rows differed by floating-point drift; with `history_rows = 0`, all
12/12 rows were bit-exact.)*

### 2. End-to-end HTTP A→B→A + `entries/` spill + idle release (`budget_gib = 8`, `idle_release_seconds = 4`)

**`gemma4` (A, 4,527-token prompt) → `qwen8` (B) → `gemma4` (A, `llmp-continuation`):**

- **A1** (`gemma4`): `4,527` prompt tokens (`0` cached), `0.933 s`, VRAM `564 → 3,986 MiB`.
- **What-if before B** (`POST /llmp/v1/node/what-if`): `path = "swap"`,
  `out = ["gemma4"]`, `written_back_bytes = 56,623,104`, `needed_bytes = 1,995,366,080`,
  `selected_bytes = 1,996,488,704` (`952` of `1,495` idle weight extents).
- **B1** (`qwen8`): matched what-if exactly on reclaim #1 (`952` extents,
  `1,996,488,704 B`), then reclaimed `84` more extents on state/plan/graph growth;
  left `gemma4` with `958,398,464 B` (`30.6%`) weights retained resident and
  spilled **`48,234,496 B` (`46.0 MiB`)** onto the unified store
  (`entries/slab-0.spill`, no legacy per-slot files) in `0.0358 s` (`1.35 GB/s`).
  VRAM `6,768 MiB` (`occupancy = 8,582,520,512 B <= 8,589,934,592 B`).
- **A2** (`gemma4`, continuing A1 with `llmp-continuation`):
  - **Correctness**: `'ALPHA-7742-ZEBRA' == 'ALPHA-7742-ZEBRA'` (matches fresh
    unswapped server output).
  - **Reuse without recomputing**: `cached_tokens = 4,529`, `cache_write_tokens = 28`
    (`99.4%` reused; `4,555` total `prefill_rows` across A1+A2).
  - **Digest-checked restore**: `llmp_restores_total{model_name="gemma4"} = 1`,
    `llmp_restored_bytes_total{model_name="gemma4"} = 48,234,496` (exact match
    with spilled bytes) in `0.0145 s` (`3.32 GB/s`).
  - **Latency**: `0.430 s` total (vs `0.933 s` cold A1 prefill, `0.073 s`
    warm resident A2 on fresh server), VRAM `6,784 MiB`.
- **Landing zone (reported apart from device budget)**:
  `occupancy.by_class.staging = 42,246,912 B` (`40.29 MiB`, host-NUMA VMM).
- **Idle release** (`idle_release_seconds = 4`):
  `released working set (idle timeout) [evicted=gemma4, spilled=54.0 MiB, reclaimed=6206.0 MiB, released_backings=3105]`;
  `weights = 0`, `live_state = 0`, `scratch = 0`, only `runtime` (`2.04 GB`) +
  `staging` (`42.25 MB`) left; `nvidia-smi` VRAM dropped **`6,784 → 596 MiB`**
  (within `32 MiB` of post-start `564 MiB`).

Also verified **`qwen8 → gemma4 → qwen8` HTTP** (`budget_gib = 8`): what-if matched
actual reclaim #1 byte-for-byte (`needed = 1,800,330,504`, `selected = 1,801,453,568`,
`859` extents evicted, `1,432` retained); `entries/slab-0.spill` held
`754,974,720 B` (`720 MiB`, written in `0.505 s`, `1.50 GB/s`); idle release
dropped VRAM `6,794 → 596 MiB` and `weights/live_state/scratch = 0` (`qwen8`'s
reply hit `<think>` within `max_tokens = 24`, so A2 reuse was verified via
`gemma4` above and `swap-table` for both directions).

## Not run here

- Full `mise run test -- native --gpu` suite (only `llmp-runtime` and
  `memory_modes_test` were built and run due to `22 GiB` free disk on `/`).
- Spark hosts (`spark`, `spark-b`) were not used.
