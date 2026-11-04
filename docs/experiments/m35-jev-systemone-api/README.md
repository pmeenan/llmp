<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Jev `/v1/systemone` Decision API & Joint Prompt/Confidence Contract (Spike 31)

> **Status (slice 0h, 2026-11-03):** `ComputeSystemOneDecision` and `Service::SystemOne` no longer exist; the request parser, per-question evaluation, prompt rendering and JSON formatting are in `src/runtime/api_systemone.cc`, and `POST /v1/systemone` refuses every model with `400` (no decision pipeline is served).

This experiment report documents the design, implementation, and empirical verification of the M3.5 plan item **"Decision models over the Jev API"** (`docs/plan.md` lines 2227–2252; Spike 31; `docs/m35-families.md` lines 1111–1186; `docs/decisions.md` D-101 and D-102 2026-10-03 intake bounds revision).

## Governing Architecture & Decisions

1. **D-101 (`POST /v1/systemone`):**
   Exposes the decision model route wire-compatible with TypeSafe's Jev / SystemOne OpenAPI 0.2.0 specification (`state`, `questions` of kinds `noul`, `choice`, `score`, returning `answers`, `usage`, and `model` with no retained conversation state).
2. **D-102 (Intake Bounds Revision, 2026-10-03):**
   Workers AI's fixed 1–64 question count and 4-image limits are **not** adopted. TypeSafe's wire ranges stay (`2..255` unique options for `choice`, `2..10` levels for `score`), and request bytes/context bound the intake. The route supports >64 questions.
3. **Confidence Mathematics:**
   TypeSafe's published confidence formulas are emitted alongside `top_probability` ($p_{\max}$):
   - **`kNoul`:** $p_{\text{true}} = P(\text{true})$, $\text{top\_probability} = \max(p_{\text{false}}, p_{\text{true}})$, $\text{confidence} = \text{clamp}((\text{top\_probability} - 0.5) / 0.5, 0.0, 1.0) = |2 p_{\text{true}} - 1|$.
   - **`kChoice`:** for $n$ options, $\text{confidence} = \text{clamp}((\text{top\_probability} - 1/n) / (1 - 1/n), 0.0, 1.0)$.
   - **`kScore`:** expected value $\mu = \sum_{i=0}^{n-1} (i + 1) p_i$, mean absolute deviation $\text{MAD} = \sum_{i=0}^{n-1} p_i |(i + 1) - \mu|$, maximum possible MAD for support $\{1, \dots, n\}$ is $\text{max\_MAD} = (n - 1) / 2.0$, and distance-normalized confidence is $\text{clamp}(1.0 - \text{MAD} / \text{max\_MAD}, 0.0, 1.0)$.
4. **Deterministic Prompt Rendering & Span Tracking:**
   Clef joint schema models execute a single prefill pass over a joint prompt without cache retention. The prompt deterministic text formats the state, then each question's prompt/instructions/criteria and each option, computing exact byte spans (`state_span`, `question_spans`, and `option_spans`).

## Implementation Details

### 1. Data Structures & Contract (`src/runtime/api.h`)
- Defined `enum class SystemOneQuestionType : std::uint8_t { kNoul, kChoice, kScore }`.
- Defined `SystemOneQuestion`, `SystemOneRequest`, `SystemOneAnswer`, `SystemOneResult`, and `SystemOneRenderedPrompt`.
- Declared:
  - `ParseSystemOneRequest(std::string_view body, RequestMemory* memory = nullptr)`
  - `RequestBytes(const SystemOneRequest& request)`
  - `EvaluateSystemOneQuestion(const SystemOneQuestion& question, std::span<const double> option_logits)`
  - `RenderSystemOnePrompt(const SystemOneRequest& request)`
  - `SystemOneJson(std::string_view id, std::string_view model, const SystemOneResult& result)`

### 2. Request Parsing, Bounds & Serialization (`src/runtime/api.cc`)
- **`ParseSystemOneRequest`:**
  - Charges working bytes `json::ParseWorkingBytes(body) + 2 * body.size()` to `RequestMemory` when supplied.
  - Validates `model` (`1..kMaxModelBytes`).
  - Validates `state`: accepts strings directly or serializes arbitrary JSON values (objects, arrays, primitives) to RFC 8259 JSON text via `base::json::AppendValue`.
  - Validates `questions`: accepts non-empty object keyed by question ID or non-empty array of question objects with `"id"`, preserving document order and refusing empty or duplicate IDs with 400.
  - Enforces D-102 wire bounds: permits arbitrarily large question counts (>64); requires 2..255 unique non-empty strings for `choice`; requires 2..10 levels for `score` (via integer and/or `legend`/`options` array); implicitly provides `{"false", "true"}` for `noul`.
  - Refuses `stream: true` with 400 (`invalid_request_error`).
  - Records unknown root and question fields in `ignored`.
- **`RequestBytes`:** Computes exact allocated heap bytes for `SystemOneRequest`.
- **`EvaluateSystemOneQuestion`:** Performs numerically stable softmax (subtracting $\max$ logit), computes `top_probability`, and applies TypeSafe's published confidence formulas.
- **`RenderSystemOnePrompt`:** Emits deterministic prompt text with exact byte spans for the state, question bodies, and options.
- **`SystemOneJson`:** Serializes results to TypeSafe OpenAPI 0.2.0 JSON, including `id`, `model`, `answers` (with `id`, `type`, `confidence`, `top_probability`, `probabilities`, typed `value`/`answer`, and `legend`), and `usage`.

### 3. Server HTTP Pipeline & Dispatch (`src/runtime/api_server.h`, `src/runtime/api_server_internal.h`, `src/runtime/api_connection.cc`, `src/runtime/api_dispatch.cc`)
- **`Backend::Decide`:** Added virtual method on `Backend` with default 501 `"decision models are unavailable"`.
- **`Server::Screen`:** Admits `POST /v1/systemone` alongside chat, completions, and messages routes.
- **`Server::OnRequest`:** Recognizes `systemone_route`, sets `sys1-` ID prefix, and flags `parse->systemone_route`.
- **`Server::Parse::Run`:** Parses request on parse thread via `ParseSystemOneRequest`, charging `RequestBytes` to request memory.
- **`Server::OnParsed`:** Validates model existence and text capability; renders prompt via `RenderSystemOnePrompt` and checks context `render_bytes` before queueing; disables streaming; constructs `Pending` with `.systemone_route = true`.
- **`Server::Serve`:** Dispatches `pending.systemone` directly to `backend_.Decide`, emits HTTP 200 with `SystemOneJson` (or `ErrorJson` on error), logs decision turn, calls `backend_.AfterResponse()`, and exits with zero retained conversation state.
- **Cooperative bypass:** Excludes `systemone_route` requests from joining multi-turn cooperative decoding cohorts (`look`, replacement, and next queue dispatchers).

## Verification Results

### 1. Unit Tests (`tests/unit/api_test.cc`)
All 12 newly implemented unit tests passed across 5 test suites (alongside all 173 pre-existing tests):
- `SystemOneRequest.ReadsHonoredFieldsAndTypes`: Verifies `noul`, `choice`, `score`, question instructions/criteria, and arbitrary JSON-object `state` serialization.
- `SystemOneRequest.AcceptsObjectAndArrayQuestionFormats`: Verifies document order preservation across both formats.
- `SystemOneRequest.EnforcesBoundsAndRejectsInvalid`: Verifies rejection of missing fields, empty questions, duplicate IDs, out-of-range options (<2 or >255), out-of-range score levels (<2 or >10), duplicate options, and `stream: true`.
- `SystemOneRequest.AcceptsMoreThan64Questions`: Confirms D-102 removes Workers AI's 64-question limit (tested with 70 questions).
- `SystemOneRequest.IgnoresUnknownFields`: Verifies recording of unknown root and question fields.
- `SystemOneEvaluation.NoulConfidenceAndProbabilities`: Uniform logits yield confidence $0.0$, top probability $0.5$; certain logits yield confidence $1.0$.
- `SystemOneEvaluation.ChoiceConfidenceAndProbabilities`: Uniform logits for 4 options yield confidence $0.0$; certain logits yield confidence $1.0$ and correct argmax answer.
- `SystemOneEvaluation.ScoreConfidenceAndExpectedValue`: Uniform logits for 3 levels yield $\mu = 2.0$ and confidence $1/3$; bimodal extremes yield confidence $0.0$; point mass yields confidence $1.0$.
- `SystemOnePrompt.RendersSpansAndCanonicalText`: Confirms exact byte offsets for state, questions, and options.
- `SystemOneJson.SerializesAnswersAndUsage`: Verifies OpenAPI 0.2.0 JSON structure.
- `ServerTest.AnswersASystemOneDecision`: Tests HTTP exchange against the test mock `FakeBackend` over `POST /v1/systemone` returning HTTP 200, ID starting with `sys1-`, and valid answers (production refuses `/v1/systemone` with `400 / invalid_model_type` for every model, in `Server::OnParsed` and in `NodeBackend::Decide`, until a decision pipeline is served; slice 0g removed the test-only `ClefDecisionHead` hook).
- `ServerTest.SystemOneRefusesContextLengthExceeded`: Verifies 400 refusal with param `"state"` when rendered prompt exceeds model's `render_bytes`.

### 2. Static Quality Checks
- `python3 tools/llmp_headers.py`: Passed (all files carry correct license headers and pragmas).
- `python3 tools/llmp_boundaries.py`: Passed (`763 files, 0 problem(s)`).
- `git diff --check`: Clean (no whitespace or conflict marker errors).
- `clang-format`: All modified files formatted according to repository guidelines.
