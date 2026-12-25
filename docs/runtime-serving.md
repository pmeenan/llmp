<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Serving in the runtime (M3)

How `llmp-runtime` serves M3's models, since M3's swap path moved out of
the benchmark harnesses (D-096). The swap path itself, its measurements and
its checks are in [swap.md](experiments/fast-swap/swap.md); the decisions it
builds on are D-048 (tasks and lanes), D-081 (the landing zone), D-086 and
D-093 (jobs under a request's lease), D-090 (decode graphs at pinned
places) and D-094 (the runtime wake).

## Where the code lives

| Layer ([architecture](architecture.md#layers-and-dependency-rules)) | Module | What moved there |
| --- | --- | --- |
| Resource core | `scheduler/programs.h` | The task programs a driver posts: run, call, evict, a full swap (`SwapProgram`), a request's lease (`RequestProgram`), BP-S3's acquisition. Vendor-free; the fake backend's tests check them |
| Engine (new, above the kernels) | `engine/` | The paged node (`paged_node.h`: device 0's providers, streams, io_uring, one catalog domain, the landing zone, the scheduler and its lanes on their threads, the shared workspace and models' own workspaces, requests), weights as extents (`paged_weights.h`), Qwen3.8's n-gram rows (`ple_rows.h`), the model runner over step programs (`model_runner.h`). CUDA builds only (it links the kernels); it reaches the device through the providers and the device runtime (`providers/device_runtime.h`), never the CUDA runtime itself ([portability.md](portability.md)) |
| Services | `config` | The models a node serves: `[models.<name>]` (below) |
| Programs | `runtime` | `commands.h` (the serving commands' arguments, vendor-free) and `serving.h` (the configured models on one node, the full swap, each model's turns, the commands; CUDA builds, but an LLM's conversation code, `llm.cc`, and the serving adapters over the shared runner, `serving.h` and `engine_image.h`, build in every profile: [engine-backed models](#engine-backed-models)) |

The harnesses (`benchmarks/`) drive the same engine, and `tests/support`'s
`paged_node.h` and `paged_programs.h` name the node and the
programs (with `LaunchOnlyProgram`, which only tests post). Nothing in
`tests/support` is linked into a shipped binary, as before.

What productizing them changed: nothing in them depends on test support;
the programs are the scheduler's; every thread the node starts installs
its own signal stack first (D-074's crash policy); and failures are values
up to the command, which exits 1 with them in the log. Lifetimes stay as
the harnesses proved them (D-048): the node's driver posts a program to a
bounded control queue (waiting while it is full) and never returns while
the program, or a job it queued, may still refer to its frame. Each of
its waits watches the node's progress and asks its patience
([hang recovery](#hang-recovery)): when nothing moves it cancels the
request and waits for the drain, and if even that does not come the
process ends rather than free memory a job may still use (the service's
ladder exits for its supervisor; the commands' own patience, ten minutes
without progress each way, aborts). A swap or eviction asked for between a request's steps ends
that request first; teardown ends every request, fences each model's
stream, evicts every managed extent and checks every backing released.

## Configuration

Both approved Gemma26 and dense31 artifacts have a bounded native route on
this same driver. Complete trusted-artifact binding selects the existing
immutable engine profile before adapter construction and is rechecked at setup.
It accepts chat and literal completions with target likelihoods. Context is capped
at 262,144 and settings fallbacks are uncalibrated. Plain chat disables thinking;
the original controls refused generated tools (the M3.5 tool route now awaits
separate model qualification); a `drafter` (the profile's assistant) speculates
on the shared engine ([engine-backed models](#engine-backed-models)), where
both profiles serve since M3.6's migration, their recipes below now the
`gemma4` mapping's rules (the evidence recorded here is the M3 class's).
The [bounded dense31 production bridge](experiments/gemma31-serving-bridge/README.md)
selects ordinary joined serving, both norm chains and eligible owner attention for
approved 31B artifacts with resolved context at most 8,192 and at most four slots.
Its uncalibrated prefill fallback is 256; smaller explicit overrides remain intact.
The [bounded Gemma26 recipe](experiments/gemma26-production/README.md) selects
joined serving, both norm chains, MoE route/reduce and owner attention for the
approved 26B-A4B artifact under the same bounds, with a 1024-row prefill fallback;
its recorded adoption C1/C4 cycles were within 0.6% of that stock method with
stock's exact tokens, and its
1,024-row corpus heads are byte-identical. Both bounded Gemma4 recipes retain the
full final FFN before frontier-head publication, matching stock's ordinary row
shape. Three small same-geometry heads per profile are byte-identical after
that correction; its paired C1/C4 cost screens are native versus native.
Those earlier adoption stock bookends use CPU-head publication. Later
[bounded-root C2 screens](experiments/gemma4-bounded-owner-roots/README.md) use
the unchanged current public backend greedy sampler, including full sampled-logit
host transfers; their limited timing boundary is recorded separately.
Larger configurations retain the prior scalar recipe and 128-row cap. The recorded earlier dense31 recipe has zero
predicted-ID differences in current-pin C1/C4 8K continuations and
128/129 and 512/516 byte-exact complete heads; its 1,024-row corpus has
complete head parity. The correction adds three small exact heads per profile
and unchanged 8K tokens/histories, without a new full-head 8K screen. Whole serving cycles were 3.15%/3.51% slower than the
reference at adoption and 0.73%/1.36% after [gap closing](experiments/gemma-gap-closing/README.md). The corrected ordinary HTTP gate passes same-geometry literal token/score
repeats and stock top2 IDs, cached chat response replay, stops and
client-observed departed-client peer completion. These are bounded controls, not sustained performance, broad semantic
quality, assistant admission or long-context qualification.
The [two-profile route controls](experiments/gemma31-serving/README.md) retain
owned continuation, kept restart and pending cross-profile switch evidence.
[Gemma's contract](gemma4.md) lists the remaining gates.
Both Gemma4 profiles now prepare eligible fresh zero backing beside current
prefill through the shared owned no-victim ticket/scoped drain, without future
cursor publication. Actual approved 8K/C4 off/default PromptSession controls
match full heads/history/state through owner departure; prefill remains scalar.
Bounded ordinary 8K/C1 prefill improves 1.162%/1.050% and combined paid work
0.902%/0.847% at n=2, with no decode or parity claim. Kept/sparse sources and
broader context/output/performance qualification stay open.
[Measurements, drift and lifetime controls](experiments/gemma4-state-prepare/README.md).
For context<=4096 with exactly two configured slots, both ordinary Gemma4
factories now select the [bounded-root common-read recipe](experiments/gemma4-bounded-owner-roots/README.md).
It preserves each actual initialized cache prefix while matching stock's common
logical attention width, without temporary K/V copies. Short and physically
wrapped controls match all 68 stock heads per profile; actual HTTP joined-wave,
likelihood, cache/SSE/stop/departure and matched cached restart checks pass.
Other configurations retain their previous policy; wider batching, compatible
multirow prefill and sustained/context/memory/swap qualification remain open.

The approved Gemma3 4B QAT Q4_0 artifact has a
[bounded ordinary route](experiments/gemma3-execution/README.md#bounded-serving-unequal-widths-and-wrapped-rings):
prefill chunks<=128 and one or two request slots at context<=4096. Defaults
remain 4096/128/1. Explicit context up to 8448 is admitted only when the final
calibrated/overridden slot count is one; larger contexts, more owners and
speculation refuse. It uses its own checked optimized recipe, classic SentencePiece tokenizer and recognized
Gemma3 template. Chat/literal completions, scoring, device greedy, initialized
checkpoint/restore and two kept conversations across restart pass focused
controls. Two-owner decode can join. Eligible fresh zero-backed state for a
known next prompt chunk is now prepared beside current execution, with exact
default PromptSession histories/heads/state and drained ownership checked.
The bounded 4K/128-row C2 screen reduces prefill by 2.617% and combined paid
work by 1.941% at n=2; it makes no decode or broader-context speed claim.
A separate admitted 8448-context/one-slot control matches complete finite
heads, histories and initialized state at 8192 prompt tokens and the next
8193-position continuation, with 128 extents completed/adopted by default and
healthy drained ownership. It is correctness qualification, not a speed result.
Kept restart and fresh sparse-file initialization retain their current path.
[Preparation and retirement](experiments/gemma-state-prepare-ahead/README.md).
[Compatible plain prefill](experiments/gemma3-execution/README.md#compatible-joint-prefill-and-common-attention-reads)
now joins equal 2–128-row chunks under a separately funded 256-row wave;
per-owner state/checkpoint rows remain 128. Scoring, one-row or incompatible
chunks and checkpoint/reuse units remain scalar. Funded temporary K/V and
mask padding handles unequal decode reads without widening actual cache
roots or cursors. Actual successful joined groups, ring likelihoods, queued
third requests and exact matched cached restart replay pass HTTP controls.
A short cold C2 endpoint bookend improves native latency 14.03% with exact
generated IDs/usage; this is distinct from the +1.49% matched runner gap to
stock. The [public scalar 8K gate](experiments/gemma3-execution/README.md#public-scalar-8k-and-one-model-switch-pair-2026-10-07)
adds exact full-prefill literal repeats/refusal recovery and one Gemma3/Qwen
8192-state/64-continuation swap pair with retained graphs. This repeated-text
boundary does not qualify corpus/retrieval quality, maximum context, broader
cohorts or sustained memory/swap behavior. Since M3.6's migration the route
runs on the [shared engine](#engine-backed-models); the M3 class and options
these controls were qualified on are retired.

The approved Gemma2 2B Q8_0 artifact has a
[bounded ordinary route](experiments/gemma2-serving/README.md): context<=8192,
per-owner chunks<=128 and one or two slots (default 8192/128/1). It reuses the
shared prompt-wave driver with a separately funded 256-row wave, real F16 cache
packing and temporary unequal-width decode padding. The existing native Jinja
fallback interprets its actual template, which refuses system messages;
end-of-turn 107 and EOS 1 are distinct stops. Drafters, speculation, generated
tools and thinking are refused. Five HTTP cases pass scoring/repeats,
chat/SSE/stops, refusal recovery, queued departed-peer progress and two kept
conversations replayed exactly after restart, with actual joined groups.
Its first 256/768-prefix reference screen has 76/76 exact complete heads;
short matched C2 latency remains 5.78% above stock (n=2). Broader context,
mixed wrapped-ring/joint-prefill, memory/swap and sustained qualification remain open.

Eligible fresh zero-backed next-chunk state is now prepared beside current
execution through the shared owned no-victim ticket/scoped retirement protocol.
Actual default PromptSession histories/full heads/state, current cursors and
drained ownership match explicit off at 4352/4480 prompt tokens; a separate
joined wrapped lifetime case preserves checkpoint/peer/spill/kept restart.
The bounded ordinary 128-row C2 context-8192 own screen reduces prefill by
4.126% and combined paid work by 2.905% at n=2, with overlapping decode ranges
and no decode/parity claim. Kept and fresh sparse-file sources retain their
current path. [Evidence and limits](experiments/gemma-state-prepare-ahead/README.md).
Since M3.6's migration the route runs on the
[shared engine](#engine-backed-models); the M3 class these controls were
qualified on is retired.

A node names the models it serves in its configuration (D-073's document,
`schema_version = 2`; the keys are new and compatible):

```toml
[models.deepseek]
artifact = "d2046349…"   # an installed v1 artifact's ID, under storage.installed
drafter = "6b1b9dca…"    # optional: its speculative drafter (DSpark, MTP)
# speculation = true     # the default when there is a drafter
# wave_form = "auto"     # concurrent waves: "auto", "speculative" or "plain" (below)
# context = 262144       # default tokens of conversation state (bounds below)
# prefill_chunk = 4096   # rows of a prefill chunk; default by model (below)
# prefill_floor_tok_s = 100  # tokens a second: the floors the chat route figures
# decode_floor_tok_s = 5      #   a request's work at (progress and deadlines, below)
# max_slots = 4          # requests at once at most, 1 to 16; default by model
                         #   (request slots, below); memory decides below it
# ... and every other setting (model settings, below): each absent key
#     derived from the artifact, calibrated, or its measured fallback

[models."qwen3.8"]
artifact = "64c47e5e…"   # a v1 import's ID (D-118)
drafter = "2cb4cdb8…"
tokenizer = "/path/to/tokenizer.json"          # optional: overrides the artifact's own
chat_template = "/path/to/chat_template.jinja"  # likewise (a patched template)

[models.image]
composition = "62497918…"  # a pipeline (D-089)

[memory]                     # D-055 as amended 2026-10-02, D-124 (below)
# mode = "dedicated"         # unset: the device's default, "dedicated" on a unified-memory
                             #   device (the GB10: a pool of empty handles filled at the start,
                             #   within the budget's headroom), "shared" on a discrete GPU (no
                             #   pool; backing on demand, released on eviction, idle and pressure)
# budget_gib = 0             # the most the budget may be, in GiB (0: what the start measures
                             #   available; on a discrete GPU at most its free memory)
# idle_release_seconds = 300 # shared mode only: seconds without a request before the working
                             #   set is released and the heap trimmed (0: never)
# retention_hours = 168      # idle conversations, resident or spilled, and their
                             #   turn checkpoints stay reusable this long: 1 to 8,760
                             #   (across a restart too, D-105)
# spill_budget_gib = 128     # spilled conversation state kept on disk at most,
                             #   the least recently used deleted first, then turn
                             #   checkpoints, the oldest first: 0 to 1,048,576
                             #   (0: idle state is dropped, never kept spilled,
                             #   and nothing is kept across a restart)
# keep_across_restart = true # conversations wholly on disk survive a restart
                             #   (D-105); false: nothing outlives the process
# spill_write_gib_per_day = 0  # the spill write budget's refill (D-055 as amended
                             #   2026-12-17): unset, 2% of the spill filesystem's
                             #   capacity a day, its burst the spill budget within the
                             #   free space less 16 GiB; 0 disables spill writes (state
                             #   dropped instead, a paused request's too: it
                             #   prefills again): 0 to 1,048,576
# retained_state_gib = 16    # M_state's soft cap: the most resident state retained
                             #   entries' claims hold (D-055), always within the budget
                             #   less the fixed memory and the largest model's footprint
                             #   beside one request through its whole context; past it
                             #   entries end in victim order: 0 to 1,048,576 (0: no
                             #   resident state; metadata-only entries still kept)
```

A model names exactly one artifact or composition; every other key is a
setting (below), each taken by an artifact's model, a composition's or
both, and refused on the other kind; an artifact serves one model. A
node names as many models as it likes: the
library may exceed memory (D-102). The runner follows the artifact's architecture
(`deepseek4`, `qwen4exp`, `gemma2`, `gemma3` or bounded `gemma4`) or the composition's (Qwen-Image); another is
refused at registration. Every
artifact is opened and checked as the artifact reader checks it, and the
tokenizer and template files the configuration names are read as regular
files. The tokenizer and chat template come from the artifact's kept
metadata (artifacts are self-contained, owner, 2026-11-16); the `tokenizer`
and `chat_template` keys are optional overrides that win when set (a patched
template, a tokenizer experiment). An artifact keeping no tokenizer is
refused at startup, naming the re-import, never completed from a source
checkpoint. For native HF checkpoints, kept `tokenizer.json` or standalone
`tokenizer.model` and `tokenizer_config.json` supply the tokenizer; a present malformed JSON file is refused. Who may change
these files is the filesystem's business (D-073 as
amended on 2026-10-09). A chat
template renders natively when a native renderer has its hash or reproduces
it on the probe corpus, and otherwise through the sandboxed Jinja-subset
interpreter; a model is refused only when neither accepts its template,
and the runtime logs which way a template it did not pin renders (D-067 as
amended 2026-10-02, [tokenizer.md](tokenizer.md#chat-templates)).

The omitted context defaults to 262,144 tokens. The configuration takes any
context from 512 (a 32-bit count; no generic ceiling since D-102);
registration checks the supported checkpoint's trained ceiling, its
position tables', before opening the device node or constructing any model:
DeepSeek V4 Flash permits 1,048,576 and Qwen3.8 Flash Next 262,144.
An explicit context that exceeds its checkpoint is refused with the model's
name and allowed range. These are virtual ceilings: initialized state grows
inside the physical budget and can be refused when it no longer fits.
The 1M DeepSeek ceiling is not a claim that a 1M conversation fits one Spark.
The widening preserves `schema_version = 2` and the HTTP API version (D-062).

### Vision encoders

A model entry with an `artifact` may name `encoder`, its vision encoder's
component artifact (D-129): the GGUF mmproj imported by the `clip` mapping
(`llmp import <mmproj.gguf> --store ...`). Such a model is served as one
(`VisionLlm`, slice P3a-2): the Llm and its encoder stage on one stream,
paged, reclaimed, fenced and swapped together, and `/v1/models` lists it
as taking images (`ModelInfo::vision`). A request's images (OpenAI
`image_url` data URLs, Anthropic `image` base64 sources; PNG and JPEG,
WebP refused) are validated from their headers before the conversation
renders: each costs exactly its rows (counted as prompt tokens: a fixed
geometry's every image the encoder's rows, a dynamic geometry's its own
fitted size's, Gemma 4's 70 to 1,120), and its pixels are bounded only by
the request memory its decode needs. Each renders as the encoder's wrap
tokens around its rows, is decoded (a PNG by stb_image, a JPEG by
libjpeg-turbo with Pillow's settings, so serving's pixels are the
reference processor's byte for byte) and fitted to the encoder's
`image.input` geometry (a dynamic one: llama.cpp mtmd's fitted size of the
image, its aspect ratio kept, an extreme aspect ratio's long side cut to
the cells max_pixels leaves, as transformers' Gemma4ImageProcessor cuts it;
a fixed one: the reference's own resize and pad, Gemma 3's 896² with its
aspect kept on black) and encoded (one invocation an image, beneath a running cohort's
lease with its peers' state kept leased; an image whose size the installed
graphs are not ends the cohort's lease at its completed unit, installs
them and the cohort is leased again; graphs refused for room are reclaimed
for, by what the install fell short at the step that refused, and tried
again while relief makes that room, else answered 503) before its first prompt unit, and
injected; its rows see one another on the LLM layers the encoder names
(Gemma 4: the sliding-window layers only).

*Server-side fitting (P3a-3c).* An image is never refused for its size
alone. OpenAI's `image_url.detail` chooses a dynamic geometry's limit:
`low` fits to the processor's least budget (`image.input`'s `min_pixels`:
Gemma 4's 70 cells, transformers' least `max_soft_tokens` and mtmd's
minimum), `auto` (the default) and `high` to its most (`max_pixels`:
1,120 cells, both references' most); any other value is a 400. A fixed
geometry has one size and ignores it; Anthropic's image block has no such
field. Low detail enables reduced JPEG decoding even with
`image_reduced_decode` off, except on tiled encoders that need full pixels.
For video it caps per-frame pixels to the same low budget and halves
the target rate while preserving the sampling minimum. Uniform frame
counts stay fixed. Both media types include detail in fit and cache keys.
When a dynamic geometry's images leave the completion no room (the
rendered prompt plus `max_tokens`, or one token when it is absent, past the
usable context), they are scaled down together by one linear factor, each
fitted to at most max(`min_pixels`, factor² × its own fitted pixels) with
its aspect kept, the largest factor that fits, and the prompt renders
again; only when even each image's least size does not fit is the request
refused (400 `context_length_exceeded`). A fixed geometry cannot shrink and
is refused for context as before.

*Images fitted to the context keep their fit across a conversation.* An
image's fitted size is fixed by the turn that sent it, once that turn is
answered: the model's fit memo (`runtime::FitMemo`, fit_memo.h) keeps the
limit it was fitted to, keyed by `chat::FitMemoKey` of the conversation's
digest through that turn (every message and part in order, each media part
by its bytes' digest and detail, plus the effective reduced decode setting
for images), the digest of the assistant reply that followed it (`chat::ReplyDigest`: its text and its tool calls'
names and arguments, in one form whichever API carried them, the arguments
canonicalized so a client that re-serializes them still matches: keys
sorted, numbers by value as JavaScript writes them, so `1` and `1.0` are
one; its reasoning and tool-call IDs, which clients may drop, are not part
of it), and the image's own identity (its position among the
conversation's media parts and its bytes' digest), so each image of a turn
has its own entry. The route
remembers the turn's new images' fits when it hands the client the reply
(`api::Completion::remember_fits`), so only that conversation's later
turns, which replay that reply, find the entry: two conversations that
share a prefix and then diverge (different questions, `max_tokens` or
replies) never share or overwrite each other's fit. Until the reply is
delivered nothing is remembered: a retry or regenerate of the turn, its
images still the latest turn's, is fitted as new, and its own reply is its
own branch. The context's fit shrinks only the images new in this request:
those in its latest turn (the messages no assistant reply follows yet) and
any earlier image the memo does not hold (a first request carrying a whole
history, a reply replayed in another form, or one past the retention; such
an image is remembered under its key as it stands when the reply is
delivered; two requests in flight at once that continue the same history
and both miss it share that key, so the later-delivered one's fit is kept
and the other branch's next turn takes it, its image's size and kept state
then changing from that image on). An image an earlier turn fitted keeps that size, its rows and
its media key, so the conversation's state stays reusable (D-019, D-031)
and the model sees the image it answered about. When the conversation no
longer fits with those images as they are, the request overflows as any
other prompt does (400 `context_length_exceeded`); old images are never
shrunk again. A video (slice P5b) is kept the same way: its entry holds
the frames it was sampled at, so a later turn samples it at those frames
again (its rows, media keys and state reusable). New media give way to the
context in one order: the new videos' frames first (fewer frames spread
over the same stream, each at the processor's size), down to one frame
each, and only then the new images' sizes. An entry is a key and a limit, charged to the node's request
memory (`FitMemo::kEntryBytes`, 88 bytes) while it is held, so the
memo counts in the host memory the reclaim order works within; it is not
itself reclaimed. An entry unused for `[memory] retention_hours` (the
state it keeps reusable) is dropped, and nothing else limits it (D-102). It
lives in the running model: after a restart an old image is new again
(fitted afresh; its turn's kept state then reuses only up to it if its size
changes). Two regenerations of a turn whose replies are identical share a
key; the later one's fit is kept.

Each image's fit is reported in the response's `llmp` object
(`"llmp":{"images":[{"source":[w,h],"fitted":[w,h],"rows":n,"detail":
"auto","scale":s,"kept":false}]}`, `source` as shown (its EXIF orientation
applied) and `kept` true when an earlier turn's fit was kept; the last key
of a chat completion, an Anthropic message, a streamed chat completion's
finish chunk and Anthropic's `message_delta`;
docs/client-api-baseline.md). The decoder and the fitted size are part of
an image's media key (`chat::kImagePixelsIdentity`, `MediaDigest`: the
fitted width and height, not the limit that produced them, which a
context's fit moves without changing the size), so state kept under
another fit never aliases.

*Decoding (P3a-3c).* A JPEG decodes through libjpeg-turbo's libjpeg API
with Pillow's settings and is turned upright by its EXIF orientation
(transformers' `load_image`: `ImageOps.exif_transpose`, then
`convert("RGB")`), so its pixels equal the reference's byte for byte
(chat/image_decode.h). Only the frame and the first scan's header are
read before the decode (bytes between segments skipped, as libjpeg and
Pillow skip them); the scans are libjpeg's to read, so what it recovers
from with a warning (garbled or missing entropy data, an APP segment
inside a scan, a progressive scan repeated, extraneous bytes before a
marker) decodes as Pillow decodes it, and what it cannot decode, or a
stream that ends early, is refused as Pillow refuses it. Arithmetic-coded,
lossless and hierarchical frames and samples of other than 8 bits are
refused on the frame. The decode polls the request's cancellation (and the
hang ladder's pulse) between rows of blocks in every scan. Its CPU is
linear in the stream's scans times the frame's blocks (each scan visits its
blocks once, about 10 ns a block visit on x86-64 without SIMD, measured by
the P3a-3c review); no time, scan or count cap applies (D-102). A media
prompt's chunk
is raised to hold an image's rows whole; other chunks keep
`prefill_chunk`. A sliding-window cache holds its window and a slack of at
least an image's most rows (RingW; not the chunk's rows): a chunk wider
than that attends in sub-segments, and a chunk ends before an image that
would cross a sub-segment's end, so an image's rows always attend
together. A follow-up turn reuses the turn that showed the image
(the history keys an image's rows by its digest). **Video is served on
Gemma 4 26B-A4B only**, whose reply-score gate (G4) passes on P5b's
frame-order and frame-count clips; every other model refuses it (`400`,
"video not yet qualified": 31B's gate is blind on its count clip), by the
LLM width its rows enter at (`kVideoQualifiedWidths` in
`src/runtime/engine_vision.cc`). Video parts
(`video_url` or Responses `input_video`, inline data or `file_id`) are taken
by a vision model whose recipe states a video sampling (Gemma 4 26B-A4B and 31B: 32 frames,
70 cells a frame, `MM:SS` text): the first video stream is demuxed by
MediaIn's FFmpeg on the host, its frames' size the first decoded frame's
as its bitstream crops it (H.264's SPS cropping, as PyAV's frames have it,
whatever size the container states; a frame larger than the stated size
is refused; the decoder's bound and its memory take per axis the larger of
the frames' and the stated size, and the header's first-frame decode is
charged to the request memory while it runs), its frames' count the container's or its packets counted, its
rate the container's or, where it states none (a MediaRecorder WebM
without `DefaultDuration`), its packets' mean interval over the whole
stream when every interval is within 10% of it (`fps_from_timestamps` in
`llmp.media_fit`; the rate PyAV's `avformat_find_stream_info` estimates);
a variable-rate stream stating no rate is refused (`400`): PyAV states
none for it either, and a mean would mislabel its frames' times
([vfr.json](experiments/m35-p5-video/vfr.json)). Frames are decoded (chroma as swscale's `rgb24`
converts it), sampled uniformly as transformers' `Gemma4VideoProcessor`
samples them, each fitted to the processor's size and run through the tower
as an image of its own, keyed by the video's content digest and the frame's
index. On the cohort path the decode and fit run on the node's media worker
(`runtime::MediaWorker`, slice P5b), one host thread beside the driver, so
a long stream's decode (linear in its frames up to the last sampled one)
does not hold the other members' units, their output or the next
admission: the member waits in `kMedia` until its frames are fitted (the
driver waits for it in 50 ms slices only when nothing else can run), its
memory (the fitted frames, their rows and the decode's peak) charged on the
driver before the job is queued, and a member that ends stops its decode at
the next packet, Retire waiting for it; such a member is not paused for
another model's turn. The serial path (`NodeBackend::Complete`) fits on the
driver as before. Containers whose sample tables count more samples than
they have bytes are refused (`400`); an MP4's item tables (a thumbnail or
Exif item) are read as a still's extra items are, at most 1,024. When the
media leave the completion no room, the new videos are sampled at the most
frames that fit before any new image shrinks (above); the response's
`llmp.media_fit` reports each video's frames, applied rate and whether its
fit was kept. Other vision models refuse video
(`400`). Audio parts are refused (`400`) on a vision model; a vision model with a `drafter`, or
whose target reads its history by token ID, refuses to start. Served:
Gemma 3 4B QAT with its SigLIP tower
([P3a](experiments/m35-p3a-vision/README.md)); Gemma 4 26B-A4B and 31B
with their gemma4v towers run (slice P3a-3, in review; its gates pass as re-registered: the
same report).

*A decision composition's images (slice P1c).* A `composition` entry of
the decision kind may name `encoder` too: its token stage is then built as
a `VisionLlm` (`component_build_pipeline.cc`), set up for hidden prompts
with injected rows (`ComponentSetupShapes` measures that chunk), and a
`/v1/systemone` request's `images` (base64 data URLs, as Jev and llama.cpp
take them; raw base64 too; remote URLs refused; decoded at parse within the
request memory; no count or size cap) become part of its record as
upstream's `encode_record` places them: after the system turn's `STATE:`
line, each image's rows between the template's `media_begin` and
`media_end` (which must be the encoder's wrap texts), then `media_after`
(spec/decision.h). `EngineDecision::Prepare` takes each image's rows from
its header first (the record's length; upstream truncates the state, never
an image), then decodes and fits it on the host, its pixels, decode peak and
encoded rows charged to the request memory until the batch ends.
`EnginePipeline::Run` encodes every request's images (one invocation an
image, before the batch's leases: an image of a new size installs the
encoder's graphs) and the token stage's hidden prompt takes their rows
(`Llm::Branch::BeginHiddenPrompt`'s `media`), placed by their grids on an
M-RoPE backbone. `videos` are refused (`400`) until P5. A decision model
without an encoder refuses a request with images (`400`, `images`). An
encoder refused for room is relieved and retried as on the chat route, then
answered `503` (`capacity_refused`). Gated with the BF16 mmprojs
([P1c](experiments/m35-p1c-clef-images/README.md)): every image case passes on all six
arms; Clef BF16 against upstream with a float32 tower (upstream's BF16 tower is itself the
larger error). Clef-Flash's image records run 1.3 to 1.6 times slower than the
references, the encoder up to half of a record (owed). The fit is llama.cpp mtmd's, so a record
equals upstream's only for 32-aligned images of 64 to 2,304 cells.

### Standalone `lm_head` decision models on `/v1/systemone`

Decision checkpoints that ship `decision.json` and `decision_template.jinja`
without a separate joint head (such as `NVIDIA-Nemotron-3.5-Decision-8B` BF16
and NVFP4 on the `ministral3` mapping, [M3.11 step 0](experiments/m311-0-nemotron-decision/README.md))
serve directly on `/v1/systemone` as standalone model artifacts (`artifact =
"<id>"`, not `composition = "<id>"`) via `LlmDecisionModel`. Rather than
running a separate MLP decision head, `LlmDecisionModel` reads candidate-label
logits directly from the backbone's `lm_head` at each question's readout mark
(`mask_token_id`, using selected-row sparse `kLabelIds` gathers with
non-finite rejection), preserving exact `sanitize_control_tokens=True` prompt
sanitization (`Tokenizer::AddedTokenSpans`).

Requests may select `decision_attention_layout` (omitting it uses the
checkpoint's `decision.json` default, which is **`state_sees_own_question`** in
both archived `NVIDIA-Nemotron-3.5-Decision-8B` checkpoints — clients must
explicitly pass `"decision_attention_layout": "state_sees_no_questions"` to
enable shared-state KV reuse):

- **`state_sees_no_questions`** (opt-in per request for
  Nemotron-3.5-Decision-8B): the shared state prefix attends only to itself,
  while each question attends to the state and its own tokens (isolated from
  other questions). Executed with zero dense masks via `MaskKind::kDecision` (1D
  `q_tags`/`cell_tags` and analytical FA2 tile classification shared across
  layers; the small-step fallback when `rows < 64 && read_cells < 2048`
  materializes a tiny GPU F16 mask via `llmp.decision.mask`). Because the state
  KV depends only on the state text, `LlmDecisionModel` maintains a bounded LRU
  shared-state KV cache: repeated turns over the same state (even with new
  question IDs or wording) reuse the cached state KV in a single suffix pass
  (`4k_warm_8q_no_q`: `5.87×` BF16 / `10.69×` NVFP4 vs PyTorch on GB10),
  splitting into multiple waves when suffix tokens exceed
  `min(max_step, ctx - state_len)` or `512` outputs. Concurrent requests
  sharing a state deduplicate the state prefill after a `750 µs` idle
  micro-wait within the `50 ms` default `/v1/systemone` coalescing window
  (`systemone_coalesce_window`). Packed distinct cold states run on scratch
  slot `0` without caching.
- **`state_sees_own_question`** (checkpoint `decision.json` default): each
  question runs with its own copy of the state under full bidirectional
  attention (`state_end_token_id` separating state and question suffix; no
  cross-question visibility or shared-state KV reuse).
- **`state_sees_all_questions`**: packed single-pass attention where the state
  sees all questions while questions remain isolated from each other.

`LlmDecisionModel` advertises `max_input_tokens = min(decision.json
max_input_tokens, context, prefill_chunk)`.

### Several encoders (AUDIO-3)

`encoder` may be an array of encoder IDs, one model taking each one's
media kind: Gemma 4 E4B serves its mmproj's vision tower and audio tower
(`encoder = ["<vision>", "<audio>"]`, each imported with its own
`--component`). Each kind has at most one encoder (two of one kind, or
bidirectional encoders that disagree on the LLM layers their rows attend
on, are refused at startup). `/v1/models` lists every modality its
encoders take (`["text","image","audio"]`).

- **A request with both kinds** renders its parts in prompt order, each in
  its own encoder's wrap (`MediaRender::part_wraps`; a clip's windows its
  spans, as below). Intake bounds images as below and clips as an audio
  model does; no estimate of a clip's rows refuses it before the rendering
  counts every part's exactly. The context's fit shrinks only the new
  images and videos; clips keep their rows. Each span is fitted, encoded
  by its own encoder (`VisionImage::encoder`) and keyed by its own
  digest, so an image's and a clip's rows are independent of their peer
  and a follow-up turn reuses both. The response's `llmp` holds both
  `images` and `audio`.
- **What it cannot compute refuses:** an audio part to a model without an
  audio encoder, an image or video part to one without an image encoder,
  `400` (`unsupported_content_type`).

### Audio encoders

An `encoder` may instead be an audio tower: the GGUF mmproj imported with
`llmp import <mmproj.gguf> --component audio` (the `clip_audio` mapping;
slice P4). The model is the same `VisionLlm` with an audio contract
(`VisionContract::audio`, from the stage's `audio.input`). `/v1/models`
lists its modalities (`architecture.input_modalities` `["text","audio"]`,
D-046's field) and, when its encoder states the model's transcription
instruction, `llmp.transcription` (`ModelInfo::audio`, `transcription`; it
does not claim `vision`). Image and video parts are refused (`400`).

- **Intake.** A chat `input_audio` part (OpenAI's `{data, format}`, inline
  base64 only) is validated from its header first. A clip is planned from
  the header alone (`PlanAudio`): its samples at the encoder's rate, its
  30 s windows and each window's encoder rows, so it costs exactly its rows
  in the prompt. Its decode's peak (the mono samples, the resampled ones and
  one window's features) is charged to the request memory, as is the copy
  of its bytes intake makes; a peak the request memory cannot hold is a
  memory refusal, not a bad clip. No fixed byte or duration cap applies
  (D-102): the memory that holds a clip and its windows' rows in the
  context bound it.
- **Rendering.** Each window's rows are one span (`MediaRender::spans`).
  The encoder's `audio.input` `wrap` states whether each window is wrapped
  in `<|audio>`…`<audio|>` of its own (`window`) or the clip's windows sit
  back to back in one wrap (`clip`, llama.cpp mtmd's); the 41.5 s clip's
  WER chooses it (review S2, `bounds-p4b2.json`). The
  rows attend causally as text (HF Gemma 4's bidirectional attention is the
  vision tokens' alone). Each window is keyed in the history by a digest of
  the clip's bytes, the encoder's identity, the resampler's identity and
  the window's place, so a follow-up turn reuses it.
- **Decoding and fitting** (`chat/audio.h`, docs/experiments/m35-p4-audio).
  WAV is decoded (PCM 8/16/24/32-bit, float 32/64, extensible) and its
  channels averaged. A rate other than 16 kHz is resampled by llmpalooza's
  Kaiser-windowed sinc (rates 1 kHz to 768 kHz; outside, refused before
  anything is sized). Long audio is split into 30 s windows, never refused
  for its length (D-102). FLAC, MP3 and Ogg are refused until a permissive
  decoder is admitted.
- **The report.** The response's `llmp.audio` holds, a clip each: the
  container, source rate, channels and bits, the seconds, whether it was
  downmixed, the resample applied (`{"from","to","resampler"}`, or `null`),
  the window's seconds, and the windows' count and rows.
- **Transcription.** `/v1/audio/transcriptions` (OpenAI's shape: JSON or
  `multipart/form-data` with `file`, `model`, `language`, `prompt`,
  `response_format`, `temperature`) becomes one chat turn at parse
  (`api::TranscriptionChat`): the client's prompt as text, if sent, then
  the clip, its bytes shared with the parsed request (never re-encoded),
  and the model's own instruction (`audio.input` `transcribe` and
  `transcribe_before`: Gemma 4's is its model card's ASR prompt, before the
  clip). The turn runs in the cohort like any chat request, and its answer
  is the transcript (`api::TranscriptText`); the JSON formats carry
  `llmp.audio`. `language` is echoed in `verbose_json` when sent (`null`
  otherwise) and does not change the instruction. With JSON output,
  `stream=true` sends transcript deltas and a final trimmed transcript over SSE.
  These chat models lack timed segments and words, so explicit timestamp
  requests receive `400 unsupported_parameter`. Their `srt` and `vtt` output
  uses one cue over the whole clip for nonempty text.
- **Batching.** Audio prompts, chat or transcription, take the cohort like
  images do: each window is encoded before the prompt's first unit, and
  its rows are injected. Each prompt logs which reuse it took (its live
  history, a turn checkpoint, a shared prefix, a peer's pages, or
  nothing), by position only.

Gemma 4 E4B (`unsloth/gemma-4-E4B-it-GGUF`, its decoder slice F16e) is served
with its tower: its quality gates
(teacher-forced scores and WER against transformers, also on 24, 44.1 and
48 kHz input, restored and continued turns, batched clips and the 41.5 s
clip; `bounds-p4b.json`, `bounds-p4b2.json`) and the resampled-score
re-gate pass but for one accepted exception (card-prompt library at
44.1 kHz against a one-sample BF16 spread; docs/experiments/m35-p4-audio,
"Gate runs"). The 41.5 s clip's A/B tied,
so a clip's windows take one wrap (mtmd's).

## Model settings

`[models.NAME] kv_cache_encoding = "q8_0"` explicitly selects lossy Q8_0 K/V
state for a supported independent dense-attention target at head dimension 64
or 256. The default is `"f16"`; absent and explicit F16 preserve the existing
bound spec and layout. Calibration never chooses the lossy option. Unsupported
state geometry, borrowed state, drafters and image compositions refuse it.
The settings command reports the choice and its source. Changed cache encoding
changes state/kept identity; another encoding cannot restore that state. This
additive key preserves configuration schema 2 ([D-117](decisions.md)).

```toml
# Within an eligible existing [models.NAME] section:
kv_cache_encoding = "q8_0"
```

The selected Q8 attention also quantizes queries to Q8_1 internally. Paired
quality reports measure that complete selected path, not cache storage alone.

`kv_cache_encoding = "q4_0"` serves dense attention at head sizes 64 and 128
(gpt-oss with sinks and sliding window, Muse; slice KVQ4-2, gated against
llama.cpp's own Q4_0 cache, [m35-kvq4](experiments/m35-kvq4/README.md)); head
size 256 refuses at configuration until its gate runs. The cache stores
Hadamard-rotated keys and values, as llama.cpp does for a quantized cache
(the queries rotate alike and the output rotates back), which spreads a
head's outlier channels over its 16-level blocks; one-row attention reads the
blocks directly (`vec_q4_0`, GGML patch 0024) and several-row attention reads
cells decoded to F16 (`llmp.kv_decode.f16`). Lossy by design: on gpt-oss it
costs what llama.cpp's Q4_0 costs (short −1.5% PPL against the F16 truth,
depth +22.7%, llama.cpp +19.0% and +39.9%); on Muse under 4% in both phases.

`kv_cache_encoding = "q4_1"` and `kv_cache_encoding = "nvfp4"` select
unrotated 4-bit global-only hybrid KV caches for hybrid sliding-window + global
architectures (such as Muse Glimmer 1.5 30B): sliding-window layers stay in
F16/BF16, while global layers (`window == 0`, NoPE post-norm K/V without
Hadamard rotation) store `Q4_1` (20 B / 32 elements, `g=32` affine) or
`NVFP4` (36 B / 64 elements, `g=16` E2M1 + UE4M3 scales with unit super-scale,
matching QAD training). Head sizes 64 and 128 (`softcap = 0`) execute single-row decode and
row-invariant verify directly on the native 4-bit FlashAttention kernels
(`ggml.flash_attn_ext.vec_q4_1` / `ggml.flash_attn_ext.vec_nvfp4`,
`fattn_vec_quant.cu`) when `read > 5120`; short/medium caches (`read <= 5120`),
multi-row prefill, default multi-row verify (including DFlash-2), and head size
256 expand transiently via `llmp.kv_decode.f16`. Note that
`QuantVerifyGqaKernel` is tested and benchmarked directly but is not currently
wired from `attention.cc` (and `gqa=1, rows=16` is slower natively than
`dec_f16`). On GB10 `D=128` (`prem4-b4-rev3-gpu`, `spark-b`), `dec_f16` beats
`native_4b` through `5120` cells for both `gqa=1` (`15.81–16.93 µs` vs
`16.96–18.91 µs`) and `gqa=16` (`21.79–22.02 µs` vs `23.04–23.07 µs`), while
`native_4b` beats `dec_f16` at `6144` cells (`18.43–18.91 µs` vs
`19.87–28.00 µs` at `gqa=1`, `23.07–25.79 µs` vs `24.10–26.05 µs` at `gqa=16`)
and beats real `f16_vec` at `gqa=1` with FP32 dot-product accumulation by
`2.27–2.46×` at `32K` (`47.55–51.68 µs` vs `117.18 µs`) and `1.88–2.31×` at `1M`
(`2,013.60–2,476.61 µs` vs `4,646.14 µs`). For directly benchmarked 16-row
verify at `128K` (`gqa=16`, unwired from `attention.cc`), `native_4b` beats
`dec_f16_mma` (`1,096–1,133 µs` vs `1,385 µs`) while real `f16_mma` is faster
(`603.46 µs`). Measured end-to-end on `muse15-nvfp4` (`spark-b` GB10; scoring
corpus tiled from `9,215` unique `depth` targets, validating storage format via
`dec_f16`; see [prem4-muse15-b4](experiments/prem4-muse15-b4/README.md)): 32K
(`32,703` tokens) `q4_1` `+0.000991` NLL and `nvfp4` `+0.000782` NLL (max
`|Δlp|` `4.50` vs `10.49` on `q4_1`); 128K (`131,007` tokens) `q4_1` `+0.00040`
NLL and `nvfp4` `+0.00009` NLL; needle recall `3/3` at 32K and 128K for `f16`,
`q4_1`, and `nvfp4`, and `1/1` at `ctx=1M` (`212,445`-token prompt, `d50`) for
both `q4_1` (`151.8s`) and `nvfp4` (`149.5s`). Both are opt-in and lossy by
design.

`[models.NAME] indexer_precision` defaults to `"f16"`. The experimental
`"fp4"` mode rounds sparse index queries and keys to E2M1 with one UE8M0
scale per 32 channels and uses BF16 head weights and logits. It retains the
F16 index cache and requires hardware FP4 capability for CUDA scoring.
Qualification against F16 remains open for each model (D-085).

`[models.NAME] fp4_activation_encoding` chooses how the products of FP4
weights (MXFP4 and NVFP4 in GGML block layouts) that GGML's tile kernel
(`ggml.mul_mat*.mmq`) runs on a Blackwell GPU pack their activations
([D-130](decisions.md) as amended by G6a). The default, `"mxfp8"`, packs
MXFP4 weights' activations to MXFP8 (E4M3 with one E8M0 scale per 32, fed
to the E2M1 × E4M3 block-scaled MMA; GGML patch 0015's `GGML_PREC_F8`) and
NVFP4 weights' to Q8_1, since no atom takes NVFP4's scales. `"q8_1"` packs
every FP4 weight's activations to Q8_1, as for every other block-quantized
weight. `"fp4"` explicitly selects lossy FP4 activations (W4A4); GGML's own
default on Blackwell is FP4. The choices reach the plan as the policy's
`product mxfp8_activations` and `product fp4_activations`, which no mapping
may set; they change plan identity, not state, and are set only where they
act (MXFP8 on stages with MXFP4 weights, FP4 on stages with FP4 weights,
each on a device with FP4 tensor cores; elsewhere the key is a no-op, and
the settings report says "no effect" or names what the weights take).
While the key is unset, drafter stages keep FP4 activations, since
verification decides every token (D-130's drafter clause, accepted by the
owner); an explicit `"mxfp8"` or `"q8_1"` puts the drafter on that packing
too. The settings report's reason names what the target and the drafter
each take. The vector kernels (decode up to eight rows) and llmpalooza's own
FP4 kernels (the W4A4 grouped GEMM a ModelOpt NVFP4 checkpoint selects by
its `input_scale` tensors, the W4A16 grouped decode) do not read it.
Compositions refuse the key.

NVFP4 weights' decode products (the vector kernels, one to sixteen rows) have
no setting: XM8c's dp4a int8 and FP4-input products are built but nothing
selects them, so they stay over F32 activations; see the
[XM8c report](experiments/m35-xm8c/README.md).

The owner made Q8_1 the default (2026-11-06): on gpt-oss-120b GGUF it
passes the own-weights truth gate that FP4 activations fail (mean |ΔNLL|
0.207 against 0.388; bound 0.250), and costs 18–19% of prefill
([report](experiments/m35-g2-activation-precision/README.md)). G6a then
made MXFP8 the default for MXFP4 weights, under the owner's G6 direction
("Turn it on and follow up to regain speed"): it passes the same truth gate
(0.2096 against Q8_1's 0.2069) at +3.1% prefill against Q8_1, still 16–17%
below FP4, so G6 in plan.md stays open
([report](experiments/m35-g6a-mxfp8-mma/README.md)).

`[models.NAME] fp8_activation_encoding` chooses how the prefill products of
block-FP8 weights (`fp8_scaled`, 128 x 128 blocks) whose checkpoint declares
dynamic FP8 activations (HF `activation_scheme: dynamic`, recorded at import
as the format's `fp8_inputs`) take their input (slice FP8P, [D-130](decisions.md)
amended; accepted by the owner 2026-11-18). The default, `"fp8"` (also the
unset value), is the checkpoint's own arithmetic: the input quantized per row
and 128-value group to E4M3 and fed to CUTLASS's blockwise FP8 MMA on
`kHwFp8 | kTma` GPUs (`llmp.decode.fp8_gemm.fp8_scaled.split`, from 32 rows on
Blackwell `sm_120`/`sm_121`) or to the non-TMA W8A8 path on `kHwFp8` GPUs
without TMA (`llmp.decode.dequant_gemm.fp8_scaled.split.w8a8` on Ada `sm_89`
for `rows >= 512` and `K % 128 == 0`, with `rows < 512` selecting ordinary
`matrix`/`vector`). `"bf16"`
keeps W8A16, the BF16 tile products, on every device (closer to the BF16
truth than the declared W8A8, about 0.01 mean |dNLL| on Qwen3.8-27B-FP8, and
4.9 times slower at 8K prefill). The choice reaches the plan as the policy's
`product declared_fp8_inputs`, which no mapping may set; it is set only
where it acts (an artifact with declared FP8 activations on a `kHwFp8` GPU such
as Ada `sm_89` or Blackwell `sm_120`/`sm_121`; elsewhere
the key is a no-op and the settings report says "no effect"), so it leaves
plan identity alone otherwise. Decode rows and non-`kHwFp8` GPUs (such as sm_86) never use it.
Compositions refuse the key.

```toml
# Within an LLM's [models.NAME] section:
fp4_activation_encoding = "fp4"
fp8_activation_encoding = "bf16"   # W8A16 instead of the declared W8A8
```

`[models.NAME] recurrent_state_encoding` chooses how Gated DeltaNet
recurrent state (`attention.gdn`'s `state_encoding`) is stored (slice
Q35-C8 and Track 2A). The default when `head_dim % 128 == 0` is `"q16_0"`
(per-column 128-element symmetric 16-bit blocks with an FP32 scale, 260 B/block,
15-bit mantissa + full FP32 dynamic range, 2.03 B/element), falling back to
`"f32"` for smaller head dimensions. `"f32"` selects full FP32 storage, and
`"f16"` stores raw FP16 as ExLlamaV3 does (quality-for-speed opt-in, D-108).
Every kernel still computes in F32 and rounds the state once a pass. That
includes the decode step, the owners' cohort step and the prefill paths, which
run on a widened F32 copy. The kept-state layout ID includes the encoding, so a
conversation kept under another encoding is refused, never reinterpreted.
Compositions refuse the key, and a model without GDN components is unchanged by
it.

```toml
recurrent_state_encoding = "f32"   # full FP32 GDN state (opt-out from q16_0 default)
```

Users bring any model, so no setting is chosen for a named checkpoint
(D-103). Every setting of a model resolves once at registration, before
the model is constructed (`runtime/model_settings.h`), from three layers,
later ones winning:

1. **derived** from the artifact itself: its architecture, its kept
   metadata (the GGUF's keys, or `config.json` and
   `generation_config.json`), its drafter's metadata and its vocabulary;
   never a checkpoint's name or hash;
2. **calibrated** on this machine, for a measured speed trade, recorded
   per artifact, drafter, device, driver and build (calibration, below);
3. **override**: the key in `[models.<name>]`.

A setting none of them gives takes its **fallback**: the constant M3
measured on a GB10 (`spark-b`). The schema is one table
(`config::ModelKeys`): each key's type and range and which models take it;
an unknown key is refused, as is one the model's kind does not take. A key
the model's architecture does not use (a DeepSeek wave setting on Qwen3.8)
is logged as ignored. An override the artifact cannot honour (a context
past the checkpoint's ceiling, more drafts than the drafter proposes) is
refused before the device node opens, naming the model and the bound.

The start logs every effective value with its source once the model is
set up (`model NAME: settings context=262144 (fallback) speculation=true
(derived) ...`), and `llmp-runtime settings [--json]` lists each with
what it came from, reading only the configuration and the installed
artifacts (no process lock, no device), so it runs beside the service.

| Key | Models | Type and range | Default and its source |
| --- | --- | --- | --- |
| `context` | LLM | tokens, 512 to 2^32−1 | derived: the trained context (GGUF `<arch>.context_length`, `config.json` `max_position_embeddings`, or the original context times a rope scaling factor where that is longer) when below 262,144, within the runner's own ceiling; else fallback 262,144. An override past the ceiling is refused |
| `speculation` | LLM | boolean | Defaults to true with a drafter. Without a drafter, derived false still allows qualified history copies. Explicit false or `--plain` disables both sources and reports a conflicting positive `history_rows` as ignored. |
| `placement` | Artifact | `auto`, `single`, `tp2`, `ep2`, `pp2`, `hybrid` | The settings listing reports the requested policy, defaulting to `auto`. The planner resolves the actual placement at activation. |
| `yoco_keep_rows` | LLM | positive row count | unset keeps exact YOCO prefill. A value opts into approximate truncation for eligible single-owner prompt suffixes. Outputs, taps and the following decode window take priority over the cap. |
| `prefill_chunk` | LLM | rows, 1 to 262,144 | fallback: 4,096 (DeepSeek above 262,144 tokens of context: 2,048; Gemma 2 and 3: 128, their retired runners' rows); a qualified envelope's rule may name its own (Gemma 4's); then capped by the model at its context (below) |
| `max_slots` | LLM | 1 to 16 | fallback: 4; an admitted envelope or calibration may choose fewer. Actual component/backend and paid capacity govern each step |
| `prefill_floor_tok_s` | LLM | tokens a second, 1 to 1,000,000 | calibrated: a third of the measured prefill speed at short context; else fallback 100 (progress and deadlines, below) |
| `decode_floor_tok_s` | LLM | tokens a second, 1 to 100,000 | calibrated: a third of the measured decode speed a request at short context (its steps', or its waves' with the peers sharing them); else fallback 5 |
| `recompute_ms_per_token` | LLM | milliseconds, above 0 to 10^6 | calibrated: the slowest of three whole prefills of 8,192 tokens or more, a token; else fallback 1.4, DeepSeek's prefill (16,384 tokens in 22.9 s). The reclaim order's cost of dropping an idle conversation is its tokens at this cost |
| `temperature`, `top_p`, `top_k`, `min_p` | LLM | as a request's | derived: the checkpoint's `generation_config.json` (`do_sample: false`: temperature 0) or GGUF `general.sampling.*`: DeepSeek V4 Flash's GGUFs temperature 1 and top_p 1, Qwen3.8's GGUF quantizations top_k 20 and top_p 0.95 (the UD-IQ3_XXS); else fallback: OpenAI's (1, 1, off, off). The Qwen3.8 NVFP4 target `64c47e5e…` (SelfArt re-import) keeps temperature 1, top_k 20 and top_p 0.95, as its [U3 re-import](experiments/m35-generic-import/original-parity.md) did; the earlier `02354af1…` kept none. A request's own field always wins |
| `reasoning_start`, `reasoning_end` | LLM | a token's text, at most 256 bytes; `""`: none | derived: `<think>` and `</think>` where the vocabulary has both; else none. An override must be a token of the vocabulary |
| `chat_template_kwargs` | LLM | a JSON object as text, at most 65,536 bytes; `""`: none | fallback: none. The chat route's `chat_template_kwargs` defaults (Muse's `reasoning_strength`, `enable_thinking`, ...): a request's entries override them by name; each name must be a variable the model's chat template reads, else a request is refused with a 400 (never ignored), and the types of `enable_thinking`, `thinking`, `preserve_thinking` (booleans) and `reasoning_effort` are checked when the model's settings resolve (an invalid default refuses the model; one the template does not read refuses the request, as a 500, because the model's own configuration is at fault) |
| `draft_rows` | LLM with a stored drafter | positive, below `UINT32_MAX` | measured default 3 for the known anchored/block/MTP policies; block defaults clamp to stored `drafting.max_proposals`, and larger overrides refuse. Anchored and MTP depths use actual verify/state row capacity; MTP adaptive depth supports at most 7 and larger valid requests use fixed depth. The anchor must remain representable. |
| `wave_form` | any speculative LLM (a drafter, or history drafts on a qualified recipe) | `"auto"`, `"speculative"`, `"plain"` | fallback `"auto"`: the speed policy (engine-components.md, "The speed policy") speculates at a width only where its measured gain is at least 1.05x; a forced form takes waves of two or more, and a lone request follows its cost either way (waves, below) |
| `history_rows` | LLM with a drafter and speculation on, or without a drafter on a qualified recipe and head sizes (since M3.9, `abfdd3e84`, every LLM recipe: `kDefaultServingRecipe` and the family recipes mark multi-row verify qualified) | 0 to 63 | 15 (7 with `exact_verify`) where a multi-row verify is qualified (beside a drafter with speculation on, or without one on a qualified recipe in a GGUF, safetensors, EXL3 or MLX artifact), else 0. An explicit 0, `speculation = false` or `--plain` turns it off. A derived value is lowered to the widest verify every stage's state admits (`model::VerifyRowsBound`: the chunk bound, a window ring's sub-segment, a drafter's feature tap, and the cells of any ring a verify saves, such as DeepSeek V4's 8-cell compressor rings, which take it to 7); a set value above that is refused at startup. Above 0, a greedy step finds the longest matching 4–8-token suffix anywhere in its own whole-context history, generated tokens included (HDraft-b: a per-slot `execution::HistoryIndex` of hash chains, newest first, rebuilt from the history at first use after any replacement and extended as rows commit; before it the search window was the last 4,096 tokens). It proposes up to this many tokens from the most recent continuation, truncated to the common prefix of the newest 8 same-length matches' continuations (recent-8 unanimity). A continuation that reaches the end of the history goes on as the period its match shows (an overlapping copy, `execution::PeriodicContinuation`): the suffix recurs that many tokens back, so a run of short period such as `, NULL, NULL` proposes the whole width rather than one period (M6 F49; RE-133). A first-token disagreement produces no draft and does not retry shorter matches. Verify capacity is `history_rows + 1` rows. A unit with no draft decodes plain; in a wave where another unit proposes drafts, it verifies its anchor alone beside it (its output may then depend on its peers at near ties, within the measured 0.17 nats on the Gemmas; wider where the model sits at a near tie, as Mistral Small 4 on raw text: M6 F56). In a wave of several greedy units whose verdict the device chooses, each unit's verify is filled by repeating its last row: to `history_rows + 1` rows while the unit has at most 8,192 past positions, beyond that (where a filler row's attention costs more) to the next power of two of its rows, an anchor alone not filled; within the reply's remaining tokens and the context. This is an interim rule against verify plans keyed by each unit's rows (S1b-2a's total-row keys would remove it), so the wave takes few shapes and reuses their plans (verify plans are keyed by each unit's rows; HDraft-b). The greedy verdict judges a filler row like a draft, so a kept filler row is the target's own next token; filler is never counted as drafted or accepted (the model's counts, the request's and the drafter calibration). On a model with more than one slot, such a step reserves a verify's state and tokens even when it proposes nothing. **Original S3g implementation measurements**, not current consensus speed claims: Llama 3.2 1B Q4_K_M and Qwen2.5 0.5B FP16 (both head size 64, GGUF): 2.26 and 2.10 times plain; Gemma 3 4B QAT Q4_0, Gemma 4 26B-A4B and 31B (GGUF), qualified on quality against llama.cpp within its own batch sensitivity: 2.29, 1.46 and 1.76 times plain. Without a drafter a set value is **refused** only on a recipe that marks its verify unqualified or lists head sizes it was not measured at (no LLM recipe does today). The generic qualification is M3.9's `llmp_verify_equiv_check` on seven formats ([M3.9 record](m39-record.md)); Mistral Small 4 MXFP4_MOE's verify was held against llama.cpp's one-row truth by M6 F56: decode and verify at 4 to 16 rows within the reference's own batch spread ([report](experiments/m6-f56-mistral4-verify/README.md), test `Mistral4VerifyQualityGpu`). Beside a drafter (the Gemma 4 assistant included) with speculation on, history drafts run too (hybrid: a step verifies the drafter's proposal or the history's, never both in one verify); with speculation off, none run. [Original measurements](experiments/m35-history-copy-drafts/README.md); [D3a final Gemma26 gate](experiments/m35-d3a-ggml-v090/gemma26-qualified-glu-final-speed.json) and [useful-history control](experiments/m35-d3a-ggml-v090/q8-history-consensus-useful-workload-screen.json) do not reproduce the original 1.46×/1.76× comparison |
| `wave_kept` | any speculative LLM | 1 to 8 numbers, 0 to 1,000, by width from 1 | calibrated in service: the greedy average of tokens a draft-verify wave commits a request that a service starts from (its form at each costed width decided at once); its own waves then follow acceptance (0: measured in service) |
| `plain_wave_ms` | any speculative LLM | 1 to 8 numbers, 0 to 100,000, by width from 1 | calibrated in service: a steady greedy plain wave's time a service starts from, what a probe's time is charged against until its own plain waves are timed (0: measured in service) |
| `probe_charges` | any speculative LLM | 1 to 8 numbers, 0 to 1,000, by width from 1 | calibrated in service: what a greedy probe wave costs beyond its width's `wave_costs`, in plain waves (a drafter's catch-up), from a service's first three charged probe pairs; a recorded or configured value is in force from the start and holds until the service's own first charged pair replaces it (0: measured in service) |
| `wave_costs` | any speculative LLM | 1 to 8 numbers, 0 to 1,000, by width from 1 (a lone request) | calibrated in service: each width's measured draft-verify wave time over its plain one's; there is no family fallback (0: unmeasured, measured in service, speculating until then); an override's widths (from 1) replace the calibrated ones, the rest keeping theirs |
| `draft_vocab` | stored MTP drafter | rows, 0 to 4,194,304; 0: all available | known Qwen default 65,536; effective rows clamp to the actual output weight/map width, including ordinary prefix heads. Anchored and block heads retain their stored extent. Selected token maps are owned and translated for every protocol. |
| `depth_cost_ratio` | Qwen3.8 | above 0 to 100 | calibrated: a three-draft step's measured time over a two-draft step's; else fallback 1.16 (the draft schedule's depth choice: `execution::DraftSchedule` compares the acceptance profile's expected tokens at depths 2 and 3 for this cost) |
| `shared_wave_depth` | stored MTP drafter | positive, below `UINT32_MAX` | known Qwen fallback 2: drafts per request in a multi-request wave; clamped to `draft_rows`, with actual execution/state bounds checked at setup |
| `draft_wave_max` | Qwen3.8 | requests, 1 to 16 | fallback 2: max requests per joined draft sub-wave (larger waves split into contiguous sub-waves of at most this width; 1 drafts each request alone) |
| `exact_verify` | LLM | boolean | fallback false: D-092's exact speculative verify, every verify row bit-identical to its one-row decode (row-invariant plans, each owner verifying alone, a verify shortened before it crosses a read class; slower). Qualified on Gemma 3 4B and Gemma 4 26B-A4B/31B GGUF stores with a drafter or `history_rows`, at most 8 verify rows; refused otherwise ([VQ](experiments/m35-vq-verify-equivalence/README.md#exact-verify-slice-vq-2026-11-14)) |
| `wave_lanes` | LLM | boolean | fallback true: requests concurrent owner lanes when the admitted source and compiled backend support them; their workspace is paid separately |
| `image_reduced_decode` | LLM with an `encoder` | boolean | fallback false: decodes a JPEG at libjpeg-turbo's reduced DCT scale (1/2, 1/4 or 1/8, the smallest whose sides hold the size the image is resized to) instead of full scale; lossy against the reference processor's full decode, so off by default for auto and high detail (P3a-3c's quality gate); other models ignore it |
| `wave_read_align` | LLM | a power of two, 256 to 65,536 | fallback 2,048: the cells a wave reads, rounded up (coarser keeps plans replayable; GGUF equivalence is qualified at the same alignment) |
| `wave_read_buckets` | LLM | 0 to 1,024 | fallback 0: every alignment is a read class. B > 0 rounds a step's reads geometrically (`execution::ReadCellsFor`): steps of the alignment through 2B of them, then B classes per doubling, so a 262K context has 36 read classes (decode plans and graphs) at B = 4 and alignment 256 instead of 1,024 (24 instead of 128 at 2,048), each read less than an alignment or a B-th of its end past it. Off by default: one-query decode attention (every flash-attention launcher at the pin) reads a class's masked cells in full, and the state is backed through them |
| `switching_policy`, `model_turn_seconds`, `minimum_run_seconds`, `max_switch_pauses` | LLM | as `[client]`'s | derived: the `[client]` key's value ([switching policies](#switching-policies)); an override governs when this model's running cohort pauses for another model |
| `image_size` | composition | pixels, 64 to 2,048, a multiple of 32 | fallback 1,024 (its latents file must match) |
| `image_steps` | composition | 2 to 100 | fallback 40 |

`artifact`, `composition`, `drafter`, `tokenizer` and `chat_template` name
the model's files rather than settings. Kernel schedules (the D2R, IQ2 pair, output-A and MXFP8 tables)
are still chosen by hand-tuned tables for the GB10 and the measured
shapes; their calibration on the machine is later work.

All LLM construction uses one declared backend and an immutable serving policy
resolved from the admitted component batching, exact state layouts, configured
preferences and compiled backend support. Source identity and numerical
transformation qualifications remain separate requirements. Changed-arithmetic
qualification joins component semantic sites and stored encodings to explicit
measured device evidence (D-126), identically for pinned and unpinned sources.
An owned backend supplies its actual device facts. A device without applicable
evidence retains exact arithmetic and reports the missing qualification;
synthetic sm86 fallback checks do not qualify sm86 numerics. Internal diagnostic
setup shapes must fit their explicit domain and physical geometry; a narrower
measurement does not authorize a larger output or workspace. Literal scoring
admits complete batches against the same node budget, including device head
workspace, DMA and owned result rows, and retries smaller untouched batches on
real capacity refusal. Callback cancellation stops subsequent work; retired
history may extend beyond delivered scores. Same-process scoring resume keeps
the paid pending rows and publishes them before another native submission.

The runtime separates startup and kept-model bookkeeping (`serving.cc`), reclaim
and spill budgets (`serving_memory.cc`), and physical swaps and recovery
(`serving_swap.cc`). Each activation owns its incoming snapshot and rollback
state across preparation, transfer, accounting, validation and publication;
receipt sealing and idle-file closure surround every exit. Reclaim owns one
attempt's measured rates, protected extents and candidate snapshots across
empty-backing release, gathering, selection, retirement and accounting. Each
retry gathers eligibility again, and pending swap victims are accounted only
after transfer. Catalog calls snapshot or recheck metadata; GPU and disk waits
remain outside them. Service lifetime stays in `serve_api.cc`; serial and
cooperative requests run in `service_backend.cc` and `service_cohort.cc`, sharing
paid request ownership from `service_request`. Connection I/O, response streaming
and the cooperative HTTP driver live in `api_connection.cc`, `api_stream.cc` and
`api_dispatch.cc`. LLM branch/checkpoint storage remains in `llm.cc`, with prompt
and scoring sessions in `llm_prompt.cc` and generation in `llm_generation.cc`.

### Calibration

[Controlled Qwen chunk screens](experiments/qwen38-prefill-chunks/README.md)
retain the 4,096-row fallback: 8,192 improves one fresh 8K C4 cell by
2.69% with 4.58% more memory, but loses on another prompt family. These
runs do not install a new calibrated value.

A model's measured speed trades are calibrated on the machine from its
first uses, passively, with nothing run at startup
(`runtime/calibration.h`): its prefill chunks' speed and its decode
steps' and waves' speed a request at short context (under 32,768 tokens;
prefill chunks of 1,024 rows or more, since a short prompt's chunk is
mostly fixed cost; the floors are a third of each, the margin for depth),
whole prefills' cost a token (the recompute cost; prefills of 8,192 tokens
or more), a speculative model's draft-verify and plain wave times at each width, and
Qwen3.8's three-draft and two-draft step times. A value is the median of
at least eight samples; the recompute cost is the slowest of the first
three whole prefills, since prefill slows with depth and a long
conversation's cost is what the reclaim order must not underrate (a cost
a byte of state measured on short prefills did: 12 s a GiB for DeepSeek
at 3,549 tokens, 6 s for Qwen3.8 at 9,000, against 64 at 16,384, so it
counts tokens instead). A wave counts only when steady and
matched between the forms: none that planned or captured a graph (a
shape's first waves), and a draft-verify wave only when every member's
full verify joined it (not one cut by a mask width or the reply's end,
or run alone; a lone request's verify is its wave). Until a width's cost
is calibrated, any speculative model alternates the two forms at that
width (a lone request included), in turns of four waves (a turn's first
speculative wave, which catches its drafter up, is not timed), until each
form has its samples or 64 waves have run (auto `wave_form` only). Sampled
waves verify differently and measure their own costs the same way, in each
service, unrecorded. Only waves below 32,768 positions are timed. The width's
first measured cost then takes effect in the same service (SpeedPolicy-1).
Once a width has eight timed waves of each form in the service (of the
latest 64 each), their medians' ratio replaces the cost in force, a
record's or an early settle's, and keeps following them; a record it
differs from by more than 1% is rewritten (DeepSeek V4's width-4 record
said 3.02 plain waves a verify while its waves ran 3.2-3.4). Widths
within an explicit `wave_costs` prefix keep their configured adaptive
choice instead: an override of zero is never measured and always
speculates, and a finite cost follows counted acceptance. Unoverridden widths still explore; after exploration the
counted choice runs as before. A width a service sees only in its replies'
tails is recorded from three timed waves of each form when each form's
agree within 1.10x (a later service's
eight replace it where they differ by more than 1%). A width's greedy probe
charge (what a probe wave costs beyond the width's cost, the largest of the
service's charged probe pairs) is recorded too (`probe_charges`), from the
first charged pair on and again as later pairs raise it, rewritten when a later
service's own measurement differs by more than 1%; the next service starts
with it, so its first plain run after leaving speculation is already
spaced to bound a probe's loss at 1% (a calibrated DeepSeek V4 service at
four requests started uncharged, probed after 64-128 plain waves, and its
first pair at a new context cost 0.9 s, SpeedPolicy-1). The recorded value
holds only until the service's own first charged pair replaces it, larger
or smaller. Each width's greedy average of tokens a draft-verify wave
commits a request (`wave_kept`) and its steady plain wave time
(`plain_wave_ms`, what a probe is charged against) are recorded too,
rewritten when they move more than 5%; a calibrated service starts from
them, deciding each costed width's form at once instead of speculating
first (a calibrated DeepSeek V4 service at four requests opened with six
draft-verify waves at a near tie, SpeedPolicy-1 r8). Records are written only while no turn work is active (and at
shutdown): a write held the serving thread 20-27 ms between decode waves;
values a service measures take effect in its driver at once either way.

The alternation is not visible in throughput, and adds no new kind of
reply variation. Measured on `spark-b` (wave lanes build, four
concurrent 124-token chats, 512 tokens each, two bursts per fresh
service, alternating cells): with the community GGUF the first burst of
a service that calibrated ran 42.76 and 43.27 completed tokens a second
against 42.74 and 43.85 for services with the calibration in force, and
the warm bursts 43.14 and 43.79 against 43.80 and 43.28; with the Unsloth
UD-Q2_K_XL, 41.36 against 41.65 (warm 42.22 against 42.66). Width 4's
calibrated cost was 2.94 (community) and 2.90 (Unsloth) against the
harness's 2.99, so the same waves ran plain; forcing every wave
speculative on the Unsloth GGUF ran 38.39 to 38.86 against plain's 42.75
to 43.23, confirming that choice. In auto `wave_form` the replies to
concurrent requests already vary between runs with the waves they join
(no two of these services' bursts gave the same replies, calibrated or
not); the exactness controls `wave_form = "speculative"` and `"plain"`
never alternate.

Once a value is measured it is written, between units and at teardown, to
`<storage.state>/calibration/<artifact ID>-<configuration>.json`, the
configuration 16 hex digits of the SHA-256 of the drafter and the settings
measured with, so two aliases of one artifact each keep their own record
(a record for another device or build replaces its stale one in place;
created 0600 in a 0700
directory, written to a new file, synced and renamed over the old; a
directory or record found with another owner, modes or links is used and
said once, D-105 as amended on 2026-10-09):

```json
{"format":"llmp-model-calibration-v1","artifact":"d2046349…","drafter":"6b1b9dca…",
 "device":"NVIDIA GB10 sm_121, driver 580.95.05, CUDA 13.0","build":"0.3.0-dev.12+g…",
 "settings":"speculation=true draft_rows=3 prefill_chunk=4096 max_slots=4 prefill_outa_hca=true/true wave_form=auto prefill_chunk_override=false max_slots_override=false context=262144 wave_costs=[0,0,0,0,0,0,0,0] wave_costs_override=false wave_costs_override_count=0",
 "values":{"prefill_floor_tok_s":333,"decode_floor_tok_s":7,
           "recompute_ms_per_token":1.25,"wave_costs":[1.38,2.08,null,2.81],"depth_cost_ratio":1.1}}
```

`wave_costs` holds widths from 1 (a lone request), `null` where unmeasured. `settings`
names what the measurements depend on, as resolved without calibration
(an override, a derived value or the fallback): speculation (off with
`--plain`), effective context, draft rows, prefill chunk rows, request slots,
the wave form, and a fixed `prefill_outa_hca=true/true` token (the retired output-A/HCA
settings, kept so earlier records stay in force). Context matters even when the
configured prefill chunk is unchanged: the runtime caps its actual rows by
the context. DeepSeek also keys the seven wave costs resolved without
calibration, override presence and the number of leading widths explicitly
overridden. An equal fallback-valued override can hide a calibrated cost;
two such prefixes of different lengths can hide different widths, even
when their uncalibrated vectors are identical. Recorded wave costs do not
invalidate their own key, since registration and `settings` resolve the
lookup policy without calibration.
For Qwen it also includes wave lanes, effective `draft_vocab`,
`shared_wave_depth`, `draft_wave_max`, `wave_read_align` and the
uncalibrated `depth_cost_ratio`. These alter the paid work or adaptive
policy; a change makes the old measurements stale. A nonzero
`wave_read_buckets` is keyed for every model. Override presence for
the calibrated chunk, slot cap and depth ratio is also keyed: setting a
fallback value explicitly can bypass a different calibrated value. The
ratio used in the key is the override or fallback, so a recorded ratio does not invalidate
itself. The record format stays v1; earlier dependency strings are
stale and are measured again.

`build` is the version; for a tree without Git metadata or with uncommitted
changes, whose version stays the same between builds (`0.1.0-dev+unknown`),
it adds the executable's size
and modification time, so each rebuild measures again. The record is
in force from the next registration, never mid-service, so a running
schedule never changes with wall time; the start logs whether it is in
force. Shared component serving also binds calibration to the exact model spec
and active artifact IDs used by the factory. A changed spec, or an old shared
record without that identity, is stale; artifact-named storage and legacy
calibration keys are unchanged. A record for another drafter, device, driver,
build or settings is stale: not used, and measured again. To measure again on purpose, delete
the file (with the runtime stopped, or before its next start). One that is not this format, names another
artifact, holds a key other than the calibrated ones (the five above,
`prefill_chunk` and `max_slots`) or a value outside its key's range, or that
is not a regular file, is refused, logged and replaced the same way. Prefill chunk rows and the request-slot knee
need controlled runs; the record already takes them. The
[controlled Qwen slot screen](experiments/qwen38-slot-knee/README.md) retains
four for the measured selected-head/4,096-row profile and proves its
calibrated source in isolated owned state. No production record or default
changes. The [controlled DeepSeek comparison](experiments/deepseek-slot-knee/README.md)
also retains four for the community+DSpark automatic profile: six raises
throughput but delays mean/median completion, and remains an explicit
throughput/tail option. A separate current-build prime supplies the actual
key for an owned slot-only record; explicit slot or wave-cost-prefix
overrides and a changed context make it stale. The performance measurements keep their original
build/key. Broader profiles still need controlled calibration. An override
always wins over a calibration.

Registration retains the bound digest, not an additional executable model.
Its temporary companion GGUF read/parse has a separate source-derived startup
envelope of 384 MiB, including malformed wanted arrays before semantic refusal.
This is an allocation inventory, not a measured peak or a new node allowance;
it is separate from retained head-observation buffers. Default settings and
artifact limits are unchanged.

The spec-bound calibration change passes a main native build and 321 host
controls across 15 affected targets, plus the six existing Gemma model cases:
published v0/v1 target comparisons for Gemma 2, 3, 26B and 31B, and assistant
state/verification controls for the latter two. All pass with no skips. These
check registration, identity and existing execution behavior; they do not
establish a new quality or speed result.

## Registration and the swap

The serving commands and the service with models run the runtime's
startup steps (anchor, configuration, process lock, storage roles,
platform), then register every configured
model on one paged node: its artifacts opened (validated, with their
shards left closed until the model is activated, below), its runner set
up on its own stream, its tokenizer and renderer found, the shared workspace
(the activations and the GGML pool) virtually reserved and cataloged at the largest
model's need. The start chooses the workspace's mode for the node
(2026-10-17) and logs which and why: resident for the node's life, mapped
as one region before anything pages and counted in the fixed memory,
when the whole of it fits beside the largest model's weights under the
memory guard (below) with 1 GiB to spare; otherwise it pages with the
active model, as M3's swap configuration needs (DeepSeek V4 beside
Qwen3.8's 8.05 GiB of activations with MTP at four slots). A resident
workspace is the faster one: backed piecemeal during a page-in, while the
kernel reclaims the page cache for the weights, it ran the image's
denoiser products up to 5% slower on a node whose page cache was full,
and mapped at the start it did not. A paged workspace (2026-10-16): each
model's closures name only its own prefix of each region, its steps are
bound to that prefix, and its extents are paged like weights, at fixed
places pinned for captured graphs, by a source that only maps backing
(scratch has no contents to bring; an eviction keeps its content
generation, so the closures taken at registration stay valid). Nothing
of it is resident before the first activation, an activation evicts what
only the outgoing model used with its weights, and nothing else takes it
(every acquisition protects it). An image geometry that needs more of it
catalogs the growth and pages it in before the previous geometry retires,
so a growth without room is refused with the previous geometry usable.
The workspace holds no contents from one job to the next, but for one
bounded exception: a plan's prologue results and invariant inputs stay
between consecutive jobs of one caller that holds its request lease
throughout (an image generation's denoising steps within one call), where
nothing evicts the workspace and no other model runs on it; a newly opened
lease runs cold. Unlike RE-058's EXL3 lock slots, nothing relies on bytes
surviving a request, a swap or an eviction. The scheduler's physical cap is the
fixed allocations plus the post-setup available memory, less the largest host-built chunk
inputs, every model's plan budget and a 6 GiB guard, rounded down to 2 MiB
extents. Fixed allocations, weights, the active model's workspace, used
state and dynamic staging are charged within that cap; at admission the
largest active footprint, one model's weights and its own workspace
(`ActiveFootprint`), must fit beside the fixed allocations, never the
largest weights beside another model's larger workspace. On `spark`
(2026-10-16) M3's table needed the difference: DeepSeek V4 with DSpark
(100.4 GiB of weights, a 2.8 GiB workspace) beside Qwen3.8 with MTP at
four slots (an 8.3 GiB workspace) was refused by 2.4 GB while the whole
workspace stayed mapped for the node's life. A design constraint
follows: every model draws on the same workspace from its base, and only
the active model's prefix is resident, so two models cannot execute
concurrently on one node; the load-bearing constraint's concurrent
placements (D-019 to D-025) need a workspace per executing model. The
paged node offers one (M6, 2026-12-15; `PagedNode::MapModelWorkspace`):
a model given a workspace of its own draws on it instead of the shared
one, at its own disjoint virtual reservations (its runner's addresses,
closures, launch pool and growth follow `activations(owner)` and
`pool(owner)`), cataloged as scratch with spans owned by the model, in
the node's one mode (resident, or pageable: committed only when a
closure naming it pages in), never a victim of an acquisition, grown
(`GrowWorkspace(owner, ...)`) and released (`ReleaseModelWorkspace`:
requests holding it ended, its extents evicted or its backing retired
on the backing lane, then forgotten) apart from every other. Serving maps
one per LLM only under `ServingOptions::model_workspaces` (M6 P4b, internal,
for tests: more than one LLM, and neither the whole-model nor the
single-resident control; off by default, since time-slicing gains nothing
from it and each workspace costs memory one shared workspace does not): each LLM's
activations and pool are its own, part of its residency, and the shared
workspace holds only the other models' needs. The startup check counts
every LLM's workspace beside the largest weights (`Server::workspace_`),
so the node's one mode follows the sum: resident, every workspace backed
for the node's life; or pageable, a model's own backed when its closure
pages in and, like the shared one, evicted by the time-sliced swap that
sends its model out (`SpareWorkspace`: every workspace extent the incoming
closure does not name). The guard covers memory
outside the catalog (the driver and cuBLAS; [long-context](experiments/long-context/README.md#memory-and-the-guards-margin)).
A model's plans and graphs are host and driver memory outside the
catalog's extents, but counted (D-090 and D-055 as amended 2026-10-02):
each runner charges what each plan and graph holds to the node as it
keeps it (`engine/plan_account.h`). The guard sets apart only the
largest model's working set of plans and graphs, as measured at setup
(`Served::plan_floor_bytes`: each measured shape's plan and its expected
graphs; "a step's plans" in the start's log line); everything past that
floor is a charge inside the budget, so plans and graphs grow into room the
budget leaves free, with no fixed number, and are given back through the
node's one reclaim order (below) when conversation state, a swap's incoming
model or pressure from outside needs the room. What the order never takes
(the running model's in-use floor, below) counts a plan's graphs with it
and stays within that floor, the plans a step under way holds counted first
(F67), so everything charged inside the budget stays a candidate and the
conversation state room the start reports holds (F63).
A prompt wave's owned batch (`engine::PromptBatch`) admits its state
before it owns the runner. Its host payments (descriptors, private plans,
frames; `PagedNode::PrepayHost`) are what the request needs, so what does
not fit asks the reclaim order as a plan's charge does, and while the batch
owns the runner it holds, as a step does, every plan used since it began,
the ones it looks up or installs among them (`engine::PlanHold`): the
model's other plans and graphs stay candidates, and none the batch
launches is taken. Its close releases the hold whether or not the rest of
the close succeeds, once the batch's work has ended (F67). A swap keeps both models' plans and
graphs.
Conversation ceilings reserve virtual addresses; backing grows in 2 MiB
extents with each padded cache prefix. The budget admits that growth from
the remaining physical capacity, preserving the guard. Spill and restore
move only initialized extents. Diagnostic snapshots allocate cataloged,
pinned staging lazily and copy only used pages (charged within the
budget, not set apart again from the guard's margin, so the DeepSeek
DSpark beside Qwen3.8 configuration can take one). No weights are paged
yet.

**Reusable startup structure.** Settings retain the authenticated LLM artifact
views, target/drafter admissions and their pre-KV composition together with a
catalog payment. Canonical composition is admitted once; a configured draft
vocabulary derives only the effective head extent. Calibration and the factory
use that same prepared structure. Its effective draft vocabulary belongs to the
alias: changing that width requires a separately prepared alias/factory.
Factory copies share it, while each build
pays for its mutable source/spec copies and applies its own KV encoding,
context, placement and backend checks. Backend/binding and automatic-construction allowances keep one
node-lifetime high-water reservation per shared factory; each live build has a
separate charge, and released capacity is reused on retries. Diagnostic factories prepay their transient artifact-reader loan before lazy
preparation and retain only successful preparation; transient I/O or funding
failure can retry.
A per-factory mutex serializes preparation/construction without holding a global
catalog or scheduler lock over I/O. Construction still runs on the node's
serialized construction owner. Authenticated artifact views also serve paging
and chat metadata; payload shards reopen through the retained directory handle
when activated, with their existing size checks. Diagnostic path labels never
redirect those reads. Shared owners release their payment after their payloads;
the node's catalog outlives its last retained shard-opener callback.
Chat startup independently reuses one node-lifetime construction pool. Each
attempt pays its complete candidate beside the old live assets before creating
a tokenizer or template. Failed attempts leave tokenizer, template, stops,
render bounds and both reasoning settings intact, release their live charge,
and reuse the same high-water reservation on retry. The reported chat footprint
is the successful asset owner's charge, not unused pool capacity. Reader
workspace is paid before any chat metadata read: Server lends its live verified
parser loan; direct paid callers and retries after loan expiry take a temporary
loan. The bound includes HF/GGUF/SentencePiece output vectors and config maps,
not only serialized JSON. Explicit diagnostic `startup_cap == 0` keeps its
caller-funded mode. This transaction covers chat startup and retries before
runner adoption; later `Setup` failure ownership remains a separate contract.
A Server's build reads the chat assets itself, under the same reader
payment or loan, before any step is built, and hands them to `Setup`, which
adopts them rather than reading them again (`ComponentBuildOptions::
chat_assets`). Where the head has more rows than the tokenizer has tokens
(Qwen3.8's ModelOpt import and its MLX import, which name the same
248,077-token `tokenizer.json`; Qwen2.5's EXL3 fixtures), every
stage's device greedy argmax then reads only the tokenizer's rows
(RE-050), while the logits keep the head's width; the start's set-up line
names the bound.

**Startup's construction payment** (`Server::Start`, `ComponentLlmBuild`,
`ComponentImageServingBuild`; the default for every model, with no setting
or environment). Before any artifact is opened, a parser loan
(`StartupBootstrapBytes`: the configured aliases' readers at their caps,
one workspace the artifact fact passes and then each alias's chat readers
take in turn, so the larger of the two phases, about 9.4 GiB, rather than
their 17.8 GiB sum, beside what every alias retains)
is cataloged against the node's measured headroom, MemAvailable (with the
free pages the kernel's per-CPU lists hold, which it omits: RE-024,
RE-052; `platform::AvailableMemoryBytes`, as every reading of availability
here) less the 6 GiB margin in whole 2 MiB extents (`MeasuredStartupCeiling`); unknown
availability refuses the start. Each model's build then pays its
construction before any graph is built: an LLM one compiler payment
shared by every alias (a step's construction at the IR's maxima, about
501 MB; compiles run one at a time on the driver), its retained spec,
source bindings and chat assets; an image composition its retained
source metadata. The loan is retired once every model holds its payment;
the payments stay catalog occupancy, inside the fixed memory the budget
counts. Gemma's ordinary starts pay this too since 2026-10-15 (they paid
nothing before). Each lowering's graph reader index is held to the
128 MiB the payment includes. On `spark-b` (2026-10-15), the largest
single compile grew the resident set by 40.3 MB (DeepSeek V4 with DSpark;
Qwen3.8 22.3, Gemma 4 23.6, Gemma 2 and 3 under 9), the largest reader
index was 26.9 MB (DeepSeek), and no model's setup grew it by more than
64 MB past its cataloged extents, against retained payments of 187 to
384 MB. Qwen3.8 and DeepSeek V4 serve on the shared derived route; their
execution domain is derived from the actual spec, state layouts and
owners, except Qwen3.8 with its MTP drafter at one request slot, which
plans without a declared execution domain. The internal
`LLMP_DIAGNOSTIC_STARTUP_HOST_BYTES` and `LLMP_DIAGNOSTIC_NODE_CAP_BYTES`
pair is an override for matched controls only: explicit startup bytes
select a fixed prepayment, and the cap lowers the ceiling (an automatic
start holds a cap past the ordinary budget to it); serving never needs it.
With that pair, `LLMP_DIAGNOSTIC_TARGET_POLICY` replaces the target stage's
planning policy and `LLMP_DIAGNOSTIC_DRAFTER_POLICY` (D3a-h) the drafter
stage's, each as canonical policy text (`planner/policy.h`), for matched
diagnostic arms such as an unqualified `candidate_numerics` proposal.

**Connected Realtime sessions.** Each open Realtime socket contributes
its resolved chat model, transcription model and, when audio output is
enabled, speech model. A session update replaces its contribution. The
last disconnect removes the preference. The shared-mode idle timeout
retains those weights, plans and conversation state. Other models release normally.
A connection causes no eager load or residency lease. Reclaim considers
eligible memory from other models first, then connected models if needed
to satisfy the grant. Optional graph capture and deferred drafter loads
cannot evict connected models. Explicit unload, manual working-set release
and release under memory pressure still apply.

**The reclaim order** (`Server::Reclaim`, `memory/reclaim.h`; D-055 as
amended 2026-10-02). Whatever can give memory back goes through one
order: captured graphs, plans, and idle conversations' state (a branch
with no session whose state no request leases), spilled to its slot's
spill file, and inactive models' clean prepared weights (partial
eviction, M6 P2: re-read from their artifact at the measured page-read
rate). The order is
GreedyDual-Size over expected costs: a candidate's priority is the
inflation value at its last use plus its kind's measured cost to restore
a GiB (a plan's planning time, a graph's capture, a spill's write of what
changed and its restore at the node's rates, 11.0 and 14.5 GB/s on a
GB10 until the runtime has measured its own) times its chance of reuse,
which halves with every reclaim since its last use and every 5 minutes
idle (one model's weights taken together count as one reclaim, not one per
2 MiB extent: M6 P2). The lowest goes first, and each reclaim raises the inflation to
what it took. Measured on `spark-b`, idle state (0.17 s a GiB) goes
before graphs (0.2–0.4) and plans (2–15) used at the same time, while a
plan or graph unused for three reclaims or a quarter of an hour falls
behind a conversation used just now; recomputing state (its tokens at the
model's `recompute_ms_per_token`, 1.4 ms until calibrated: 23 s for
16,384 tokens) is never chosen while spill has room
([memory-pressure](experiments/memory-pressure/README.md)). An idle
conversation is priced as what taking it will do: a spill when the spill
budget can make room for it, the recomputation of the spilled
conversations that room deletes added to its cost; otherwise its drop.
It is sized by its blocks (M6 R5b2a, `Llm::SpillSizesOf`): counted for
the resident blocks its spill frees, none another holder keeps (a fork's
place, another branch's entry; its own entries' claims, which the spill
drops first, keep nothing), so a conversation whose every block is kept
is no candidate; charged for the blocks it writes (a fork's mapped blocks
are copied and written, freeing nothing); its restore priced at what it
reads back; and fitted to the spill budget by its whole file (every used
extent whole). Within a kind
the least recently used goes first, the running model's last; never its
in-use floor (its most recently used plans with their graphs, within its
`plan_floor_bytes`, less what a step under way holds of its plans) nor
anything a step under way holds. A reclaim takes
all it was asked for or nothing (the caller then waits or refuses), and
no more, with one exception: a victim that gives back less than it
counted (held, or gone meanwhile; a spilled or dropped idle conversation
is credited with what it actually freed, none for a state already out of
residence)
has the order select again for the rest without it, and if the rest cannot be covered the reclaim ends short,
keeping what it took (its caller waits or refuses as for nothing). An
idle conversation that could only be dropped while a continuation holds
it is never a candidate. A retained entry (M6 R6) is a candidate only for
the blocks its branch let go that its claim alone holds (no other claim,
lease, registration or alias place; an entry whose such blocks all lie
in another's claim, an earlier turn's, goes with it as one candidate,
while entries that only share a prefix stay apart, R5b2b): ended, those
blocks are evicted, and
it is priced at its tokens' recompute; taken, an entry that owns its state
moves onto the entry store when the value gate, the write budget and
`S_spill` admit it, else it is dropped with its reason (M6 R5b2c; the
group's other members end `evicted`, served by a partial restore of its
lead; an entry whose blocks its branch still maps goes with that
branch's idle state: its spill drops the claim and keeps the entry; one
that outlived its branch, R5b2b, is credited with the blocks its retired
region keeps for its claim alone). A reclaim that may
take state first runs the retention sweep: what is past its retention
goes before anything the order prices. The order ranks a GiB, so a reclaim takes the
same order over each smaller set of the kinds too and keeps whichever covers the need at
the least total expected cost to restore: 55 MiB comes from a few stale
graphs, not a 704 MiB idle conversation (D-104). Cache charges (a plan, a graph's capture) displace other plans
and graphs and inactive models' idle weights (M6 P2: partial eviction
keeps them, cheapest to restore), never conversation state; a graph's capture takes only
what costs less to restore than a graph, and one refused is not asked
again for the next 1, 2, 4 … 256 uses of its plan. Conversation state is
displaced only for state (a growth, a restore, pinned staging), a swap,
pressure from outside, or a scoring batch's head rows (below). The order runs when a growth or restore is
refused for capacity (below; each refused member's need on its own),
when a plan, a graph, a plan's execution metadata or pinned staging does
not fit (from inside its step, which it spares), before a swap whose incoming model would not
fit, and under pressure from outside.

*A scoring batch's head rows* (D3a-j; `Server::RelieveRoom` through
`Llm::RoomReclaim`) are the one caller outside that list. A literal
completion scored with `prompt_logprobs` (or `echo` and `logprobs`) runs
chunks of full-vocabulary head rows. When a chunk's batch is refused for
capacity (cleanly, before any numeric work), it asks for the measured
shortfall, once at each batch size it tries, the engine measured at the refusal: what the refused batch still
had to allocate less what was free then, in whole extents. That ask works differently
from the order above:
- It first waits for an earlier activation's release tail, as a swap's room
  does.
- It may then spill only the resident model's idle conversations that spill
  exactly (`Llm::SpillsIdle`). It never deletes another spilled conversation
  or trims a turn checkpoint for spill room, and it takes no plans, graphs,
  weights or token histories.
- Victims go in the reclaim order's priority within their kind (reuse chance
  and idle time), so the least recently used goes first, and only as many as
  cover the shortfall.
- While more than the budget is occupied (a shared-mode shrink, a lowered
  budget), the excess is asked for with the shortfall, as a refused
  request's relief asks (`Server::RelieveRefusedState`), and only what is
  freed past it counts as room.
- If those spills cannot cover the shortfall, nothing is spilled.
- It stops at the first spill that fails. That spill's I/O failure drops
  the conversation (`Llm::SpillIdle`'s own rule), and earlier spills stay.
- Victims are counted for the blocks their spill frees, as the reclaim
  order sizes an idle conversation (above), never their whole resident
  state; the spill budget's fit still counts each one's whole state, which
  its spill file holds.
- Each spill is credited with what it actually freed, as the reclaim order
  credits an idle conversation (`MeasuredFree`, the drop in the catalog's
  occupancy): none for a state the node already evicted unspilled, so an
  ask that such a state was chosen for comes back short and the chunk
  halves.
- A request's leased branches (its own and its cohort peers') are never
  taken.

The same rows run again when the ask is covered; otherwise the chunk
halves and the smaller size asks for its own shortfall. A spill is made
only when it lets that size run, and the size chosen is the largest that
fits once idle conversations give way: the size a fresh process runs. So a repeated scoring request runs the same chunks, and its scores
agree bit for bit, whenever spilling idle conversations covers the room. A
chunk still shrinks, and its scores move within the arithmetic's geometry
noise, in these cases:
- active work holds the memory;
- the spill budget lacks room;
- in shared mode, the budget is not lent back for it;
- pressure from outside the process;
- a spill fails.

A swap's room is checked against
the catalog again after each reclaim, and a swap it cannot make room
for is refused before anything moves. One that fails partway (a read
error) is undone: what the swap brought in (the incoming model's weights
and state, never the shared workspace or a runner's pinned memory) goes
out again and the outgoing model loads back. If the undo fails too, or a
model's first load fails, no model is resident and the next activation
loads its model whole; a first load makes its room through the same
order first. A model whose checks after its load fail (its places not
pinned, or checks of what its kernels index, D-090) is evicted with its
state written back rather than left resident, and its next activation
loads and checks it again. In every case only the requests that needed the
swap fail (503); the backend goes on (D-102: recovery first). Only a
faulted node ends the process, by abort (signal 6) rather than an
orderly stop, for its supervisor to restart. The turn checkpoints' staging is set apart at
start, so a full budget never refuses one; a checkpoint that is not
saved or restored is logged.

Execution metadata (a backend's declarations, a source's construction, a
plan's report inventory) is paid as a pinned runtime extent of the domain.
Before the node starts it is judged against the measured availability less
the 6 GiB margin; once it has started, against the budget alone
(`PagedNode::AdmitMetadata`, `ChargeMetadata`), like a plan, asking the
order for what does not fit before refusing. The budget already set the
margin apart, and the dedicated pool fills the budget's headroom, so the
availability then reads a few GiB by design: judging it against the margin
again refused a fresh Gemma 3 plan in the near-8K swap beside Qwen3.8
(3.7 GB available, 35 GB of the budget free).

Memory outside the pool waits for the pool to give the same amount back
before it is allocated (G3): host payments, token and request memory, and
pinned staging, which is now charged before it is allocated. A charge
that grows rebalances the pool within its catalog transaction, and it
returns only after the backing lane has released the handles it shed
(`BackingService::AwaitShed`). It waits for its own sheds alone (and a
refill landing past the headroom), never for the pool regrowing within
it, and under the node's patience, so a hung lane cancels the wait. A
shed the provider refused refuses the charge (a forced charge stands).
The waits are counted: `pool shed waits:` at teardown and `shed_waits`
in the swap table's JSON. Before this, the pool was shed only at the
scheduler's turn end and released later on the lane. A scoring chunk's
outputs (4.9 GB at gpt-oss's 6,144 rows) then sat beside handles not yet
released, exhausted the host, and the OOM killer ended the runtime
([report](experiments/m35-gpt-oss-120b/README.md#4c-g3-the-silent-death-past-chunk-4096-was-the-node-pools-lag-2026-11-06)).
The pool's refills stop 256 MiB short of the headroom (G7,
`engine::kPoolRefillGap`, `scheduler::ReserveSettings::refill_gap`), and
in dedicated serving are also capped to remaining device demand
(`engine::NodePool::total_device_ceiling`, G8: `max_device_bytes` less
resident paged device extents) so handles drawn by a model load are not
redundantly recreated behind it when budget headroom exceeds the server's
total device footprint. Legitimate pool regrowth (e.g. after a drain or
large host charge) runs in batches of up to 32 handles on the backing lane
(`ReserveSettings::refill_batch`), yielding between creates whenever a
command, shed, or drain arrives. Sheds still follow the headroom itself.
Before G7, a decode step's host
payments crossed a 2 MiB boundary and shed one to three handles. The step
then waited for their release, and once the payments returned, the lane
created the handles again: 1.1 to 2.1 releases and creates a step, before
G3 and after it. With G3's waits that cost up to 2.5% of decode. Within the
gap a step's charge sheds nothing and its return refills nothing. The
pool's churn is logged at teardown: `pool churn:` gives the refills,
releases and sheds, with the lane's time in them
(`SchedulerStats::pool_churn`).

**The page cache (RE-057).** Linux counts clean page cache as available,
so a start beside a filled cache passes the guard, sizes its budget and
fills the dedicated pool from memory the kernel must first reclaim, and in
that state (or with fragmented or short memory) plan lowering, graph
instantiation and the first cells' decode have taken seconds longer. The
runtime logs `memory: host before the start:` and `after the start:`
(MemFree, Cached, MemAvailable) and warns, naming RE-057, when Cached is at
least 4 GiB and MemFree is below what the start allocates (the pool's
ceiling in dedicated mode, the fixed memory and largest model in shared
mode). Each graph recorded logs its device bytes, instantiation seconds,
the host's memory before it and the direct-reclaim and compaction stalls
(`/proc/vmstat`, every process's) and pages swapped in across it, with a
warning when it stalled; the runner report's `capture` object carries
`host_free_min_bytes`, `host_cached_at_min_bytes`, `host_stalled` and
`host_stalled_instantiate_seconds`, and the swap table `host_before_start`
and `host_after_start`. A cache filled after a dedicated start cannot grow
past the few GiB the start leaves free and measured harmless
([report](experiments/m35-pcache/README.md)), so nothing is preallocated
for it. The runtime takes no privileged action and its package changes no
system setting. Operators of a dedicated node may: drop the clean cache
before starting it (`sync; echo 1 > /proc/sys/vm/drop_caches` as root, or
`POSIX_FADV_DONTNEED` on the files a build or import read), and not start
it beside a build; at their own judgment, raise `vm.watermark_scale_factor`
(kswapd then keeps more memory free ahead of allocations) or set
`vm.swappiness` low so reclaim takes cache before the runtime's pages. None
of these has been measured here.

Owned-region growth charges its loading extents before taking pool backing.
A paid transfer token tracks only the resulting overlap: a pool take or
successful creation consumes it, and a successful return during rollback or
retirement restores it. This protects retained handles without authorizing
refills. The token settles with the catalog publication or rollback; unknown
work retains its complete owner. Pressure drains override retention. The pool's
shared ledger has a fixed runtime metadata payment before startup headroom is
calculated, including shared-machine mode.

**Spill writes only what changed** (D-055 as amended). Each runner
records what was written to a slot's state since its spill file last held
it: the first position a job wrote from (covering the ranges writes from
there may change, as a turn checkpoint does) and ranges copied in.
Anything else that changes the state loses the record. A spill, or a
swap's write-back, then writes only those extents. The rest are released
with the file's copy kept, which the catalog confirms by the content
generation the file saved (`scheduler::EvictOptions::unchanged`). This
saves writes for Qwen3.8 today. DeepSeek with DSpark writes everything:
its write ranges and the whole drafter region cover every used extent.
A spill that fails partway (an I/O error) leaves the state not exactly
known, so the conversation is cleared instead, the log says so, and its
next turn prefills; the reclaim counts only what the catalog shows it
freed. A restored conversation's spill files stay for its next spill and
count toward the spill budget (below), except the incoming model's during
a swap and, while it spills, the conversation's own (its whole state is
counted instead).

**Retention, the spill budget and pressure** (`[memory]`, below).
Between units and while idle, the driver deletes idle conversations,
resident or spilled, unused for `retention_hours`, and while the spilled
state (a swap's written-back conversations included, and the spill files
restored conversations keep) passes `spill_budget_gib`, first those kept
files (the conversation stays; its next spill writes it whole), then the
least recently used spilled conversation; a spill that
would pass the budget deletes those first, counting the whole state it
will hold on disk, not only what it writes (and deletes none when even
all of them would not make room), and with a budget of 0 (or a
state larger than the whole budget) idle state is dropped instead of
spilled. A swap counts the outgoing model's state as its write-back
leaves it (all of it on disk) and the incoming model's as resident:
none of the incoming model's conversations is deleted for it, and one a
request holds is never deleted; a swap that still does not fit is
refused before anything moves, and the deletions wait until the swap's
room is made, so a swap refused for room deletes nothing. It also reads MemAvailable and the
kernel's pressure-stall information (`runtime/pressure_trim.h`): under 512
MiB available, the dedicated pool's empty handles are released first (they
cost nothing to restore; the pool then refills no more until the pressure
ends, so what the order evicts next is released rather than pooled), then
one reclaim through the same order asks for what would still bring
MemAvailable back to 1.5 GiB (the mark plus 1 GiB of headroom), taking
whatever part of it the order has. In shared mode the budget then follows
(D-124 as amended): the occupancy less the shortfall, never below the fixed
memory, the largest active footprint and the conversation state the requests
hold now (measured from their live state at each adjustment, so it follows
their growth; never past the configured budget), nor while other work in a
request (an image's) runs; a held request's state growth that the shrunk
budget refuses, once the reclaim order has given what it has, is lent the
budget back by the shortfall (`Server::RelieveRefusedState`; a lift to the
configured budget relieves the whole growth, and no shrink in the next
maintenance takes the lent budget back before the growth's retry), so no
admitted request waits or fails for a shrink (a budget below what is
occupied makes no room until that excess goes, so the relief asks for
the excess with the growth and counts only what it made past it: a refused
growth is not retried on a reclaim that freed only part of the excess); and
back toward the configured budget in steps of what is available past the
target once the pressure ends. A full memory stall of 5% of
the last 10 seconds only raises the trigger to that target: a stall
alone (a compile or a copy with plenty available) is not pressure on the
runtime. Pressure ends only back at
that target, and nothing more is trimmed between the mark and the target.
While it persists, trims are spaced by a back-off that doubles from 1 s to
60 s, and a trim that found too little left goes straight to 60 s and logs
once a minute at most. No reclaim takes the running model's in-use floor
(its most recently used plans with their graphs, within its
`plan_floor_bytes`; `memory::ProtectFloor`) or anything a step under way uses. So
pressure that another process keeps up drops what lies past the floor at
that growing back-off (once a minute at most once it settles), never four
times a second. Each reclaim, deletion and pressure event is one log line
of counts, bytes and the measured costs (D-014).

**Partial eviction** (D-008; M6 P2, the default since 2026-12-16). A switch displaces only what the incoming closure
needs: the outgoing model's conversation state spills whole as before, but
its weights, like every other inactive model's, stay resident unless the
reclaim order selects them. The room is the incoming closure's missing
bytes past the budget's free room (`MakeRoomForSwap`), selected by the same
GreedyDual order across every inactive model (cheapest restore per byte,
LRU within a kind); pending selections count as credit, never as freed
memory, and are checked again (generation, lease, registration, protection)
when the swap runs. Plans and graphs give the budget back only what their
host charge holds past the node's floor (below it the start pays them
outside the budget), so every reclaim offers them only up to that charge
(`memory::LimitPlansToCharge`; inside a plan's or a graph's own charge,
up to the charge it would need, since dropping plans then shrinks that
charge below the floor too: `PagedNode::host_reclaimable`, which also
measures what each dropped one gave back); once a round's plans and graphs
gave nothing (no extent boundary crossed) later rounds offer none, and a
swap's selection selects again for the rest, without the victims tried,
while its taken and deferred victims do not cover the room
(`memory::RunDeferredReclaim`): a swap is
refused only when held or pinned bytes, or what the order may not take,
leave no room (RE-155). The incoming model's own plans and graphs count as
used at that moment (its prewarm and first output run them), so the room
ranks them as just used, behind every older candidate of their kind,
however long the model sat idle (taking them would only have its setup
rebuild them); the order still takes them when nothing else covers the
room. Only the incoming model's missing extents load; its
retained ones are not read again. The swap ends the completed outgoing
request even when the incoming closure is wholly cached. Selected donors
hand their parked backing to the incoming loads (D-033); a donor whose
class or size no missing extent takes is released before the handoff
(`ReleaseForHandoff`). A failed activation removes only what it added and
restores only what the outgoing model lost; preexisting incoming weights
and unrelated caches stay. Read bytes count actual completed storage reads.

The **whole-model control** (D-036, D-055; `ServingOptions::whole_model_control`,
`llmp_swap_pager full`) is a measurement arm, not a product mode: off by
default, with no configuration key. With it each swap and first load also
evicts every resident weight of every other model through the same swap
transaction (the same room, handoff, undo and accounting), as M3's
whole-model swap did, so partial eviction's deltas are measured against it.

The **deferred prewarm** (M6 P5; `ServingOptions::deferred_prewarm`) is on by
default since M6 P5b2. `LLMP_DIAGNOSTIC_DEFERRED_PREWARM=0` is the matched arm that
prewarms inside the swap. A swap with an outgoing model ends after its checks. A
first load with nothing resident still prewarms in its swap. The canonical prewarm
then runs while the node is idle: the dispatcher's idle loop calls
`Backend::WhileIdle` (`Server::RunDeferredPrewarm`). The prewarm stops as soon as a
request, a node query or a close arrives. `ModelRunner::PrewarmHotPlans`' `stop` is
asked before each item and between an item's lowering and its capture (P5b2's finer
stop), so work that arrives waits at most for the one lowering or capture under way.
A stopped prewarm resumes at the next idle time while the model stays resident. A
model that goes out drops what it had pending. Only a driver with idle time (the
chat route's) runs it; elsewhere a request's units lower what they use. Its gain is
a swap whose canonical plans must be rebuilt: the request's units lower only what
they use (q38-g4's new conversation after a swap 4.1x to its first token, DeepSeek
V4's first load 1.04x, other first loads within spread). Its costs are the lowering
or capture in flight when work arrives (at most 0.15 s measured, Qwen3.8) and
canonical shapes that are not warm for a request arriving before the idle time. A
trace capture shows each idle call (`plans` track, `prewarm`). The measurements and
the rule are in
[m6-p5-swap-pipelining](experiments/m6-p5-swap-pipelining/README.md).

The **per-layer swap overlap** arm (M6 P5c2; `ServingOptions::per_layer_swap_overlap`,
`LLMP_DIAGNOSTIC_PER_LAYER_SWAP_OVERLAP=1`) is **off by default** as a diagnostic
arm. When enabled, `Server::Activate` partitions the incoming model's closure into
first-use groups (`workspace`, `state`, `runtime`, `prelude`, `layer_0..L-1`,
`head`, `aux_<i>`), commits early once groups before `layer_0` are resident and
validated (`ValidateSwapGroupPlaces`), and keeps the remaining layer groups loading
in `SwapProgram` while the request opens a progressive `HoldLoadingLease`
(`BeginLoadingRequest`). `StepTransaction::Queue` runs eligible non-routed
prefills layer-sliced (`StepProgram::Slices` / `RunSlice`), waiting on each
group's `GroupEvent` via `LaunchWork::wait_events` and coalescing contiguous ready
slices; non-sliceable steps complete `FinishInFlightSwap()` first. Post-commit
`RefreshRequest` acquires any non-resident extents outside the in-flight swap's
deferred groups (propagating `over_budget`), replaces resident-only leases via
`ReplaceRequestLease` on drops or generation changes (for `Clear()`), and extends
pure additions via `SliceJob`; `SwapProgram` stops re-checking already-committed
groups `< commit_after` after commit. Calling `Server::FinishSwap` on an
early-committed swap's `SwapParts` finalizes the in-flight swap first and syncs
its telemetry back via shared state. If a
post-commit group fails, `Server::FinishInFlightSwap()` ends the request and
unwinds via `UndoSwap` (falling back to the outgoing spill-preservation check if
undo fails). Traces add `early_committed`, `committed_us`, `groups_committed` and
`slices_run` on the swap event. ABBA results and why it stays off by default are
in [m6-p5-swap-pipelining](experiments/m6-p5-swap-pipelining/README.md).

The **drafter-last loading and reclaim** arm (M6 P5b4; `ServingOptions::deferred_drafter`,
`LLMP_DIAGNOSTIC_DEFERRED_DRAFTER=1`) is **off by default** as a diagnostic arm. For models with
separate drafter weight sets (`weight_sets[1..]`, e.g. DSpark or external MTP; fused in-artifact
MTP heads inside `weight_sets[0]` are unaffected), `StepSource::TargetReadDrafterExtents` keeps
any drafter tensors read by target `stage 0` (e.g. DSpark's 51 MiB `fc.weight` tap projection) in
the target closure, while omitting the remaining drafter-only weight extents from
`SlotLifecycle::activation_everything()`, `execution_`, and `CheckPlaces` until they land.
`Llm::SetDrafterPending(true)` keeps speculation off (plain decode; `ModelRunner::Admit` also
refuses stage `>= 1` while deferred, pager invariant 1) and `Server::AdvanceDeferredDrafter` /
`RunDeferredDrafter` pages the missing drafter extents in asynchronously after the first token
(reclaiming inactive weights if needed, never active closures), validates them via
`CheckDrafterPlaces()`, resets drafter cursors cleanly, and re-enables speculation.
`Server::CancelDeferredDrafter` cancels and awaits any in-flight drafter load before swaps,
evictions, recovery, working-set release, and teardown. In `memory::ReclaimOrder`,
`ReclaimCandidate::drafter` ranks idle drafter weights strictly ahead of their target's weights
of the same priority and running state even when loaded more recently, so returns read only the
missing target extents before token 0. Traces emit `deferred_drafter` on the swap event and a
`drafter_load` span when the background load finishes. ABBA results (`dsd-bolt` TTFT 1.12x–1.50x
faster, 4 short `max_tokens = 16` wall cells slower) and why it stays off by default are in
[m6-p5-swap-pipelining](experiments/m6-p5-swap-pipelining/README.md).

Each switch keeps a **displacement record** (`SwapParts::displaced`,
`reloaded_extents`, `reloaded_bytes`): per model, the weight extents and
bytes it actually displaced (completed or parked), including weights the
reclaim order took for plan charges inside the activation (its prewarm),
and, once the swap commits, what of the incoming closure was nonresident
and paged in from storage (an extent still parked from an eviction
returns without a read and is not counted; a failed switch reports no
reload). What stays of the outgoing model's weights is measured at commit,
after a synchronous prewarm (a first load's, or the `=0` arm's), so retained
and displaced add up to what was resident. An idle-time prewarm is not in
the record: it builds only within its headroom (its floor and the free budget), and a
charge that still falls short reclaims as a request's own plan's would. The service's swap log line
ends with it, a trace capture (D-147) adds one `displaced` event per model
beside the swap, and `swap-table --report` writes it in each row's parts.
[The measurements](experiments/partial-weight-eviction/README.md) compare
partial with the whole-model control.

One model runs at a time (`Server::resident()`), but several may be
active together when their placements fit (M6 P4, below). Activating a
model whose placement does not fit beside the active ones
(`Server::Activate`) is one `SwapProgram`: the resident LLM's conversation
state written back through the zone to each slot's spill file in
`storage.spill` (named and kept across a restart in the service,
[below](#conversations-kept-across-a-restart); unnamed for the commands)
if it holds a conversation (a model with none keeps its
state resident), the weights the reclaim order selected and the workspace
only it used evicted with their backing parked for the incoming loads
(D-033's handoff), and the incoming model's missing extents (its
workspace prefix with them) paged in, its state restored if it had been
spilled. Then the model's own
checks (DeepSeek's hash-routing tables, Qwen3.8's n-gram hash) and its
places checked still pinned (D-090). The backing no load took is released
after the first output, off the swap's path. Each part is timed. The
service keeps a paid receipt for each actual activation. Its evictions and
handed-off loads retain that owner through their release or unwind, including
preparation, reclaim and rollback work. The scheduler records that owner's
handoffs, unused releases and terminal timestamp; another activation can
proceed while a prior receipt remains pending. The service collects completed
receipts between units and responses without waiting for release, and reports
failed activations separately. Same-model requests and cancelled switches
cannot overwrite another activation's measurement. Host-phase diagnostics
end with the activation; release endpoints come from its owned completion
events, independent of when a response reads them.

**Co-resident placements** (M6 P4). An activation first asks whether the
incoming placement fits beside every active model: room for what of its
closure is missing, from the budget's free room and the reclaim order,
with every active model's weights, workspace and conversation state
protected (plans, graphs and inactive models' weights may go). It is tried
only when the free room and inactive models' resident weights alone could
cover it, so a placement that cannot fit takes nothing before the swap
that follows. When it fits, the activation only loads: the outgoing model
stops running (its pipelined work drained, its request ended) but stays
active, its conversation state resident and its weight files open, and a
later switch back reads nothing (`SwapParts` reports no eviction, write-back
or read). When it does not, the activation time-slices as before: the
swap above, with every other active model sent out beside the outgoing one
(its state written back, PrepareFirstLoad's rule), so no inactive model
holds state the reclaim order cannot reach; the spill budget counts all
their write-backs with the outgoing one's, less what the spill write
budget will drop instead (each charged as a swap's write-back, theirs
first, then the outgoing model's), and a swap they would not fit is
refused before any of them moves. The first load after a recovery
(D-102's rung 2) that left co-resident models active sends them out the
same way. The fit test counts what an earlier activation's release tail
is still evicting as room (the room it makes waits for it). A switch back to an active model
that no longer fits beside the rest swaps too, and keeps that model
active if the swap fails and is undone. The whole-model control, the
time-slicing control (`ServingOptions::single_resident_control`, its
matched-control arm, which `swap-table` sets: its rows measure swaps) and
a caller asking for the outgoing state written back always swap. Every
active model's idle conversations are in the reclaim order (each by its
own index) and in a room ask's (`Server::RelieveRoom`), and a graceful
stop writes back all of them. An active model that does not run but holds
a parked or yielded request's state is one more candidate: taken, it goes
out as a swap would send it (its whole state written back within the
spill budget, its record inactive), and its request's next activation
restores it, so co-residence never keeps from the running model what a
swap would have given it (a write-back that fails part way loads back what
went out at once, and the model stays active, only the real occupancy
drop counted). Its write-backs are charged to the spill write budget as
a swap's: one the budget refuses drops that state instead (a parked
request's too, which recomputes on resume), priced so in the order and
left out of the spill budget's room, which is made before anything is
dropped; the charge of a write-back that never started goes back. Its
write-back marks memory pressure on every active model; an active model's
weights are idle weights to the order whenever it is not the running one,
so its next activation pages in whatever the order took (the catalog, not
the record, says what is resident). `/metrics` reports each active model as
resident.

**Co-resident models time-slice** (M6 P4b). Requests for different active
models never share device units: one whose model is active beside the
running cohort's waits for that cohort to end (the cohort policy's rule for
requests of one class) and then runs after a co-resident switch, which reads
nothing. Running the two models' requests together did not win on GB10, so
there is no concurrent mode: interleaving their units as lanes (P4b1) lost
to time-slicing (wall 0.85x at C1, 0.97x at C2, two Qwen2.5 0.5B
artifacts), and leaving each lane's pipelined decode step in flight on its
own stream over its own workspace (P4b2) measured no faster at C1, C2 or C4
on three pairs (Qwen2.5 0.5B FP16 + EXL3 4.0; Command R7B + Phi-3.5 mini;
Llama 3.2 1B Q8_0 + Q4_K_M): the one driver thread waits on each unit, no
decode step was left in flight at a lane change, and small-batch decode is
bound by the one memory system both models share, so the same work spread
over both models only moves the first model's completion out. The lanes and their API were
removed (P4b2). No unit overlapped in those runs. True cross-model
overlap (P4c) is back as an internal, off-by-default arm
(`ServingOptions::overlapped_lanes`). Each model gets a lane over its own
workspace. When two or more lanes decode, the slowest lane's step is queued
first, and from its step hook the others' decode units run and repeat while
its fence is pending. Across lanes the order is a cohort's, with lanes in
place of members (P4e): prompts before decode steps, each prefill alone,
the lane whose oldest waiting prompt was admitted first (then the
shortest), so the first-arriving model's prompts all run before a later
model's, as time-slicing runs them, and the later model's prompts run
before the first model's decode rather than after its whole cohort; a
lane that only delivers output goes before another lane's prefill; a lane
whose member has waited past the starvation bound runs next. That wait
is each request's own, the cohort's calibrated accounting
(`waited_seconds`: each unit that runs without it adds the longer of its
measured time and its rows at the model's `recompute_ms_per_token`; its
own unit sets it back to none), and another lane's unit adds to it as its
own peers' do, so the bound holds per request across lanes (a lane's
activation adds its measured time to the lanes left out, not to its own
members). While another model's lane still has a prompt to run, a request
for a different model waits in the route's queue (`NodeBackend::Start`
defers it, as time-slicing defers it for the whole cohort), so its
rendering and lane activation never run ahead of the earlier prompt
(RE-157). Its wait there is its own too (kept with the queued request,
with its rendering when it has one; it leaves with the request): held for
the starvation bound, it is admitted with that wait, so its prefill runs
next, never held behind every earlier prompt. P4d's order (the
shortest prefill first across lanes, lane aging by wall time) is
replaced. It is not the default: on four GB10 pairs (P4e) walls were
1.015-1.087x faster, mean TTFT 1.28-2.44x and the second model's TTFT
1.31-3.22x faster, and the first model's own TTFT is level with
time-slicing (medians within 1-2 ms; P4d's 0.48-0.99x is gone), but it
does not resolve at the 1% bound in several cells (one Gemma-pair C1
re-run 0.966x), and two small models at C2 gain under 3% (wall
`parity`): they are host-bound in both arms (GPU idle 43-47%), and
co-running kernels slow by about 17%, so overlap gains only hidden host
gaps. Overlap also maps the smaller model's workspace beside the larger
one's (raw activation-plus-pool requirements of 296-652 MiB on the pairs
measured, not a measured mapped difference). A measured gain policy was
tried and dropped (RE-151). The measurements are in
[concurrent-cohorts](experiments/concurrent-cohorts/README.md#an-order-that-keeps-the-first-models-ttft-m6-p4e). Each chat completion's `llmp` object (the cooperative and
serial paths, streamed finish chunks including a tool-call finish, and
literal completions) reports `"execution":{"time_sliced":B}`: whether it,
or an earlier turn of it, was paused for a model switch (the overlapped
lanes arm adds `"concurrent":true` to a completion that ran beside another
model's lane; the default never does). A co-resident
switch runs P4a's full after-load checks (with its prewarm deferred to idle time by default, as above): skipping them for a
model whose whole closure stayed resident (`ServingOptions::coresident_switch_skip`,
its places still checked) is an off-by-default measurement arm that has not
qualified (its warm end-to-end cell unresolved; its cold cell, a switch
back after the reclaim order took the incoming model's plans, 3.4x faster
without the synchronous prewarm); the measurements are in
[concurrent-cohorts](experiments/concurrent-cohorts/README.md).

**Per-model residency records** (M6 P1; `ModelResidency` in
`runtime/serving.h`). The server keeps what it holds of each configured
model on that model's record, not in node-wide fields: whether its
weights serve requests (`active`: admitted to the co-resident set; the
active records are `Server::active_models()`, the running one among them
`Server::resident()`) and whether a swap out wrote its
conversation state back (`written_back`: all of it on disk until its next
activation restores it; the spill budget counts it whole, `SpillView`).
Every path that moves a model updates its record: an activation (the
incoming record active, the outgoing one written back when its state
went with it), a failed swap and its undo, a failed check after a load, a
recovery (D-102's rung 2), a first load clearing the others, and a
release of the working set. The catalog stays the truth for which extents are resident; the
record holds only the server's own decisions.

**Weight files are open only while their model is active** (owner,
2026-10-09; `engine/paged_node.h` `SetActive`, `scheduler/files.h`). A
page source names its shard by identity, not by descriptor, and a model's
shards open on the driver when its activation begins (the page-in need),
each checked against the size its installed manifest lists: a shard
missing or of another size refuses the activation with that reason before
anything moves, and leaves none of the model's shards open. When the
activation ends, every model but the active ones (the resident model and
those co-resident beside it, M6 P4) is inactive and its shards are closed, each once no read that began on it is still in flight
(one whose read is in flight closes at the next activation or page-in; a
read whose completion is never proven keeps its file open to the
process's end). A recovered model (D-102's rung 2) is inactive too. So
the runtime holds the active models' shards (and the incoming model's
during an activation), not the library's, within a weight-file reserve
derived from the descriptors themselves: the chat route's connections take
the open-file limit less the 256 the runtime keeps (`kReservedFiles`), so
the reserve is the smaller of those 256 and half the limit, less one
directory descriptor a registered model and a fixed 32 for the node's own
(spill and state files, the log, the drivers'), at least one: before an activation's files would pass it, or when an open
is refused, active models that do not run close theirs, the least recently
activated first (they stay active, their weights and state where they
are, and open them again when they next run), plus one directory descriptor per registered
artifact and component (each `artifact::Artifact`'s root). A page-in of
an inactive model's weights reads nothing and fails. Raising the
open-file limit (D-102) stays as it is, for the chat route's connections.

## Engine-backed models

M3.6 replaces each family's serving class with one adapter per pipeline
kind over the shared runner (D-107; [engine.md](engine.md#the-serving-adapter)):
`Llm` (`runtime/serving.h`) for LLMs, `EngineImage`
(`runtime/engine_image.h`) for image pipelines, and the composite pipeline
runner `EnginePipeline` (`runtime/engine_pipeline.h`) with its thin
decision, embedding, speech and video adapters
([engine-components.md](engine-components.md#composite-pipelines)).
`Server::Make` picks one by the pipeline kind of the model's spec (its
settings', from the stored spec; a composition's, its stored spec's kind,
the image pipeline when it stores none) for an architecture whose
mapping carries a serving recipe (`spec::ServingRecipe`, D-118), and names
no architecture: what differs between families is the recipe's data
(default prompt chunks and the context above which they shrink, owner
bounds, whether a drafter may be configured, which settings keys apply,
the derived shared route with its prompt-chunk row bound, lanes and forced
serving policy) and a drafter mapping's `spec::DraftRecipe` (anchored,
block or MTP drafting). A v1 artifact is admitted by the approval table
(`runtime/approvals.cc`, D-109, D-118): its source receipts and native
tensor inventory name an entry, and its stored spec's SHA-256 is the
entry's (a stored drafter's composition with its approved target, its
values read from the GGUF metadata it keeps, likewise; a pinned drafter
beside a target that is not its approved one is pinned by its inventory and
its composition checked structurally); the entry's envelope is the
configuration's default, not a bound (D-119): a default context and slot
count are cut to it, and to a configured drafter's, the basis saying so,
while an override past it is admitted with a warning in the log and in
`llmp-runtime settings` (the stored spec's context and the recipe's own
owner bounds still hold), and its gates select its mapping's policy rule
(past its envelope, its rule where one holds, else the engine's default).
A target's stage plans with exactly the rule admission chose, or the
engine's default where it chose none (an entry's `kNone`); admission runs
once a registration's settings and once its build, each over its own open
of the artifact. Source receipts are as the importer
verified and declared them; admission compares them without re-hashing.
Drafter recipes name the target mapping's canonical architecture. Admission,
construction and calibration compare that identity after resolving the target's
source architecture and container; a retained source alias is not a different
model family. Source receipts, target/drafter roles, container support and the
composed spec's tensor shapes are still validated. This identity comparison does
not require re-import of targets or correctly identified drafters. Drafter component
imports publish the selected canonical drafter architecture; an earlier component
artifact published under its parent target architecture needs re-import. Its raw
checkpoint identity remains in the authenticated source/config receipts.

Serving is v1-only (D-118, slice 4b): a target or drafter of any other
format version is refused at registration ("re-import its source checkpoint
with `llmp import`"), and a configuration names the v1 import's ID; nothing
is synthesized from a compiled profile or bound by a per-family binder.
The v0 IDs in older reports are history. All LLM models (Gemma 2, Gemma 3,
Gemma 4 26B-A4B and 31B, Qwen3.8 native ModelOpt with MTP and GGUF, DeepSeek V4
with DSpark) and their drafters, as well as image compositions (`Qwen-Image-2.1`,
`Ming-Image-0.1-Design`),
are served on the shared engine through `Llm` (`runtime/serving.h`) and
`EngineImage` (`runtime/engine_image.h`). All legacy per-family serving classes,
runners, plans and graph builders have been deleted.
`src/runtime/serving.cc` (`Server::Make`) builds all LLM and drafter sessions
through `ComponentLlmBuild` (`src/runtime/component_build.h`) onto `Llm`,
image compositions onto `EngineImage`, and composite pipelines (decision,
embedding, speech, transcription, video) through `ComponentPipelineBuild`
(`src/runtime/component_build_pipeline.h`: `ReadPipelineAdmission`, the token
stage as the `Llm` its component artifact serves, the typed stages over the
device backend) onto their `EnginePipeline` adapters:
`/v1/systemone` serves structured schema decision pipelines (`SystemOne-2.0-Mini-0413`),
For late interaction, `/v1/embeddings` returns each ColQwen2.5 text query as
`data[i].embedding[token][dimension]`. Rows are L2-normalized and include
the query prefix and augmentation tokens. Each input retains its own length.
Only full-width, untruncated float output is supported. TEI, Cohere and
Ollama embedding routes require a single vector per input. Image references
require a vision encoder and are refused on the text-only query model.

`/v1/embeddings` serves dense embedding encoders (`EmbeddingGemma-2`, `Qwen3-Embedding-8B`,
`Embedding-M-Large`, `BGE-M3`, `nomic-embed-text-v1.5`),
`/v1/audio/transcriptions` serves ASR models (`Whisper-large-v3-turbo`),
`/v1/audio/speech` serves speech compositions — autoregressive talker + code predictor +
codec pipelines (`Qwen3-TTS` 12 Hz 0.6B/1.7B variants, `Breeze-TTS-2`) and non-autoregressive
acoustic/vocoder pipelines (`Kokoro-82M`), with voice cloning (`reference_audio` and optional
`reference_text`) active on models that bind the encoders named by `CloningNeeds` on
`EngineSpeech::voices()` (`runtime/voice.h`, e.g., `Qwen3-TTS` Base variants; models without
cloning encoders refuse `reference_audio` as `unsupported_parameter`, and `reference_text`
without `reference_audio` gets the parser's `400`) — and `/v1/videos` serves T2V and
raw-image I2V video diffusion pipelines (`LTX-2.5`, `MiniMax-H3`). Any unserved or
mismatched composition answers `invalid_model_type` (`400`). All are gated by
`src/runtime/component_admission.h`
(validating every stored v1 `spec.json`, tensor formats, component catalog,
fold receipts and mapping recipes directly under D-119). Historical LLM
approvals are retained only when their complete source and execution contracts
match; image admission likewise validates the ordered component closure and
stored family unconditionally, retaining an `ImageApproval` only when the
composition receipts, ordered component identities, sources and transforms,
inventories, and stored specs all match. These historical overlays do not gate
structural admission. Numerical image evidence is projected from the
authenticated composition identity and actual graph roles, independently of
that historical overlay.
A Gemma 4 model with a `drafter` (its assistant) speculates on the engine: three
drafts a unit, each pass at the committed positions reading the target's cache
frozen and its final-norm features, then one verify, greedy agreement or seeded
speculative sampling deciding what stays; M3 refused a Gemma drafter. A gate-only
diagnostic (`ServingOptions::diagnostic_skip_turn_checkpoints`, set by the service
from `LLMP_DIAGNOSTIC_SKIP_TURN_CHECKPOINTS=1`, never from configuration) makes an
engine-backed model skip each turn checkpoint's save, so M3.6's speed gate compares
equal work with a baseline whose M3 classes could not save one
([defect 3](experiments/m36-baselines/README.md#defects-in-the-baseline));
the gates ran with it, and it stays as a diagnostic.
The parts of an
engine-backed model's runner are built at its Setup
(`runtime/component_build.h`): the spec its v1 artifact stores (composed
with its drafter's when it speculates), its components' state layouts and
batching, and a component step source a stage planned under its
mapping's policy rule for the serving envelope (the family's recipe as data: its context and request slots
choose the rule, which also says whether prompt chunks and owners step
alone and how many prompt chunks are planned ahead) over GGML's registry
and lowered onto its graphs, on the model's own stream, with a cuBLAS
handle over a workspace the runner maps and charges as its own; a head
row is the head's vocabulary of logits, and a greedy row's token is
chosen on the device. Any other architecture is refused at Setup with
that reason, and so is speculation on with no drafter in the parts. What
of its chat template the chat route serves is its serving recipe's data
(`ServingRecipe`'s chat fields), whatever template renders (a native match,
an owner's `chat_template` or an edited one never widens it): Gemma 4 keeps
the slice its retired M3 class served (thinking off by default and refused
on, tool declarations refused, its channel and tool-call openers ending a
reply); DeepSeek V4, like its M3 class, thinks unless a request turns
thinking off (llama-server's `/apply-template` default, which rendered its
references' prompts); the others serve their whole template. A conversation an M3 class kept across a restart
(record version 1, no longer read) is refused at start and its files
discarded, once ([below](#conversations-kept-across-a-restart)).

`Llm final : Served` owns its branches, prompt and generation sessions,
turn checkpoints, spills and kept conversations together with its shared
`ModelRunner`. There is no family subclass or branch-operation vtable.
The public session API uses direct calls into `runtime/llm_execution.cc`;
`LlmBuild` and `LlmBuildParts` (`runtime/llm_build.h`) supply the component
source, layout and capabilities. The source and node-owned runner lifetime
remain separate from the wrapper's host conversation lifetime.

A branch is the request slot of its index. Prompt chunks and joined prompt
waves run as prefill steps, omitting unused heads, with upcoming chunks as
futures. Plain decode runs in the plain decoding mode; speculative steps
use the declared drafters and the shared decoding orchestrator. Every state
operation goes through the slot lifecycle's position and completion checks.
The fake-backend controls use this same concrete Llm and runner, injecting
numeric failures at the step source and completion/copy failures at the
provider or lifecycle boundaries.

Its settings are the model's (D-103: context, prefill chunk,
request slots, speculation), given to the build of its parts and capped by
what they hold. The image adapter registers, pages and plans its runner
like any model and runs its stages (encoder, denoiser steps, decoder) as
planned step programs. After a load (`AfterLoad`, before the swap is
ready) it plans every stage and records each run its sequence makes (a
stage's first run, and a run right after a run of the same stage), so a
model's first generation in a process replays them; plans and recordings
outlive a swap out. A run right after a run of the same stage is warm: it
skips the inputs the stage declares invariant within a generation
(`ImageStage::invariant`: the denoiser's text rows, positions and mask) and
the plan's prologue that only they feed (planner/plan.h
`PlanOptions::invariant`).

Image requests batch (slice IMGB, rule 11;
[report](experiments/m35-image-batching/README.md)). The dispatcher joins the
queued `/v1/images/generations` and `/sdapi/v1/txt2img` requests to one
model, as it does decisions and speech, and `NodeBackend::GenerateImagesBatch`
runs their images (image `i` of an `n`-image request the image of seed
base + `i`) in waves of one output size and step count, up to
`Image::batch_capacity` (16, the typed graph's owners) and what the node's
memory admits: a wave whose geometry (or run) is refused for room runs again
as halves. A wave is one geometry (`EngineImage::PrepareBatch`,
`ComponentImageGenerationGeometry` over the members): a text stage for each
distinct drop with a member an owner, each member's prompt padded to the
wave's longest with its last token (the encoder is causal, so its own rows are
unchanged); the denoiser with the members on its one owner's images axis (one
product a weight a step for the whole wave; each image attends only its own
rows under its own mask plane, its padding rows hidden from the others and
attending only themselves); the decoder with a member an owner. Each member's
text rows and latent are views of the wave's ports (`StagedPort::view_of`).
One image is exactly the single image's geometry and numerics. Each member is
admitted with the batch's work, the model swaps in once, a member refused
alone is answered alone (`400` before any of its images ran), and one
cancelled before or while its wave runs is answered `499` while the wave goes
on for the others. A wave is a speed feature, so it runs only where it wins
(AGENTS.md rule 11; `runtime/image_wave_policy.h`): the node measures its
waves' cost an image-step by model, output size and step count, runs a new
key's images one at a time until the single image has two samples, then
tries the wave its queue offers (twice), and keeps a wave of k images only
where it costs at most 1/1.05 of the single image; once a wave loses at a
key, no other width is explored there. On the GB10 the Qwen-Image denoiser
is compute-bound from 512² (IMGB: waves 0.81-1.0× of one image at a time),
so the policy runs those images in turn. `LLMP_DIAGNOSTIC_IMAGE_BATCH=N` (a
measurement diagnostic, never configuration) forces waves of up to N
images; 1 is the sequential path.

## Turns

*Retention entries (M6 R4):* each cooperative chat turn is looked up in the
node's retention index when admitted and, once completed, publishes a
continuation entry that claims its branch's whole shareable state blocks
([retention-policy.md](retention-policy.md), "As built: entries in
serving"); clearing, rewinding or spilling the branch ends its
entries or drops their claims first, and an entry ends with a turn
checkpoint its restore points rest on (or, for snapshot-only state, once
its branch advances past its endpoint). A yielded turn keeps its one
admission for its resumption; an output-only resumption publishes nothing.
The reuse below is unchanged.
*Victim order, sweep and `M_state` (M6 R6):* the distinct bytes entries'
claims hold stay within `M_state` (`Server::RetainedCap`, `[memory]
retained_state_gib` within its dynamic ceiling): past it, at a publication
or when the budget lowers the cap, entries end in the victim order
(expired, superseded past their grace, least recently refreshed; miss
reason `evicted`), dropping claims, never state (D-007). The retention
sweep (`Server::SweepRetention`) runs with the driver's maintenance and at
once when a reclaim that may take state starts (admission pressure); an
entry whose blocks no branch maps any more is a candidate of the reclaim
order below (`retained entry`) ([retention-policy.md](retention-policy.md),
"As built: victim order, the sweep and M_state").

An LLM holds one default conversation branch: the tokens its state has seen. A turn's
tokens (the conversation rendered by the model's chat template) extend it
when they start with it, and only the rest is prefilled. Otherwise it
restores the nearest retained turn checkpoint inside the exact common
token prefix, then prefills the suffix; without a matching checkpoint it
clears first. A turn is one request (D-093): the model's closure
leased once, the prefill chunks ([below](#prefill-chunks-and-cancellation))
and every decode step jobs under it. Decoding is greedy and, where the
model has a drafter, speculative by default (D-092's batched verify:
DeepSeek's DSpark draft and verify as one job, Qwen3.8's MTP draft then
verify), each step accepting the drafts the target agrees with; `--plain` decodes one token a step. The chat route may
sample instead (a `temperature` above 0): seeded, each token drawn at its
position in the conversation (execution/sampling.h), and when speculating
each draft accepted by speculative sampling (`VerifyDraft`), so the
tokens are distributed as plain sampling's; a seed repeats a reply, but
for a DeepSeek request in waves of more than four, whose verify is cut to
its share of the wave's rows and so accepts drafts at other positions,
depending on its peers ([request slots](#request-slots)). (Plain
and speculative sampling turn one seed into different tokens, so DeepSeek
keeps every wave with a sampling member speculative, below.)

Plain non-speculative greedy decode without requested logits selects its
I32 token on the GPU for DeepSeek, native/GGUF Qwen and Gemma; only four bytes
per owner return to the host. Complete head arithmetic is unchanged. The
prepared scalar hook, scalar fallback and joined routes share eligibility and
validate completed token IDs before publication. Sampling and scoring retain
rows; a joined wave returns rows for every owner when any owner needs them
(per-owner result kinds remain a diagnostic: measured slower for tool-call
waves, [tool-sampling speed](experiments/tool-sampling-speed/README.md)). A
tools request takes the device path at every greedy step with no forced
span pending, the host making only the choices its constraint refuses, from
the head row the runner reads back ([tool calls](tool-calls.md)). DeepSeek adaptive joined plain decode also publishes
device IDs through the existing kept-token contract, preserving every target
feature and drafter-ring write; scalar speculation and draft/verify are
unchanged. Qwen speculative Draft/Verify keeps its existing lean ID contract. Prompt
completion uses the same device publication for an eligible greedy request,
through the shared prompt session. The actual generation options select the
output before work; requested logits, positive-temperature sampling, tool constraints, scoring and
unbounded padded heads retain full rows. A bounded padded head remains eligible.
The session consumes its chosen token directly into generation while it still
owns the branch; Finish, cancellation and failure discard the token. Resumed
sessions reuse their existing anchor without another first-token choice.
Assistant features, injected state, catch-up, exports and carry remain in the
same graph and completion path. Setup measures both prompt output variants.
Plain device argmax matches host ties and NaN placement, including a NaN at
index zero. [Decode controls](experiments/plain-gpu-tokens/README.md) and
[prompt publication controls](experiments/prompt-gpu-tokens/README.md).

Qwen3.8 greedy speculation chooses depth two or three using a moving
acceptance average and a measured relative step cost of 1.16 (its
`depth_cost_ratio`, model settings above). It tries
four complete steps at each depth, then probes the other depth for four
steps after 32 observations; a change needs a predicted 3% gain. Output-
or context-truncated verifies do not train the policy. Its schedule is
saved with conversation state, independent of timing. Seeded sampling
keeps depth two, as does a configured prefill chunk of only three rows.
Generation stops at the template's end-of-turn tokens, the token limit, or
when the route ends it (a stop string, the client gone, the runtime
stopping, and only where the owner configured them, a stall with
`stall_action = "fail"` or a non-streaming deadline;
[progress and deadlines](#progress-and-deadlines)), always between
steps; the same ends a prefill between its chunks (below). A stream whose
client stops reading pauses between steps until it reads again
(backpressure, [the chat route](#the-chat-route)). A model whose
chat template neither a native renderer nor the interpreter accepts is
refused at registration, naming its hash. A job that failed after it may
have run leaves the conversation unknown, so the next turn clears the
state first.

The host-side `Llm::Branch` owns that conversation's history, turn checkpoints,
sampling scratch and saved cursor. Its move-disabled generation session borrows
stable options and callbacks, prepares one step, and applies its completed
result through the same acceptance and history logic as scalar generation.
The legacy methods forward to this model-owned default branch. Only this branch
is exposed; native execution still uses the runner's default state.

The turn cache keeps a checkpoint a turn on the current branch, captured
before the renderer's assistant opening, bounded by real resources (D-102),
not a count: each expires `retention_hours` after its creation, they count
toward `spill_budget_gib` beside the spilled conversations (which come
first: before a capture and between units the oldest checkpoints of idle
conversations are deleted until both fit, `Server::TrimTurnCheckpoints`).
The capture's complete padded file is admitted before it is written,
counting checkpoints held by active requests too: if those leave too little
room, the optional capture is skipped; a zero budget writes none. State
spills also count these files: eligible checkpoints yield first, and a
spill that cannot fit beside checkpoints still held by a request is
refused or deferred. Trimming remeasures both totals after each deletion.
An admitted capture reserves its padded disk capacity until its file is
published or the failed/cancelled capture is cleaned up. State-spill admission
counts that capacity too, including when fallback checkpoint staging reclaims
memory synchronously before the checkpoint file is published.
A conversation keeps at most 64 turn checkpoints (`kMostTurnCheckpoints`). That boundary survives
a client removing earlier reasoning; the opening itself can change when
the assistant becomes a history message. Checkpoints copy whole used
physical pages that later work can overwrite: recurrent and ring state,
partly filled pool blocks, padded cache tails, DeepSeek dummy cells and
the drafter's mutable state. Immutable earlier cache pages stay in the
current branch's live state or its ordinary spill file. Rollback restores
the complete footprint and drops newer tail pages, then restores the
speculation cursor and adaptive schedule. It also discards checkpoints
newer than the selected boundary.

Each checkpoint owns a private direct-I/O file in the spill directory:
in the service a named owner-only file kept across a restart with its
conversation (removed when the checkpoint is dropped,
[below](#conversations-kept-across-a-restart)), unnamed for the
commands. One cataloged 2 MiB staging buffer plus alignment space is
allocated only during a transfer. The cache does not keep pinned payload
copies between turns. A failed allocation or disk write skips publication;
a failed restore clears before recomputing. Uncertain device completion
quarantines state and retains staging until process exit.
Checkpoint transfers check cancellation and beat the progress watchdog
between each page. A cancelled capture drops its unpublished file and
keeps the completed prefix; a cancelled partial restore clears before
reuse. The page currently in flight completes first.

Checkpoints expire for reuse `[memory] retention_hours` (168 hours by default)
after capture; looking one up does not renew it. Idle live history, and
an idle conversation's spilled state, expire after as long unused: the
driver deletes them between units and while idle, and a lookup treats
them as gone whether or not it has. Physical file cleanup of checkpoints
is lazy at the model's next request or destruction, and `Clear`,
`Forget` and a diagnostic full-state restore drop all entries; a restart
keeps those of conversations whose whole state was on disk (D-105).

An idle conversation the reclaim order spills keeps its history: its
next turn's first unit restores its state exactly from the slot's spill
file before reusing it (refused for capacity like a chunk, and run again
once the order made room) and prefills only its new tokens. A turn that
does not continue it discards the spilled state as a clear would.
A turn whose prompt extends an idle resident peer branch's history (its
"peer's pages"), or follows a shared-prefix leader's restored state, forks
that state (D-146, M6 R3e1): the extents wholly below each stage's settled
count are mapped from the peer, copied only when either side writes into
them, and the rest is copied device to device; a cut never falls inside a
bidirectional media span (D-129). A peer that clears moves to a fresh
state region and leaves the shared blocks to its forks (R3e2a; the forks
copy them only where that move is refused), as one that restores below
the fork point does. A swap's eviction still makes every fork's state its own first,
before the swap sizes its room and charges its write-backs, so both see
the private copies; those copies are device copies, never charged to the
spill write budget, and the fork's entry they drop gives nothing back to
it (owner, 2026-12-17). See [state block sharing](state-block-sharing.md)
("As built (R3e1)", "As built (R3e2a)").
A new conversation whose admission's retention lookup found an entry
that claims its whole state (per-position state, one stage: M6 R5b2b)
forks from that entry at the lookup's reuse when nothing else (its own
history, a turn checkpoint, a shared-prefix checkpoint or a peer's pages)
reuses as much of the prompt (`retained entry` in the reuse log):
the entry's whole blocks are mapped and its private part copied, from
its branch's region or, once that branch cleared, rewound or forked over,
the region it moved off, so a conversation's state outlives its slot. An
entry gone meanwhile is a miss that falls through to the other paths
([retention-policy.md](retention-policy.md), "As built: entries outliving
their branch").
This is computation reuse within one model's current branch, not session
identity or the independent shared-prefix and branch cache planned under
D-031. The native control and measurements are in
[turn reuse](experiments/turn-reuse/README.md).

Image requests prepare prompt and noise at initial or completed boundaries.
Noise may be a paid immutable BF16 row/channel buffer or runtime file input;
exact dtype, layout, extent and finiteness are validated before use. Source
construction is paid before allocation. Same-layout replacement retains
addresses and captures; geometry replacement measures and adopts atomically.
The runtime parses requests and files and observes output. The engine's
`StagedExecution` owns stage execution and retained retirement. Current VAE
execution requires F32 weights; F16/BF16 imports remain preserved and ordinary
admission explicitly refuses them.

## Conversations kept across a restart

The service keeps a request slot's conversation across a restart of the
process (graceful, a crash, or [hang recovery](#hang-recovery)'s
restart) when its whole state is on disk: spilled by the reclaim order,
written back by a swap, or spilled at a graceful stop (D-105). The next
process adopts it with its turn checkpoints, and its next turn restores
the state exactly from disk instead of prefilling it again: the reply
equals the one an uninterrupted process gives. State resident at a crash
or a hang's exit is not kept (its next turn prefills). The serving
commands keep nothing and leave what the service kept alone.

Retained entries spill into a separate store beneath the same role,
`entries/` (`runtime/spill_store.h`, D-055 as amended 2026-12-17): 2 MiB
slots in preallocated slab files, shared blocks written once, every block
digest-checked on restore, and a sealed record per spilled entry written
at idle or a graceful stop, each adopted on its own at the next start with
`keep_across_restart` and removed with the rest of `entries/` otherwise
([retention-policy.md](retention-policy.md#victims-spill-and-exhaustion),
"As built: the spill store"). Its records share this one's sealed-JSON
form (`runtime/durable_record.h`). Since M6 R5b2c a retained entry
that owns its state moves onto it under pressure, a hit restores it
block by block (a partial prefix reads only its blocks), and entries
kept across a restart are registered again at the start for a served
artifact (retention-policy.md, "As built: entries on the entry store");
since R5b2f1 an idle conversation whose whole state is the entry
resting on it moves onto the store in its slot file's place when it
spills, and since R5b2f3 (D-105 as amended 2026-12-19) every remaining
conversation spill — snapshot-contract, past-/no-entry, paused-request,
and swap/eviction write-backs — moves onto the entry spill store too,
retiring per-slot spill files, `StateKeeper`, and the
`llmp-kept-conversation` record under `conversations/` (one durable
format, `entries/`, unified on `EntryMeta::stages` with `conversation`,
`slot`, and `decoding` fields, re-adopted at startup when
`keep_across_restart` is true and deleted otherwise). Each stage's `taps`
array records the current and previous feature spans (first position, row
count and carried rows for each). A conversation restores these with the
tap cells and the `lag` between saved cell count and catch-up cursor,
so a lagging drafter reads the same features after restart.
Older records missing these fields fail strict parsing and are recomputed.
An entry's spill is gated on the blocks it newly
writes, and an entry whose layout is not the serving model's is deleted
at startup (R5b2d). Its writes and reads run on the node's storage lane
through a few pinned staging slots set apart at the start, several in
flight (`engine::FileTransfers`, R5b2e); the entry publishes only once
every write retired. The service opens
it once at its start; the serving commands never do. Every slot
write-back and checkpoint is charged to the spill write budget
(retention-policy.md, "The spill write budget in serving"): an idle
conversation whose write the budget refuses is dropped, not written. Memory pressure is set per residency: from the first persistable reclaim
after a model becomes resident (the server spilled, wrote back or dropped an
idle conversation's state to make room, a parked co-resident model's
write-back included) until it is swapped out or evicted, its next
residency starting without it. Memory is node-wide, so a reclaim of any
model's state marks every active (co-resident) model
(`ModelResidency::pressure`; owner, 2026-12-17).
Shared-prefix and intermediate turn checkpoints are reuse caches captured
under pressure. A kept conversation's whole-branch entry
(`keep_across_restart`, D-105) is a durability write independent of
pressure and subject to the budget and its value gate.

**Retired per-slot files (pre-R5b2f3; D-105 as amended 2026-12-19).** Before
R5b2f3 moved every conversation spill onto `entries/`, the runtime wrote
per-slot files beneath `conversations/<artifact ID>/` (created mode 0700;
each file created 0600, owned by the runtime's user; at startup R5b2f3
removes any retired `conversations/<artifact>/` subdirectories while keeping
`conversations/.reasoning_sig_key`). Before R5b2f3, a directory or file found with another owner, looser modes, more links or
as a symbolic link is used as it is, links followed, and reported once per
directory at start and by `llmp doctor`; one the runtime cannot write
keeps nothing and is left as it is, and a slot whose file cannot be made
there after the start looked (the directory closed to writes since)
spills to an unnamed file that run, said at start; D-105 as amended on 2026-10-09,
the checks of the record itself unchanged): `slot-N.state` is slot N's spill file (each used
2 MiB extent at its place, region by region), `slot-N.record` its record,
`slot-N.turn-K.state` its turn checkpoints (whole state pages, each at a
4 KiB-rounded place). An [engine-backed model](#engine-backed-models)
kept a spill file per pipeline stage (D-112): `slot-N.state` for the
target, `slot-N.stage-S.state` for drafter stage S. A model's directory was
named by its artifact's ID. `conversations/.reasoning_sig_key` remains for
encrypted reasoning signature continuity across restarts.

**Retired record (`llmp-kept-conversation`, pre-R5b2f3; format version 3, D-112)** was
strict JSON, written whole (a temporary file synced and renamed over it,
only if it is still the file written, the directory synced) and ending
with the XXH3-128 of everything before it. It names a file a stage
(`stages`), and its extents' and checkpoint ranges' `region` is the stage;
its layout is `model::KeptLayoutId` (the spec bound to its artifacts and
every stage's layout). Version 1 (the retired M3 runners' one spill file a
slot) and version 2 (SHA-256 digests) are no longer read: a record of either
is refused like any record that does not validate and its files discarded;
nothing is migrated. Its fields:

| Field | What it holds | Refused when |
| --- | --- | --- |
| `format`, `version` | `llmp-kept-conversation`, 3 | another format or version |
| `build` | the version, commit, SDK, target and the executable file's device, inode, inode generation, size and modification time, the execution seal, and the artifact's content digest (D-138: a re-import keeps the ID, not the content) | not this build's (another build, or this one rebuilt or reinstalled) or not this content's |
| `artifact`, `drafter`, `layout` | the model's artifact and drafter IDs; `model::KeptLayoutId` | not this model's or layout's (a changed context is another layout) |
| `slot`, `stages` (each `file`, `device`, `inode`, `generation`, `file_bytes`) | the slot, and each stage's spill file's name, identity and size (its region's bytes) | another slot's or stage's, or not the file it names, or another size |
| `extents` | each used extent (stage, index) with the XXH3-128 of its 2 MiB in its stage's file | outside its region or layout, out of order, none, or a digest the file does not match |
| `tokens`, `cursor`, `decoding`, `used_unix_ms` | every token the state has seen, the speculation cursor and draft schedule that go with it (`execution::DraftSchedule`: the conversation's acceptance profile and the draft depth it chooses) (its relative cost is the machine's calibration's now, D-103, never a reason to refuse), and the last use (wall clock) | a token outside the vocabulary, more than the context, a draft schedule of another maximum or form, or past `retention_hours` (a last use after now, a clock ahead then or behind now, is read as now: the digests guard the content, and `llmp.service` starts after `time-sync.target`) |
| `checkpoints` | each turn checkpoint: its file and identity, position, creation, pages, footprint, cursor, draft schedule and each page's XXH3-128 | (that checkpoint alone is left out) |
| `digest` | the XXH3-128 of the record before it | the record cut short or edited |

*(Historical, retired in R5b2f3 — see D-105 as amended 2026-12-19.)* Previously, a record existed only while its slot's state was wholly on disk and nothing
had written the file since: the driver removed it before anything could
change the file or make the state live again (a turn restoring it, a swap
bringing the model in, a clear, a discard, retention, the spill budget),
and after a spill or a swap's write-back completes, with the state
settled (a verify's owed restore run first, where no request holds the
model's stream), queues a new one. Only the latest queued record for each
slot stays, and invalidation drops its queued token and checkpoint copies
immediately; the worker may hold one other record while hashing. A keeper
thread (`runtime/state_keeper.h`) syncs the files, hashes them on four threads and writes
the record unless the slot was invalidated meanwhile, off the driver's
path (written and synced beside its name, renamed over it only while the
slot is still current and the file there is still the one written, told
by its open descriptor with no reopen; a failed commit leaves no
temporary file holding the conversation's tokens; its directory synced
after; no file is read,
written, renamed or removed and nothing logged under the keeper's lock, so
a turn that invalidates a slot never waits on the worker's filesystem calls
and the last resort's drain keeps its deadline. Invalidation's own unlink
still waits on the filesystem. An invalidation during the rename removes the record, and the
worker removes it again once it sees one came); turn
checkpoints, which never change, are hashed once. The hashing is
background work: its threads run at the lowest CPU and I/O priority
(nice 19, the idle I/O class), wait between extents while a swap or a
prefill runs, or while the node has any request open (`StateKeeper::SetBusy`,
D3a-j: so a spill's record is made when the node is idle, not beside the
requests that follow it), and for 250 ms after, and stop at the next extent
once their slot is invalidated. Under continuous requests a record waits;
until it is written a crash leaves none for that slot, and a drain (the
service's stop) makes it at once. A keeper stopped while it hashes finishes the record
it is making (no longer yielding), so its slot's files and checkpoints stay
listed; what is still queued then is abandoned. A crash at any moment leaves a record that
describes its files exactly, or none, or one removed just before it (a
removal is not synced) whose spill file may have changed since: the next
start refuses it unless every extent it lists still hashes as recorded,
and adopting it empties every extent of the file it does not list, so the
conversation reads its own state and zeros beyond it, as a fresh slot
does. Turn checkpoint files are covered whole by their digests.

**At start** (pre-R5b2f3 D-105 historical flow; since R5b2f3 the service
opens `entries/`, removes retired `conversations/<artifact>/` directories
while preserving `.reasoning_sig_key`, and re-adopts valid entries when
`keep_across_restart` is true and `spill_budget_gib > 0`, deleting them
otherwise; at a graceful stop idle conversations spill onto `entries/` only
when restart persistence is enabled; at hang recovery's last resort the
watchdog thread does not touch `SpillStore` or `spill_writes_`). Before
R5b2f3, before the models registered, each slot's record was read,
checked and its files hashed; what validates is adopted (its spill file
kept as it is but for the extents its record does not list, which are
emptied; its history, cursor, draft depth and last use restored, the
slot marked spilled until a turn restores it), and everything else in
the directory is removed: refused records and their files, other slots'
files, other models' directories, temporary files. A record whose token
history does not fit this start's memory but which otherwise checks (its
identity, layout and retention) leaves its model's directory as it is for
a later start; that run keeps none of the model's own conversations
across a restart. So does a record this start cannot read for want of its
own resources (no usable `/proc`, descriptors or memory,
`kept::ReadableLater`); one no start could read (not readable to the
runtime, a link loop, an I/O error) is refused. The start logs each
refusal with its reason and each adoption with its token count, never
content (D-014), and extends the service manager's start timeout as it
goes. **At a graceful stop** (SIGTERM) the resident model's idle
conversations are settled and spilled within the spill budget, the
most recently used first, each deleting only spilled state used before
it (the least recently used first); one that cannot fit is not kept, and the keeper writes every record
queued while it makes progress (a minute without any ends the wait),
extending the stop timeout as it goes; the log says how many and how much
was hashed. **At a hang's exit** the records already queued get at most
10 s (the drain's deadline holds even for the keeper's lock), and the
process exits 2 s past it whatever still blocks (a drive that holds a
write, a log that cannot be written); nothing new is spilled.

Retention and the spill budget apply while the service runs and across
the restart: an idle conversation, adopted or not, expires
`retention_hours` after its last use and each turn checkpoint
`retention_hours` after its creation (deleted with their files, the
record rewritten without an expired checkpoint), an adopted
conversation's state counts toward `spill_budget_gib`, and a budget of
0, or `[memory] keep_across_restart = false`, keeps nothing (the
directory is removed at start).

**What this exposes** (D-105, D-014's note). The records hold each kept
conversation's tokens (its text, through the tokenizer) and the spill
and checkpoint files its KV state, owner-only, where before D-105
nothing outlived the process. While the service is stopped, or after a
crash, nothing enforces retention until the next start; a graceful stop
writes every idle conversation still resident to disk; removing the
package keeps the files, and purging it removes the default spill
directory's `conversations/` (one configured elsewhere is the owner's to
empty). An owner who wants nothing on disk past the process sets
`keep_across_restart = false`.

**Measured** (`spark-b`, GB10, 2026-10-03; DeepSeek V4 Flash with DSpark
and Qwen3.8 with MTP at contexts 32,768 and 33,792, greedy;
[hang recovery](experiments/hang-recovery/README.md)): a Qwen3.8
conversation of two turns (265 tokens), written back by a swap to
DeepSeek, then the service stopped with SIGTERM (5.0 s, 1.8 GiB hashed in
2.1 s at the hashing's background priority), killed with SIGKILL once its
record existed, or exited by hang recovery's rung 3 and restarted by
systemd, then started again: each adopted it (the start 3.5 s, under the
calibration the first process recorded), and its third turn reused all 265
tokens and replied exactly as the uninterrupted control did, reasoning
and answer. DeepSeek's conversation, spilled by the graceful stop, was
adopted too and its second turn restored its turn checkpoint from the
adopted file and replied as the control did (killed, it was resident and
prefilled again). One byte flipped in the spill file, or the restart with
another context, refused Qwen3.8's (`its digests differ`, `its state
layout is not this runner's`; DeepSeek's still adopted) and the turn
prefilled from the start. The background hashing cost the swaps nothing
measurable: three alternations of the two models swapped in 9.42–9.47 s
and 7.64–7.70 s with records kept, 9.47–9.51 s and 7.73–7.76 s without.

## Prefill chunks and cancellation

A turn's prefill runs in chunks (`runtime/prefill.h`). The chunk is the
model's `prefill_chunk` if configured (1 to 262,144 rows), else the
runtime's default for the model, and in either case at most what the
model's state layout admits at its context (DeepSeek: the window cache's
cells less its 128-position window, and its fast plan's F16 attention
mask over the ring and compressed cells under 2^31 bytes, RE-037:
13,528 rows at a 262,144-token context, 4,096 to 1,030,144 and 4,024
at 1,048,576;
Qwen3.8's fast graph: 8,192 rows) and below the context, in whole 8-row
tiles. The reference graph's host
masks have the separate RE-037 bound of F32 [context, rows] tensors under
2^31 bytes: 4,095 rows at 131,072 and 2,047 at 262,144. The configured
prefill chunk's cap stays 262,144 rows, as do the
runtime's default chunks: Qwen3.8 4,096; Gemma 4 4,096 outside its qualified
envelopes (D2f-2d: 1.28-1.66x the prefill speed of the 128 rows its retired scalar
runner took, on 26B-A4B EXL3; inside an envelope its rule's rows stand: 1,024
on 26B-A4B, 256 on 31B, 512 on E2B/E4B;
[report](experiments/m35-d2f2d/README.md)); DeepSeek 4,096 to a 262,144-token
context and 2,048 above it, since its attention mask is sized for the
whole context (at 1,048,576 its capped 4,024 rows fix 4.50 GiB against
2,048 rows' 2.36 GiB, room the recorded 1M conversation's state needs). Every supported
context has a chunk: at the minimum, 512,
DeepSeek's chunk is 384 rows and Qwen3.8's 504. A chunk of 1,024 rows or
more runs in whole tiles and its few remaining rows as a chunk of their
own, since GGML's attention reads the mask in whole 8-row tiles from
1,024 rows on (RE-036). Registration logs each model's chunk.

**The defaults** were first sized from the runtime's own prefill
(`llmp-runtime chat`, speculative, so each chunk also feeds the
drafter; one model configured, context 8,704; `spark`, GB10, 2026-09-29;
the best of two turns each, from a cleared state; bold, that sizing's
choice, before the DeepSeek stage mechanisms):

| Model, chunk rows | 8K-token prompt | ~2K-token prompt | Longest chunk (8K) | Fixed memory (workspace) | Peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek, 256 | 220 tok/s | 224 | 1.29 s | 0.76 GiB (0.24) | 105.6 GiB |
| DeepSeek, 512 | 312 | 318 | 1.77 s | 1.01 (0.47) | 105.4 |
| DeepSeek, 1,024 | 391 | 392 | 2.78 s | 1.52 (0.94) | 106.2 |
| **DeepSeek, 2,048** | **463** | **458** | **4.66 s** | **2.54 (1.87)** | **107.3** |
| DeepSeek, 4,096 | 459–481 | 505 | 8.98 s | 4.58 (3.74) | 109.2 |
| DeepSeek, 8,192 | 461 | 503 | 17.5 s | 8.65 (7.47) | 113.6 |
| Qwen3.8, 512 | 1,301 | 1,285 | 0.41 s | 0.72 (0.18) | 75.6 |
| Qwen3.8, 1,024 | 1,711 | 1,635 | 0.61 s | 0.98 (0.35) | 75.9 |
| Qwen3.8, 2,048 | 2,065 | 1,923 | 0.99 s | 1.50 (0.70) | 76.3 |
| **Qwen3.8, 4,096** | **2,320** | **2,199** | **1.72 s** | **2.56 (1.39)** | **77.5** |
| Qwen3.8, 8,192 | 2,426 | 2,214 | 3.18 s | 4.68 (2.77) | 79.7 |

(8,088 and 2,164 prompt tokens for DeepSeek, 8,553 and 2,362 for
Qwen3.8; peak is the host's `MemAvailable` drop with the weights
resident.) The policy chooses each default chunk for prefill throughput
within the memory bound; a chunk is also how soon a prefill notices a
cancellation, but that latency does not cap it (owner, 2026-10-02). The
first sizing gave DeepSeek 2,048 rows and Qwen3.8 4,096. Against the
fixed 512 rows before, an 8K-token prompt prefilled 1.48× faster on
DeepSeek and 1.78× on Qwen3.8. After the DeepSeek stage mechanisms
landed, 4,096 rows prefill the 0731 GGUF 12.1% faster than 2,048 at 8K
and 14.9% at 32K, for 1.28 GiB more fixed memory at a 262,144-token
context (2.70 GiB; 8,192 is no
faster and adds 2.9 GiB more): the
[DeepSeek concurrent report](experiments/deepseek-concurrent/README.md)
has the sweep. Per-chunk time grows with the position; the
[long-context report](experiments/long-context/README.md) checks deeper
contexts. `prefill_chunk` sets another chunk.

The prefill's result depends a little on the chunk (the fast plans are
not bit-exact across chunk shapes: DeepSeek's top logit after the 8K
prompt was 21.5–22.9 across the sizes). Its top token agreed in every
run, and greedy tokens agreed except at near-ties. The one seen early,
DeepSeek's third token after the 8K prompt, is a near-tie at every size
and in the oracle: llama.cpp (the pinned image, fusion off, 512-row
micro-batches) prefers token 3287 to 304 by 0.31; llmpalooza's margins run
from 3287 by 0.38 to 304 by 1.16 across 512, 2,048 and 4,096 rows,
speculative or plain. The largest move from the oracle's margin is 1.47,
inside the fast plan's near-tie bound of about 2.5
([dsv4-decode](experiments/dsv4-decode/README.md#the-bound-going-forward)).
DeepSeek's prefill past 4,096 positions did not repeat bit for bit from
run to run at some chunk sizes (on this prompt, 4,096 and 512 rows, not
2,048 in 7 runs): RE-031's tie-breaking in GGML's top-k, which its
indexer used, not the chunking. The fast plan's own indexer
(long-context phase 2) breaks ties by row and repeats; the reference
mode (`--exact on`, a retired harness mode) did not.

**Cancellation.** Whatever ends a chat request (the client gone, the
runtime stopping on SIGTERM or SIGINT, and where configured a stall with
`stall_action = "fail"` or a non-streaming deadline
([below](#progress-and-deadlines))) is noticed while its chat template
renders (an interpreted template asks every few thousand steps or
megabytes), before each prefill chunk and each generation step,
and after the swap that made its model resident (a swap is one program,
about 10 s, and is not interrupted). A stopped prefill is an ordinary end, not a
node failure, and the service goes on serving: the conversation's state
holds exactly the chunks that ran, a prefix of the turn's tokens, so a
retry of the request continues from it (its chunks at the same places an
uninterrupted prefill's would be) and any other request clears it as
usual; a swap spills and restores it like any conversation. The log says
how many of the prompt's tokens the state holds (counts only, D-014). A
cancellation waits at most for the chunk under way.

**Measured** (`spark`, driver
580.178.04, the service with both models on loopback at their default
context and the default chunks then, DeepSeek's 2,048 rows before the
4,096-row default, greedy streamed requests of an ~8K-token prompt; two
runs, the same to 0.03 s, and a review's third of the disconnects):

| Case | Stopped after | From the event to the prefill's stop | Then |
| --- | --- | ---: | --- |
| DeepSeek, the client closes 3.0 s into the prefill | 1 chunk (2,048 of 8,107 tokens) | 1.04–1.57 s | 499 logged; the service serves on |
| Qwen3.8, the client closes 1.0 s in | 1 chunk (4,096 of 8,574) | 0.66 s | likewise |
| Qwen3.8, SIGTERM 1.0 s in | 1 chunk (4,096 of 8,370) | 0.65 s | in-stream 503 at 0.65 s; exit 0 after 3.7 s |
| DeepSeek, SIGTERM 3.0 s in | 1 chunk (2,048 of 7,991) | 1.07–1.08 s | in-stream 503 at 1.08 s; exit 0 after 5.0 s |
| Qwen3.8, SIGTERM during its swap in (first run) | before any chunk | — | the swap ran out: 503 after 6.7 s, exit 0 after 10.2 s |

Each disconnected request, sent again, continued from the state's
chunks (2,048 and 4,096 tokens cached; DeepSeek's partial state spilled
by a swap to Qwen3.8 and restored by the swap back), and its greedy reply
equalled the same request's from an empty state. In the review's run both
partial states went through swaps (each spilled by the swap to the other
model and restored by the swap back) and were continued by a different
request that shares their prefix (the prompt with a question after it):
its reply equalled that request's from an empty state for both models.
Shutdown, teardown
included, stays far inside `llmp.service`'s 90 s stop allowance (the
longest chunk, 4.7 s, plus a swap of about 10 s and the teardown). With
these chunks, the swap table's DeepSeek ↔ Qwen3.8 pair (`swap-table
--pairs deepseek:qwen3.8`, both models configured: 4.23 GiB fixed, the
workspace 1.87) was exact in all six swaps, every one under ~10 s (7.87–8.92
s; peak 109.3 GiB, against 108.0–108.4 with 512-row chunks in
[swap](experiments/fast-swap/swap.md#through-llmp-runtime-d-096), on
`spark-b`).

## The commands

The service and serving commands accept `--debug-plans`, off by default:
`llmp-runtime --debug-plans` enables it for the service; `chat` and
`swap-table` also accept it among their command options. Each successful
plan-cache installation emits a detailed report of selected implementations,
applied fusions, primitive fallbacks and physical storage. A plan rebuilt after
eviction emits its new report. LLM steps also emit a `completed_plan` marker
after successful completion and state publication, including on cache hits.
The marker links to the installed serial; private batch plans instead stream
their paid inventory after the marker, identified by its per-model use sequence.
An installed lookahead plan alone is not evidence of execution. Physical nodes
include their actual descriptor dtype, shape, strides and view links, plus the
planned semantic format where mapped (including packed weight parts). These
are inventories of successfully used plans, not per-kernel execution traces.
The registration log carries aggregate coverage, including primitive fallbacks
and decode-shaped products requiring expansion. Reports contain no prompt,
KV or tensor payloads. Each compiled program retains an owned, typed logical
inventory paid before allocation; its physical report reuses the backend's
existing inventory. JSON is serialized only for debug installation, completed
LLM use or an explicit query, as synchronous begin/fragment/end events with
stack formatting.
Debug-off compilation and execution do not serialize reports. No complete JSON
copy is retained. The report includes numerical qualification evidence and
source/spec identities, and encountered opportunities lacking qualification.
Retained metadata transfers once from construction payment to the plan cache's
host charge.

    llmp-runtime [--config FILE] [--anchor PATH] chat [--max-tokens N]
        [--ignore-stop] [--fresh] [SERVING] --turn MODEL TEXT...
    llmp-runtime [--config FILE] [--anchor PATH] swap-table [--pairs A:B,...]
        [--context-text FILE] [--context-tokens N] [--continue N] [--cycles N]
        [--zero-context on|off] [--handoff on|off] [--short-prompt TEXT]
        [--image-expect SHA256] [SERVING]
    SERVING: [--plain] [--image-prompt TEXT] [--image-noise FILE] [--report FILE]

Both run in the runtime's own process, holding its process lock (so never
beside the service), and open no listener (D-014); the service serves the
chat route (below). `chat` sends each turn to its model in order, swapping
as needed, and prints the reply, the swap's parts, the first token's latency
from the request, the prefill and decode speeds and speculation's
acceptance. `swap-table` is M3's swap table (plan.md) in one process: every
ordered pair of the registered models (or those named), A→B→A, first use
(the incoming model's plans and graphs dropped) and prepared, with 8K and 0
tokens of A's context, each part timed and the endpoints as the table
specifies; A's restored state must hash as it left and its continuation
equal, token and logit, the same state's unswapped continuation; B's first
output must repeat; a prepared return that kept its graphs through the swap
(models keep their plans and graphs unless the reclaim order took them)
must replay graphs captured before it; an image A's regenerated pixels must equal
its control's. Both
write every number to `--report` as JSON. `swap-table --context-tokens`
accepts 32 and up; the requested context must fit the selected model's
usable configured context. The commands' turns, texts and pairs have no
caps of their own (D-102): the command line's limits bound them, `chat
--max-tokens` generates at most what the context has left after each
turn's prompt, and `--context-text` is read whole and tokenized, so the
text and its tokenization's working set are charged to the request memory
the start reserved, as the route's requests are (below). Run by hand, a
command stops on
SIGINT or SIGTERM at once; the kernel frees its memory and spill files.

    llmp-runtime [--config FILE] settings [--json]

`settings` lists every configured model's settings (above), each with its
value, source and what it came from, as a table or one JSON object
(`{"models":[{"name","architecture","settings":{KEY:{"value","source",
"basis"}},"ignored":[...],"calibration":NOTE}]}`, the note whether a
calibration record is in force). It reads the configuration, the installed
artifacts and the calibration records only, as the service reads them:
no process lock, no device memory or context of its own, so it runs in any
build and beside the running service. Run it as the runtime's user. It exits 1 when a model's settings
cannot be resolved (each reason logged), 78 for an invalid configuration.

## The chat route

With models configured, the service (no command) registers them as the
commands do, then listens where `[client]` says (D-097, as the owner
amended it on 2026-09-28) and reports readiness. Without models it
starts, checks and waits as before; a CPU-only build refuses to start with
models configured.

```toml
[client]
bind = ["loopback", "tailscale"]  # the default; a string or a list of 1 to 16
# bind = ["loopback", "192.168.1.5:9000", "[::]"]   # any address, with a port or not
port = 8114                       # the port of "loopback", "tailscale" and a bare address
# Limits (D-102): every default permissive; set one to be stricter.
stall_seconds = 120               # no progress this long is reported as a stall: 1 to 2,592,000
stall_action = "report"           # "report" (log, health, service status) or "fail"
mid_conversation_system_policy = "rewrite"  # "rewrite" (to <system> user turn) or "refuse" (400) when a template drops/rejects mid-conversation system turns
idle_seconds = 60                 # a kept-alive connection idle between requests
request_inactivity_seconds = 60   # a head or body with no byte arriving this long: 408
# max_connections = 1024          # absent: the open-file hard limit less 256
# max_queued = 64                 # absent: no count (the request memory bounds what they hold)
# queue_wait_seconds = 120        # absent: a non-streaming request waits its turn
# deadline_cap_seconds = 14400    # absent: no non-streaming deadline
# write_inactivity_seconds = 30   # absent: a client that stops reading gets backpressure
# hang_seconds = 600              # no progress this long, past the unit's allowance: a hang,
                                  #   recovered; absent: the larger of 600 s and five stall times; at least 60
# request_memory_bytes = 2147483648  # absent: no cap (256 MiB set apart, the rest charged to the budget)
# max_body_bytes = 134217728      # absent: 1/16 of the request memory and the largest context's bytes
# stream_buffer_bytes = 4194304   # absent: 1/64 of the 256 MiB floor, 1 to 64 MiB
# Model switching (D-069; each also a [models.NAME] key for that model's cohorts):
switching_policy = "priority_aware"  # or "run_to_completion", "time_slicing"
model_turn_seconds = 30           # the quantum, of resident work
minimum_run_seconds = 5           # resident work before a switching pause: 0 to the starvation bound
max_switch_pauses = 0             # times the policy sets one request aside at most; 0: no cap
starvation_bound_seconds = 60     # a waiting request goes next after this much unit time
```

Seconds are 1 to 2,592,000 (thirty days, the watchdog's arithmetic bound),
counts 1 to 2^32 − 1, bytes from a least that keeps the route usable (16
MiB of request memory, 1 KiB a body, 4 KiB a stream buffer) to the type's;
a body larger than the request memory is refused. The start log names
every limit in force.

**Where it listens.** `"loopback"` is 127.0.0.1 and, where the node has
it, ::1. `"tailscale"` is the node's tailnet addresses, found at startup
from its interfaces (getifaddrs; the tailscale CLI is not run): an
interface named `tailscale*` or holding an address in Tailscale's
fd7a:115c:a1e0::/48, and its addresses in that range or 100.64.0.0/10.
The same /10 on any other interface is a carrier's shared address space
and is not served as the tailnet. Without Tailscale the route serves
loopback (and any explicit address) and logs so; a restart picks up a
tailnet that came up later. An explicit address may be anything, a
wildcard (`0.0.0.0`, `[::]`, which cover their family's other entries on
the same port) included. No binding needs authentication, as with
Ollama, llama-server, SGLang and LM Studio (D-014's owner note): the
start log names every address and port, the host names accepted, and,
as information, each listener beyond loopback and the tailnet as served
without authentication. An optional API key is M5's.

    POST /v1/chat/completions      one conversation turn, JSON or SSE
    POST /v1/completions           literal prompt, JSON; echo and token likelihoods
    GET  /v1/models                the configured models (the image among them)
    GET  /v1/models/{id}
    GET  /llmp/v1/ignored-fields the unknown fields seen (loopback peers only)
    POST /llmp/v1/memory/release  surrender the working set (loopback peers only; below)
    POST /llmp/v1/continuations/close  release a conversation's continuations (below)
    GET  /healthz                 liveness probe (no credentials; below)
    GET  /readyz                  readiness probe (no credentials; below)

`GET /healthz` and `GET /readyz` (D-145; `HEAD` too; `OPTIONS` gets the shared CORS answer; other methods 405) are
probes for systemd, load balancers and `llmp service update`. They need no
API key even when `[client]` has some, and say nothing about models,
requests or paths. `/healthz` answers 200 `{"status":"ok"}` whenever the
listener's I/O thread runs, even while a request hangs. `/readyz` answers
the same 200 once every installed model's registration has settled, and otherwise 503
`{"status":"not_ready","reason":"…"}`: `stopping` (shutdown, or the backend
failed), `stalled` (the watchdog's unhealthy state, until the work moves
again) or `registering` (uncached artifacts still finishing their
registration after the listeners opened; failed or unsupported ones do not
hold it). Both are answered on the I/O thread without waiting for the
driver. The management listener's `/llmp/v1/health` keeps the detailed,
authenticated view.

`POST /llmp/v1/memory/release` (D-124; for local tooling such as `hostlock`)
takes no body and answers 200 with `{"evicted_model","evicted_models",
"spilled_bytes","reclaimed_bytes","released_backings"}` once the node is
idle (`evicted_model` the model that ran, `evicted_models` every model
that went out, the running one first: co-resident models too, M6 P4): it waits at
most for the running turn or cohort to end (the starvation bound comes first,
see the scheduling section on pending releases), answers 409
(`busy`) if work is then running, queued or parked on a client, and 500
(`release_failed`) on the runtime's own failure. A non-loopback peer gets 403
and a method other than POST gets 405 with `Allow: POST`.

### Continuation release

The release machine of [retention-policy.md](retention-policy.md#retention-release-and-expiry)
(`runtime/retention_release.h`) on the wire (D-148), on every chat-shaped
route; a client that sends none of it is served as before.

- **`llmp-continuation`** (response header): the lineage handle admission
  returned (`Exchange::Admission::continuation`), 48 lowercase hex
  characters, bound to the caller's scope. A stream's head carries it at
  admission, a non-streaming response's with its outcome; absent when the
  request may leave no continuation, and on a stream whose head was sent
  while it still waited in the queue (the keepalive start).
- **`llmp-retain: final | none`** (request header, `ChatRequest::retain`):
  `final` publishes no continuation and releases the tip it continued;
  `none` keeps nothing of its own. Another value or a repeated header is a
  400 `invalid_header`. Without it, `x-claude-code-request-class:
  auxiliary` means `none`.
- **`POST /llmp/v1/continuations/close`** `{"handle":"…"}`: JSON only (415
  otherwise), at most 4 KiB (413), behind `[client] api_keys` like the
  inference routes; the scope is the presented key's. The I/O thread hands
  it to the driver, in the order received with the chat-shaped requests
  (`Backend::Arrived`), which applies it between units (`Server::
  ProcessPendingCloses`: at each cooperative pass, a cohort's wait for its
  readers included, before each cooperative Start, between serial
  requests and before a serial chat turn's `Complete`; never behind queued
  work, never inside a backend call) through
  `Backend::CloseContinuation`, then answers 200 `{"status":"ok"}` whatever
  the handle was (live, closed, expired, forged, malformed or another
  scope's); a body without a string `handle` is 400, a stop or a stalled
  backend 503.
- **`x-claude-code-context-compacted`** (with `x-claude-code-session-id`
  and `x-claude-code-agent-id`, `ChatRequest::context_compacted`,
  `claude_session_id`, `claude_agent_id`): the backend's ledger releases the
  matching continuations in the caller's scope as the request arrives (it
  is tracked then), and withholds the publications of that session's
  requests queued or running before it.

Release drops retention claims only: the state stays resident and becomes
eligible for reclaim (D-007). Since M6 R4 the node backend tracks each
cooperative chat turn in the ledger (since B2c every chat turn, serial
too), its response carries the turn's
handle and a close ends that lineage's entries. Since M6 B2b it tracks a
chat-shaped request (Chat Completions, Messages, Responses, Gemini) from
its arrival (`Backend::Arrived`, `api::Arrival`: when the whole request
has been received, from its headers, before its body is parsed, inline or
off the I/O thread, or rendered), so a close or compaction received after
it covers it while it is parsed or still queued for a
swap, a request slot, its class or the starvation bound: a covered turn
runs as it would (a close never refuses or cancels it) but is issued no
handle and publishes no continuation, and one received after the close is
a new conversation. A close matches a queued turn by its rendered input
when the turn is admitted (against the inputs the close released or found
held, kept with its record until then), as if it had been rendered when
the close arrived. A queued request that leaves, or one served by another
path, takes its record with it (dropped at the driver's next pass); a
literal prompt (FIM, completions) carries no handle and is not tracked.
Since M6 B2c the serial chat path (`NodeBackend::Complete`, `Resume`:
the fallback when an empty cohort's first `Start` defers, e.g. every
branch held by a waiting continuation, and direct callers) admits,
retires, parks and drops its turn's record with the cohort's own code
(`NodeBackend::AdmitRetention`, `RetireRetention` over a `TurnRetention`,
on the default branch), from the record its arrival made
(`Exchange::arrival`, the queued request's `api::Arrival`): it issues the
same handle, publishes its continuation, and closes and compaction apply
to it as to a cohort member's. As a cancelled member's, a serial turn cut
short (its client gone, stalled or past its deadline, the runtime
stopping, a hang's cancellation: its generation unfinished, short of a
stop string, or its output undelivered) publishes nothing and applies no
final release.

### Request control

D-042's request control on the wire (D-149), on every chat-shaped route.
Each header is optional; sent twice, or with another value, it is a 400
`invalid_header` before any work. A client that sends none is served as
before.

- **`llmp-request-class: interactive | background`**: the request's class
  for the [switching policy](#switching-policies), winning over Claude
  Code's `x-claude-code-request-class` hint. It sets the class alone
  (`background` keeps its continuation; `llmp-retain` decides that).
  Realtime connections ignore `llmp-request-class: background`.
- **`[models.NAME] max_request_class`** (`"interactive"`, the default, or
  `"background"`): the default allows all classes.
  `"background"` caps HTTP requests, including priority. Internal Realtime
  turns retain their class.
- **`llmp-max-queue-wait: <seconds>`** (1 to 2,592,000): the client's own
  bound on its wait for its turn, a stream's included. A request still
  waiting when it runs out, never yet started, is refused: before its head
  with a 429 (`Retry-After: 10`, `x-should-retry: true`, naming the
  header), and a stream whose head already went out (it waited past the
  15 s keepalive start) with its protocol's in-stream error
  (`rate_limit_error`) and no success marker. It never cuts work short: a
  request that started, even one yielded or paused since, is not refused
  (D-102). For a non-streaming request the smaller of it and `[client]
  queue_wait_seconds` applies.
- **`llmp-progress: true | false`**: a stream that asks gets progress
  events, SSE comment lines that every streaming protocol's parsers skip
  (Chat Completions, Responses, Messages, Gemini), one at each change of
  its state:

      : llmp-progress {"state":"queued","position":2}
      : llmp-progress {"state":"loading"}
      : llmp-progress {"state":"running"}
      : llmp-progress {"state":"paused"}

  `position` is its place in the node's priority queue (1: next); `loading`,
  taken up while the node makes its own model resident (a swap or a
  page-in; another model's load leaves its state as it was, M6 P4);
  `running` otherwise, prefill and generation alike; `paused`, set aside at
  a completed unit for another model's turn (D-069) until it resumes. A
  request returned to the queue (a yield) reports its place again. They are bounded like keepalives:
  none before the stream's head, none while its output awaits its reader
  (the latest state follows once it reads), and a state is not repeated, so
  their number follows the queue it waited in and the swaps it waited for.
  They name no request content (D-014). Keepalives go on unchanged. A
  non-streaming response has no slot for them and gets none.

Cancellation needs no header: a client that leaves cancels its request,
queued or running (at the next completed unit).

It is a strict subset of client-api-baseline.md's Chat Completions profile,
not M5's front door. A request is stateless, as OpenAI's are: the whole
conversation is rendered by the model's template, and the state's tokens
are reused directly or through a matching turn checkpoint (as `chat`
does). The model named is made resident first (a full
swap when another is), and the turn is one request under one lease
(D-093), greedy or sampled, speculative where the model has a drafter.

The inference responses advertise `llmp-inference-version: 1` (D-100).
The following fields/output describe the chat route; literal completions
have their own contract below.

Streaming uses a route-owned native encoder (`runtime/stream_encoder.h`):
the channel owns HTTP framing and the charged unread buffer; the encoder
owns protocol events, including start, deltas, finish, errors and keepalive.
The current routes retain their OpenAI event bytes. The Messages encoder
provides indexed text/tool blocks and incremental JSON-input deltas, with
at most three carried UTF-8 bytes and no retained argument document; it
sends pings before prompt usage is available and `message_start` on
admission. Intake retains ordered owned text parts; the shared chat content
representation also describes tool use, tool results and images. A checked
projection feeds existing native or interpreted templates, preserving text
concatenation and tool IDs/JSON ownership, and refuses parts it cannot express
(including images and ambiguous result associations). Projection and part
storage are charged before rendering. Chat Completions accepts tools/functions,
required/named/auto/none choices, generated calls and tool results through the
shared format-driven implementation; a bounded real-model and client qualification
passed for one run identity (2026-10-22; broader qualification is open). See [tool calls](tool-calls.md) for constraints, canonical span feeding,
continuation ownership and the explicit Gemma history correction. Images,
Messages request handling and signed reasoning remain future work;
`/v1/messages` is not enabled by this seam.

**Fields.** Honored: `model` (a configured name; unknown is a 404, the
image pipeline a 400 `model_not_supported`), `messages` (system;
developer, read as system; user; assistant, whose `reasoning` or
`reasoning_content` goes back to the template; content as a string or text
parts; assistant calls and tool/function results), `max_tokens` or
`max_completion_tokens` (default: the rest of the context), `temperature`
(default 1, OpenAI's; 0 is greedy), `top_p`, `top_k` (0 or −1: off),
`min_p`, `seed` (default: random), `stop` (matched in the answer, not in
the reasoning), `stream`, `stream_options.include_usage`. Chat supports presence,
frequency and repetition penalties, `logit_bias`, `typical_p`, DRY and
structured output constraints. Requests require `n` 1, `modalities` ["text"],
`audio` null and `store` false. OpenRouter's
`transforms` and `plugins` are refused whatever their value (D-046).
`logprobs` and `top_logprobs` are honored ([below](#chat-logprobs)).
[OpenAI service tiers](client-api-baseline.md#scheduling-and-media-detail)
control scheduling. Responses and Chat report the effective tier.
Known metadata is ignored: `user`, `safety_identifier`,
`prompt_cache_key`, `metadata`, a tool definition's `strict`
(as vLLM: arguments are not schema-validated), a
non-tool message's `name`, a text part's `cache_control`, and an assistant's null
`refusal` and `audio`, and empty `annotations` (echoes of a response). **Any other field is ignored with a
200**, at the top, in a message, a text part or `stream_options`; its
name, never its value, is counted (`x`, `messages[].x`,
`messages[].content[].x`, `stream_options.x`; at most 64 names a request,
cut to 64 bytes) in a table of at most 256 names with each one's count
and first and last time seen, and logged once, when first seen. `GET
/llmp/v1/ignored-fields` returns the table
(`{"object":"list","data":[{"name","count","first_seen","last_seen"}],"unrecorded":N}`,
Unix seconds; `unrecorded` counts names past the 256th) to loopback peers
only (a 404 to others); M5's management listener takes it over.

**Output.** The reasoning a thinking template opens (its prompt ends
inside `<think>`) goes out as `reasoning`, up to the `</think>` token; the
answer, less its leading whitespace, as `content`. `finish_reason` is
`stop` at the template's stop token or a stop string, else `length`.
`usage` counts the whole rendered prompt, the generated tokens (a stop
token included) and, as `prompt_tokens_details.cached_tokens`, the
prompt's tokens the state already held. A non-streaming response is one
JSON body once the outcome is known. Streaming sends the headers and the
role chunk once the request is admitted (its tokens counted against the
context, before the swap), a chunk per step's text, the finish chunk, the
usage chunk if asked for, and `data: [DONE]`; a failure after the headers
is a `data: {"error":...}` event, and the stream ends without `[DONE]`.

**Keepalives** (D-045). A streamed request that has waited 15 s in the
queue is admitted then: its headers and role chunk go out, so the client
sees it accepted. From its headers on, a stream that has sent nothing for
15 s gets a `: keepalive` comment line while queued, swapping or prefilling,
when no earlier response bytes await delivery, well inside the named
clients' 300 s stream-idle bounds (client-api-baseline.md). A stream has no fixed queue wait: it
waits its turn, unless its client set its own (`llmp-max-queue-wait`,
[request control](#request-control)). A stream admitted early can then only fail in the stream:
the model's refusal (the context exceeded) is an in-stream
`invalid_request_error`, and with `stall_action = "fail"` the backend
stalling an in-stream `server_error`, both without `[DONE]`; a stream that
starts within 15 s gets the refusal as a 400 before any header. A
non-streaming request waits silently until its turn: by default as long as
that takes (D-102), with `queue_wait_seconds` set at most that long, then
a 429.

**Intake bounds** (client-api-baseline.md#shared-correctness-and-limits),
checked before any model work (runtime/api.h, runtime/intake_limits.h).
Only real resources bound a request (D-102): what remains names the
resource it protects; counts that only bounded abuse are gone, and each
time limit is an inactivity limit or an owner's option.

Requests' host memory is one pool, the **request memory**
(runtime/intake_limits.h), charged by what each request actually holds or
is about to build, before it builds it: a body as its bytes arrive (not as
declared), its parse's working set (the document's nodes and strings and
the request built from them, up to about thirteen times a body's bytes for
a dense token-ID array), the parsed request for as long as it is queued or
running, a stream's unread output as it grows (released as the socket
takes it), the conversation's rendering and tokenization while they run
(the copy of the messages, the rendering's bound, the interpreter's values
where the template may interpret, the tokenizer's complete normalized working
set and source-derived token output), a literal completion's score rows, a non-streaming response's
text as it grows, and a completed body until the socket has taken it.
Prepared prompt IDs remain charged through their shared ownership by active
work and paused requests. Continuations charge their copied generation and
history, and active request token vectors are charged as completed steps grow
them. Keepalive comments are not queued while response bytes already wait
for a socket, so they cannot grow a paused reader's output indefinitely.

Native prompt and generation sessions, retained branch histories, diagnostic
snapshot histories and Qwen's speculative verify inputs have independent
capacity charges. A dedicated zero-floor host pool charges those capacities
inside the catalog's execution budget, separately from the request pool and
the uncounted margin. Growth funds the replacement while the old allocation
still lives; refusal preserves the completed prefix and dispatches no native
unit. Generation retirement transfers its buffer and charge into the branch.
Geometric capacity growth keeps long generation amortized under pressure;
a refused growth preserves its completed prefix.

Idle host histories are reclaim candidates across all registered models,
including swapped and spilled models. A recency prefix frees just enough
whole catalog extents to cover the requested need. Reclaim measures the
catalog decrease; during native admission it also credits a prospective
extent that deleting idle tokens avoids allocating. Admission always checks
the resulting catalog target again before granting capacity.
Reclaim discards the history with its
retained state; spilling alone preserves and charges the tokens needed to
restore an exact continuation. Active sessions, held continuations, the
branch being admitted and valid diagnostic snapshots are protected. Clear,
forget, discard and expiry release obsolete vector capacity; a diagnostic
snapshot owns its separate history until explicit invalidation. Queued and
worker-owned persistence records hold separately funded token copies through
supersession, invalidation and worker retirement. At startup, kept-record
tokens are funded before decoding against available memory after the startup
reserve (unbounded when availability is unknown, as the memory guard
skips), then charged to the catalog before adoption, where each slot's
history takes over that funded copy; histories that the budget cannot
hold then (availability unknown) are not adopted. The startup allocation
report includes `native_token_history_bytes`; ordinary chat and swap-table
reports also expose it and `native_token_catalog_bytes`. The dedicated pool reports
allocated token bytes, and its catalog occupancy rounds their aggregate to
whole 2 MiB extents.

The request pool's first 256 MiB (the floor) are set apart at the start beside the memory
guard's margin. Past the floor the driver charges what requests hold to
the catalog's budget like any other need, through the reclaim order (it
displaces plans, graphs and idle conversations, D-055; request memory is
never reclaimed itself), and gives it back, a 64 MiB slack aside, once
nothing has wanted more for 10 s (so a burst of requests does not grow and
shrink it, displacing idle conversations, again and again); so the state
room is cut by the floor alone, not up front by a share of memory (on
`spark`, two models: 6.70 against 6.45 GiB before the change, the 0.25 GiB
floor). The driver's own charges (rendering, tokenizing, responses) grow it
at once; the I/O and parse threads' charges wait for the driver to grow
it, which it does between units, between a serial request's steps and
while it waits for a reader (only a single unit, such as a swap or a long
prefill chunk, holds them up): a body that cannot grow waits, unread (its
inactivity clock held), and a parse that cannot is set aside, so the
bodies behind it are parsed meanwhile, and tried again only when the grant
changes, a denial is counted or what it wanted fits. What could never fit
(past the capacity: `request_memory_bytes` when set, otherwise the floor
and the state room) is refused before the work with a 413; what the
driver could not grant now with a 503 and `Retry-After: 10`
(`request_memory_busy`); both name `request_memory_bytes`. A prompt that
cannot fit the model's context (text longer than a prompt that fits could
render to, or more token IDs than the context) is refused before it is
queued (400 `context_length_exceeded`). Queued requests may hold at most
three quarters of the request memory's current grant (past it a 503), not
of what it could grow to, leaving the driver headroom for the request it
takes up; the headroom is not a promise, since growth needs the reclaim
order to free room, and an active conversation's state is never taken
for it. After a request that held 16 MiB or more, the C library's free
heap is returned to the system, a refused one's too. The figures in
brackets are a DGX Spark's serving DeepSeek V4 Flash:

| Bound | Value | Over it | What it protects |
| --- | --- | --- | --- |
| Request memory | a 256 MiB floor set apart, growing within the budget to the floor and the state room (`request_memory_bytes` caps it) | 413 past the capacity, else 503 `request_memory_busy`, `Retry-After: 10` | Host memory: everything a request holds (above), whatever the number of requests, queued ones included |
| Request line and headers | 16 KiB, 64 headers | 413 | A connection's head buffer; clients send a few hundred bytes |
| Target | 2 KiB | 414 | The same buffer; routes and a short query |
| Body | 1/16 of the request memory, at most the largest configured context's bytes (its usable context × the longest token's bytes, each escaped to six, plus 1 MiB) and 2³² − 1 (`[client] max_body_bytes`), by Content-Length | 413 before it is read, naming the key (chunked: 501; none on a POST: 411) | Host memory (a JSON body's working set, as charged, is up to about thirteen times its bytes); a body no configured context could hold is refused unread; the JSON parser's 32-bit offsets |
| JSON | depth 64; values and string bytes at most the body's bytes | 400 | The parser's stack (it recurses); a token-ID prompt is one value a token, so a 1M-token one parses; its tables are reserved exactly (a pre-scan counts the values), never doubled |
| Messages, content parts | at least one message; any number of each | 400 for none | — (their bytes are the body's, their tokens the context's) |
| A message's text, reasoning, a text prompt | any length | — | — (the body's bytes; the rendering's and the context's below) |
| `model` | 1 to 64 bytes | 400 | A configured name's limit (D-096) |
| `max_tokens` | 1 to 2³² − 1 at parse; prompt + it ≤ the model's usable context | 400 `context_length_exceeded` | The model's context (`context`, less Qwen3.8's MTP draft rows when it speculates), the checkpoint's ceiling; `max_completion_tokens` has the same bound |
| Prompt | under the usable context | 400 `context_length_exceeded` | As above; counted by the model's own tokenizer and template, which stop at the context |
| A conversation's text | at most what a prompt that fits the usable context could render to: the context × the longest token's bytes (four times under NFC, which composes text at most threefold), at least 1 MiB [DeepSeek V4: 32 MiB] | 400 `context_length_exceeded`, before it is queued | Host memory and the driver's time: a longer conversation cannot fit |
| A rendering | at most four times its messages' bytes, 4 KiB a message and 1 MiB, within the bound above; an interpreted template's values at most that and 16 MiB | 400 | Host memory, charged before rendering |
| Tokenization | the complete source-defined fragment, including normalization, regex/split work and source postprocessor IDs; the tokenizer supplies checked working-memory and output bounds before allocation (tokenizer.md) | context overflow is `context_length_exceeded`; insufficient request-memory capacity or availability is reported by the request-memory admission path | Host memory: whole-fragment processing preserves merges and source regex semantics, with funded working storage, bounded VM work and cooperative cancellation |
| `temperature`, `top_p`, `top_k`, `min_p` | [0, 2], (0, 1] (`top_p` not rounding to 0 as a float), −1 to 2³¹−1, [0, 1] | 400 | OpenAI's ranges and vLLM's for `top_k` and `min_p`; sampling.h's, which takes floats |
| `seed` | a 64-bit signed integer | 400 | OpenAI's type |
| `stop` | any number of non-empty strings, any length | 400 for an empty one | — (the body's bytes; matched together by one automaton built at parse and shared with the output, a few steps an output byte whatever their number; its tables, a node a distinct prefix, charged to the request memory; the held-back text is at most the longest string) |
| Unknown fields | 64 names a request, 64 bytes a name; 256 names kept | ignored | The diagnostic table's memory, whatever a client sends |
| Head, body | no byte arriving for 60 s (`request_inactivity_seconds`), however long the whole takes | 408, naming the key, then the connection closes | A dead client's buffer and descriptor; a slow one that keeps sending is never cut off |
| Idle connection | 60 s between requests (`idle_seconds`), told to the client (`Keep-Alive: timeout=60`) | closed | An idle connection costs a descriptor and a small buffer (at most 16 KiB each way: a larger one, a body's or a response's, is freed once its request is done); a minute spans a client's pauses between turns |
| Connections | the open-file hard limit less 256 (`max_connections`; 524,032 under systemd's default hard limit of 524,288) | the oldest idle one is closed for the new one; with none idle, 503 | Descriptors: the open-file limit is raised to its hard limit (to `max_connections` + 256 when set) |
| A stream's unread output | 1/64 of the request memory's floor, 1 to 64 MiB [4 MiB] (`stream_buffer_bytes`), charged as it grows; nothing reserved while the stream waits its turn | the request pauses at its next completed step until its client has taken it (backpressure), and also when the request memory cannot take more; nothing is dropped; if it keeps queued requests waiting for 10 s it yields its place (below) | Host memory: a reader that stops cannot grow a buffer; with `write_inactivity_seconds` set, one that takes nothing that long is dropped, its generation ending at the next step. The kernel's socket buffers take several megabytes first, so on loopback a reader that stops is noticed only after that much output |
| Queue | no count, no wait (`max_queued`, `queue_wait_seconds`, a client's `llmp-max-queue-wait`); queued requests hold at most three quarters of the request memory's current grant | with them set, 429, `Retry-After: 10`, `x-should-retry: true` (a stream already started: its in-stream error); past the share, 503 `request_memory_busy` | The driver's headroom in the request memory, and descriptors for the connections |
| A response | a non-streaming one's text and body, and a literal one's score rows, within the request memory | 413/503 for the request memory | Host memory, charged as they are made and until the socket has taken the body |
| A request | no deadline; a stall (120 s without progress, `stall_seconds`, each unit allowed its expected time) is reported (`stall_action`) | with `stall_action = "fail"`, 504 (in-stream error when streaming), then 503 to every request until the backend moves; with `deadline_cap_seconds` set, a non-streaming request's scaled deadline, 504 | — (detection is not a limit; [progress and deadlines](#progress-and-deadlines)) |

**Guards and errors.** No credential (D-014 and its owner note); an
`Authorization` header is ignored. The `Host` must name the node as it
listens, and a second `Host` is a 400: loopback addresses and `localhost`
always; the node's host name; with the tailnet, its addresses, its
MagicDNS name (the name the node's resolver gives a tailnet address,
under ts.net) and that name's first label; an explicit address and the
name its resolver gives it (for an address in Tailscale's ranges, only a
name under ts.net); with a wildcard, every non-link-local address of its
family and their names (at most 16 lookups, within 5 s together at
startup: a resolver that does not answer costs no more, and its names
are not accepted). An `Origin` must name the same, on a listening port,
and a cross-site or same-site `Sec-Fetch-Site` is refused (403): D-064's
browser guards, without M5's CORS. A JSON route needs `Content-Type: application/json`
(415). Errors are OpenAI's `{"error": {message, type, param, code}}`; a
refusal for a limit names its `[client]` key. A client that disconnects
or the runtime stopping (SIGTERM or SIGINT, 503), and where the owner
configured them a non-streaming request's deadline (504) or a stall with
`stall_action = "fail"` (504, [below](#progress-and-deadlines)), ends the
request while its template renders, at its next prefill chunk or
generation step, and after a swap before any model work (a failed stall
answers the client at once, without waiting for that step); the state
keeps what it processed ([cancellation](#prefill-chunks-and-cancellation)),
and the service goes on. By default a stall only reports, and a client
that stops reading a stream only pauses it (backpressure, above). A client that shuts only its sending side after a whole
request (a half-close) has not disconnected: its response is finished and
the connection then closes. The two look alike until something is sent,
which a closed socket answers with a reset, ending the generation as a
disconnect; so the route sends something at once. A stream gets what any
client parses: its start (headers and role chunk, as after `keepalive`
in the queue; a later refusal is then an in-stream error) or a
`: keepalive` comment. A non-streaming response has nothing to send
before its head but an interim 1xx, so on HTTP/1.1 it gets `HTTP/1.1 102
Processing`; on HTTP/1.0 it runs to its end. No 1xx is safe for every
client (checked on `spark-b`, 2026-09-29, a 1xx before a 200 on a live
connection): httpx and the OpenAI Python SDK, aiohttp, Node's `http`,
Go's `net/http` and curl skip 100, 102 and 103; Node's `fetch` (undici)
and the OpenAI Node SDK fail on an unasked 100 and skip 102 and 103;
Python's `http.client` (and so `requests` and `urllib3`) skips only 100
and takes a 102 or 103 as the final response. The 102 only reaches a
client that half-closed and is still reading, which none of those
libraries does, or one that has gone; a client that half-closes should
parse 1xx (RFC 9110, section 15.2). A half-close before the request is
whole is a disconnect. Work that hung and was cancelled ends the
requests that needed it with a 503 `backend_hung` and the model is reset
in place ([hang recovery](#hang-recovery)); any other failure of the
node itself (a job that failed) ends the request with a 500 or 503 and
stops the service with status 1. A request whose conversation state does not fit the
execution budget even alone is not one: it fails with a 400 (or 503 if room is
unknown) `capacity_refused` and the service goes on ([state capacity](#state-capacity-in-a-cohort)).

**Connections.** HTTP/1.1 connections persist: a response carries
`Connection: keep-alive` unless the client asked to close, an HTTP/1.0
client did not ask to keep it, the request was refused before it was
whole, or the runtime is stopping; a stream's body is chunked (on
HTTP/1.0, it ends with the connection). A request sent before the
previous response ended (pipelining) is not read: that response carries
`Connection: close` and the connection closes after it, so the client
retries the request on a new one (RFC 9112's rule for unanswered
requests). A request's head is checked first (its Host, Origin and
`Sec-Fetch-Site`, route, method and media type), before reading more body
data or charging it: one it refuses is not asked to continue, and its
connection closes when a body was still to come. `Expect: 100-continue`
is then answered before the body, on HTTP/1.1 only (an HTTP/1.0 client's
expectation is ignored, RFC 9110).

**Logging.** One line a request: an opaque ID, the model, the status, the
token counts and times; one a swap, with its parts; once per unknown field
name. Never a prompt, completion, stop string or field value (D-014).

**Threads.** An I/O thread runs one epoll loop over the listeners and
every connection, all non-blocking: it reads requests, answers the model
list, the table and every refusal itself, and queues valid chat requests;
it never waits on the model, and no client's pace (a stalled head, a
reader that stops) holds up another's. The node's driver thread (the main
thread) takes the queue first come, first served, sharing compatible Qwen and DeepSeek chat
requests in completed units and running other requests one at a time. It
watches the runtime's signals (a signalfd) between units. It never touches a
socket: it appends each
response's bytes to a buffer, whole events at a time, which the I/O
thread writes out as the client takes them. A connection that closes
(not one only half-closed, above) marks its request gone; the generation
ends at its next step and the request's lease is released as the backend
returns, while the buffer
lives until the driver lets go of it. Parsing a request's JSON (up to the
body limit; tens of MB a second for dense token-ID arrays) is the one
piece of CPU work outside the driver: a body under 64 KiB is parsed on the
I/O thread, a larger one on a parse thread of its own, so a large body
holds up no other connection, keepalive or the watchdog. A stream's
response buffer past `stream_buffer_bytes` pauses its request
(backpressure): on the serial path the driver waits at that completed
step; a cooperative cohort leaves the paused member out of its units and
the others go on. A paused request that keeps queued requests waiting (on
the serial path, or in a cohort that must drain for another model or is
full) for 10 s yields its place: its generation ends at that completed
step, its conversation state stays as a finished turn's (resident, or
spilled when memory needs it, under the reclaim order), and it is parked
with its response's progress (its stream, its held text, its decoder's
partial character) until its client reads: only then does it go to the
back of the queue, so a client that still is not reading never has its
model swapped back in only to yield again. Taken up again, its state is
reused (restored when spilled, prefilled only for what it lost) and its
generation continues from its last token, nothing chosen or sent twice.
One whose client never reads again holds only its parked place, its unread
output and its connection (or is dropped, with
`write_inactivity_seconds`). Rendering
runs on the driver too: an interpreted template asks its request's
cancellation every few thousand steps or megabytes, and a configured
deadline is set before it renders, but other requests wait for it, as for
any unit.

An optional internal `CooperativeBackend` interface lets the same driver own
as many stable request frames for one model as it has request slots
([below](#request-slots)), admitting new work between completed units.
Each request retains its own response, deadline, cancellation
and backpressure (a member whose client is behind is left out of decode units;
when every runnable member is, the backend declares a paused unit and the server
waits for a reader, a new request or the runtime stopping);
switching models pauses the active group at a completed unit after its
resident-work quantum (below). Retirement must prove that no
work still borrows a frame before it can be freed. The production Qwen chat
backend's active requests decode in shared waves at draft depth 2 (a lone
request keeps its draft schedule's depth, chosen from its acceptance profile; past two, drafts run per request). A
request past the model's slots, or one that finds no memory for its
state beside its peers', waits for a retirement and then refills
the group. Literal completions join the same cohort, with their own raw
prompts and score metadata.
The prompt with the fewest tokens left to prefill (after what its
conversation's reuse would actually keep: a stale history that only shares
a few tokens counts for nothing) gets the next prompt unit, the oldest of
equals. So a short prompt is not held behind a long one that arrived
first, and prompts of equal length finish one after another, each
streaming its first token in turn. A prompt passed over while other units
ran goes next once its accumulated wait time reaches the starvation bound
(`[client] starvation_bound_seconds`, default 60 s; D-102), the one with the
longest wait time first, so a long prompt is not starved, unless the shortest is
a started prompt with at most 256 tokens left, which finishes first. Generating
requests wait within the same calibrated starvation bound before a wave of all
generating members runs, avoiding interruption after single short prompt units
(`scheduler/cohort_schedule.h`;
[prompt order](experiments/deepseek-batching/README.md#prompt-order-adopted)).
A prompt unit does not carry the generating requests' rows: running the
arriving prompt's chunks in the decode wave (chunked-prefill piggybacking, the
diagnostic `LLMP_DIAGNOSTIC_MIXED_CAUSAL=1`) cut the decoding streams' longest
stall from the whole prefill to one chunk but won no whole-run throughput cell
(open loop at C2/C4 with arrivals during decode: Qwen3.8-27B 0.991-0.997x,
Gemma 4 26B-A4B 0.895-1.008x) and delayed the arriving requests' first tokens
([XM9](experiments/m35-xm9/README.md)), so the schedule stays
throughput-first (rule 11).
Compatible small-row target/draft products of consecutive requests share
weights while their rows fit sixteen (four requests of a depth-2 verify's
three rows, five at most; more requests form more groups; MXFP8 and routed
outputs bit for bit); independent
attention, recurrence, logits and commits remain branch-owned. Eligible groups
of three- or four-row BF16 target heads use one ordinary MMF product of up to
sixteen columns with paid input concatenations. Compatible multirow HC
BF16 products also share immutable weights through their original cuBLAS path,
with independent preparation and nonlinear mixing. Unsupported shapes keep
their original products.

GGUF Qwen's plain, one-row waves also join compatible dense and routed
`llmp.vecq` products, including the quantized full head. Paid F32 input
packing and Q8 preparation feed the existing one-token reduction path;
joined routed groups fit the 128-pair kernel bound (twelve requests with
ten experts each; wider waves form multiple groups). Multirow products
keep their original launches. Full heads and final state match unjoined
waves byte for byte with eager execution and graph replay
([GGUF qualification](experiments/qwen38-gguf/README.md#one-row-gguf-waves-2026-10-03)).

The production DeepSeek chat backend's active requests (one native slot
each, `engine/model_runner.h`; [request slots](#request-slots)) decode in
waves: plain, one row each. With DSpark, a wave of two or more is either
each request's own draft block then one joined verify of every request's
rows (its natural four up to four requests, sixteen in all; past four,
each its share of sixteen, at least two, so DSpark takes at most eight
slots), or one plain row each with the drafter still fed. The tokens
draft-verify waves accept, against a per-width cost measured for the
model (widths 1 to 8), choose between them by the speed policy
(`execution/adaptive_wave_mode.h`: speculation only where its measured
gain is at least 1.05x). The choice reads no clock once a width's cost is
in force and its probe charge is held (what a probe wave costs beyond that,
measured from each service's first three probe pairs at a width where plain
is preferred, and recorded for the next service, which starts with it), and
a probe runs only at a shape whose draft-verify graphs exist (else it waits
until one occurs, unless the width knows none: graph planning and capture are warm-up), so under the same costs and charges the same requests in
the same waves choose the same forms; in a first service a width's cost
takes effect when it is measured (a maintenance tick), and in every
service its probe spacing until the charge is held depends on timing.
Sampled waves keep their own costs and averages. A lone request follows
its width-1 cost; a request whose verify is one row (its last token)
keeps its ordinary step. The
model's `wave_form` key fixes the form of waves of two or more instead
(`"auto"`, the default, chooses as above). With `"speculative"` every wave
is draft-verify, so each request's reply at four requests equals its reply
alone: the control a cohort is checked against. With `"plain"` every wave
is plain decode, sampling members included, while a lone request still
speculates (to compare the two wave forms). Neither is a tuning knob.

Each request's rows, drafts, accepted tokens and state equal the same steps
alone bit for bit (wave checks at 2 to 8 slots; past four requests a
DSpark verify takes fewer rows than alone, so its steps are not the same
steps). Without a drafter, concurrency itself therefore does not
change a reply. With DSpark it can: a greedy request may take plain steps in
a wave where alone it speculates, and the two forms' arithmetic differs, so
its reply at four requests may differ from its reply alone (both greedy;
a speculative token is the plain argmax or a near-tie within the verify's
noise). Which waves a request joins follows its peers' arrival (equal
prompts prefill in arrival order), so such a reply may also differ between
two runs whose concurrent requests arrive in another order; a sampled
request, always speculating, does not. Two more things can change a reply: a request
preempted for state capacity whose state could not be spilled rebuilds it
by prefill (below; one spilled resumes exactly), and a turn that reuses a
cached prefix continues from whichever free branch it can reuse the most
of (`Llm::ReusablePrefix`: live history continued, or a turn checkpoint;
with none, an empty branch, then the least recently used, so a new
conversation leaves idle ones alone while an empty branch is free), whose
earlier prefill may have been chunked differently
([report](experiments/deepseek-batching/README.md): C4 +29.0% plain, +4.5%
DSpark on the matched 7K protocol).
A wave needs every layer in the fast plan's fused form, which takes HC
mixing weights in F32, F16 or BF16 (through its own mix kernel) or
quantized (through GGML's product, a request at a time), but needs each
layer's expert products to be `llmp.vecq` types with gate and up alike in
type and shape. An artifact whose experts are not is still served, one
request at a time, and the start logs `model NAME: serves one request at a
time (no waves of N requests: layer N: ...)`. A model is never refused
only because its artifact cannot batch.

### Request slots

A model's request slots are how many of its requests run at once, each
with its own conversation branch and native state; they are also how many
idle conversations it keeps for reuse. Their number resolves as D-103's
settings do (D-104): `[models.<name>] max_slots` (1 to 16) overrides it;
otherwise the fallback, each model's measured knee, applies until
calibration on the machine measures its own: **4 for DeepSeek V4 Flash and
4 for Qwen3.8 Flash Next**. The knee is where another slot stops raising
the completed-token rate enough to pay for slowing every request. With
plans warm (a second burst in one service), past four DeepSeek DSpark
(its waves of six to eight chosen plain, above) gains 9.3% at six and
2.6% more at eight with short prompts, nothing with long ones, while each
request decodes 24% and then 12% slower; Qwen3.8 gains nothing at any
width (its depth-2 verifies split into groups that each read the
weights, and a row's routed experts are mostly its own) while each
request decodes 36–48% slower ([request
slots](experiments/request-slots/README.md#warm-plans)). Those historical
DeepSeek gains use the original artifact and unmatched counts. A later
[matched community-artifact control](experiments/deepseek-slot-knee/README.md)
always pays six requests: six slots gain 16.36% / 21.79% short throughput
with 25.74% / 22.88% higher median latency; a long cell gains 6.70% with
9.30% / 10.26% higher mean/median latency. It retains four for the primary
latency-focused profile, while six remains a throughput/tail option. Its
second burst includes automatic width exploration and acceptance state,
not just warmed plans. A larger cap
also plans each wave composition when first met and meets far more of
them, so planning goes on through the service's life and grows steeply
with the cap: across two bursts Qwen3.8 planned 1.8 s at four slots and
68 s at sixteen, holding 0.2 and 2.7 GiB of plans (charged inside the
budget and reclaimable, but taken from conversation-state room). The start logs the
value and its source (`model NAME: 4 request slots (fallback: the knee
measured on a GB10 (D-104))`). Sixteen
is the request-slot representation limit. The common composer separates
complete units when the actual component row or owner bound prevents a join;
it does not lower the configured cohort merely to fit one speculative step.

Below the cap, memory decides. While its model is resident, a request
joins its model's running requests only when the execution budget holds
its prompt's state and what its peers' prompts have yet to take (each
`Llm::StateBytesThrough` its tokens and first step, less what its branch
holds already, which it continues or clears): free in the budget, or
freed through the reclaim order (idle conversations spilled, stale plans
and graphs dropped; all of it or nothing, `Server::RoomFor`), never
spilling the branch the request takes. That reclaim runs in the
cooperative backend's `Start`, between completed units, the one native
work admission does. Otherwise the request waits first in the queue,
logged (`waits for memory for a request slot`), and is looked at again
when a running request retires; it keeps its rendering and tokens (still
charged to the request memory) meanwhile, so it is not rendered again. A lone request always starts, and one
that arrives while its model is being made resident joins as before. In
a matched A/B with Qwen3.8 at 1.45 GiB of state room, admission kept
requests waiting in the queue rather than in the cohort at a 0.6% lower
rate, the median request completing 5.8% sooner.
Under pressure the cohort shrinks as before ([state
capacity](#state-capacity-in-a-cohort)): idle conversations spill first,
and a running request is set aside (spilled) only when no member can go
on. A slot's fixed buffers (its verify snapshot, output staging and
descriptors) are set up at start for the cap: about 16 MiB a slot for
Qwen3.8 and 4 MiB for DeepSeek with DSpark, measured. Its state, which
grows to hundreds of MiB or GiB with its conversation, takes memory only
as it is used and goes back through the reclaim order when idle.
Qwen3.8's wave workspace is sized from its widest wave as measured at
setup, not from four prefill chunks: 6.80 → 1.53 GiB at four slots, so
more slots cost no workspace and its conversation-state room grows by
5.45 GiB.

Cancellation ends only its request at a completed boundary. Before releasing a
frame or admitting its replacement, an explicit native stream fence proves
that copies and jobs have retired. Unknown completion stops shared execution
and retains the borrowed owners. The image pipeline and models without
native generation waves retain their ordinary serial entry points.

### Pending model switches

When a different model reaches the queue's head, the running cohort stops
refilling. A same-model head in effective priority order can still join
when another model waits behind it. When a request for a different model
waits anywhere in the queue and the switching policy (below) ends the
turn, the members pause at their next completed unit, and that request
(the first for another model, wherever it waits) runs as the substitute.
Under the default, every request interactive, that is after
`[client] model_turn_seconds` of resident work (default 30, configurable
from 1 to 2,592,000 seconds). Both follow
the queue as it is, pass by pass: once that request leaves (its client
gone), the cohort refills again and pauses no member for it, unless
members already paused for it: then the rest pause too, and all resume
together. A member whose generation is complete only has its output to
deliver, host-only work that needs no residency: it does not pause for the
switch, it never makes a cohort swap its model back in (with its client
behind, the cohort waits for that client, and the member yields its place
once due, as any paused reader does), and its output is finished even when
it yields (the decoder's held tail and the tool parser's final flush; a
finish the yield paused continues as an output-only continuation, on the
cooperative and serial paths alike). A pending `POST /llmp/v1/memory/release`
changes neither refills nor turns (the starvation bound comes first): it
waits at most until the running turn ends (`model_turn_seconds` of useful
work) or, sooner, until the cohort ends; there it runs if the node is idle
(nothing running, nothing queued that would start) and is otherwise
answered 409 (D-124 as amended 2026-10-26). With equal tiers, no aging and turns ending at the quantum,
with n other models waiting, the primary
model runs every other turn and each other model at least one turn in 2n,
so every waiting model is reached within 2n turns; a turn the policy would
not end, the starvation bound does. Initial swap time is excluded from that turn. The
30-second fallback is a scheduling policy, not a measured throughput knee
or a request deadline. A full set of slots is still checked for a pending
other model. Compatible same-model newcomers wait for a slot. An
incompatible head, including a Realtime turn on the same model, becomes
the substitute when it outranks the running cohort or reaches the
starvation bound. It runs before the paused continuations resume.

Prompt and generation sessions retire through the normal native fences,
including a verify's owed restore. Their original response buffers,
sampling seed, decoder/stop state and usage stay with their continuations.
A continuation holds its exact model-owned branch identity; prefix matching
does not choose a replacement. Its initialized state and spill files cannot
expire or be deleted while the request waits, although its GPU residency
and leases are released for the swap. Partial prompts restore the completed
prefix and prefill only the remaining input. That prefix does not become
new cached-token credit for its own request. Generation resumes from the
already reported anchor without choosing or sending it again. A final
prefill checkpoint chooses that anchor before pausing; runnable generating
peers restore before their resumed decode wave begins.

#### Switching policies

When a turn ends is the running model's switching policy (D-069;
`scheduler/switching_policy.h`, the one rule the M2 admission model uses
too), set by `[client]` keys that a `[models.NAME]` table may override for
its own cohorts (the settings command lists each with its source):

| Key | Default | What it sets |
| --- | --- | --- |
| `switching_policy` | `"priority_aware"` | `"priority_aware"`: a higher-class waiter pauses a lower-class cohort after the minimum run; requests of one class take turns at the quantum; a lower-class waiter can interrupt a higher-class cohort at the starvation bound. `"run_to_completion"`: a cohort runs until its members finish, or the starvation bound. `"time_slicing"`: any waiting request, at the quantum |
| `model_turn_seconds` | 30 | the quantum, of resident work: 1 to 2,592,000 |
| `minimum_run_seconds` | 5 | resident work before a switching pause: 0 to 2,592,000, and at most `starvation_bound_seconds` |
| `max_switch_pauses` | 0 (no cap) | how often the policy sets one request aside for a switch; a cohort pauses as a unit, so one with a member at its cap pauses only at the starvation bound |

At enqueue, the server applies the current model ceiling and fixes the
reported tier, even for a stream that starts with a keepalive. The driver
selects fresh requests and cohort members in priority order, FIFO within
each class. Held continuations precede fresh requests for their model.
After a positive starvation bound elapses in the queue, waiters take
precedence across classes, oldest first, including at substitute selection.
Continuations age from the time they were set aside.
Realtime transcription, chat and speech run above `priority` and `scale`,
which precede interactive requests (the default).
`flex`, auxiliary work and batches are background, as are requests
[marked or capped to background](#request-control). Batches wait for
live cohorts to drain until the starvation bound. A cohort uses its highest member class.
A primary cohort weighs the first request for another model, and
a substitute weighs the original cohort set aside for it, of that cohort's
class. Resident work is the turn's useful work: from its start, or from
its swap's end (residency cost does not count), and a resumed turn must
advance before it yields again. Under every policy, the node-wide
`[client] starvation_bound_seconds` (default 60; D-102, the bound unit
selection uses) ends the turn once the waiter has waited that long on the
turn clock or reached the queue bound across turns. It reorders work without
refusing or cancelling requests. The bound wins under every policy and setting: a
cohort with a member at its pause cap pauses there, and the configuration
refuses a `minimum_run_seconds` (`[client]`'s or a model's) above
`starvation_bound_seconds`. The 30-second quantum, the 5-second minimum run and
priority-aware as the default are policy settings; M6's B-while-A
measurement (slice S3, [switching-policies](experiments/switching-policies/README.md))
found each policy doing what it is for and the defaults standing, with an
over-memory pause costing the paused cohort a 4.6–5.0 s round trip (it pays
only when more than that is left of the running work). Known deadlines and the
catalog's switch-cost estimate (D-069's other inputs) do not yet weigh a
pause here (its deadline guard runs in the admission model only). With every request interactive, the default behaves as M3's
time-slicing did.

Model-turn, cohort refill/drain and continuation ordering live in the
socket-free `scheduler::CohortPolicy`, one `Decide(view) -> action` function
asked at the executor's points in a checked order (a pass, its admissions,
its wait, and at the end whether to run a substitute), with the queue's
classification (`CohortPolicy::Look`); `Server::ServeCooperative` is its
executor, owns request frames and performs the chosen actions after native
retirement. It is node-local: a conductor places models across nodes and
leaves each node's turns to it. Before the schedule, `scheduler::GateCohortUnit`
puts output delivery first and swaps only for device work. Unit selection within a
model lives in `scheduler/cohort_schedule.h`, governed by the throughput-first
calibrated unit-time starvation bound (`[client] starvation_bound_seconds`, default 60 s; D-102).

One substitute cohort runs: compatible requests ready at its first
admission pass may join, then it accepts no later refill. It yields after the
same resident-work quantum even when the public queue is empty and only the
original cohort waits. A resumed turn must complete useful work before another
switch; swap, restore-only and checkpoint-only units cannot cause repeated
switching without request progress. The original cohort resumes first. Yielded substitute
continuations rotate behind other waiting models, with fresh requests for
that substitute model following its continuations so they cannot take held
slots. Thus a third model can run without waiting for an A/B pair to finish.
A substitute never opens another substitute turn; the driver unwinds before
starting another original turn. No response is truncated by its turn interval.

Disconnects, individual substitute errors and shutdown retain the ordinary
completion/retirement rules. A failed swap that cannot fit its protected state
within the spill budget refuses the substitute and leaves the original
continuations intact. Returning an admitted continuation to the queue cannot
impose the initial `queue_wait_seconds` refusal again. D-069 records this policy.

### State capacity in a cohort

Admission to a cohort does not reserve conversation state: each member's
state grows as its prompt and generation run, and every member's state is
leased while the cohort is selected. An idle branch keeps its finished
conversation's state (its reuse cache) resident until the reclaim order
spills it, or a swap does, or its retention ends. A member's growth (or
its spilled state's restore) can therefore be refused when the execution
budget is full. Such a
refusal is typed: the runner reports it (`WorkError::kOverBudget` from the
acquisition, `Llm::StateRefusedFor`) only when it came before any dispatch
and left the state usable as it was, with any fresh zero pages that
completed retained and protected (Qwen3.8's and DeepSeek's runners, each
slot's `state_refused`; a DeepSeek decode step grows its state in its
preparation, through the most rows its verify may take, so a shared wave
never grows, nor refuses, a member). The cooperative backend defers it
(`PromptSession::Advance` and `RunGenerationWave` with `defer_capacity`):
the session stays resumable at its completed prefix, and its unit runs
again later. Every other failure ends its request as before. The policy
(`runtime/cohort_capacity.h`):

- The reclaim order goes first (above): what the refused units asked for
  is freed from plans, graphs and idle conversations outside the cohort,
  spilled, in the order's priority, and the refused member runs again;
  only when all of it was freed (otherwise nothing is taken and it
  waits). A spilled conversation's next turn restores it exactly.
- Then a refused member waits while any peer holds state, a waiting peer or
  one about to retire included. It retries when a peer retires (its state
  is then idle, and reclaimable) or is preempted.
- A member refused while no other branch holds state cannot fit alone and
  fails with the refusal (`400` when its required state exceeds the active
  model's solo state room, otherwise `503`, with error code
  `"capacity_refused"`, naming the chunk or step).
- When no member can go on (every one holding state waits and none is about
  to retire), the youngest waiting member is set aside (preempted): its
  sessions end at their completed boundary, the host keeps its tokens (the
  prompt, and in a generation every generated token but the unprocessed
  anchor), and its state is spilled (`Llm::SpillSetAside`). The others
  retry at once. A preempted member begins again, the oldest first, once
  no other member can run or waits: its first unit restores its state
  from the spill file, exactly as it left, and a resumed generation
  continues from its anchor without choosing or streaming any token again
  (sampling stays keyed by absolute position). Its state is exactly as it
  left, so its reply equals an uninterrupted run's wherever the family's
  replies do not depend on wave composition: DeepSeek's waves keep each
  request bit-identical to running alone, while Qwen3.8's replies under
  concurrency vary with arrival timing, set aside or not. (The review's
  set-aside runs reached it end to end on DeepSeek under memory pressure,
  and every resumed reply equalled its control's.) Only a state that
  cannot be spilled is cleared and rebuilt by prefill (whose rounding may
  then differ; tokens already streamed never change).
- While any member waits or is preempted, no new request joins the cohort;
  it stays first in the queue. Admission reserves nothing, but a request
  whose prompt's state does not fit beside its peers' waits in the queue
  instead of joining ([request slots](#request-slots)); one that grows
  past its estimate waits as above.

So only a request that cannot fit alone fails for capacity; under pressure
the cohort serves fewer requests at a time. A waiting member keeps its
deadline, cancellation and client checks between every unit. A cohort of
one reclaims first, then fails with the refusal.

The serial path (`Complete`: chat or literal requests for models without
a cohort) runs alone, as a cohort of one. Its prefill chunk,
scored row, decode step or spilled state's restore refused this way
(DeepSeek's runner types the same refusal) has the reclaim order free what
it asked for and runs again (`Llm::set_capacity_reclaim`); once nothing is
left, the request fails with the refusal (`400` when its required state
exceeds the active model's solo state room, otherwise `503`, with error code
`"capacity_refused"`, naming the chunk or step), its state usable at its
completed prefix, and the service goes on.
Any other failure still stops the service, as below. The runtime
logs each wait, preemption, reclaim and refusal with slots, token counts
and bytes only.

An LLM's stable `Branch` owns its prompt history, sampling key, session guard,
turn checkpoints and adaptive draft-depth policy. Qwen3.8 and DeepSeek map a branch
to each independent native request slot ([request slots](#request-slots)),
with one shared set of model weights. Other
families retain their default branch. Each resumable generation session forwards
its completed units to its own branch; saving, restoring or clearing a branch
does not change another branch's history or policy. Prefix matching chooses a
reuse opportunity among free branches; it does not identify a conversation.
Every slot both runs a request and retains an idle one's state for
reuse; a model whose artifact cannot batch has one.

`Branch::BeginPrompt` owns a bounded prompt copy without native work. Its
`PromptSession` advances one reuse/restore, prefill chunk or turn-checkpoint unit
at a time, allowing the cooperative backend to schedule peer decode
between completed units. The ordinary `PreparePrompt` drives this same session.
Cancellation preserves the completed token prefix; a failed helper that discarded
host history still requires a native clear before reuse. A branch admits only
one prompt or generation session. Explicit `Finish` releases host ownership;
the runner separately proves native completion.

The prompt-session slice passed all 1,242 locked Spark-native tests, including
six focused prompt controls and 256 GPU tests, plus SDK format/tidy, portability,
REUSE and 1,139 embedded-header checks. Spark B's completed check receipt is
`5a3b8826ce72f00f8338f97e85225f546ff673747eec9b1dedcd7781bc16691c`
under `~/scratch/m3-cooperative-prefill-records/check-r1/`; its unchanged
source map is `f9de799fc86c4aaf1d09be9a85ed2c4fcb3e43068c871bfcd8237122ba34ea20`.
The deferred workstation checks remain part of the final optimization gate.

## Progress and deadlines

A chat request has no fixed deadline (D-097, the owner's note of
2026-09-29): the 600 s it had failed healthy long prefills (DeepSeek's
128K prompt stopped at 108,544 of 128,821 tokens,
[long-context](experiments/long-context/README.md)), and the
response time is ours to own, since the runtime can tell a backend that
is working from one that is not. Since D-102 (2026-10-03) no time limit
stops legitimate work by default: the watchdog detects a backend that
makes no progress and reports it, and a request runs until it is done or
its client leaves. An owner may opt into the earlier behaviour: with
`stall_action = "fail"` a stall fails the request, and with
`deadline_cap_seconds` a non-streaming request, whose client hears nothing
until the end, has a deadline scaled to its work (`runtime/watchdog.h`,
vendor-free and tested on a synthetic clock and with the fake backend).
A genuine hang is recovered: the stuck work cancelled, the model reset in
place, and only when nothing less frees it the process restarted
([hang recovery](#hang-recovery)). Through the route on `spark` (2026-09-29,
DeepSeek plain at context 131,072), the 128,821-token prompt the old
deadline stopped streamed to its end: 836.8 s to the first token,
`[DONE]` at 845.8 s, 55 keepalive comments 15 s apart, no stall.

**Progress.** Each unit of the backend's work that ends is a beat: the
request taken up and admitted, the swap, each prefill chunk, each decode
step (a speculative step's draft and verify together), the response's
end. Before a unit that may be long the backend names it and its size: a
swap with the bytes it pages in (the incoming weights and state, and the
outgoing conversation's state written back), a prefill chunk with its
rows, decoding. A unit may take `stall_seconds` plus three times its
expected time at the model's floors: a chunk's rows at
`prefill_floor_tok_s`, a swap's bytes at 1 GB/s (a Spark pages in at
about 13 GB/s, [swap.md](experiments/fast-swap/swap.md)); a decode step,
which is short, the stall time (`decode_floor_tok_s` scales the
non-streaming deadline, below). So a unit that is long but healthy (a
configured chunk of many thousand rows, a swap from a slow disk) is not
cut short by the stall time; a swap, one program without beats inside,
is allowed for whole. A request paused for its client to read
(backpressure) is not watched: the phase says so, and a pause is never a
stall.

**A stall.** The I/O thread, which never waits on the model, watches the
beats. When a unit passes its allowance it marks the backend unhealthy at
once, whether or not the backend ever returns, and says so (the log, the
service manager's status, `health()`). By default (`stall_action =
"report"`) that is all: the running request, the queue and new requests
go on, and a backend that was only slow finishes them. With
`stall_action = "fail"`:

- the running request ends: a 504 `backend_stalled` before its headers,
  or after them an in-stream `server_error` event with that code and no
  `[DONE]`;
- its generation is cancelled the normal way: marked ended, as when a
  client leaves, so it stops at the backend's next step and its lease is
  released as the backend returns;
- the queued requests get a 503 `backend_unresponsive` (`Retry-After:
  10`, `x-should-retry: true`; in-stream for a stream that started);
- until the backend's next beat, every new chat request gets that 503 at
  once rather than waiting behind a backend that may never return.

**Unhealthy.** Until the backend's next beat (the unit it hung in
returning) the health says so; `GET /v1/models` always answers. The next
beat makes it healthy again, and the log says so. A unit that never
returns does not hang the service: it is a hang, recovered as below.

### Hang recovery

D-102 (the owner, 2026-10-03: "A genuine hang should be recovered …
minimizing data loss but recovery is the main goal"). One hang ladder
(`runtime/hang_ladder.h`, vendor-free and tested on a clock of its own)
tells a hang from slow work and escalates; the chat route's I/O thread,
which never waits on the model, and the node's driver both drive it.

**What is progress.** Any of: a unit's beat (above), the node's progress
count moving (`engine::PagedNode::progress`: every completion a lane
publishes, a fence seen complete, a read or write landed, a VMM
operation; and every wait of the driver's that ends), or the driver's
long CPU work beating its pulse (`base/work_pulse.h`: a template's
rendering at each of its cancellation checks, a tokenization at each
window; a graph's capture and instantiation run on the lane thread
inside a device job, covered by that unit's allowance). **Work under way**
is a unit (not idle, not paused for a client) or a wait of the driver's
on the node between units (housekeeping, a teardown). **A confirmed
hang** is work under way with no progress of any kind for `hang_seconds`
(absent: the larger of 600 s and five stall times; at least 60) that has
also passed its unit's allowance. So healthy slow work is never one,
however long: a swap from a slow disk keeps landing reads, and one long
job (a wide prefill chunk) is allowed its expected time at the floors.

**The rungs**, each logged with why:

1. **Cancel the stuck work.** The driver's wait on the node cancels the
   request it waits for (a program, a request's lease, a step;
   `engine::Patience`): the wait fails, flagged as a hang's. Outside any
   node wait, the driver's CPU work is asked to stop at its next
   cancellation check (its pulse): a rendering or tokenization fails with
   a 503 `backend_hung`. **The cancellation has drained** once the driver
   moved again and no storage operation submitted before it is still in
   flight (`engine::PagedNode::oldest_io`); CPU work's, once the work saw
   the cancellation at a check or its unit ended (its beats alone are not
   enough: it beats before it looks). A wait's cancellation ends
   only the request's interest: a read still queued is cancelled, but one
   the drive (or a hung mount) holds is not (io_uring's cancellation is
   best effort), and the wait returns without it. Until that read
   completes, nothing the work touched is freed or reused. A request's
   direct step (D-106) is the one wait that does not return on its
   cancellation: its request ends, but the driver goes on watching the
   step's fence, since the step's memory stays leased until it is seen.
   A step that completes then drains rung 1 as any wait does; a device
   that truly hangs never lets the driver move, and the grace leads to
   rung 3.
2. **Reset the model in place**, only once the cancellation drained. The
   requests that needed the work fail (a 503 `backend_hung` to retry; a
   cohort's members all), and once they retire the model's stream is
   fenced (proof that nothing it queued still runs; on the direct path a
   step whose end could not be proven is proven ended by that later
   fence, and its own lost fence released) and the fence acknowledged by
   its runner, its private batches or its image executor, each clearing
   every hold the fence proves (engine/unproven_work.h): a step or route
   whose end went unproven (a lost fence, not a faulted launch, which
   still ends in rung 3's restart) no longer refuses its next steps, an
   image's generation starts over, a row table's stalled reads serve
   again once their completions are harvested (never by the fence alone),
   the pinned buffers an unproven copy may still touch, which the node
   quarantined on that stream, are freed, a snapshot store that lost
   its allocation to them allocates afresh and the checkpoint staging
   reservation is made again; every slot the
   failure may have touched has its state discarded (one spilled before
   it is kept), its cohort's fault lifts, its plans and graphs are
   dropped, its calibration samples not yet recorded are dropped (the
   hung unit's time is no measure, D-103), and its weights and the state
   it kept are evicted (their records written, D-105), so its next
   request loads it whole. The service goes on; a swap whose reads hung
   fails only the requests that needed it, as any failed swap does, once
   its cancellation drained.
3. **Restart the process.** When the cancellation does not drain within
   the shorter of `hang_seconds` and 60 s (a read the drive still holds, a
   device that hangs: a fence that never completes cannot be cancelled,
   CPU work that never reaches a cancellation check), when a model hangs
   again before it served a request since rung 2 reset it (resetting it
   again would loop), or when rung 2 cannot reset the model, the ladder's
   last resort runs on the thread that saw it: the conversation
   records already queued get at most 10 s, and the process exits with
   status 1 for `llmp.service` to restart it, 2 s past that whatever still
   blocks. The ladder logs, and runs its last resort, outside its lock. Nothing is torn down (the
   driver may be the thread that hangs); requests under way and queued
   end with their connections. Conversations whose whole state was on
   disk survive the restart ([kept](#conversations-kept-across-a-restart));
   resident ones prefill again.

The serving commands have no ladder: their waits' own patience cancels
after ten minutes without progress and aborts after ten more.

**Measured** (`spark-b`, GB10, 2026-10-03; [hang
recovery](experiments/hang-recovery/README.md)). Through the service
(Qwen3.8 and DeepSeek V4 Flash registered, `hang_seconds = 60`): with the
node's reads held by a test hook (`NodeSettings::hold_reads`;
formerly `LLMP_TEST_HOLD_READS`, retired from production in M3.5 U2) in its
cancellable form (reads still queued), a new conversation's state growth
made no progress; rung 1 cancelled it at 60 s and it drained at once;
rung 2 failed its request (503 after 62.6 s) and reset and evicted
Qwen3.8; once reads flowed the next request reloaded it and continued
the earlier conversation from its kept state (172 of 192 prompt tokens
cached); the process never exited. With the hook in its default form (a
read the drive holds, which its cancellation does not end), under a
systemd user unit: rung 1 cancelled the wait at 60 s and the wait
returned, but the read stayed in flight, so rung 2 never reset the model;
rung 3 exited at 120 s, systemd restarted the service (ready 131.8 s
after the request), and it adopted the kept Qwen3.8 conversation, whose
next turn reused all 265 tokens and replied as the uninterrupted control
did. On the device (`cuda_paged_node_test`): a held page-in, and a
request's lease, cancelled after 0.5 s quiet and drained; a page-in on a
drive that holds its read returned failed while the read stayed in
flight (`oldest_io`), and loaded whole once it completed; a stream gated
on a value that never comes could not be drained, and the patience
reached rung 3 after another 0.3 s quiet (recorded in place of the exit,
then the gate opened and the node went on).

**Health.** The watchdog keeps the backend's health: healthy or not, the
phase (idle, starting, swapping, prefilling, decoding, finishing, waiting
for a client to read), the last progress, the stalls counted and when the
last began. The log has a line at each stall and each recovery, the
service manager's status line (`systemctl status llmp`) says it, and
`api::Server::health()` holds it for M5's management listener.

**Deadlines.** None by default (D-102): a stream runs until it is done or
its client leaves (the half-close rule above unchanged), keepalive
comments holding its client's idle timeout, and a non-streaming request
likewise, its client's own timeout (600 s in OpenAI's SDKs) the only clock.
With `deadline_cap_seconds` set, a non-streaming request's deadline, from
when it starts running, is

    min(deadline_cap_seconds,
        stall_seconds + 3 × (swap bytes / 1 GB/s
                             + prompt tokens / prefill_floor_tok_s
                             + max_tokens / decode_floor_tok_s))

counting the whole prompt (cached tokens too) and the request's
`max_tokens` or, without one, the rest of the context. At the default
floors, DeepSeek resident with a 131,072-token prompt and `max_tokens`
4,096: 120 + 3 × (1,310.7 + 819.2) s = 6,510 s, about 1 hour 49 minutes.
The floors feed only this estimate and the stall allowances.

**The queue.** No count and no wait by default (D-102): each request waits
its turn, a stream started after 15 s and held by keepalives, a
non-streaming one in silence; the request memory bounds what queued
requests hold (each parsed request is charged to it while it waits) and
descriptors their connections. With `max_queued` set, a request past it gets
a 429 with `Retry-After`; with `queue_wait_seconds` set, a non-streaming
request that waits longer gets the same, and so does any request that
waits longer than its client's `llmp-max-queue-wait` ([request
control](#request-control)). With `stall_action = "fail"`, a
stall refuses the queue (above).

**The defaults.** `stall_seconds` 120 (1 to 2,592,000): a decode step takes
well under a second and a default chunk seconds at 8K (the table above),
so two minutes without either is a stuck backend, not a slow one. The
floors, 100 prefill and 5 decode tokens a second, are below every speed
measured here at 8K (DeepSeek's slowest prefill in the table, 220 tok/s
at 256-row chunks; its plain decode at 8K, 19 tok/s, plan.md), but not
at DeepSeek's deepest context, where the stall time and the margin of
three carry it. On the fast plan, measured: 2,048-row chunks' longest is
14.7 s in a 1,048,512-token prefill
([final context](experiments/m3-final-context/README.md)); 4,024-row
chunks (what a 1M context caps 4,096 to) take 5.9–6.6 s in the first
32K positions and 9.4–9.8 s at 233K–253K (`spark`, 2026-10-02, DSpark,
context 1,048,576), about 0.015 s more per 1,000 tokens, which
extrapolates (not measured) to about 21 s at 1M, inside the 240.7 s
allowance (120 + 3 × 40.24). The first, more pessimistic extrapolation,
from before the fast plan: a 2,048-row chunk's device time grows about
0.14 s per 1,000 tokens of context (4.7, 7.9 and 12.3 s
at 8K, 32K and 64K, [long-context](experiments/long-context/README.md);
the same line gives 794 s of device time for the 128K stream, which
took 836.8 s to its first token), so about 40 s (52 tok/s) at 262,144,
inside its 181 s allowance (120 + 3 × 20.48); its decode step about
0.25 s there (4 tok/s), inside a configured deadline's 0.6 s a token; its
whole 258,856-token prefill about 45 minutes, inside such a deadline's 2
hours 11 minutes or more. A
swap's allowance covers a disk that pages in at a third of 1 GB/s or
more; a slower one (a hard disk, a NAS) is reported as stalled unless
`stall_seconds` is larger (with the default report, nothing fails), and
since its reads keep landing it is never a hang.

### Chat logprobs

`logprobs: true` with `top_logprobs` (an integer 0 to 20, OpenAI's range;
default 0; without `logprobs: true` it is a 400, as OpenAI's) returns
`choices[0].logprobs.content`, one entry per generated answer token:
`token` (the token's text, invalid UTF-8 replaced), `logprob`, `bytes` (the
token's raw bytes, so a token that splits a UTF-8 sequence keeps its exact
bytes) and `top_logprobs` (the `top_logprobs` most likely tokens, each with
`token`, `logprob`, `bytes`); `refusal` is null. A streamed reply carries a
content delta's entries in the same chunk as its text: a token that adds no
text yet (the first byte of a split sequence) rides with the delta its
sequence completes in, and a held-back stop-string prefix holds its tokens
with it. The entries are the T6a-3 device record's, the literal route's
scoring (no second scoring path): natural target logits, before temperature
or sampling filters, `logprob` the log-softmax of the sampled token.

What the entries cover, as OpenAI's: the answer's content tokens. Reasoning
tokens (before the template's end-of-reasoning marker) have no entries, nor
do the reasoning markers and the stop token (any other special token the
model generates has its entry, its text adding nothing);
`delta.reasoning` chunks carry `"logprobs":null`. A stop string ends the
list with the token holding its first byte. Whitespace the route drops after
reasoning takes its tokens' entries with it. A request with `tools` is
refused (400, `logprobs_unsupported`, param `logprobs`): a tool constraint
forces tokens no row scored. So is a model whose reasoning is a channel
format (harmony), whose header tokens its parser consumes. The rows' bytes
are bounded by the response's (413 `response_too_large`); a score row that
is not a finite distribution fails the request (500), never an invented
score. Legacy `/v1/completions` keeps its own arrays
([literal completions](#literal-completions-and-likelihoods)).

## Speech

`/v1/audio/speech` (slice P6a-2g; `runtime/engine_speech.cc`,
`NodeBackend::SynthesizeSpeechBatch`) serves a speech composition whose
talker artifact keeps the checkpoint's `config.json` (its control IDs,
`chat::ReadQwen3TtsControls`) and whose typed stages are the frame loop's
code predictor and then the codec (docs/engine-components.md, "Speech
talkers"). Qwen3-TTS 12 Hz 0.6B CustomVoice is the one runnable
checkpoint: its quality gates pass and its speed is at parity (P6a-2h,
the code predictor one device graph a frame: RTF 0.67 to 1.03x
upstream's at C1, C2 and C4; [model-support.md](model-support.md)). Publish it with:

    llmp import /mnt/llm/checkpoints/hf/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@<rev> \
        --store STORE --speech-codec <the same>/speech_tokenizer

and name the printed composition in a `[models]` entry
(`composition = "<id>"`). A request:

- `input` is spoken as upstream's assistant text, in its streaming prompt
  (`non_streaming_mode=False`: the text's first token in the prompt, the
  rest one a frame), the mode the gates measured; upstream's
  `generate_custom_voice` defaults to the non-streaming prompt (all text
  prefilled), which is not built yet (owed: a `non_streaming` mode and its
  gates); `voice` is one of the
  model's speakers (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`,
  `serena`, `sohee`, `uncle_fu`, `vivian`; any other, OpenAI's `alloy`
  included, is a `400` naming them); `language` (an extension) one of the
  config's languages or `auto` (the default); a dialect language and an
  instruction to a 0.6B checkpoint are refused (upstream drops them).
- Sampling follows the checkpoint's `generation_config.json` (top-k 50,
  temperature 0.9, top-p 1, repetition penalty 1.05 over generated code
  0s, at most 8,192 frames less one, within the talker's context); the
  extensions `temperature` (0: greedy), `top_k`, `top_p`,
  `repetition_penalty` and `seed` override it (each side's stated
  parameters kept for the fields a request leaves out, `temperature` 0
  greedy for both; a request without a seed draws a random one).
- A member whose client leaves stops generating at the next frame; one
  refused for its waveform's host memory is a `503`. A talker step refused
  for its state's room (before dispatch) is relieved through the reclaim
  order by as much again as the batch's state held (each member to its
  frame bound at most: reruns grow the room geometrically) and the batch
  runs again from its start (its seeds fixed: the same frames); relief
  short of the refused step answers every
  waiting member `503 capacity_refused`. A room refusal of the code
  predictor's or codec's geometry is not relieved yet (it answers `500`;
  owed). A control token's text inside `input` stays text (no turn opens
  or closes).
- `speed` from 0.25 through 4 uses pitch-preserving overlap-add after
  synthesis when the engine lacks native duration control. `stream: true`
  hands the completed, memory-charged waveform to the I/O thread. It
  frames one chunk at a time as the socket drains, leaving the driver
  available to other requests. `response_format` is `wav` (16-bit PCM at
  the codec's rate, its `config.json` `output_sample_rate`: 24 kHz; a
  codec artifact without one is not served) or `pcm` (the same samples,
  raw little-endian). The optional media module adds MP3, FLAC, Ogg Opus and
  AAC in ADTS or M4A. Streaming PCM, MP3, ADTS and chained Ogg Opus synthesize
  one sentence per batch turn. Blank lines separate paragraphs. Wrapped
  lines stay together, and punctuation or symbols alone do not start a
  separate turn. The dispatcher keeps the same seed and voice settings
  across sentences. The first dispatch ends the queue deadline. Each
  subsequent sentence can join another batch once the I/O thread frames
  the previous sentence's last block, immediately for empty audio. A failure
  after headers closes the connection without a successful chunk terminator.
  Streamed MP3 omits ID3 and Xing headers. AAC and MP3 can have encoder
  padding between sentences. WAV, FLAC and M4A finalize the whole file before
  sending the first block.

Requests to one speech model batch, as decisions do: the dispatcher joins
the queued requests to the request's model, up to the pipeline's batch
capacity (the token stage's slots and the typed graph's owners); each is
prepared alone (its refusal its own), admitted with the batch's work, the
model swapped in once, then their frames generated together (each frame
their talker steps joined in one wave, the predictor's runs over one
owner of the batch's rows) and their waveforms decoded together (every
request's chunks owners of one codec geometry). A member that leaves is
answered `499`; the batch goes on while any member waits.

## Literal completions and likelihoods

`POST /v1/completions` accepts one `prompt`: raw UTF-8 text or a nonempty
array of exact nonnegative int32 token IDs. It applies no chat template,
reasoning split or prefix reuse. Each request starts from its own cleared
branch, under the same bounded queue, browser guards, swap and request
lease as chat. Each model's literal requests share native cohorts with
its chat requests. Scored prompts advance in completed
teacher-forcing chunks of up to the model's prefill rows (`prefill_chunk`,
every row's head kept), interleaved with peer work; a score depends on that
geometry at the arithmetic's noise, so compare scores at one `prefill_chunk`
(RE-063). A chunk's head rows (full-vocabulary F32, on the device, in DMA
and on the host) need room. Before a refused chunk shrinks, idle conversations are
spilled for its measured shortfall when they can cover it
([the reclaim order](#registration-and-the-swap), "A scoring batch's head rows").
Generated rows
join the ordinary plain or speculative decode waves. Idle chat branches'
retained state gives way to it when the state's
capacity refuses it; one that cannot fit alone fails with a 400 (or 503 if room
is unknown) `capacity_refused` ([state capacity](#state-capacity-in-a-cohort)). Admission validates IDs
against the actual model vocabulary, refuses unused padding IDs and checks
prompt plus requested output against the usable context. Supplied EOS/stop
IDs are ordinary teacher-forced inputs.

Besides the shared model/sampling/stop controls, it honors `echo` (false),
`logprobs` and `prompt_logprobs` (null, or integers from 0 to the model's
vocabulary size; was 0–5 before D-102),
`add_special_tokens` (true) and `return_tokens_as_token_ids` (false).
Text adds BOS only when the tokenizer enables it and the prompt does not
already start with it; no EOS is added. Exact IDs are never changed.
An empty text prompt needs an enabled BOS; otherwise it is a 400.
`max_tokens` defaults to 16 and accepts zero, including a prompt filling
the whole usable context when no output is requested. `stream: true`,
multiple prompts in one request,
suffix insertion, embeddings, truncation and restricted token-ID sets are
refused; `n`/`best_of` must be 1, `min_tokens` 0, beam search false, and
`skip_special_tokens` true. `ignore_eos: true` (vLLM's) generates past the
model's stop tokens to `max_tokens` (stop strings still end the reply;
fixed-length speed runs use it). Other known unsupported
controls follow chat's off-value rule; unknown names are counted as before.

For supplied-token scores without generation or echo:

```json
{"model":"your-alias","prompt":[1,42,73],"max_tokens":0,"prompt_logprobs":1}
```

The JSON object is `text_completion`; `choices[0].text` is empty,
`finish_reason` is `stop`, and `usage.completion_tokens` is zero. Its
`prompt_logprobs` has one entry per supplied token: first null, then objects
keyed by decimal token ID. Each value has `logprob`, `rank` and
`decoded_token`. The actual supplied ID is always included, with the
requested highest-scoring alternatives; zero requests only the actual ID.
These are vLLM's [prompt score and zero-token conventions](https://github.com/vllm-project/vllm/blob/v0.12.0/vllm/entrypoints/openai/serving_completion.py).

For the legacy OpenAI echo interface:

```json
{"model":"your-alias","prompt":[1,42,73],"max_tokens":1,"temperature":0,"echo":true,"logprobs":1}
```

`choices[0].logprobs` contains equally sized `tokens`, `token_logprobs`,
`top_logprobs` and `text_offset` arrays. Echo includes supplied-token rows
before the generated suffix, so lm-evaluation-harness's
[`[ctxlen:-1]` parser](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/models/openai_completions.py)
sees the supplied continuation and excludes the one generated row.
The first supplied token has null score/top scores because no preceding
distribution exists. With text and an implicit BOS, that BOS remains the
first null metadata row but is omitted from echoed text. `echo: false`
omits prompt rows from the legacy arrays; `prompt_logprobs` remains usable
independently. An absent `logprobs` returns a null legacy object.

Scores use double-precision log-sum-exp over the natural F32 target logits,
before temperature or sampling filters. Padded negative infinity is excluded
from normalization; NaN, positive infinity, an all-masked row or a masked
actual token produces an error, never an invented finite score. `top_logprobs`
includes the actual token even outside top-k; top-1 refers to the unfiltered
target maximum, with stable lowest-ID ties. No draft probabilities are scored.
A generated EOS/stop token retains its score and usage count while its text
is omitted. A stop string truncates returned text; the tokens that completed
the stop retain their scores, and later accepted verify rows are not emitted.

`text_offset` counts Unicode characters in the decoded stream, not bytes
or token-ID label lengths. Byte tokens inside a UTF-8 character can share
an offset. Trailing partial UTF-8 is replaced at each prompt/output boundary,
matching the returned text; individually decoded byte-token labels can still
be replacement characters. `return_tokens_as_token_ids` labels them
`token_id:N` and keeps identity unambiguous. Scored text must round-trip
through the tokenizer; normalization that changes it is refused, with an
exact-ID prompt as the alternative. Clients handle BPE boundaries and
rolling windows explicitly; no prompt truncation occurs.

The chat route's body limit applies (from the request memory, D-102); a
text prompt's bytes are the body's, an exact-ID prompt is one JSON value a
token, and the model's context bounds both (prompt plus `max_tokens`).
Score rows are therefore at most the context, and with their top scores
the request memory bounds them (D-102; was a fixed 131,072 rows, 5 top
scores and a 64 MiB envelope): one response may be up to the whole pool
(`[client] request_memory_bytes`), each row charged conservatively (2 ×
(256 + 128 a top score) bytes, and six bytes a text byte). Admission
figures the rows' charge before any work and refuses a request past the
pool (400 `score_limit_exceeded`, naming the key), then charges it to the
pool while the request runs (413/503 when it does not fit); a response
that grows beyond its allowance ends with an error. A completed body is
charged by its allocation until its socket buffer drains or is dropped;
one that does not fit beside what others hold gets a 503
`request_memory_busy`, so slow readers cannot retain an unbounded
collection of large score replies. A text prompt's tokenization is
charged too. Many top scores
are selected by a partial sort (O(V log k) a row), so asking for the whole
vocabulary costs a sort of the row, not V². One completed
target row is reduced and discarded at a time, retaining only bounded token
metadata. The initial scorer has decode-like throughput, uses the decode
floor for its watchdog allowance (and a configured deadline) and does not exercise 2,048-row HCA or other
large prefill tiles. Ordinary unscored generation keeps tiled prefill.
Cancellation stops between target steps and retires owed commits/rollback
before the request lease is released. Full recurrent and drafter-injection
state remains intact for generation after a scored prompt. A paused
literal request retains its score rows, decoder offsets and funded
response state across the other model's turn, then resumes its own branch
without repeating rows or generated tokens. Unsupported carried requests
fail explicitly rather than restarting from the prompt. Faster tiled or
jointly batched prompt scoring and streamed literal output are future work.

Validated on Spark on 2026-09-30 against completed native target rows for
short DeepSeek and Qwen prompts, with speculation on and off.

## Metrics

Prometheus `/metrics` for sparkDash and other scrapers (D-044; plan.md M6
"vLLM-compatible Prometheus `/metrics` for sparkDash"). The data side is
`runtime/metrics.h`: the driver owns a `metrics::Metrics`, registers each
configured LLM alias once, adds to its live values where each count arises
and publishes an immutable `Snapshot` at each completed unit; the I/O thread
takes the latest snapshot (a pointer copy under a mutex only the handoff
uses, no wait on the driver, no catalog or scheduler lock, D-007) and
`metrics::Render`s it as Prometheus text format 0.0.4.

    GET /metrics    Content-Type: text/plain; version=0.0.4; charset=utf-8

`GET /metrics` is on the chat listener (the port sparkDash probes), behind
`[client] api_keys` when any is set (unlike `/healthz` and `/readyz`); any
other method is a 405. The driver publishes after every completed unit (a
cooperative unit's return; on the serial path each unit that commits tokens
and each `Next`, and a request's admission), before it waits for a paused
client to read, after each request it serves and while idle (every
`kMaintenanceMs`), so a scrape reads at most one unit behind. A publication
first has the backend write its values (`Backend::SampleMetrics`, which
registers the aliases it serves), then tallies the requests, then copies the
live values (about 0.2 µs a registered alias on GB10, measured).

- **Where each count arises.** The chat route (`api::Server`, at
  publication) counts `vllm:num_requests_running` (its running requests) and
  `vllm:num_requests_waiting` (queued, parked for its client, or set aside
  for another model's turn) by model, observes
  `vllm:time_to_first_token_seconds` (arrival to the first unit that commits
  a token, streamed or not) and `vllm:inter_token_latency_seconds` (between
  units that commit its tokens; a yielded request's carry on) as the backend
  reports them (`Exchange::Generated`, from `GenerateOptions::on_unit`: once
  a unit, a stop token included, before any text, so an immediate stop, a
  tool call's or a stop string's held-back tokens and a scored verify's
  tokens time as vLLM's engine times them), and counts
  `llmp_request_yields_total` (a request yielding its place to a reader's
  pause or to a model switch). Everything else the node backend
  (`NodeBackend::SampleMetrics`) copies at publication, walking the served
  LLMs beside their registered series (registered once, in order): from each
  LLM's `Llm::Counts`, `vllm:prefix_cache_queries_total` and `_hits_total`
  (a turn's prompt tokens and its reuse, counted once when the reuse is known
  (`Llm::CountTurnReuse`); a continuation's are its first part's, and a
  prompt preempted mid-prefill keeps its first reuse, `ChatWork::turn_reuse`,
  since its restart reuses the rows it ran itself), `vllm:prompt_tokens_total`
  (the hits plus every prompt row a completed chunk ran, `prompt_rows`: a long
  prefill shows a live rate), `vllm:generation_tokens_total` (every token a
  generation committed, `generated_tokens`: its first, a step's, a verify's
  kept, a stop token too) and the three `vllm:spec_decode_*` counters
  (`drafts`, the speculative units that proposed any, as vLLM counts a
  draft; `drafted`, `accepted`); `Llm::SpillStats`; residency; the resident
  model's `vllm:kv_cache_usage_perc` (its cohort's members' and a running
  serial request's state positions over slots × usable context; 0 while it
  runs none); the backend's completed swaps (`llmp_swaps_total`,
  `llmp_swap_seconds`, `llmp_swap_read_bytes_total` from `SwapParts`);
  page-in events, the budget and its charged parts. Rows a dropped
  conversation's state runs again count again: they were computed again.

- **Labels are bounded.** `model_name` is a registered alias only (a hook
  given any other name finds nothing); every registered alias's series are
  written whether or not its model is resident, so counters never vanish
  across a swap. Counts, aliases, the build version and fixed memory-part
  names only: no request or output text can reach the output (D-014).
- **vLLM's names, where the meaning matches.** Names, types, HELP text and
  the TTFT and inter-token-latency buckets follow vLLM's
  `vllm/v1/metrics/loggers.py`, `buckets.py` and
  `vllm/v1/spec_decode/metrics.py` at commit `7ba3df63cbe2` (main,
  2026-09-28; no release tag in the checkout): `vllm:num_requests_running`,
  `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` (no sample for a
  model without live state), `vllm:prompt_tokens_total`,
  `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`,
  `vllm:generation_tokens_total`, `vllm:time_to_first_token_seconds`,
  `vllm:inter_token_latency_seconds` and the three
  `vllm:spec_decode_num_*_total` counters. vLLM also labels `engine` (its
  engine-core index), which llmpalooza does not have. `num_preemptions`,
  `cache_config_info` and `iteration_tokens_total` are not published: their
  meanings differ.
- **llmpalooza's own** (`llmp_`): `llmp_build_info{version}`,
  `llmp_model_resident`, `llmp_request_yields_total`, `llmp_swaps_total`,
  `llmp_swap_seconds` (own buckets, 0.1 s to 640 s),
  `llmp_swap_read_bytes_total`, per model `llmp_spills_total`,
  `llmp_spilled_bytes_total`, `llmp_spill_seconds_total`,
  `llmp_restores_total`, `llmp_restored_bytes_total`,
  `llmp_restore_seconds_total`, `llmp_page_in_events_total`,
  `llmp_spill_write_bytes_total` (bytes written to the spill directory's
  state, each write once when it retired whole: the entry spill store's
  and the conversations' write-backs, D-055 as amended 2026-12-17),
  `llmp_memory_budget_bytes` and `llmp_memory_charged_bytes{part}` (`fixed`,
  `workspace`, `plan_floor`, `request`, `token`), and per model
  `llmp_request_part_seconds{part}` ([request breakdown](#request-breakdown):
  each completed request's `queue`, `paging`, `first_token` and `paused`
  seconds, on the TTFT buckets).

- **sparkDash observation (`df6a223`, 2026-12-19, `spark-b`, `qwen2.5-0.5b-instruct-fp16.gguf`):**
  Probed from the workstation via `LlmProbe` (`server/collectors/LlmProbe.js`) against a live `llmp-runtime` over an SSH loopback tunnel (plain HTTP; tailnet uses TLS by default, and `LlmProbe` auto-falls back to SSH loopback tunneling on direct failure). Two findings:
  1. Unmodified `LlmProbe` at `df6a223` calls `_probeIsOllama()` (`/api/tags`), which `llmp-runtime` answers with `{"models":[...]}` for Ollama client compatibility, so `sparkDash` classifies `llmp-runtime` as `backend: "ollama"` and never scrapes `/metrics` (recorded in [docs/upstream/other.md](upstream/other.md)).
  2. When `_probeIsOllama()` does not claim it (taking the vLLM `/metrics` path), every card field parses and updates live from `/metrics`: `backend: "vllm"`, `modelId: "qwen05"`, `prefillTps: 1348.32`, `generationTps: 209–218`, `requestsRunning: 1`, `requestsWaiting: 0`, `kvCacheUsage: 0.039 -> 0.048`, `ttftP95Seconds: 0.988`, `itlP95Seconds: 0.01`, `totalPromptTokens: 1244`, `totalOutputTokens: 400`.

## Request breakdown

Where each chat or literal request's time went (M6 S2;
`runtime/request_breakdown.h`), for B-while-A under each switching policy
(slice S3) and D-055's acceptance runs: its wall time, from arrival to its
response's end, in parts each measured on its own from timestamps the driver
takes at unit boundaries (no device synchronization, no lock: D-007), plus
the remainder they leave, reported as its own part, so the parts always add
up to the wall time.

| Part | What it is | Where it is measured |
| --- | --- | --- |
| `queue` | arrival to first taken up | the route: a cooperative `Start` that took it (not one that deferred it), or the serial path's |
| `paging` (`restore` within it) | paging it waited for while admitted: each swap unit for its model (the unit's wall time; `SwapParts`' restore phase and its bytes read and spilled), and its own conversation state spilled or restored inside any unit (`Llm::Branch::paged`, from `Llm::Spill` and `Llm::RestoreSpilled`) | the node backend after each unit (`NodeBackend::AccountUnit`, `Exchange::Paged`); the serial path's swap around its `ActivateFor` |
| `first_token` | the device units it took part in (prefill chunks, waves, decode or verify steps), less its own paging in them, through the unit that committed its first token | `Exchange::Computed` after each such unit |
| `compute` | those units after the first token's | as above |
| `paused` | set aside: from a yield (for its client, or for another model's turn) to being taken up again, and from a preemption within its cohort (its state spilled or cleared for its peers) to its restart | the route (`RequestBreakdown::SetAside`, `TakenUp`); `Exchange::Preempted` |
| `other` | the wall time less every part above: other members' and other lanes' units, output-only units, host work between units, rendering and admission; the serial path's units, which report no compute | derived |

With it come its pauses and swaps (counts), bytes read (weights and state)
and bytes written (state spilled), and its time to first token. A unit's
time counts for every member it served: a member's parts are its own
timeline, never shared out. Its idle state sent out while it is not admitted
is another request's: a swap's write-back is in that swap's paging (its
members'), and a reclaim inside another request's unit is in that unit's
time, its bytes in the node's spill counters only.

- **Log:** a request a swap, paging or a pause touched ends its log line with
  its breakdown: `; queue 0.012 s, paging 1.840 s (1 swaps, restore 0.000 s,
  read 941.3 MiB, wrote 0.0 MiB), first-token compute 0.031 s, compute
  0.410 s, paused 0 times 0.000 s, other 0.006 s` (the remainder signed: a
  negative one would be a part counted twice).
- **Trace capture:** every request's `breakdown` span on the `requests`
  row (`queue_us`, `paging_us`, `first_token_us`, `compute_us`, `paused_us`,
  `other_us`, `pauses`, `swaps`) and `paged` span (`restore_us`,
  `read_bytes`, `written_bytes`, `ttft_us`), both from arrival to its end.
- **Metrics:** `llmp_request_part_seconds{model_name,part}` observes each
  completed (200) request's `queue`, `paging`, `first_token` and `paused`
  seconds (above); the node's swap and spill counters carry the bytes.
- The client's response body is unchanged (its `llmp` object's `execution`
  says only whether it ran concurrently or time-sliced). Counts, bytes and
  times only (D-014).

## Trace capture

A trace capture records the node's timeline for a window the owner chooses
and writes it as a Chrome JSON trace that [Perfetto](https://ui.perfetto.dev)
and `chrome://tracing` open (D-147). It is off by default; off, each hook in
the driver, the scheduler and the chat route costs one relaxed atomic load and
a branch. The management API (D-064) controls it:

    GET    /llmp/v1/trace               recording or not, events held, drops, the bound;
                                        the captures written (name, bytes, mtime)
    POST   /llmp/v1/trace/start         {} or {"max_bytes": N}; 409 while one records
    POST   /llmp/v1/trace/stop          writes the capture; its file, path, bytes, counts
    GET    /llmp/v1/trace/files/{name}  a written capture's bytes
    DELETE /llmp/v1/trace/files/{name}  removes a written capture (404 if absent)

```sh
curl -s -X POST -H 'Content-Type: application/json' -d '{}' localhost:8115/llmp/v1/trace/start
# ... the work to look at ...
curl -s -X POST -H 'Content-Type: application/json' -d '{}' localhost:8115/llmp/v1/trace/stop
curl -s localhost:8115/llmp/v1/trace/files/trace-20261215T120000.123Z.json > trace.json
curl -s -X DELETE -H 'Content-Type: application/json' \
  localhost:8115/llmp/v1/trace/files/trace-20261215T120000.123Z.json
```

- **Bound (D-102):** `max_bytes` bounds the capture's event memory (one event
  is a fixed-size record of a few hundred bytes); by default 1/64 of the host
  memory available when it starts, never more than 1/4 of it (its file, up
  to about twice as large, is read whole by a fetch, which copies it once
  more). A full capture drops its oldest events and counts them (`dropped`);
  it never blocks the driver or grows. A capture holds only spans that began
  after it started (one begun earlier, in another capture or while off, is
  not recorded). There is no time limit: it records until stopped.
- **Files:** `<storage.state>/traces/trace-<UTC time>.json` (`-2` on when
  that name is taken, never overwriting a capture), 0600 beneath a 0700
  directory (D-073). The stop streams the JSON in 1 MiB pieces into
  `<name>.tmp`, syncs it and renames it, so the document is never whole in
  memory and no partial capture is left; a filesystem that fills meanwhile
  is a 507, the capture discarded. Nothing removes them but the owner:
  `DELETE /llmp/v1/trace/files/{name}` (or the file itself); there is no
  retention or count cap (D-102), so captures left behind take the state
  filesystem's room. The status lists them oldest first (by mtime). A fetch
  reads at most half the memory available (507 past it; 503 when it is
  unknown); a fetch or delete never creates the directory (404).
- **Rows and events:** `units: <alias>`, a row per model: each driver unit
  (`prefill`, `prefill reuse`, `prefill checkpoint`, `prefill scores`,
  `prefill wave`, `decode`, `verify`, `swap`, `output`, `media wait`) with its
  members and rows; a unit's span is the host's time in its `Advance` call
  (what it queued, not the GPU's completion) and is recorded even when the
  cohort check refuses the unit. `swaps`: each switch (`model` the incoming alias, `detail`
  the outgoing one) with its `evict`, `restore`, `page-in` and `setup` parts
  nested in it (SwapParts) and its bytes read, evicted and spilled.
  `page-ins`: every extent's page-in, from leaving the pager's queue to
  resident; `page-outs`: every write-back (state written to its spill place),
  from its write starting to settled; each with its bytes. They show transfers
  in flight (landed reads at most the landing zone's window), not queued ones;
  an eviction that only drops backing is not drawn, its swap or reclaim counts
  its bytes. A swap's state goes out as write-backs and comes back as page-ins
  under its `restore` part. `reclaim`: each reclaim decision, its purpose,
  bytes needed and freed, and freed bytes by kind (graphs, plans, idle
  weights, idle state, token history). `state spill/restore`: a
  conversation's state spilled on its own (idle, or set aside for another
  conversation) or restored, with its bytes. `requests`: each chat request
  from its arrival, `queued` then `served`, with its status and token counts,
  and its [breakdown](#request-breakdown) (`breakdown` and `paged`).
  `plans`: each step plan lowered (built, not found in the cache), on a
  request's path or a prewarm's, with its phase, stage, segments and rows
  (M6 P5: what a swap's setup or a first unit spends planning), and each
  idle-time call of a deferred prewarm (`prewarm`, its model, whether it
  stopped for work: M6 P5b's stop latency, the span's end past a request's
  arrival).
  Where a track's events overlap (page-ins in flight, concurrent requests)
  they take extra rows, `(2)` on.
- **Privacy (D-014):** names, aliases, the code's reasons and integers only;
  never prompt or output text, never token IDs.

## Node diagnostics

The management API (D-064, D-150) answers what the node holds, what admitting
a model or a request would take, and why each reclaim chose its victims, and
takes two controls. Each query goes to the serving driver, which answers it
between units (or at once when idle) from its own state, never while it holds
the catalog lock across a wait (D-007):

    GET  /llmp/v1/node/status     budget, occupancy by class and bucket, charges,
                                  retention, spill store, write budget, reclaim
                                  counters, and each model's residency
    POST /llmp/v1/node/what-if    {"model": NAME}: what its activation would do;
                                  {"model": NAME, "tokens": N}: what a new
                                  conversation's N-token prompt on it would take
    GET  /llmp/v1/node/evictions  the last reclaims, each with its explanation
    POST /llmp/v1/node/priority   {"model": NAME, "max_request_class":
                                  "background" | "interactive" | null}
    POST /llmp/v1/node/memory     {"retained_state_gib": N | null}

```sh
curl -s localhost:8115/llmp/v1/node/status
curl -s -X POST -H 'Content-Type: application/json' -d '{"model":"qwen"}' \
  localhost:8115/llmp/v1/node/what-if
curl -s localhost:8115/llmp/v1/node/evictions
```

- **The what-if is the decision, not an estimate.** It runs the activation's
  own sizing (`SizeSwapRoom`, the swap's outgoing set, `PlannedDrops`, the
  spill and write-budget preflights) and the reclaim order's own gather and
  selection (`SelectReclaim` over the same candidates, protections and
  measured restore rates), and takes nothing. `path` is `resident`,
  `co_resident`, `swap` or `first_load`; `admitted` false carries the
  refusal the activation would answer (`refused`). Bytes to come in are
  split by how they come: `read_bytes` (weights from the artifact),
  `restore_bytes` (state from spill) and `create_bytes` (workspace and
  runtime objects created afresh); `out` lists the models sent out (the
  running one first) with `out_bytes`, the state `written_back_bytes` and the
  conversations `dropped_conversations` instead (the spill write budget's
  value gate). `room` is the reclaim order's selection for the rest:
  `needed_bytes`, kept empty backing released first (`empty_backing_bytes`),
  `covered`, and `selection` (below). It models the first round only (a
  swap's reclaim may run up to four while each makes progress), a shared
  mode's raise toward its configured budget before a swap is not modelled,
  and a request's what-if assumes a new conversation in a free slot of a
  model already running (409 otherwise: ask about the model first).
- **Explanations** (`selection`, and each record of `evictions`): the bytes
  needed and selected, `sufficient`, rounds and candidates, the order's
  inflation `L` and the bound below which the cheaper kinds were taken, the
  measured restore cost per GiB by kind, the victims in selection order
  merged by kind and model (count, bytes, lowest priority, highest reuse
  chance, summed restore seconds, stale, running), and the cheapest
  candidates passed over (`kept`). Bounded: 12 victim rows (the rest counted
  in `victims_past_rows`), 4 kept rows, the occasion's text at 96 bytes, and
  the log at 64 records (the oldest dropped and counted). A reclaim that
  selected nothing records nothing.
- **Controls** last until the process ends (the configuration is unchanged;
  `null` restores it, and each answer shows both): `priority` is the model's
  `max_request_class` (D-149), the class ceiling its requests run at;
  `memory` is `[memory] retained_state_gib` (`M_state`), applied at once
  with a retention sweep. Weight pins and per-model quotas are not offered
  (features.md defers them).
- **Bounds and failures:** a query waits for the driver's next unit
  boundary however long the unit runs (no time cap, D-102), on a management
  worker of its own, so the listener's other routes stay answered meanwhile.
  At most 16 wait (a 503 past that); the driver's side alone refuses the
  rest with a 503: while a stalled backend fails its requests (`[client]
  stall_action = "fail"`, the queries waiting refused with them, as the
  requests queued) and once the runtime stops. A control the driver has
  taken up is always answered as it ran, so none takes effect after its
  client was told it failed. Bodies are
  JSON objects with only the listed fields (400 otherwise); an unknown model
  is a 404. A what-if changes nothing: where admission's reclaim would run
  the retention sweep first, the entries it would end appear as the order's
  first (stale) candidates instead.
- **Privacy (D-014):** model aliases, byte counts, rates and the code's own
  reason texts only; never prompt or output text, token IDs or state
  contents.

## Warm jobs

An explicit warm job (D-041; M6 W2, D-150 as amended) brings a model's
weights into the node's free room ahead of its use, so its next activation
reads less. It is a request, never a guess: the node does not warm on its
own (W1 measured an implicit warm-back in a tool gap and it does not pay,
[experiment](experiments/m6-w1-warm/README.md)). The routes are node routes
of the management API (D-064's guards; queries the driver answers, as
above):

    POST /llmp/v1/node/warm              {"model": NAME}: submit (idempotent)
    GET  /llmp/v1/node/warm              every job
    GET  /llmp/v1/node/warm/{id}         one job
    POST /llmp/v1/node/warm/{id}/cancel  stop a queued or running job
    POST /llmp/v1/node/warm/{id}/retry   start an ended job again

```sh
curl -s -X POST -H 'Content-Type: application/json' -d '{"model":"qwen"}' \
  localhost:8115/llmp/v1/node/warm
curl -s localhost:8115/llmp/v1/node/warm/warm-1
```

- **Capacity-constrained (D-007).** A step reads the model's absent weight
  extents, in their order, through the ordinary page-in path
  (`PagedNode::Load`, the model's weight files open for the step alone), and
  only into the budget's free room as it stands (none while memory pressure
  from outside holds the node trimming): it never evicts, reclaims or spills
  anything for room, and the pager's own budget check refuses a load past
  it. What it read is unheld cache like any other; while the model
  is not active its weights are the reclaim order's inactive weights, the
  cheapest kind, so serving takes them back first when it needs the room.
  Warming is not use: the model's weight-use stamp (the order's LRU) is left
  as it was. When the next absent extent does not fit, the job stops,
  `failed` with `no free room: ...` (what it read stays); when it would fit
  once releases already in flight land, or is itself loading already
  (another reader's page-in) or still evicting, it waits for them, stepping
  again 50 ms on (the driver's idle poll waits no longer than that, not its
  250 ms maintenance tick). A step that waited counts in no field. A step
  that leaves the node unhealthy (its read hung past the drain, a fatal
  device error) ends the runtime as a request's would. Conversation
  state is not warmed (a retained conversation's state comes back with its
  model's activation as before).
- **Never an implicit download.** The model is a configured alias whose
  registration succeeded: an unknown alias is a 404, one still registering
  a 503 (retry), one whose artifact is absent or failed is refused as a
  request for it is; a model with no paged weights is a 400.
- **It yields to serving.** The driver steps a job only while idle (nothing
  queued or running), one bounded step at a time (128 MiB, or one larger
  extent), and takes any request, node query, close or release before the
  next step,
  so a request for any model waits at most for the step under way; the job
  counts the requests it yielded to (`yields`) and goes on once the driver
  is idle again. A request for the model being warmed activates it as
  usual (reading only what is still absent), and the job then finds its
  weights resident and ends `done`.
- **One job per model, one at a time.** Jobs run in submission order. A
  re-request for a model whose job is queued or running returns that job as
  it is; once it has ended (done, failed or cancelled) a re-request or a
  retry starts it again under the same id (`attempts` counts them). A
  cancellation is immediate (no step is under way while the driver answers
  it) and evicts nothing: release is not eviction. Jobs are held in memory
  and end with the process.
- **A job's fields:** `id` (`warm-N`), `model`, `status` (`queued`,
  `running`, `done`, `failed`, `cancelled`), `reason` (why it stopped, null
  while it runs), `attempts`, the model's `weight_bytes` and
  `weight_extents`, of them `resident_bytes` and `resident_extents`,
  `needed_bytes` (absent), the budget's `free_bytes` (each as of the last
  step or the submission's sizing), and this attempt's `warmed_bytes`,
  `steps` (those that read), `step_seconds` and `yields`. Aliases and numbers only (D-014).

### Warm jobs measured

GB10 (`spark`, 2026-12-19, functional jobs `m6-w2-gpu`, `m6-w2-gpu-2` beside
other shared work; `metrics_serving_gpu_test`'s `WarmServingGpu`, Qwen2.5
0.5B FP16 as A against its EXL3 4.0 bpw as B, the time-slicing control so
every activation is a swap; measured numbers, not gates):

- **The next turn.** A's weights sent out (B's swap, then the rest of A's
  evicted), a new conversation on A: interleaved cold, warm, warm, cold,
  two runs. A's time to first token, the swap inside: cold 0.171, 0.277 s
  and 0.286, 0.135 s; after a warm job 0.036, 0.082 s and 0.043, 0.031 s
  (means 0.224 against 0.059 s, 3.8x; 0.211 against 0.037 s, 5.7x). The
  warm turns' swaps read 96 MiB (the two request slots' state a swap
  restores) against the cold turns' 1.31–1.36 GB; the job read the 1.30 GB
  of weights in 10 steps.
- **A turn beside a job.** B (running) took a turn between the job's first
  step and the rest: its time to first token was 0.031–0.033 s, against
  0.028–0.106 s for B's turns with no job pending: no slower. The driver
  never steps while a request is open, so the cost to a request is at most
  the step under way when it arrives.
- **The chunk.** `Server::Warm` reading A's 1.30 GB whole at each chunk
  size, interleaved, two runs each: 32 MiB 8.6, 6.6 GB/s; 128 MiB 12.2,
  12.7 GB/s (longest step 11–12 ms); 512 MiB 13.3, 6.1 GB/s (41–88 ms);
  2 GiB 13.2, 13.0 GB/s (one step, 98–100 ms). 128 MiB keeps 92–97% of the
  best rate while a request arriving mid-step waits about 12 ms instead of
  up to 100 ms: the default (`WarmJobs::kChunkBytes`), a judgement between
  an idle gap's warm finishing sooner and a request's wait.

## M3.11 configuration, HTTPS parity & live reload (D-152)

### New configuration keys (`src/config/node_config.{h,cc}`)

- `[client]`:
  - `client.mdns` defaults to false. Enable it at startup to advertise
    `_llmp._tcp` and `_openai._tcp` on listening non-loopback IPv4 interfaces.
  - `default_model` — optional model or alias name used when a request omits or
    requests the default model.
  - `[client.aliases]` — map of short alias names to target model names
    (validated for cycle freedom and collisions with `[models.<name>]`).
  - `allowed_hosts` — optional extra `Host` header allowlist entries accepted by
    the front-door client listener (merged with `[tls] extra_names` on live reload).
- `[models.<name>]`:
  - `enabled` — boolean (default `true`); disables serving a configured model
    without deleting its table.
- `[tls]`:
  - `extra_names` — optional array (up to 64 entries) of extra DNS names or IP
    addresses added as SANs on `local_ca` certificates and accepted as `Host`
    headers.
- `[tailscale]`:
  - `mode` — `"off"` (default), `"serve"` (`tailscale serve` TLS termination to
    loopback), or `"cert"` (direct tailnet bind with `llmp-tailscale-cert.timer`).
  - `https_port` — HTTPS port for `serve` mode (`1`–`65535`, default `443`).
  - `service` — optional Tailscale Service name matching
    `[a-z0-9][a-z0-9-]{0,62}` (`serve --service=svc:<name>`).
- `[service]`:
  - `auto_update` — boolean (default `true`); controls daily idle-only updates
    via `llmp-update.timer` (`llmp service update --auto`).
  - `update_channel` — `"beta"` (default) or `"stable"`.

### Public discovery, `/llmp/v1/*` front-door parity & key scoping

- **Unauthenticated discovery & CA bootstrap:** `GET`/`HEAD /.well-known/llmp-ca.pem`
  serves only the public name-constrained `local_ca` X.509 certificate (no
  private key). `GET /.well-known/mcp/server-card.json`,
  `GET /llmp/v1/skill.md` (alias `/.well-known/llmp-skill.md`),
  `GET /llmp/v1/discovery`, and `GET /api/version` are readable without a key.
- **Role-scoped API keys (`src/config/api_keys.{h,cc}`):** `[client] api_key_file`
  supports `<id>:<role>:<secret> [# <label>]`, `<role>:<secret>`, and legacy
  `<secret>` (defaults to `inference`). Roles are `inference` and `admin`
  (`admin` also satisfies `inference`). Key comparison is constant-time.
  An empty `api_key_file` fails closed (deny-all) rather than allowing anonymous
  access.
- **Front-door `/llmp/v1/*` routes:**
  - `GET /llmp/v1/client-config`, `GET /llmp/v1/status`, `GET /llmp/v1/jobs`,
    `GET /llmp/v1/jobs/{id}`
  - `POST /llmp/v1/warm`, `POST /llmp/v1/release`, `POST /llmp/v1/models/install`
    (JSON only; `Content-Type: application/json`)
  - `DELETE /llmp/v1/models/{id}` — **admin key only** (`403 admin_required`
    for anonymous or `inference`-scoped callers; `401 invalid_api_key` only when
    an invalid credential is presented).
  - `POST /llmp/v1/memory/release` — restricted to loopback (`403` otherwise).
  - `GET`/`POST`/`DELETE /mcp` — reverse-proxied to loopback `llmp-mcp`; strips
    any caller-supplied `X-Llmp-Auth-Scope` and injects the verified scope
    (`anonymous`, `inference`, or `admin`).

### Live `SIGHUP` reload (`src/runtime/serve_api.cc`)

Sending `SIGHUP` (or `systemctl reload llmp`) reloads the on-disk node
configuration (falling back to the previous config on validation error without
dropping requests), refreshes TLS certificates (`ReloadTls()`), reloads API keys
from `[client] api_keys` / `api_key_file`, and updates CORS origins,
`allowed_hosts` (merged with `tls.extra_names`), `default_model`, and
`client.aliases` atomically via `ReloadDynamicOptions`.

## Limits

- One process, one model active at a time; inactive models keep what
  partial eviction left resident. Concurrent placements come with M6 (P4).
- The chat route adds M3.5 tool calls (bounded qualification passed for one run identity; broader qualification open), but no reasoning controls,
  no credentials (the optional API key is M5's), no CORS, no Responses or
  Messages routes. Qwen and DeepSeek chat and literal completions share up to their request slots
  (four by default; [request slots](#request-slots)); other
  families run one at a time. The front door is
  M5's.
- The tailnet is found at startup; a node whose Tailscale comes up later
  serves it after a restart. `llmp.service` is ordered after
  `tailscaled.service` (ordering only, no dependency) for that reason.
- A name the Host check does not derive (a LAN DNS name without a reverse
  record) cannot reach the route; a `[client] host_names` key could name
  such names later.
- Images use the commands/internal image request adapter; the LLM HTTP
  completions route rejects image models. Completed image requests may change
  prompt, paid noise buffer or file, and admitted geometry.
- Turn reuse keeps a stable boundary a turn on the current branch, within
  retention and the spill budget. A client editing a prefix before the
  oldest kept boundary, or returning after their expiry, needs a fresh
  prefill. Independent shared-prefix caching and
  retained forks follow under D-031; prefix matching does not identify a
  conversation.
- Long-context prefill and decode are now nearly flat with depth on the
  fast plans ([long-context phase 2](experiments/long-context/README.md));
  no time limit stops a long prefill (D-102), and the watchdog reports one
  that makes no progress.
- A stream whose client stops reading yields its place after 10 s when it
  keeps others waiting (the serial path, a cohort draining or full), and
  continues from its state once its client reads; until then those
  requests wait behind it. Pausing needs several megabytes of unread
  output (the kernel's socket buffers take that much first). Chat
  rendering runs on the driver: cancellable, charged and bounded, but not
  concurrent with other requests' units.
- A genuine hang is found only after `hang_seconds` without progress
  (streams get keepalives meanwhile, non-streaming requests silence). A
  device that hangs cannot be recovered in-process: the restart loses the
  queue and the conversations then resident (those wholly on disk are
  kept, D-105). Conversations are kept only by the same build; an upgrade
  starts cold.

## M4 development pair

The optional `[dev_pair]` table is development-only and disabled by default
(D-087). Use only on a trusted direct Spark-to-Spark link or loopback. The
TCP control channel is **unencrypted and unauthenticated**. Checking the
source IP guards against misconfiguration. This is outside the supported
deployment surface and separate from M6a cluster protocol v1.

```toml
[dev_pair]
enabled = true
rank = 0
world_size = 2
listen = "192.0.2.1:8120"
peer = "192.0.2.2:8120"
rails = ["rocep1s0f1", "roceP2p1s0f1"]
backend = "rdma"
ready_timeout_seconds = 30
```

Replace both example addresses with direct-link IPs. Rank 1 exchanges
`listen` and `peer` and sets `rank = 1`. Both require explicit IPs and
ports. Link-local IPv6 addresses require an interface scope and are unsupported.
Rank 0 listens and checks the peer IP. Rank 1 binds its local IP
with an ephemeral source port and connects to its peer. The data backend
defaults to `rdma`, with `fake` for testing. With an empty rail list the provider uses the two
interfaces shown above. An explicit list must contain exactly two rails.
The node charges the pinned communication pool before sizing models. The
rendezvous exchanges provider offers before either side announces readiness.
The fake backend in the CLI exercises only control traffic.
The two ranks default to world size 2 and the omitted rank defaults to 0.

Configure each rank with its own artifact content digest. The service checks
the partition rank and joins shards by base model and assignment. Rank 0
serves HTTP and returns 503 while rendezvous is incomplete. Rank 1 runs the
follower without a client listener. The driver coordinates activation before
generation. The experimental RoCE path reconstructs the two-device
assignment used by `--tp 2` and checks each placement against the artifact.
The cooperative chat scheduler selects branches within the smaller slot
count advertised at rendezvous. A single model owns the pair at a time.
Compatible requests share homogeneous prefill, decode, draft or verify
steps. A lost pair fences the model stream and fails the cohort with 503
where HTTP headers have yet to be sent. Rank 0 remains available for a
new rendezvous. A connected step or state refusal also returns 503 to
affected requests. A new session invalidates live prefix reuse, so a
continuation rebuilds its prompt unless both ranks confirm a spill.

For two contiguous pipeline stages, the runtime infers the cut from
component placements and validates the reconstructed assignment. Graph
construction uses whole-model state contracts. Each rank allocates only
the state of its own layers, preserving global layer numbers. The final
stage returns outputs to rank 0 in the collective schedule. Recurrent
commit saves stay on their owning stage. The importer on this base still
creates a single stage for `--tp 2`. A PP2 cut must keep each shared-KV
writer and its readers (YOCO) on the same stage. PP2 does not transfer
target feature taps to drafters, so serving refuses a drafter that needs
those taps even when its weights are replicated.

Rank 0 sends token IDs, positions, segment information and a session-scoped
wire counter before lowering the step. Both ranks lower concurrently and
vote with the digest of their collective schedule. A mismatch cancels the
phase before submission. A prefill may also carry a prediction for lowering
the next chunk during execution. The follower echoes Go after preparing
its request and bindings. A control reader on rank 0 aborts a waiting GPU
collective if the follower fails. Consecutive decode steps reuse the follower
request until a state operation, another phase kind or teardown. Each rank
backs the active decode slots through the declared reads before voting.
The completion timeout starts when local execution finishes. A refused or
cancelled decode vote closes the follower request. Paired warmup is optional
and checks the remaining preparation budget between plans.
The RoCE provider uses one CUDA launch through 128 KiB. Larger collectives
use separate multi-block launches for staging and consumption.
Head-sharded KDA with fused runtime-keep commits keeps the local QKV bands
and head rows on each rank through verify and commit.
Only the output owner reads back logits or greedy token IDs.
Rank 0 releases its result after a matching follower completion and a
healthy link check. Readiness compares the drafter identity and composition.
A draft runs on both ranks, with a local plan for replicated weights.
Verify rows remain tentative until rank 0 sends the transaction and accepted
prefix length for each slot. Both ranks settle state before output, and the
follower appends only accepted input rows. Device sampling and mixed-origin
batches remain outside this development path.

Conversation spill identifies each rank's state by the common model and
assignment, slot, cursor and token history. The follower retains the input
tokens it actually executed. A swap writes both local entries before
releasing state. A restore requires both host integrity votes before
either rank may copy its local state to the device. These mechanisms are
experimental and do not establish model or performance qualification.

The [W5A EXL3 measurements](experiments/m4-wave5a.md) cover GLM-5.3 Flash
and DeepSeek-V4.1 Flash with external Engram on this pair. The
[W5D measurements](experiments/m4-wave5d-roofline.md) compare column and
expert shards, graph replay, chunk sizes and paired speculative decoding.
Paired serving disables history proposals even when a drafter is active.
The replicated drafter and both target ranks use the same accepted prefix.

**Cooperative two-Spark smoke (2026-12-24, W5E-2 on b59148f50).**
The [W5A GLM shards](experiments/m4-wave5a.md) ran with four slots,
context 9216, prefill chunk 256, speculation off and temperature zero.
A barrier released one, two and four loopback chat requests in successive
groups with the same prompt and a 24-token completion limit. All seven
returned 200. Temporary instrumentation compared generated token IDs in
memory with C1 and counted completed paired decode segments. All seven
matched exactly. There were 23 steps at each width, 46 joined waves
covering 138 decode units and two joined prefill steps. A second run closed
the control link after a completed four-slot decode step. All four
non-streaming requests returned HTTP 503 with `pair_unavailable`. Rank 0
stayed up and, after restarting the follower, returned the same 24 IDs
with HTTP 200. This checks batching and recovery, without qualifying
quality or performance.

With the [replicated DFlash2 drafter](experiments/m4-wave5d-roofline.md)
and speculative waves, the same seven requests returned 200 and matched
the speculative C1 token IDs. C1 completed six draft and six verify
steps. C2 and C4 each completed seven draft, seven verify and one decode
step at their respective widths. The target accepted 107 of 122 proposals.

The PP2 check used Qwen2.5-0.5B-Instruct FP16 GGUF (9217f5db), context
1024, prefill chunk 128 and four slots. A temporary fixture builder set
the pipeline to devices `{{0}, {1}}` with first layers `{0, 12}` before
assignment, retaining full weights on each device. Both ranks reported
24 of 48 state items and 6 of 12 MiB per slot. The driver completed 23
decode steps each at widths 1, 2 and 4. All seven chat responses returned
200 and their 24-token ID digests matched the single-rank run at all
three widths. This exercises live stage routing and state allocation.
It does not establish weight storage savings.

**Two-Spark smoke test (2026-12-24, W3C on 8b370e4ad).** With two RoCE
rails, one slot, context 1024 and prefill chunks of 128, the chat route
ran Qwen2.5-0.5B-Instruct FP16 GGUF (9217f5db), Qwen3-1.7B Q8_0 GGUF
(d7f544ee), then a continuation of the first chat. All three plain
requests returned 200. In an instrumented repeat, all 22 greedy token IDs
(7, 8, 7) matched the single-rank run. Both ranks compared 12,582,912
bytes of restored device state against their own verified host payloads
with zero differences. The continuation reused 41 of 56 prompt tokens.
Activation took 124.070 ms going to the second model and 148.110 ms
returning, including spill but excluding the subsequent lazy restore.
These are single observations.

Test-only injections after a load batch and before memory admission on
each rank produced four HTTP 503s in 38–101 ms of server time. Each retry
succeeded in the same session. On every abort both ranks checked catalog
invariants, unchanged occupancy by class, zero held bytes and no remaining
activation lease or scheduler hold.

The control protocol uses the following framing. `llmp-dev-pair/4` frames have a big-endian 32-bit
payload length, a one-byte variant tag and at most 4 MiB including that tag.
Paired steps verify the SHA-256 digest of each batch's ordered token histories
through the submitted cursors (the committed target cursor during drafts).
Each rank extends a cached SHA-256 state after checking the retained prefix.
A single slot uses its prefix digest directly. Joined steps hash the ordered
pairs of 32-bit prefix length and binary prefix digest.
Only live continuations and coordinated restores
can reuse state. Regeneration and other prefix hits prefill from the start.
Prompt scoring returns HTTP 400 before activation. A refused phase returns
HTTP 503 for that request. Both ranks release or restore state after Go.
If either rank refuses spill space or write budget during a swap, both drop
the branch and the next turn prefills it. Graceful shutdown persists live
conversations before closing the link.
Unload and idle release use a coordinated release phase before local eviction.
A failed restore vote reports all pair entry IDs sharing corrupt slots so both ranks can withdraw them.
The readiness timer measures inactivity per rank. Only advancing byte counts
extend preparation. Each rank checks the assignment's shard-specific digests
and the conductor compares the common graph schema and takes both capacity
minima. An unacknowledged abort blocks reuse until the acknowledgment arrives
or a new peer incarnation completes rendezvous. A rank reporting held bytes
remains blocked across a restart of its peer. A refused precheck preserves
the outgoing model until preparation begins. Keep the transport alive
through shutdown or replacement. Phase votes are preflight only. The follower
echoes Go before executing, and rank 0 waits for that echo before submitting.
