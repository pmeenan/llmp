<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Model reference comparisons

Every new model or quantization needs a matched quality and performance
comparison after integration, including its production solo and optimized
batched paths. The milestone's numerical, speed, memory, context and state
criteria still apply; primitive tests do not qualify a model.

## Golden values, reference images and the Q-gate's tools

Slice R0 of the M3.5 completion run (2026-11-03) set the convention every
"verified against <reference>" claim now follows. The tools live in
[`tools/reference/`](../tools/reference/).

### Golden values

- **Generators.** `tools/reference/<family>_<what>.py` runs the pinned
  upstream implementation (a git commit or wheel version, recorded) inside a
  pinned reference image, offline, on archived checkpoints (revision named)
  and committed or seeded inputs. Its wrapper script is the command.
- **Output.** It writes `docs/experiments/<exp>/golden/<file>.{json,safetensors}`
  and `provenance.json` beside them, through
  [`tools/reference/golden.py`](../tools/reference/golden.py): format
  `llmp-golden-provenance/1`, generator, command, image digest, source pin,
  host, date, every checkpoint file the generator read (path, size and
  SHA-256, from the archive's revision manifest) and each output's bytes and
  SHA-256.
- **Loading.** Tests read goldens only through
  [`tests/support/golden.h`](../tests/support/golden.h). It checks that the
  provenance exists and is complete, that its generator is a file of the
  source tree and its image is registered in
  [`images/images.json`](../tools/reference/images/images.json) (an image
  ID built there, or a digest of its `allowed_images`, which holds the NGC
  PyTorch base the Clef generator runs), that the golden is the bytes the
  generator wrote, and that each named revision is in the archive with every
  input file at the recorded size and digest. A golden that names
  checkpoints therefore needs the archive, so its test is labelled `models`.
- **The rule.** New tests carry no pasted reference values.
  [`tools/llmp_literals.py`](../tools/llmp_literals.py), a `mise run check`
  step, refuses an all-numeric initializer under `tests/` or `benchmarks/`
  with 8 or more floating literals of 5 or more significant digits, or 24 or
  more 32-bit hexadecimal literals (float bits). Hand-written inputs and
  edge-case bit patterns stay below those thresholds. The eight initializers
  that predate the rule are listed in the tool with what each is; one of
  them, `qwen_image_test.cc`'s scheduler sigmas, has no committed
  generator yet.
- **First conversion.** The Clef `JointSchemaHead` golden
  ([`clef_head_golden.py`](../tools/reference/clef_head_golden.py)) now lives
  in [`m35-clef-decision-head-and-execution/golden/`](experiments/m35-clef-decision-head-and-execution/golden/)
  with its provenance.

### 2026-12-07 M3.8 entry refresh

All core inference reference images were refreshed on 2026-12-07 ahead of M3.8
(Qwen4-35B-A3B and universal modalities), adding official Zig TensorFold
(`v1.4.0`), SGLang (`dev-cu13`), vLLM Qwen4 (`qwen4-arm64-cu132`), and
Ferrite-Qwen4 v6 alongside updated `llama.cpp`, `vLLM`, `ExLlamaV3`, `hf`, and
`prism-cuda`. Historical M3.5 image IDs remain registered in
`images.json`'s `allowed_images` so all existing golden provenance checks stay
valid. Every image passed offline (`--network none --gpus all`) GB10 smoke
probes (`smoke-ref-imgs-1207` on `spark`, `smoke-tf-ferrite-1207` on `spark-b`)
and is replicated across both Sparks over the direct link.

| Image | Image ID | Pinned contents |
| --- | --- | --- |
| `llmp-llamacpp-reference:20261207` | `sha256:2c463e166d7a4b0c70e3a2dbed54c1494467c8477dd6da1134b0c0a05e561026` | `ghcr.io/ggml-org/llama.cpp@sha256:5580745c…` (`1.1.1-dev`, `b13043`, commit `6606b17dd`) + `llamacpp_logits` |
| `llmp-vllm-reference:20261207` | `sha256:90e2873aa5e293e2cb2e4b30fc11e919a997568e864262b49e44c2f827542dcf` | `vllm/vllm-openai:nightly-aarch64@sha256:c8f186a2…` (`0.35.0rc1.dev376+g899943466`, torch `2.14.0+cu130`) |
| `llmp-vllm-qwen4-reference:20261207` | `sha256:de338c4f5f5d32b061f7bfb3910e44e93492c54b522b0ad6e1334560d3e7a7dd` | `vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c…` (`0.1.dev26393+gf247de72b`, torch `2.14.0+cu132`) |
| `llmp-hf-reference:20261207` | `sha256:816592bf9dcc3b9c9fb8a782d9755b34a4ff6369bb63b1356f00d386d60d361f` | NGC PyTorch `26.11-py3` (`2.15.0a0+fd23299d96.nv26.11`), `transformers 5.27.0`, `diffusers 0.43.0`, `accelerate 1.16.0`, `datasets 5.2.0`, `gguf 0.19.0`, `sentencepiece 0.2.3` |
| `llmp-exl3-reference:20261207` | `sha256:75991bf57eed6df232a6f61ba1d350c3a2c9ebd0be8e13180af66f897ee2b5c5` | `turboderp-org/exllamav3` `v1.7.1` (`0ae901ba08`), compiled for `sm_121` on NGC `26.11-py3` |
| `llmp-sglang-reference:20261207` | `sha256:6da4641951e36ae6e834dff08830202ed8d5d45c1af041a3c6f7429eaf49c44f` | `lmsysorg/sglang:dev-cu13@sha256:ee4f190a…` (`nightly-dev-cu13-20261207-11249fb5`, torch `2.14.1+cu130`) |
| `llmp-tensorfold-reference:20261207` | `sha256:a0ede7f388a868940ed483c620eb559a2b406879c3d2b376268844ffea630d7b` | `ashhart/TensorFold` `v1.4.0` (official signed Zig `tensorfold-native` aarch64 release, Ed25519 + SHA-256 verified, CUDA 13.0.2) |
| `llmp-ferrite-qwen4-reference:20261207` | `sha256:038c18b7810adf56693a39dea4b5052f32bd0bad7499c24fc52c08acd49276cf` | `deathbyorderfill/Qwen4_SD_RUST_Engine@8c8eba41` (Ferrite-Qwen4 v6, zero-dep Rust + `sm_121a` CUDA) |
| `llmp-prism-cuda-reference:20261207` | `sha256:5ee4f0743bd12dc06b7066b6887319107376addbf1951841744145d07b8a599d` | `PrismML-Eng/llama.cpp` `v0.0.2-prism` (`bc8122e43a`), CUDA `sm_121` (`llama-server` + `llamacpp_logits`) |

Additional standalone Qwen4 benchmark recipes staged under `~/ref-engines/` on `spark-b`:
- `MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark` (Apache-2.0, custom `sm_121` TensorFold Zig fork, image `llmp-mia-tensorfold-qwen4:20261207`, `sha256:8e38595683a67f8d100f991e5266b6d3489202bcaf469cde5dbae523cd7ce8ed`)
- `Djordje-Stojanovic/dgx-spark-inferencetune` (MIT, 3-patch vLLM recipe)

### Reference images (2026-11-03 historical M3.5 pins)

Each image is built once, with network access, on a Spark under `spark-job`
(the owner's permission of 2026-11-03), by
[`images/build.py`](../tools/reference/images/build.py). Every base is pinned
by digest. Downloaded sources are checked against a SHA-256 fixed in the
Dockerfile. The build writes a receipt holding the resolved packages
(`images/<name>/receipt.json`). After the build, every run is offline:
`--network none`, read-only root, the archive mounted read-only, and Python
writing no bytecode. [`images/images.json`](../tools/reference/images/images.json)
is the registry the drivers and the smoke runner read.

The images were built on `spark` on 2026-11-03, each from
`tools/reference/images/<name>/Dockerfile` (`spark-job` builds `r0-img1` to
`r0-img4`). The smokes ran there under `spark-job --gpu` with
[`smoke.py`](../tools/reference/smoke.py): `r0-gpu2` for llama.cpp,
`r0-gpu9` for vLLM, `r0-gpu6` for ExLlamaV3 and `r0-gpu7` for TTS. Each
prompt is `passage(corpus, 100003, 4000)`, about 1K tokens, and every bounds
file was written before its run.

| Image | Image ID | Base (by digest) | Pinned contents | Smoke on `spark` (GB10, sm_121) |
| --- | --- | --- | --- | --- |
| `llmp-llamacpp-reference:20261103` | `sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b` | `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f…` (b11429, v0.6.0 `d8123504`) | the release's `include/` and `ggml/include/` from its source archive (`sha256:6b58785f…`); `llamacpp_logits` built against them | Qwen2.5-0.5B-Instruct F16 GGUF, 980 targets, against transformers float32 on the same file: PPL 52.0906 against 52.1011 (−0.020%), 14 greedy mismatches, all near ties (≤ 0.25 nats), top-20 overlap 0.993: passes the [bounds](../tools/reference/smoke/qwen25-f16-bounds.json) ([report](../tools/reference/images/llamacpp/smoke-llamacpp-vs-hf.json)) |
| `llmp-llamacpp-reference:20261107-v090` | `sha256:8472ec766c5a2460aa40b0227cdbd635c283a623b82c6c3c95a031cacad19566` | `ghcr.io/ggml-org/llama.cpp@sha256:9576e95b…` (b12110, v0.9.0 `cd959bae`, the GGML pin since D3a) | the release's `include/` and `ggml/include/` from its source archive (`sha256:fbe74146…`); `llamacpp_logits` built against them; [receipt](../tools/reference/images/llamacpp-v090/receipt.json) | Selected by `LLMP_LL_REFERENCE=v0.9.0` in the Gemma likelihood, components and batch-sensitivity generators (D3a's re-gate, [prereg](experiments/m35-d3a-ggml-v090/prereg-d3a-regate.json)); every other golden stays on v0.6.0 |
| `llmp-hf-reference:20261103` | `sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b` | `nvcr.io/nvidia/pytorch@sha256:2140e699…` (26.07, torch `2.13.0a0+9186a08b2c.nv26.07`) | transformers 5.22.1, diffusers 0.42.1, accelerate 1.15.0, gguf 0.19.0, sentencepiece 0.2.2; huggingface_hub 1.33.0 resolved; [receipt](../tools/reference/images/hf/receipt.json) | The reference arm of the llama.cpp and vLLM smokes |
| `llmp-vllm-reference:20261103` | `sha256:f2720b385c1f3ad2e7ea16edba811a6936115a9ed6c977f8fba0f2cd9d4b34b8` | `vllm/vllm-openai@sha256:e3481489…` (`v0.33.0-aarch64`, 2026-11-02; torch 2.14.0+cu130, transformers 5.20.2) | unchanged release; `probe.py` | Gemma 4 E2B-it BF16 (no Qwen2.5-0.5B or Gemma 3 4B safetensors are archived, and v0.33.0 registers no GGUF loader without its plugin), 1,070 targets, against transformers BF16 on the same checkpoint: PPL 161.672 against 162.825 (−0.71%), 28 greedy mismatches, all near ties (≤ 0.5 nats), top-20 overlap 0.973: passes the [bounds](../tools/reference/smoke/gemma4-e2b-bounds.json) ([report](../tools/reference/images/vllm/smoke-vllm-vs-hf.json)). The first run tokenized without Gemma's BOS (its tokenizer leaves BOS to the chat template), scored PPL ~4,000 on both engines and failed the same bounds (68 hard mismatches, [kept](../tools/reference/images/vllm/smoke-vllm-vs-hf-no-bos.json)); the driver now ensures BOS. [`probe.py`](../tools/reference/images/vllm/probe.json) shows `NemotronHForCausalLM`, `Eagle3LlamaForCausalLM`, `DFlash2DraftModel` and `LiLiCorrDraftModel` registered, with `modelopt_fp4`, `awq_marlin`, `gptq_marlin`, `fp8` and `compressed-tensors`; none of those paths ran here. Torch is built for sm_120, which the GB10 runs. The `qwen38-flash-next` dev image registers neither DFlash2 nor LiLiCorr |
| `llmp-exl3-reference:20261103` | `sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a` | `nvcr.io/nvidia/pytorch@sha256:2140e699…` | ExLlamaV3 v1.6.6 (`bd1f5191`, source archive `sha256:20e6670c…`), its extension compiled for sm_121 at build, no ARM patch (upstream guards its x86 code since #393); marisa-trie 1.4.1, llguidance 1.8.0 | Qwen2.5-0.5B-Instruct EXL3 4.0bpw, the same 980 target IDs: PPL 51.997, against 52.101 for the F16 checkpoint in transformers (a different quantization, so for information only; [summary](../tools/reference/images/exl3/smoke.json)) |
| `llmp-tts-reference:20261103` | `sha256:5ee17aa5009907e14c9d982b739622c6360ae2117790a86d2d3b0b9b25a42437` | `nvcr.io/nvidia/pytorch@sha256:2140e699…` | qwen-tts 0.1.1 with transformers 4.57.3 and accelerate 1.12.0; kokoro 0.9.4, misaki[en] 0.9.4, spaCy 3.8.9 with `en_core_web_sm` 3.8.0 (`sha256:1932429d…`); torchaudio 2.11.1; Breeze-TTS inference code `daa6cb2e` (archive `sha256:f5b739da…`); `pip check` reports only the base's own complaint | One sentence each: Kokoro-82M 3.25 s, Qwen3-TTS-12Hz-0.6B-CustomVoice 3.04 s, Breeze-TTS-2 3.04 s at 24 kHz, every sample finite ([summary](../tools/reference/images/tts/smoke.json)); a smoke, not a golden. Breeze upstream pins torch 2.9.1; this image runs it on torch 2.13 |
| `llmp-media-reference:20261114` | `sha256:4b16784e573375e787c5b1aa1cb5aa17e465ca23ed0a3eeb84fa9cda2a527102` | `python@sha256:935c3c5b…` (3.12-slim-bookworm, arm64) | pillow 12.3.0 (libwebp 1.6.0, libavif 1.4.2, libtiff 4.7.1, openjpeg 2.5.4), pillow-heif 1.8.1 (libheif 1.23.6), soundfile 0.14.0 (libsndfile 1.2.2), numpy 2.5.4, av 19.0.2 (its FFmpeg 8.x only encodes fixtures; it is never the decoder reference except AAC, marked in the golden index); built on `spark` 2026-11-14 (`media-img`); `pip check` clean | MediaIn's decoder goldens: [`media_golden.sh`](../tools/reference/media_golden.sh) writes the fixtures and Pillow/pillow-heif/soundfile decodes (`inputs` job `media-in5`, `golden` job `media-gold2`) to `tests/unit/data/media/`; no smoke (a decode reference, not a model) |
| `llmp-pdf-reference:20261114` | `sha256:3dc678097ccb4775415418a7f86abd44f8df16164d541b683b1239a30dbd68ef` | `python@sha256:935c3c5b…` (3.12-slim-bookworm, arm64) | poppler-utils 22.12.0-2+deb12u3 (libpoppler126; `pdftotext` 22.12.0) from the base's Debian archive, resolved versions in `/opt/llmp-reference/resolved.txt` and the [receipt](../tools/reference/images/pdf/receipt.json); built on `spark` 2026-11-14 (`pdf-img`) | DocIn-2b's text reference for `llmp-pdf` (PDFium): [`pdf_golden.sh`](../tools/reference/pdf_golden.sh) extracts the generated fixtures of `tests/unit/data/pdf/` ([`pdf_fixtures.sh`](../tools/reference/pdf_fixtures.sh)) per page and scores both engines against each other and against the fixtures' source text ([experiment](experiments/m35-docin2b/README.md)); no smoke (an extraction reference, not a model) |

Two derived images were added by C9 (2026-11-04) and a third (`llmp-prism-cuda-reference:20261122`) by F9b (2026-11-22), built on `spark-b` by
`images/build.py` (jobs `c9-img-quant2`, `c9-img-prism2`) from the same NGC base
and held only by `spark-b` (checked 2026-11-04; to use them on `spark`, copy with
`docker save | docker load` and check the ID against `images/images.json`). The
quant image's `requirements.txt` leaves `dill` and `datasets` unpinned; the
receipt records what resolved (`dill==0.4.1`, `datasets==5.0.0`), and a rebuild
should pin those first. Licenses of the reference code they run (none of it is
vendored in this repository): AutoAWQ MIT, GPTQModel Apache-2.0, MLX MIT,
compressed-tensors Apache-2.0, PrismML's llama.cpp fork MIT (the ggml authors'
notice), each read from the image:

| Image | Image ID | Pinned contents | Used by |
| --- | --- | --- | --- |
| `llmp-quant-reference:20261104` | `sha256:a050e69a09926eb03dde70e10684a599d442b032a0cec401950a18f4d36095ef` | transformers 5.22.1, MLX `mlx[cpu]` 0.32.4, compressed-tensors 0.20.1, safetensors 0.8.0; AutoAWQ 0.2.9 and GPTQModel 7.8.0 from their source archives (sha256 `f3397687…`, `cf08b96b…`) at `/opt/quant`, imported by path, never installed; [receipt](../tools/reference/images/quant/receipt.json) | [`quant_decode_golden.py`](../tools/reference/quant_decode_golden.py) (AWQ against AutoAWQ's `dequantize_gemm`, MLX affine against `mx.dequantize`); [`ct_decode_golden.py`](../tools/reference/ct_decode_golden.py) (compressed-tensors pack-quantized against `PackedQuantizationCompressor.decompress`); [`actorder_decode_golden.py`](../tools/reference/actorder_decode_golden.py) (act-order GPTQ and compressed-tensors `actorder: group` against GPTQModel's `TorchLinear.dequantize_weight`) |
| `llmp-prism-reference:20261104` | `sha256:597d52ac1c18e6f7f6ea10e39d6ab46e97f5fa1da96f444e7cf19f8ab4b7fac0` | PrismML-Eng/llama.cpp tag `prism-b12128-d7b2896`, commit `d7b28968306207fd176e7ff10796ccb6be607865` (archive sha256 `bae7bf2c…`), GGML built CPU-only; `prism_dequant` (gguf reader and type-traits `to_float`); [receipt](../tools/reference/images/prism/receipt.json) | [`pq2_decode_golden.py`](../tools/reference/pq2_decode_golden.py) |
| `llmp-prism-cuda-reference:20261122` | `sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c` | PrismML-Eng/llama.cpp tag `prism-b12128-d7b2896`, commit `d7b28968306207fd176e7ff10796ccb6be607865` (archive sha256 `bae7bf2c…`), built with CUDA `sm_121` (`llama-server`, `llama-bench`, `llama-cli`, `/opt/llmp-reference/llamacpp_logits`); built on `spark-b` 2026-11-22 (`f9b-prism-img3`); [receipt](../tools/reference/images/prism-cuda/receipt.json) | F9b Bonsai-27B Q1_0 and Ternary-Bonsai-27B PQ2_0/Q2_0 Q-gate and speed gate ([report](experiments/m35-f9b/README.md)) |

The existing `llmp-exl3-reference:20261103` runs
[`exl3_decode_golden.py`](../tools/reference/exl3_decode_golden.py): ExLlamaV3's
`LinearEXL3.get_weight_tensor()` on 12 real linears (every codebook and bitrate
the archive holds). The four goldens live in
`docs/experiments/m35-c9-{exl3,affine,ct,pq2}-decode/golden/` with their
pre-registered `bounds.json` (the generation job's first step printed the bounds
files' SHA-256: affine `5e693b8f…`, exl3 `570c8a5c…`, pq2 `817f2e1a…`, ct
`9aac3a77…`); tests:
`M35RealWeightsTest` in `tests/unit/m35_format_and_kernel_qualification_test.cc`.

`images/build.py` records the full resolved package sets.

The images are built on `spark` and were copied to `spark-b` (one
`docker save` of the five tags piped to `docker load` there, job
`r0-imgcopy`), which keeps the image IDs; both hosts hold them, each ID
checked against `images/images.json`. A rebuild elsewhere does not reproduce
these image IDs: pip resolves unpinned transitive packages at build time, and
the TTS image's `apt-get` packages are not pinned. To run a reference on
another host, copy the built image the same way and check its ID against
`images/images.json`. The smoke runs mount the drivers from the worktree
(`/llmp`), so the copies baked into the images are not the code that ran.

Since slice D2 (2026-11-07) llmpalooza's own ExLlamaV3 pin is the same
v1.6.6 release, so `llmp-exl3-reference:20261103` is also the EXL3 engine's
D-085 speed comparator (C1/C2/C4 through `exl3_screen.py`,
[m35-d2-exllamav3](experiments/m35-d2-exllamav3/README.md)) as well as its
quality reference. The previous images stay as historical anchors:
`llmp-exl3-reference:20260922` (`sha256:5d405cce…`, ExLlamaV3 `6b84a21b`
with the ARM patch) is the parity anchor of the frozen P0/P3 bridge records
(backend-proof-p0/p3), and the
`vllm/vllm-openai:qwen38-flash-next` dev build (`sha256:fc120ece…`, vLLM
`0.1.dev20073+g8e685d198`) stays the M3.5 Qwen3.8 and Llama 3.3 reference.

### The Q-gate's logit dumps

[`tools/reference/logits.py`](../tools/reference/logits.py) implements
step 2 of the Q-gate:

- **Prompts.** One prompts file of token IDs (`llmp-logit-prompts/1`) is
  scored by both engines, teacher-forced. It is tokenized once, by the
  reference's tokenizer, so a tokenizer difference cannot hide in the
  comparison.
- **Dumps.** Every driver computes a float64 log-softmax over the full
  vocabulary at each position. Its dump (`llmp-logits/1`, JSON lines) keeps
  the target's NLL, the argmax and the top K. The header's `driver_sha256`
  maps each driver file that wrote it (`logits.py`, the family script, and
  for `llamacpp` the `llamacpp_logits.cc` beside the binary) to its SHA-256;
  `compare` refuses a dump without it and its report carries it for itself
  and, in each header, for both dumps. The drivers:
  - `openai`: any vLLM-style `prompt_logprobs` server. vLLM ran it in the
    smoke. `llmp-runtime` emits the same wire format
    (`src/runtime/api_output.cc`); slice F1 ran the driver against it
    ([Qwen3.8-27B](experiments/m35-qwen38-27b/README.md));
  - `llamacpp`: the `llamacpp_logits` dumper, built against the release's
    own `llama.h`;
  - `logits_hf.py`: transformers, including GGUF files;
  - `logits_exl3.py`: upstream's `flash_attn_nc` forward, as its `eval/ppl.py`
    scores;
  - `gpt_oss_forward.py` (`gpt_oss_forward.sh`): gpt-oss through
    transformers' own `GptOssDecoderLayer`, `GptOssRotaryEmbedding` and
    `GptOssRMSNorm`, one layer resident at a time, MXFP4 experts dequantized
    by transformers' `convert_moe_packed_tensors`, eager attention over query
    chunks; FP32 with TF32 off (the NGC base forces TF32 on through
    `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, which the wrapper clears and the
    driver checks), plus BF16 and Q8-class variants for bounds from the
    reference's own precision spread; long prompts run in staged jobs
    (`--layers A:B`, the stream saved between them). F4's same-weights gate
    ([gpt-oss-120b](experiments/m35-gpt-oss-120b/README.md)).

  TensorFold scores histories only through each family's in-process
  engine, so a family slice writes this format with the `DumpWriter` class.
- **Comparison.** `logits.py compare` reports greedy agreement, separating
  near ties (each engine ranks the other's argmax within `near_tie` of its
  own top 1) from hard mismatches. It also reports the top-K overlap, the
  perplexity delta and the per-target NLL differences, each checked against
  a bounds file (`llmp-logit-bounds/1`) written before the run. A
  `near_tie` needs `max_hard_mismatches` beside it, and a dump compared with
  itself, or a reference dump whose engine is llmpalooza's, is refused. That
  the bounds predate the run is a convention: the report records the bounds
  file's SHA-256, and the bounds file is committed before the run it
  governs. `logits.py ppl` gives each dump's perplexity.
- **Losses.** [`tools/quality_pair.py`](../tools/quality_pair.py) reads a
  dump as a loss file, so its existing pre-registered pairing applies
  unchanged.

## Current llama.cpp reference

For new comparisons, use the [official release reference](experiments/llama-reference-refresh/README.md)
and its frozen source/image pair. This refresh preserves every historical
experiment pin and result; existing comparisons are not requalified by a
dependency update. Runtime/API checks and model qualification have separate
completion records. The first [fresh Gemma31 C2 screen](experiments/gemma-release-c2/README.md)
passes independent own repeats, strict choices and 64-target conditional loss;
short native elapsed is 1.71513% slower. This does not qualify other profiles,
cohorts, context depth or sustained parity. The separately frozen
[Gemma26 C2 transfer](experiments/gemma-release-c2-26/README.md) passes the same
strict/conditional gates, with native elapsed 2.153583% slower in short
bookends; broader production qualification remains open.

The [current Gemma4 C1/C4 reference](experiments/gemma-current-backend-greedy/README.md)
compares both corrected bounded 8K recipes against ordinary d812 backend
greedy sampling with common CLI/server cache settings. It separately freezes
129/516 complete quality heads per profile before token-path RNNR timing.
Stock's unmodified sampler copies full sampled-logit rows; the sampled-token
API alone is not proof of token-only host traffic. These short engine/serving
driver screens leave sustained performance and actual HTTP per-unit overhead
separate.

## TensorFold check at milestone boundaries

Use [TensorFold](https://github.com/ashhart/TensorFold) as a competitive
performance target wherever it supports the model, execution backend and
topology (owner, 2026-10-04). Resolve upstream's current default-branch HEAD
and inspect that revision's recipes, formats and batching support at a
milestone's entry and again before its exit gate (owner, 2026-10-06; it was
once done at every comparison or optimization task, which changed nothing
between tasks). Record the full commit, package version and observation date
with the milestone's comparisons; tasks in between use that recorded pin and
do not re-resolve HEAD. Pins from earlier checks remain historical evidence.

Freeze that revision for matched runs. Do not mix versions in bookends or
replace a historical result's provenance.

The previously recorded M3.5 milestone pin is v0.6.6/cb2ebf0540f42604e2759b2ddef497861e928248
(still upstream HEAD on 2026-10-06), with no matching dense Gemma 4 31B CUDA
GB10/GGUF recipe.

Use a reference implementation of the same quantized checkpoint as the
quality baseline (owner clarification, 2026-10-12; D-107). Authenticate
weights/conversion, tokenizer, configuration and reference arithmetic; freeze
coverage and acceptance bounds before qualification. Compare full-vocabulary
NLL/perplexity and behavioral controls, rather than requiring identical bits.
The original unquantized model is useful when available and is needed to claim
that changed arithmetic is closer to or farther from the original. Its absence
does not block same-quantized-model qualification. A different quantization
needs its own measured quality; dequantized weights are not the original model.
Changed bits alone do not justify disabling a qualified fusion. Historical
pins, verdicts and optional exact-mode contracts remain intact. The
[M3.6 audit](experiments/m36-numerical-audit/README.md) records current gaps.
For an applicable TensorFold configuration, meeting the older oracle's
speed alone does not establish competitiveness: also report the matched
TensorFold performance and any remaining gap. A gap requires further work
or an explicit owner-approved exception before claiming the performance
gate passed.

Record checkpoint and drafter revisions, container digest and runtime
dependencies, device/topology, effective precision and KV format, prompt
tokens and reasoning mode, context, memory budget, warmup and cache state.
Record effective cache topology and capacity, sliding-window size, physical
chunk size and attention read policy, including `swa_full` and `kv_unified`
where applicable. Use the reference's normal production CLI/server settings
for competitive comparisons; explicitly override differing C-API defaults or
label the alternate recipe. Cache layout and read order can change arithmetic,
so agreement must be measured for the actual recipe. Historical full-cache
runs retain their measured results but do not establish representative memory
ratios or speed parity for a ring-cache production recipe.

Compare prefill and completed decode at 8K and depth, peak memory, and
concurrency 1/2/4/8/12 where both engines support it. Report unsupported
reference configurations explicitly. Speculation and lower-precision modes
get their own quality controls and timings. Run the reference ourselves on
the target; upstream headline rates are not our measurements.

## Coverage observed on 2026-10-04

Default-branch HEAD resolved with `git ls-remote` to
[`609ca419abecebdc5a059498a613680bd3aa847f`](https://github.com/ashhart/TensorFold/tree/609ca419abecebdc5a059498a613680bd3aa847f),
whose [package version](https://github.com/ashhart/TensorFold/blob/609ca419abecebdc5a059498a613680bd3aa847f/src/tensorfold/__init__.py)
is **0.6.5**. Its [README](https://github.com/ashhart/TensorFold/blob/609ca419abecebdc5a059498a613680bd3aa847f/README.md)
declares the following coverage. These are reference candidates, not
llmpalooza qualification results or proof that our approved checkpoints match.
Format-specific topology limits come from the pinned
[27B recipe](https://github.com/ashhart/TensorFold/blob/609ca419abecebdc5a059498a613680bd3aa847f/docs/recipes/qwen3.8-27b.md)
and [Flash Next recipe](https://github.com/ashhart/TensorFold/blob/609ca419abecebdc5a059498a613680bd3aa847f/docs/recipes/qwen3.8-flash-next.md).

| Model | Declared CUDA formats/topology | Comparison limits at this observation |
| --- | --- | --- |
| Qwen3.8-27B | MLX affine on one/two ranks; NVFP4 and experimental EXL3 on one GPU | Continuous batching available; verify the exact export and EXL3 layout |
| Qwen3.8 Flash Next | MLX affine on one/two ranks; NVFP4/FP8 exports and experimental EXL3 on one GPU | Continuous batching available; match dense-layer precision and KV dtype |
| Nemotron 3.5 Lightning 30B-A3B | MLX affine; one/two ranks | CUDA requests serialize; this does not imply support for Nemotron 3 Super |
| GLM-5.3 Flash | MLX affine, experimental EXL3/TR3; two ranks | CUDA requests serialize; verify M4's exact format and checkpoint |

Gemma 4 26B-A4B, DeepSeek V4 Flash and Ternary Bonsai2 appear as
**MLX-backend** models at this pin. That is not a CUDA GB10 comparator;
retain their applicable GPU references and check again at their tasks.
DeepSeek v4.1 Flash's M4 reference is likewise resolved at its own task.
The historical [TensorFold assessment](tensorfold-assessment.md) and
[M4 references](m4-references.md) retain their original pins and results;
they do not override this refresh policy.

## Flare

[Flare](flare-assessment.md#as-a-comparator) (NVIDIA, reviewed at `e7b8c01`,
2026-10-20) is a same-checkpoint comparator on the exact revisions its
recipes hash-pin. Those revisions are archived and served by llmpalooza
too (plan.md, M3.5's Flare comparator item):

- on one Spark (M3.5): Qwen3.8 Flash Next CSF-QAD, Qwen3.8-27B NVFP4 and Nemotron 3.5 Bolt;
- on two Sparks (M4): GLM-5.3 Flash CSF-QAD and DeepSeek V4 Flash lossless-CSF.

A pin that is also the FP4-Local weights doubles as that import's reference.

Pin and freeze it for matched runs like TensorFold. State or match its
default quality trades: FP8 E4M3 KV with unit descales, and 4-bit prefill
activations on GLM. It needs a PyTorch/FlashInfer preparation environment
on the Spark, and preparation is long (the ten-minute rule applies).
