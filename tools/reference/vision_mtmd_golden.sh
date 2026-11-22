#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Slice P3a's vision goldens (vision_mtmd_golden.py) from llama.cpp mtmd, on a
# Spark under `spark-job --gpu`. Every reference run is offline: --network
# none, read-only root, the archive and the inputs mounted read-only, the only
# writable mount the output directory (outside the repository and the archive).
#
#   vision_mtmd_golden.sh compile OUT                 llamacpp_mtmd_vision, built with the pinned
#                                                     SDK against the release's headers and libraries
#   vision_mtmd_golden.sh encode OUT TOWER NAME FA GPU  the tower's encoder rows of its encoder
#                                                     images, encoder flash attention FA
#                                                     (on|off|auto) on the GPU or not (GPU on|off)
#   vision_mtmd_golden.sh encode-all OUT TOWER NAME FA GPU  the same over the comparison
#                                                     images (compare.py)
#   vision_mtmd_golden.sh hf-encode OUT TOWER NAME [ACT] [DEVICE] [DTYPE]  transformers' tower (Gemma 4) on
#                                                     the encoder images, MLP activation ACT
#   vision_mtmd_golden.sh pack-hf OUT TOWER NAME      its golden from hf-encode run NAME
# A Gemma 4 tower's other archived mmproj: VARIANT=qat or VARIANT=google in the
# environment (encode-all and pack-encoder-all).
# A Gemma 4 tower's large-image prompt (P3a-3c): PROMPT_SET=large in the environment
# (score, pack-logits with a suffix, logits-variance).
#   vision_mtmd_golden.sh score OUT TOWER NAME FA TB [EFA]  the tower's two-image prompt scored,
#                                                     text flash attention FA, text decodes of TB,
#                                                     encoder flash attention EFA (default auto)
#   vision_mtmd_golden.sh pack-encoder OUT TOWER NAME [SUFFIX]  the encoder golden from run NAME
#   vision_mtmd_golden.sh pack-encoder-all OUT TOWER NAME [SUFFIX]  the same over encode-all's images
#   vision_mtmd_golden.sh pack-logits OUT TOWER NAME  the logits golden from run NAME
#   vision_mtmd_golden.sh encoder-variance OUT TOWER REF NAME...
#   vision_mtmd_golden.sh logits-variance OUT TOWER REF NAME...
#
# Copy OUT/golden/<tower>-encoder/* into docs/experiments/m35-p3a-<tower>-encoder/golden/,
# OUT/golden/<tower>-logits/* into docs/experiments/m35-p3a-<tower>-logits/golden/ and
# OUT/variance/<tower>-*.json into its variance/.
set -euo pipefail
umask 022
mode="${1:?mode}" out="$(realpath -m "${2:?OUT}")"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inputs="$repo/docs/experiments/m35-p3a-vision/inputs"
inputs_repo_dir="docs/experiments/m35-p3a-vision/inputs"
archive=/mnt/llm/checkpoints/hf
ll_image="llmp-llamacpp-reference:20261103@sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_id="sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b"
ll_pin="llama.cpp v0.6.0 d81235049384534c167caea52b85a694f6103d14 (b11429)"
ll_commit=d81235049384534c167caea52b85a694f6103d14
source_sha=6b58785f0a82898f4c3442417ff962e2d4b231b1bee5d033902ad90b27901e14
source_tar="$HOME/.cache/llmp/downloads/$source_sha/llama.cpp-$ll_commit.tar.gz"
scratch="$HOME/.local/share/llmp/llama-reference-v060"
sdk="$HOME/.local/share/llmp/sdk/aarch64-c09daba6ac31edee"
near_tie=0.05

tower() {
  case "$1" in
    gemma3)
      ckpt_repo="ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c"
      model=gemma-3-4b-it-qat-Q4_0.gguf mmproj=mmproj-model-f16-4B.gguf
      placeholder='<image_soft_token>'
      encoder_images=(photo.jpg tall.png) encoder_names=(photo tall)
      compare_images=(photo.jpg tall.png shapes.png) compare_names=(photo tall shapes)
      prompt=two-images.txt prompt_images=(shapes.png photo.jpg)
      ;;
    gemma4-26|gemma4-31)
      # Slice P3a-3: Gemma 4's gemma4v towers (dynamic resolution: each
      # image's own token grid), with the served text GGUFs. The Hugging
      # Face release beside each (hf_repo) holds the same tower's weights
      # for the second reference (vision_hf_gemma4_golden.py).
      if [[ "$1" == gemma4-26 ]]; then
        ckpt_repo="unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841"
        model=gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
        hf_repo="google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
      else
        ckpt_repo="unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec"
        model=gemma-4-31B-it-UD-Q4_K_XL.gguf
        hf_repo="google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475"
      fi
      mmproj=mmproj-BF16.gguf
      # Another archived mmproj of the tower (VARIANT: qat or google), for
      # its own encoder golden.
      case "${VARIANT:-}" in
        "") ;;
        qat)
          # Its transformers reference: the QAT release's BF16 weights
          # (the same tower as the QAT and Google mmprojs).
          if [[ "$1" == gemma4-26 ]]; then
            ckpt_repo="unsloth/gemma-4-26B-A4B-it-qat-GGUF@7b92b5b28818151e8669af2e45e88d6086f490dd"
            hf_repo="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized@f1e06dc520982d9b9edd76859fdb7ab209449949"
          else
            ckpt_repo="unsloth/gemma-4-31B-it-qat-GGUF@43cc1aeb31adf47ec06a854507ce552cd9862e6f"
            hf_repo="google/gemma-4-31B-it-qat-q4_0-unquantized@1e4d8beecacb8b7590c1d8bedd7335f687bf311f"
          fi
          ;;
        google)
          if [[ "$1" == gemma4-26 ]]; then
            ckpt_repo="google/gemma-4-26B-A4B-it-qat-q4_0-gguf@d1c082be9cf3c8a514acf63b8761f4b41935842e"
            mmproj=gemma-4-26B-it-mmproj.gguf
          else
            ckpt_repo="google/gemma-4-31B-it-qat-q4_0-gguf@59dde24573e7e61570dba08b18a2e1fe246955ed"
            mmproj=gemma-4-31B-it-mmproj.gguf
          fi
          ;;
        *) echo "unknown VARIANT $VARIANT" >&2; exit 2 ;;
      esac
      # The text model the harness loads beside a variant's mmproj (its
      # vocabulary and width; an encoder-only run decodes nothing): the
      # served GGUF of the tower's own repo.
      model_repo="$ckpt_repo"
      [[ -n "${VARIANT:-}" ]] && model_repo="$( [[ "$1" == gemma4-26 ]] &&
        echo unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 ||
        echo unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec )"
      placeholder='<|image|>'
      encoder_images=(photo.jpg tall.png wide.png shapes.png small.png screen1.png large.jpg)
      encoder_names=(photo tall wide shapes small screen1 large)
      compare_images=("${encoder_images[@]}") compare_names=("${encoder_names[@]}")
      prompt=three-images-gemma4.txt prompt_images=(shapes.png photo.jpg wide.png)
      # Slice P3a-3c's downstream score of a large image (PROMPT_SET=large):
      # large.jpg alone (1,064 rows), its answer teacher-forced.
      if [[ "${PROMPT_SET:-}" == large ]]; then
        prompt=large-image-gemma4.txt prompt_images=(large.jpg)
      fi
      ;;
    gemma4-e4b)
      # Slice AUDIO-3: Gemma 4 E4B's vision tower (gemma4v, clipped linears,
      # standardize false), one model.safetensors with no index. Only the
      # transformers reference (hf-encode, pack-hf) runs for it.
      ckpt_repo="unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3"
      model=gemma-4-E4B-it-Q8_0.gguf mmproj=mmproj-BF16.gguf
      hf_repo="google/gemma-4-E4B-it@ee0ef6023621cff504d758262d4e04895a5af4a2"
      placeholder='<|image|>'
      encoder_images=(photo.jpg tall.png wide.png shapes.png small.png screen1.png large.jpg)
      encoder_names=(photo tall wide shapes small screen1 large)
      compare_images=("${encoder_images[@]}") compare_names=("${encoder_names[@]}")
      prompt=three-images-gemma4.txt prompt_images=(shapes.png photo.jpg wide.png)
      ;;
    *) echo "unknown tower $1" >&2; exit 2 ;;
  esac
  ckpt="$archive/$ckpt_repo"
  model_ckpt="$archive/${model_repo:-$ckpt_repo}"
}

reference() {
  local run_dir="$1"; shift
  mkdir -p "$run_dir"
  sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp --shm-size 4g --gpus all \
    -v "$model_ckpt:/model:ro" -v "$ckpt:/mmproj:ro" -v "$inputs:/inputs:ro" \
    -v "$out/bin:/bin-llmp:ro" -v "$run_dir:/out" --env LD_LIBRARY_PATH=/app \
    --entrypoint /bin-llmp/llamacpp_mtmd_vision "$ll_id" \
    --model "/model/$model" --mmproj "/mmproj/$mmproj" --out-dir /out "$@" \
    > "$run_dir/settings.json"
  tail -n 1 "$run_dir/settings.json"
}

case "$mode" in
  compile)
    mkdir -p "$out/bin" "$out/headers"
    echo "$source_sha  $source_tar" | sha256sum -c -
    tar -xzf "$source_tar" -C "$out/headers" --strip-components=3 \
      "llama.cpp-$ll_commit/tools/mtmd/mtmd.h" "llama.cpp-$ll_commit/tools/mtmd/mtmd-helper.h"
    "$sdk/bin/clang++" --target=aarch64-linux-gnu -march=armv8-a \
      --gcc-install-dir="$sdk/gcc/aarch64-linux-gnu/lib/gcc/aarch64-linux-gnu/16" \
      -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc \
      -I"$scratch/headers/include" -I"$scratch/headers/ggml/include" -I"$out/headers" \
      "$here/llamacpp_mtmd_vision.cc" \
      -L"$scratch/image-closure1/lib" -Wl,-rpath,/app -Wl,--allow-shlib-undefined \
      -lmtmd -lllama -lggml -lggml-base -o "$out/bin/llamacpp_mtmd_vision"
    sha256sum "$here/llamacpp_mtmd_vision.cc" "$out/headers/mtmd.h" "$out/headers/mtmd-helper.h" \
      "$out/bin/llamacpp_mtmd_vision" | tee "$out/bin/binaries.sha256"
    ;;
  encode)
    tower "${3:?TOWER}"; name="${4:?NAME}" fa="${5:?FA}" gpu="${6:?GPU}"
    args=()
    for image in "${encoder_images[@]}"; do args+=(--image "/inputs/$image"); done
    reference "$out/runs/$3/$name" "${args[@]}" --encoder-flash-attn "$fa" --encoder-gpu "$gpu"
    ;;
  encode-all)
    # The comparison set (compare.py): every image the native test checks.
    # COMPARE_FIRST=N: only the first N comparison images (the CPU
    # backend's run: the largest images take it past a job's limit).
    tower "${3:?TOWER}"; name="${4:?NAME}" fa="${5:?FA}" gpu="${6:?GPU}"
    args=()
    images=("${compare_images[@]}")
    [[ -n "${COMPARE_FIRST:-}" ]] && images=("${compare_images[@]:0:$COMPARE_FIRST}")
    for image in "${images[@]}"; do args+=(--image "/inputs/$image"); done
    reference "$out/runs/$3/$name" "${args[@]}" --encoder-flash-attn "$fa" --encoder-gpu "$gpu"
    ;;
  hf-encode)
    # The second reference (slice P3a-3): transformers' Gemma 4 vision tower
    # on the Hugging Face release's weights, the encoder images fitted as
    # mtmd fits them; ACT overrides the MLP's activation (checkpoint: the
    # release's own), DEVICE cuda or cpu.
    # DTYPE (float32 or bfloat16) the tower's precision; every run writes
    # the fitted pixels it fed (pixels.<i>.u8, packed by pack-hf).
    tower "${3:?TOWER}"; name="${4:?NAME}" act="${5:-checkpoint}" device="${6:-cuda}"
    dtype="${7:-float32}"
    hf_id="sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b"
    run_dir="$out/runs/$3/$name"
    mkdir -p "$run_dir"
    act_args=()
    [[ "$act" != checkpoint ]] && act_args=(--activation "$act")
    gpus=()
    [[ "$device" == cuda ]] && gpus=(--gpus all)
    args=()
    for image in "${encoder_images[@]}"; do args+=("/inputs/$image"); done
    sudo -n docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
      --tmpfs /tmp:rw,exec,size=8g -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 --shm-size 4g \
      "${gpus[@]}" -v "$archive/$hf_repo:/hf:ro" -v "$inputs:/inputs:ro" -v "$here:/gen:ro" \
      -v "$run_dir:/out" --entrypoint python3 "$hf_id" -I -B /gen/vision_hf_gemma4_golden.py \
      encode --model-dir /hf --out-dir /out --device "$device" --dtype "$dtype" --write-pixels \
      --image "${args[@]}" "${act_args[@]}" > "$run_dir/settings.log"
    tail -n 1 "$run_dir/settings.log"
    ;;
  score)
    tower "${3:?TOWER}"; name="${4:?NAME}" fa="${5:?FA}" tb="${6:?TB}" efa="${7:-auto}"
    args=()
    for image in "${prompt_images[@]}"; do args+=(--image "/inputs/$image"); done
    reference "$out/runs/$3/$name" "${args[@]}" --prompt "/inputs/$prompt" \
      --placeholder "$placeholder" --top-k 32 --text-batch "$tb" --flash-attn "$fa" \
      --encoder-flash-attn "$efa"
    ;;
  pack-encoder|pack-encoder-all|pack-logits)
    # An optional suffix names a later gate's golden (OUT/golden/<tower>-<kind><suffix>).
    tower "${3:?TOWER}"; name="${4:?NAME}" suffix="${5:-}"
    if [[ "$mode" == pack-encoder-all ]]; then
      encoder_images=("${compare_images[@]}") encoder_names=("${compare_names[@]}")
      mode=pack-encoder
    fi
    run_dir="$out/runs/$3/$name"
    golden_dir="$out/golden/$3-${mode#pack-}$suffix"
    mkdir -p "$golden_dir"
    # A variant's rows depend on its mmproj alone (the text model the
    # harness loads beside it is the served one, decoding nothing).
    files=("$model" "$mmproj")
    [[ -n "${VARIANT:-}" ]] && files=("$mmproj")
    common=(--repo "$ckpt_repo" --files "${files[@]}" --hf-root "$archive"
            --run "$run_dir" --settings "$run_dir/settings.json" --inputs-dir "$inputs"
            --inputs-repo-dir "$inputs_repo_dir" --out-dir "$golden_dir" --image "$ll_image"
            --source-pin "$ll_pin"
            --binary-sha256 "$(sha256sum "$out/bin/llamacpp_mtmd_vision" | cut -d' ' -f1)")
    if [[ "$mode" == pack-encoder ]]; then
      python3 -I -B "$here/vision_mtmd_golden.py" pack-encoder "${common[@]}" \
        --golden "$3${VARIANT:+-$VARIANT}_encoder.safetensors" --input "${encoder_images[@]}" \
        --name "${encoder_names[@]}" \
        --command "tools/reference/vision_mtmd_golden.sh pack-encoder OUT $3 $name (after: encode OUT $3 $name ...)"
    else
      python3 -I -B "$here/vision_mtmd_golden.py" pack-logits "${common[@]}" \
        --golden "$3_logits.safetensors" --input "${prompt_images[@]}" --prompt "$inputs/$prompt" \
        --command "tools/reference/vision_mtmd_golden.sh pack-logits OUT $3 $name (after: score OUT $3 $name ...)"
    fi
    ;;
  pack-hf)
    # The second reference's golden (slice P3a-3) from hf-encode run NAME.
    tower "${3:?TOWER}"; name="${4:?NAME}"
    run_dir="$out/runs/$3/$name"
    golden_dir="$out/golden/$3-$name"
    mkdir -p "$golden_dir"
    hf_dir="$archive/$hf_repo"
    if [[ -f "$hf_dir/model.safetensors.index.json" ]]; then
      mapfile -t hf_files < <(python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["weight_map"]; print("\n".join(sorted({v for k,v in m.items() if k.startswith(("model.vision_tower.","model.embed_vision."))})))' "$hf_dir/model.safetensors.index.json")
      hf_files=(model.safetensors.index.json "${hf_files[@]}")
    else
      hf_files=(model.safetensors)  # a release in one file, no index
    fi
    python3 -I -B "$here/vision_mtmd_golden.py" pack-encoder --repo "$hf_repo" \
      --files config.json "${hf_files[@]}" --hf-root "$archive" \
      --run "$run_dir" --settings "$run_dir/settings.json" --inputs-dir "$inputs" \
      --inputs-repo-dir "$inputs_repo_dir" --out-dir "$golden_dir" \
      --image "llmp-hf-reference:20261103@sha256:0b06d0aea8ce6b6e05d62c34bf6c2e501cba541faa0952d522b75909fa8dc56b" \
      --source-pin "transformers (llmp-hf-reference:20261103): models/gemma4 Gemma4VisionModel, Gemma4MultimodalEmbedder" \
      --binary-sha256 "$(sha256sum "$here/vision_hf_gemma4_golden.py" | cut -d' ' -f1)" \
      --binary-source tools/reference/vision_hf_gemma4_golden.py \
      --golden "${3}_${name}_encoder.safetensors" --input "${encoder_images[@]}" \
      --name "${encoder_names[@]}" \
      --command "tools/reference/vision_mtmd_golden.sh pack-hf OUT $3 $name (after: hf-encode OUT $3 $name ...)"
    ;;
  encoder-variance|logits-variance)
    t="${3:?TOWER}"; tower "$t"; ref="${4:?REF}"
    shift 4
    mkdir -p "$out/variance"
    runs=(--run "$ref=$out/runs/$t/$ref")
    for name in "$@"; do runs+=(--run "$name=$out/runs/$t/$name"); done
    if [[ "$mode" == encoder-variance ]]; then
      python3 -I -B "$here/vision_mtmd_golden.py" encoder-variance "${runs[@]}" --reference "$ref" \
        --images "${#encoder_images[@]}" \
        --width "$(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])["n_embd"])' "$out/runs/$t/$ref/settings.json")" \
        --out "$out/variance/$t-encoder.json"
    else
      python3 -I -B "$here/vision_mtmd_golden.py" logits-variance "${runs[@]}" --reference "$ref" \
        --images "${#prompt_images[@]}" --near-tie "$near_tie" \
        --out "$out/variance/$t-logits${PROMPT_SET:+-$PROMPT_SET}.json"
    fi
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
