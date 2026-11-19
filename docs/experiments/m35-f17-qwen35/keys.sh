# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# F17's checkpoints (sourced by gate.sh and speed.sh with KEY): the archived
# revision, the artifact `llmp import` published from it (README; stable IDs
# after the 2026-11-17 reseal, D-138), the
# same-format reference engine and its arguments. ckpt_dir prints the staged
# copy when present (tools/stage-model), else the archive's directory.
key="${1:?KEY}"
model_file="" tf_family="" vllm_extra="" truth=""
case "$key" in
  q35-4b-nvfp4)
    ckpt=FreedomAISVR/Qwen3.5-4B-NVFP4-GGUF@fb9f8b9ec432e38872ec9d9707183642cf885ad6
    model_file=qwen3.5-4b-nvfp4.gguf engine=llamacpp truth=Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
    artifact=d73a66cd906c35d80bbb634ffa8a29b4e0b7f9e7c8f7ef8a2b42ece63162a519 ;;
  q38-27b-mlx)
    ckpt=TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac63274ff2eac54152031433374cb80f2f
    engine=tensorfold tf_family=qwen3_5 truth=Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 artifact=7a8d3e672130a1ed2dfeffc0074887c5c4d851b1671a5733e1afea373c5fb4d3 ;;
  q36-35b-mlx)
    ckpt=TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847
    engine=tensorfold tf_family=qwen3_5_moe truth=Qwen/Qwen3.6-35B-A3B@345d467b117d1fd5eda9b879a5988de9ae5f47a7 artifact=27d99644514f019eac01562f0c9c38b11f3c4e7b316d406911c9f575f64c5e6f ;;
  q38-27b-exl3-4)
    ckpt=turboderp/Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095
    engine=exl3 truth=Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 artifact=132ed6a07837672c1f415cbf64cb3c155f801afcbcc2cad7fbeb0f15cdf04b55 ;;
  q38-27b-exl3-3)
    ckpt=turboderp/Qwen3.8-27B-exl3@86b95530f9d365d90dd24d01a997a8de0cdf6c55
    engine=exl3 truth=Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 artifact=1eb70d532733d9bdd1f5f36ba9ff2a7023b1302b4ca907a2fc9095f307cceab8 ;;
  q38-27b-fp8)
    ckpt=Qwen/Qwen3.8-27B-FP8@017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
    engine=vllm truth=Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 artifact=d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744 ;;
  q38-27b-nvfp4)
    ckpt=nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80
    engine=vllm truth=Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0 artifact=16271518fbee003a58da5fa316ba83d44358af29b8b1f87d864b19d02a397532 ;;
  *) echo "unknown key $key" >&2; exit 2 ;;
esac
# A gate's other arm may name another import of the key (FP8P's main arm
# reads the artifact main's runtime parses).
artifact="${F17_ARTIFACT:-$artifact}"
ckpt_dir() {
  local repo="${ckpt%@*}" rev="${ckpt#*@}"
  local staged="$HOME/.local/share/llmp/models/$repo@${rev:0:8}"
  if [[ -f "$staged/llmp-archive.json" || -f "$staged/manifest.json" ]]; then echo "$staged"
  else echo "/mnt/llm/checkpoints/hf/$ckpt"; fi
}
