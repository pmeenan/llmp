# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Chat templates (M3; D-067 as amended 2026-10-02): native family renderers
# for DeepSeek V4, Qwen3.8, Gemma 3 and 4, and Qwen-Image's prompt, chosen by
# template hash or by probe equivalence, with each model's stop tokens; the
# bounded Jinja-subset interpreter that renders any other template; and JSON
# written as Python's json.dumps writes it, as templates print tools and
# arguments.
# The model layer (docs/architecture.md#layers-and-dependency-rules), after
# the tokenizer.
set(kokoro_lexicon_cc "${CMAKE_CURRENT_BINARY_DIR}/kokoro_g2p_data.cc")
add_custom_command(
  OUTPUT "${kokoro_lexicon_cc}"
  COMMAND python3 "${PROJECT_SOURCE_DIR}/tools/gen-kokoro-lexicon"
          --tsv-us "${CMAKE_CURRENT_SOURCE_DIR}/kokoro_g2p_us.tsv"
          --tsv-gb "${CMAKE_CURRENT_SOURCE_DIR}/kokoro_g2p_gb.tsv"
          --output "${kokoro_lexicon_cc}"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/gen-kokoro-lexicon"
          "${CMAKE_CURRENT_SOURCE_DIR}/kokoro_g2p_us.tsv"
          "${CMAKE_CURRENT_SOURCE_DIR}/kokoro_g2p_gb.tsv"
  COMMENT "Generating Kokoro English IPA lexicon tables"
  VERBATIM)
add_library(llmp_chat STATIC chat.cc deepseek_v4.cc fim.cc gemma.cc jinja_eval.cc jinja_parse.cc jinja_vars.cc
                               audio.cc document_intake.cc image_decode.cc image_preprocess.cc jinja_value.cc kokoro_g2p.cc "${kokoro_lexicon_cc}" media_intake.cc media_sniff.cc mistral.cc mp4_encode.cc muse_glimmer.cc pycase.cc pyjson.cc qwen.cc speech_prompt.cc template.cc tool_calls.cc tool_sampling.cc video_sample.cc)
target_include_directories(llmp_chat PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(llmp_chat PUBLIC llmp_json llmp_tokenizer PRIVATE llmp_base
                      llmp_stb_image llmp_libjpeg llmp_warnings)
# MediaIn: FFmpeg's decoders when the media module is built (D-080, linked
# dynamically: LGPL-2.1-or-later), else the core profile's refusals.
if(TARGET llmp_ffmpeg)
  target_sources(llmp_chat PRIVATE media_decode_ffmpeg.cc)
  target_link_libraries(llmp_chat PRIVATE llmp_ffmpeg)
  # Like cuBLAS (src/runtime/CMakeLists.txt), the libraries live in lib/llmp
  # two levels above every executable that links them: /usr/lib/llmp when
  # packaged (beside /usr/libexec/llmp/llmp-runtime), and here
  # build/<preset>/lib/llmp, links to the component's installed libraries.
  # The `llmp` command decodes no media (it links --as-needed, so it
  # names none of them) and carries no run path.
  target_link_options(llmp_chat INTERFACE
      "$<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,llmp>>:LINKER:--enable-new-dtags,-rpath,$<IF:$<STREQUAL:$<TARGET_PROPERTY:NAME>,llmp-runtime>,$ORIGIN/../../lib/llmp,$ORIGIN/../../lib/llmp:$ORIGIN/../lib/llmp>>")
  get_target_property(ffmpeg_libdir llmp_ffmpeg LLMP_FFMPEG_LIBDIR)
  get_target_property(ffmpeg_sonames llmp_ffmpeg LLMP_FFMPEG_SONAMES)
  file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/lib/llmp")
  file(RELATIVE_PATH ffmpeg_rel "${PROJECT_BINARY_DIR}/lib/llmp" "${ffmpeg_libdir}")
  foreach(soname IN LISTS ffmpeg_sonames)
    file(CREATE_LINK "${ffmpeg_rel}/${soname}" "${PROJECT_BINARY_DIR}/lib/llmp/${soname}" SYMBOLIC)
  endforeach()
  set_property(GLOBAL PROPERTY LLMP_FFMPEG_SONAMES "${ffmpeg_sonames}")
else()
  target_sources(llmp_chat PRIVATE media_decode_none.cc)
endif()
