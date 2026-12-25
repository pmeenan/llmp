# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Llmpalooza (D-010, D-011, D-057, D-058, D-059, D-060, D-062, D-066). Configure through
# a preset in CMakePresets.json, which selects a toolchain file in
# cmake/toolchains/; `mise run build` does that with the pinned SDK. Third-party
# sources come prepared from third_party/sources.lock.json (`mise run prepare`).
cmake_minimum_required(VERSION 4.4.3)
if(NOT CMAKE_VERSION VERSION_EQUAL "4.4.3")
  message(FATAL_ERROR "llmpalooza builds with the SDK's CMake 4.4.3 (D-058), not ${CMAKE_VERSION}. "
                      "Use `mise run build`, or run $LLMP_SDK/bin/cmake.")
endif()

# The next release's version (D-062). Builds report it with their distance
# from the last release tag (cmake/LlmpVersion.cmake); the first commit
# after a release raises it.
project(llmp VERSION 0.2.0 LANGUAGES CXX)

if(NOT LLMP_PROFILE)
  message(FATAL_ERROR "Configure with a preset from CMakePresets.json (`mise run build` does); "
                      "its toolchain file in cmake/toolchains/ selects the SDK's compilers.")
endif()
# A change to the SDK's inputs reruns configure, which then checks the SDK again.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${LLMP_SDK_INPUT_FILES})
message(STATUS "llmpalooza profile ${LLMP_PROFILE}, SDK ${LLMP_SDK_IDENTITY}, CUDA ${LLMP_CUDA}")
include(cmake/LlmpVersion.cmake)

# The compiler cache (cmake/toolchains/sdk.cmake; docs/workflow-reference.md, "Compiler
# cache"): every C, C++ and CUDA compile goes through its launcher. Debug
# information names the compile's directory "." (ccache already passes paths
# inside the tree relative to it), so an object holds no path of the tree it
# was compiled in, and trees of the same sources share entries.
# NVCC forwards the flag to its host compiler, where ccache also reads it.
if(LLMP_COMPILER_LAUNCHER)
  foreach(_llmp_lang IN ITEMS C CXX CUDA)
    set(CMAKE_${_llmp_lang}_COMPILER_LAUNCHER "${LLMP_COMPILER_LAUNCHER}")
  endforeach()
  add_compile_options(-fdebug-compilation-dir=.)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Llmpalooza uses no C++ modules; skip the dependency scan CMake adds for C++20
# and later (D-059).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Executables link their runtimes statically and need no RPATH (D-060), and
# nothing builds a shared library (D-064).
set(CMAKE_SKIP_RPATH ON)
set(BUILD_SHARED_LIBS OFF)

# No exceptions anywhere in the build, tests and third-party code included
# (D-066).
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>")

# Precompiled C++ standard-library headers for large C++-only libraries.
# Only immutable standard headers are listed so project header edits never
# invalidate the PCH; -Xclang -fno-pch-timestamp makes Clang .pch output
# deterministic across fresh configures/worktrees so ccache hits consumers
# (with CCACHE_SLOPPINESS=pch_defines,time_macros in sdk.cmake).
option(LLMP_PCH "Use C++ precompiled headers for common standard library headers" ON)
function(llmp_add_std_pch target)
  if(LLMP_PCH)
    target_compile_options(${target} PRIVATE
      "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>>:-Xclang;-fno-pch-timestamp>")
    target_precompile_headers(${target} PRIVATE
      <algorithm> <array> <cstddef> <cstdint> <expected> <filesystem>
      <format> <functional> <map> <memory> <optional> <span>
      <string> <string_view> <unordered_map> <utility> <variant> <vector>)
  endif()
endfunction()

# libstdc++'s precondition checks (D-083): `error()` on a std::expected that
# holds a value, `*` on an empty optional, an index out of range and the
# like end the process instead of reading whatever is there. The test and
# development presets set it, `spark-native` included; only `cross`, which
# builds the package, does not. Every target in the build gets it, libraries,
# tests and third-party code alike, and every language (NVCC passes it to
# both of its passes): an inline function compiled both with and without it
# would leave the linker to keep either copy.
option(LLMP_LIBSTDCXX_ASSERTIONS "Build with _GLIBCXX_ASSERTIONS (D-083)" OFF)
if(LLMP_LIBSTDCXX_ASSERTIONS)
  message(STATUS "libstdc++ assertions: on")
  add_compile_definitions(_GLIBCXX_ASSERTIONS)
endif()

if(LLMP_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 23)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-exceptions>")
  if(NOT _LLMP_CUDA_THREADS_MIGRATED)
    # Build directories configured before LLMP_CUDA_THREADS moved from
    # CMAKE_CUDA_FLAGS_INIT to add_compile_options() cached `--threads <N>` in
    # CMAKE_CUDA_FLAGS. Strip that legacy standalone flag once on upgrade using
    # quote-aware token scanning so quoted compiler definitions (e.g.
    # `-DFOO="nvcc --threads 3 -O2"`) and all other flags stay verbatim.
    function(_llmp_strip_legacy_cuda_threads _in_flags _out_flags _out_removed)
      string(LENGTH "${_in_flags}" _len)
      set(_i 0)
      set(_out "")
      set(_pending_threads "")
      set(_removed FALSE)
      while(_i LESS _len)
        string(SUBSTRING "${_in_flags}" ${_i} 1 _ch)
        while(_i LESS _len AND ("${_ch}" STREQUAL " " OR "${_ch}" STREQUAL "\t"))
          math(EXPR _i "${_i} + 1")
          if(_i LESS _len)
            string(SUBSTRING "${_in_flags}" ${_i} 1 _ch)
          endif()
        endwhile()
        if(NOT _i LESS _len)
          break()
        endif()
        set(_tok_start ${_i})
        set(_quote "")
        while(_i LESS _len)
          string(SUBSTRING "${_in_flags}" ${_i} 1 _ch)
          if("${_quote}" STREQUAL "")
            if("${_ch}" STREQUAL " " OR "${_ch}" STREQUAL "\t")
              break()
            elseif("${_ch}" STREQUAL "\\")
              math(EXPR _next "${_i} + 1")
              if(_next LESS _len)
                math(EXPR _i "${_i} + 2")
              else()
                math(EXPR _i "${_i} + 1")
              endif()
            elseif("${_ch}" STREQUAL "\"" OR "${_ch}" STREQUAL "'")
              set(_quote "${_ch}")
              math(EXPR _i "${_i} + 1")
            else()
              math(EXPR _i "${_i} + 1")
            endif()
          elseif("${_quote}" STREQUAL "\"")
            if("${_ch}" STREQUAL "\\")
              math(EXPR _next "${_i} + 1")
              if(_next LESS _len)
                math(EXPR _i "${_i} + 2")
              else()
                math(EXPR _i "${_i} + 1")
              endif()
            elseif("${_ch}" STREQUAL "\"")
              set(_quote "")
              math(EXPR _i "${_i} + 1")
            else()
              math(EXPR _i "${_i} + 1")
            endif()
          else()
            if("${_ch}" STREQUAL "'")
              set(_quote "")
            endif()
            math(EXPR _i "${_i} + 1")
          endif()
        endwhile()
        math(EXPR _tok_len "${_i} - ${_tok_start}")
        string(SUBSTRING "${_in_flags}" ${_tok_start} ${_tok_len} _tok)
        if(NOT "${_pending_threads}" STREQUAL "")
          if("${_tok}" MATCHES "^[0-9]+$")
            set(_pending_threads "")
            set(_removed TRUE)
            continue()
          else()
            if(NOT "${_out}" STREQUAL "")
              string(APPEND _out " ")
            endif()
            string(APPEND _out "${_pending_threads}")
            set(_pending_threads "")
          endif()
        endif()
        if("${_tok}" MATCHES "^--threads=[0-9]+$")
          set(_removed TRUE)
        elseif("${_tok}" STREQUAL "--threads")
          set(_pending_threads "${_tok}")
        else()
          if(NOT "${_out}" STREQUAL "")
            string(APPEND _out " ")
          endif()
          string(APPEND _out "${_tok}")
        endif()
      endwhile()
      if(NOT "${_pending_threads}" STREQUAL "")
        if(NOT "${_out}" STREQUAL "")
          string(APPEND _out " ")
        endif()
        string(APPEND _out "${_pending_threads}")
      endif()
      set(${_out_flags} "${_out}" PARENT_SCOPE)
      set(${_out_removed} ${_removed} PARENT_SCOPE)
    endfunction()

    _llmp_strip_legacy_cuda_threads("${CMAKE_CUDA_FLAGS}" _llmp_cuda_flags _llmp_cuda_threads_removed)
    if(_llmp_cuda_threads_removed)
      set(CMAKE_CUDA_FLAGS "${_llmp_cuda_flags}" CACHE STRING "Flags used by the CUDA compiler during all build types." FORCE)
    endif()
    set(_LLMP_CUDA_THREADS_MIGRATED ON CACHE INTERNAL "Migrated legacy --threads flag out of CMAKE_CUDA_FLAGS.")
  endif()
  if(NOT LLMP_CUDA_THREADS STREQUAL "" AND NOT LLMP_CUDA_THREADS STREQUAL "1")
    if(NOT LLMP_CUDA_THREADS MATCHES "^[0-9]+$")
      message(FATAL_ERROR "LLMP_CUDA_THREADS is '${LLMP_CUDA_THREADS}': use a non-negative integer (0 = all cores) or empty.")
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--threads ${LLMP_CUDA_THREADS}>")
  endif()
  # The host compiler script's path names its content (sdk.cmake), but CMake
  # keeps the one it identified first: a changed script, or a removed
  # ~/.cache/llmp/toolchain, needs a fresh configure. tools/build reads the
  # marker and configures afresh by itself.
  if(NOT CMAKE_CUDA_HOST_COMPILER STREQUAL LLMP_CUDA_HOST_COMPILER
     OR NOT EXISTS "${CMAKE_CUDA_HOST_COMPILER}")
    file(WRITE "${CMAKE_BINARY_DIR}/toolchain/needs-fresh" "${LLMP_CUDA_HOST_COMPILER}\n")
    message(FATAL_ERROR "This build directory's CUDA host compiler is ${CMAKE_CUDA_HOST_COMPILER}, but the "
                        "toolchain now gives ${LLMP_CUDA_HOST_COMPILER}: configure afresh "
                        "(`mise run build -- --fresh <preset>`).")
  endif()
  file(REMOVE "${CMAKE_BINARY_DIR}/toolchain/needs-fresh")
endif()

# Sanitizer builds for D-061's check tiers (the `*-asan` and `*-tsan`
# presets): every target, tests and third-party code included, C (GGML's
# base sources) as well as C++ and CUDA, is instrumented. A UBSan report
# ends the process as an ASan one does; the test presets make
# ThreadSanitizer's do so too. NVCC splits -Xcompiler
# values at commas, so each sanitizer gets its own flag.
set(LLMP_SANITIZE "" CACHE STRING "Sanitizers to build with (D-061): address;undefined, thread, or empty")
set(_llmp_sanitizers address undefined thread)
foreach(_llmp_sanitizer IN LISTS LLMP_SANITIZE)
  if(NOT _llmp_sanitizer IN_LIST _llmp_sanitizers)
    message(FATAL_ERROR "LLMP_SANITIZE names ${_llmp_sanitizer}; it takes ${_llmp_sanitizers}")
  endif()
endforeach()
if("thread" IN_LIST LLMP_SANITIZE AND "address" IN_LIST LLMP_SANITIZE)
  message(FATAL_ERROR "LLMP_SANITIZE cannot combine thread with address")
endif()
foreach(_llmp_sanitizer IN LISTS LLMP_SANITIZE)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=${_llmp_sanitizer}>"
                      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fsanitize=${_llmp_sanitizer}>")
  add_link_options("-fsanitize=${_llmp_sanitizer}")
endforeach()
if(LLMP_SANITIZE)
  message(STATUS "Sanitizers: ${LLMP_SANITIZE}")
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fno-sanitize-recover=all;-fno-omit-frame-pointer>"
                      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-sanitize-recover=all,-fno-omit-frame-pointer>")
endif()

# Compiler and linker hardening for untrusted media decoding (llmp-pdf and its
# third-party decoders: PDFium, FreeType, OpenJPEG, libjpeg-turbo, lcms2,
# dav1d, stb) and the serving runtime/CLI (llmp-runtime, llmp). Applied before
# llmp_sources_add() so every C/C++ third-party and product target gets them.
# _FORTIFY_SOURCE requires optimization (skipped in Debug) and is omitted under
# sanitizers to avoid conflicts with sanitizer libc interceptors.
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fstack-protector-strong>")
if(NOT LLMP_SANITIZE)
  add_compile_options(
    "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<NOT:$<CONFIG:Debug>>>:SHELL:-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2>")
endif()
string(REGEX MATCH "^[^-]+" _llmp_harden_arch "${LLMP_TARGET_TRIPLE}")
if(_llmp_harden_arch STREQUAL "x86_64")
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fcf-protection=full>")
elseif(_llmp_harden_arch STREQUAL "aarch64")
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-mbranch-protection=standard>")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_link_options("LINKER:-z,relro,-z,now")
  if(LLMP_CUDA AND _llmp_harden_arch STREQUAL "aarch64")
    # Universal CUDA images can exceed the signed displacement of Clang's
    # relative lookup tables. Keep the payload ahead of host constants.
    add_link_options("LINKER:-T,${PROJECT_SOURCE_DIR}/cmake/cuda-fatbin.ld")
  endif()
endif()

# The debug-build invariant pass (M3.5 V1, base/invariant.h): modules audit
# their accounting at step boundaries. AUTO (the default) decides on every
# configure, so adding a sanitizer or switching to Debug in an existing
# build directory turns it on without --fresh: on with LLMP_SANITIZE (the
# sanitizer tiers) or in Debug, off otherwise. ON or OFF forces it.
set(LLMP_INVARIANT_CHECKS "AUTO" CACHE STRING
    "The step-boundary invariant pass: AUTO (on with LLMP_SANITIZE or in Debug), ON or OFF")
set_property(CACHE LLMP_INVARIANT_CHECKS PROPERTY STRINGS AUTO ON OFF)
if(LLMP_INVARIANT_CHECKS STREQUAL "AUTO")
  if(LLMP_SANITIZE OR CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(_llmp_invariants ON)
  else()
    set(_llmp_invariants OFF)
  endif()
elseif(LLMP_INVARIANT_CHECKS)
  set(_llmp_invariants ON)
else()
  set(_llmp_invariants OFF)
endif()
if(_llmp_invariants)
  message(STATUS "Invariant pass: on")
  add_compile_definitions(LLMP_INVARIANT_CHECKS=1)
endif()

# A build directory keeps the compilers and initial flags of its first
# configure, whatever the toolchain file now says. If LLMP_SDK names another
# SDK than that one, the two would mix: require a fresh configure.
set(_llmp_compilers CXX "${LLMP_SDK}/bin/clang++")
if(LLMP_CUDA)
  list(APPEND _llmp_compilers CUDA "${LLMP_SDK}/cuda/bin/nvcc")
endif()
while(_llmp_compilers)
  list(POP_FRONT _llmp_compilers _llmp_lang _llmp_want)
  cmake_path(NORMAL_PATH _llmp_want)
  cmake_path(SET _llmp_have NORMALIZE "${CMAKE_${_llmp_lang}_COMPILER}")
  if(NOT _llmp_have STREQUAL _llmp_want)
    message(FATAL_ERROR
      "${PROJECT_BINARY_DIR} was first configured with ${_llmp_have}, not the SDK at ${LLMP_SDK}. "
      "Configure it afresh: `mise run build -- --fresh <preset>`, or add --fresh to `cmake --preset`.")
  endif()
endwhile()

# D-059's warnings, for llmpalooza's own targets only (link this to each one);
# third-party code keeps its own warning settings. NVCC's host pass sees its
# generated line markers and CUDA's own headers as ordinary source, so it
# goes without -Wold-style-cast and allows GNU line markers, and allows the
# long string literal that holds the device code in NVCC's generated stub.
add_library(llmp_warnings INTERFACE)
target_compile_options(llmp_warnings INTERFACE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wshadow;-Wconversion;-Wsign-conversion;-Wnon-virtual-dtor;-Wold-style-cast;-Wimplicit-fallthrough;-Werror>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcompiler=-Wall,-Wextra,-Wpedantic,-Wno-gnu-line-marker,-Wno-overlength-strings,-Wshadow,-Wconversion,-Wsign-conversion,-Wnon-virtual-dtor,-Wimplicit-fallthrough,-Werror>")

# Marks a test executable: in a cross build, CTest runs it under qemu-user,
# or on a Spark over SSH once deployed (tools/run-target, `mise run test`).
# Only tests get this runner; a build-time tool built for the target must
# never run under emulation (D-012).
function(llmp_test_executable target)
  if(CMAKE_CROSSCOMPILING)
    set_property(TARGET ${target} PROPERTY CROSSCOMPILING_EMULATOR
      "${PROJECT_SOURCE_DIR}/tools/run-target;--build-dir;${PROJECT_BINARY_DIR};--sysroot;${CMAKE_SYSROOT};--qemu;qemu-${CMAKE_SYSTEM_PROCESSOR}-static;--")
  endif()
endfunction()

# Debug information in test and benchmark executables (TestLink, D-139). Each
# executable statically links the whole product, and its DWARF was 55% of a
# spark-native build (about 313 MB of 564 MB per binary). `strip` (default) links
# without debug sections (symbols stay, objects keep their DWARF; relink with
# `compress` or `full` to debug a test); `compress` compresses the debug
# sections at link time; `full` is the old behaviour. Product executables (src/, packaging) are never affected: this
# applies to the directories that call llmp_test_link_options().
set(LLMP_TEST_LINK_DEBUG "strip" CACHE STRING "Debug sections of test and benchmark executables: compress, strip or full")
set_property(CACHE LLMP_TEST_LINK_DEBUG PROPERTY STRINGS compress strip full)
function(llmp_test_link_options)
  if(LLMP_TEST_LINK_DEBUG STREQUAL "compress")
    add_link_options("LINKER:--compress-debug-sections=zstd")
  elseif(LLMP_TEST_LINK_DEBUG STREQUAL "strip")
    add_link_options("LINKER:--strip-debug")
  elseif(NOT LLMP_TEST_LINK_DEBUG STREQUAL "full")
    message(FATAL_ERROR "LLMP_TEST_LINK_DEBUG is '${LLMP_TEST_LINK_DEBUG}': use compress, strip or full.")
  endif()
endfunction()

# Third-party sources: the profile's closure from the source lock, checked
# against it before any of their CMake code runs (D-057). After the flags
# above, so they build under the same toolchain and without exceptions.
include(cmake/LlmpSources.cmake)
llmp_sources_add()
# Third-party CUDA libraries take the profile's GPU-agnostic (or narrowed)
# architecture lists in their own build patches (D-143): GGML's and DS4's
# LLMP_CUDA_KERNEL_ARCHITECTURES, ExLlamaV3's CMAKE_CUDA_ARCHITECTURES (0037).
if(TARGET llmp_pdfium)
  add_compile_definitions(LLMP_MODULE_PDF=1)
else()
  add_compile_definitions(LLMP_MODULE_PDF=0)
endif()
# GGML's type traits store each row decoder, declared with its block type
# (`const block_q4_0 *`), as a ggml_to_float_t taking `const void *`, so
# UBSan's -fsanitize=function refuses every call through them (ours in
# kernels/reference and the tests). Its C files carry no function-type
# prefix then, and the calls go unchecked (docs/upstream/ggml.md).
if("undefined" IN_LIST LLMP_SANITIZE AND TARGET llmp_ggml_base)
  target_compile_options(llmp_ggml_base PRIVATE "$<$<COMPILE_LANGUAGE:C>:-fno-sanitize=function>")
endif()

# A GoogleTest (with gMock) test executable (D-059), with the safe reading of
# a std::expected's error (tests/support/expected_error.h). CTest lists its tests
# when it runs them (PRE_TEST), so a cross build never runs target code at
# build time; ARGN goes to gtest_discover_tests().
# Call it again for each further TEST_FILTER of a target: a direct
# gtest_discover_tests() call turns LABELS "a\;b" into the one label "a;b",
# which `ctest -L '^a$'` never selects; through this function they split.
include(GoogleTest)
add_library(llmp_test_main STATIC tests/support/gtest_main.cc)
target_link_libraries(llmp_test_main PUBLIC GTest::gmock PRIVATE llmp_platform llmp_warnings)
function(llmp_gtest target)
  target_link_libraries(${target} PRIVATE llmp_test_main llmp_test_expected llmp_warnings)
  llmp_test_executable(${target})
  # Any test that links a kernel library reaches cuBLAS transitively; without a
  # RUNPATH, test discovery fails on a host with no system cuBLAS (the
  # workstation; found by the DGPU-catchup slice). The toolchain contract's
  # binaries link nothing of ours and must carry no RUNPATH (check_binary.cmake),
  # so tests/toolchain sets LLMP_GTEST_NO_CUBLAS_RUNPATH.
  if(TARGET llmp_cublas AND NOT LLMP_GTEST_NO_CUBLAS_RUNPATH)
    llmp_cublas_runpath(${target})
  endif()
  # Listing a cross build's tests runs each under qemu-user, which loads
  # static cuBLAS-linked binaries slowly on a busy workstation: CMake's
  # five-second default timed out (CT-2).
  gtest_discover_tests(${target} DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 120 ${ARGN})
endfunction()

# A CUDA profile's executable that links cuBLAS (D-076) finds the SDK's in
# build/<preset>/cublas (src/kernels/ggml/CMakeLists.txt) through a RUNPATH
# relative to itself, which a deployed copy of the build tree keeps.
function(llmp_cublas_runpath target)
  file(RELATIVE_PATH runtime "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/cublas")
  target_link_options(${target} PRIVATE "LINKER:--enable-new-dtags,-rpath,$ORIGIN/${runtime}")
endfunction()

# One CTest test per GoogleTest suite of `target` (its sources scanned as
# gtest_add_tests scans them), or per GROUPS entry "name=filter" in place
# of the suites its filter names; their names in `out`.
function(llmp_gtest_suites target groups out remainders_out)
  get_property(sources TARGET ${target} PROPERTY SOURCES)
  set(suites "")
  foreach(source IN LISTS sources)
    if(NOT source MATCHES "\\.(cc|cpp|cu)$")
      continue()
    endif()
    if(NOT IS_ABSOLUTE "${source}")
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(READ "${source}" contents)
    # As gtest_add_tests reads them: no brackets or semicolons to split the list of hits.
    string(REGEX REPLACE "[][;]" " " contents "${contents}")
    set(macro "(TYPED_TEST_P|TYPED_TEST|TEST_P|TEST_F|TEST)[ \t\r\n]*\\([ \t\r\n]*([A-Za-z_0-9]+)[ \t\r\n]*,")
    string(REGEX MATCHALL "(^|[^A-Za-z_0-9])${macro}" hits "${contents}")
    foreach(hit IN LISTS hits)
      string(REGEX MATCH "${macro}" hit "${hit}")
      set(kind "${CMAKE_MATCH_1}")
      set(suite "${CMAKE_MATCH_2}")
      if(suite MATCHES "^DISABLED_")
        continue()
      elseif(kind STREQUAL "TEST_P" OR kind STREQUAL "TYPED_TEST_P")
        list(APPEND suites "${suite}=*/${suite}.*")
      elseif(kind STREQUAL "TYPED_TEST")
        list(APPEND suites "${suite}=${suite}/*.*")
      else()
        list(APPEND suites "${suite}=${suite}.*")
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES suites)
  if(NOT suites)
    message(FATAL_ERROR "llmp_gtest_suites(${target}): no GoogleTest suite in its sources")
  endif()
  set(names "")
  set(covered "")
  set(remainders "")
  set(group_filters "")
  foreach(group IN LISTS groups)
    if(NOT group MATCHES "^([A-Za-z_0-9.]+)=(.+)$")
      message(FATAL_ERROR "llmp_gtest_suites(${target}): GROUPS entry ${group} is not name=filter")
    endif()
    set(name "${CMAKE_MATCH_1}")
    set(filter "${CMAKE_MATCH_2}")
    set(named FALSE)
    foreach(entry IN LISTS suites)
      string(REGEX REPLACE "=.*" "" suite "${entry}")
      if(filter MATCHES "(^|[^A-Za-z_0-9])${suite}\\.")
        list(APPEND covered "${suite}")
        set(named TRUE)
      endif()
    endforeach()
    if(NOT named)
      message(FATAL_ERROR "llmp_gtest_suites(${target}): GROUPS filter ${filter} names no suite")
    endif()
    if(filter MATCHES "-")
      message(FATAL_ERROR "llmp_gtest_suites(${target}): GROUPS filter ${filter} has a negative part")
    endif()
    list(APPEND group_filters "${filter}")
    add_test(NAME unit.${name} COMMAND ${target} --gtest_filter=${filter})
    list(APPEND names unit.${name})
  endforeach()
  foreach(entry IN LISTS suites)
    string(REGEX REPLACE "=.*" "" suite "${entry}")
    string(REGEX REPLACE "^[^=]*=" "" filter "${entry}")
    if(NOT suite IN_LIST covered)
      add_test(NAME unit.${suite} COMMAND ${target} --gtest_filter=${filter})
      list(APPEND names unit.${suite})
    else()
      # What the groups leave of the suite (a parameter added later), which
      # may be nothing: no case is ever dropped.
      string(REPLACE ";" ":" negative "${group_filters}")
      add_test(NAME unit.${suite}.others COMMAND ${target} "--gtest_filter=${filter}-${negative}")
      list(APPEND names unit.${suite}.others)
      list(APPEND remainders unit.${suite}.others)
    endif()
  endforeach()
  set(${out} ${names} PARENT_SCOPE)
  set(${remainders_out} ${remainders} PARENT_SCOPE)
endfunction()

# The `models` tests' groups (tests/unit/model_groups.json; docs/workflow-reference.md,
# "Model tests"): each suite in `tests` gets the label model:<group> of the first
# group whose regex matches its name, and models-large when that group's measured
# peak is above large_gb, unmeasured (null) or its needs_gb (memory its tests assert is available) is above large_gb, so `ctest -L models-large` is the
# exclusive part of a sweep. The regexes are shared with tools/models-split.
function(llmp_model_group_labels)
  set(table "${PROJECT_SOURCE_DIR}/tests/unit/model_groups.json")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${table}")
  file(READ "${table}" json)
  string(JSON large_gb GET "${json}" large_gb)
  string(JSON count LENGTH "${json}" groups)
  math(EXPR last "${count} - 1")
  foreach(test IN LISTS ARGN)
    foreach(i RANGE ${last})
      string(JSON match GET "${json}" groups ${i} match)
      if(match STREQUAL "" OR test MATCHES "${match}")
        string(JSON name GET "${json}" groups ${i} name)
        string(JSON peak_type TYPE "${json}" groups ${i} peak_gb)
        string(JSON peak GET "${json}" groups ${i} peak_gb)
        string(JSON needs_type ERROR_VARIABLE needs_err TYPE "${json}" groups ${i} needs_gb)
        set(needs 0)
        if(NOT needs_err AND needs_type STREQUAL "NUMBER")
          string(JSON needs GET "${json}" groups ${i} needs_gb)
        endif()
        set_property(TEST ${test} APPEND PROPERTY LABELS "model:${name}")
        if(NOT peak_type STREQUAL "NUMBER" OR peak GREATER large_gb OR needs GREATER large_gb)
          set_property(TEST ${test} APPEND PROPERTY LABELS models-large)
        endif()
        break()
      endif()
    endforeach()
  endforeach()
endfunction()

# A GoogleTest executable that needs a GPU (label `gpu`): a GB10, and for
# the tests DISCRETE names (Suite.Name, or ALL) also the discrete GPUs a
# build targets (label `gpu-discrete` as well, where the build has any;
# D-082). It may load cuBLAS (D-076). Where GPU tests are skipped it may
# not even load (qemu-user has no libgcc_s for cuBLAS), so CTest never runs
# it to list its tests: they are read from its sources (gtest_add_tests).
# It finds the SDK's cuBLAS through llmp_cublas_runpath.
# ENVIRONMENT sets its tests' environment; MODELS marks model-file tests;
# DISCRETE_EXCEPT removes tests from DISCRETE ALL (ones that hold a GB10's
# schedule or launches rather than an independent reference).
# TIMING names the tests (as DISCRETE does) that assert wall-clock or CPU
# bounds, label `timing`: they run only in exclusive Spark jobs
# (docs/workflow-reference.md, "Long runs on the Sparks").
# A MODELS target without DISCRETE or TIMING registers one CTest test per
# GoogleTest suite instead (unit.<Suite>, running <Suite>.* in one
# process), so a suite's cases can share a model they load once
# (docs/workflow-reference.md, "Model tests"). GROUPS "name=filter"... replaces the
# suites a filter names by a test of its own (unit.<name>): one process per
# parameter of a parameterized suite whose parameters load different
# models; unit.<Suite>.others runs whatever the groups leave of the suite
# (possibly nothing, which passes). A suite process carries LLMP_TEST_SUITE_RUN; its main
# (tests/support/gtest_main.cc) fails when its filter selects nothing and
# exits 77, which CTest reports as Skipped, only when every selected case
# skipped and none failed. LLMP_TEST_CASES, a GoogleTest filter in the
# caller's environment, narrows each suite process to the cases it matches.
function(llmp_gpu_gtest target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "MODELS" ""
                        "DISCRETE;DISCRETE_EXCEPT;ENVIRONMENT;TIMING;GROUPS")
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "llmp_gpu_gtest(${target}): unexpected ${arg_UNPARSED_ARGUMENTS}")
  endif()
  target_link_libraries(${target} PRIVATE llmp_test_main llmp_test_expected llmp_warnings)
  llmp_test_executable(${target})
  llmp_cublas_runpath(${target})
  if(arg_MODELS AND NOT arg_DISCRETE AND NOT arg_TIMING)
    llmp_gtest_suites(${target} "${arg_GROUPS}" tests remainders)
    set(environment ${arg_ENVIRONMENT} LLMP_TEST_SUITE_RUN=1)
    set_tests_properties(${tests} PROPERTIES LABELS "gpu;models" RESOURCE_LOCK llmp_gpu
                         SKIP_RETURN_CODE 77 ENVIRONMENT "${environment}")
    llmp_model_group_labels(${tests})
    if(remainders)
      set_property(TEST ${remainders} APPEND PROPERTY ENVIRONMENT LLMP_TEST_SUITE_REMAINDER=1)
    endif()
    return()
  elseif(arg_GROUPS)
    message(FATAL_ERROR "llmp_gpu_gtest(${target}): GROUPS needs MODELS without DISCRETE or TIMING")
  endif()
  gtest_add_tests(TARGET ${target} TEST_PREFIX unit. TEST_LIST tests)
  set(labels gpu)
  if(arg_MODELS)
    list(APPEND labels models)
  endif()
  # Serialize GPU tests across processes so parallel ctest runs do not contend
  # for CUDA contexts or the unified physical memory budget.
  set_tests_properties(${tests} PROPERTIES LABELS "${labels}" RESOURCE_LOCK llmp_gpu)
  if(arg_ENVIRONMENT)
    set_tests_properties(${tests} PROPERTIES ENVIRONMENT "${arg_ENVIRONMENT}")
  endif()
  set(discrete "")
  if(arg_DISCRETE STREQUAL "ALL")
    set(discrete ${tests})
    foreach(name IN LISTS arg_DISCRETE_EXCEPT)
      if(NOT "unit.${name}" IN_LIST tests)
        message(FATAL_ERROR "llmp_gpu_gtest(${target}): no test ${name}")
      endif()
      list(REMOVE_ITEM discrete "unit.${name}")
    endforeach()
  else()
    foreach(name IN LISTS arg_DISCRETE)
      if(NOT "unit.${name}" IN_LIST tests)
        message(FATAL_ERROR "llmp_gpu_gtest(${target}): no test ${name}")
      endif()
      list(APPEND discrete "unit.${name}")
    endforeach()
  endif()
  if(discrete AND LLMP_CUDA_DISCRETE_SASS)
    set_tests_properties(${discrete} PROPERTIES LABELS "${labels};gpu-discrete")
  endif()
  foreach(name IN LISTS arg_TIMING)
    if(NOT "unit.${name}" IN_LIST tests)
      message(FATAL_ERROR "llmp_gpu_gtest(${target}): no test ${name}")
    endif()
    set_property(TEST "unit.${name}" APPEND PROPERTY LABELS timing)
  endforeach()
  if(arg_MODELS)
    llmp_model_group_labels(${tests})
  endif()
endfunction()

add_subdirectory(src)
add_subdirectory(benchmarks)
add_subdirectory(packaging)

enable_testing()
# A CTest older than 4.4 (a host's /usr/bin/ctest, 3.28 on Ubuntu 24.04) cannot
# read the discovery files CMake 4.4 writes (`discover_tests`, new in 4.4;
# RE-099): name the CTest to run instead. Test include files are read before
# any subdirectory.
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/llmp_ctest_version.cmake" CONTENT [[
if(CMAKE_VERSION VERSION_LESS "4.4")
  message(FATAL_ERROR "CTest ${CMAKE_VERSION} cannot read this tree (discover_tests needs "
                      "CTest 4.4): run @CMAKE_CTEST_COMMAND@ (or mise run test)")
endif()
]] @ONLY)
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
             "${CMAKE_BINARY_DIR}/llmp_ctest_version.cmake")
add_subdirectory(tests/toolchain)
add_subdirectory(tests/sources)
add_subdirectory(tests/version)
add_subdirectory(tests/support)
add_subdirectory(tests/unit)
add_subdirectory(tests/smoke)
add_subdirectory(tests/jobs)

# Last: checks what the whole configure looked up, then writes the receipt.
llmp_sources_finalize(VERSION "${LLMP_BUILD_JSON}")
