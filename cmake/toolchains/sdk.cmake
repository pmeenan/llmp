# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The shared part of the profile toolchain files beside it (D-011, D-032,
# D-049, D-060, D-070). A profile sets these, then includes this file:
#
#   LLMP_PROFILE        the profile's name, for messages and the project
#   LLMP_BUILD_ARCH     the build host architecture the profile runs on
#   LLMP_TARGET_TRIPLE  the target triple Clang compiles for
#   LLMP_TARGET_MARCH   the explicit target CPU baseline (never `native`)
#   LLMP_LINK_FLAGS     how the SDK's Clang links for this target
#   LLMP_SYSROOT        cross builds only: the sysroot, relative to the SDK
#   LLMP_CUDA_ARCHITECTURES
#                         optional override: semicolon-separated NVIDIA compute
#                         capabilities without the dot (e.g. `86` or `121`), or
#                         `native` (auto-detected Ampere+ GPUs via nvidia-smi)
#                         for fast local iteration; defaults to the universal
#                         GPU-agnostic set (D-143) on both x86-64 and AArch64
#   LLMP_CUDA_PTX         AUTO (default: ON for universal builds, OFF for narrow
#                         dev builds), ON or OFF: append forward-compatible
#                         `-virtual` PTX (capped at `compute_90` for non-`a`
#                         portability) for intermediate and future NVIDIA GPUs
#                         (D-143)
#   LLMP_CUDA_THREADS     nvcc `--threads` count for parallel multi-architecture
#                         compilation (default `0`, meaning all available CPU
#                         cores; set `1` or empty to disable)
#   LLMP_FULL_DEBUG_INFO  OFF (default): RelWithDebInfo emits line tables only
#                         (`-gline-tables-only` for C/C++/CUDA host, `-lineinfo`
#                         for CUDA device) for faster builds and smaller objects.
#                         ON: keep CMake's full `-g` DWARF debug info. Applies
#                         on a fresh configure (`--fresh`).
#   LLMP_COMPILER_CACHE_REMOTE
#                         optional opt-in ccache remote storage spec
#                         (CCACHE_REMOTE_STORAGE); default empty.
#
# Compilers, linkers (LLD) and build tools come from the SDK that `mise run
# setup` provisions. LLMP_SDK names the
# SDK root, as a cache entry or environment variable (`mise run build` passes
# it), and the SDK's receipt must match this checkout's toolchain inputs. LLMP_CUDA
# (default ON) selects CUDA; with it OFF, nothing here refers to the SDK's
# CUDA components (the CPU-only profile, D-026). LLMP_COMPILER_CACHE (default
# ON) runs every compile through the SDK's ccache (below; docs/workflow.md,
# "Compiler cache").

cmake_path(GET CMAKE_CURRENT_LIST_DIR PARENT_PATH _llmp_cmake_dir)
cmake_path(GET _llmp_cmake_dir PARENT_PATH LLMP_SOURCE_ROOT)

# CMake re-reads the toolchain file in every try_compile project; these carry
# the settings there.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES LLMP_SDK LLMP_CUDA LLMP_TOOLCHAIN_DIR
     LLMP_CUDA_ARCHITECTURES _LLMP_RESOLVED_NATIVE_CUDA_ARCHS LLMP_CUDA_PTX
     LLMP_CUDA_DISCRETE_ARCHITECTURES LLMP_CUDA_THREADS LLMP_HOST_TOOLCHAIN_DIR
     LLMP_COMPILER_CACHE LLMP_COMPILER_CACHE_DIR LLMP_COMPILER_CACHE_SIZE
     LLMP_COMPILER_CACHE_REMOTE LLMP_FULL_DEBUG_INFO)

# The SDK -----------------------------------------------------------------------

if(NOT LLMP_SDK)
  set(LLMP_SDK "$ENV{LLMP_SDK}")
endif()
if(NOT LLMP_SDK)
  message(FATAL_ERROR
    "LLMP_SDK is not set. `mise run build` sets it; to configure by hand, run\n"
    "  export LLMP_SDK=$(tools/setup-toolchain --print-root)\n"
    "  $LLMP_SDK/bin/cmake --preset <name>")
endif()
set(LLMP_SDK "${LLMP_SDK}" CACHE PATH "Root of the pinned llmpalooza SDK (tools/setup-toolchain --print-root)")

set(_llmp_receipt_file "${LLMP_SDK}/sdk.json")
if(NOT EXISTS "${_llmp_receipt_file}")
  message(FATAL_ERROR "No SDK at ${LLMP_SDK} (no sdk.json). Run `mise run setup`.")
endif()
file(READ "${_llmp_receipt_file}" _llmp_receipt)
string(JSON _llmp_schema ERROR_VARIABLE _llmp_error GET "${_llmp_receipt}" schema)
string(JSON LLMP_SDK_IDENTITY ERROR_VARIABLE _llmp_error GET "${_llmp_receipt}" identity)
string(JSON _llmp_sdk_arch ERROR_VARIABLE _llmp_error GET "${_llmp_receipt}" host_arch)
string(JSON _llmp_inputs ERROR_VARIABLE _llmp_error LENGTH "${_llmp_receipt}" inputs)
if(_llmp_error OR NOT _llmp_schema EQUAL 1 OR NOT _llmp_inputs GREATER 0)
  message(FATAL_ERROR "${_llmp_receipt_file} is not a valid SDK receipt; remove the SDK and run `mise run setup`.")
endif()
if(NOT CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL LLMP_BUILD_ARCH)
  message(FATAL_ERROR
    "The ${LLMP_PROFILE} profile builds on ${LLMP_BUILD_ARCH} hosts; this host is "
    "${CMAKE_HOST_SYSTEM_PROCESSOR}. Choose another preset (CMakePresets.json).")
endif()
if(NOT _llmp_sdk_arch STREQUAL CMAKE_HOST_SYSTEM_PROCESSOR)
  message(FATAL_ERROR "${LLMP_SDK} is an SDK for ${_llmp_sdk_arch} hosts, not ${CMAKE_HOST_SYSTEM_PROCESSOR}.")
endif()

# The receipt lists the files whose bytes determined the SDK. Each must match
# this checkout, or the SDK was built from other pins.
set(LLMP_SDK_INPUT_FILES "")
math(EXPR _llmp_last "${_llmp_inputs} - 1")
foreach(_llmp_i RANGE ${_llmp_last})
  string(JSON _llmp_name MEMBER "${_llmp_receipt}" inputs ${_llmp_i})
  string(JSON _llmp_want GET "${_llmp_receipt}" inputs "${_llmp_name}")
  set(_llmp_file "${LLMP_SOURCE_ROOT}/${_llmp_name}")
  if(EXISTS "${_llmp_file}")
    file(SHA256 "${_llmp_file}" _llmp_have)
  else()
    set(_llmp_have "missing")
  endif()
  if(NOT _llmp_have STREQUAL _llmp_want)
    message(FATAL_ERROR
      "The SDK at ${LLMP_SDK} was set up from a different ${_llmp_name} than this "
      "checkout has. Run `mise run setup`, then configure afresh with the new SDK: "
      "`mise run build -- --fresh <preset>`.")
  endif()
  list(APPEND LLMP_SDK_INPUT_FILES "${_llmp_file}")
endforeach()

# Compilers and tools -----------------------------------------------------------

set(CMAKE_C_COMPILER "${LLMP_SDK}/bin/clang")
set(CMAKE_CXX_COMPILER "${LLMP_SDK}/bin/clang++")
set(CMAKE_C_COMPILER_TARGET "${LLMP_TARGET_TRIPLE}")
set(CMAKE_CXX_COMPILER_TARGET "${LLMP_TARGET_TRIPLE}")
# Assembly (.S) goes through the same Clang for the same target; without these
# a cross build assembles dav1d's AArch64 sources as x86-64 (RE-074).
set(CMAKE_ASM_COMPILER "${LLMP_SDK}/bin/clang")
set(CMAKE_ASM_COMPILER_TARGET "${LLMP_TARGET_TRIPLE}")
set(CMAKE_MAKE_PROGRAM "${LLMP_SDK}/bin/ninja" CACHE FILEPATH "The SDK's Ninja (D-059)" FORCE)
foreach(_llmp_tool IN ITEMS AR RANLIB NM OBJCOPY OBJDUMP READELF STRIP)
  string(TOLOWER "${_llmp_tool}" _llmp_name)
  set(CMAKE_${_llmp_tool} "${LLMP_SDK}/bin/llvm-${_llmp_name}" CACHE FILEPATH "" FORCE)
endforeach()

# The GCC 16.2 C++ runtime (D-060): its headers for every compile, and its
# static libstdc++ and libgcc for every link. A cross build finds it inside the
# sysroot, the only place Clang searches a GCC install's libraries.
if(DEFINED LLMP_SYSROOT)
  set(CMAKE_SYSROOT "${LLMP_SDK}/${LLMP_SYSROOT}")
  set(_llmp_gcc_root "${CMAKE_SYSROOT}/opt/gcc")
  set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
  set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
  set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
  set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
else()
  set(_llmp_gcc_root "${LLMP_SDK}/gcc/${LLMP_TARGET_TRIPLE}")
endif()
set(LLMP_GCC_INSTALL_DIR "${_llmp_gcc_root}/lib/gcc/${LLMP_TARGET_TRIPLE}/16")
foreach(_llmp_path IN ITEMS "${CMAKE_CXX_COMPILER}" "${CMAKE_MAKE_PROGRAM}" "${LLMP_GCC_INSTALL_DIR}/libgcc.a")
  if(NOT EXISTS "${_llmp_path}")
    message(FATAL_ERROR "${_llmp_path} is missing from the SDK; remove ${LLMP_SDK} and run `mise run setup`.")
  endif()
endforeach()

# Quotes a value for a POSIX shell, including paths in compiler flag strings.
function(_llmp_sh_quote out value)
  string(REPLACE "'" "'\\''" value "${value}")
  set(${out} "'${value}'" PARENT_SCOPE)
endfunction()

_llmp_sh_quote(_llmp_gcc_flag "--gcc-install-dir=${LLMP_GCC_INSTALL_DIR}")
set(_llmp_target_flags "-march=${LLMP_TARGET_MARCH} ${_llmp_gcc_flag}")
set(CMAKE_C_FLAGS_INIT "${_llmp_target_flags}")
set(CMAKE_CXX_FLAGS_INIT "${_llmp_target_flags}")
set(CMAKE_ASM_FLAGS_INIT "${_llmp_target_flags}")
# RelWithDebInfo defaults to line tables only (`-gline-tables-only` on the host,
# `-lineinfo` on CUDA device code) instead of full `-g`, cutting compile/link
# time and DWARF size while preserving symbolicated stack traces and profiler
# source attribution. Set -DLLMP_FULL_DEBUG_INFO=ON on a fresh configure to
# restore CMake's full `-g`.
#
# Seed the cached CMAKE_*_FLAGS_RELWITHDEBINFO variables directly rather than
# *_INIT: CMake's Compiler/GNU.cmake (included by Compiler/Clang.cmake) and
# Compiler/NVIDIA.cmake unconditionally string(APPEND ... " -O2 -g -DNDEBUG")
# to *_INIT after the toolchain file runs, so `-g` would follow and override
# `-gline-tables-only`. Non-FORCE CACHE STRING lets explicit command-line
# -DCMAKE_*_FLAGS_RELWITHDEBINFO overrides win.
if(NOT DEFINED LLMP_FULL_DEBUG_INFO)
  set(LLMP_FULL_DEBUG_INFO OFF CACHE BOOL
      "Emit full DWARF debug info (-g) in RelWithDebInfo instead of line tables (-gline-tables-only / -lineinfo); takes effect on a fresh configure")
endif()
if(NOT LLMP_FULL_DEBUG_INFO)
  set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O2 -gline-tables-only -DNDEBUG" CACHE STRING
      "Flags used by the C compiler during RELWITHDEBINFO builds.")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -gline-tables-only -DNDEBUG" CACHE STRING
      "Flags used by the CXX compiler during RELWITHDEBINFO builds.")
  mark_as_advanced(CMAKE_C_FLAGS_RELWITHDEBINFO CMAKE_CXX_FLAGS_RELWITHDEBINFO)
endif()
# The SDK's GCC runtime has only static archives, so every link, CMake's own
# checks included, takes the runtime statically (D-060).
list(APPEND LLMP_LINK_FLAGS -static-libstdc++ -static-libgcc)
list(JOIN LLMP_LINK_FLAGS " " CMAKE_EXE_LINKER_FLAGS_INIT)

# The compiler cache ----------------------------------------------------------------
#
# Every C, C++ and CUDA compile runs through the SDK's ccache, so a fresh
# worktree, a reference build of an old commit (tools/refbuild) or a second
# build of the same sources reuses the objects any tree on this host already
# compiled. One cache per host, outside every tree: LLMP_COMPILER_CACHE_DIR,
# by default ccache/ under the SDK's cache root (LLMP_CACHE_HOME, else
# $XDG_CACHE_HOME/llmp, else ~/.cache/llmp), bounded by
# LLMP_COMPILER_CACHE_SIZE. A hit equals a cold compile in this tree (for
# CUDA, but for NVCC's internal-name uniquifier, a hash of the absolute
# source path; docs/experiments/tools3a-build-cache):
#   - the key covers the compiler's bytes (compiler_check=content) and the SDK
#     identity (namespace), and of the environment only what ccache itself
#     hashes (the include-path variables, the locale). So the launcher drops
#     every inherited CCACHE_* setting but the disable, recache and logging
#     switches, reads no configuration file, and compiles uncached whenever
#     NVCC_PREPEND_FLAGS, NVCC_APPEND_FLAGS or CCC_OVERRIDE_OPTIONS is set:
#     they change what NVCC or Clang compiles, and ccache's key omits them;
#   - base_dir is this tree's root, so ccache gives the compiler paths inside
#     the tree relative to the build directory, and the project adds
#     -fdebug-compilation-dir=. (CMakeLists.txt), so an object holds no path of
#     the tree it was compiled in and trees of the same sources share entries;
#   - NVCC's host compiler (below) is a content-addressed path outside the
#     tree, which ccache hashes by name and content.
# OFF, or an SDK or cache directory it cannot use, builds without it.
if(NOT LLMP_TOOLCHAIN_DIR)
  set(LLMP_TOOLCHAIN_DIR "${CMAKE_BINARY_DIR}/toolchain")
endif()
if(NOT DEFINED LLMP_COMPILER_CACHE)
  set(LLMP_COMPILER_CACHE ON CACHE BOOL "Compile through the SDK's ccache, shared by every tree on this host (docs/workflow.md)")
endif()
if(DEFINED ENV{LLMP_CACHE_HOME} AND NOT "$ENV{LLMP_CACHE_HOME}" STREQUAL "")
  set(_llmp_cache_home "$ENV{LLMP_CACHE_HOME}")
elseif(DEFINED ENV{XDG_CACHE_HOME} AND NOT "$ENV{XDG_CACHE_HOME}" STREQUAL "")
  set(_llmp_cache_home "$ENV{XDG_CACHE_HOME}/llmp")
elseif(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
  set(_llmp_cache_home "$ENV{HOME}/.cache/llmp")
else()
  set(_llmp_cache_home "")
endif()
if(_llmp_cache_home AND NOT LLMP_COMPILER_CACHE_DIR)
  set(LLMP_COMPILER_CACHE_DIR "${_llmp_cache_home}/ccache" CACHE PATH "The host's compiler cache (ccache's cache_dir)")
endif()
set(LLMP_COMPILER_CACHE_SIZE "50G" CACHE STRING "The compiler cache's bound (ccache's max_size); ccache evicts least recently used entries past it")
if(NOT DEFINED LLMP_COMPILER_CACHE_REMOTE)
  if(DEFINED ENV{LLMP_COMPILER_CACHE_REMOTE} AND NOT "$ENV{LLMP_COMPILER_CACHE_REMOTE}" STREQUAL "")
    set(_llmp_cache_remote_default "$ENV{LLMP_COMPILER_CACHE_REMOTE}")
  else()
    set(_llmp_cache_remote_default "")
  endif()
  set(LLMP_COMPILER_CACHE_REMOTE "${_llmp_cache_remote_default}" CACHE STRING
      "Optional ccache remote storage spec (CCACHE_REMOTE_STORAGE), e.g. file:///mnt/llm/llmp-ccache|layout=subdirs")
endif()
# Host-wide generated tools, content-addressed so every tree with the same
# bytes names the same path (try_compile projects get the main project's).
if(NOT DEFINED LLMP_HOST_TOOLCHAIN_DIR)
  set(LLMP_HOST_TOOLCHAIN_DIR "")
  if(_llmp_cache_home)
    file(MAKE_DIRECTORY "${_llmp_cache_home}/toolchain" RESULT _llmp_result)
    if(_llmp_result STREQUAL "0")
      set(LLMP_HOST_TOOLCHAIN_DIR "${_llmp_cache_home}/toolchain")
    endif()
  endif()
endif()

# Writes content to path unless the file already holds it, as an executable
# script. A host-wide path may be written by several configures at once, so
# the bytes go to a temporary file first and are renamed into place.
function(_llmp_write_script path content)
  if(EXISTS "${path}")
    file(READ "${path}" _llmp_existing)
    if(_llmp_existing STREQUAL content AND IS_EXECUTABLE "${path}")
      return()
    endif()
  endif()
  string(RANDOM LENGTH 12 _llmp_suffix)
  set(_llmp_temporary "${path}.${_llmp_suffix}.tmp")
  file(WRITE "${_llmp_temporary}" "${content}")
  file(CHMOD "${_llmp_temporary}" FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
       GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  file(RENAME "${_llmp_temporary}" "${path}")
endfunction()

set(LLMP_COMPILER_LAUNCHER "")
if(LLMP_COMPILER_CACHE)
  set(_llmp_ccache "${LLMP_SDK}/bin/ccache")
  set(_llmp_cache_problem "")
  if(NOT EXISTS "${_llmp_ccache}")
    set(_llmp_cache_problem "the SDK has no bin/ccache")
  elseif(NOT LLMP_COMPILER_CACHE_DIR OR NOT LLMP_HOST_TOOLCHAIN_DIR)
    set(_llmp_cache_problem "no writable cache root (LLMP_CACHE_HOME, XDG_CACHE_HOME or HOME)")
  else()
    file(MAKE_DIRECTORY "${LLMP_COMPILER_CACHE_DIR}" RESULT _llmp_result)
    if(NOT _llmp_result STREQUAL "0")
      set(_llmp_cache_problem "cannot create ${LLMP_COMPILER_CACHE_DIR}: ${_llmp_result}")
    endif()
  endif()
  if(_llmp_cache_problem)
    message(STATUS "Compiler cache: off (${_llmp_cache_problem})")
  else()
    set(_llmp_cache_settings "")
    foreach(_llmp_setting IN ITEMS
        "CCACHE_CONFIGPATH=/dev/null" "CCACHE_DIR=${LLMP_COMPILER_CACHE_DIR}"
        "CCACHE_MAXSIZE=${LLMP_COMPILER_CACHE_SIZE}" "CCACHE_BASEDIR=${LLMP_SOURCE_ROOT}"
        "CCACHE_NOHASHDIR=1"
        "CCACHE_COMPILERCHECK=content" "CCACHE_NAMESPACE=llmp-${LLMP_SDK_IDENTITY}"
        "CCACHE_SLOPPINESS=pch_defines,time_macros"
        "CCACHE_REMOTE_STORAGE=${LLMP_COMPILER_CACHE_REMOTE}")
      _llmp_sh_quote(_llmp_quoted "${_llmp_setting}")
      string(APPEND _llmp_cache_settings " ${_llmp_quoted}")
    endforeach()
    _llmp_sh_quote(_llmp_ccache_quoted "${_llmp_ccache}")
    _llmp_sh_quote(_llmp_cache_dir_quoted "${LLMP_COMPILER_CACHE_DIR}")
    set(LLMP_COMPILER_LAUNCHER "${LLMP_TOOLCHAIN_DIR}/compiler-launcher")
    file(MAKE_DIRECTORY "${LLMP_TOOLCHAIN_DIR}")
    string(CONFIGURE [=[
#!/bin/sh
# Generated by cmake/toolchains/sdk.cmake for the @LLMP_PROFILE@ profile:
# runs a compile through the SDK's ccache with this tree's settings, or the
# compile alone if ccache or its cache directory is unusable.
ccache=@_llmp_ccache_quoted@
if [ ! -x "$ccache" ] || ! mkdir -p @_llmp_cache_dir_quoted@ 2>/dev/null; then
  exec "$@"
fi
# ccache's key leaves these out, yet they change what NVCC or Clang compiles.
if [ -n "${NVCC_PREPEND_FLAGS-}${NVCC_APPEND_FLAGS-}${CCC_OVERRIDE_OPTIONS-}" ]; then
  exec "$@"
fi
for name in $(env | sed -n 's/=.*//p'); do
  case "$name" in
    CCACHE_DISABLE|CCACHE_RECACHE|CCACHE_LOGFILE|CCACHE_DEBUG|CCACHE_DEBUGDIR|CCACHE_STATSLOG) ;;
    CCACHE_*) unset "$name" ;;
  esac
done
exec env@_llmp_cache_settings@ "$ccache" "$@"
]=] _llmp_launcher @ONLY)
    _llmp_write_script("${LLMP_COMPILER_LAUNCHER}" "${_llmp_launcher}")
    if(LLMP_COMPILER_CACHE_REMOTE)
      # Restrict launcher permissions when remote storage is configured so any
      # embedded credentials (e.g. HTTP/Redis auth) are not world-readable.
      file(CHMOD "${LLMP_COMPILER_LAUNCHER}" FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
      string(REGEX REPLACE "([a-zA-Z0-9+.-]+://)[^/@|]+@" "\\1<redacted>@"
             _llmp_remote_display "${LLMP_COMPILER_CACHE_REMOTE}")
      string(REGEX REPLACE "(bearer-token=)[^| ]+" "\\1<redacted>"
             _llmp_remote_display "${_llmp_remote_display}")
      message(STATUS "Compiler cache: ${LLMP_COMPILER_CACHE_DIR} (at most ${LLMP_COMPILER_CACHE_SIZE}, remote ${_llmp_remote_display})")
    else()
      message(STATUS "Compiler cache: ${LLMP_COMPILER_CACHE_DIR} (at most ${LLMP_COMPILER_CACHE_SIZE})")
    endif()
  endif()
endif()

# CUDA ----------------------------------------------------------------------------

if(NOT DEFINED LLMP_CUDA)
  set(LLMP_CUDA ON CACHE BOOL "Build CUDA code for the GPU-agnostic NVIDIA architecture set (D-143). OFF is the CPU-only profile, which uses no CUDA SDK (D-026).")
endif()

if(LLMP_CUDA)
  if(LLMP_TARGET_TRIPLE STREQUAL "x86_64-linux-gnu")
    set(LLMP_CUDA_TARGET_DIR x86_64-linux)
  else()
    set(LLMP_CUDA_TARGET_DIR sbsa-linux)
  endif()
  set(CMAKE_CUDA_COMPILER "${LLMP_SDK}/cuda/bin/nvcc")
  if(NOT EXISTS "${CMAKE_CUDA_COMPILER}" OR NOT EXISTS "${LLMP_SDK}/cuda/targets/${LLMP_CUDA_TARGET_DIR}")
    message(FATAL_ERROR "The SDK lacks CUDA for ${LLMP_CUDA_TARGET_DIR}; remove ${LLMP_SDK} and run `mise run setup`.")
  endif()
  set(CMAKE_CUDA_FLAGS_INIT "--target-directory ${LLMP_CUDA_TARGET_DIR}")
  if(NOT LLMP_FULL_DEBUG_INFO)
    set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "-O2 -Xcompiler=-gline-tables-only -lineinfo -DNDEBUG" CACHE STRING
        "Flags used by the CUDA compiler during RELWITHDEBINFO builds.")
    mark_as_advanced(CMAKE_CUDA_FLAGS_RELWITHDEBINFO)
  endif()
  # Fat binary compression (D-140): `size` shrinks the embedded cubins (runtime
  # 552 -> 373 MB) with no measured steady-state, swap or startup cost under
  # lazy module loading; empty keeps nvcc's own default.
  set(LLMP_CUDA_COMPRESS_MODE "size" CACHE STRING "nvcc --compress-mode for the fat binaries: empty (nvcc's default), default, size, speed, balance or none")
  set_property(CACHE LLMP_CUDA_COMPRESS_MODE PROPERTY STRINGS "" default size speed balance none)
  if(NOT LLMP_CUDA_COMPRESS_MODE STREQUAL "")
    if(NOT LLMP_CUDA_COMPRESS_MODE MATCHES "^(default|size|speed|balance|none)$")
      message(FATAL_ERROR "LLMP_CUDA_COMPRESS_MODE is '${LLMP_CUDA_COMPRESS_MODE}': use default, size, speed, balance or none.")
    endif()
    string(APPEND CMAKE_CUDA_FLAGS_INIT " --compress-mode ${LLMP_CUDA_COMPRESS_MODE}")
  endif()
  # Parallelize per-architecture cicc/ptxas compilation inside nvcc so universal
  # fatbin builds (and multi-arch narrow builds) do not serialize on a single
  # core at the tail of the build. `0` uses all available CPU cores.
  # Applied via add_compile_options() in CMakeLists.txt so reconfiguring an
  # existing build directory updates the flag without overwriting user
  # CMAKE_CUDA_FLAGS.
  set(LLMP_CUDA_THREADS "0" CACHE STRING "nvcc --threads count for multi-architecture compilation (0 = all cores, 1 or empty = serial)")
  if(NOT LLMP_CUDA_THREADS STREQUAL "" AND NOT LLMP_CUDA_THREADS STREQUAL "1")
    if(NOT LLMP_CUDA_THREADS MATCHES "^[0-9]+$")
      message(FATAL_ERROR "LLMP_CUDA_THREADS is '${LLMP_CUDA_THREADS}': use a non-negative integer (0 = all cores) or empty.")
    endif()
  endif()
  # CPU-specific, GPU-agnostic CUDA default (D-143): embed compressed SASS for
  # every supported Ampere+ NVIDIA generation plus forward-compatible PTX
  # (compute_90) on both x86-64 and AArch64. Pass -DLLMP_CUDA_ARCHITECTURES="86"
  # (or "121") for fast local dev iteration.
  set(_llmp_default_cuda_architectures 80 86 89 90 100 120 121)
  set(_llmp_narrow_cuda_build OFF)
  if(DEFINED LLMP_CUDA_ARCHITECTURES AND NOT LLMP_CUDA_ARCHITECTURES STREQUAL "")
    string(TOLOWER "${LLMP_CUDA_ARCHITECTURES}" _llmp_archs_lower)
    if(_llmp_archs_lower STREQUAL "native")
      if(DEFINED _LLMP_RESOLVED_NATIVE_CUDA_ARCHS AND NOT _LLMP_RESOLVED_NATIVE_CUDA_ARCHS STREQUAL "")
        set(_llmp_requested_archs ${_LLMP_RESOLVED_NATIVE_CUDA_ARCHS})
      else()
        execute_process(
          COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
          OUTPUT_VARIABLE _llmp_nvidia_smi_out
          ERROR_QUIET
          RESULT_VARIABLE _llmp_nvidia_smi_rc
          OUTPUT_STRIP_TRAILING_WHITESPACE)
        set(_llmp_requested_archs "")
        if(_llmp_nvidia_smi_rc EQUAL 0 AND NOT _llmp_nvidia_smi_out STREQUAL "")
          string(REPLACE "\n" ";" _llmp_cap_lines "${_llmp_nvidia_smi_out}")
          foreach(_llmp_cap IN LISTS _llmp_cap_lines)
            string(STRIP "${_llmp_cap}" _llmp_cap)
            string(REPLACE "." "" _llmp_cap_num "${_llmp_cap}")
            if(_llmp_cap_num MATCHES "^[1-9][0-9]+$" AND _llmp_cap_num GREATER_EQUAL 80)
              list(APPEND _llmp_requested_archs "${_llmp_cap_num}")
            endif()
          endforeach()
        endif()
        if(NOT _llmp_requested_archs)
          message(FATAL_ERROR "LLMP_CUDA_ARCHITECTURES=native could not detect an Ampere+ (>= sm_80) "
                              "NVIDIA GPU via nvidia-smi; pass explicit compute capabilities like -DLLMP_CUDA_ARCHITECTURES=86.")
        endif()
        list(REMOVE_DUPLICATES _llmp_requested_archs)
        set(_LLMP_RESOLVED_NATIVE_CUDA_ARCHS "${_llmp_requested_archs}" CACHE INTERNAL
            "Resolved Ampere+ compute capabilities for LLMP_CUDA_ARCHITECTURES=native")
      endif()
    else()
      set(_llmp_requested_archs ${LLMP_CUDA_ARCHITECTURES})
    endif()
    set(_llmp_narrow_cuda_build ON)
  elseif(DEFINED LLMP_CUDA_DISCRETE_ARCHITECTURES AND NOT LLMP_CUDA_DISCRETE_ARCHITECTURES STREQUAL "")
    set(_llmp_requested_archs 121 ${LLMP_CUDA_DISCRETE_ARCHITECTURES})
    set(_llmp_narrow_cuda_build ON)
  else()
    set(_llmp_requested_archs ${_llmp_default_cuda_architectures})
  endif()
  set(LLMP_CUDA_PTX "AUTO" CACHE STRING
      "Include forward-compatible PTX (-virtual, capped at compute_90) for intermediate and future NVIDIA GPUs (D-143): AUTO (ON for universal builds, OFF for narrow dev builds), ON or OFF")
  set_property(CACHE LLMP_CUDA_PTX PROPERTY STRINGS AUTO ON OFF)
  string(TOUPPER "${LLMP_CUDA_PTX}" _llmp_cuda_ptx_upper)
  if(_llmp_cuda_ptx_upper STREQUAL "AUTO")
    if(_llmp_narrow_cuda_build)
      set(_llmp_cuda_ptx OFF)
    else()
      set(_llmp_cuda_ptx ON)
    endif()
  elseif(_llmp_cuda_ptx_upper MATCHES "^(ON|TRUE|YES|1)$")
    set(_llmp_cuda_ptx ON)
  elseif(_llmp_cuda_ptx_upper MATCHES "^(OFF|FALSE|NO|0)$")
    set(_llmp_cuda_ptx OFF)
  else()
    message(FATAL_ERROR "LLMP_CUDA_PTX is '${LLMP_CUDA_PTX}': use AUTO, ON, or OFF (D-143).")
  endif()
  set(LLMP_CUDA_ARCH_NUMBERS "")
  set(LLMP_CUDA_DISCRETE_SASS "")
  set(LLMP_CUDA_KERNEL_ARCHITECTURES "")
  set(LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES "")
  set(_llmp_cuda_architectures "")
  set(_llmp_max_arch 0)
  set(_llmp_accel_archs 90 100 120 121)
  set(_llmp_sm120_archs 120 121)
  foreach(_llmp_arch IN LISTS _llmp_requested_archs)
    if(NOT _llmp_arch MATCHES "^[1-9][0-9]+$")
      message(FATAL_ERROR "LLMP_CUDA_ARCHITECTURES: '${_llmp_arch}' is not a "
                          "numeric compute capability, such as 86 or 121 (D-143)")
    endif()
    if(NOT _llmp_arch IN_LIST LLMP_CUDA_ARCH_NUMBERS)
      list(APPEND LLMP_CUDA_ARCH_NUMBERS "${_llmp_arch}")
      list(APPEND _llmp_cuda_architectures "${_llmp_arch}-real")
      if(_llmp_arch IN_LIST _llmp_accel_archs)
        list(APPEND LLMP_CUDA_KERNEL_ARCHITECTURES "${_llmp_arch}a-real")
      else()
        list(APPEND LLMP_CUDA_KERNEL_ARCHITECTURES "${_llmp_arch}-real")
      endif()
      if(_llmp_arch IN_LIST _llmp_sm120_archs)
        list(APPEND LLMP_CUDA_BLOCK_SCALED_MMA_ARCHITECTURES "${_llmp_arch}a-real")
      endif()
      if(NOT _llmp_arch STREQUAL "121")
        list(APPEND LLMP_CUDA_DISCRETE_SASS "${_llmp_arch}-real")
      endif()
      if(_llmp_arch GREATER _llmp_max_arch)
        set(_llmp_max_arch "${_llmp_arch}")
      endif()
    endif()
  endforeach()
  if(NOT LLMP_CUDA_ARCH_NUMBERS)
    message(FATAL_ERROR "LLMP_CUDA_ARCHITECTURES must name at least one compute capability (D-143)")
  endif()
  set(LLMP_CUDA_PTX_ARCH "")
  if(_llmp_cuda_ptx AND _llmp_max_arch GREATER 0)
    # Cap forward-compatible PTX at compute_90: non-`a` compute_120/121 PTX
    # triggers upstream GGML's `__CUDA_ARCH__ >= 1200` block_scale MMA inline
    # asm, which ptxas rejects on non-`a` targets. compute_90 PTX compiles
    # cleanly across all modules and JITs on sm_103, sm_110, sm_122+, sm_130+.
    if(_llmp_max_arch GREATER 90)
      set(LLMP_CUDA_PTX_ARCH "90")
    else()
      set(LLMP_CUDA_PTX_ARCH "${_llmp_max_arch}")
    endif()
    list(APPEND _llmp_cuda_architectures "${LLMP_CUDA_PTX_ARCH}-virtual")
    list(APPEND LLMP_CUDA_KERNEL_ARCHITECTURES "${LLMP_CUDA_PTX_ARCH}-virtual")
  endif()
  # One list for llmpalooza's code, the kernel modules, the probe that `llmp
  # doctor` reports and the test labels, so CMAKE_CUDA_ARCHITECTURES is not
  # a separate knob (try_compile projects pass on the same list).
  if(DEFINED CMAKE_CUDA_ARCHITECTURES
     AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "${_llmp_cuda_architectures}")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}', but this "
                        "profile builds '${_llmp_cuda_architectures}': select GPU targets with "
                        "LLMP_CUDA_ARCHITECTURES instead (D-143).")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES ${_llmp_cuda_architectures})

  # NVCC takes a host compiler path but no arguments for it, and runs it for
  # preprocessing, compiling and CMake's link checks. This wrapper adds the
  # target flags, and the link flags only when linking, so that compile-only
  # passes see no unused arguments (the validated D-032/D-060 arrangement).
  set(_llmp_compile "")
  foreach(_llmp_arg IN ITEMS "${CMAKE_CXX_COMPILER}" "--target=${LLMP_TARGET_TRIPLE}"
                                "-march=${LLMP_TARGET_MARCH}" "--gcc-install-dir=${LLMP_GCC_INSTALL_DIR}")
    _llmp_sh_quote(_llmp_quoted "${_llmp_arg}")
    string(APPEND _llmp_compile " ${_llmp_quoted}")
  endforeach()
  if(CMAKE_SYSROOT)
    _llmp_sh_quote(_llmp_quoted "--sysroot=${CMAKE_SYSROOT}")
    string(APPEND _llmp_compile " ${_llmp_quoted}")
  endif()
  set(_llmp_link "")
  foreach(_llmp_arg IN LISTS LLMP_LINK_FLAGS)
    _llmp_sh_quote(_llmp_quoted "${_llmp_arg}")
    string(APPEND _llmp_link " ${_llmp_quoted}")
  endforeach()
  string(CONFIGURE [=[
#!/bin/sh
# Generated by cmake/toolchains/sdk.cmake for the @LLMP_PROFILE@ profile:
# NVCC's host compiler, the SDK's Clang with the target flags.
link=yes
for arg in "$@"; do
  case "$arg" in -c|-E|-S|-M|-MM|-fsyntax-only) link= ;; esac
done
if [ -n "$link" ]; then
  set --@_llmp_link@ "$@"
fi
exec@_llmp_compile@ "$@"
]=] _llmp_wrapper @ONLY)
  # NVCC names its host compiler by path, which ccache hashes as written. A
  # host-wide path named by the script's digest is the same in every tree
  # whose script is the same, and differs whenever the script does. Without
  # a writable cache root, the script stays in the build directory.
  if(LLMP_HOST_TOOLCHAIN_DIR)
    string(SHA256 _llmp_wrapper_hash "${_llmp_wrapper}")
    string(SUBSTRING "${_llmp_wrapper_hash}" 0 16 _llmp_wrapper_hash)
    set(_llmp_wrapper_dir "${LLMP_HOST_TOOLCHAIN_DIR}/${_llmp_wrapper_hash}")
  else()
    set(_llmp_wrapper_dir "${LLMP_TOOLCHAIN_DIR}")
  endif()
  file(MAKE_DIRECTORY "${_llmp_wrapper_dir}")
  set(CMAKE_CUDA_HOST_COMPILER "${_llmp_wrapper_dir}/cuda-host-clang++")
  # A configured build directory keeps the host compiler of its first
  # configure (CMakeCUDACompiler.cmake); CMakeLists.txt compares it with this.
  set(LLMP_CUDA_HOST_COMPILER "${CMAKE_CUDA_HOST_COMPILER}")
  # Unchanged bytes keep their mtime and ctime, so a reconfigure rebuilds nothing.
  _llmp_write_script("${CMAKE_CUDA_HOST_COMPILER}" "${_llmp_wrapper}")
endif()
