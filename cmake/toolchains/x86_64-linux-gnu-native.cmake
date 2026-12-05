# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# Native x86-64 build on the workstation (D-011, D-032, D-143): the SDK's
# Clang and LLD, its GCC 16.2 runtime and the host's glibc (>= 2.39, D-070).
# CUDA builds default to the universal GPU-agnostic architecture set (D-143),
# overridable via LLMP_CUDA_ARCHITECTURES. The `native` and `cpu` presets use
# this file.
set(LLMP_PROFILE native)
set(LLMP_BUILD_ARCH x86_64)
set(LLMP_TARGET_TRIPLE x86_64-linux-gnu)
set(LLMP_TARGET_MARCH x86-64)
set(LLMP_LINK_FLAGS -fuse-ld=lld)
include("${CMAKE_CURRENT_LIST_DIR}/sdk.cmake")
