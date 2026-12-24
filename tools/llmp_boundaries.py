# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The portability boundary check (docs/portability.md; D-026, D-082): vendor and OS code stays where it belongs.

Every other GPU platform and operating system is to be a compile target of
the same tree, so what is specific to one lives behind the modules that
implement it. Over llmpalooza's own C, C++ and CUDA sources under src/, this
check fails when:

- a Linux-specific header or call appears outside src/platform/ and the
  Linux provider implementations (LINUX_HOMES): <linux/...> and the
  Linux-only <sys/...> headers, io_uring, epoll, eventfd, signalfd, timerfd,
  inotify, memfd, O_DIRECT, O_TMPFILE, prctl, the sched_ affinity calls,
  getrandom, accept4, SOCK_CLOEXEC and the other Linux-only spellings in
  LINUX_WORDS, raw system calls, a path under /proc or /sys, or an include
  of the io_uring ring or its provider;
- RDMA includes, symbols or dynamic library loads appear outside src/providers/rdma/;
- CUDA appears outside src/providers/cuda/, the kernel sources, their
  shared device code (src/kernels/device/) and the composition root
  (src/kernels/compose/) (CUDA_HOMES; never in src/kernels/common/):
  a CUDA, cuBLAS, cuFile, NVML, NCCL, CUB, Thrust or CUTLASS header, a CUDA
  runtime or driver API name or type (cuda..., cu...(, CU..., CU_..., CUDA_...,
  cublas...), a kernel qualifier or launch, a .cu or .cuh file, or an include
  of providers/cuda/;
- kernel library names (ggml, exl3, cublas, cutlass, in any case, alone or
  embedded in an identifier, and in string literals) appear outside
  KERNEL_HOMES: the kernel sources themselves, the composition root that
  registers them (src/kernels/compose/) and the format, import, artifact
  and tokenizer layers, whose vocabulary names containers and layouts. The
  vendor-free kernel interface (src/kernels/common/), the planner,
  components, specs and model layers may use the format layer's names for
  layouts, encodings and containers (FORMAT_WORDS, FORMAT_STRINGS, an
  explicit list); the engine, runtime and scheduler, and the neutral ir/
  and execution/ layers, may name only the containers in their data
  (FORMAT_STRINGS) and nothing in code. In ir/ and execution/ vendor names
  and device spellings are refused as well;
- a kernel source (src/kernels/<source>/) includes another's headers, or
  src/kernels/common/ includes any kernel source's: sources meet only
  through the common interface and the composition root;
- runtime architecture/SKU gating (device.arch, q.arch, QueryDeviceArch,
  min_arch, max_arch, kCutlassArch, kSm86Arch, device_class == "sm_...",
  or numeric arch/cc comparisons >= 50) appears in src/kernels/ or
  src/runtime/ outside ARCH_GATING_ALLOWLIST (which enforces a per-file
  monotonic max-count cap so counts can only go down, never up; owner,
  2026-12-04).

Includes are compared as paths under src/ (a relative "../" or "./" path is
resolved against the including file, and a leading "src/" dropped); an
include through a macro is resolved through the file's own #define, and one
the check cannot resolve is a problem outside the kernel sources.

POSIX calls (open, poll, sockets, mmap) are not Linux-specific and are not
checked: macOS has them, and a Windows port gives the platform module its
own implementations. Comments are not code: the check reads each file with
its comments removed, and matches names outside string literals and paths
inside them. A file allowed an exception is named in EXCEPTIONS with the
reason, and an exception no file needs any more is itself a problem, so the
list stays exact. Tests and benchmarks drive the CUDA build directly and
are not checked.
"""

from __future__ import annotations

import pathlib
import posixpath
import re

SOURCE_SUFFIXES = (".cc", ".cpp", ".cxx", ".c", ".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".inc", ".cu", ".cuh")
SCOPE = "src/"

LINUX = "linux"
CUDA = "cuda"
RDMA = "rdma"
KERNEL = "kernel"
SOURCE = "source"
USED_CONSTANT = "used-constant"
FAMILY = "family"
DIMENSION = "dimension"
ARCH_GATING = "arch-gating"
ARCH_GATING_HOMES = ("src/kernels/", "src/runtime/")
LINUX_HOMES = ("src/platform/", "src/providers/uring_storage.")
# CUDA (below): its provider, the kernel sources, the device code they share
# (src/kernels/device/) and the composition root; never the common interface.
# The kernel sources: each a directory of src/kernels/ whose headers no other
# source includes.
KERNEL_SOURCES = ("ggml", "exl3", "decode", "paging", "reference")
KERNEL_SOURCE_HOMES = tuple(f"src/kernels/{source}/" for source in KERNEL_SOURCES)
CUDA_HOMES = ("src/providers/cuda/",) + KERNEL_SOURCE_HOMES + ("src/kernels/device/",
                                                              "src/kernels/compose/")
KERNEL_HOMES = KERNEL_SOURCE_HOMES + (
    "src/kernels/device/",
    "src/kernels/compose/",
    "src/artifact/",
    "src/format/",
    "src/import/",
    "src/tokenizer/",
)
# Code that names no kernel library at all, not even through the format
# layer's layout names: it reaches kernels only through the common interface.
STRICT_HOMES = ("src/engine/", "src/runtime/", "src/scheduler/", "src/ir/", "src/execution/")

# path -> {rule: why}. Kept empty when nothing needs one.
EXCEPTIONS: dict[str, dict[str, str]] = {}

# Runtime architecture/SKU gating check (owner, 2026-12-04; AGENTS.md):
# kernels and runtime code must gate on queried DeviceCapabilities /
# execution::Feature flags rather than hard-coded arch/cc/SKU tests.
#
# path -> (max_count, why). Monotonic ratchet: the count of matched sites in
# an allowlisted file may go down (or to 0) as waves migrate sites to
# capability flags, but may NEVER exceed max_count, and any unlisted file
# under src/kernels/ or src/runtime/ has an implicit cap of 0.
ARCH_GATING_ALLOWLIST: dict[str, tuple[int, str]] = {
    # Permanent legitimate sites (measured device tables & metadata guards):
    "src/kernels/ggml/measured_ranks.h": (
        2, "Measured ConvGemm device-gate table fallback (arch >= 120 / >= 80)"),
    "src/runtime/kernel_autotune.cc": (
        1, "Autotune cache-key validity guard (device.arch == 0)"),
    "src/runtime/numerical_evidence.cc": (
        5, "Numerical-evidence minimum-arch provenance validation"),
    # Temporary ratchet entries (to be migrated to DeviceCapabilities/Feature):
    "src/kernels/decode/decode_affine.cu": (
        1, "Wave 34A: migrate device.arch checks to DeviceCapabilities/Feature"),
    "src/kernels/decode/decode_affine_bf16.cu": (
        7, "Wave 34A: migrate device.arch checks to DeviceCapabilities/Feature (split from decode_affine.cu)"),
    "src/kernels/decode/decode_affine_pipe.cu": (
        1, "Wave 34A: migrate device.arch checks to DeviceCapabilities/Feature (split from decode_affine.cu)"),
    "src/kernels/decode/decode_affine_zp_frac.cu": (
        8, "Wave 34A: migrate device.arch checks to DeviceCapabilities/Feature (split from decode_affine.cu)"),
    "src/kernels/decode/implementations.cc": (
        5, "Wave 34A: migrate q.arch checks to DeviceCapabilities/Feature"),
    "src/kernels/decode/sm86_kernels.cu": (
        14, "Wave 34A: migrate QueryDeviceArch() checks to DeviceCapabilities/Feature"),
    "src/kernels/exl3/selected_source.cc": (
        24, "Pending: migrate EXL3 arch/min_arch/max_arch dispatch to capabilities"),
    "src/kernels/ggml/biased_attn.cu": (
        1, "Pending: migrate cc < 80 guard to DeviceCapabilities/Feature"),
    "src/kernels/ggml/capabilities.cc": (
        15, "Pending: migrate q.arch / gate.arch checks to DeviceCapabilities/Feature"),
    "src/kernels/ggml/conv2d_tiled.cu": (
        2, "Pending: migrate dev.cc >= 800 checks to DeviceCapabilities/Feature"),
    "src/kernels/ggml/fa2_prefill_kernels.cu": (
        7, "Pending: migrate Sm8x / cc < 80 guards to DeviceCapabilities/Feature"),
    "src/kernels/ggml/llmp_ops.cu": (
        1, "Pending: migrate device.cc < 800 check to DeviceCapabilities/Feature"),
    "src/kernels/ggml/mul_mat_q.cu": (
        2, "Pending: migrate blackwell_mma_available checks to DeviceCapabilities/Feature"),
    "src/kernels/ggml/mxfp4_mxfp8_mma.cu": (
        1, "Pending: migrate blackwell_mma_available check to DeviceCapabilities/Feature"),
}

ARCH_FIELD_PATTERN = re.compile(r"\b(?:device|q)\s*(?:\.|->)\s*arch\b")
ARCH_IDENT_PATTERN = re.compile(
    r"\b(?:QueryDeviceArch|min_arch|max_arch|kCutlassArch|kSm86Arch|blackwell_mma_available|DeviceIsSm121)\b"
    # A queried architecture number is fine to pass on (to FeaturesForArch); comparing it is a gate.
    r"|\bAffineDeviceArch\s*\(\s*\)\s*(?:==|!=|<=|>=|<(?!<)|>(?!>))"
    r"|(?:==|!=|<=|>=|(?<!<)<|(?<![->])>)\s*(?:\w+\s*::\s*)*AffineDeviceArch\s*\(\s*\)"
)
ARCH_DEVCLASS_PATTERN = re.compile(
    r'\b(?P<ident>device_class)\s*(?:==|!=)\s*"sm_[^"]*"'
    r'|"sm_[^"]*"\s*(?:==|!=)\s*(?P<ident2>device_class)\b'
)
ARCH_CMP_PATTERN = re.compile(
    r"(?:\b(?:\w+\s*(?:\.|->)\s*)?(?:[A-Za-z_]\w*_)?(?:arch|cc)\s*(?:==|!=|<=|>=|<|>)\s*(?:[5-9]\d|\d{3,})\b"
    r"|\b(?:[5-9]\d|\d{3,})\s*(?:==|!=|<=|>=|<|>)\s*(?:\w+\s*(?:\.|->)\s*)?(?:[A-Za-z_]\w*_)?(?:arch|cc)\b)"
)
ARCH_MINOR_PATTERN = re.compile(
    r"(?:\b(?:\w+\s*(?:\.|->)\s*)?(?:cc_)?minor\s*(?:==|!=|<=|>=|<|>)\s*\d+\b"
    r"|\b\d+\s*(?:==|!=|<=|>=|<|>)\s*(?:\w+\s*(?:\.|->)\s*)?(?:cc_)?minor\b)"
)
ARCH_FWD_PREFIX = re.compile(r"\.\s*arch\s*=\s*$")
ARCH_EXEMPT_CALLS = frozenset({
    "CompiledFor",
    "CompiledForBlockScaledMma",
    "format",
    "Log",
    "LogInfo",
    "LogWarn",
    "LogError",
    "LogDebug",
    "Update",
    "Hash",
    "HashCombine",
    "CacheKey",
})

LINUX_HEADERS = re.compile(
    r"^(linux/|asm/|asm-generic/|liburing|mntent\.h$|malloc\.h$|sys/(epoll|eventfd|signalfd|timerfd|inotify|"
    r"fanotify|prctl|sysinfo|statfs|vfs|sendfile|random|xattr|capability|personality|syscall|klog|fsuid|"
    r"auxv|pidfd|memfd|sysmacros)\.h$)")
LINUX_WORDS = re.compile(
    r"\b(io_uring(_\w+)?|epoll_\w+|EPOLL\w+|eventfd(_\w+)?|EFD_\w+|signalfd(_\w+)?|SFD_\w+|timerfd_\w+|TFD_\w+|"
    r"inotify_\w+|IN_CLOEXEC|memfd_create|MFD_\w+|O_DIRECT|O_TMPFILE|O_PATH|O_NOATIME|prctl|PR_SET_\w+|"
    r"sched_setaffinity|sched_getaffinity|getrandom|GRND_\w+|accept4|SOCK_CLOEXEC|SOCK_NONBLOCK|MSG_NOSIGNAL|"
    r"pipe2|ppoll|vmsplice|fallocate|syncfs|statfs|fstatfs|pidfd_\w+|clone3|unshare|setns|"
    r"syscall|SYS_\w+|FS_IOC_\w+|MAP_POPULATE|MAP_HUGETLB|MADV_HUGEPAGE|mremap|gettid|getifaddrs|"
    r"statx|STATX_\w+|AT_EMPTY_PATH|sync_file_range|copy_file_range|openat2|renameat2|close_range|dup3|"
    r"posix_fadvise|SO_PEERCRED|TCP_USER_TIMEOUT|CLOCK_BOOTTIME|pthread_getattr_np|pthread_setaffinity_np|"
    r"sched_getcpu|MADV_DONTDUMP|MAP_FIXED_NOREPLACE|mlock2|malloc_trim|getauxval|"
    r"landlock_\w+|seccomp\w*|sd_notify)\b")
LINUX_PATHS = re.compile(r"(^|[^\w.])/(proc|sys)(/|$)")
LINUX_INCLUDES = ("platform/io_uring.h", "providers/uring_storage.h")

CUDA_HEADERS = re.compile(
    r"^(cuda|cublas|cufile|nvml|nccl|curand|cusparse|cusolver|cufft|nvrtc|nvtx|nvToolsExt|cooperative_groups|"
    r"mma\.h$|cub/|cuda/|thrust/|cutlass/|cute/|nv/)")
CUDA_WORDS = re.compile(
    r"\b(cuda[A-Z]\w*|CU[a-z]\w*|CU_[A-Z]\w*|CUDA_[A-Z]\w*|cublas[A-Z]\w*|cublasLt\w*|nccl[A-Z]\w*|"
    r"cufile\w*|cuFile\w*|nvml[A-Z]\w*|__global__|__device__|__host__|__shared__|__constant__|"
    r"__launch_bounds__)\b|\bcu[A-Z]\w*\s*\(|<<<")
CUDA_INCLUDES = ("providers/cuda/",)
CUDA_SUFFIXES = (".cu", ".cuh")

KERNEL_HEADERS = re.compile(r"^(ggml|kernels/(ggml|exl3|cutlass)/|llmp_exl3)")
# Neutral graph and selection code cannot choose vendors by enum, embedded
# identifier, device spelling or diagnostic either. Provenance comments remain
# outside the check; format names are interpreted by the format layer.
NEUTRAL_HOMES = ("src/ir/", "src/execution/")
KERNEL_WORDS = re.compile(r"\b\w*(ggml|exl3|cublas|cutlass)\w*\b", re.IGNORECASE)
NEUTRAL_VENDOR_WORDS = re.compile(r"\b\w*(cuda|nvidia|gb10(?!\d)|sm_?\d+[a-z]?)\w*\b", re.IGNORECASE)
# The format layer's names that carry a kernel library's (format/layout.h,
# format/encoding.h): layouts and encodings that GGML's and ExLlamaV3's
# formats define. Code outside STRICT_HOMES may name them.
FORMAT_WORDS = frozenset({"kGgmlBlocks", "kGgmlNvfp4Blocks", "kNvfp4GgmlBlocks", "kExl3Trellis",
                          "kExl3Tiles", "kGgmlRowPadding"})
# Format vocabulary in data, anywhere: the EXL3 checkpoint container and
# encoding name, the format layer's layout names, and GGUF's tokenizer keys.
FORMAT_STRINGS = re.compile(r"^(exl3|ggml_blocks|ggml_nvfp4_blocks|exl3_tiles|exl3_trellis)$", re.IGNORECASE)
GGUF_KEY = re.compile(r"\btokenizer\.ggml\.\w+")
# Only this evidence table may cite safe source-relative report paths. This
# exempts the literal's provenance data, never vendor identifiers or dispatch.
NUMERICAL_REPORT_LITERAL = re.compile(
    r'(?:^|[,{])\s*(?P<member>\.report)\s*=\s*"'
    r'(?P<path>docs/experiments/[A-Za-z0-9_./-]+\.(?:json|md))"\s*(?=[,}])',
    re.MULTILINE,
)

FAMILY_PATTERN = re.compile(
    r"(dsv4|gemma|qwen|deepseek|llama|mistral|dspark|(?<![a-z])ming|kimi|glm|mimo|nemotron|phi|cohere|minimax)",
    re.IGNORECASE,
)
IMPL_ID_PATTERN = re.compile(r'"((?:ggml|llmp|exl3|decode|reference)\.[^"]*)"')

DIMENSION_TABLE_FILES = frozenset({
    "src/kernels/common/nvfp4_gemm_band.h",  # F7d measured W4A4 GEMM row bands (F7c row-bands.json)
    "src/kernels/decode/affine_tiles.h",  # F11-2d measured KiB-per-SM thresholds, per device
    "src/kernels/exl3/packed_tuning.cc",
    "src/kernels/exl3/reconstruction_tuning.cc",
    "src/kernels/exl3/selected_source.cc",
    "src/kernels/exl3/upstream_gemv.cc",
    "src/kernels/exl3/validate.h",
    "src/kernels/ggml/measured_ranks.h",
    "src/kernels/ggml/mul_mat_cublas.cu",
    "src/kernels/ggml/ds4_attention_core.cuh",
    "src/kernels/ggml/ds4_product_original.cuh",
    "src/kernels/ggml/fattn_mma_q16.cuh",
    "src/kernels/ggml/hc_norm.cc",
    # Fixed-geometry legacy kernels' row widths (the gates' named constants).
    "src/kernels/ggml/legacy_row_geometry.h",
    "src/kernels/ggml/llmp_ops.h",
    "src/kernels/ggml/validate_ext.cc",
    "src/kernels/reference/decode.cc",
})

HARDWARE_AND_ALGORITHM_CONSTANTS = frozenset(range(65)) | frozenset({
    72, 75, 80, 90, 95, 96, 100, 112, 120, 121, 126, 127, 128, 136, 144, 160, 192,
    255, 256, 288, 320, 511, 512, 700, 800, 870, 890, 900, 1023, 1024,
    1200, 1210, 2048, 4096, 8192, 10000, 16384, 32768, 64512, 65535, 65536,
    88576, 101376, 131072, 16777216,
    576,  # GGML's compiled absorbed-MLA head, 512 + 64 (fattn-mma-f16.cuh <576, 512, ...>)
    89,  # CUDA compute capability 8.9 (Ada), upstream fattn.cu's vector-decode guard
    0x5410, 0x7632, 0x08040201, 0x48434131, 0x7fffffff, 0x80402010, 0xffffffff,
})
# CUDA compute capabilities times ten (sm_70 ... sm_121): the one family of
# values a `case` label above 512 may carry (capabilities.cc switches on them).
COMPUTE_CAPABILITIES = frozenset({700, 750, 800, 860, 870, 890, 900, 1000, 1030, 1200, 1210})
# Compiled kernel shapes above 512 that a capability or launcher may compare
# with == or !=: GGML's absorbed-MLA head of 576 (the 512-wide latent and the
# 64-wide rotary part; DeepSeek-V2/V3 and GLM share it), nothing else.
COMPILED_HEADS_ABOVE_512 = frozenset({576})
# file -> {value: why}. Derived constants (a CUDA grid limit times a tile, a
# shared-memory size) that one file legitimately computes. A value allowed
# here is allowed in that file only, and an entry the file no longer needs is
# itself a problem (check()), so the table stays exact.
FILE_CONSTANTS: dict[str, dict[int, str]] = {
    "src/kernels/reference/decode_fitq.cc": {
        0x01010101: "FITQ planar 1-bit fine mask across 4 byte lanes",
        0x03030303: "FITQ planar 2-bit fine mask across 4 byte lanes",
        0x04040404: "FITQ planar 3-bit fine bit-2 mask across 4 byte lanes",
        0x06060606: "FITQ planar 3-bit fine bits-1:2 mask across 4 byte lanes",
        0x07070707: "FITQ planar 3-bit fine mask across 4 byte lanes",
        0x0F0F0F0F: "FITQ packed 4-byte low-nibble mask for Q2/Q3/Q4 and f=4 fine bits",
        0x87878787: "FITQ SyAv coarse value-function mask (FORMAT.md §6.2)",
        0x7F800000: "IEEE-754 binary32 exponent mask for exact F16-to-F32 conversion",
        113: "IEEE-754 binary16 subnormal-to-binary32 exponent bias offset",
    },
    "src/kernels/decode/decode_fitq_math.cuh": {
        0x01010101: "FITQ planar 1-bit fine mask across 4 byte lanes",
        0x03030303: "FITQ planar 2-bit fine mask across 4 byte lanes",
        0x04040404: "FITQ planar 3-bit fine bit-2 mask across 4 byte lanes",
        0x06060606: "FITQ planar 3-bit fine bits-1:2 mask across 4 byte lanes",
        0x07070707: "FITQ planar 3-bit fine mask across 4 byte lanes",
        0x0F0F0F0F: "FITQ packed 4-byte low-nibble mask for Q2/Q3/Q4 and f=4 fine bits",
        0x80808080: "FITQ packed 4-byte sign-toggle mask converting uint8 to int8 (q - 128)",
        0x87878787: "FITQ SyAv coarse value-function mask (FORMAT.md §6.2)",
        0x229C08B7: "FITQ SyAv SWAR multiplier phase 0 (mirrors format/fitq.h kFitqSyAvK)",
        0x1721C301: "FITQ SyAv SWAR multiplier phase 1 (mirrors format/fitq.h kFitqSyAvK)",
        0x1CBE79B1: "FITQ SyAv SWAR multiplier phase 2 (mirrors format/fitq.h kFitqSyAvK)",
        0xEF93FDED: "FITQ SyAv SWAR multiplier phase 3 (mirrors format/fitq.h kFitqSyAvK)",
        0xA4B0A0D3: "FITQ Q2/Q3/Q4 SWAR multiplier K0 phase 0 (mirrors format/fitq.h kFitqK0)",
        0x56A38BFB: "FITQ Q2/Q3/Q4 SWAR multiplier K0 phase 1 (mirrors format/fitq.h kFitqK0)",
        0x67BC822D: "FITQ Q2/Q3/Q4 SWAR multiplier K0 phase 2 (mirrors format/fitq.h kFitqK0)",
        0xED744423: "FITQ Q2/Q3/Q4 SWAR multiplier K0 phase 3 (mirrors format/fitq.h kFitqK0)",
        0xCA260199: "FITQ Q3/Q4 SWAR multiplier K1 phase 0 (mirrors format/fitq.h kFitqK1)",
        0xE0A3BAE7: "FITQ Q3/Q4 SWAR multiplier K1 phase 1 (mirrors format/fitq.h kFitqK1)",
        0x30541CA5: "FITQ Q3/Q4 SWAR multiplier K1 phase 2 (mirrors format/fitq.h kFitqK1)",
        0x6764AA37: "FITQ Q3/Q4 SWAR multiplier K1 phase 3 (mirrors format/fitq.h kFitqK1)",
        32347: "FITQ t2/t2p5/t3 centre_256 (mirrors format/fitq.cc)",
        5376: "FITQ t3p5/fq3p5 centre_256 (mirrors format/fitq.cc)",
        7296: "FITQ t4/fq4/fq4p5 centre_256 (mirrors format/fitq.cc)",
        29312: "FITQ t5/fq5 centre_256 (mirrors format/fitq.cc)",
        28800: "FITQ t6 centre_256 (mirrors format/fitq.cc)",
        5760: "FITQ fq2/fq2p5 centre_256 (mirrors format/fitq.cc)",
        4864: "FITQ fq3 centre_256 (mirrors format/fitq.cc)",
        24960: "FITQ fq5p5 centre_256 (mirrors format/fitq.cc)",
        30720: "FITQ fq6 centre_256 (mirrors format/fitq.cc)",
    },
    "src/kernels/reference/tfq6_ref.cc": {
        0x01010101: "TFQ6 planar 1-bit fine / bias broadcast mask across 4 byte lanes",
        0x03030303: "TFQ6 planar 2-bit fine mask across 4 byte lanes",
        0x0F0F0F0F: "TFQ6 packed 4-byte low-nibble mask for IH-4 SWAR sums and f=4 fine bits",
        0x80808080: "TFQ6 unsigned-to-signed int8x4 XOR bias",
        0x7FC00000: "IEEE-754 binary32 quiet NaN canonical bit pattern",
        0x7FFF: "IEEE-754 binary32-to-BF16 round-to-nearest-even rounding bias",
        0x7F800000: "IEEE-754 binary32 exponent mask for exact F16-to-F32 conversion",
        125: "TFQ6 normative decoded signed int8 weight bound [-125, +125]",
    },
    "src/kernels/decode/tfq6_common.cuh": {
        0x9E375A5A: "TFQ6 IH-4 SWAR initial 18-bit trellis seed (TensorFold tfq6_format.zig)",
        0x3FFFF: "TFQ6 IH-4 SWAR 18-bit state mask",
        0x01010101: "TFQ6 planar 1-bit fine / bias broadcast mask across 4 byte lanes",
        0x03030303: "TFQ6 planar 2-bit fine mask across 4 byte lanes",
        0x0F0F0F0F: "TFQ6 packed 4-byte low-nibble mask for IH-4 SWAR sums and f=4 fine bits",
        0x80808080: "TFQ6 unsigned-to-signed int8x4 XOR bias",
        92: "TFQ6 rate_x2=5 bias_byte (tfq6_format.zig)",
        93: "TFQ6 rate_x2=6 bias_byte (tfq6_format.zig)",
        98: "TFQ6 rate_x2=1..4 bias_byte (tfq6_format.zig)",
        0x6A09E667: "TFQ6 IH-4 SWAR m0[0] multiplier (tfq6_format.zig)",
        0xBB67AE85: "TFQ6 IH-4 SWAR m0[1] multiplier (tfq6_format.zig)",
        0x3C6EF373: "TFQ6 IH-4 SWAR m0[2] multiplier (tfq6_format.zig)",
        0xA54FF53B: "TFQ6 IH-4 SWAR m0[3] multiplier (tfq6_format.zig)",
        0x510E527F: "TFQ6 IH-4 SWAR m1[0] multiplier (tfq6_format.zig)",
        0x9B05688D: "TFQ6 IH-4 SWAR m1[1] multiplier (tfq6_format.zig)",
        0x1F83D9AB: "TFQ6 IH-4 SWAR m1[2] multiplier (tfq6_format.zig)",
        0x5BE0CD19: "TFQ6 IH-4 SWAR m1[3] multiplier (tfq6_format.zig)",
        0x3D99999A: "TFQ6 rate_x2=1 unit F32 bit pattern (tfq6_format.zig)",
        0x3DC28F5C: "TFQ6 rate_x2=2 unit F32 bit pattern (tfq6_format.zig)",
        0x3DD1EB85: "TFQ6 rate_x2=3 unit F32 bit pattern (tfq6_format.zig)",
        0x3DE56042: "TFQ6 rate_x2=4 unit F32 bit pattern (tfq6_format.zig)",
        0x3DC7AE14: "TFQ6 rate_x2=5 unit F32 bit pattern (tfq6_format.zig)",
        0x3DD91687: "TFQ6 rate_x2=6 unit F32 bit pattern (tfq6_format.zig)",
        0x3DCCCCCD: "TFQ6 rate_x2=7 unit F32 bit pattern (tfq6_format.zig)",
        0x3D54FDF4: "TFQ6 rate_x2=8 unit F32 bit pattern (tfq6_format.zig)",
        0x3CFDF3B6: "TFQ6 rate_x2=9..10 unit F32 bit pattern (tfq6_format.zig)",
        0x3D1374BC: "TFQ6 rate_x2=11 unit F32 bit pattern (tfq6_format.zig)",
        0x3D16BB99: "TFQ6 rate_x2=12 unit F32 bit pattern (tfq6_format.zig)",
    },
    "src/kernels/decode/tfq6_moe.cu": {
        2304: "TFQ6 A8 MMA SMEM buffer size: 16 rows x 144 B padded stride",
    },
    "src/kernels/decode/decode_nvfp4.cu": {
        0x77777777: "NVFP4 packed 8-nibble E2M1 magnitude bitmask (strips nibble sign bits for all-zero row detection)",
    },
    # FA2's retained traits header keeps its upstream __CUDA_ARCH__ >= 750 guard.
    "src/kernels/ggml/fa2_kernel_traits.h": {750: "upstream FA2's __CUDA_ARCH__ >= 750 ldmatrix guard"},
    "src/kernels/ggml/mxfp4_mxfp8_mma.cu": {
        0x0F0F0F0F: "MXFP4 packed 4-byte low-nibble E2M1 bitmask for mxf8f6f4 block-scaled MMA",
        0x3C3C3C3C: "MXFP4 packed 4-byte high-nibble E2M1 container bitmask (bits [5:2]) for mxf8f6f4 MMA",
    },
    "src/kernels/ggml/q4k_q80_int8_mma_common.cuh": {
        0x0F0F0F0F: "GGML Q4_K/Q5_K/Q6_K/IQ4 packed 4-byte low-nibble bitmask for INT8 MMA",
        0x30303030: "GGML Q4_K/Q5_K/Q6_K packed 4-byte upper-2-bit bitmask",
        0x3F3F3F3F: "GGML Q4_K/Q5_K packed 4-byte 6-bit scale/min bitmask (unpack_scales_q45_K)",
        0x08080808: "GGML IQ4_NL/IQ4_XS packed 4-byte LUT half-select bitmask (bit 3 of nibble)",
        0x000F000F: "GGML IQ4_NL/IQ4_XS nibble-pack mask for __byte_perm LUT selector",
        0x00F000F0: "GGML IQ4_NL/IQ4_XS nibble-pack mask for __byte_perm LUT selector",
        0x7777: "GGML IQ4_NL/IQ4_XS 4-nibble __byte_perm 3-bit index mask",
        0xBFAD9881: "GGML kvalues_iq4nl[0..3] signed int8 LUT packed for __byte_perm (-127,-104,-83,-65)",
        0xF6EADDCF: "GGML kvalues_iq4nl[4..7] signed int8 LUT packed for __byte_perm (-49,-35,-22,-10)",
        0x26190D01: "GGML kvalues_iq4nl[8..11] signed int8 LUT packed for __byte_perm (1,13,25,38)",
        0x71594535: "GGML kvalues_iq4nl[12..15] signed int8 LUT packed for __byte_perm (53,69,89,113)",
        84: "sizeof(block_q2_K) exact on-disk block size in bytes",
        110: "sizeof(block_q3_K) exact on-disk block size in bytes",
        176: "Q8_0/Q5_K SMEM row stride (11 x 16 B = 44 uint32s): 0 bank conflicts",
        210: "sizeof(block_q6_K) exact on-disk block size in bytes",
    },
    "src/kernels/ggml/q4k_q80_int8_mma.cuh": {
        98816: "Minimum opt-in SMEM per block (96 KiB + 512 B) for 128x128 INT8 MMA kernels",
    },
    "src/kernels/ggml/q4k_q80_int8_mma.cu": {
        0x08080808: "GGML Q4_0 packed 4-byte unsigned-to-signed offset (-8) for m16n8k32 INT8 MMA",
        0x0F0F0F0F: "GGML Q4_0/Q4_1/Q5_0/Q5_1/Q4_K packed 4-byte low-nibble bitmask for m16n8k32 INT8 MMA",
        0x00100000: "GGML Q5_0/Q5_1 byte-2 5th-bit mask (bit 20) in UnpackQ5Lo/UnpackQ5Hi",
        0x10000000: "GGML Q5_0/Q5_1 byte-3 5th-bit mask (bit 28) in UnpackQ5Lo/UnpackQ5Hi",
        0x10101010: "GGML Q5_0 packed 4-byte unsigned-to-signed offset (-16) for m16n8k32 INT8 MMA",
        176: "Q8_0 SMEM row stride (11 x 16 B = 44 uint32s): 0 bank conflicts for 4 x 34 B + alignment shift",
        4096: "Measured GB10 Q3_K/IQ4_XS dense MMA crossover (Q3_K wins +1.4..21.9% at M>=4096; IQ4_XS wins +1..48% at M>=4096)",
        6144: "Measured GB10 IQ4_NL dense MMA crossover (wins +29..39% at M>=6144 without regressing M<=4096)",
    },
    "src/kernels/ggml/q5k_q6k_int8_mma.cu": {
        0x0F0F0F0F: "GGML Q5_K/Q6_K packed 4-byte low-nibble bitmask for INT8 MMA",
        0x10101010: "GGML Q5_K packed 4-byte 5th-bit bitmask (bit 4) for m16n8k32 INT8 MMA",
        0x20202020: "GGML Q6_K packed 4-byte unsigned-to-signed offset (-32) for m16n8k16 INT8 MMA",
        0x30303030: "GGML Q6_K packed 4-byte upper-2-bit bitmask",
        208: "sizeof(block_q6_K) offset of super-block half scale `d` (ql[128]+qh[64]+scales[16])",
        224: "Q6_K 2-CTA/SM SMEM row stride (14 x 16 B >= 14 + 210 B, keeps SMEM <= 48 KiB)",
        240: "Q6_K bank-conflict-free SMEM row stride (15 x 16 B = 60 uint32s)",
    },
    "src/kernels/ggml/q2k_q3k_int8_mma.cu": {
        0x01010101: "GGML Q2_K packed 4-byte ones vector for D2S6 last-quarter activation sum MMA",
        0x03030303: "GGML Q2_K/Q3_K packed 4-byte 2-bit low-quant bitmask for m16n8k16 INT8 MMA",
        0x04040404: "GGML Q3_K packed 4-byte 3rd-bit mask and -4 zero-point bias for m16n8k16 INT8 MMA",
        0x0F0F0F0F: "GGML Q3_K packed 4-byte low-nibble scale bitmask",
        0x20202020: "GGML Q3_K packed 4-byte unsigned-to-signed scale offset (-32)",
        0x30303030: "GGML Q3_K packed 4-byte upper-2-bit scale bitmask",
        104: "sizeof(block_q3_K) byte offset of scales[8..11] (hmask[32]+qs[64]+8)",
        108: "sizeof(block_q3_K) byte offset of super-block half scale `d` (hmask[32]+qs[64]+scales[12])",
    },
    "src/kernels/ggml/iq4_int8_mma.cu": {
        0x0F0F0F0F: "GGML IQ4_NL/IQ4_XS packed 4-byte low-nibble bitmask for m16n8k32 INT8 MMA",
    },
    "src/kernels/ggml/vecq.cu": {
        0x3F3F: "GGML Q4_K/Q5_K packed low-6-bit scale/min bitmask (vecdotq.cuh)",
        0x0F0F: "GGML Q4_K/Q5_K packed high-nibble scale/min bitmask (vecdotq.cuh)",
        0xC0C0: "GGML Q4_K/Q5_K packed top-2-bit scale/min bitmask (vecdotq.cuh)",
        0x0F0F0F0F: "GGML Q4_K/Q5_K/Q6_K packed 4-byte low-nibble bitmask for INT8 MMA",
        0x01010101: "GGML Q5_K packed 4-byte 5th-bit mask for m16n8k32 INT8 MMA",
        0x03030303: "GGML Q6_K packed 4-byte high-2-bit mask for m16n8k16 INT8 MMA",
        0x04040404: "GGML Q3_K packed 4-byte 3rd-bit mask and -4 zero-point bias (vecdotq.cuh)",
        0x20202020: "GGML Q6_K packed 4-byte sign-bit mask (q6 - 32) for m16n8k16 INT8 MMA",
        0x1F1F1F1F: "GGML Q6_K packed 4-byte low-5-bit magnitude mask for m16n8k16 INT8 MMA",
    },
    # XM5: the block-FP8 GEMM's measured tile and swizzle bands (row counts
    # the fp8_tiles screens measured on the GB10, docs/experiments/m35-xm5).
    "src/kernels/decode/fp8_gemm.cu": {
        384: "largest measured row count of the 64-row tile's half-SM grid band (XM5)",
        896: "seven 128-row tiles, below the measured swizzle-2 band (XM5)",
    },
    # Q35PF: GroupedPipeKernel's shared-memory stages (64 or 128 rows of 40
    # padded elements, kTileK + 8); its constexpr kStride also makes the
    # tile kernel's equal 64 x 40 stage evaluable.
    "src/kernels/decode/templates.cuh": {
        2560: "shared-memory stage of 64 rows of kTileK + 8 elements (Q35PF)",
        5120: "shared-memory stage of 128 rows of kTileK + 8 elements (Q35PF)",
        0x64006400: "IEEE-754 F16x2 1024.0 magic constant for 4-bit nibble-to-F16 decode",
    },
    # Pre-M4 A2: Bf16GroupedPipeKernel's shared-memory stage (128 rows of
    # kBK + 8 = 40 padded BF16 elements for conflict-free ldmatrix.m8n8.x4).
    "src/kernels/decode/decode_dense.cu": {
        5120: "shared-memory stage of 128 rows of kBK + 8 elements (Bf16GroupedPipeKernel)",
    },
    "src/kernels/ggml/fa2_prefill_kernels.cu": {102400: "100 KiB of shared memory a multiprocessor on sm_86 and sm_121 (the bands' devices), for the mask stage's occupancy check"},
    # Bit patterns: IEEE-754 / bfloat16 / FP8 / E8M0 masks, signs, NaNs and
    # infinities, the order-preserving sign flip, and codebook constants that
    # a format or an upstream decoder defines. They are not dimensions; the
    # suffix (U, u, ULL) no longer hides them from the check.
    "src/kernels/decode/decode_iq1.cu": {
        0x00f0: "IQ1 scale nibble mask (bits 4-7 of the gathered scale word)",
        0x0f00: "IQ1 scale nibble mask (bits 8-11 of the gathered scale word)",
        0xf000: "IQ1 scale nibble mask (bits 12-15 of the gathered scale word)",
    },
    "src/kernels/decode/decoders.cuh": {0xFFFF0000: "bfloat16 pair: the high half's bits are an F32 already"},
    "src/kernels/device/float_formats.cuh": {
        0x7FC00000: "F32 quiet NaN bit pattern",
        0xC8643210: "E2M1 magnitudes times two (0 1 2 3 4 6 8 12), one nibble each",
        0x00400000: "F32 bit pattern of 2^-127 (the E8M0 code 0)",
    },
    "src/kernels/ggml/attention_f32.cu": {
        0x8000: "F16 negative-zero pattern, the mask row's skip marker",
        0x100000000: "fake device address for a plan-only descriptor (never dereferenced)",
        0x200000000: "fake device address for a plan-only descriptor (never dereferenced)",
        0x1000000000: "fake device address for a plan-only workspace (never dereferenced)",
    },
    "src/kernels/ggml/llmp_fused.cu": {
        0x7fc00000: "F32 quiet NaN bit pattern",
        0xffff0000: "bfloat16 pair: the high half's bits are an F32 already",
    },
    "src/kernels/ggml/llmp_moe.cu": {0x7fc00000: "F32 quiet NaN bit pattern"},
    "src/kernels/device/mxfp8_quant.cuh": {
        0x7fffff: "F32 mantissa mask",
        253: "largest E8M0 scale code the quantizer emits (keeps the inverse scale finite)",
        254: "E8M0 code 254, so 254 - e is the inverse scale's biased exponent",
    },
    "src/kernels/ggml/qsa_sparse.cu": {0x80000000: "F32 sign bit, for the order-preserving key flip"},
    "src/kernels/reference/decode_exl3.cc": {
        0x8FFF8FFF: "EXL3 decode_3inst<0..2> lop3 mask (upstream codebook definition)",
        0x3B603B60: "EXL3 decode_3inst<0..2> lop3 xor constant (upstream codebook definition)",
        89226354: "EXL3 decode_3inst<0> LCG multiplier (upstream codebook definition)",
        64248484: "EXL3 decode_3inst<0> LCG increment (upstream codebook definition)",
        0xCBAC1FED: "EXL3 decode_3inst<1> (mcg) multiplier (upstream codebook definition)",
        0x83DCD12D: "EXL3 decode_3inst<2> (mul1) multiplier (upstream codebook definition)",
        0x6400: "__dp4a addend whose low 16 bits are an F16 in [1024, 2047] (upstream mul1)",
        0x1EEE: "F16 multiplier of the mul1 __hfma, 1774 * 2^-18 (upstream definition)",
        0xC931: "F16 addend of the mul1 __hfma, -10.3828125 (upstream definition)",
        0x7E00: "F16 quiet NaN, for a codebook that does not exist",
    },
    "src/kernels/decode/decode_mixed.cu": {
        0x83DCD12D: "EXL3 decode_3inst<2> (mul1) multiplier (upstream codebook definition)",
        0x1EEE: "F16 multiplier of the mul1 __hfma, 1774 * 2^-18 (upstream definition)",
        0xC931: "F16 addend of the mul1 __hfma, -10.3828125 (upstream definition)",
    },
    "src/kernels/decode/nvfp4_w4a8.cu": {
        0x7777: "E2M1 magnitude bits of four nibble selectors (__byte_perm reads 3 bits each)",
        0x03020100: "E2M1 magnitudes x 2 for codes 0-3 (0, 1, 2, 3) as int8 bytes",
        0x0C080604: "E2M1 magnitudes x 2 for codes 4-7 (4, 6, 8, 12) as int8 bytes",
        0xFDFEFF00: "their negations for codes 8-11 (0, -1, -2, -3) as int8 bytes",
        0xF4F8FAFC: "their negations for codes 12-15 (-4, -6, -8, -12) as int8 bytes",
        0x3210: "__byte_perm identity selector of four bytes",
        0x8888: "E2M1 sign bits of four nibbles",
    },
    "src/kernels/decode/nvfp4_w4a8_fp4.cu": {
        0xC8643210: "E2M1 magnitudes x 2 (0, 1, 2, 3, 4, 6, 8, 12) as nibbles",
    },
    "src/kernels/decode/dequant_gemm.cc": {
        67: "cuBLASLt Blackwell TMA GEMM algorithm ID (CUBLASLT_ALGO_CONFIG_ID)",
    },
    "src/kernels/exl3/recon_gemm.cc": {
        67: "cuBLASLt Blackwell TMA GEMM algorithm ID (CUBLASLT_ALGO_CONFIG_ID)",
    },
    "src/kernels/decode/i16_products.cu": {
        32512: "signed16 two-plane quantizer clamp 127 * 256 bounds exact DP4A integer sums",
    },
    "src/kernels/decode/decode_pq2_pipe.cu": {
        0x03030303: "four-byte 2-bit PQ2_0 code mask for m16n8k32 INT8 MMA",
        0x7F7F7F7F: "four-byte +127 addend for borrow-free (c - 1) int8 mapping",
        0x80808080: "four-byte sign-bit XOR mask completing borrow-free (c - 1) int8 mapping",
    },
    "src/kernels/decode/decode_q8_0.cu": {
        0x4B000000: "IEEE-754 F32 bit pattern of 2^23 (8388608.0f) for exact int8-to-float conversion",
        0x80808080: "four-byte sign-bit XOR mask mapping signed int8 [-128,127] to unsigned [0,255]",
        0x7540: "__byte_perm selector inserting byte 0 into IEEE-754 2^23 magic exponent",
        0x7541: "__byte_perm selector inserting byte 1 into IEEE-754 2^23 magic exponent",
        0x7542: "__byte_perm selector inserting byte 2 into IEEE-754 2^23 magic exponent",
        0x7543: "__byte_perm selector inserting byte 3 into IEEE-754 2^23 magic exponent",
    },
    "src/kernels/decode/decode_affine.cu": {
        0x8888: "packed 4-bit symmetric zero-point nibble pattern (four 8s)",
        254: "E8M0 code 254, so 254 - e is the inverse scale's biased exponent",
        0x7F800000: "F32 infinity bit pattern: the bound of the finite test on the magnitude bits",
    },
    "src/kernels/decode/decode_affine_common.cuh": {
        0x64006400: "F16 pair of 1024.0 (the magic exponent a 4-bit code is ORed into)",
        0x43004300: "BF16 pair of 128.0 (the magic exponent a 4-bit code is ORed into)",
        0x000F000F: "4-bit code mask in each half of a pair",
        0x7FFF: "IEEE-754 BF16 magnitude mask (clears sign bit)",
        0x3880: "IEEE-754 BF16 normal lower bound for exact F16 conversion (2^-14)",
        0x4580: "IEEE-754 BF16 upper bound so 8 * scale stays within finite F16",
    },
    "src/kernels/decode/decode_affine_pipe.cu": {
        0x64006400: "F16 pair of 1024.0 (the magic exponent a 4-bit code is ORed into)",
        0x000F000F: "4-bit code mask in each half of a pair",
    },
    "src/kernels/decode/decode_affine_zp_frac.cu": {
        0x000F000F: "4-bit code mask in each half of a pair",
        0x0F0F0F0F: "4-bit packed nibble bitmask for fractional_q4 W4A8 dp4a unpack",
        0x78787878: "four-byte +120 addend for borrow-free (q - 8) int8 mapping in m16n8k32 INT8 MMA",
        0x80808080: "four-byte sign-bit XOR mask completing borrow-free (q - 8) int8 mapping in m16n8k32 INT8 MMA",
    },
    "src/kernels/ggml/fattn_vec_quant.cu": {
        0x6400: "IEEE-754 F16 1024.0 magic constant for 4-bit nibble-to-F16 decode",
    },
    "src/kernels/decode/launch.h": {
        4194240: "grid y 65535 times 64 rows per tile",
        5120: "NVFP4 vector kernels' wide-output band edge, measured on the GB10 (F7c)",
    },
    "src/kernels/exl3/validate.cc": {
        896: "smallest measured fused/reconstruct crossover size, 896 x 896 values (DevThresh)",
        4864: "middle measured crossover size, 4,864 x 896 values (DevThresh)",
        14336: "largest measured crossover size, 4,096 x 14,336 values (DevThresh)",
        768: "rows from which the fused path won in the largest size class (DevThresh)",
        129: "first row past the GB10's unfused range of 64 to 128 rows (DevThresh)",
    },
    "src/kernels/ggml/capabilities.cc": {
        1048545: "65535 grid blocks times 16, less 15 (batch grid limit)",
        67107840: "65535 grid blocks times 1024 rows per block",
        4194240: "65535 grid blocks times 64 rows per tile",
        1048560: "65535 grid blocks times 16 columns per block",
        34359738352: "32-bit problem (2^31 - 1) times 16: padded rows times K bound of the NVFP4 GEMM",
    },
    "src/kernels/ggml/conv2d_tiled.cu": {
        0x7f800000: "F32 infinity bit pattern: the bound of the NaN test on the magnitude bits",
        0x7fff: "round-to-nearest-even bias for F32 to bfloat16",
        0x100000000: "fake device address for a plan-only descriptor (never dereferenced)",
        0x200000000: "fake device address for a plan-only descriptor (never dereferenced)",
        0x300000000: "fake device address for a plan-only descriptor (never dereferenced)",
        0x400000000: "fake device address for a plan-only workspace (never dereferenced)",
        6912: "patch tile shared bytes (216 pixels x 16 channels x 2)",
        1152: "tile output columns (128) times 9 taps",
        36864: "weight tile shared bytes",
        87552: "two-stage shared bytes",
        2304: "weight rows times 2",
    },
    "src/kernels/ggml/llmp_ops.cc": {
        67107840: "65535 grid blocks times 1024 rows per block",
        49024: "default 48 KiB shared memory less 32 warp maxima",
        1048560: "65535 grid blocks times 16 columns per block",
        4194240: "65535 grid blocks times 64 rows per tile",
    },
    "src/kernels/device/sample_rows.cuh": {
        0xFF800000: "F32 negative-infinity bit pattern",
        0x80000000: "F32 sign bit, for the order-preserving key flip",
        0xD2511F53: "Philox4x32 round multiplier 0 (Salmon et al., SC11)",
        0xCD9E8D57: "Philox4x32 round multiplier 1 (Salmon et al., SC11)",
        0x9E3779B9: "Philox4x32 key increment 0, the golden ratio as a 32-bit fraction",
        0xBB67AE85: "Philox4x32 key increment 1, sqrt(3) - 1 as a 32-bit fraction",
    },
    "src/kernels/ggml/llmp_ops.cu": {
        640: "32 lanes times the wide lane stride",
        0x7fc00000: "F32 quiet NaN bit pattern",
        0xFF800000: "F32 negative-infinity bit pattern",
        0xffff0000: "bfloat16 pair: the high half's bits are an F32 already",
    },
    "src/kernels/ggml/mqa_sparse.cu": {
        8704: "key tile times its padded stride",
        0x80000000: "F32 sign bit, for the order-preserving key flip",
        0xff800000: "F32 negative-infinity bit pattern",
    },
    "src/kernels/ggml/outa.cu": {40960: "output-A shared-memory staging bytes"},
    "src/kernels/ggml/topk_moe.h": {16776960: "65535 grid blocks times a width tile of 256"},
    "src/kernels/ggml/validate.cc": {1048545: "65535 grid blocks times 16, less 15 (batch grid limit)"},
}
# The integer suffixes (u, l, ul, ull, z, uz) belong to the token: a suffixed
# literal such as 16384u must not slip past the check.
NUMBER_LITERAL_PATTERN = re.compile(
    r"\b(?<![.\w])(0[xX][0-9a-fA-F']+[uUlLzZ]*|0[bB][01']+[uUlLzZ]*|\d[\d'.eEpP+-]*[uUlLzZ]*)\b")
CONSTEXPR_INT_DEF_PATTERN = re.compile(
    r"\bconstexpr\s+(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|"
    r"unsigned(?:\s+int|\s+long(?:\s+long)?)?|int|long(?:\s+long)?)\s+"
    r"([A-Za-z_]\w*)\s*=\s*([^;]+);"
)
_CONST_ATOM = r"(?:[A-Za-z_]\w*|0[xX][0-9a-fA-F']+[uUlLzZ]*|0[bB][01']+[uUlLzZ]*|\d[\d']*[uUlLzZ]*)"
CONST_EXPR_PATTERN = re.compile(
    rf"(?<![.\w])(?:\(\s*)*{_CONST_ATOM}(?:\s*(?:\*|\+|-|<<|>>)\s*(?:\(\s*)*{_CONST_ATOM}(?:\s*\))*)+(?:\s*\))*"
    rf"|(?<![.\w]){_CONST_ATOM}"
)
# "x / N == M" and "(x >> S) == M" are "x == N * M" and "x == M << S" spelled
# to avoid the comparison rule (with "x % N == 0" or a mask beside them), in
# either order and with or without parentheses or spaces.
_OPERAND = r"[A-Za-z_][\w.\[\]]*(?:->[\w.\[\]]+)*(?:\s*\))?"
QUOTIENT_COMPARISON = re.compile(
    rf"(?<![\w.]){_OPERAND}\s*(?P<op>/|>>)\s*(?P<by>{_CONST_ATOM})(?![\w.(])\s*\)*\s*(?P<cmp>==|!=)\s*\(?\s*(?P<to>{_CONST_ATOM})(?![\w.(])"
    rf"|(?<![\w.])(?P<to2>{_CONST_ATOM})\s*(?P<cmp2>==|!=)\s*\(?\s*{_OPERAND}\s*(?P<op2>/|>>)\s*(?P<by2>{_CONST_ATOM})(?![\w.(*])"
)
# "x >= N && x <= N" is "x == N" (either order, either bound first).
RANGE_EQUALITY = re.compile(
    rf"(?<![\w.])(?P<x>{_OPERAND})\s*(?:>=\s*(?P<lo>{_CONST_ATOM})(?![\w.(])\s*&&\s*(?P=x)\s*<=\s*(?P<hi>{_CONST_ATOM})"
    rf"|<=\s*(?P<hi2>{_CONST_ATOM})(?![\w.(])\s*&&\s*(?P=x)\s*>=\s*(?P<lo2>{_CONST_ATOM}))(?![\w.(])"
)
# "(x ^ N) == 0" and "!(x ^ N)" are "x == N" (either order, either side of ==).
XOR_EQUALITY = re.compile(
    rf"(?<![\w.])(?:!\s*\(\s*(?:{_OPERAND}\s*\^\s*(?P<n1>{_CONST_ATOM})|(?P<n2>{_CONST_ATOM})\s*\^\s*{_OPERAND})\s*\)"
    rf"|\(\s*(?:{_OPERAND}\s*\^\s*(?P<n3>{_CONST_ATOM})|(?P<n4>{_CONST_ATOM})\s*\^\s*{_OPERAND})\s*\)\s*(?:==|!=)\s*0(?![\w.])"
    rf"|(?<![\w.])0\s*(?:==|!=)\s*\(\s*(?:{_OPERAND}\s*\^\s*(?P<n5>{_CONST_ATOM})|(?P<n6>{_CONST_ATOM})\s*\^\s*{_OPERAND})\s*\))"
)
# A constexpr function of no arguments that returns an integer constant (a
# width spelled as a function), and a std::array whose size is a constant.
CONSTEXPR_WIDTH_FN = re.compile(
    r"\b(?:constexpr|consteval)\s+(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|"
    r"unsigned(?:\s+int|\s+long(?:\s+long)?)?|int|long(?:\s+long)?)\s+"
    r"([A-Za-z_]\w*)\s*\(\s*(?:void)?\s*\)\s*(?:noexcept\s*)?\{\s*return\s+([^;]+);\s*\}"
)
STD_ARRAY_DECL = re.compile(
    r"\bstd::array\s*<[^;{}]*?,\s*([^,;<>{}]+?)\s*>\s*([A-Za-z_]\w*)\s*[;={(]"
)
_CONST_TOKEN_PATTERN = re.compile(
    r"0[xX][0-9a-fA-F']+[uUlLzZ]*|0[bB][01']+[uUlLzZ]*|\d[\d']*[uUlLzZ]*|[A-Za-z_]\w*|<<|>>|[()+*\-]"
)

INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:([<"])([^>"]+)[>"]|([A-Za-z_]\w*))', re.MULTILINE)
DEFINE = re.compile(r'^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+[<"]([^>"]+)[>"]', re.MULTILINE)
MACRO = "<macro>"
# Where split's plain code may end: a comment, a literal or a number.
NEXT_SPECIAL = re.compile(r"[/\"']|(?<!\w)\d")
RAW_PREFIXES = ("R", "u8R", "uR", "UR", "LR")


def _word_char(c: str) -> bool:
    return c.isalnum() or c == "_"


def _starts_number(text: str, i: int) -> bool:
    return text[i].isdigit() and (i == 0 or not _word_char(text[i - 1]))


def _literal_end(text: str, i: int, quote: str) -> int:
    """The offset just past the literal opened by `quote` at i (at the line's end if it is not closed)."""
    j = i + 1
    while j < len(text) and text[j] != quote and text[j] != "\n":
        j += 2 if text[j] == "\\" else 1
    return min(j + 1, len(text))


def split(text: str) -> tuple[str, str, str]:
    """Three views of a C++ or CUDA source, each as long as the text and with its line breaks.

    code: comments and literals blanked; strings: only string literals'
    contents kept; plain: comments blanked, everything else kept.
    Character literals are code in no view but plain; numbers with digit
    separators (1'000) are code.
    """
    views: tuple[list[str], list[str], list[str]] = ([], [], [])
    i, n = 0, len(text)

    def keep(chunk: str, as_code: bool, as_string: bool, as_plain: bool) -> None:
        blank = re.sub(r"[^\n]", " ", chunk)
        for view, kept in zip(views, (as_code, as_string, as_plain)):
            view.append(chunk if kept else blank)

    def keep_string(start: int, body_end: int, end: int) -> None:
        keep(text[start:start + 1], False, False, True)
        keep(text[start + 1:body_end], False, True, True)
        keep(text[body_end:end], False, False, True)

    while i < n:
        c = text[i]
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            keep(text[i:end], False, False, False)
            i = end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            keep(text[i:end], False, False, False)
            i = end
        elif c == '"':
            start = i
            while start > 0 and _word_char(text[start - 1]):
                start -= 1
            open_paren = text.find("(", i + 1)
            if text[start:i] in RAW_PREFIXES and open_paren >= 0:
                delimiter = text[i + 1:open_paren]
                close = text.find(")" + delimiter + '"', open_paren + 1)
                body_end = n if close < 0 else close + len(delimiter) + 1
                end = min(body_end + 1, n)
            else:
                end = _literal_end(text, i, '"')
                body_end = end - 1 if end > i + 1 and text[end - 1] == '"' else end
            keep_string(i, body_end, end)
            i = end
        elif c == "'":
            end = _literal_end(text, i, "'")
            keep(text[i:end], False, False, True)
            i = end
        elif _starts_number(text, i):
            # A preprocessing number: digits, letters, underscores, dots,
            # digit separators, and signs after an exponent.
            j = i + 1
            while j < n and (_word_char(text[j]) or text[j] in ".'" or
                             (text[j] in "+-" and text[j - 1] in "eEpP")):
                j += 1
            keep(text[i:j], True, False, True)
            i = j
        else:
            special = NEXT_SPECIAL.search(text, i + 1)
            j = special.start() if special else n
            keep(text[i:j], True, False, True)
            i = j
    code, strings, plain = ("".join(view) for view in views)
    return code, strings, plain


def includes(plain: str) -> list[tuple[int, str]]:
    """(offset, name) of each #include in `plain` (comments blanked, strings kept).

    An include through a macro is the path the file #defines it as, or MACRO
    followed by the macro's name when the file does not.
    """
    defined = {m.group(1): m.group(2) for m in DEFINE.finditer(plain)}
    found = []
    for m in INCLUDE.finditer(plain):
        if m.group(3) is not None:
            found.append((m.start(), defined.get(m.group(3), MACRO + m.group(3))))
        else:
            found.append((m.start(), m.group(2)))
    return found


def normalized(name: str, header: str) -> str:
    """An include as a path under src/: a relative one resolved against the including file `name`."""
    if header.startswith(MACRO):
        return header
    if header.startswith(("./", "../")):
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), header))
        return resolved[len(SCOPE):] if resolved.startswith(SCOPE) else resolved
    header = posixpath.normpath(header)
    return header[len(SCOPE):] if header.startswith(SCOPE) else header


def kernel_source(path: str) -> str | None:
    """The kernel source a path under src/ (or a src/-relative include) belongs to, if any."""
    path = path[len(SCOPE):] if path.startswith(SCOPE) else path
    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "kernels" and parts[1] in KERNEL_SOURCES:
        return parts[1]
    return None


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _in_exempt_arch_call(code: str, start: int) -> bool:
    """True when `code[start:]` is an argument to a compiled-SASS, log, hash or cache-key call."""
    depth = 0
    i = start - 1
    while i >= 0:
        c = code[i]
        if c == ")":
            depth += 1
        elif c == "(":
            if depth == 0:
                j = i - 1
                while j >= 0 and code[j].isspace():
                    j -= 1
                end = j + 1
                while j >= 0 and _word_char(code[j]):
                    j -= 1
                return code[j + 1:end] in ARCH_EXEMPT_CALLS
            depth -= 1
        elif c in ";{}":
            return False
        i -= 1
    return False


def _parse_int_atom(tok: str, env: dict[str, tuple[int, list[int]]]) -> tuple[int, list[int]] | None:
    tok = tok.strip()
    if tok in env:
        return env[tok]
    clean = re.sub(r"[uUlLzZ]+$", "", tok.replace("'", ""))
    if re.fullmatch(r"0[xX][0-9a-fA-F]+|0[bB][01]+|\d+", clean):
        try:
            v = int(clean, 0)
            return v, [v]
        except ValueError:
            return None
    return None


def _eval_const_expr(expr: str, env: dict[str, tuple[int, list[int]]]) -> tuple[int, list[int], bool] | None:
    tokens = _CONST_TOKEN_PATTERN.findall(expr)
    if not tokens or re.sub(r"\s+", "", "".join(tokens)) != re.sub(r"\s+", "", expr):
        return None
    rebuilt: list[str] = []
    factors: list[int] = []
    for t in tokens:
        if t in ("(", ")", "+", "-", "*", "<<", ">>"):
            rebuilt.append(t)
        else:
            parsed = _parse_int_atom(t, env)
            if parsed is None:
                return None
            rebuilt.append(str(parsed[0]))
            factors.extend(parsed[1])
    try:
        val = eval(" ".join(rebuilt), {"__builtins__": {}}, {})
    except Exception:
        return None
    if not isinstance(val, int):
        return None
    is_non_literal = len(tokens) > 1 or tokens[0] in env
    return val, factors, is_non_literal


def findings(name: str, text: str) -> list[tuple[str, str]]:
    """(rule, problem) for one source file, whatever its place."""
    code, strings, plain = split(text)
    found: list[tuple[str, str]] = []

    def add(rule: str, offset: int, what: str) -> None:
        found.append((rule, f"{name}:{_line(text, offset)}: {what}"))

    source = kernel_source(name)
    common = name.startswith("src/kernels/common/")
    for offset, raw in includes(plain):
        header = normalized(name, raw)
        if header.startswith(MACRO):
            if source is None:
                add(KERNEL, offset, f"includes {header[len(MACRO):]}, a macro the check cannot resolve")
            continue
        if LINUX_HEADERS.search(header) or header in LINUX_INCLUDES:
            add(LINUX, offset, f"includes {header}, which is Linux-specific")
        if "infiniband/" in header or "rdma/" in header:
            add(RDMA, offset, f"includes {header}, which belongs in providers/rdma/")
        if CUDA_HEADERS.search(header) or header.startswith(CUDA_INCLUDES):
            add(CUDA, offset, f"includes {header}, which is CUDA's")
        if KERNEL_HEADERS.search(header):
            add(KERNEL, offset, f"includes {header}, which names a kernel library")
        included = kernel_source(header)
        if included is not None and (common or (source is not None and included != source)):
            found.append((SOURCE, f"{name}:{_line(text, offset)}: includes {header}, another kernel source's"))
    for m in LINUX_WORDS.finditer(code):
        add(LINUX, m.start(), f"uses {m.group(0)}, which is Linux-specific")
    for m in LINUX_PATHS.finditer(strings):
        add(LINUX, m.start(), f"names /{m.group(2)}/, which is Linux's")
    for m in re.finditer(r"\b(?:ibv_|IBV_|mlx5dv_|rdma_)\w+", code):
        add(RDMA, m.start(), f"uses {m.group(0)}, which belongs in providers/rdma/")
    for m in re.finditer(r"\bdlopen\s*\(", code):
        library = re.match(r'\s*"[^"]*?(libibverbs|librdmacm)[^"]*"', plain[m.end():])
        if library:
            add(RDMA, m.start(), f"loads {library[1]}, which belongs in providers/rdma/")
    for m in CUDA_WORDS.finditer(code):
        add(CUDA, m.start(), f"uses {m.group(0).rstrip('( ')}, which is CUDA's")
    strict = name.startswith(STRICT_HOMES)
    for m in KERNEL_WORDS.finditer(code):
        if strict or m.group(0) not in FORMAT_WORDS:
            add(KERNEL, m.start(), f"uses {m.group(0)}, which names a kernel library")
    # Include paths and the macros that name them are checked as includes.
    skipped = [range(k.start(), k.end()) for k in GGUF_KEY.finditer(strings)]
    skipped += [range(k.start(), k.end()) for k in INCLUDE.finditer(plain)]
    skipped += [range(k.start(), k.end()) for k in DEFINE.finditer(plain)]
    if name == "src/runtime/numerical_evidence.cc":
        for report in NUMERICAL_REPORT_LITERAL.finditer(plain):
            path = report.group("path")
            # The member must be real code, not text inside another literal.
            member = report.start("member")
            if code[member:member + len(".report")] != ".report":
                continue
            if any(part in ("", ".", "..") for part in path.split("/")):
                continue
            skipped.append(range(report.start("path"), report.end("path")))
    for m in KERNEL_WORDS.finditer(strings):
        if FORMAT_STRINGS.match(m.group(0)) or any(m.start() in span for span in skipped):
            continue
        add(KERNEL, m.start(), f"names {m.group(0)}, which names a kernel library")
    if name.startswith(NEUTRAL_HOMES):
        for view in (code, strings):
            for m in NEUTRAL_VENDOR_WORDS.finditer(view):
                add(CUDA, m.start(), f"names {m.group(0)}, which is vendor-specific")
    if name.endswith(CUDA_SUFFIXES):
        found.append((CUDA, f"{name}: a CUDA source file"))
    if name.startswith("src/kernels/"):
        basename = posixpath.basename(name)
        if FAMILY_PATTERN.search(basename):
            found.append((FAMILY, f"{name}: a kernel file named for a model family"))
        for m in IMPL_ID_PATTERN.finditer(plain):
            impl_id = m.group(1)
            if FAMILY_PATTERN.search(impl_id):
                add(FAMILY, m.start(1), f"names {impl_id}, an implementation ID named for a model family")

        def allowed_value(val: int) -> bool:
            if val in HARDWARE_AND_ALGORITHM_CONSTANTS:
                return True
            if val in FILE_CONSTANTS.get(name, {}):
                found.append((USED_CONSTANT, str(val)))
                return True
            return False

        is_cap_or_lower = name in ("src/kernels/ggml/capabilities.cc", "src/kernels/ggml/lower.cc")
        if is_cap_or_lower or name not in DIMENSION_TABLE_FILES:
            for m in NUMBER_LITERAL_PATTERN.finditer(code):
                tok = m.group(1)
                if "." in tok or ("e" in tok.lower() and not tok.lower().startswith("0x")) or "p" in tok.lower():
                    continue
                clean = tok.replace("'", "")
                clean = re.sub(r"[uUlLzZ]+$", "", clean)
                try:
                    val = int(clean, 0)
                except ValueError:
                    continue
                if not allowed_value(val):
                    add(DIMENSION, m.start(1), f"uses integer literal {tok}, which is not an allowed constant")
                if val > 512 and val not in COMPILED_HEADS_ABOVE_512 and val in FILE_CONSTANTS.get(name, {}):
                    found.append((USED_CONSTANT, str(val)))  # a named bit pattern, compared by design
                elif val > 512 and val not in COMPILED_HEADS_ABOVE_512:
                    before = code[:m.start(1)].rstrip()
                    after = code[m.end(1):].lstrip()
                    if before.endswith("==") or before.endswith("!="):
                        op = before[-2:]
                        add(DIMENSION, m.start(1), f"compares {op} against integer literal {tok} > 512")
                    elif re.search(r"\bcase$", before) and after.startswith(":"):
                        if val not in COMPUTE_CAPABILITIES:
                            add(DIMENSION, m.start(1), f"selects on `case {tok}:`, an integer literal > 512")
                    elif after.startswith("==") or after.startswith("!="):
                        op = after[:2]
                        add(DIMENSION, m.start(1), f"compares {op} against integer literal {tok} > 512")

            const_env: dict[str, tuple[int, list[int]]] = {}
            for m in CONSTEXPR_INT_DEF_PATTERN.finditer(code):
                res = _eval_const_expr(m.group(2), const_env)
                if res is not None:
                    const_env[m.group(1)] = (res[0], res[1])
            for m in QUOTIENT_COMPARISON.finditer(code):
                op, by = (m.group("op"), m.group("by")) if m.group("op") else (m.group("op2"), m.group("by2"))
                cmp, to = (m.group("cmp"), m.group("to")) if m.group("cmp") else (m.group("cmp2"), m.group("to2"))
                divisor = _eval_const_expr(by, const_env)
                quotient = _eval_const_expr(to, const_env)
                if divisor is None or quotient is None:
                    continue
                if op == ">>":
                    if not 0 <= divisor[0] < 64:
                        continue
                    whole = quotient[0] << divisor[0]
                else:
                    whole = divisor[0] * quotient[0]
                if whole > 512:
                    add(DIMENSION, m.start(),
                        f"compares a quotient by {op} {by} {cmp} {to}, "
                        f"which is a comparison against {whole} > 512")

            def compared_wide(start: int, end: int) -> str | None:
                before = code[:start].rstrip()
                after = code[end:].lstrip()
                if before.endswith(("==", "!=")):
                    return before[-2:]
                if after.startswith(("==", "!=")):
                    return after[:2]
                return None

            def wide(val: int) -> bool:
                return val > 512 and val not in COMPILED_HEADS_ABOVE_512

            for m in RANGE_EQUALITY.finditer(code):
                lo_text = m.group("lo") or m.group("lo2")
                hi_text = m.group("hi") or m.group("hi2")
                lo = _eval_const_expr(lo_text, const_env)
                hi = _eval_const_expr(hi_text, const_env)
                if lo is not None and hi is not None and lo[0] == hi[0] and wide(lo[0]):
                    add(DIMENSION, m.start(),
                        f"bounds a value from {lo_text} to {hi_text}, which is a comparison against {lo[0]} > 512")
            for m in XOR_EQUALITY.finditer(code):
                n_text = next(m.group(g) for g in ("n1", "n2", "n3", "n4", "n5", "n6") if m.group(g))
                n = _eval_const_expr(n_text, const_env)
                if n is not None and wide(n[0]):
                    add(DIMENSION, m.start(),
                        f"compares through ^ {n_text}, which is a comparison against {n[0]} > 512")
            width_fns: dict[str, int] = {}
            for m in CONSTEXPR_WIDTH_FN.finditer(code):
                res = _eval_const_expr(m.group(2), const_env)
                if res is not None:
                    width_fns[m.group(1)] = res[0]
            for fn, val in width_fns.items():
                if not wide(val):
                    continue
                for m in re.finditer(rf"(?<![\w.]){re.escape(fn)}\s*\(\s*\)", code):
                    op = compared_wide(m.start(), m.end())
                    if op is not None:
                        add(DIMENSION, m.start(), f"compares {op} against {fn}(), a constexpr function returning {val} > 512")
            arrays: dict[str, int] = {}
            for m in STD_ARRAY_DECL.finditer(code):
                res = _eval_const_expr(m.group(1), const_env)
                if res is not None:
                    arrays[m.group(2)] = res[0]
            for arr, size in arrays.items():
                if not wide(size):
                    continue
                for m in re.finditer(rf"(?<![\w.]){re.escape(arr)}\s*\.\s*size\s*\(\s*\)|std::size\s*\(\s*{re.escape(arr)}\s*\)", code):
                    op = compared_wide(m.start(), m.end())
                    if op is not None:
                        add(DIMENSION, m.start(), f"compares {op} against the size of std::array {arr}, which is {size} > 512")
            for m in CONST_EXPR_PATTERN.finditer(code):
                expr = m.group(0).strip()
                if code[:m.start()].rstrip().endswith(("/", "%")):
                    # The right operand of a division binds tighter than what
                    # follows it ("a / b * b" is (a / b) * b): only its first
                    # atom is a constant here, never the product after it.
                    atom = re.match(_CONST_ATOM, expr)
                    expr = atom.group(0) if atom else expr
                res = _eval_const_expr(expr, const_env)
                if res is None:
                    continue
                val, factors, is_non_literal = res
                if not is_non_literal:
                    continue
                if "*" in expr and val > 512 and not allowed_value(val):
                    add(DIMENSION, m.start(),
                        f"uses constant expression {expr} (== {val}), which is not an allowed constant")
                if val > 512:
                    before = code[:m.start()].rstrip()
                    after = code[m.end():].lstrip()
                    if before.endswith("==") or before.endswith("!="):
                        op = before[-2:]
                        add(DIMENSION, m.start(), f"compares {op} against constant expression {expr} (== {val}) > 512")
                    elif after.startswith("==") or after.startswith("!="):
                        op = after[:2]
                        add(DIMENSION, m.start(), f"compares {op} against constant expression {expr} (== {val}) > 512")
    if name.startswith(ARCH_GATING_HOMES):
        arch_spans: list[tuple[int, int]] = []

        def add_arch(start: int, end: int, what: str) -> None:
            for s, e in arch_spans:
                if not (end <= s or start >= e):
                    return
            arch_spans.append((start, end))
            add(ARCH_GATING, start, what)

        for m in ARCH_DEVCLASS_PATTERN.finditer(plain):
            ident_group = "ident" if m.group("ident") is not None else "ident2"
            if code[m.start(ident_group):m.end(ident_group)] != "device_class":
                continue
            add_arch(m.start(), m.end(),
                     f"gates on runtime device_class ({m.group(0)}); use queried DeviceCapabilities/Feature flags")
        for m in ARCH_IDENT_PATTERN.finditer(code):
            add_arch(m.start(), m.end(),
                     f"uses runtime arch-gating identifier {m.group(0)}; use queried DeviceCapabilities/Feature flags")
        for m in ARCH_CMP_PATTERN.finditer(code):
            add_arch(m.start(), m.end(),
                     f"compares runtime arch/cc ({m.group(0)}); use queried DeviceCapabilities/Feature flags")
        for m in ARCH_MINOR_PATTERN.finditer(code):
            add_arch(m.start(), m.end(),
                     f"compares compute-capability minor ({m.group(0)}); use queried DeviceCapabilities/Feature flags")
        for m in ARCH_FIELD_PATTERN.finditer(code):
            if ARCH_FWD_PREFIX.search(code[:m.start()]) or _in_exempt_arch_call(code, m.start()):
                continue
            add_arch(m.start(), m.end(),
                     f"inspects runtime {m.group(0)}; use queried DeviceCapabilities/Feature flags")
    return found


def home(rule: str, name: str) -> bool:
    if rule in (FAMILY, DIMENSION, ARCH_GATING):
        return False
    if rule == RDMA:
        return name.startswith("src/providers/rdma/")
    if rule == KERNEL:
        return name.startswith(KERNEL_HOMES)
    if rule == SOURCE:
        return False
    return name.startswith(LINUX_HOMES if rule == LINUX else CUDA_HOMES)


def check(root: pathlib.Path, names: list[str]) -> tuple[int, list[str]]:
    """(files checked, problems) over `names` (paths relative to root)."""
    problems: list[str] = []
    needed: set[tuple[str, str]] = set()
    used_constants: set[tuple[str, int]] = set()
    checked = 0
    for name in sorted(names):
        if not name.startswith(SCOPE) or not name.endswith(SOURCE_SUFFIXES):
            continue
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue
        checked += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        arch_file_findings: list[str] = []
        for rule, problem in findings(name, text):
            if rule == USED_CONSTANT:
                used_constants.add((name, int(problem)))
                continue
            if home(rule, name):
                continue
            if rule in EXCEPTIONS.get(name, {}):
                needed.add((name, rule))
                continue
            if rule == ARCH_GATING:
                arch_file_findings.append(problem)
                continue
            problems.append(problem)
        if arch_file_findings:
            cap_entry = ARCH_GATING_ALLOWLIST.get(name)
            if cap_entry is None:
                problems.extend(arch_file_findings)
            else:
                max_count, _why = cap_entry
                if len(arch_file_findings) > max_count:
                    problems.append(
                        f"{name}: {len(arch_file_findings)} runtime-arch gating site(s) exceed "
                        f"allowlist cap {max_count}; gate on queried DeviceCapabilities/Feature flags instead"
                    )
                    problems.extend(arch_file_findings)
    for name, rules in sorted(EXCEPTIONS.items()):
        for rule in sorted(rules):
            if (name, rule) not in needed:
                problems.append(f"{name}: allowed an exception to the {rule} rule it no longer needs")
    for name, values in sorted(FILE_CONSTANTS.items()):
        if name not in names:
            continue
        for value in sorted(values):
            if (name, value) not in used_constants:
                problems.append(f"{name}: allowed the constant {value} it no longer needs")
    return checked, problems


def scope_files(root: pathlib.Path) -> list[str]:
    """Every file under the checked scope, for a tree without Git (a Spark's copy)."""
    return sorted(p.relative_to(root).as_posix() for p in (root / SCOPE).rglob("*") if p.is_file())


def main() -> int:
    """Checks this checkout's src/ (tools/check runs check() over the files Git lists)."""
    root = pathlib.Path(__file__).resolve().parent.parent
    checked, problems = check(root, scope_files(root))
    for problem in problems:
        print(problem)
    print(f"boundary check: {checked} files, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
