# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/llmp_boundaries.py, the portability boundary check, and the check over this tree."""

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import llmp_boundaries as boundaries  # noqa: E402


class Split(unittest.TestCase):
    def test_comments_and_literals_leave_code_with_the_same_lines(self):
        text = ('int a = 1\'000; // epoll_wait\n'
                '/* cudaMalloc\n */ f("/proc/x", \'"\');\n'
                'auto r = R"x(eventfd ")x" + 2;\n')
        code, strings, plain = boundaries.split(text)
        self.assertEqual(len(code), len(text))
        self.assertEqual(len(strings), len(text))
        self.assertEqual(len(plain), len(text))
        self.assertEqual([i for i, c in enumerate(code) if c == "\n"],
                         [i for i, c in enumerate(text) if c == "\n"])
        self.assertIn("1'000", code)
        self.assertNotIn("epoll_wait", code)
        self.assertNotIn("cudaMalloc", code)
        self.assertNotIn("/proc/x", code)
        self.assertIn("/proc/x", strings)
        self.assertNotIn("eventfd", code)
        self.assertIn("eventfd", strings)
        self.assertIn("+ 2;", code)
        self.assertIn('f("/proc/x"', plain)
        self.assertNotIn("epoll_wait", plain)

    def test_includes_are_read_without_comments(self):
        _, _, plain = boundaries.split('#include <sys/epoll.h>\n// #include <cuda.h>\n#  include "a/b.h"\n')
        self.assertEqual([name for _, name in boundaries.includes(plain)], ["sys/epoll.h", "a/b.h"])


class Check(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        # The tree's per-file constants and arch-gating caps are for the tree; tests name their own.
        self.enterContext(mock.patch.dict(boundaries.FILE_CONSTANTS, clear=True))
        self.enterContext(mock.patch.dict(boundaries.ARCH_GATING_ALLOWLIST, clear=True))

    def check(self, files: dict[str, str]) -> list[str]:
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return boundaries.check(self.root, sorted(files))[1]

    def test_rdma_only_in_its_provider(self):
        verbs = '#include <infiniband/verbs.h>\nibv_qp* qp; ibv_post_send(qp);\n'
        self.assertEqual(self.check({"src/providers/rdma/link.cc": verbs}), [])
        for path in ("engine/a.cc", "planner/b.h", "providers/cuda/c.cuh", "providers/collective.h"):
            problems = self.check({"src/" + path: verbs})
            self.assertEqual(len(problems), 3, problems)
            for problem, word in zip(problems, ("infiniband/verbs.h", "ibv_qp", "ibv_post_send")):
                self.assertIn(word, problem)

    def test_rdma_paths_symbols_and_libraries(self):
        for snippet in ('#include </usr/include/infiniband/verbs.h>', '#include <rdma/verbs.h>',
                        '#include "providers/rdma/link.h"', 'IBV_SEND_SIGNALED', 'mlx5dv_context',
                        'rdma_connect(id)', 'dlopen("libibverbs.so.1", flags)',
                        '::dlopen ( "/usr/lib/librdmacm.so", flags)'):
            with self.subTest(snippet=snippet):
                self.assertEqual(self.check({"src/providers/rdma/link.cc": snippet}), [])
                self.assertEqual(len(self.check({"src/engine/link.cc": snippet})), 1)

    def test_linux_code_belongs_to_the_platform_and_the_linux_providers(self):
        linux = ('#include <sys/epoll.h>\n#include <linux/fs.h>\n'
                 'int f() { return ::epoll_create1(EPOLL_CLOEXEC) + O_DIRECT + ::getrandom(0, 0, 0); }\n'
                 'const char* m = "/proc/meminfo";\n')
        self.assertEqual(self.check({"src/platform/a.cc": linux, "src/providers/uring_storage.cc": linux}), [])
        problems = self.check({"src/runtime/a.cc": linux})
        self.assertEqual(problems, [
            "src/runtime/a.cc:1: includes sys/epoll.h, which is Linux-specific",
            "src/runtime/a.cc:2: includes linux/fs.h, which is Linux-specific",
            "src/runtime/a.cc:3: uses epoll_create1, which is Linux-specific",
            "src/runtime/a.cc:3: uses EPOLL_CLOEXEC, which is Linux-specific",
            "src/runtime/a.cc:3: uses O_DIRECT, which is Linux-specific",
            "src/runtime/a.cc:3: uses getrandom, which is Linux-specific",
            "src/runtime/a.cc:4: names /proc/, which is Linux's",
        ])

    def test_linux_only_file_and_thread_calls_are_found(self):
        problems = self.check({"src/runtime/a.cc": (
            "#include <sys/sysmacros.h>\n"
            "int f(int fd) { struct statx s; return ::statx(fd, \"\", AT_EMPTY_PATH, 0, &s) + "
            "::posix_fadvise(fd, 0, 0, 0) + ::pthread_setaffinity_np(0, 0, nullptr); }\n")})
        self.assertEqual(problems, [
            "src/runtime/a.cc:1: includes sys/sysmacros.h, which is Linux-specific",
            "src/runtime/a.cc:2: uses statx, which is Linux-specific",
            "src/runtime/a.cc:2: uses statx, which is Linux-specific",
            "src/runtime/a.cc:2: uses AT_EMPTY_PATH, which is Linux-specific",
            "src/runtime/a.cc:2: uses posix_fadvise, which is Linux-specific",
            "src/runtime/a.cc:2: uses pthread_setaffinity_np, which is Linux-specific",
        ])

    def test_the_ring_is_included_only_where_it_belongs(self):
        self.assertEqual(self.check({"src/engine/a.cc": '#include "providers/uring_storage.h"\n'}),
                         ["src/engine/a.cc:1: includes providers/uring_storage.h, which is Linux-specific"])

    def test_posix_comments_and_look_alikes_pass(self):
        self.assertEqual(self.check({"src/runtime/a.cc": (
            "#include <fcntl.h>\n#include <poll.h>\n#include <sys/socket.h>\n"
            "// epoll_wait, O_TMPFILE and cudaMalloc in a comment\n"
            "int g = ::open(\"x\", O_RDONLY | O_DIRECTORY | O_CLOEXEC);\n"
            "const char* url = \"https://example.com/sys/x\"; int io_uringish_count = 0;\n"
            "int cuda_count = 0; auto s = providers::cuda::Open(); // int cublas_bytes = 0;\n"
            "Log(\"cudaMalloc failed\"); Log(\"CUDA_VISIBLE_DEVICES\");\n")}), [])

    def test_cuda_belongs_to_its_provider_and_the_kernels(self):
        cuda = ('#include <cuda_runtime.h>\n#include "providers/cuda/cuda_facts.h"\n'
                "cudaStream_t s; CUevent_st* e; int r = cuMemcpyAsync (0, 0, 0, s);\n"
                "__global__ void K() {}\nvoid L() { K<<<1, 1>>>(); cudaStreamSynchronize(s); }\n")
        self.assertEqual(self.check({"src/providers/cuda/a.cc": cuda, "src/kernels/ggml/a.cu": cuda,
                                     "src/kernels/device/a.cuh": cuda}), [])
        # The common kernel interface is vendor-free.
        self.assertEqual(self.check({"src/kernels/common/a.cc": "cudaStream_t s;\n"}),
                         ["src/kernels/common/a.cc:1: uses cudaStream_t, which is CUDA's"])
        problems = self.check({"src/engine/a.cc": cuda, "src/engine/b.cu": "int x;\n"})
        self.assertEqual(problems, [
            "src/engine/a.cc:1: includes cuda_runtime.h, which is CUDA's",
            "src/engine/a.cc:2: includes providers/cuda/cuda_facts.h, which is CUDA's",
            "src/engine/a.cc:3: uses cudaStream_t, which is CUDA's",
            "src/engine/a.cc:3: uses CUevent_st, which is CUDA's",
            "src/engine/a.cc:3: uses cuMemcpyAsync, which is CUDA's",
            "src/engine/a.cc:4: uses __global__, which is CUDA's",
            "src/engine/a.cc:5: uses <<<, which is CUDA's",
            "src/engine/a.cc:5: uses cudaStreamSynchronize, which is CUDA's",
            "src/engine/b.cu: a CUDA source file",
        ])

    def test_kernel_libraries_stay_out_of_engine_and_runtime(self):
        sample = (
            '#include "kernels/ggml/cublas.h"\n'
            '#include "kernels/exl3/packed_tuning.h"\n'
            '#include "kernels/cutlass/gemm.h"\n'
            'int f() {\n'
            '  ggml_tensor* t = nullptr;\n'
            '  CublasHandle* h = nullptr;\n'
            '  int cublas_bytes = 0;\n'
            '  Exl3Source s;\n'
            '  cutlass_gemm g;\n'
            '  return 0;\n'
            '}\n'
        )
        self.assertEqual(self.check({"src/kernels/ggml/a.cc": sample.replace(
            '#include "kernels/exl3/packed_tuning.h"\n#include "kernels/cutlass/gemm.h"\n', "")}), [])
        problems_engine = self.check({"src/engine/a.cc": sample})
        self.assertEqual(problems_engine, [
            "src/engine/a.cc:1: includes kernels/ggml/cublas.h, which names a kernel library",
            "src/engine/a.cc:2: includes kernels/exl3/packed_tuning.h, which names a kernel library",
            "src/engine/a.cc:3: includes kernels/cutlass/gemm.h, which names a kernel library",
            "src/engine/a.cc:5: uses ggml_tensor, which names a kernel library",
            "src/engine/a.cc:6: uses CublasHandle, which names a kernel library",
            "src/engine/a.cc:7: uses cublas_bytes, which names a kernel library",
            "src/engine/a.cc:8: uses Exl3Source, which names a kernel library",
            "src/engine/a.cc:9: uses cutlass_gemm, which names a kernel library",
        ])
        problems_runtime = self.check({"src/runtime/a.cc": sample})
        self.assertEqual(problems_runtime, [
            "src/runtime/a.cc:1: includes kernels/ggml/cublas.h, which names a kernel library",
            "src/runtime/a.cc:2: includes kernels/exl3/packed_tuning.h, which names a kernel library",
            "src/runtime/a.cc:3: includes kernels/cutlass/gemm.h, which names a kernel library",
            "src/runtime/a.cc:5: uses ggml_tensor, which names a kernel library",
            "src/runtime/a.cc:6: uses CublasHandle, which names a kernel library",
            "src/runtime/a.cc:7: uses cublas_bytes, which names a kernel library",
            "src/runtime/a.cc:8: uses Exl3Source, which names a kernel library",
            "src/runtime/a.cc:9: uses cutlass_gemm, which names a kernel library",
        ])

    def test_embedded_names_strings_and_include_spellings_are_found(self):
        sample = (
            '#include "../kernels/ggml/launch.h"\n'
            '#include "src/kernels/exl3/linear.h"\n'
            '#define LLMP_HEADER "kernels/ggml/tensors.h"\n'
            '#include LLMP_HEADER\n'
            '#include LLMP_UNKNOWN\n'
            'bool UsesCublas(int);\n'
            'auto layout = format::Layout::kGgmlBlocks;\n'
            'auto implementation = "ggml.mul_mat";\n'
            'auto container = "exl3"; auto key = "tokenizer.ggml.tokens";\n'
        )
        for directory in ("engine", "runtime", "scheduler"):
            with self.subTest(directory=directory):
                name = f"src/{directory}/a.cc"
                self.assertEqual(self.check({name: sample}), [
                    f"{name}:1: includes kernels/ggml/launch.h, which names a kernel library",
                    f"{name}:2: includes kernels/exl3/linear.h, which names a kernel library",
                    f"{name}:4: includes kernels/ggml/tensors.h, which names a kernel library",
                    f"{name}:5: includes LLMP_UNKNOWN, a macro the check cannot resolve",
                    f"{name}:6: uses UsesCublas, which names a kernel library",
                    f"{name}:7: uses kGgmlBlocks, which names a kernel library",
                    f"{name}:8: names ggml, which names a kernel library",
                ])
        # The planner, components, specs, model and the common kernel
        # interface may name the format layer's layouts, nothing else.
        for directory in ("planner", "components", "spec", "model"):
            with self.subTest(directory=directory):
                name = f"src/{directory}/a.cc"
                self.assertEqual(self.check({name: sample}), [
                    f"{name}:1: includes kernels/ggml/launch.h, which names a kernel library",
                    f"{name}:2: includes kernels/exl3/linear.h, which names a kernel library",
                    f"{name}:4: includes kernels/ggml/tensors.h, which names a kernel library",
                    f"{name}:5: includes LLMP_UNKNOWN, a macro the check cannot resolve",
                    f"{name}:6: uses UsesCublas, which names a kernel library",
                    f"{name}:8: names ggml, which names a kernel library",
                ])

    def test_numerical_evidence_report_literals_are_provenance_not_dispatch(self):
        name = "src/runtime/numerical_evidence.cc"
        paths = [
            "docs/experiments/m35-d3a-ggml-v090/q8-i16-quality-evidence.json",
            "docs/experiments/m35-d3a-ggml-v090/q8-i16-additional-rows-quality-evidence.json",
            "docs/experiments/m35-d3a-ggml-v090/q8-i16-additional-rows9-15-quality-evidence.json",
            "docs/experiments/ggml/source.md",
        ]
        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(self.check({name: '{ .report =\n  "' + path + '", };\n'}), [])
        refused = [
            '{ .implementation = "docs/experiments/ggml/source.json", };\n',
            '{ .report = "other/experiments/ggml/source.json", };\n',
            '{ .report = "docs/experiments/ggml/source.txt", };\n',
            '{ .report = "docs/experiments/../ggml/source.json", };\n',
            '{ .report = "docs/experiments/./ggml/source.json", };\n',
            '{ .report = "docs/experiments//ggml/source.json", };\n',
            '{ .report = "docs/experiments/ggml/source.json" + suffix, };\n',
            'const char* other = "docs/experiments/ggml/source.json";\n',
            'auto text = R"(.report = "docs/experiments/ggml/source.json",)";\n',
            'int ggml_dispatch = 0;\n',
        ]
        for text in refused:
            with self.subTest(text=text):
                self.assertTrue(self.check({name: text}))
        # The exception is tied to one table, not every report-named field.
        self.assertTrue(self.check({"src/runtime/other.cc":
                                    '{ .report = "docs/experiments/ggml/source.json", };\n'}))

    def test_i16_quantizer_limit_is_only_allowed_in_its_algorithm(self):
        name = "src/kernels/decode/i16_products.cu"
        text = "return max(-32512, min(32512, q));\n"
        with mock.patch.dict(boundaries.FILE_CONSTANTS, {name: {
                32512: "signed16 two-plane quantizer clamp 127 * 256 bounds exact DP4A"}}):
            self.assertEqual(self.check({name: text}), [])
            self.assertTrue(self.check({"src/kernels/decode/other.cu": text}))

    def test_kernel_sources_meet_only_through_the_common_interface(self):
        self.assertEqual(self.check({
            "src/kernels/decode/a.cc": ('#include "kernels/common/selected_operation.h"\n'
                                        '#include "kernels/decode/products.h"\n'
                                        '#include "../ggml/tensors.h"\n'
                                        '#include "kernels/exl3/linear.h"\n'),
            "src/kernels/compose/a.cc": ('#include "kernels/ggml/step_program.h"\n'
                                         '#include "kernels/decode/selected_source.h"\n'
                                         '#include "kernels/exl3/selected_source.h"\n'),
            "src/kernels/common/a.cc": ('#include "kernels/common/tensor_ref.h"\n'
                                        '#include "../paging/paging.h"\n'
                                        'auto layout = format::Layout::kGgmlBlocks;\n'
                                        'bool UsesCublas(int);\n'),
        }), [
            "src/kernels/common/a.cc:2: includes kernels/paging/paging.h, another kernel source's",
            "src/kernels/common/a.cc:4: uses UsesCublas, which names a kernel library",
            "src/kernels/decode/a.cc:3: includes kernels/ggml/tensors.h, another kernel source's",
            "src/kernels/decode/a.cc:4: includes kernels/exl3/linear.h, another kernel source's",
        ])

    def test_ir_and_execution_reject_vendor_code_and_diagnostics(self):
        for directory in ("ir", "execution"):
            for suffix in (".cc", ".h", ".inc"):
                for snippet in (
                    '#include "kernels/ggml/launch.h"',
                    'auto bytes = info.ggml->block_bytes;',
                    'auto layout = format::Layout::kGgmlBlocks;',
                    'auto encoding = format::Encoding::kExl3Trellis;',
                    'format::Exl3Codebook codebook;',
                    'int my_cutlass_choice = 0;',
                    'Fail("GGML requires whole blocks");',
                    'auto implementation = "ggml.mul_mat";',
                    'auto model = "NVIDIA GB10";',
                    'auto model = "GB10";',
                    'constexpr int kGb10Rank = 1;',
                    'auto architecture = "sm_121";',
                    'auto architecture = "sm_121a";',
                    'constexpr int kSm121Rank = 1;',
                    'constexpr int kSm_121aRank = 1;',
                    'auto provider = providers::cuda::Open();',
                ):
                    with self.subTest(directory=directory, suffix=suffix, snippet=snippet):
                        name = f"src/{directory}/vendor{suffix}"
                        self.assertTrue(self.check({name: snippet + "\n"}))

    def test_ir_and_execution_keep_neutral_facts_and_provenance(self):
        sample = ('// SPDX-FileCopyrightText: 2023-2026 The ggml authors\n'
                  '// Original CUDA behavior on GB10 (sm_121a) is provenance.\n'
                  'auto unit = format::AddressUnitOf(tensor.format);\n'
                  'auto encoding = format::Encoding::kNvfp4;\n'
                  'auto rank = DeviceRank(query, implementation, table);\n')
        self.assertEqual(self.check({"src/ir/a.inc": sample, "src/execution/a.h": sample}), [])

    def test_shared_tuning_uses_format_owned_codebook_identity(self):
        sample = ('std::optional<format::Codebook> qualification;\n'
                  'auto identity = format::CodebookOf(encoding, params);\n'
                  'bool valid = format::IsValidCodebook(*qualification);\n')
        self.assertEqual(self.check({f"src/{home}/tuning.cc": sample
                                     for home in ("engine", "execution", "planner")}), [])

    def test_family_names_are_rejected_in_kernel_basenames_and_impl_ids(self):
        # File basename named for a model family
        self.assertEqual(self.check({"src/kernels/ggml/dsv4_fast.cu": "int a = 0;\n"}), [
            "src/kernels/ggml/dsv4_fast.cu: a kernel file named for a model family",
        ])
        self.assertEqual(self.check({"src/kernels/ggml/gemma_moe.cc": "int a = 0;\n"}), [
            "src/kernels/ggml/gemma_moe.cc: a kernel file named for a model family",
        ])
        # Implementation ID literal named for a model family
        self.assertEqual(self.check({"src/kernels/ggml/a.cc": 'const char* s = "ggml.dsv4_hc_comb";\n'}), [
            'src/kernels/ggml/a.cc:1: names ggml.dsv4_hc_comb, an implementation ID named for a model family',
        ])
        self.assertEqual(self.check({"src/kernels/ggml/a.cc": 'const char* s = "llmp.dsv4.route";\n'}), [
            'src/kernels/ggml/a.cc:1: names llmp.dsv4.route, an implementation ID named for a model family',
        ])
        # Generic names pass
        self.assertEqual(self.check({
            "src/kernels/ggml/mqa_fast.cu": 'int a = 0;\n',
            "src/kernels/ggml/a.cc": 'const char* s = "ggml.hc_comb";\n',
        }), [])

    def test_suffixed_integer_literals_are_checked_like_plain_ones(self):
        for tok in ("7918u", "7918U", "7918ul", "7918ULL", "0x1ECEu", "0x1ECEULL", "7'918u"):
            with self.subTest(tok=tok):
                self.assertEqual(self.check({"src/kernels/ggml/custom.cc": f"auto a = {tok};\n"}), [
                    f"src/kernels/ggml/custom.cc:1: uses integer literal {tok}, which is not an allowed constant"])
        # 16384 is a hardware/algorithm constant, so its suffixed spelling passes like the plain one.
        self.assertEqual(self.check({"src/kernels/ggml/custom.cc": "auto a = 16384u;\n"}), [])
        # A comparison against a suffixed value above 512 is a finding, as the plain one is.
        self.assertEqual(self.check({"src/kernels/ggml/capabilities.cc": "bool f(int k) { return k == 1152u; }\n"}), [
            "src/kernels/ggml/capabilities.cc:1: uses integer literal 1152u, which is not an allowed constant",
            "src/kernels/ggml/capabilities.cc:1: compares == against integer literal 1152u > 512"])
        # Floating-point suffixes and identifiers ending in u are not integer literals.
        self.assertEqual(self.check({"src/kernels/ggml/custom.cc": "float a = 7918.0f; int menu = 3; auto b = x7918u;\n"}), [])

    def test_a_bit_pattern_is_allowed_by_file_with_a_reason_and_may_be_compared(self):
        name = "src/kernels/ggml/custom.cc"
        table = {name: {0x80000000: "F32 sign bit"}}
        with mock.patch.dict(boundaries.FILE_CONSTANTS, table):
            self.assertEqual(self.check({name: "bool f(unsigned b) { return (b & 0x80000000U) != 0 && b == 0x80000000U; }\n"}), [])
            # The same pattern in any other file is a finding: the entry is per file.
            self.assertEqual(self.check({"src/kernels/ggml/other.cc": "bool f(unsigned b) { return b == 0x80000000U; }\n"}), [
                "src/kernels/ggml/other.cc:1: uses integer literal 0x80000000U, which is not an allowed constant",
                "src/kernels/ggml/other.cc:1: compares == against integer literal 0x80000000U > 512"])
            # An entry the file no longer needs is itself a problem.
            self.assertEqual(self.check({name: "int a = 0;\n"}), [
                f"{name}: allowed the constant 2147483648 it no longer needs"])

    def test_case_labels_above_512_are_findings(self):
        self.assertEqual(self.check({"src/kernels/ggml/capabilities.cc": "int f(int k) { switch (k) { case 4096: return 1; } return 0; }\n"}), [
            "src/kernels/ggml/capabilities.cc:1: selects on `case 4096:`, an integer literal > 512"])
        self.assertEqual(self.check({"src/kernels/ggml/capabilities.cc": "int f(int k) { switch (k) { case 64: return 1; } return 0; }\n"}), [])

    def test_dimension_literals_and_comparison_rules(self):
        # Non-allowlist dimension integer literal in generic kernel file
        for dim in (448, 577, 1152, 3072, 3840, 7918, 25600, 51505, 130800, 4202760):
            with self.subTest(dim=dim):
                self.assertEqual(self.check({"src/kernels/ggml/custom.cc": f"int dim = {dim};\n"}), [
                    f"src/kernels/ggml/custom.cc:1: uses integer literal {dim}, which is not an allowed constant",
                ])
        # GGML's compiled absorbed-MLA head, 512 + 64, is an allowed constant and may be
        # compared with == and !=; only it among the values above 512 (slice F5).
        self.assertEqual(self.check({
            "src/kernels/ggml/capabilities.cc": "bool f(int k) { return k == 576 || 576 != k; }\n"}), [])
        self.assertEqual(self.check({"src/kernels/ggml/capabilities.cc": "bool f(int k) { return k == 1152; }\n"}), [
            "src/kernels/ggml/capabilities.cc:1: uses integer literal 1152, which is not an allowed constant",
            "src/kernels/ggml/capabilities.cc:1: compares == against integer literal 1152 > 512",
        ])
        # Allowlist integer literal passes
        self.assertEqual(self.check({"src/kernels/ggml/custom.cc": "int dim = 256;\n"}), [])

        # Equality comparison against integer literal > 512 in capabilities.cc
        self.assertEqual(self.check({"src/kernels/ggml/capabilities.cc": "bool f(int w) { return w == 2048; }\n"}), [
            "src/kernels/ggml/capabilities.cc:1: compares == against integer literal 2048 > 512",
        ])
        # Inequality comparison against integer literal > 512 in lower.cc
        self.assertEqual(self.check({"src/kernels/ggml/lower.cc": "bool f(int w) { return w != 4096; }\n"}), [
            "src/kernels/ggml/lower.cc:1: compares != against integer literal 4096 > 512",
        ])
        # Constant-expression evasions (inline or via constexpr factors) are caught
        self.assertEqual(self.check({"src/kernels/ggml/outa.cc": "bool f(int w) { return w == 128 * 32; }\n"}), [
            "src/kernels/ggml/outa.cc:1: compares == against constant expression 128 * 32 (== 4096) > 512",
        ])
        self.assertEqual(self.check({"src/kernels/ggml/outa.cc": "bool f(int k) { return k == 512 * 5; }\n"}), [
            "src/kernels/ggml/outa.cc:1: uses constant expression 512 * 5 (== 2560), which is not an allowed constant",
            "src/kernels/ggml/outa.cc:1: compares == against constant expression 512 * 5 (== 2560) > 512",
        ])
        self.assertEqual(self.check({
            "src/kernels/ggml/qhead.cc": (
                "constexpr int kThreads = 128;\n"
                "constexpr int kPerThread = 32;\n"
                "bool f(int w) { return w == (kThreads * kPerThread); }\n"
            ),
        }), [
            "src/kernels/ggml/qhead.cc:3: compares == against constant expression (kThreads * kPerThread) (== 4096) > 512",
        ])
        # Equality comparison against integer literal <= 512 passes
        self.assertEqual(self.check({"src/kernels/ggml/capabilities.cc": "bool f(int w) { return w == 256; }\n"}), [])

        # Files in DIMENSION_TABLE_FILES are exempt from literal checking
        self.assertEqual(self.check({"src/kernels/ggml/measured_ranks.h": "int dim = 3072;\n"}), [])

    def test_fixed_geometry_gates_name_their_kernel_constants(self):
        # The literal comparison is a finding; the named constant (a dimension
        # table's name, resolved nowhere in the file) is not.
        self.assertEqual(self.check({"src/kernels/ggml/hc_norm.cu": "bool f(long c) { return c == 16384; }\n"}), [
            "src/kernels/ggml/hc_norm.cu:1: compares == against integer literal 16384 > 512"])
        self.assertEqual(self.check({"src/kernels/ggml/hc_norm.cu":
                                     "bool f(long c) { return c == kHcNormColumns; }\n"}), [])
        # The geometry header is a dimension table and holds the literals.
        self.assertIn("src/kernels/ggml/legacy_row_geometry.h", boundaries.DIMENSION_TABLE_FILES)
        self.assertEqual(self.check({"src/kernels/ggml/legacy_row_geometry.h":
                                     "inline constexpr long long kWidth = 16384;\n"}), [])
        self.assertNotIn("src/kernels/ggml/legacy_row_geometry.h", boundaries.FILE_CONSTANTS)

    def test_division_and_modulo_are_not_a_way_around_the_comparison_rules(self):
        for disguise in ("c % 512 == 0 && c / 512 == 32", "c / 512 == 8", "c / 1024 != 16",
                         "c%512==0 && c/512==32", "(c / 512) == 32", "32 == c / 512",
                         "8 == (c/512)", "(c >> 9) == 32", "c>>12==4", "p->ne[0] / 512 == 8"):
            with self.subTest(disguise=disguise):
                found = self.check({"src/kernels/ggml/hc_norm.cu": f"bool f(long c) {{ return {disguise}; }}\n"})
                self.assertTrue(any("compares a quotient by" in problem for problem in found), found)
        # A quotient compared against a small result is arithmetic, not a dimension.
        self.assertEqual(self.check({"src/kernels/ggml/hc_norm.cu": "bool f(long c) { return c / 64 == 2; }\n"}), [])
        self.assertEqual(self.check({"src/kernels/ggml/hc_norm.cu": "bool f(int t) { return (t >> 5) == 0; }\n"}), [])
        # "a / b * b" rounds down; its tail is not a constant product.
        self.assertEqual(self.check({"src/kernels/ggml/custom.cc": (
            "constexpr long kPad = 512;\n"
            "long Padded(long k) { return (k + kPad - 1) / kPad * kPad; }\n"
            "long Floor(long k) { return k / 1024 * 1024; }\n")}), [])
        # A real product still is one.
        self.assertEqual(self.check({"src/kernels/ggml/custom.cc": "long n = 256 * 100;\n"}), [
            "src/kernels/ggml/custom.cc:1: uses constant expression 256 * 100 (== 25600), "
            "which is not an allowed constant"])

    def test_range_xor_width_function_and_array_size_are_not_ways_around_the_comparison_rules(self):
        name = "src/kernels/ggml/custom.cc"
        for body, needle in (
                ("x >= 1024 && x <= 1024", "bounds a value from 1024 to 1024"),
                ("x<=1024&&x>=1024", "bounds a value from 1024 to 1024"),
                ("(x ^ 4096) == 0", "compares through ^ 4096"),
                ("!(x ^ 4096)", "compares through ^ 4096"),
                ("0 == (4096 ^ x)", "compares through ^ 4096")):
            with self.subTest(body=body):
                found = self.check({name: f"bool f(long x) {{ return {body}; }}\n"})
                self.assertTrue(any(needle in problem for problem in found), found)
        # A real range, a small value or a compiled head is not a dimension gate.
        for body in ("x >= 1024 && x <= 2048", "(x ^ 8) == 0", "x >= 576 && x <= 576"):
            with self.subTest(body=body):
                self.assertEqual(self.check({name: f"bool f(long x) {{ return {body}; }}\n"}), [])
        found = self.check({name: "constexpr int Width() { return 1024; }\nbool f(long x) { return x == Width(); }\n"})
        self.assertTrue(any("compares == against Width()" in problem for problem in found), found)
        self.assertEqual(self.check({name: "constexpr int Width() { return 1024; }\nbool f(long x) { return x < Width(); }\n"}), [])
        found = self.check({name: "std::array<int, 1024> t;\nbool f(long x) { return x == t.size(); }\n"})
        self.assertTrue(any("size of std::array t" in problem for problem in found), found)
        self.assertEqual(self.check({name: "std::array<int, 16> t;\nbool f(long x) { return x == t.size(); }\n"}), [])

    def test_derived_constants_are_allowed_per_file_and_kept_exact(self):
        # No tile product is allowed everywhere.
        for value in (640, 1296, 8704, 40960, 49024, 1048545, 4194240, 16776960, 67107840):
            self.assertNotIn(value, boundaries.HARDWARE_AND_ALGORITHM_CONSTANTS)
        expr = {"src/kernels/ggml/topk_moe.h": "constexpr long kMost = 65535LL * 256;\n"}
        with mock.patch.dict(boundaries.FILE_CONSTANTS, {"src/kernels/ggml/topk_moe.h": {16776960: "why"}}):
            other = self.check({"src/kernels/ggml/other.h": expr["src/kernels/ggml/topk_moe.h"]})
        self.assertEqual(other, [
            "src/kernels/ggml/other.h:1: uses constant expression 65535LL * 256 (== 16776960), "
            "which is not an allowed constant"])
        with mock.patch.dict(boundaries.FILE_CONSTANTS, {"src/kernels/ggml/topk_moe.h": {16776960: "why"}}):
            self.assertEqual(self.check(expr), [])
        with mock.patch.dict(boundaries.FILE_CONSTANTS, {"src/kernels/ggml/topk_moe.h": {16776960: "why", 99999: "why"}}):
            self.assertEqual(self.check(expr), [
                "src/kernels/ggml/topk_moe.h: allowed the constant 99999 it no longer needs"])

    def test_only_sources_under_src_are_checked(self):
        checked, problems = boundaries.check(self.root, [])
        self.assertEqual((checked, problems), (0, []))
        self.assertEqual(self.check({"tests/unit/a.cc": "cudaStream_t s;\n", "src/notes.md": "epoll_wait\n"}), [])

    def test_exceptions_are_named_and_kept_exact(self):
        with mock.patch.dict(boundaries.EXCEPTIONS, {"src/runtime/a.cc": {boundaries.LINUX: "why"}}):
            self.assertEqual(self.check({"src/runtime/a.cc": "int e = eventfd(0, 0);\n"}), [])
            self.assertEqual(self.check({"src/runtime/a.cc": "int e = 0;\n"}), [
                "src/runtime/a.cc: allowed an exception to the linux rule it no longer needs"])
            self.assertEqual(self.check({"src/runtime/a.cc": "cudaStream_t s;\n"}), [
                "src/runtime/a.cc:1: uses cudaStream_t, which is CUDA's",
                "src/runtime/a.cc: allowed an exception to the linux rule it no longer needs"])

    def test_runtime_arch_gating_is_rejected_in_kernels_and_runtime(self):
        violations = (
            ("if (q.arch == 121) return true;", "compares runtime arch/cc (q.arch == 121)"),
            ("if (device.arch < 90) return false;", "compares runtime arch/cc (device.arch < 90)"),
            ("int m = min_arch;", "uses runtime arch-gating identifier min_arch"),
            ("int m = max_arch;", "uses runtime arch-gating identifier max_arch"),
            ("cfg.min_arch = 121;", "uses runtime arch-gating identifier min_arch"),
            ("int a = QueryDeviceArch();", "uses runtime arch-gating identifier QueryDeviceArch"),
            ("int a = kCutlassArch;", "uses runtime arch-gating identifier kCutlassArch"),
            ("int a = kSm86Arch;", "uses runtime arch-gating identifier kSm86Arch"),
            ('if (device_class == "sm_86") return true;', 'gates on runtime device_class (device_class == "sm_86")'),
            ('if ("sm_121" != device_class) return false;', 'gates on runtime device_class ("sm_121" != device_class)'),
            ("if (dev.cc >= 800) return true;", "compares runtime arch/cc (dev.cc >= 800)"),
            ("if (cc == 121) return true;", "compares runtime arch/cc (cc == 121)"),
            ("if (device_cc >= 1200) return true;", "compares runtime arch/cc (device_cc >= 1200)"),
            ("if (major == 12 && minor == 1) return true;", "compares compute-capability minor (minor == 1)"),
            ("if (blackwell_mma_available(cc)) return true;", "uses runtime arch-gating identifier blackwell_mma_available"),
            ("return Foo(q.arch);", "inspects runtime q.arch"),
            ("return AffineDeviceArch() == 121U;", "uses runtime arch-gating identifier AffineDeviceArch() =="),
            ("return AffineDeviceArch() >= kMin;", "uses runtime arch-gating identifier AffineDeviceArch() >="),
            ("return kMin > decode::AffineDeviceArch();", "uses runtime arch-gating identifier > decode::AffineDeviceArch()"),
        )
        for path in ("src/kernels/ggml/custom.cc", "src/runtime/custom.cc"):
            for snippet, needle in violations:
                with self.subTest(path=path, snippet=snippet):
                    found = self.check({path: f"bool f() {{ {snippet} }}\n"})
                    self.assertTrue(any(needle in problem for problem in found), found)

    def test_runtime_arch_exempt_forwarding_compiled_and_logging_pass(self):
        safe = (
            "// if (q.arch == 121) return true;\n"
            'const char* note = "device_class == \\"sm_86\\"";\n'
            "bool ok = CompiledFor(q.arch) && CompiledForBlockScaledMma(q.arch);\n"
            "Query next{.arch = device.arch};\n"
            'auto key = std::format("arch={}", device.arch);\n'
            "hash.Update(q.arch);\n"
            'Log("arch={}", q.arch);\n'
            "auto features = execution::FeaturesForArch(AffineDeviceArch());\n"
        )
        for path in ("src/kernels/ggml/custom.cc", "src/runtime/custom.cc"):
            with self.subTest(path=path):
                self.assertEqual(self.check({path: safe}), [])

    def test_runtime_arch_allowlist_enforces_monotonic_max_cap(self):
        path = "src/kernels/ggml/custom.cc"
        with mock.patch.dict(boundaries.ARCH_GATING_ALLOWLIST, {path: (2, "temporary")}):
            # Below or at cap passes (count can go down to 0).
            self.assertEqual(self.check({path: "int x = 0;\n"}), [])
            self.assertEqual(self.check({path: "bool f() { return q.arch == 121; }\n"}), [])
            self.assertEqual(self.check({path: "bool f() { return q.arch == 121 || device.arch < 90; }\n"}), [])
            # Exceeding cap fails with summary and line-level findings.
            found = self.check({
                path: "bool f() { return q.arch == 121 || device.arch < 90 || device.arch >= 120; }\n"
            })
            self.assertEqual(len(found), 4)
            self.assertIn("3 runtime-arch gating site(s) exceed allowlist cap 2", found[0])


class ThisTree(unittest.TestCase):
    def test_this_trees_sources_keep_to_their_boundaries(self):
        checked, problems = boundaries.check(REPO, boundaries.scope_files(REPO))
        self.assertGreater(checked, 100)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
