// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3/recon_gemm.h"

#include <cublasLt.h>
#include <cublas_api.h>
#include <cuda_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "kernels/exl3/launch.h"
#include "kernels/exl3/validate.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::exl3 {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

// The cuBLASLt this build was compiled against: the SDK's pinned 13.10.0.20
// (D-076), which reports major * 10000 + minor * 100 + patch.
constexpr std::size_t kPinned = CUBLAS_VERSION;

// cuBLAS's switches that change which kernels run or how they round;
// logging and NVTX ranges change neither (kernels/ggml/cublas.cc).
bool NumericsSwitch(std::string_view name) {
  for (const std::string_view logging :
       {"CUBLAS_LOGINFO_DBG", "CUBLAS_LOGDEST_DBG", "CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_FILE",
        "CUBLASLT_LOG_MASK", "CUBLAS_NVTX_LEVEL", "CUBLASLT_NVTX_LEVEL"}) {
    if (name == logging) {
      return false;
    }
  }
  return name.starts_with("CUBLAS") || name == "NVIDIA_TF32_OVERRIDE";
}

constexpr std::array<cublasLtMatmulAlgoConfigAttributes_t, 9> kAttributes{
    CUBLASLT_ALGO_CONFIG_ID,
    CUBLASLT_ALGO_CONFIG_TILE_ID,
    CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
    CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
    CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_STAGES_ID,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
    CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

// Descriptors of one GEMM, destroyed with it.
struct Descriptors {
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t d = nullptr;

  Descriptors() = default;
  Descriptors(const Descriptors&) = delete;
  Descriptors& operator=(const Descriptors&) = delete;
  Descriptors(Descriptors&&) = delete;
  Descriptors& operator=(Descriptors&&) = delete;
  ~Descriptors() {
    if (d != nullptr) {
      (void)cublasLtMatrixLayoutDestroy(d);
    }
    if (b != nullptr) {
      (void)cublasLtMatrixLayoutDestroy(b);
    }
    if (a != nullptr) {
      (void)cublasLtMatrixLayoutDestroy(a);
    }
    if (operation != nullptr) {
      (void)cublasLtMatmulDescDestroy(operation);
    }
  }
};

std::string Status(cublasStatus_t status) { return cublasLtGetStatusString(status); }

std::uint32_t OperandAlignment(std::uint64_t address) {
  return static_cast<std::uint32_t>(
      address == 0 ? 256U : std::clamp<std::uint64_t>(address & (~address + 1U), 16U, 256U));
}

// Picks the top valid heuristic candidate within workspace_bytes, preferring
// Blackwell TMA (algo ID 67) over Ampere cutlass_80 fallbacks.
std::size_t PickBestHeuristicAlgo(const std::array<cublasLtMatmulHeuristicResult_t, 64>& results,
                                  std::size_t count, std::uint64_t max_workspace) {
  std::size_t pick = results.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_workspace) {
      continue;
    }
    int algo_id = 0;
    std::size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id,
                                             sizeof(algo_id), &sz) == CUBLAS_STATUS_SUCCESS &&
        algo_id == 67) {
      return i;
    }
    if (pick == results.size()) {
      pick = i;
    }
  }
  return pick;
}

}  // namespace

// Callers retain descriptors through submission, even after eviction.
// Include the pin and every input to heuristic selection, never raw addresses.
struct ReconGemm::Heuristics {
  using Key = std::tuple<int, int, int, int, int, int, int, std::uint32_t, std::uint32_t,
                         std::uint32_t, std::uint64_t, decltype(LtAlgorithm::config)>;
  std::mutex mutex;
  static constexpr std::size_t kCapacity = 4096;
  struct Entry {
    std::shared_ptr<const Prepared> prepared;
    std::list<Key>::iterator position;
  };
  std::list<Key> recent;
  std::map<Key, Entry> chosen;
};

ReconGemm::ReconGemm(cublasLtContext* handle, std::unique_ptr<Heuristics> heuristics)
    : handle_(handle), heuristics_(std::move(heuristics)) {}

std::expected<std::unique_ptr<ReconGemm>, KernelFailure> ReconGemm::Create() {
  if (const std::size_t loaded = cublasLtGetVersion(); loaded != kPinned) {
    return Rejected(std::format("cuBLASLt {} is loaded; this build needs {}", loaded, kPinned));
  }
  for (char** entry = environ; *entry != nullptr; ++entry) {
    const std::string_view variable(*entry);
    const std::string_view name = variable.substr(0, variable.find('='));
    if (NumericsSwitch(name)) {
      return Rejected(std::format("{} is set, which changes how cuBLAS computes", name));
    }
  }
  if (!providers::GuardBlockingDriverCall().ok()) {
    return Rejected("cublasLtCreate in submit region");
  }
  cublasLtHandle_t handle = nullptr;
  if (const cublasStatus_t status = cublasLtCreate(&handle); status != CUBLAS_STATUS_SUCCESS) {
    return Rejected("cublasLtCreate failed: " + Status(status));
  }
  return std::unique_ptr<ReconGemm>(new ReconGemm(handle, std::make_unique<Heuristics>()));
}

ReconGemm::~ReconGemm() {
  heuristics_.reset();
  (void)cublasLtDestroy(handle_);
}

// The GEMM's descriptors and its pinned algorithm, checked by cuBLASLt.
struct ReconGemm::Prepared {
  Descriptors descriptors;
  cublasLtMatmulAlgo_t algo{};
};

std::expected<std::shared_ptr<const ReconGemm::Prepared>, KernelFailure> ReconGemm::Prepare(
    const ReconGemmOperands& o, const LtAlgorithm& algorithm, int sm_count) const {
  if (auto checked = CheckReconGemm(o); !checked) {
    return std::unexpected(checked.error());
  }
  if (sm_count < 1) {
    return Rejected(std::format("{} SMs targeted", sm_count));
  }
  // A pin runs only the GEMM it was pinned for (validate.h, LtAlgorithm).
  if ((o.batch > 1 && algorithm.config != decltype(algorithm.config){}) || algorithm.m != o.m ||
      algorithm.k != o.k || algorithm.n != o.n || algorithm.ldc != o.ldc ||
      algorithm.output != o.output) {
    return Rejected(std::format(
        "the algorithm was pinned for m = {}, k = {}, n = {}, ldc = {} ({}), not m = {}, k = {}, "
        "n = {}, ldc = {} ({}): each GEMM runs its own pin",
        algorithm.m, algorithm.k, algorithm.n, algorithm.ldc,
        algorithm.output == Output::kF32 ? "HSS" : "HSH", o.m, o.k, o.n, o.ldc,
        o.output == Output::kF32 ? "HSS" : "HSH"));
  }
  const std::uint32_t align_a = OperandAlignment(o.w);
  const std::uint32_t align_b = OperandAlignment(o.x);
  const std::uint32_t align_d = OperandAlignment(o.y);
  const Heuristics::Key key{o.batch,
                            o.m,
                            o.k,
                            o.n,
                            o.ldc,
                            static_cast<int>(o.output),
                            sm_count,
                            align_a,
                            align_b,
                            align_d,
                            o.workspace_bytes,
                            algorithm.config};
  const std::scoped_lock lock(heuristics_->mutex);
  if (const auto found = heuristics_->chosen.find(key); found != heuristics_->chosen.end()) {
    auto& recent = heuristics_->recent;
    recent.splice(recent.begin(), recent, found->second.position);
    return found->second.prepared;
  }
  auto prepared = std::make_shared<Prepared>();
  const auto publish = [&]() -> std::shared_ptr<const Prepared> {
    auto& cache = *heuristics_;
    if (cache.chosen.size() == Heuristics::kCapacity) {
      cache.chosen.erase(cache.recent.back());
      cache.recent.pop_back();
    }
    cache.recent.push_front(key);
    cache.chosen.emplace(key, Heuristics::Entry{prepared, cache.recent.begin()});
    return prepared;
  };
  Descriptors& descriptors = prepared->descriptors;
  const cudaDataType_t out_type = o.output == Output::kF32 ? CUDA_R_32F : CUDA_R_16F;
  cublasStatus_t status =
      cublasLtMatmulDescCreate(&descriptors.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const std::int32_t sms = sm_count;
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatmulDescSetAttribute(descriptors.operation,
                                            CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sms, sizeof sms);
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatrixLayoutCreate(&descriptors.a, CUDA_R_16F, static_cast<std::uint64_t>(o.n),
                                        static_cast<std::uint64_t>(o.k), o.n);
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatrixLayoutCreate(&descriptors.b, CUDA_R_16F, static_cast<std::uint64_t>(o.k),
                                        static_cast<std::uint64_t>(o.m), o.k);
  }
  if (status == CUBLAS_STATUS_SUCCESS) {
    status = cublasLtMatrixLayoutCreate(&descriptors.d, out_type, static_cast<std::uint64_t>(o.n),
                                        static_cast<std::uint64_t>(o.m), o.ldc);
  }
  if (o.batch > 1) {
    const auto batched = [&](cublasLtMatrixLayout_t layout, std::int64_t stride) {
      if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                  &o.batch, sizeof(o.batch));
      if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
    };
    batched(descriptors.a, static_cast<std::int64_t>(o.k) * o.n);
    batched(descriptors.b, static_cast<std::int64_t>(o.m) * o.k);
    batched(descriptors.d, static_cast<std::int64_t>(o.m) * o.ldc);
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    return Rejected("describing the GEMM failed: " + Status(status));
  }
  // The algorithm from its configuration alone (cublaslt_pin_probe.cc):
  // initialized by its ID, then every other attribute set at the size
  // cuBLASLt reports for it. When config is all zeros (generic device
  // reconstruction for unpinned shapes), select a zero-workspace algorithm
  // via cublasLtMatmulAlgoGetHeuristic.
  const bool is_unpinned = algorithm.config == decltype(algorithm.config){};
  cublasLtMatmulAlgo_t& algo = prepared->algo;
  if (is_unpinned) {
    // cuBLASLt assumes 256-byte operands unless told otherwise and never sees
    // the addresses; pass each operand's own alignment (clamped to [16, 256])
    // so 256B-aligned A/B in scratch are not downgraded when only D is 16B/64B.
    cublasLtMatmulPreference_t pref = nullptr;
    status = cublasLtMatmulPreferenceCreate(&pref);
    if (status != CUBLAS_STATUS_SUCCESS) {
      return Rejected("cublasLtMatmulPreferenceCreate failed: " + Status(status));
    }
    const std::uint64_t max_workspace = o.workspace_bytes;
    status = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &max_workspace, sizeof(max_workspace));
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align_a, sizeof(align_a));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align_b, sizeof(align_b));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align_d, sizeof(align_d));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align_d, sizeof(align_d));
    }
    std::array<cublasLtMatmulHeuristicResult_t, 64> heuristics{};
    int returned = 0;
    if (status == CUBLAS_STATUS_SUCCESS) {
      status = cublasLtMatmulAlgoGetHeuristic(
          handle_, descriptors.operation, descriptors.a, descriptors.b, descriptors.d,
          descriptors.d, pref, static_cast<int>(heuristics.size()), heuristics.data(), &returned);
    }
    (void)cublasLtMatmulPreferenceDestroy(pref);
    const std::size_t pick =
        (status == CUBLAS_STATUS_SUCCESS && returned > 0)
            ? PickBestHeuristicAlgo(heuristics, static_cast<std::size_t>(returned),
                                    o.workspace_bytes)
            : heuristics.size();
    if (pick >= heuristics.size()) {
      return Rejected("cuBLASLt found no heuristic algorithm within the workspace for this GEMM");
    }
    algo = heuristics[pick].algo;
    return publish();
  }
  const std::uint64_t algo_id = algorithm.config[0];
  if (algo_id > INT32_MAX) {
    return Rejected(std::format("algorithm {}", algo_id));
  }
  status = cublasLtMatmulAlgoInit(handle_, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                                  out_type, out_type, static_cast<int>(algo_id), &algo);
  for (std::size_t i = 1; status == CUBLAS_STATUS_SUCCESS && i < kAttributes.size(); ++i) {
    std::size_t size = 0;
    status = cublasLtMatmulAlgoConfigGetAttribute(&algo, kAttributes.at(i), nullptr, 0, &size);
    if (status != CUBLAS_STATUS_SUCCESS || size == 0 || size > sizeof(std::uint64_t)) {
      return Rejected(std::format("cuBLASLt reports no size for algorithm attribute {}", i));
    }
    const std::uint64_t value = algorithm.config.at(i);
    if (size < sizeof(std::uint64_t) && (value >> (8 * size)) != 0) {
      return Rejected(
          std::format("algorithm attribute {} = {} does not fit {} bytes", i, value, size));
    }
    // Little-endian: the value's low bytes.
    status = cublasLtMatmulAlgoConfigSetAttribute(&algo, kAttributes.at(i), &value, size);
  }
  if (status != CUBLAS_STATUS_SUCCESS) {
    return Rejected("building the pinned algorithm failed: " + Status(status));
  }
  cublasLtMatmulHeuristicResult_t checked{};
  status = cublasLtMatmulAlgoCheck(handle_, descriptors.operation, descriptors.a, descriptors.b,
                                   descriptors.d, descriptors.d, &algo, &checked);
  if (status != CUBLAS_STATUS_SUCCESS) {
    return Rejected("cuBLASLt refuses the pinned algorithm for this GEMM: " + Status(status));
  }
  if (checked.workspaceSize != 0) {
    return Rejected(std::format("the pinned algorithm needs {} bytes of workspace; none is given",
                                checked.workspaceSize));
  }
  return publish();
}

std::expected<void, KernelFailure> ReconGemm::Check(const ReconGemmOperands& operands,
                                                    const LtAlgorithm& algorithm,
                                                    int sm_count) const {
  auto prepared = Prepare(operands, algorithm, sm_count);
  if (!prepared) {
    return std::unexpected(prepared.error());
  }
  return {};
}

std::expected<void, KernelFailure> ReconGemm::Run(LaunchContext& launch, const ReconGemmOperands& o,
                                                  const LtAlgorithm& algorithm, int sm_count) {
  auto prepared = Prepare(o, algorithm, sm_count);
  if (!prepared) {
    return std::unexpected(prepared.error());
  }
  const Descriptors& descriptors = (*prepared)->descriptors;
  const cublasLtMatmulAlgo_t& algo = (*prepared)->algo;
  const float alpha = 1.0F;
  const float beta = 0.0F;
  return launch.Run([&](void* stream) -> std::expected<void, KernelFailure> {
    // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
    const cublasStatus_t launched = cublasLtMatmul(
        handle_, descriptors.operation, &alpha, reinterpret_cast<const void*>(o.w), descriptors.a,
        reinterpret_cast<const void*>(o.x), descriptors.b, &beta, reinterpret_cast<void*>(o.y),
        descriptors.d, reinterpret_cast<void*>(o.y), descriptors.d, &algo,
        reinterpret_cast<void*>(o.workspace), o.workspace_bytes, static_cast<cudaStream_t>(stream));
    // NOLINTEND(performance-no-int-to-ptr)
    if (launched != CUBLAS_STATUS_SUCCESS) {
      return std::unexpected(KernelFailure{.error = KernelError::kUnknown,
                                           .detail = "cublasLtMatmul failed: " + Status(launched)});
    }
    return {};
  });
}

}  // namespace llmp::kernels::exl3
