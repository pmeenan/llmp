// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <thread>

#include "kernels/common/device_backend.h"
#include "kernels/common/recording_launch.h"
#include "kernels/common/sharded_program.h"
#include "kernels/compose/kernel_set.h"
#include "providers/collective_schedule.h"
#include "providers/device_runtime.h"
#include "providers/roce.h"
#include "support/ggml_sharded.h"
#include "support/sharded_step.h"
bool ShardKernel(void*, bool, bool, std::uint64_t, std::uint64_t, std::uint64_t, unsigned, unsigned,
                 unsigned);
namespace {
using namespace llmp::providers;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Op = CollectiveOp;
using El = CollectiveElement;
#define CHECK_OK(x)                                          \
  do {                                                       \
    if (!(x)) {                                              \
      fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); \
      std::exit(1);                                          \
    }                                                        \
  } while (false)
template <class T, class E>
T Get(std::expected<T, E> v) {
  if (!v) {
    if constexpr (std::is_same_v<E, std::string>)
      fprintf(stderr, "%s\n", v.error().c_str());
    else if constexpr (requires { v.error().detail; })
      fprintf(stderr, "%s\n", v.error().detail.c_str());
    else
      fprintf(stderr, "%s\n", v.error().text());
    std::exit(1);
  }
  return std::move(*v);
}
int Rendezvous(unsigned rank) {
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(19382);
  inet_pton(AF_INET, "10.100.208.2", &addr.sin_addr);
  for (int i = 0; i < 600; ++i) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK_OK(fd >= 0);
    auto* sa = reinterpret_cast<sockaddr*>(&addr);
    if (rank == 0) {
      int yes = 1;
      setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
      CHECK_OK(!bind(fd, sa, sizeof(addr)) && !listen(fd, 1));
      int peer = accept(fd, nullptr, nullptr);
      close(fd);
      CHECK_OK(peer >= 0);
      return peer;
    }
    if (!connect(fd, sa, sizeof(addr))) return fd;
    close(fd);
    std::this_thread::sleep_for(100ms);
  }
  std::exit(1);
}
}  // namespace
int main(int argc, char** argv) {
  const bool sharded = argc == 3 && std::string_view(argv[2]) == "sharded";
  const std::string_view mode = argc == 3 ? argv[2] : "";
  const bool measure = mode == "tp2" || mode == "ep2" || mode == "pp2";
  const bool ggml_sharded = measure || (argc == 3 && std::string_view(argv[2]) == "ggml-sharded");
  CHECK_OK(argc == 2 || sharded || ggml_sharded);
  unsigned rank = argv[1][0] == '1' ? 1u : 0u;
  int fd = Rendezvous(rank);
  auto exchange = [&](std::vector<std::byte> data) {
    auto n = static_cast<ssize_t>(data.size());
    CHECK_OK(send(fd, data.data(), data.size(), 0) == n);
    CHECK_OK(recv(fd, data.data(), data.size(), MSG_WAITALL) == n);
    return data;
  };
  auto sync = [&] { exchange({std::byte{}}); };
  auto device = Get(OpenDevice(0));
  auto& mem = *device.memory;
  auto& exec = *device.execution;
  auto id = Get(exec.CreateStream());
  auto stream = Get(exec.Submission(id));
  auto wait = [&] {
    auto fence = Get(exec.Record(id));
    while (Get(exec.Query(fence)) == FenceState::kPending) {
    }
    CHECK_OK(exec.Release(fence));
  };
  constexpr unsigned mib = 1 << 20;
  namespace kn = llmp::kernels;
  std::unique_ptr<kn::DeviceBackend> backend;
  const auto aligned = [&](std::uint64_t bytes) {
    auto granularity = mem.Granularity().value();
    return (bytes + granularity - 1) / granularity * granularity;
  };
  std::uint64_t capacity = 64 * mib;
  if (ggml_sharded) {
    CHECK_OK(kn::RegisterBuildKernels());
    backend = Get(kn::CreateDeviceBackend(0, exec, id, {}));
    capacity += aligned(backend->library_workspace_bytes()) + aligned(backend->persistent_bytes());
  }
  Bytes size{capacity};
  auto va = Get(mem.Reserve(size));
  auto backing = Get(mem.Create(0, size));
  CHECK_OK(mem.Map(va, {}, backing) && mem.SetAccess(va, {}, size, Access::kReadWrite));
  auto base = Get(mem.RangeOf(va)).base;
  auto in = base + mib, out = in + 16 * mib;
  auto* phase = new (Get(AllocatePinned(sizeof(PhaseControl)))) PhaseControl{};
  auto* src = static_cast<unsigned*>(Get(AllocatePinned(16 * mib)));
  auto* dst = static_cast<unsigned*>(Get(AllocatePinned(16 * mib)));
  CollectiveLimits limits;

  auto link = MakeRoceProvider(rank, limits);
  auto bytes = link->PoolBytes(limits);
  auto* host = static_cast<std::byte*>(Get(AllocatePinned(bytes)));
  CollectivePool pool{host, Get(PinnedDeviceAddress(host)), bytes};
  auto connect = [&](uint16_t session) {
    CHECK_OK(link->Register(pool));
    if (session == 3) CHECK_OK(!link->Offer(1));
    auto peer = exchange(Get(link->Offer(session)));
    CHECK_OK(link->Connect(peer));
    sync();
    phase->seq_base = MakeSeqBase(session, 0);
  };
  connect(1);
  auto copy = [&](uint64_t addr, void* data, size_t n) {
    CHECK_OK(
        CopyAsync(stream, reinterpret_cast<void*>(addr), data, n, CopyKind::kHostToDevice).ok());
  };
  auto run = [&](CollectiveCall call, RecordedWork* graph) {
    copy(base, phase, sizeof(*phase));
    if (graph)
      CHECK_OK(Replay(*graph, stream).ok());
    else
      CHECK_OK(link->Queue(stream, call));
  };
  auto capture = [&](CollectiveCall call) {
    CHECK_OK(BeginRecording(stream).ok());
    CHECK_OK(link->Queue(stream, call));
    return Get(EndRecording(stream));
  };
  auto advance = [&](CollectiveCall c) {
    auto health = link->Health();
    if (health.error != CollectiveError::kNone) {
      fprintf(stderr, "link error %u at %lu\n", static_cast<unsigned>(health.error),
              phase->seq_base);
      std::exit(1);
    }
    phase->seq_base += WireOpsFor(c, limits);
  };
  auto cleanup = [&] {
    FreePinned(host);
    FreePinned(src);
    FreePinned(dst);
    FreePinned(phase);
    CHECK_OK(exec.DestroyStream(id) && mem.Unmap(va, {}, size) && mem.Release(backing) &&
             mem.Free(va));
    close(fd);
  };
  if (ggml_sharded) {
    namespace co = llmp::components;
    namespace fixture = llmp::test_support::sharded;
    CHECK_OK(backend->FundConstruction([](std::uint64_t) { return true; }, [](std::uint64_t) {}));
    std::vector<std::uint64_t> workspaces{base + 64 * mib};
    if (backend->persistent_bytes())
      workspaces.push_back(workspaces.front() + aligned(backend->library_workspace_bytes()));
    auto bound_workspaces = backend->BindWorkspaces(workspaces);
    if (!bound_workspaces) fprintf(stderr, "%s\n", bound_workspaces.error().c_str());
    CHECK_OK(bound_workspaces);
    auto api = backend->Backend();
    auto launch = Get(backend->Launch({base + 32 * mib, Bytes(32 * mib)}));
    for (bool greedy : {false, true}) {
      using enum fixture::Placement;
      const unsigned rows = measure ? (greedy ? 1U : fixture::kMaxRows) : 2U;
      auto model = Get(fixture::Make(greedy,
                                     mode == "pp2"   ? kPipeline
                                     : mode == "ep2" ? kExpert
                                                     : kTensor,
                                     rows, measure && greedy ? 8U : 0U));
      auto local = model.Local(rank);
      const auto& part = model.parts.devices.at(rank);
      std::vector<std::vector<unsigned>> reference;
      for (bool partitioned : {false, true}) {
        const auto& step = partitioned ? local : model.whole;
        const auto& g = step.graph;
        auto plan = Get(llmp::planner::Plan(g.Clone(), backend->registry(), backend->device(), {},
                                            {.capturable = true,
                                             .staged = fixture::Staged(step),
                                             .written = api.written,
                                             .within = api.within,
                                             .shape = &model.shape}));
        std::map<llmp::ir::WeightRef, std::uint64_t> weights;
        std::map<llmp::ir::StateRef, std::uint64_t> states;
        std::uint64_t next = 0;
        auto upload = [&](const void* data, std::size_t n) {
          CHECK_OK(next + n <= 16 * mib);
          const auto addr = in + next;
          auto* buf = reinterpret_cast<std::byte*>(src) + next;
          std::memcpy(buf, data, n);
          copy(addr, buf, n);
          next += (n + 255) & ~255ULL;
          return addr;
        };
        for (const auto& w : step.weights) {
          const auto& t = g.tensor(w.tensor);
          const auto leaf =
              std::ranges::find(part.leaves, w.tensor, &llmp::planner::LeafBinding::local);
          CHECK_OK(!partitioned || leaf != part.leaves.end());
          const auto slice = partitioned ? leaf->slice : llmp::planner::Slice{};
          CHECK_OK(slice.stacked == 1);
          const auto values = fixture::Weights(t, w.ref, slice);
          if (t.format.encoding == llmp::format::Encoding::kQ8_0) {
            // Fixed 2^-10 scale in binary16, followed by 32 signed codes.
            CHECK_OK(values.size() % 32 == 0);
            std::vector<std::int8_t> packed(values.size() / 32 * 34);
            for (std::size_t i = 0; i < values.size(); ++i) {
              const auto block = i / 32 * 34;
              packed[block + 1] = 0x14;
              packed[block + 2 + i % 32] = static_cast<std::int8_t>(std::round(values[i] * 1024.F));
            }
            weights[w.ref] = upload(packed.data(), packed.size());
          } else {
            CHECK_OK(t.format.encoding == llmp::format::Encoding::kF32);
            weights[w.ref] = upload(values.data(), values.size() * sizeof(float));
          }
        }
        for (const auto& st : step.state) {
          const auto& t = g.tensor(st.tensor);
          std::vector<std::byte> zero(llmp::ir::Elements(t.shape()) *
                                      llmp::ir::UnitBytes(t.format));
          states[st.ref] = upload(zero.data(), zero.size());
        }
        wait();
        kn::Addresses addresses{};
        addresses.activations = out;
        addresses.activation_bytes = 15 * mib;
        addresses.weight = [&](const auto& ref, auto) { return weights.at(ref); };
        addresses.state = [&](const auto& ref) { return states.at(ref); };
        kn::LowerInput input(plan, step, model.shape, addresses, fixture::kContext);
        if (partitioned) {
          input.collective = link.get();
          input.groups = model.parts.groups;
        }
        auto program = Get(api.lower(input));
        CHECK_OK(program->collective() == input.collective && program->AllowsStream(stream));
        CHECK_OK(!partitioned ||
                 (program->wire_ops() >= (mode == "pp2" ? 1U : 5U) && !program->AllowsStream({})));
        auto bound = program->Bind(*launch);
        if (!bound) fprintf(stderr, "bind: %s\n", bound.error().detail.c_str());
        CHECK_OK(bound && program->capturable());
        std::unique_ptr<kn::Recorded> graph;
        CHECK_OK(program->outputs().size() ==
                 (partitioned ? static_cast<std::size_t>(model.parts.outputs.front().device == rank)
                              : 1U));
        if (partitioned) sync();
        std::vector<double> times;
        auto start = Get(CreateTimingMark()), finish = Get(CreateTimingMark());
        const unsigned passes = measure ? 110U : 4U;
        for (unsigned pass = 0; pass < passes; ++pass) {
          std::vector<std::int32_t> tokens(rows);
          for (unsigned i = 0; i < rows; ++i)
            tokens[i] = static_cast<int>((pass + 3 + 6 * i) % fixture::kVocab);
          next = 0;
          for (const auto& slot : program->inputs()) {
            if (slot.phase_control) {
              ++phase->phase_id;
              continue;
            }
            std::vector<std::int64_t> values;
            auto entry = std::ranges::find(step.inputs, slot.tensor, &co::StepInput::tensor);
            if (entry != step.inputs.end())
              values = Get(co::InputValues(*entry, model.shape, tokens));
            else {
              auto c = std::ranges::find(part.constants, slot.tensor,
                                         &llmp::planner::ConstantValues::local);
              CHECK_OK(partitioned && c != part.constants.end());
              values.assign(c->ints.begin(), c->ints.end());
            }
            CHECK_OK(next + slot.bytes <= 16 * mib);
            auto* buf = reinterpret_cast<std::byte*>(src) + next;
            if (slot.bytes == values.size() * 8)
              std::memcpy(buf, values.data(), slot.bytes);
            else {
              CHECK_OK(slot.bytes == values.size() * 4);
              for (auto v : values) {
                auto i = static_cast<std::int32_t>(v);
                std::memcpy(buf, &i, 4);
                buf += 4;
              }
            }

            next += slot.bytes;
          }
          auto submit = [&] {
            std::size_t offset = 0;
            for (const auto& slot : program->inputs()) {
              if (slot.phase_control)
                copy(slot.device_address, phase, sizeof(*phase));
              else {
                copy(slot.device_address, reinterpret_cast<std::byte*>(src) + offset, slot.bytes);
                offset += slot.bytes;
              }
            }
            return program->Run(*launch, stream);
          };
          if (partitioned && pass == 1) graph = Get(launch->Capture(stream, submit));
          if (measure && partitioned && pass >= 10) CHECK_OK(RecordTimingMark(start, stream).ok());
          auto ran = graph ? launch->Launch(stream, *graph) : submit();
          if (!ran) fprintf(stderr, "run: %s\n", ran.error().detail.c_str());
          CHECK_OK(ran);
          for (const auto& slot : program->outputs()) {
            CHECK_OK(slot.bytes == (greedy ? rows : rows * fixture::kVocab) * 4);
            CHECK_OK(CopyAsync(stream, dst, reinterpret_cast<void*>(slot.device_address),
                               slot.bytes, CopyKind::kDeviceToHost)
                         .ok());
          }
          if (measure && partitioned && pass >= 10) CHECK_OK(RecordTimingMark(finish, stream).ok());
          wait();
          if (measure && partitioned && pass >= 10)
            times.push_back(Get(ElapsedMilliseconds(start, finish)) * 1000.0);
          CHECK_OK(link->Health().error == CollectiveError::kNone);
          if (!partitioned) {
            CHECK_OK(program->outputs().size() == 1);
            reference.emplace_back(dst, dst + program->outputs().front().bytes / 4);
            continue;
          }
          float worst = 0;
          if (!program->outputs().empty()) {
            for (std::size_t i = 0; i < reference[pass].size(); ++i) {
              if (greedy)
                CHECK_OK(dst[i] == reference[pass][i]);
              else {
                const float delta = std::abs(std::bit_cast<float>(dst[i]) -
                                             std::bit_cast<float>(reference[pass][i]));
                CHECK_OK(std::isfinite(delta) && delta <= 0.002F);
                worst = std::max(worst, delta);
              }
            }
          }
          if (!measure) sync();
          if (!measure)
            printf("GGML rank %u %s %s seq %lu wires %lu outputs %zu max-error %.8g passed\n", rank,
                   greedy ? "greedy" : "logits", pass ? "replay" : "eager",
                   SeqCounter(phase->seq_base), program->wire_ops(), program->outputs().size(),
                   static_cast<double>(worst));
          phase->seq_base = *AdvanceSeqBase(phase->seq_base, program->wire_ops());
        }
        DestroyTimingMark(start);
        DestroyTimingMark(finish);
        if (measure && partitioned) {
          // A peer can submit late. Use the slower rank for each replay.
          auto data = std::as_bytes(std::span(times));
          auto peer = exchange({data.begin(), data.end()});
          double total = 0;
          for (std::size_t i = 0; i < times.size(); ++i) {
            double remote;
            std::memcpy(&remote, peer.data() + i * sizeof(double), sizeof(double));
            total += std::max(remote, times[i]);
          }
          const double mean = total / static_cast<double>(times.size());
          printf("%s rank %u rows %u wires %lu replay_us %.3f tokens/s %.2f\n", argv[2], rank, rows,
                 program->wire_ops(), mean, rows * 1e6 / mean);
        }
      }
    }
    launch.reset();
    backend->ReleaseWorkspaces();
    backend.reset();
    link->Disconnect();
    cleanup();
    return 0;
  }
  if (sharded) {
    using Ir = llmp::ir::Op;
    llmp::kernels::RecordingLaunch launch;
    for (unsigned rows : {5U, 1U}) {
      auto data = llmp::test_support::ShardCase::Make(rows, 123);
      CHECK_OK(data);
      auto& d = data->parts.devices.at(rank);
      const auto& g = d.graph;
      CHECK_OK(g.tensor_count() < 256);
      auto address = [&](llmp::ir::TensorId id) { return in + 4096ULL * id.v; };
      auto local = [&](NativeStream s, std::size_t start, std::size_t end) {
        for (const auto& n : g.nodes().subspan(start, end - start)) {
          const auto op = n.key.op;
          if (op == Ir::kInput || op == Ir::kWeight) continue;
          if (op != Ir::kMatMul && op != Ir::kUnary && op != Ir::kMul && op != Ir::kArgmax)
            return false;
          auto& x = g.tensor(n.src[0]);
          auto count = llmp::ir::Elements(g.tensor(n.out[0]).shape());
          if (count > 1024 ||
              !ShardKernel(s.handle, op == Ir::kMatMul, op == Ir::kArgmax, address(n.src[0]),
                           op == Ir::kMatMul || op == Ir::kMul ? address(n.src[1]) : 0,
                           address(n.out[0]), static_cast<unsigned>(count),
                           static_cast<unsigned>(x.ne(0)), static_cast<unsigned>(x.ne(1))))
            return false;
        }
        return true;
      };
      std::vector<llmp::kernels::TensorUse> uses;
      for (std::uint32_t t = 0; t < g.tensor_count(); ++t)
        uses.push_back({.address = address({t}), .bytes = 4096});
      auto program = llmp::kernels::ShardedProgram::Lower(
          g, data->parts.groups,
          {*link, limits, stream, base, address, local, {}, {}, std::move(uses)});
      CHECK_OK(program && (*program)->wire_ops() == 1);
      const auto digest = (*program)->digest();
      auto bytes_view = std::as_bytes(std::span(&digest, 1));
      std::vector<std::byte> fingerprint(bytes_view.begin(), bytes_view.end());
      CHECK_OK(exchange(fingerprint) == fingerprint);
      RecordedWork graph;
      for (unsigned pass = 0; pass < 3; ++pass) {
        auto inputs = llmp::test_support::ShardCase::Make(rows, 123 + pass);
        CHECK_OK(inputs);
        for (const auto& leaf : d.leaves) {
          auto values = inputs->Leaf(d, leaf);
          auto* buf = src + 1024 * leaf.local.v;
          std::memcpy(buf, values.data(), values.size() * sizeof(float));
          copy(address(leaf.local), buf, values.size() * sizeof(float));
        }
        phase->phase_id++;
        copy(base, phase, sizeof(*phase));
        if (pass == 1) {
          CHECK_OK(BeginRecording(stream).ok());
          CHECK_OK((*program)->Run(launch, stream));
          graph = Get(EndRecording(stream));
        }
        if (pass)
          CHECK_OK(Replay(graph, stream).ok());
        else
          CHECK_OK((*program)->Run(launch, stream));
        for (const auto& output : data->parts.outputs) {
          if (output.device != rank) continue;
          auto n = llmp::ir::Elements(g.tensor(output.local).shape());
          CHECK_OK(CopyAsync(stream, dst + 1024 * output.local.v,
                             reinterpret_cast<void*>(address(output.local)), n * 4,
                             CopyKind::kDeviceToHost)
                       .ok());
        }
        wait();
        CHECK_OK(link->Health().error == CollectiveError::kNone);
        for (unsigned i = 0; i < 2; ++i) {
          auto& output = data->parts.outputs.at(i);
          if (output.device != rank) continue;
          const auto* result = dst + 1024 * output.local.v;
          if (!i)
            CHECK_OK(!std::memcmp(result, inputs->logits.data(), inputs->logits.size() * 4));
          else
            for (unsigned j = 0; j < rows; ++j)
              CHECK_OK(result[j] == static_cast<unsigned>(inputs->tokens[j]));
        }
        sync();
        printf("rank %u rows %u %s seq %lu passed\n", rank, rows, pass ? "replay" : "eager",
               SeqCounter(phase->seq_base));
        phase->seq_base = *AdvanceSeqBase(phase->seq_base, (*program)->wire_ops());
      }
    }
    link->Disconnect();
    cleanup();
    return 0;
  }
  CollectiveCall call{Op::kSendRecv, El::kByte, 0, 0, 65536, in, out, base};
  auto persistent = capture(call);
  for (unsigned iter = 0; iter < 10000; ++iter) {
    for (unsigned j = 0; j < 16384; ++j) src[j] = (iter * 16384 + j) * 2654435761u + rank;
    copy(in, src, 65536);
    run(call, &persistent);
    CHECK_OK(
        CopyAsync(stream, dst, reinterpret_cast<void*>(out), 65536, CopyKind::kDeviceToHost).ok());
    wait();
    advance(call);
    for (unsigned j = 0; j < 16384; ++j) CHECK_OK(dst[j] == src[j] + 1 - 2 * rank);
  }
  puts("G3 dual rail 10000 full payload comparisons passed");
  for (bool graph : {false, true}) {
    auto test = [&](Op op, El el) {
      CollectiveCall c{op, el, 1, 0, op == Op::kVocabArgmax ? 5u : 9u, in, out, base};
      if (op == Op::kBroadcast && rank != c.root) c.input = 0;
      auto recording = capture(c);
      for (unsigned pass = 0; pass < 2; ++pass) {
        unsigned value = rank + 1 + pass;
        std::fill_n(src, 32, value);
        bool half = el == El::kF16 || el == El::kBf16;
        constexpr uint16_t fp16[] = {0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500};
        constexpr uint16_t bf16[] = {0, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0};
        auto table = el == El::kF16 ? fp16 : bf16;
        if (half) std::fill_n(reinterpret_cast<uint16_t*>(src), 9, table[value]);
        if (el == El::kF32)
          std::fill_n(reinterpret_cast<float*>(src), 9, static_cast<float>(value));
        auto candidates = [&](unsigned r) {
          return std::array<VocabCandidate, 5>{{{float(pass), 9 - r},
                                                {r ? NAN : 0, 1},
                                                {-INFINITY, 2},
                                                {r ? INFINITY : 0, 4},
                                                {float(r + pass), r}}};
        };
        if (op == Op::kVocabArgmax) memcpy(src, candidates(rank).data(), 40);
        copy(in, src, 128);
        CHECK_OK(FillAsync(stream, reinterpret_cast<void*>(out), 255, 128).ok());
        run(c, graph ? &recording : nullptr);
        CHECK_OK(CopyAsync(stream, dst, reinterpret_cast<void*>(out), 128, CopyKind::kDeviceToHost)
                     .ok());
        wait();
        advance(c);
        if (op == Op::kVocabArgmax) {
          for (unsigned j = 0; j < 5; ++j) {
            auto expected = VocabArgmaxReduce(std::array{candidates(0)[j], candidates(1)[j]});
            auto got = reinterpret_cast<VocabCandidate*>(dst)[j];
            CHECK_OK(got.global_id == expected.global_id &&
                     (got.value == expected.value ||
                      (std::isnan(got.value) && std::isnan(expected.value))));
          }
        } else if (op != Op::kBarrier)
          for (unsigned j = 0; j < (op == Op::kAllGather ? 18u : 9u); ++j) {
            unsigned sum = 3 + 2 * pass;
            if (half)
              CHECK_OK(reinterpret_cast<uint16_t*>(dst)[j] == table[sum]);
            else if (el == El::kF32)
              CHECK_OK(reinterpret_cast<float*>(dst)[j] == float(sum));
            else
              CHECK_OK(dst[j] == (op == Op::kAllGather   ? 1 + pass + j / 9
                                  : op == Op::kBroadcast ? 2 + pass
                                  : op == Op::kSendRecv  ? 2 + pass - rank
                                                         : sum));
          }
      }
    };
    for (auto el : {El::kF16, El::kBf16, El::kF32, El::kI32}) test(Op::kAllReduceSum, el);
    for (auto op : {Op::kAllGather, Op::kBroadcast, Op::kSendRecv, Op::kBarrier})
      test(op, El::kI32);
    test(Op::kVocabArgmax, El::kF32);
    // Multiple chunks wrap K=4, with a scalar tail on the final stripe.
    constexpr unsigned words = 4 * mib - 1;
    CollectiveCall large{Op::kAllReduceSum, El::kI32, 0, 0, words, in, out, base};
    auto recorded = capture(large);
    for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < words; ++i) src[i] = i + rank + pass;
      copy(in, src, words * 4);
      run(large, graph ? &recorded : nullptr);
      CHECK_OK(
          CopyAsync(stream, dst, reinterpret_cast<void*>(out), words * 4, CopyKind::kDeviceToHost)
              .ok());
      wait();
      advance(large);
      for (unsigned i = 0; i < words; ++i) CHECK_OK(dst[i] == 2 * (i + pass) + 1);
    }
    large.op = Op::kBroadcast;
    if (rank != large.root) large.input = 0;
    auto broadcast = capture(large);
    run(large, graph ? &broadcast : nullptr);
    CHECK_OK(
        CopyAsync(stream, dst, reinterpret_cast<void*>(out), words * 4, CopyKind::kDeviceToHost)
            .ok());
    wait();
    advance(large);
    for (unsigned i = 0; i < words; ++i) CHECK_OK(dst[i] == i + 1);
    printf("correctness graph=%d passed\n", graph);
  }
  auto begin = Get(CreateTimingMark()), end = Get(CreateTimingMark());
  CHECK_OK(FillAsync(stream, reinterpret_cast<void*>(in), 1, 16 * mib).ok());
  wait();
  for (bool graph : {false, true})
    for (unsigned kb : {8u, 16u, 32u, 64u, 256u, 1024u, 4096u, 16384u}) {
      CollectiveCall c{Op::kAllReduceSum, El::kF32, 0, 0, kb * 256, in, out, base};
      auto recording = capture(c);
      std::vector<double> times;
      sync();
      for (int i = -10; i < 101; ++i) {
        CHECK_OK(RecordTimingMark(begin, stream).ok());
        run(c, graph ? &recording : nullptr);
        CHECK_OK(RecordTimingMark(end, stream).ok());
        wait();
        advance(c);
        if (i >= 0) times.push_back(Get(ElapsedMilliseconds(begin, end)) * 1000.);
      }
      // Pair by iteration before taking quantiles. A late submitter can
      // see a short wait because its peer has already staged the chunk.
      auto local = std::as_bytes(std::span(times));
      auto other = exchange({local.begin(), local.end()});
      for (size_t i = 0; i < times.size(); ++i) {
        double remote;
        memcpy(&remote, other.data() + i * sizeof(double), sizeof(double));
        times[i] = std::max(times[i], remote);
      }
      std::sort(times.begin(), times.end());
      printf("%d %u KiB median %.2f p95 %.2f us %.3f GB/s\n", graph, kb, times[50], times[95],
             kb * 1.024 / times[50]);
    }
  DestroyTimingMark(begin);
  DestroyTimingMark(end);
  // No peer rendezvous between stream completion and healthy disconnect.
  run(call, &persistent);
  wait();
  link->Disconnect();
  sync();
  connect(2);
  puts("healthy disconnect and reconnect passed");
  for (unsigned fault = 0; fault < 2; ++fault) {
    sync();
    if (rank == 0) {
      phase->timeout_ns = fault ? 5000000000ULL : 100000000ULL;
      auto start = Clock::now();
      run(call, &persistent);
      run(call, &persistent);
      std::jthread aborter;
      if (fault)
        aborter = std::jthread([&] {
          std::this_thread::sleep_for(10ms);
          link->Abort(CollectiveError::kLocalAbort);
        });
      wait();
      auto elapsed = Clock::now() - start;
      printf("fault %u %.3f ms\n", fault,
             std::chrono::duration<double, std::milli>(elapsed).count());
      CHECK_OK(link->Health().error ==
               (fault ? CollectiveError::kLocalAbort : CollectiveError::kTimeout));
      CHECK_OK(!link->Health().connected && !link->Queue(stream, call));
      CHECK_OK(elapsed < 500ms && (fault || elapsed >= 99ms));
    }
    sync();
    link->Disconnect();
    sync();
    connect(static_cast<uint16_t>(3 + fault));
    phase->timeout_ns = 5000000000ULL;
    run(call, &persistent);
    wait();
    advance(call);
  }
  sync();
  phase->seq_base = MakeSeqBase(1, 0);
  run(call, &persistent);
  wait();
  CHECK_OK(link->Health().error == CollectiveError::kDesync);
  puts("stale session refused");
  link->Disconnect();
  puts("reconnect and replay passed");
  cleanup();
}
