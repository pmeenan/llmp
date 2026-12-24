// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include "kernels/common/recording_launch.h"
#include "kernels/common/sharded_program.h"
#include "providers/collective_schedule.h"
#include "providers/device_runtime.h"
#include "providers/roce.h"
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
    if constexpr (std::is_same_v<E, Failure>)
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
  CHECK_OK(argc == 2 || sharded);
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
  Bytes size{64 * mib};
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
