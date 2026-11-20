// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// GDNP part 2's precision census (README "Precision"): the chunked GDN
// recurrence's algorithm on one dumped call (dump.patch's file), in F32 with
// each product operand rounded to BF16, a BF16 pair or TF32 or kept F32, and
// the NMSE of the attention and the final state against the FP64 token
// recurrence; also the dumped kernel output's and the F32 recurrence's.
// A host tool, not built by CMake:
//   g++ -std=c++20 -O3 -fopenmp -o gdn_emu gdn_emu.cc
//   gdn_emu DUMP [HEAD_STRIDE [KERNEL_OUT]]   (KERNEL_OUT: the bench's GDN_BENCH_OUT file)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

constexpr int kD = 128, kC = 64;

static float Bf(float x) {  // round to nearest even BF16
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float y;
  std::memcpy(&y, &u, 4);
  return y;
}
static float Tf(float x) {  // TF32 (10-bit mantissa), round to nearest
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0xfffu + ((u >> 13) & 1u);
  u &= 0xffffe000u;
  float y;
  std::memcpy(&y, &u, 4);
  return y;
}
// Rounding modes: 0 exact F32, 1 BF16, 2 hi/lo BF16 pair (hi + lo, each BF16), 3 TF32
static float R(float x, int m) {
  switch (m) {
    case 1: return Bf(x);
    case 2: { float h = Bf(x); return h + Bf(x - h); }
    case 3: return Tf(x);
    default: return x;
  }
}

struct Dump {
  int tokens, heads, qh;
  std::vector<float> q, k, v, g, b, s0, o, s1;
};
static Dump Load(const char* path) {
  Dump d{};
  FILE* f = std::fopen(path, "rb");
  if (!f) { std::perror(path); std::exit(1); }
  int hdr[4];
  if (std::fread(hdr, 4, 4, f) != 4) std::exit(1);
  d.tokens = hdr[0]; d.heads = hdr[1]; d.qh = hdr[2];
  const std::size_t T = d.tokens, H = d.heads, Q = d.qh;
  auto rd = [&](std::vector<float>& x, std::size_t n) { x.resize(n); if (std::fread(x.data(), 4, n, f) != n) std::exit(1); };
  rd(d.q, T * Q * kD); rd(d.k, T * Q * kD); rd(d.v, T * H * kD); rd(d.g, T * H); rd(d.b, T * H);
  rd(d.s0, H * kD * kD); rd(d.o, T * H * kD); rd(d.s1, H * kD * kD);
  std::fclose(f);
  return d;
}

struct Flags {  // rounding of each operand where it enters a product
  int qP = 1, kA = 1, kP = 1, kY = 1, qO = 1, kU = 1, v = 1;
  int SY = 1, SO = 1, Rr = 1, Tu = 1, Dp = 1, P = 1, U = 1;
  int Tf32 = 0;  // 1: T inverse in F32 (always)
};

// FP64 token recurrence for head h. o: [T][kD], S: [v][k]
template <typename F>
static void Recur(const Dump& d, int h, std::vector<F>& o, std::vector<F>& S) {
  const int T = d.tokens, H = d.heads, hq = h % d.qh;
  const F scale = F(1) / std::sqrt(F(kD));
  S.assign(kD * kD, 0);
  for (int i = 0; i < kD * kD; ++i) S[i] = d.s0[(std::size_t)h * kD * kD + i];
  o.assign((std::size_t)T * kD, 0);
  std::vector<F> kv(kD), qv(kD), pr(kD);
  for (int t = 0; t < T; ++t) {
    const float* kt = &d.k[((std::size_t)t * d.qh + hq) * kD];
    const float* qt = &d.q[((std::size_t)t * d.qh + hq) * kD];
    const float* vt = &d.v[((std::size_t)t * H + h) * kD];
    const F dec = std::exp(F(d.g[(std::size_t)t * H + h]));
    const F be = d.b[(std::size_t)t * H + h];
    for (int i = 0; i < kD * kD; ++i) S[i] *= dec;
    for (int vv = 0; vv < kD; ++vv) {
      F a = 0;
      for (int kk = 0; kk < kD; ++kk) a += S[vv * kD + kk] * F(kt[kk]);
      pr[vv] = be * (F(vt[vv]) - a);
    }
    for (int vv = 0; vv < kD; ++vv)
      for (int kk = 0; kk < kD; ++kk) S[vv * kD + kk] += F(kt[kk]) * pr[vv];
    for (int vv = 0; vv < kD; ++vv) {
      F a = 0;
      for (int kk = 0; kk < kD; ++kk) a += S[vv * kD + kk] * F(qt[kk]);
      o[(std::size_t)t * kD + vv] = a * scale;
    }
  }
}

// The kernel's chunked algorithm in F32 with configurable rounding.
static void Chunked(const Dump& d, int h, const Flags& fl, std::vector<float>& o, std::vector<float>& S) {
  const int T = d.tokens, H = d.heads, hq = h % d.qh;
  const float scale = 1.0f / std::sqrt(float(kD));
  S.assign(kD * kD, 0);  // S^T: [v][k]
  for (int i = 0; i < kD * kD; ++i) S[i] = d.s0[(std::size_t)h * kD * kD + i];
  o.assign((std::size_t)T * kD, 0);
  std::vector<float> K(kC * kD), Q(kC * kD), V(kC * kD), gc(kC), be(kC);
  std::vector<float> A(kC * kC), P(kC * kC), Tm(kC * kC), Oq(kC * kD), Rm(kC * kD), Dm(kC * kD);
  for (int t0 = 0; t0 < T; t0 += kC) {
    const int n = std::min(kC, T - t0);
    float acc = 0;
    for (int i = 0; i < kC; ++i) {
      const bool in = i < n;
      for (int c = 0; c < kD; ++c) {
        K[i * kD + c] = in ? d.k[((std::size_t)(t0 + i) * d.qh + hq) * kD + c] : 0.f;
        Q[i * kD + c] = in ? d.q[((std::size_t)(t0 + i) * d.qh + hq) * kD + c] : 0.f;
        V[i * kD + c] = in ? d.v[((std::size_t)(t0 + i) * H + h) * kD + c] : 0.f;
      }
      acc += in ? d.g[(std::size_t)(t0 + i) * H + h] : 0.f;
      gc[i] = acc;
      be[i] = in ? d.b[(std::size_t)(t0 + i) * H + h] : 0.f;
    }
    auto rr = [](const std::vector<float>& x, int m) { std::vector<float> y(x); for (float& e : y) e = R(e, m); return y; };
    const auto KA = rr(K, fl.kA), KP = rr(K, fl.kP), QP = rr(Q, fl.qP), KY = rr(K, fl.kY), QO = rr(Q, fl.qO), KU = rr(K, fl.kU);
    const auto SY = rr(S, fl.SY), SO = rr(S, fl.SO);
    // A, P
    for (int i = 0; i < kC; ++i)
      for (int j = 0; j < kC; ++j) {
        float a = 0, p = 0;
        if (i > j) for (int c = 0; c < kD; ++c) a += KA[i * kD + c] * KA[j * kD + c];
        if (i >= j) for (int c = 0; c < kD; ++c) p += QP[i * kD + c] * KP[j * kD + c];
        A[i * kC + j] = i > j ? a * be[i] * std::exp(gc[i] - gc[j]) : 0.f;
        P[i * kC + j] = i >= j ? R(p * scale * std::exp(gc[i] - gc[j]), fl.P) : 0.f;
      }
    // T = (I + A)^-1 forward substitution, F32
    for (int c = 0; c < kC; ++c)
      for (int r = 0; r < kC; ++r) {
        if (r < c) { Tm[r * kC + c] = 0; continue; }
        if (r == c) { Tm[r * kC + c] = 1; continue; }
        float s = 0;
        for (int j = c; j < r; ++j) s += A[r * kC + j] * Tm[j * kC + c];
        Tm[r * kC + c] = -s;
      }
    for (int t = 0; t < kC; ++t)
      for (int j = 0; j < kC; ++j) Tm[t * kC + j] = R(Tm[t * kC + j] * be[j], fl.Tu);
    // Y = S^T K^T [v][tok], Oq = S^T Q^T
    for (int vv = 0; vv < kD; ++vv)
      for (int t = 0; t < kC; ++t) {
        float y = 0, oq = 0;
        for (int c = 0; c < kD; ++c) {
          y += SY[vv * kD + c] * KY[t * kD + c];
          oq += SO[vv * kD + c] * QO[t * kD + c];
        }
        Oq[t * kD + vv] = oq * std::exp(gc[t]) * scale;
        Rm[t * kD + vv] = R(R(V[t * kD + vv], fl.v) - std::exp(gc[t]) * y, fl.Rr);
      }
    // D[t][v] = sum_j Tu[t][j] R[j][v]
    for (int t = 0; t < kC; ++t) {
      float* dr = &Dm[t * kD];
      for (int vv = 0; vv < kD; ++vv) dr[vv] = 0;
      for (int j = 0; j <= t; ++j) {
        const float w = Tm[t * kC + j];
        const float* r = &Rm[j * kD];
        for (int vv = 0; vv < kD; ++vv) dr[vv] += w * r[vv];
      }
    }
    const auto DP = rr(Dm, fl.Dp);
    // O = Oq + P D
    for (int t = 0; t < n; ++t) {
      float* orow = &o[(std::size_t)(t0 + t) * kD];
      for (int vv = 0; vv < kD; ++vv) orow[vv] = Oq[t * kD + vv];
      for (int j = 0; j <= t; ++j) {
        const float w = P[t * kC + j];
        for (int vv = 0; vv < kD; ++vv) orow[vv] += w * DP[j * kD + vv];
      }
    }
    const float gl = gc[kC - 1];
    const float dl = std::exp(gl);
    std::vector<float> DU(kC * kD);
    for (int t = 0; t < kC; ++t) {
      const float e = std::exp(gl - gc[t]);
      for (int vv = 0; vv < kD; ++vv) DU[t * kD + vv] = R(Dm[t * kD + vv] * e, fl.U);
    }
    for (int vv = 0; vv < kD; ++vv) {
      float* srow = &S[vv * kD];
      for (int c = 0; c < kD; ++c) srow[c] *= dl;
      for (int t = 0; t < kC; ++t) {
        const float w = DU[t * kD + vv];
        const float* kr = &KU[t * kD];
        for (int c = 0; c < kD; ++c) srow[c] += w * kr[c];
      }
    }
  }
}

struct Err { double on = 0, od = 0, sn = 0, sd = 0; };
static void Acc(Err& e, const std::vector<double>& o64, const std::vector<double>& s64, const std::vector<float>& o,
                const std::vector<float>& s) {
  for (std::size_t i = 0; i < o64.size(); ++i) { double x = o[i] - o64[i]; e.on += x * x; e.od += o64[i] * o64[i]; }
  for (std::size_t i = 0; i < s64.size(); ++i) { double x = s[i] - s64[i]; e.sn += x * x; e.sd += s64[i] * s64[i]; }
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Dump d = Load(argv[1]);
  const bool quick = argc > 3;
  if (argc > 3) {  // a kernel run's output (o then s1) in place of the dumped one
    FILE* f = std::fopen(argv[3], "rb");
    if (!f || std::fread(d.o.data(), 4, d.o.size(), f) != d.o.size() || std::fread(d.s1.data(), 4, d.s1.size(), f) != d.s1.size()) return 3;
    std::fclose(f);
  }
  const int stride = argc > 2 ? std::atoi(argv[2]) : 1;
  std::vector<int> hs;
  for (int h = 0; h < d.heads; h += stride) hs.push_back(h);
  // stats of g, beta
  double gm = 0, gmax = -1e9, bm = 0;
  for (float x : d.g) { gm += x; gmax = std::max<double>(gmax, x); }
  for (float x : d.b) bm += x;
  std::printf("tokens %d heads %d qh %d  mean g %.4f max g %.4g mean beta %.3f\n", d.tokens, d.heads, d.qh,
              gm / d.g.size(), gmax, bm / d.b.size());
  struct V { std::string name; Flags f; };
  std::vector<V> vs;
  Flags all{};      // the current kernel
  Flags none{};
  for (int* p : {&none.qP, &none.kA, &none.kP, &none.kY, &none.qO, &none.kU, &none.v, &none.SY, &none.SO, &none.Rr,
                 &none.Tu, &none.Dp, &none.P, &none.U}) *p = 0;
  vs.push_back({"all-bf16 (kernel)", all});
  vs.push_back({"all-f32", none});
  struct Op { const char* n; int Flags::*m; };
  const Op ops[] = {{"qP", &Flags::qP}, {"kA", &Flags::kA}, {"kP", &Flags::kP}, {"kY", &Flags::kY},
                    {"qO", &Flags::qO}, {"kU", &Flags::kU}, {"v", &Flags::v},   {"SY", &Flags::SY},
                    {"SO", &Flags::SO}, {"R", &Flags::Rr},  {"Tu", &Flags::Tu}, {"Dp", &Flags::Dp},
                    {"P", &Flags::P},   {"U", &Flags::U}};
  for (const Op& op : ops) { Flags f = none; f.*(op.m) = 1; vs.push_back({std::string("only ") + op.n, f}); }
  for (const Op& op : ops) { Flags f = all; f.*(op.m) = 0; vs.push_back({std::string("all but ") + op.n, f}); }
  // candidate fixes: inputs as BF16 (like vLLM), split S (hi/lo) in both state products
  { Flags f = all; f.SY = 2; f.SO = 2; vs.push_back({"S hi/lo", f}); }
  { Flags f = all; f.SY = 2; f.SO = 2; f.kY = 2; f.qO = 2; vs.push_back({"S,kY,qO hi/lo", f}); }
  { Flags f = all; f.SY = 2; f.kY = 2; vs.push_back({"SY,kY hi/lo", f}); }
  { Flags f = all; for (int* p : {&f.qP, &f.kA, &f.kP, &f.kY, &f.qO, &f.kU, &f.v, &f.SY, &f.SO, &f.Rr, &f.Tu, &f.Dp, &f.P, &f.U}) *p = 3; vs.push_back({"all tf32", f}); }
  { Flags f = all; for (int* p : {&f.qP, &f.kA, &f.kP, &f.kY, &f.qO, &f.kU, &f.v, &f.SY, &f.SO, &f.Rr, &f.Tu, &f.Dp, &f.P, &f.U}) *p = 2; vs.push_back({"all hi/lo", f}); }
  {  // candidate kernels
    Flags c1 = all; c1.v = 0; c1.Rr = 2; c1.Dp = 2; c1.U = 2; c1.SY = 2; c1.SO = 2;
    vs.push_back({"C1 regs split, v f32", c1});
    Flags c2 = c1; c2.Tu = 2; c2.P = 2;
    vs.push_back({"C2 C1+Tu,P split", c2});
    Flags c3 = c2; c3.qO = 2; c3.qP = 2;
    vs.push_back({"C3 C2+q split", c3});
    Flags c4 = c2; c4.kU = 2; c4.kY = 2; c4.kA = 2; c4.kP = 2;
    vs.push_back({"C4 C2+k split", c4});
    Flags c5 = c2; c5.qO = 2; c5.qP = 2; c5.kU = 2; c5.kY = 2; c5.kA = 2; c5.kP = 2;
    vs.push_back({"C5 all split, v f32", c5});
    Flags c6 = c2; c6.qO = 2; c6.kU = 2;
    vs.push_back({"C6 C2+qO,kU split", c6});
    Flags c7 = all; c7.v = 0; for (int* p : {&c7.qP, &c7.kA, &c7.kP, &c7.kY, &c7.qO, &c7.kU, &c7.SY, &c7.SO, &c7.Rr, &c7.Tu, &c7.Dp, &c7.P, &c7.U}) *p = 3;
    vs.push_back({"C7 tf32, v f32", c7});
    Flags c8 = c7; c8.Tu = 2; c8.P = 2; c8.Rr = 2; c8.Dp = 2; c8.U = 2;
    vs.push_back({"C8 tf32 qk/S, rest split", c8});
  }
  if (quick) vs.resize(2);
  const std::size_t nv = vs.size();
  std::vector<Err> err(nv + 2);  // + lanes f32, + kernel-vs-emu
#pragma omp parallel for schedule(dynamic)
  for (std::size_t hi = 0; hi < hs.size(); ++hi) {
    const int h = hs[hi];
    std::vector<double> o64, s64;
    Recur<double>(d, h, o64, s64);
    std::vector<Err> loc(nv + 2);
    std::vector<float> o, s;
    for (std::size_t i = 0; i < nv; ++i) { Chunked(d, h, vs[i].f, o, s); Acc(loc[i], o64, s64, o, s); }
    Recur<float>(d, h, o, s);
    Acc(loc[nv], o64, s64, o, s);
    // the real kernel's output for this head
    std::vector<float> ko((std::size_t)d.tokens * kD), ks(kD * kD);
    for (int t = 0; t < d.tokens; ++t)
      for (int c = 0; c < kD; ++c) ko[(std::size_t)t * kD + c] = d.o[((std::size_t)t * d.heads + h) * kD + c];
    for (int i = 0; i < kD * kD; ++i) ks[i] = d.s1[(std::size_t)h * kD * kD + i];
    Acc(loc[nv + 1], o64, s64, ko, ks);
#pragma omp critical
    for (std::size_t i = 0; i < nv + 2; ++i) {
      err[i].on += loc[i].on; err[i].od += loc[i].od; err[i].sn += loc[i].sn; err[i].sd += loc[i].sd;
    }
  }
  auto pr = [&](const std::string& n, const Err& e) {
    std::printf("%-22s out NMSE %.3e  state NMSE %.3e\n", n.c_str(), e.on / e.od, e.sn / e.sd);
  };
  pr("kernel (dumped)", err[nv + 1]);
  pr("lanes f32 recurrence", err[nv]);
  for (std::size_t i = 0; i < nv; ++i) pr(vs[i].name, err[i]);
}
