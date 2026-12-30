// exl3/cpu_exl3_test.cpp - cpu_experts() with EXL3 experts (types 200 + K2, exl3_format.hpp's GGUF
// form): random experts at Qwen4's widths, a few rows with shared experts, against a reference built from the F32 band
// kernels (exl3_cpu_band: another arithmetic, so a tolerance); and bit for bit across worker counts, with late experts
// and a meanwhile task.  Exit 0 = pass, 1 = fail.  No model, no GPU.
#include "../cpu_experts.hpp"

#include "exl3_cpu.hpp"
#include "exl3_format.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <array>
#include <vector>

namespace P = strata::poly;
namespace C = strata::kernels::cpu;
namespace X = strata::kernels::exl3;

namespace {

constexpr int kEmbd = 2048, kFf = 512;
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

// one matrix in the GGUF form: trellis (random states), suh ~ +-0.015, svh ~ +-1, zeros to whole blocks
void put_matrix(uint8_t* p, int k, int n, int K2, std::mt19937& r) {
    const size_t tr = X::trellis_bytes(k, n, K2);
    for (size_t i = 0; i < tr; ++i) p[i] = (uint8_t) r();
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    uint16_t* suh = (uint16_t*) (p + tr);
    uint16_t* svh = suh + k;
    for (int i = 0; i < k; ++i) suh[i] = strata::quant::fp32_to_fp16((r() & 1 ? -1.f : 1.f) * 0.015f * u(r));
    for (int i = 0; i < n; ++i) svh[i] = strata::quant::fp32_to_fp16((r() & 1 ? -1.f : 1.f) * u(r));
    std::memset(p + tr + 2 * (size_t) (k + n), 0, X::gguf_bytes(k, n, K2) - tr - 2 * (size_t) (k + n));
}

C::Exl3Part part_of(const uint8_t* p, int k, int n, int K2) {
    C::Exl3Part m;
    m.trellis = (const uint32_t*) p;
    m.suh = (const uint16_t*) (p + X::trellis_bytes(k, n, K2));
    m.svh = m.suh + k;
    m.k = k;
    m.n = n;
    m.K2 = K2;
    return m;
}

// y = x W through the F32 band kernels, which read exllamav3's row-major tile order: the matrix's band-major trellis
// (the GGUF form) put back first
std::vector<float> ref_mat(C::Exl3Part m, const float* x) {
    std::vector<uint32_t> rows(X::trellis_bytes(m.k, m.n, m.K2) / 4);
    const size_t W = 4u * (size_t) m.K2, ld = (size_t) (m.n / 16);
    for (int b = 0; b < m.n / 128; ++b)
        for (int ks = 0; ks < m.k / 16; ++ks)
            for (size_t i = 0; i < 8 * W; ++i)
                rows[((size_t) ks * ld + 8 * b) * W + i] = m.trellis[(size_t) b * X::band_words(m.k, m.K2) + (size_t) ks * 8 * W + i];
    m.trellis = rows.data();
    std::vector<float> xh((size_t) m.k), y((size_t) m.n);
    const float s = C::exl3_cpu_prepare(m, x, xh.data());
    for (int c0 = 0; c0 < m.n; c0 += 128) C::exl3_cpu_band(m, xh.data(), s, c0, y.data() + c0);
    return y;
}

void run(int K2, float limit) {
    char what[200];
    constexpr int E = 5, rows = 3, used = 4;
    const size_t gu = X::gguf_bytes(kEmbd, kFf, K2), dn = X::gguf_bytes(kFf, kEmbd, K2);
    std::vector<uint8_t> blob((size_t) E * (2 * gu + dn));
    std::mt19937 r(1234u + (uint32_t) K2);
    for (int e = 0; e < E; ++e) {
        uint8_t* b = blob.data() + (size_t) e * (2 * gu + dn);
        put_matrix(b, kEmbd, kFf, K2, r);
        put_matrix(b + gu, kEmbd, kFf, K2, r);
        put_matrix(b + 2 * gu, kFf, kEmbd, K2, r);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) rows * kEmbd);
    for (auto& v : x) v = nd(r);
    x[17] = 40.f;   // an outlier, as hidden states have
    // row t's experts: (t + 2 i) % E, so experts are shared across rows; by row, as the engine hands them
    std::vector<P::CpuExpert> ex;
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < used; ++i) {
            const int e = (t + 2 * i) % E;
            const uint8_t* b = blob.data() + (size_t) e * (2 * gu + dn);
            P::CpuExpert c{b, b + gu, b + 2 * gu, 0.4f / (1 + i) + 0.05f * t};
            c.row = t;
            ex.push_back(c);
        }
    const int n = (int) ex.size(), type = X::kGgufBase + K2;
    std::string err;
    check(P::cpu_expert_types_ok(type, type, kEmbd, kFf, err), "cpu_expert_types_ok takes EXL3 experts");

    // the reference: per use, the clamped swiglu of gate and up, down, the weighted sum in double
    std::vector<double> ref((size_t) rows * kEmbd, 0.0);
    for (const P::CpuExpert& c : ex) {
        const float* xr = x.data() + (size_t) c.row * kEmbd;
        const auto g = ref_mat(part_of(c.gate, kEmbd, kFf, K2), xr), u = ref_mat(part_of(c.up, kEmbd, kFf, K2), xr);
        std::vector<float> h((size_t) kFf);
        for (int j = 0; j < kFf; ++j) {
            const float gv = std::min(g[j], limit), uv = std::max(-limit, std::min(u[j], limit));
            h[j] = gv / (1.f + std::exp(-gv)) * uv;
        }
        const auto d = ref_mat(part_of(c.down, kFf, kEmbd, K2), h.data());
        for (int j = 0; j < kEmbd; ++j) ref[(size_t) c.row * kEmbd + j] += (double) c.weight * d[j];
    }

    std::vector<float> o1((size_t) rows * kEmbd), o6((size_t) rows * kEmbd);
    {
        P::Workers w(1);
        P::cpu_experts(w, ex.data(), n, rows, type, type, type, kEmbd, kFf, x.data(), limit, false, o1.data(),
                       nullptr, nullptr, nullptr, 0.f, 0.f);
    }
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        num += (o1[i] - ref[i]) * (o1[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / den);
    std::snprintf(what, sizeof what, "%.1f bits, limit %g: vs the F32 band reference rel RMS %.2e (< 1e-3)", K2 / 2.0,
                  limit, rel);
    check(rel < 1e-3, what);

    // 6 workers, the first use late (its wait called before its bytes are read) and a meanwhile task: the same bits
    std::atomic<int> waited{0}, meant{0};
    std::vector<uint8_t> late((size_t) n, 0);
    late[0] = 1;
    const std::function<void(int)> wait = [&](int) { waited.fetch_add(1); };
    const std::function<void()> meanwhile = [&] { meant.fetch_add(1); };
    {
        P::Workers w(6);
        P::cpu_experts(w, ex.data(), n, rows, type, type, type, kEmbd, kFf, x.data(), limit, false, o6.data(),
                       &meanwhile, late.data(), &wait, 0.f, 0.f);
    }
    std::snprintf(what, sizeof what, "%.1f bits: 6 workers, a late expert, a meanwhile task: bit for bit 1 worker",
                  K2 / 2.0);
    check(std::memcmp(o1.data(), o6.data(), o1.size() * 4) == 0, what);
    std::snprintf(what, sizeof what, "%.1f bits: the late expert waited for (%d), meanwhile ran once (%d)", K2 / 2.0,
                  waited.load(), meant.load());
    check(waited.load() >= 1 && meant.load() == 1, what);
}

// --bench [threads]: cpu_experts() time per call at Qwen4's widths, experts streamed from a pool larger than the LLC
// (each call reads new ones), EXL3 at 3.5 and 4 bits against IQ4_XS; rows 1 (a decode step: 8 experts) and 8 (a
// draft's verify: 8 rows of 8 experts, 4 used per row shared); the median of 7 rounds
// exl3_cpu_x1_acc_n alone, one thread, one use, gate-shaped matrices (2048 x 512) band by band: from a pool past the
// LLC, and one matrix again and again (L2/L3-hot)
void bench_kernel(int K2) {
    std::mt19937 r(5u);
    const size_t one = X::gguf_bytes(kEmbd, kFf, K2);
    const int pool = (int) ((256ull << 20) / one);
    std::vector<uint8_t> big(one * (size_t) pool);
    for (int e = 0; e < pool; ++e) put_matrix(big.data() + one * e, kEmbd, kFf, K2, r);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(kEmbd);
    for (auto& v : x) v = nd(r);
    std::vector<int16_t> q(kEmbd);
    std::vector<float> sc(kEmbd / 128), acc(kFf);
    const C::Exl3Part m0 = part_of(big.data(), kEmbd, kFf, K2);
    C::exl3_cpu_quantize(m0, x.data(), q.data(), sc.data());
    const int16_t* qp = q.data();
    const float* sp = sc.data();
    float* ap = acc.data();
    for (int hot = 0; hot < 2; ++hot) {
        std::vector<double> ts;
        for (int round = 0; round < 6; ++round) {
            const int reps = hot ? 200 : pool;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                C::Exl3Part m = part_of(big.data() + one * (hot ? 0 : i), kEmbd, kFf, K2);
                const uint32_t* tr = m.trellis;
                m.n = 128;
                for (int b = 0; b < kFf / 128; ++b) {   // band by band (band-major: exl3_format.hpp)
                    m.trellis = tr + (size_t) b * X::band_words(kEmbd, K2);
                    C::exl3_cpu_x1_acc_n(m, &qp, &sp, 1, 0, kEmbd / 16, 0, 128, &ap);
                }
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (round) ts.push_back((double) kEmbd * kFf * reps / s / 1e9);
        }
        std::sort(ts.begin(), ts.end());
        std::printf("x1_acc_n %.1f bits, 1 thread, 1 use, %s: %.1f Gw/s\n", K2 / 2.0, hot ? "hot" : "RAM", ts[ts.size() / 2]);
    }
}

// the same with T threads at once (Workers): bands as tasks (one band of one matrix each, as cpu_experts runs them)
// over a pool past the LLC
void bench_kernel_mt(int K2, int threads) {
    P::Workers w(threads);
    std::mt19937 r(6u);
    const size_t one = X::gguf_bytes(kEmbd, kFf, K2);
    const int pool = (int) ((384ull << 20) / one);
    std::vector<uint8_t> big(one * (size_t) pool);
    for (int e = 0; e < pool; ++e) put_matrix(big.data() + one * e, kEmbd, kFf, K2, r);
    std::vector<int16_t> q(kEmbd, 100);
    std::vector<float> sc(kEmbd / 128, 1e-3f), acc((size_t) 64 * kFf);
    const int16_t* qp = q.data();
    const float* sp = sc.data();
    for (int per : {16, 256}) {   // matrices a workers.run (a call's worth vs long runs)
        std::vector<double> ts;
        for (int round = 0; round < 6; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int e0 = 0; e0 + per <= pool; e0 += per)
                w.run(per * (kFf / 128), [&](int task) {
                    const int e = e0 + task / (kFf / 128), b = task % (kFf / 128);
                    C::Exl3Part m = part_of(big.data() + one * e, kEmbd, kFf, K2);
                    m.trellis += (size_t) b * X::band_words(kEmbd, K2);
                    m.n = 128;
                    float* ap = acc.data() + (size_t) (task % 64) * kFf;
                    C::exl3_cpu_x1_acc_n(m, &qp, &sp, 1, 0, kEmbd / 16, 0, 128, &ap);
                });
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (round) ts.push_back((double) kEmbd * kFf * (pool / per * per) / s / 1e9);
        }
        std::sort(ts.begin(), ts.end());
        std::printf("x1_acc_n %.1f bits, %d threads, bands as tasks, %d matrices a run: %.1f Gw/s (%.1f a thread)\n",
                    K2 / 2.0, threads, per, ts[ts.size() / 2], ts[ts.size() / 2] / threads);
    }
}

void bench(int threads) {
    for (int K2 : {7, 8}) bench_kernel(K2);
    for (int K2 : {7, 8}) bench_kernel_mt(K2, threads);
    namespace Q = strata::quant;
    P::Workers w(threads);
    std::mt19937 r(77u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) 128 * kEmbd), out((size_t) 128 * kEmbd);   // up to 128 rows (EXL3_CPU_BENCH_PROMPT)
    for (auto& v : x) v = nd(r);
    std::printf("bench: %d threads, X1 tier %d, pool 384 MiB\n", threads, C::exl3_cpu_x1_tier());
    std::printf("%-12s %6s %4s %10s %10s %8s\n", "experts", "MiB/e", "rows", "us/call", "us/expert", "GB/s");
    struct Case { const char* name; int gt, dt; };
    const Case cases[] = {{"EXL3 3.5b", X::kGgufBase + 7, X::kGgufBase + 7},
                          {"EXL3 4.0b", X::kGgufBase + 8, X::kGgufBase + 8},
                          {"IQ4_XS", (int) Q::Type::IQ4_XS, (int) Q::Type::IQ4_XS}};
    volatile float sink = 0;
    for (const Case& c : cases) {
        const bool x3 = c.gt >= X::kGgufBase;
        const size_t gu = x3 ? X::gguf_bytes(kEmbd, kFf, c.gt - X::kGgufBase) : Q::row_bytes(c.gt, kEmbd) * kFf;
        const size_t dn = x3 ? X::gguf_bytes(kFf, kEmbd, c.dt - X::kGgufBase) : Q::row_bytes(c.dt, kFf) * kEmbd;
        const size_t one = 2 * gu + dn;
        const int pool = (int) ((384ull << 20) / one);
        std::vector<uint8_t> blob(one * 4);
        for (int e = 0; e < 4; ++e) {
            uint8_t* b = blob.data() + one * e;
            if (x3) {
                put_matrix(b, kEmbd, kFf, c.gt - X::kGgufBase, r);
                put_matrix(b + gu, kEmbd, kFf, c.gt - X::kGgufBase, r);
                put_matrix(b + 2 * gu, kFf, kEmbd, c.dt - X::kGgufBase, r);
            } else {   // IQ4_XS: random bytes, each block's d a small half
                for (size_t i = 0; i < one; ++i) b[i] = (uint8_t) r();
                const size_t bb = Q::type_info(c.gt)->bytes;
                for (size_t i = 0; i < one / bb; ++i) {
                    const uint16_t h = strata::quant::fp32_to_fp16(0.002f * (1 + (r() % 7)));
                    std::memcpy(b + i * bb, &h, 2);
                }
            }
        }
        std::vector<uint8_t> big(one * (size_t) pool);
        for (int e = 0; e < pool; ++e) std::memcpy(big.data() + one * e, blob.data() + one * (e % 4), one);
        // (EXL3_CPU_BENCH_SMALL: rows 1 at 1, 2, 4, 8 experts, as decode's doorbell jobs are; EXL3_CPU_BENCH_GAP_US: a
        // spin of that long between calls, as the card's work between layers)
        static const bool small = std::getenv("EXL3_CPU_BENCH_SMALL") != nullptr;
        static const int gap_us = std::getenv("EXL3_CPU_BENCH_GAP_US") ? std::atoi(std::getenv("EXL3_CPU_BENCH_GAP_US")) : 0;
        std::vector<std::array<int, 3>> shapes = {{1, 8, 8}, {8, 4, 16}};   // rows, per row, distinct
        if (small) shapes = {{1, 1, 1}, {1, 2, 2}, {1, 4, 4}, {1, 8, 8}};
        // (EXL3_CPU_BENCH_PROMPT: a prompt batch's CPU share, 128 experts of 1, 2, 4 and 8 rows each)
        if (std::getenv("EXL3_CPU_BENCH_PROMPT")) shapes = {{16, 8, 128}, {32, 8, 128}, {64, 8, 128}, {128, 8, 128}};
        for (const auto& sh : shapes) {
            const int rows = sh[0], per = sh[1], distinct = sh[2];
            int at = 0;
            const auto call = [&] {
                std::vector<P::CpuExpert> ex;
                for (int t = 0; t < rows; ++t)
                    for (int i = 0; i < per; ++i) {
                        const int e = (at + (t * per + i) % distinct) % pool;
                        const uint8_t* b = big.data() + one * e;
                        P::CpuExpert ce{b, b + gu, b + 2 * gu, 0.125f};
                        ce.row = t;
                        ex.push_back(ce);
                    }
                at = (at + distinct) % pool;
                P::cpu_experts(w, ex.data(), (int) ex.size(), rows, c.gt, c.gt, c.dt, kEmbd, kFf, x.data(), 1e9f,
                               false, out.data());
                sink = sink + out[0];
            };
            const int calls = pool / distinct;
            std::vector<double> t;
            double t_in = 0;
            for (int round = 0; round < 8; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < calls; ++i) {
                    if (gap_us > 0) {
                        const auto g0 = std::chrono::steady_clock::now();
                        while (std::chrono::steady_clock::now() - g0 < std::chrono::microseconds(gap_us)) {
                        }
                    }
                    const auto c0 = std::chrono::steady_clock::now();
                    call();
                    if (gap_us > 0) t_in += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
                }
                if (round > 0)
                    t.push_back((gap_us > 0 ? t_in : std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) *
                                1e6 / calls);
                t_in = 0;
            }
            std::sort(t.begin(), t.end());
            const double us = t[t.size() / 2];
            std::printf("%-12s %6.2f %4d %10.1f %10.2f %8.1f\n", c.name, one / 1048576.0, rows, us, us / distinct,
                        distinct * one / (us * 1e3));
        }
    }
}

// exl3_cpu_quantize_xh: the AVX-512 tier against the scalar loop (tier 0), bit for bit - random blocks over a wide
// range of magnitudes, exact ties (max 32767: inv is 1), a NaN lane, an infinite block, a zero block, a -0 block, and
// a denormal max (inv overflows: 0 * inf lanes are NaN)
void test_quantize_xh() {
    if (C::exl3_cpu_tier() != 2) {
        std::printf("skip exl3_cpu_quantize_xh AVX-512 vs scalar (no AVX-512 here)\n");
        return;
    }
    std::mt19937 r(91u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-40, 40);
    const int nb = 4096 + 8, k = nb * 128;
    std::vector<float> xh((size_t) k);
    for (int b = 0; b < 4096; ++b) {
        const float sc = std::ldexp(1.0f, ex(r));
        for (int i = 0; i < 128; ++i) xh[(size_t) b * 128 + i] = nd(r) * sc;
    }
    float* c = xh.data() + (size_t) 4096 * 128;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (int i = 0; i < 128; ++i) c[i] = i == 0 ? 32767.0f : (float) (i - 64) + 0.5f;                  // ties, inv = 1
    for (int i = 0; i < 128; ++i) c[128 + i] = i == 5 ? 32767.0f : 32766.5f - (float) i;               // ties near the top
    for (int i = 0; i < 128; ++i) c[256 + i] = i == 9 ? nan : nd(r);                                   // a NaN lane
    for (int i = 0; i < 128; ++i) c[384 + i] = i == 3 ? -inf : nd(r);                                  // an infinite block
    for (int i = 0; i < 128; ++i) c[512 + i] = 0.0f;                                                   // zero
    for (int i = 0; i < 128; ++i) c[640 + i] = -0.0f;                                                  // -0
    for (int i = 0; i < 128; ++i) c[768 + i] = i % 3 ? 0.0f : std::numeric_limits<float>::denorm_min(); // inv = inf
    for (int i = 0; i < 128; ++i) c[896 + i] = (i & 1 ? -1.f : 1.f) * std::numeric_limits<float>::max() * (i % 7 + 1) / 8;
    std::vector<int16_t> q0((size_t) k), q2((size_t) k);
    std::vector<float> s0((size_t) nb), s2((size_t) nb);
    float x0 = 0, x2 = 0;
    const bool ran = C::exl3_cpu_quantize_xh_on(0, xh.data(), k, q0.data(), s0.data(), &x0) &&
                     C::exl3_cpu_quantize_xh_on(2, xh.data(), k, q2.data(), s2.data(), &x2);
    const bool same = ran && q0 == q2 && std::memcmp(s0.data(), s2.data(), s0.size() * sizeof(float)) == 0 &&
                      std::memcmp(&x0, &x2, sizeof(float)) == 0;
    int qdiff = 0;
    for (int i = 0; i < k; ++i) qdiff += q0[(size_t) i] != q2[(size_t) i];
    if (!same) std::printf("  q differ at %d of %d, xsum %a vs %a\n", qdiff, k, x0, x2);
    check(same, "exl3_cpu_quantize_xh AVX-512 matches the scalar loop bit for bit (random, ties, NaN, inf, zero, denormal)");
    // ties went to even: 0.5 -> 0, 1.5 -> 2, -0.5 -> -0 -> 0, 32766.5 -> 32766
    check(q2[(size_t) 4096 * 128 + 64] == 0 && q2[(size_t) 4096 * 128 + 65] == 2 && q2[(size_t) 4096 * 128 + 63] == 0 &&
              q2[(size_t) 4096 * 128 + 128] == 32766,
          "exl3_cpu_quantize_xh rounds ties to even");
}

// exl3_cpu_dequant: x w from its floats against the band kernels' x W, for a few x (an indexer's 2048 x 640 at 6 bits,
// and a smaller one at 2 bits)
void test_dequant(int k, int n, int K2) {
    std::mt19937 r(77u + (uint32_t) K2);
    std::vector<uint8_t> blob(X::gguf_bytes(k, n, K2));
    put_matrix(blob.data(), k, n, K2, r);
    const C::Exl3Part m = part_of(blob.data(), k, n, K2);
    std::vector<float> w((size_t) k * (size_t) n);
    C::exl3_cpu_dequant(m.trellis, m.suh, m.svh, k, n, K2, w.data(), 4);
    std::normal_distribution<float> nd(0.f, 1.f);
    double worst = 0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> x((size_t) k);
        for (auto& v : x) v = nd(r);
        const std::vector<float> want = ref_mat(m, x.data());
        float top = 0;
        for (float v : want) top = std::max(top, std::fabs(v));
        for (int o = 0; o < n; ++o) {
            double y = 0;
            for (int i = 0; i < k; ++i) y += (double) x[(size_t) i] * w[(size_t) o * k + i];
            worst = std::max(worst, std::fabs(y - want[(size_t) o]) / top);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "exl3_cpu_dequant %d x %d, K2 %d: x w vs the band kernels, worst %.1e of max |y|", k,
                  n, K2, worst);
    check(worst < 1e-5, what);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench(argc > 2 ? std::atoi(argv[2]) : 6);
        return 0;
    }
    std::printf("poly_cpu_exl3_test: X1 tier %d\n", C::exl3_cpu_x1_tier());
    const float inf = std::numeric_limits<float>::infinity();
    test_quantize_xh();
    for (int K2 : {3, 4, 6, 7, 8, 9, 13}) run(K2, inf);   // (9, 13: half rates past 4 bits)
    run(7, 7.0f);
    test_dequant(2048, 640, 12);
    test_dequant(1024, 512, 4);
    std::string err;
    check(!P::cpu_expert_types_ok(X::kGgufBase + 7, 23, kEmbd, kFf, err), "EXL3 gate with a GGUF down is refused");
    std::printf("poly_cpu_exl3_test: %s (%d failed)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
