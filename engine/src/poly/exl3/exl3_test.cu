// exl3_test: the EXL3 kernels (strata_exl3) at Qwen4-35B-A3B expert shapes (2048 x 512 gate / up, 512 x 2048 down),
// rates 1.5, 2, 2.5, 3, 3.5 and 4 bits (K2 = 3..8 half bits), mul1 codebook, synthetic random trellises.
//   CPU: every tier this CPU runs gives the same bits (band and rows kernels, several activations at once vs one);
//        outputs vs an fp64 reference of the format.
//   GPU: the decoded W' bit for bit the host's decode; mv vs the reference, its several-activation jobs bit for bit
//        their single ones, vs the CPU; routed experts (moe_gate_up + moe_down) vs the reference and a verify window
//        (win_experts) bit for bit the single-token launches.  Skipped without a device (the CPU part still runs).
// The reference decodes as exllamav3's GPU kernels do: w = fp16(fp16(1024 + bytesum) * k_inv + fp16(0xc931)).
#include "exl3_cpu.hpp"
#include "exl3.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <tuple>
#include <array>
#include <vector>

namespace C = strata::kernels::cpu;
namespace G = strata::kernels::exl3;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

namespace {

constexpr int kEmbd = 2048, kFf = 512;
constexpr int kRates[] = {3, 4, 5, 6, 7, 8};   // half bits: 1.5 .. 4 bits
constexpr int kHiHalf[] = {9, 11, 13, 15};      // the half rates past 4 bits: 4.5 .. 7.5
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

uint64_t xs(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}

struct HMat {
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
    int k = 0, n = 0, K2 = 0;
    C::Exl3Part part() const {
        C::Exl3Part p;
        p.trellis = tr.data();
        p.suh = suh.data();
        p.svh = svh.data();
        p.k = k;
        p.n = n;
        p.K2 = K2;
        return p;
    }
};

HMat make(int k, int n, int K2, uint64_t seed) {
    HMat m;
    m.k = k;
    m.n = n;
    m.K2 = K2;
    m.tr.resize(G::trellis_bytes(k, n, K2) / 4);
    uint64_t s = seed | 1;
    for (auto& v : m.tr) v = (uint32_t) xs(s);
    std::mt19937 r((uint32_t) seed);
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    m.suh.resize(k);
    m.svh.resize(n);
    for (int i = 0; i < k; ++i) m.suh[i] = f16_from_f32((r() & 1 ? -1.f : 1.f) * 0.015f * u(r));
    for (int i = 0; i < n; ++i) m.svh[i] = f16_from_f32((r() & 1 ? -1.f : 1.f) * u(r));
    return m;
}

// ---- the format (exllamav3 1.7): tile (kt, nt) at word ((kt * n/16 + nt) * 4 K2), K2 the rate in half bits; state p
// = the 16 bits ending at bit floor((p + 1) K2 / 2) of the tile's 128 K2-bit ring (MSB first in little-endian u32
// words), at row/col tc_pos(p) of the 16 x 16 tile.  Bit by bit, independent of the kernels' word arithmetic.
int tc_pos(int p) {
    const int row = (p / 8 % 4) * 2 + (p & 1) + 8 * (p / 2 & 1);
    const int col = p / 32 + 8 * (p / 4 & 1);
    return row * 16 + col;
}
uint16_t state(const uint32_t* w, int K2, int p) {
    const int ring = 128 * K2, end = (p + 1) * K2 / 2;
    uint32_t v = 0;
    for (int b = end - 16; b < end; ++b) {
        const int bb = ((b % ring) + ring) % ring;
        v = (v << 1) | ((w[bb / 32] >> (31 - bb % 32)) & 1u);
    }
    return (uint16_t) v;
}
// W' [k][n] as F16 bits, decoded as the GPU decodes
std::vector<uint16_t> decode(const HMat& m) {
    std::vector<uint16_t> w((size_t) m.k * m.n);
    const int tn = m.n / 16;
    const float kinv = f32_from_f16(0x1eee), kb = f32_from_f16(0xc931);
    for (int kt = 0; kt < m.k / 16; ++kt)
        for (int nt = 0; nt < tn; ++nt) {
            const uint32_t* t = m.tr.data() + ((size_t) kt * tn + nt) * 4 * m.K2;
            for (int p = 0; p < 256; ++p) {
                const uint32_t x = (uint32_t) state(t, m.K2, p) * 0x83DCD12Du;
                const int bs = (int) ((x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24));
                const float h = f32_from_f16(f16_from_f32((float) (1024 + bs)));
                const int rc = tc_pos(p);
                w[(size_t) (kt * 16 + rc / 16) * m.n + nt * 16 + rc % 16] = f16_from_f32(std::fma(h, kinv, kb));
            }
        }
    return w;
}
void had(double* v) {
    for (int w = 1; w < 128; w *= 2)
        for (int b = 0; b < 128; b += 2 * w)
            for (int i = 0; i < w; ++i) {
                const double a = v[b + i], c = v[b + w + i];
                v[b + i] = a + c;
                v[b + w + i] = a - c;
            }
}
// y = H(H(x * suh) / sqrt 128 W') / sqrt 128 * svh in fp64
std::vector<double> ref(const HMat& m, const std::vector<uint16_t>& w, const std::vector<double>& x) {
    const double hs = 1.0 / std::sqrt(128.0);
    std::vector<double> t(m.k), y(m.n, 0.0);
    for (int b = 0; b < m.k; b += 128) {
        for (int i = 0; i < 128; ++i) t[b + i] = x[b + i] * f32_from_f16(m.suh[b + i]);
        had(&t[b]);
        for (int i = 0; i < 128; ++i) t[b + i] *= hs;
    }
    for (int r = 0; r < m.k; ++r)
        for (int c = 0; c < m.n; ++c) y[c] += t[r] * f32_from_f16(w[(size_t) r * m.n + c]);
    for (int b = 0; b < m.n; b += 128) {
        had(&y[b]);
        for (int i = 0; i < 128; ++i) y[b + i] *= hs * f32_from_f16(m.svh[b + i]);
    }
    return y;
}
template <class A, class B> double rel(const A& a, const B& b, size_t n) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < n; ++i) {
        const double e = (double) a[i] - (double) b[i];
        se += e * e;
        sr += (double) b[i] * (double) b[i];
    }
    return std::sqrt(se / std::max(sr, 1e-300));
}
std::vector<float> act(int n, uint64_t seed) {   // activations with a few outliers, as hidden states have
    std::mt19937 r((uint32_t) seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = g(r);
    for (int i = 0; i < n / 256; ++i) x[r() % n] *= 20.f;
    return x;
}

// ---- CPU: y over every band (one tier), n activations
std::vector<std::vector<float>> cpu_band(const HMat& m, int tier, const std::vector<std::vector<float>>& x) {
    const int n = (int) x.size();
    std::vector<std::vector<float>> xh(n, std::vector<float>(m.k)), acc(n, std::vector<float>(128)),
        y(n, std::vector<float>(m.n));
    std::vector<float> sum(n);
    std::vector<const float*> xp(n);
    std::vector<float*> ap(n);
    const C::Exl3Part p = m.part();
    for (int i = 0; i < n; ++i) {
        sum[i] = C::exl3_cpu_prepare(p, x[i].data(), xh[i].data());
        xp[i] = xh[i].data();
        ap[i] = acc[i].data();
    }
    for (int c0 = 0; c0 < m.n; c0 += 128) {
        C::exl3_cpu_band_acc_on(tier, p, xp.data(), n, c0, 0, m.k / 16, ap.data());
        for (int i = 0; i < n; ++i) C::exl3_cpu_band_out(p, ap[i], sum[i], c0, y[i].data() + c0);
    }
    return y;
}

void cpu_part(int K2) {
    for (const auto& kn : {std::pair<int, int>{kEmbd, kFf}, std::pair<int, int>{kFf, kEmbd}}) {
        const HMat m = make(kn.first, kn.second, K2, 1000u * K2 + kn.first);
        const auto w = decode(m);
        std::vector<std::vector<float>> x;
        for (int i = 0; i < 3; ++i) x.push_back(act(m.k, 77 + i));
        char what[160];
        const int top = C::exl3_cpu_tier();
        const auto y = cpu_band(m, top, x);
        double worst = 0;
        for (int i = 0; i < 3; ++i) {
            const auto yr = ref(m, w, std::vector<double>(x[i].begin(), x[i].end()));
            worst = std::max(worst, rel(y[i], yr, m.n));
        }
        std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d tier %d vs fp64 reference: rel RMS %.2e (< 1e-3)", K2 / 2.0, m.k, m.n,
                      top, worst);
        check(worst < 1e-3, what);
        for (int t = 0; t < top; ++t) {
            const auto yt = cpu_band(m, t, x);
            bool same = true;
            for (int i = 0; i < 3; ++i) same &= std::memcmp(yt[i].data(), y[i].data(), m.n * sizeof(float)) == 0;
            std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d tier %d bit for bit tier %d", K2 / 2.0, m.k, m.n, t, top);
            check(same, what);
        }
        {   // three activations at once vs each alone
            bool same = true;
            for (int i = 0; i < 3; ++i) {
                const auto y1 = cpu_band(m, top, {x[i]});
                same &= std::memcmp(y1[0].data(), y[i].data(), m.n * sizeof(float)) == 0;
            }
            std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d band: 3 activations bit for bit each alone", K2 / 2.0, m.k, m.n);
            check(same, what);
        }
        {   // the rows kernel (split by input slices) gives the band kernel's sums
            const C::Exl3Part p = m.part();
            std::vector<float> xh(m.k), acc_b(128), acc_r(m.n), y_r(m.n);
            const float sum = C::exl3_cpu_prepare(p, x[0].data(), xh.data());
            const float* xp = xh.data();
            float* ar = acc_r.data();
            C::exl3_cpu_rows_acc_n(p, &xp, 1, 0, m.k / 16, &ar);
            bool same = true;
            for (int c0 = 0; c0 < m.n; c0 += 128) {
                C::exl3_cpu_band_acc(p, xh.data(), c0, 0, m.k / 16, acc_b.data());
                same &= std::memcmp(acc_b.data(), acc_r.data() + c0, 128 * sizeof(float)) == 0;
            }
            std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d rows kernel bit for bit the band kernel", K2 / 2.0, m.k, m.n);
            check(same, what);
        }
        {   // X1 (int16 activations): vs the reference and the F32 kernel, every tier bit for bit, n at once, columns
            const C::Exl3Part p = m.part();
            const int nb = m.k / 128, ks1 = m.k / 16;
            std::vector<std::vector<int16_t>> q(3, std::vector<int16_t>(m.k));
            std::vector<std::vector<float>> sc(3, std::vector<float>(nb)), acc(3, std::vector<float>(m.n));
            std::vector<float> xs(3);
            std::vector<const int16_t*> qp(3);
            std::vector<const float*> sp(3);
            std::vector<float*> ap(3);
            for (int i = 0; i < 3; ++i) {
                xs[i] = C::exl3_cpu_quantize(p, x[i].data(), q[i].data(), sc[i].data());
                qp[i] = q[i].data();
                sp[i] = sc[i].data();
                ap[i] = acc[i].data();
            }
            const int xt = C::exl3_cpu_x1_tier();
            C::exl3_cpu_x1_acc_n(p, qp.data(), sp.data(), 3, 0, ks1, 0, m.n, ap.data());
            double wr = 0, wf = 0;
            for (int i = 0; i < 3; ++i) {
                std::vector<float> yq(m.n);
                for (int c0 = 0; c0 < m.n; c0 += 128) C::exl3_cpu_band_out(p, acc[i].data() + c0, xs[i], c0, yq.data() + c0);
                wr = std::max(wr, rel(yq, ref(m, w, std::vector<double>(x[i].begin(), x[i].end())), m.n));
                wf = std::max(wf, rel(yq, y[i], m.n));
            }
            std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d X1 tier %d vs fp64 reference: rel RMS %.2e (< 1e-3)", K2 / 2.0,
                          m.k, m.n, xt, wr);
            check(wr < 1e-3, what);
            std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d X1 vs the F32 kernel: rel RMS %.2e (< 2e-4)", K2 / 2.0, m.k, m.n, wf);
            check(wf < 2e-4, what);
            for (int t = 0; t < 4; ++t) {
                if (t == xt) continue;
                std::vector<std::vector<float>> a2(3, std::vector<float>(m.n));
                std::vector<float*> a2p{a2[0].data(), a2[1].data(), a2[2].data()};
                if (!C::exl3_cpu_x1_acc_on(t, p, qp.data(), sp.data(), 3, 0, ks1, 0, m.n, a2p.data())) continue;
                std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d X1 tier %d bit for bit tier %d", K2 / 2.0, m.k, m.n, t, xt);
                check(a2 == acc, what);
            }
            bool same = true;
            for (int i = 0; i < 3; ++i) {   // alone, and in two column halves
                std::vector<float> a1(m.n);
                float* a1p = a1.data();
                C::exl3_cpu_x1_acc_n(p, &qp[i], &sp[i], 1, 0, ks1, 0, m.n / 2, &a1p);
                C::exl3_cpu_x1_acc_n(p, &qp[i], &sp[i], 1, 0, ks1, m.n / 2, m.n, &a1p);
                same &= a1 == acc[i];
            }
            std::snprintf(what, sizeof what, "cpu %.1f bits %dx%d X1: 3 at once bit for bit each alone, by column halves", K2 / 2.0,
                          m.k, m.n);
            check(same, what);
        }
    }
}

// ---- GPU
template <class T> T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}
struct DMat {
    G::Mat m;
    explicit DMat(const HMat& h) {
        m.trellis = dev(h.tr);
        m.suh = dev(h.suh);
        m.svh = dev(h.svh);
        m.k = h.k;
        m.n = h.n;
        m.K2 = h.K2;
        m.cb = 2;
    }
    ~DMat() {
        cudaFree((void*) m.trellis);
        cudaFree((void*) m.suh);
        cudaFree((void*) m.svh);
    }
};

void gpu_mv(int K2, cudaStream_t s) {
    char what[160];
    for (const auto& kn : {std::pair<int, int>{kEmbd, kFf}, std::pair<int, int>{kFf, kEmbd}}) {
        const HMat h = make(kn.first, kn.second, K2, 1000u * K2 + kn.first);
        const auto w = decode(h);
        DMat d(h);
        {
            uint16_t* wd = nullptr;
            cudaMalloc(&wd, w.size() * 2);
            G::reconstruct_inner(d.m, wd, s);
            cudaStreamSynchronize(s);
            const auto wg = host(wd, w.size());
            cudaFree(wd);
            std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d decoded W' bit for bit the host decode", K2 / 2.0, h.k, h.n);
            check(wg == w, what);
        }
        constexpr int kCols = 4;
        std::vector<float> xs_all;
        for (int i = 0; i < kCols; ++i) {
            const auto x = act(h.k, 177 + i);
            xs_all.insert(xs_all.end(), x.begin(), x.end());
        }
        float* xd = dev(xs_all);
        float *y1 = nullptr, *y4 = nullptr;
        cudaMalloc(&y1, (size_t) kCols * h.n * 4);
        cudaMalloc(&y4, (size_t) kCols * h.n * 4);
        bool ok = true;
        for (int i = 0; i < kCols; ++i) {
            G::MvJob j;
            j.m = &d.m;
            j.xf = xd + (size_t) i * h.k;
            j.y = y1 + (size_t) i * h.n;
            ok &= G::mv(&j, 1, s);
        }
        G::MvJob j;
        j.m = &d.m;
        j.xf = xd;
        j.y = y4;
        j.ncol = kCols;
        j.xf_cs = h.k;
        j.y_cs = h.n;
        ok &= G::mv(&j, 1, s);
        cudaStreamSynchronize(s);
        std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d mv launches", K2 / 2.0, h.k, h.n);
        check(ok && cudaGetLastError() == cudaSuccess, what);
        const auto g1 = host(y1, (size_t) kCols * h.n), g4 = host(y4, (size_t) kCols * h.n);
        double worst = 0, worst_cpu = 0;
        std::vector<std::vector<float>> xv;
        for (int i = 0; i < kCols; ++i) xv.emplace_back(xs_all.begin() + (size_t) i * h.k, xs_all.begin() + (size_t) (i + 1) * h.k);
        const auto yc = cpu_band(h, C::exl3_cpu_tier(), xv);
        for (int i = 0; i < kCols; ++i) {
            const auto yr = ref(h, w, std::vector<double>(xv[i].begin(), xv[i].end()));
            worst = std::max(worst, rel(g1.data() + (size_t) i * h.n, yr, h.n));
            worst_cpu = std::max(worst_cpu, rel(g1.data() + (size_t) i * h.n, yc[i], h.n));
        }
        std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d mv vs fp64 reference: rel RMS %.2e (< 1e-3)", K2 / 2.0, h.k, h.n, worst);
        check(worst < 1e-3, what);
        std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d mv vs CPU: rel RMS %.2e (< 1e-3)", K2 / 2.0, h.k, h.n, worst_cpu);
        check(worst_cpu < 1e-3, what);
        std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d mv: %d activations in one job bit for bit one each", K2 / 2.0, h.k, h.n,
                      kCols);
        check(std::memcmp(g1.data(), g4.data(), g1.size() * 4) == 0, what);
        {   // the GGUF form's band-major tiles (Mat::bands): mv, a view of it and gemm_rows bit for bit the row-major
            std::vector<uint32_t> bw(h.tr.size());
            G::to_bands(h.tr.data(), h.k, h.n, K2, bw.data());
            uint32_t* bd = dev(bw);
            G::Mat mb = d.m;
            mb.trellis = bd;
            mb.bands = true;
            float *yb = nullptr, *yv = nullptr, *yr = nullptr, *ybr = nullptr;
            cudaMalloc(&yb, (size_t) kCols * h.n * 4);
            cudaMalloc(&yv, (size_t) 2 * h.n * 4);
            cudaMalloc(&yr, (size_t) 64 * h.n * 4);
            cudaMalloc(&ybr, (size_t) 64 * h.n * 4);
            G::MvJob jb = j;
            jb.m = &mb;
            jb.y = yb;
            bool okb = G::mv(&jb, 1, s);
            const int c0 = 128, nc = h.n - 256;
            const G::Mat va = G::view(d.m, c0, nc), vb = G::view(mb, c0, nc);
            G::MvJob ja, jv;
            ja.m = &va, ja.xf = xd, ja.y = yv;
            jv.m = &vb, jv.xf = xd, jv.y = yv + h.n;
            okb &= G::mv(&ja, 1, s) && G::mv(&jv, 1, s);
            // the bands' first rows (the engine's output view: the common tokens' rows): the whole product's first nc
            const G::Mat vp = G::view(mb, 0, nc);
            float* yp = nullptr;
            cudaMalloc(&yp, (size_t) h.n * 4);
            G::MvJob jp;
            jp.m = &vp, jp.xf = xd, jp.y = yp;
            okb &= G::mv(&jp, 1, s);
            std::vector<uint16_t> x16((size_t) 64 * h.k);
            for (size_t i = 0; i < x16.size(); ++i) x16[i] = f16_from_f32(xs_all[i % xs_all.size()]);
            uint16_t* x16d = dev(x16);
            G::gemm_rows(d.m, x16d, h.k, 64, yr, h.n, 0.f, s);
            G::gemm_rows(mb, x16d, h.k, 64, ybr, h.n, 0.f, s);
            cudaStreamSynchronize(s);
            okb &= cudaGetLastError() == cudaSuccess && G::launch_errors() == 0;
            const auto hb = host(yb, (size_t) kCols * h.n), hv = host(yv, (size_t) 2 * h.n);
            {
                float* yf = nullptr;
                cudaMalloc(&yf, (size_t) h.n * 4);
                G::MvJob jf = jp;
                jf.m = &mb, jf.y = yf;
                const bool okf = G::mv(&jf, 1, s);
                cudaStreamSynchronize(s);
                const auto hp = host(yp, (size_t) nc), hf = host(yf, (size_t) h.n);
                std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d band-major: a view of its first %d rows bit for bit the whole's",
                              K2 / 2.0, h.k, h.n, nc);
                check(okf && G::launch_errors() == 0 && std::memcmp(hp.data(), hf.data(), (size_t) nc * 4) == 0, what);
                cudaFree(yf);
                cudaFree(yp);
            }
            const auto hr = host(yr, (size_t) 64 * h.n), hbr = host(ybr, (size_t) 64 * h.n);
            std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d band-major: mv, a view's mv, gemm_rows bit for bit the row-major",
                          K2 / 2.0, h.k, h.n);
            check(okb && std::memcmp(hb.data(), g4.data(), hb.size() * 4) == 0 &&
                      std::memcmp(hv.data(), hv.data() + h.n, (size_t) nc * 4) == 0 &&
                      std::memcmp(hr.data(), hbr.data(), hr.size() * 4) == 0,
                  what);
            {   // reconstruct_inner_rows on the bands: the row-major's W' bit for bit
                uint16_t *wa = nullptr, *wb = nullptr;
                cudaMalloc(&wa, (size_t) h.k * h.n * 2);
                cudaMalloc(&wb, (size_t) h.k * h.n * 2);
                G::reconstruct_inner_rows(d.m, wa, s);
                G::reconstruct_inner_rows(mb, wb, s);
                cudaStreamSynchronize(s);
                const auto ha = host(wa, (size_t) h.k * h.n), hb2 = host(wb, (size_t) h.k * h.n);
                std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d reconstruct_inner_rows of the bands bit for bit the row-major's",
                              K2 / 2.0, h.k, h.n);
                check(G::launch_errors() == 0 && ha == hb2, what);
                cudaFree(wa);
                cudaFree(wb);
            }
            {   // reconstruct_rows (Hadamards in) on the bands, whole and a view of its later bands: the row-major's
                // rows bit for bit
                uint16_t *wa = nullptr, *wb = nullptr, *wv = nullptr;
                const int c0 = h.n >= 256 ? 128 : 0, nv = h.n - c0;
                cudaMalloc(&wa, (size_t) h.k * h.n * 2);
                cudaMalloc(&wb, (size_t) h.k * h.n * 2);
                cudaMalloc(&wv, (size_t) h.k * nv * 2);
                G::reconstruct_rows(d.m, wa, false, s);
                G::reconstruct_rows(mb, wb, false, s);
                G::reconstruct_rows(G::view(mb, c0, nv), wv, false, s);
                cudaStreamSynchronize(s);
                const auto ha = host(wa, (size_t) h.k * h.n), hb2 = host(wb, (size_t) h.k * h.n),
                           hv2 = host(wv, (size_t) h.k * nv);
                std::snprintf(what, sizeof what, "gpu %.1f bits %dx%d reconstruct_rows of the bands (and of a view from %d) bit for bit the row-major's",
                              K2 / 2.0, h.k, h.n, c0);
                check(G::launch_errors() == 0 && ha == hb2 &&
                          std::memcmp(hv2.data(), ha.data() + (size_t) c0 * h.k, hv2.size() * 2) == 0,
                      what);
                cudaFree(wa);
                cudaFree(wb);
                cudaFree(wv);
            }
            {   // gemm_rows_f32 on F32 rows (the engine's dense prompt products): A made once (pre) bit for bit A made
                // by every block, and against the fp64 reference
                const int R = 40;
                std::vector<float> xr((size_t) R * h.k);
                for (int r = 0; r < R; ++r) {
                    const auto a = act(h.k, 300 + r);
                    std::copy(a.begin(), a.end(), xr.begin() + (size_t) r * h.k);
                }
                float* xrd = dev(xr);
                float *ya = nullptr, *yp = nullptr;
                uint16_t* pre = nullptr;
                cudaMalloc(&ya, (size_t) R * h.n * 4);
                cudaMalloc(&yp, (size_t) R * h.n * 4);
                cudaMalloc(&pre, (size_t) R * h.k * 2);
                G::gemm_rows_f32(mb, xrd, h.k, R, ya, h.n, nullptr, s);
                G::gemm_rows_f32(mb, xrd, h.k, R, yp, h.n, pre, s);
                cudaStreamSynchronize(s);
                const auto ha = host(ya, (size_t) R * h.n), hp = host(yp, (size_t) R * h.n);
                double worst = 0;
                for (int r = 0; r < R; r += 13) {
                    const auto yr = ref(h, w, std::vector<double>(xr.begin() + (size_t) r * h.k, xr.begin() + (size_t) (r + 1) * h.k));
                    worst = std::max(worst, rel(ha.data() + (size_t) r * h.n, yr, h.n));
                }
                std::snprintf(what, sizeof what,
                              "gpu %.1f bits %dx%d gemm_rows_f32: A once bit for bit A each block; vs fp64 rel RMS %.2e (< 3e-3)",
                              K2 / 2.0, h.k, h.n, worst);
                check(cudaGetLastError() == cudaSuccess && G::launch_errors() == 0 &&
                          std::memcmp(ha.data(), hp.data(), ha.size() * 4) == 0 && worst < 3e-3,
                      what);
                cudaFree(xrd);
                cudaFree(ya);
                cudaFree(yp);
                cudaFree(pre);
            }
            cudaFree(bd);
            cudaFree(x16d);
            cudaFree(yb);
            cudaFree(yv);
            cudaFree(yr);
            cudaFree(ybr);
        }
        cudaFree(xd);
        cudaFree(y1);
        cudaFree(y4);
    }
}

// routed experts: E experts' blobs (gate, up, down: suh, svh, trellis each) in one device buffer; T tokens of k = 8
void gpu_experts(int K2, cudaStream_t s) {
    constexpr int E = 12, T = 4, k = 8;
    char what[200];
    std::vector<HMat> gm, um, dm;
    G::ExpertLayout lay;
    size_t off = 0;
    auto place = [&](size_t bytes) {
        const size_t o = off;
        off = (off + bytes + 255) / 256 * 256;
        return o;
    };
    lay.cb = 2;
    const int kk[3] = {kEmbd, kEmbd, kFf}, nn[3] = {kFf, kFf, kEmbd};
    for (int r = 0; r < 3; ++r) {
        lay.K2[r] = K2;
        lay.suh[r] = place(kk[r] * 2);
        lay.svh[r] = place(nn[r] * 2);
        lay.trellis[r] = place(G::trellis_bytes(kk[r], nn[r], K2));
    }
    const size_t stride = off;
    std::vector<uint8_t> blob(stride * E);
    for (int e = 0; e < E; ++e) {
        gm.push_back(make(kEmbd, kFf, K2, 5000u + 3 * e));
        um.push_back(make(kEmbd, kFf, K2, 5001u + 3 * e));
        dm.push_back(make(kFf, kEmbd, K2, 5002u + 3 * e));
        const HMat* ms[3] = {&gm.back(), &um.back(), &dm.back()};
        for (int r = 0; r < 3; ++r) {
            std::memcpy(&blob[e * stride + lay.suh[r]], ms[r]->suh.data(), kk[r] * 2);
            std::memcpy(&blob[e * stride + lay.svh[r]], ms[r]->svh.data(), nn[r] * 2);
            G::to_bands(ms[r]->tr.data(), kk[r], nn[r], K2, (uint32_t*) &blob[e * stride + lay.trellis[r]]);
        }
    }
    uint8_t* bd = dev(blob);
    // plans: token t picks experts (t * 3 + i * 5) % E, weights descending
    std::vector<unsigned long long> plan(T * k);
    std::vector<int> pe(T * k);
    std::vector<float> pw(T * k);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < k; ++i) {
            pe[t * k + i] = (t * 3 + i * 5) % E;
            plan[t * k + i] = (unsigned long long) (uintptr_t) (bd + pe[t * k + i] * stride);
            pw[t * k + i] = 0.3f / (1 + i) + 0.01f * t;
        }
    std::vector<float> xs_all;
    for (int t = 0; t < T; ++t) {
        const auto x = act(kEmbd, 300 + t);
        xs_all.insert(xs_all.end(), x.begin(), x.end());
    }
    float* xd = dev(xs_all);
    unsigned long long* pd = dev(plan);
    float* wd = dev(pw);
    float *h = nullptr, *part = nullptr, *o1 = nullptr, *ow = nullptr;
    cudaMalloc(&h, (size_t) T * k * kFf * 4);
    cudaMalloc(&part, (size_t) T * k * kEmbd * 4);
    cudaMalloc(&o1, (size_t) T * kEmbd * 4);
    cudaMalloc(&ow, (size_t) T * kEmbd * 4);
    for (int t = 0; t < T; ++t) {   // one token at a time
        G::MoeArgs a;
        a.plan_ptr = pd + t * k;
        a.plan_w = wd + t * k;
        a.lay = lay;
        a.k = k;
        a.n_embd = kEmbd;
        a.n_ff = kFf;
        G::moe_gate_up(a, xd + (size_t) t * kEmbd, h, s);
        G::moe_down(a, h, nullptr, o1 + (size_t) t * kEmbd, s);
    }
    // the window: group the T * k entries by expert
    std::vector<unsigned long long> gptr;
    std::vector<int> gstart{0}, gent;
    for (int e = 0; e < E; ++e) {
        bool any = false;
        for (int x = 0; x < T * k; ++x)
            if (pe[x] == e) {
                gent.push_back(x);
                any = true;
            }
        if (any) {
            gptr.push_back((unsigned long long) (uintptr_t) (bd + e * stride));
            gstart.push_back((int) gent.size());
        }
    }
    const std::vector<int> ng{(int) gptr.size()};
    unsigned long long* gpd = dev(gptr);
    int *gsd = dev(gstart), *ged = dev(gent), *ngd = dev(ng);
    G::WinArgs w;
    w.grp_ptr = gpd;
    w.grp_start = gsd;
    w.grp_ent = ged;
    w.n_groups = ngd;
    w.plan_ptr = pd;
    w.plan_w = wd;
    w.x = xd;
    w.x_stride = kEmbd;
    w.h = h;
    w.part = part;
    w.out = ow;
    w.out_stride = kEmbd;
    w.lay = lay;
    w.T = T;
    w.k = k;
    w.n_embd = kEmbd;
    w.n_ff = kFf;
    const bool wok = G::win_experts(w, s);
    cudaStreamSynchronize(s);
    std::snprintf(what, sizeof what, "gpu %.1f bits experts: launches (%d tokens, %d groups)", K2 / 2.0, T, (int) gptr.size());
    check(wok && cudaGetLastError() == cudaSuccess && G::launch_errors() == 0, what);
    const auto g1 = host(o1, (size_t) T * kEmbd), gw = host(ow, (size_t) T * kEmbd);
    std::snprintf(what, sizeof what, "gpu %.1f bits experts: verify window bit for bit the single-token launches", K2 / 2.0);
    check(std::memcmp(g1.data(), gw.data(), g1.size() * 4) == 0, what);
    // reference: per token, sum_i w_i * down(swiglu(gate x, up x))
    std::vector<std::vector<uint16_t>> gw_dec, uw_dec, dw_dec;
    for (int e = 0; e < E; ++e) {
        gw_dec.push_back(decode(gm[e]));
        uw_dec.push_back(decode(um[e]));
        dw_dec.push_back(decode(dm[e]));
    }
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        const std::vector<double> x(xs_all.begin() + (size_t) t * kEmbd, xs_all.begin() + (size_t) (t + 1) * kEmbd);
        std::vector<double> y(kEmbd, 0.0);
        for (int i = 0; i < k; ++i) {
            const int e = pe[t * k + i];
            auto g = ref(gm[e], gw_dec[e], x), u = ref(um[e], uw_dec[e], x);
            for (int j = 0; j < kFf; ++j) g[j] = g[j] / (1.0 + std::exp(-g[j])) * u[j];
            const auto d = ref(dm[e], dw_dec[e], g);
            for (int j = 0; j < kEmbd; ++j) y[j] += pw[t * k + i] * d[j];
        }
        worst = std::max(worst, rel(g1.data() + (size_t) t * kEmbd, y, kEmbd));
    }
    std::snprintf(what, sizeof what, "gpu %.1f bits experts vs fp64 reference: rel RMS %.2e (< 2e-3)", K2 / 2.0, worst);
    check(worst < 2e-3, what);
    for (void* p : {(void*) bd, (void*) xd, (void*) pd, (void*) wd, (void*) h, (void*) part, (void*) o1, (void*) ow,
                    (void*) gpd, (void*) gsd, (void*) ged, (void*) ngd})
        cudaFree(p);
}

// mv_ids: experts in their GGUF form (gate | up | down, each trellis | suh | svh | zeros), picked on the device from a
// slot table whose last entry is the expert of zeros (the engine's miss); each output bit for bit moe_down's for that
// one matrix at weight 1 (the token path's arithmetic), a miss's zeros
void gpu_ids(int K2, cudaStream_t s, int kEmbd = ::kEmbd, int kFf = ::kFf) {
    constexpr int E = 6, T = 3, k = 8, R = T * k;
    char what[200];
    char shape[40] = "";
    if (kEmbd != ::kEmbd || kFf != ::kFf) std::snprintf(shape, sizeof shape, " %dx%d", kEmbd, kFf);
    const size_t gu = G::gguf_bytes(kEmbd, kFf, K2), dn = G::gguf_bytes(kFf, kEmbd, K2), slot = 2 * gu + dn;
    std::vector<uint8_t> blob(slot * (E + 1), 0);   // slot E: zeros
    for (int e = 0; e < E; ++e)
        for (int r = 0; r < 3; ++r) {
            const HMat m = r < 2 ? make(kEmbd, kFf, K2, 7000u + 3 * e + r) : make(kFf, kEmbd, K2, 7002u + 3 * e);
            uint8_t* p = &blob[e * slot + r * gu];
            G::to_bands(m.tr.data(), m.k, m.n, K2, (uint32_t*) p);   // (the GGUF form: band-major)
            std::memcpy(p + m.tr.size() * 4, m.suh.data(), m.k * 2);
            std::memcpy(p + m.tr.size() * 4 + m.k * 2, m.svh.data(), m.n * 2);
        }
    uint8_t* bd = dev(blob);
    std::vector<const void*> table(E + 1);
    for (int e = 0; e <= E; ++e) table[e] = bd + e * slot;
    std::vector<int32_t> ids(R);
    for (int j = 0; j < R; ++j) ids[j] = j % 7 == 5 ? E : (j * 5 + j / k) % E;   // a few misses
    std::vector<float> xs, hs;
    for (int t = 0; t < T; ++t) {
        const auto x = act(kEmbd, 900 + t);
        xs.insert(xs.end(), x.begin(), x.end());
    }
    for (int j = 0; j < R; ++j) {
        const auto h = act(kFf, 950 + j);
        hs.insert(hs.end(), h.begin(), h.end());
    }
    const void** td = dev(table);
    int32_t* idd = dev(ids);
    float *xd = dev(xs), *hd = dev(hs), *gd = nullptr, *dd = nullptr, *rd = nullptr;
    cudaMalloc(&gd, (size_t) R * 2 * kFf * 4);
    cudaMalloc(&dd, (size_t) R * kEmbd * 4);
    cudaMalloc(&rd, (size_t) kEmbd * 4);
    G::IdsArgs a;
    a.table = td;
    a.ids = idd;
    a.x = xd;
    a.x_stride = kEmbd;
    a.x_every = k;
    a.y = gd;
    a.y_stride = 2 * kFf;
    a.k = kEmbd;
    a.n = kFf;
    a.K2 = K2;
    a.parts = 2;
    a.part_bytes = gu;
    a.y_part = kFf;
    bool ok = G::mv_ids(a, R, s);
    a.offset = 2 * gu;
    a.x = hd;
    a.x_stride = kFf;
    a.x_every = 1;
    a.y = dd;
    a.y_stride = kEmbd;
    a.k = kFf;
    a.n = kEmbd;
    a.parts = 1;
    ok = G::mv_ids(a, R, s) && ok;
    cudaStreamSynchronize(s);
    std::snprintf(what, sizeof what, "gpu %.1f bits%s mv_ids: launches (%d matrices, gate|up and down)", K2 / 2.0, shape, R);
    check(ok && cudaGetLastError() == cudaSuccess && G::launch_errors() == 0, what);
    const auto g = host(gd, (size_t) R * 2 * kFf), d = host(dd, (size_t) R * kEmbd);
    // the reference: moe_down with one expert at weight 1, its part 2 pointed at the matrix
    const std::vector<float> one{1.0f};
    float* wd = dev(one);
    bool same = true, zeros = true;
    for (int j = 0; j < R; ++j)
        for (int r = 0; r < 3; ++r) {
            const float* got = r < 2 ? g.data() + (size_t) j * 2 * kFf + r * kFf : d.data() + (size_t) j * kEmbd;
            const int kin = r < 2 ? kEmbd : kFf, nout = r < 2 ? kFf : kEmbd;
            if (ids[j] == E) {
                for (int c = 0; c < nout; ++c) zeros = zeros && got[c] == 0.0f;
                continue;
            }
            const unsigned long long ptr = (unsigned long long) (uintptr_t) (bd + ids[j] * slot + r * gu);
            unsigned long long* pd = dev(std::vector<unsigned long long>{ptr});
            G::MoeArgs m;
            m.plan_ptr = pd;
            m.plan_w = wd;
            m.lay.cb = 2;
            m.lay.K2[0] = m.lay.K2[1] = m.lay.K2[2] = K2;
            m.lay.trellis[2] = 0;
            m.lay.suh[2] = G::trellis_bytes(kin, nout, K2);
            m.lay.svh[2] = m.lay.suh[2] + 2 * kin;
            m.k = 1;
            m.n_embd = nout;
            m.n_ff = kin;
            G::moe_down(m, r < 2 ? xd + (size_t) (j / k) * kEmbd : hd + (size_t) j * kFf, nullptr, rd, s);
            const auto ref = host(rd, nout);
            cudaFree(pd);
            for (int c = 0; c < nout; ++c) same = same && ref[c] == got[c];
        }
    std::snprintf(what, sizeof what, "gpu %.1f bits%s mv_ids: bit for bit the token path (moe_down, one expert)", K2 / 2.0, shape);
    check(same, what);
    std::snprintf(what, sizeof what, "gpu %.1f bits%s mv_ids: the expert of zeros gives zeros", K2 / 2.0, shape);
    check(zeros, what);
    // mv_slots: the same matrices listed by the host, 2 launches of up to 32 (gate|up), the same bits as mv_ids
    float* gs = nullptr;
    cudaMalloc(&gs, (size_t) R * 2 * kFf * 4);
    bool sok = true;
    for (int j0 = 0; j0 < R; j0 += 16) {
        G::SlotsArgs sa;
        const int m = std::min(16, R - j0);
        for (int j = 0; j < m; ++j) {
            sa.w[j] = table[ids[j0 + j]];
            sa.x[j] = xd + (size_t) ((j0 + j) / k) * kEmbd;
            sa.y[j] = gs + (size_t) (j0 + j) * 2 * kFf;
        }
        sa.k = kEmbd;
        sa.n = kFf;
        sa.K2 = K2;
        sa.parts = 2;
        sa.part_bytes = gu;
        sa.y_part = kFf;
        sok = G::mv_slots(sa, m, s) && sok;
    }
    cudaStreamSynchronize(s);
    const auto g2 = host(gs, (size_t) R * 2 * kFf);
    cudaFree(gs);
    std::snprintf(what, sizeof what, "gpu %.1f bits%s mv_slots: bit for bit mv_ids", K2 / 2.0, shape);
    check(sok && std::memcmp(g.data(), g2.data(), g.size() * 4) == 0, what);
    for (void* p : {(void*) bd, (void*) td, (void*) idd, (void*) xd, (void*) hd, (void*) gd, (void*) dd, (void*) rd,
                    (void*) wd})
        cudaFree(p);
}

// mv_ids / mv_slots on experts of their own rates (per-expert allocation: gate = up rate, down its own), each a compact blob (gate,
// up, down back to back at their sizes, as the engine's) in slots of the widest, a miss's slot of zeros: every
// matrix's output bit for bit a launch of its rate alone, every rate pair both kernels' halves (K2 <= 8, > 8)
// (T 12: a verify window whose experts have more entries than a grouped pass takes); grouped (ids_group): the same
void gpu_ids_rates(cudaStream_t s, int T) {
    const int gk[] = {4, 6, 3, 9, 5, 2, 10, 7}, dk[] = {5, 11, 4, 10, 3, 2, 8, 16};   // (9, 11: half rates past 4 bits)
    constexpr int E = 8, k = 8;
    const int R = T * k;
    char what[200];
    int hi_gu = 0, lo_gu = 99, hi_d = 0, lo_d = 99;
    for (int e = 0; e < E; ++e)
        hi_gu = std::max(hi_gu, gk[e]), lo_gu = std::min(lo_gu, gk[e]), hi_d = std::max(hi_d, dk[e]),
        lo_d = std::min(lo_d, dk[e]);
    const size_t gu = G::gguf_bytes(kEmbd, kFf, hi_gu), dn = G::gguf_bytes(kFf, kEmbd, hi_d), slot = 2 * gu + dn;
    std::vector<uint8_t> blob(slot * (E + 1), 0), rates(E + 1, 0);
    const auto gu_of = [&](int e) { return G::gguf_bytes(kEmbd, kFf, e < E ? gk[e] : lo_gu); };
    for (int e = 0; e < E; ++e) {
        rates[e] = (uint8_t) gk[e];
        for (int r = 0; r < 3; ++r) {
            const int K2 = r < 2 ? gk[e] : dk[e];
            const HMat m = r < 2 ? make(kEmbd, kFf, K2, 7100u + 3 * e + r) : make(kFf, kEmbd, K2, 7102u + 3 * e);
            uint8_t* p = &blob[e * slot + r * gu_of(e)];
            G::to_bands(m.tr.data(), m.k, m.n, K2, (uint32_t*) p);
            std::memcpy(p + m.tr.size() * 4, m.suh.data(), m.k * 2);
            std::memcpy(p + m.tr.size() * 4 + m.k * 2, m.svh.data(), m.n * 2);
        }
    }
    rates[E] = (uint8_t) lo_gu;   // (the miss: zeros at any rate give zeros)
    std::vector<uint8_t> drates(E + 1, (uint8_t) lo_d);
    for (int e = 0; e < E; ++e) drates[e] = (uint8_t) dk[e];
    uint8_t *bd = dev(blob), *rgd = dev(rates), *rdd = dev(drates);
    std::vector<const void*> table(E + 1);
    for (int e = 0; e <= E; ++e) table[e] = bd + e * slot;
    std::vector<int32_t> ids(R);
    for (int j = 0; j < R; ++j) ids[j] = j % 7 == 5 ? E : (j * 3 + j / k) % E;
    std::vector<float> xs, hs;
    for (int t = 0; t < T; ++t) {
        const auto x = act(kEmbd, 1900 + t);
        xs.insert(xs.end(), x.begin(), x.end());
    }
    for (int j = 0; j < R; ++j) {
        const auto h = act(kFf, 1950 + j);
        hs.insert(hs.end(), h.begin(), h.end());
    }
    const void** td = dev(table);
    int32_t* idd = dev(ids);
    float *xd = dev(xs), *hd = dev(hs), *gd = nullptr, *dd = nullptr, *g1 = nullptr, *d1 = nullptr, *gs = nullptr;
    float* ds = nullptr;
    for (float** p : {&gd, &g1, &gs}) cudaMalloc(p, (size_t) R * 2 * kFf * 4);
    for (float** p : {&dd, &d1, &ds}) cudaMalloc(p, (size_t) R * kEmbd * 4);
    const auto args = [&](bool down) {
        G::IdsArgs a;
        a.table = td;
        a.ids = idd;
        a.x = down ? hd : xd;
        a.x_stride = down ? kFf : kEmbd;
        a.x_every = down ? 1 : k;
        a.y_stride = down ? kEmbd : 2 * kFf;
        a.k = down ? kFf : kEmbd;
        a.n = down ? kEmbd : kFf;
        a.parts = down ? 1 : 2;
        a.y_part = kFf;
        return a;
    };
    G::IdsArgs a = args(false);
    a.y = gd, a.K2 = hi_gu, a.K2_lo = lo_gu, a.rates = rgd;
    bool ok = G::mv_ids(a, R, s);
    a = args(true);
    a.y = dd, a.K2 = hi_d, a.K2_lo = lo_d, a.rates = rdd, a.orates = rgd;
    ok = G::mv_ids(a, R, s) && ok;
    // the reference: matrix j alone at its rate (mv_ids, one matrix: its id an offset into ids)
    for (int j = 0; j < R; ++j)
        for (int down = 0; down < 2; ++down) {
            G::IdsArgs b = args(down);
            b.ids = idd + j;
            b.x = down ? hd + (size_t) j * kFf : xd + (size_t) (j / k) * kEmbd;
            b.x_every = 1;
            b.y = down ? d1 + (size_t) j * kEmbd : g1 + (size_t) j * 2 * kFf;
            b.K2 = down ? drates[ids[j]] : rates[ids[j]];
            b.part_bytes = gu_of(ids[j]);
            b.offset = down ? 2 * gu_of(ids[j]) : 0;
            ok = G::mv_ids(b, 1, s) && ok;
        }
    // mv_slots, the rates from the host (a launch of one: one rate), downs at their places in the blobs
    for (int j0 = 0, m = 1; j0 < R; j0 += m, m = std::min(16, R - j0)) {
        G::SlotsArgs sa, sd;
        for (int j = 0; j < m; ++j) {
            const int e = ids[j0 + j];
            sa.w[j] = table[e];
            sa.x[j] = xd + (size_t) ((j0 + j) / k) * kEmbd;
            sa.y[j] = gs + (size_t) (j0 + j) * 2 * kFf;
            sa.K2s[j] = rates[e];
            sd.w[j] = (const uint8_t*) table[e] + 2 * gu_of(e);
            sd.x[j] = hd + (size_t) (j0 + j) * kFf;
            sd.y[j] = ds + (size_t) (j0 + j) * kEmbd;
            sd.K2s[j] = drates[e];
        }
        sa.k = kEmbd;
        sa.n = kFf;
        sa.K2 = hi_gu;
        sa.parts = 2;
        sa.y_part = kFf;
        sd.k = kFf;
        sd.n = kEmbd;
        sd.K2 = hi_d;
        ok = G::mv_slots(sa, m, s) && G::mv_slots(sd, m, s) && ok;
    }
    cudaStreamSynchronize(s);
    std::snprintf(what, sizeof what, "gpu mixed rates mv_ids / mv_slots: launches (gate|up %.1f..%.1f, down %.1f..%.1f bits)",
                  lo_gu / 2.0, hi_gu / 2.0, lo_d / 2.0, hi_d / 2.0);
    check(ok && cudaGetLastError() == cudaSuccess && G::launch_errors() == 0, what);
    const auto g = host(gd, (size_t) R * 2 * kFf), gr = host(g1, (size_t) R * 2 * kFf), d = host(dd, (size_t) R * kEmbd),
               dr = host(d1, (size_t) R * kEmbd), g2 = host(gs, (size_t) R * 2 * kFf), d2 = host(ds, (size_t) R * kEmbd);
    bool zeros = true;
    for (int j = 0; j < R; ++j)
        if (ids[j] == E) {
            for (int c = 0; c < 2 * kFf; ++c) zeros = zeros && g[(size_t) j * 2 * kFf + c] == 0.0f;
            for (int c = 0; c < kEmbd; ++c) zeros = zeros && d[(size_t) j * kEmbd + c] == 0.0f;
        }
    check(std::memcmp(g.data(), gr.data(), g.size() * 4) == 0,
          "gpu mixed rates mv_ids gate|up: bit for bit each matrix's rate alone");
    check(std::memcmp(d.data(), dr.data(), d.size() * 4) == 0,
          "gpu mixed rates mv_ids down: bit for bit each matrix's rate alone");
    check(std::memcmp(g.data(), g2.data(), g.size() * 4) == 0 && std::memcmp(d.data(), d2.data(), d.size() * 4) == 0,
          "gpu mixed rates mv_slots: bit for bit mv_ids");
    check(zeros, "gpu mixed rates mv_ids: the expert of zeros gives zeros");
    // grouped: each expert decoded once for its entries, the misses' entries zeros (into gs / ds, cleared first)
    cudaMemsetAsync(gs, 0xff, (size_t) R * 2 * kFf * 4, s);
    cudaMemsetAsync(ds, 0xff, (size_t) R * kEmbd * 4, s);
    int* grpd = nullptr;
    cudaMalloc(&grpd, G::kIdsGroupInts * sizeof(int));
    bool gok = G::ids_group(idd, td, table[E], R, grpd, s);
    a = args(false);
    a.y = gs, a.K2 = hi_gu, a.K2_lo = lo_gu, a.rates = rgd, a.groups = grpd;
    gok = G::mv_ids(a, R, s) && gok;
    a = args(true);
    a.y = ds, a.K2 = hi_d, a.K2_lo = lo_d, a.rates = rdd, a.orates = rgd, a.groups = grpd;
    gok = G::mv_ids(a, R, s) && gok;
    cudaStreamSynchronize(s);
    std::snprintf(what, sizeof what, "gpu mixed rates mv_ids grouped (%d tokens): launches", T);
    check(gok && cudaGetLastError() == cudaSuccess && G::launch_errors() == 0, what);
    const auto g3 = host(gs, (size_t) R * 2 * kFf), d3 = host(ds, (size_t) R * kEmbd);
    bool same = true;   // (a miss's entry: zeros, its sign not compared)
    for (int j = 0; j < R; ++j) {
        const size_t go = (size_t) j * 2 * kFf, dof = (size_t) j * kEmbd;
        if (ids[j] == E) {
            for (int c = 0; c < 2 * kFf; ++c) same = same && g3[go + c] == 0.0f;
            for (int c = 0; c < kEmbd; ++c) same = same && d3[dof + c] == 0.0f;
        } else {
            same = same && std::memcmp(&g3[go], &g[go], 2 * kFf * 4) == 0 && std::memcmp(&d3[dof], &d[dof], kEmbd * 4) == 0;
        }
    }
    std::snprintf(what, sizeof what, "gpu mixed rates mv_ids grouped (%d tokens): bit for bit mv_ids", T);
    check(same, what);
    for (void* p : {(void*) bd, (void*) rgd, (void*) rdd, (void*) td, (void*) idd, (void*) xd, (void*) hd, (void*) gd,
                    (void*) dd, (void*) g1, (void*) d1, (void*) gs, (void*) ds, (void*) grpd})
        cudaFree(p);
}

// set_gate_up / set_down on experts of their own rates, compact blobs in slots of the widest (as the engine's), downs
// read in the blobs (down_in_blob): each expert's h and y rows bit for bit a set of that expert alone at its rate, by the fused gate / up kernel and by the split
// one with the input rows and down's rows made once a row (prep_kernel and swiglu_kernel at the expert's rates)
void gpu_set_rates(cudaStream_t s) {
    if (!G::mma_supported()) return;
    constexpr int E = 6, T = 16;
    const int count[E] = {40, 0, 33, 9, 70, 17}, gk[E] = {4, 6, 3, 8, 2, 10}, dk[E] = {5, 4, 10, 3, 6, 2};
    char what[200];
    int hg = 0, hd = 0;
    unsigned gm = 0, dm = 0;
    for (int e = 0; e < E; ++e) hg = std::max(hg, gk[e]), hd = std::max(hd, dk[e]), gm |= 1u << gk[e], dm |= 1u << dk[e];
    const size_t gu = G::gguf_bytes(kEmbd, kFf, hg), dn = G::gguf_bytes(kFf, kEmbd, hd), slot = 2 * gu + dn;
    std::vector<uint8_t> blob(slot * E, 0), rg(gk, gk + E), rd(dk, dk + E);
    const auto gu_at = [&](int K2) { return G::gguf_bytes(kEmbd, kFf, K2); };
    for (int e = 0; e < E; ++e)
        for (int r = 0; r < 3; ++r) {
            const int K2 = r < 2 ? gk[e] : dk[e];
            const HMat m = r < 2 ? make(kEmbd, kFf, K2, 8100u + 3 * e + r) : make(kFf, kEmbd, K2, 8102u + 3 * e);
            uint8_t* p = &blob[e * slot + r * gu_at(gk[e])];
            G::to_bands(m.tr.data(), m.k, m.n, K2, (uint32_t*) p);
            std::memcpy(p + m.tr.size() * 4, m.suh.data(), m.k * 2);
            std::memcpy(p + m.tr.size() * 4 + m.k * 2, m.svh.data(), m.n * 2);
        }
    std::vector<int> bounds{0}, idx, oidx;
    for (int e = 0; e < E; ++e) bounds.push_back(bounds.back() + count[e]);
    const int R = bounds.back();
    for (int r = 0; r < R; ++r) idx.push_back((r * 7 + 3) % T);
    for (int r = 0; r < R; ++r) oidx.push_back((r * 41 + 5) % R);   // a permutation (41 and R = 169 coprime)
    std::vector<float> xs;
    for (int t = 0; t < T; ++t) {
        const auto x = act(kEmbd, 1300 + t);
        xs.insert(xs.end(), x.begin(), x.end());
    }
    uint8_t *bd = dev(blob), *rgd = dev(rg), *rdd = dev(rd);
    int *bdd = dev(bounds), *idd = dev(idx), *odd = dev(oidx);
    float *xd = dev(xs), *y = nullptr, *gu32 = nullptr;
    uint16_t *h16 = nullptr, *xa = nullptr, *xa2 = nullptr;
    cudaMalloc(&h16, (size_t) R * kFf * 2);
    cudaMalloc(&y, (size_t) R * kEmbd * 4);
    cudaMalloc(&gu32, (size_t) R * 2 * kFf * 4);
    cudaMalloc(&xa, (size_t) R * kEmbd * 2);
    cudaMalloc(&xa2, (size_t) R * kEmbd * 2);
    // the layout at rates g (gate = up) and d, compact
    const auto lay = [&](int g, int d) {
        G::ExpertLayout l;
        l.cb = 2;
        for (int r = 0; r < 3; ++r) {
            const int k = r < 2 ? kEmbd : kFf, n = r < 2 ? kFf : kEmbd, K2 = r < 2 ? g : d;
            l.K2[r] = K2;
            l.trellis[r] = r < 2 ? r * gu_at(g) : 0;   // (down from its own base)
            l.suh[r] = l.trellis[r] + G::trellis_bytes(k, n, K2);
            l.svh[r] = l.suh[r] + 2 * (size_t) k;
        }
        return l;
    };
    // one run: split 0 the fused gate / up kernel, 1 the split one with prep and down's rows from the swiglu; the downs
    // at wbase + down (a set of one expert at its rate), or in the blobs (down_in_blob, down 0)
    const auto run = [&](G::SetArgs a, int split, int rows, size_t down) {
        a.n_embd = kEmbd;
        a.n_ff = kFf;
        a.row0 = 0;
        if (split) {
            a.gu32 = gu32;
            a.rows = rows;
            a.split = 1;
            a.xa = xa;
            a.xa2 = xa2;
            a.dbase = a.wbase + down;
            a.dstride = a.stride;
        }
        G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
        a.out_idx = odd;
        a.down_pre = split != 0;
        G::SetArgs d = a;
        d.wbase = a.wbase + down;
        G::set_down(d, h16, kFf, y, kEmbd, s);
    };
    std::vector<float> y_fused;
    for (int split = 0; split < 2; ++split) {
        cudaMemset(h16, 0, (size_t) R * kFf * 2);
        cudaMemset(y, 0, (size_t) R * kEmbd * 4);
        G::SetArgs a;
        a.wbase = bd;
        a.stride = slot;
        a.lay = lay(hg, hd);
        a.n_exp = E;
        a.bounds = bdd;
        a.max_rows = 70;
        a.rates = rgd;
        a.drates = rdd;
        a.gu_mask = gm;
        a.d_mask = dm;
        a.down_in_blob = true;
        run(a, split, R, 0);
        cudaStreamSynchronize(s);
        const auto h1 = host(h16, (size_t) R * kFf);
        const auto y1 = host(y, (size_t) R * kEmbd);
        // each expert alone at its rates (its rows' places the same: bounds from it, row0 0)
        cudaMemset(h16, 0, (size_t) R * kFf * 2);
        cudaMemset(y, 0, (size_t) R * kEmbd * 4);
        for (int e = 0; e < E; ++e) {
            if (count[e] == 0) continue;
            G::SetArgs b;
            b.wbase = bd + e * slot;
            b.stride = slot;
            b.lay = lay(gk[e], dk[e]);
            b.n_exp = 1;
            b.bounds = bdd + e;
            b.max_rows = count[e];
            run(b, split, bounds[e + 1], 2 * gu_at(gk[e]));
        }
        cudaStreamSynchronize(s);
        const auto h2 = host(h16, (size_t) R * kFf);
        const auto y2 = host(y, (size_t) R * kEmbd);
        std::snprintf(what, sizeof what, "gpu mixed rates set_gate_up%s: h bit for bit each expert at its rate alone",
                      split ? " split, input and down rows once a row" : "");
        check(cudaGetLastError() == cudaSuccess && G::launch_errors() == 0 &&
                  std::memcmp(h1.data(), h2.data(), h1.size() * 2) == 0, what);
        std::snprintf(what, sizeof what, "gpu mixed rates set_down%s: y bit for bit each expert at its rate alone",
                      split ? " (down rows from the swiglu)" : "");
        check(std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0, what);
        if (split) {
            check(std::memcmp(y1.data(), y_fused.data(), y1.size() * 4) == 0,
                  "gpu mixed rates: the split path's y bit for bit the fused one's");
            // the blobs by an offset table (woff: the engine's cached and staged experts), in reverse order in memory
            std::vector<int64_t> off(E);
            for (int e = 0; e < E; ++e) off[e] = (int64_t) ((E - 1 - e) * slot);
            std::vector<uint8_t> rev(slot * E);
            for (int e = 0; e < E; ++e) std::memcpy(&rev[(E - 1 - e) * slot], &blob[e * slot], slot);
            uint8_t* rd2 = dev(rev);
            int64_t* od = dev(off);
            cudaMemset(y, 0, (size_t) R * kEmbd * 4);
            a.wbase = rd2;
            a.stride = 0;
            a.woff = od;
            run(a, split, R, 0);
            cudaStreamSynchronize(s);
            const auto y3 = host(y, (size_t) R * kEmbd);
            check(cudaGetLastError() == cudaSuccess && std::memcmp(y1.data(), y3.data(), y1.size() * 4) == 0,
                  "gpu mixed rates: blobs by an offset table, y bit for bit");
            cudaFree(rd2);
            cudaFree(od);
            continue;
        }
        y_fused = y1;
        double worst = 0;   // and the values right: against the fp64 reference (every fifth row)
        for (int e = 0; e < E; ++e) {
            const HMat mg = make(kEmbd, kFf, gk[e], 8100u + 3 * e), mu = make(kEmbd, kFf, gk[e], 8101u + 3 * e),
                       md = make(kFf, kEmbd, dk[e], 8102u + 3 * e);
            const auto dg = decode(mg), du = decode(mu), dd = decode(md);
            for (int r = bounds[e]; r < bounds[e + 1]; r += 5) {
                const std::vector<double> x(xs.begin() + (size_t) idx[r] * kEmbd,
                                            xs.begin() + (size_t) (idx[r] + 1) * kEmbd);
                auto g = ref(mg, dg, x);
                const auto u = ref(mu, du, x);
                for (int j = 0; j < kFf; ++j) g[j] = g[j] / (1.0 + std::exp(-g[j])) * u[j];
                worst = std::max(worst, rel(y1.data() + (size_t) oidx[r] * kEmbd, ref(md, dd, g), kEmbd));
            }
        }
        std::snprintf(what, sizeof what, "gpu mixed rates set_gate_up / set_down vs fp64 reference: rel RMS %.2e (< 3e-3)",
                      worst);
        check(worst < 3e-3, what);
    }
    for (void* p : {(void*) bd, (void*) rgd, (void*) rdd, (void*) bdd, (void*) idd, (void*) odd, (void*) xd,
                    (void*) h16, (void*) y, (void*) gu32, (void*) xa, (void*) xa2})
        cudaFree(p);
}

// the prompt path's tensor-core kernels (set_gate_up / set_down) on experts in their GGUF form, rows sorted by expert
// (one expert with no rows, one with more than a row block), x gathered by token, down's rows scattered by place;
// against the fp64 reference (FP16 activations: a tolerance)
void gpu_set(int K2, cudaStream_t s) {
    if (!G::mma_supported()) return;
    constexpr int E = 4, T = 16;
    const int count[E] = {70, 0, 33, 9};
    char what[200];
    const size_t gu = G::gguf_bytes(kEmbd, kFf, K2), dn = G::gguf_bytes(kFf, kEmbd, K2), slot = 2 * gu + dn;
    std::vector<uint8_t> blob(slot * E, 0);
    std::vector<HMat> ms;
    for (int e = 0; e < E; ++e)
        for (int r = 0; r < 3; ++r) {
            ms.push_back(r < 2 ? make(kEmbd, kFf, K2, 8000u + 3 * e + r) : make(kFf, kEmbd, K2, 8002u + 3 * e));
            const HMat& m = ms.back();
            uint8_t* p = &blob[e * slot + r * gu];
            G::to_bands(m.tr.data(), m.k, m.n, K2, (uint32_t*) p);   // (the GGUF form: band-major)
            std::memcpy(p + m.tr.size() * 4, m.suh.data(), m.k * 2);
            std::memcpy(p + m.tr.size() * 4 + m.k * 2, m.svh.data(), m.n * 2);
        }
    std::vector<int> bounds{0}, idx, oidx;
    for (int e = 0; e < E; ++e) bounds.push_back(bounds.back() + count[e]);
    const int R = bounds.back();
    for (int r = 0; r < R; ++r) idx.push_back((r * 7 + 3) % T);
    for (int r = 0; r < R; ++r) oidx.push_back((r * 37 + 11) % R);   // a permutation (37 and R = 112 coprime)
    std::vector<float> xs;
    for (int t = 0; t < T; ++t) {
        const auto x = act(kEmbd, 1200 + t);
        xs.insert(xs.end(), x.begin(), x.end());
    }
    uint8_t* bd = dev(blob);
    int *bdd = dev(bounds), *idd = dev(idx), *odd = dev(oidx);
    float* xd = dev(xs);
    uint16_t* h16 = nullptr;
    float* y = nullptr;
    cudaMalloc(&h16, (size_t) R * kFf * 2);
    cudaMalloc(&y, (size_t) R * kEmbd * 4);
    G::SetArgs a;
    a.wbase = bd;
    a.stride = slot;
    a.lay.cb = 2;
    for (int r = 0; r < 3; ++r) {
        const int k = r < 2 ? kEmbd : kFf, n = r < 2 ? kFf : kEmbd;
        a.lay.K2[r] = K2;
        a.lay.trellis[r] = r * gu;
        a.lay.suh[r] = r * gu + G::trellis_bytes(k, n, K2);
        a.lay.svh[r] = a.lay.suh[r] + 2 * (size_t) k;
    }
    a.n_exp = E;
    a.bounds = bdd;
    a.row0 = 0;
    a.max_rows = 70;
    a.n_embd = kEmbd;
    a.n_ff = kFf;
    G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
    a.out_idx = odd;
    G::set_down(a, h16, kFf, y, kEmbd, s);
    cudaStreamSynchronize(s);
    std::snprintf(what, sizeof what, "gpu %.1f bits set_gate_up / set_down: launches (%d rows, %d experts)", K2 / 2.0, R, E);
    check(cudaGetLastError() == cudaSuccess && G::launch_errors() == 0, what);
    const auto yh = host(y, (size_t) R * kEmbd);
    std::vector<std::vector<uint16_t>> dec;
    for (const HMat& m : ms) dec.push_back(decode(m));
    double worst = 0;
    for (int e = 0; e < E; ++e)
        for (int r = bounds[e]; r < bounds[e + 1]; r += 5) {   // every fifth row (fp64 reference cost)
            const std::vector<double> x(xs.begin() + (size_t) idx[r] * kEmbd, xs.begin() + (size_t) (idx[r] + 1) * kEmbd);
            auto g = ref(ms[3 * e], dec[3 * e], x);
            const auto u = ref(ms[3 * e + 1], dec[3 * e + 1], x);
            for (int j = 0; j < kFf; ++j) g[j] = g[j] / (1.0 + std::exp(-g[j])) * u[j];
            const auto d = ref(ms[3 * e + 2], dec[3 * e + 2], g);
            worst = std::max(worst, rel(yh.data() + (size_t) oidx[r] * kEmbd, d, kEmbd));
        }
    std::snprintf(what, sizeof what, "gpu %.1f bits set_gate_up / set_down vs fp64 reference: rel RMS %.2e (< 3e-3)",
                  K2 / 2.0, worst);
    check(worst < 3e-3, what);
    // rows a block (BM) only sets how many rows share a decode: the same bits at 32, 64 and 128
    const auto hh = host(h16, (size_t) R * kFf);
    for (int bm : {32, 64, 128}) {
        cudaMemset(h16, 0, (size_t) R * kFf * 2);
        cudaMemset(y, 0, (size_t) R * kEmbd * 4);
        a.bm = bm;
        a.out_idx = nullptr;
        G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
        a.out_idx = odd;
        G::set_down(a, h16, kFf, y, kEmbd, s);
        cudaStreamSynchronize(s);
        const auto h2 = host(h16, (size_t) R * kFf);
        const auto y2 = host(y, (size_t) R * kEmbd);
        std::snprintf(what, sizeof what, "gpu %.1f bits set_gate_up / set_down at BM %d: bit for bit", K2 / 2.0, bm);
        check(std::memcmp(h2.data(), hh.data(), hh.size() * 2) == 0 && std::memcmp(y2.data(), yh.data(), yh.size() * 4) == 0,
              what);
    }
    a.bm = 0;
    // down_bf16: each output the F32 one rounded to BF16 (nearest even), at the same places
    {
        cudaMemset(h16, 0, (size_t) R * kFf * 2);
        cudaMemset(y, 0xff, (size_t) R * kEmbd * 4);
        a.out_idx = nullptr;
        G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
        a.out_idx = odd;
        a.down_bf16 = true;
        G::set_down(a, h16, kFf, y, kEmbd, s);
        a.down_bf16 = false;
        cudaStreamSynchronize(s);
        std::vector<uint16_t> yb((size_t) R * kEmbd);
        cudaMemcpy(yb.data(), y, yb.size() * 2, cudaMemcpyDeviceToHost);
        bool same = true;
        for (size_t i = 0; i < yb.size() && same; ++i) {
            uint32_t u;
            std::memcpy(&u, &yh[i], 4);
            const uint16_t want = (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((u >> 16) | 0x40u)
                                                                  : (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            same = yb[i] == want;
        }
        std::snprintf(what, sizeof what, "gpu %.1f bits set_down down_bf16: the F32 outputs rounded, bit for bit", K2 / 2.0);
        check(same, what);
    }
    // gate and up in blocks of their own (F32 rows, then the swiglu): the same bits
    float* gu32 = nullptr;
    cudaMalloc(&gu32, (size_t) R * 2 * kFf * 4);
    for (int bm : {32, 64, 128}) {
        cudaMemset(h16, 0, (size_t) R * kFf * 2);
        a.bm = bm;
        a.gu32 = gu32;
        a.rows = R;
        a.split = 1;
        G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
        cudaStreamSynchronize(s);
        const auto h2 = host(h16, (size_t) R * kFf);
        std::snprintf(what, sizeof what, "gpu %.1f bits set_gate_up split gate / up at BM %d: bit for bit", K2 / 2.0, bm);
        check(cudaGetLastError() == cudaSuccess && std::memcmp(h2.data(), hh.data(), hh.size() * 2) == 0, what);
    }
    // and gate's and up's input rows made once a row: the same bits of h
    uint16_t *xa = nullptr, *xa2 = nullptr;
    cudaMalloc(&xa, (size_t) R * kEmbd * 2);
    cudaMalloc(&xa2, (size_t) R * kEmbd * 2);
    for (int bm : {32, 64, 128}) {
        cudaMemset(h16, 0, (size_t) R * kFf * 2);
        a.bm = bm;
        a.xa = xa;
        a.xa2 = xa2;
        G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
        cudaStreamSynchronize(s);
        const auto h2 = host(h16, (size_t) R * kFf);
        std::snprintf(what, sizeof what, "gpu %.1f bits gate / up input rows made once a row at BM %d: bit for bit",
                      K2 / 2.0, bm);
        check(cudaGetLastError() == cudaSuccess && std::memcmp(h2.data(), hh.data(), hh.size() * 2) == 0, what);
    }
    // and down's input rows made by the swiglu (once a row): the same bits of y (with the above)
    for (int bm : {32, 64, 128}) {
        cudaMemset(y, 0, (size_t) R * kEmbd * 4);
        a.bm = bm;
        a.dbase = bd;
        a.dstride = slot;
        a.out_idx = nullptr;
        G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s);
        a.out_idx = odd;
        a.down_pre = true;
        G::set_down(a, h16, kFf, y, kEmbd, s);
        cudaStreamSynchronize(s);
        const auto y2 = host(y, (size_t) R * kEmbd);
        std::snprintf(what, sizeof what, "gpu %.1f bits down rows from the swiglu at BM %d: bit for bit", K2 / 2.0, bm);
        check(cudaGetLastError() == cudaSuccess && std::memcmp(y2.data(), yh.data(), yh.size() * 4) == 0, what);
        a.dbase = nullptr;
        a.down_pre = false;
    }
    a.bm = 0;
    a.gu32 = nullptr;
    a.split = -1;
    a.xa = a.xa2 = nullptr;
    cudaFree(xa);
    cudaFree(xa2);
    cudaFree(gu32);
    for (void* p : {(void*) bd, (void*) bdd, (void*) idd, (void*) odd, (void*) xd, (void*) h16, (void*) y}) cudaFree(p);
}

// --bench-mv: one activation's mv (decode's dense parts and the output matrix) at Qwen4-35B's shapes, in the GGUF
// form's bands; us a call (median of 7 rounds of 50) and the trellis bytes a second, against a device-to-device copy
void bench_mv(cudaStream_t s) {
    size_t cb = (size_t) 256 << 20;
    void *ca = nullptr, *cbuf = nullptr;
    cudaMalloc(&ca, cb);
    cudaMalloc(&cbuf, cb);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const auto time = [&](auto&& f, int reps) {
        std::vector<float> t;
        for (int r = 0; r < 8; ++r) {
            cudaEventRecord(e0, s);
            for (int i = 0; i < reps; ++i) f();
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            if (r > 0) t.push_back(ms * 1000.f / reps);
        }
        std::sort(t.begin(), t.end());
        return (double) t[t.size() / 2];
    };
    const double cu = time([&] { cudaMemcpyAsync(cbuf, ca, cb, cudaMemcpyDeviceToDevice, s); }, 5);
    std::printf("device copy: %.0f GB/s (read + write)\n", 2.0 * cb / cu / 1e3);
    std::printf("%-6s %6s %7s %9s %8s %8s\n", "bits", "k", "n", "MiB", "us", "GB/s");
    const int shapes[][2] = {{2048, 512}, {512, 2048}, {2048, 1024}, {2048, 4096}, {4096, 2048}, {2048, 8192}, {2048, 12288}, {2048, 248320}};
    for (int K2 : {8, 10})
        for (const auto& sh : shapes) {
            const int k = sh[0], n = sh[1];
            HMat h = make(k, n, K2, 1234u + (uint64_t) k * 7 + n);
            std::vector<uint32_t> bands(h.tr.size());
            G::to_bands(h.tr.data(), k, n, K2, bands.data());
            h.tr = bands;
            DMat d(h);
            d.m.bands = true;
            const auto x = act(k, 9);
            float* xd = dev(x);
            float* y = nullptr;
            cudaMalloc(&y, (size_t) n * 4);
            G::MvJob j;
            j.m = &d.m;
            j.xf = xd;
            j.y = y;
            const double us = time([&] { G::mv(&j, 1, s); }, 50);
            const double bytes = (double) G::trellis_bytes(k, n, K2);
            std::printf("%-6.1f %6d %7d %9.2f %8.1f %8.1f\n", K2 / 2.0, k, n, bytes / 1048576.0, us, bytes / us / 1e3);
            cudaFree(xd);
            cudaFree(y);
        }
    cudaFree(ca);
    cudaFree(cbuf);
}

// --bench-dense: a prompt batch's dense product at Qwen4-35B's shapes, rows 2048 (EXL3_BENCH_DENSE_ROWS): the tensor-core
// gemm_rows_f32 (with its pre rows) against W' decoded once to FP16 + cuBLAS (rows_rot_f16, cublasGemmEx with F32
// accumulation, rows_rot_out); us a matrix (median of 7 rounds) and the two outputs' relative RMS difference
void bench_dense(cudaStream_t s) {
    const int rows = std::getenv("EXL3_BENCH_DENSE_ROWS") ? std::atoi(std::getenv("EXL3_BENCH_DENSE_ROWS")) : 2048;
    cublasHandle_t blas;
    cublasCreate(&blas);
    cublasSetStream(blas, s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const auto time = [&](auto&& f, int reps) {
        std::vector<float> t;
        for (int r = 0; r < 8; ++r) {
            cudaEventRecord(e0, s);
            for (int i = 0; i < reps; ++i) f();
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            if (r > 0) t.push_back(ms * 1000.f / reps);
        }
        std::sort(t.begin(), t.end());
        return (double) t[t.size() / 2];
    };
    std::printf("rows %d\n%-5s %6s %6s | %9s %8s | %8s %8s %8s %8s | %7s %9s | %8s %8s %8s %9s\n", rows, "bits", "k", "n",
                "tc us", "TFLOPS", "decode", "rot in+out", "cublas", "sum", "TFLOPS", "rel diff", "full dq", "x f16", "sum",
                "rel diff");
    const int shapes[][2] = {{2048, 512}, {512, 2048}, {2048, 1024}, {2048, 4096}, {4096, 2048}, {2048, 8192}, {2048, 12288}};
    for (int K2 : {8, 10})
        for (const auto& sh : shapes) {
            const int k = sh[0], n = sh[1];
            HMat h = make(k, n, K2, 4321u + (uint64_t) k * 3 + n);
            DMat dt(h);   // exllamav3's tile order, for reconstruct_rows (the same weights)
            std::vector<uint32_t> bands(h.tr.size());
            G::to_bands(h.tr.data(), k, n, K2, bands.data());
            h.tr = bands;
            DMat d(h);
            d.m.bands = true;
            std::vector<float> xs((size_t) rows * k);
            for (int r = 0; r < rows; ++r) {
                const auto a = act(k, 1000 + r);
                std::copy(a.begin(), a.end(), xs.begin() + (size_t) r * k);
            }
            float* xd = dev(xs);
            float *y1 = nullptr, *y2 = nullptr;
            uint16_t *pre = nullptr, *w16 = nullptr, *a16 = nullptr;
            cudaMalloc(&y1, (size_t) rows * n * 4);
            cudaMalloc(&y2, (size_t) rows * n * 4);
            cudaMalloc(&pre, (size_t) rows * k * 2);
            cudaMalloc(&a16, (size_t) rows * k * 2);
            cudaMalloc(&w16, (size_t) n * k * 2);
            const double tc = time([&] { G::gemm_rows_f32(d.m, xd, k, rows, y1, n, pre, s); }, 5);
            const double dq = time([&] { G::reconstruct_inner_rows(d.m, w16, s); }, 5);
            const float one = 1.f, zero = 0.f;
            // y2 (rows x n, row-major) = a16 (rows x k) W' : column-major y2^T (n x rows) = W'^T (n x k) a16^T (k x rows);
            // w16 is [n][k] (dst[c][r] = W'[r][c]), so W'^T column-major is w16 with ld k, transposed
            const auto gemm = [&] {
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w16, CUDA_R_16F, k, a16, CUDA_R_16F, k, &zero,
                             y2, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            const double rot_in = time([&] { G::rows_rot_f16(xd, k, nullptr, rows, k, d.m.suh, a16, s); }, 5);
            const double rot = rot_in + time([&] { G::rows_rot_out(y2, n, rows, n, d.m.svh, s); }, 5);
            const double cb = time(gemm, 5);
            // one full pass for the comparison
            G::reconstruct_inner_rows(d.m, w16, s);
            G::rows_rot_f16(xd, k, nullptr, rows, k, d.m.suh, a16, s);
            gemm();
            G::rows_rot_out(y2, n, rows, n, d.m.svh, s);
            G::gemm_rows_f32(d.m, xd, k, rows, y1, n, pre, s);
            cudaStreamSynchronize(s);
            const auto g1 = host(y1, (size_t) rows * n), g2 = host(y2, (size_t) rows * n);
            double num = 0, den = 0;
            for (size_t i = 0; i < g1.size(); ++i) {
                num += (double) (g1[i] - g2[i]) * (g1[i] - g2[i]);
                den += (double) g1[i] * g1[i];
            }
            // the full weight (Hadamards in it) as FP16 rows, the activations as FP16: one plain GEMM, no rotations
            const double fdq = time([&] { G::reconstruct_rows(dt.m, w16, false, s); }, 5);
            const double xf = time([&] { G::rows_f16(xd, k, nullptr, rows, k, a16, s); }, 5);
            G::reconstruct_rows(dt.m, w16, false, s);
            G::rows_f16(xd, k, nullptr, rows, k, a16, s);
            gemm();
            cudaStreamSynchronize(s);
            const auto g3 = host(y2, (size_t) rows * n);
            double num3 = 0;
            for (size_t i = 0; i < g1.size(); ++i) num3 += (double) (g1[i] - g3[i]) * (g1[i] - g3[i]);
            if (!(den > 0)) std::printf("(tc output all zero)\n");
            const double flop = 2.0 * rows * k * n, sum = dq + rot + cb;
            std::printf("%-5.1f %6d %6d | %9.1f %8.1f | %8.1f %4.0f+%5.0f %8.1f %8.1f | %7.1f %9.2e | %8.1f %8.1f %8.1f %9.2e\n", K2 / 2.0, k, n, tc,
                        flop / tc / 1e6, dq, rot_in, rot - rot_in, cb, sum, flop / cb / 1e6, std::sqrt(num / std::max(den, 1e-30)), fdq, xf, fdq + xf + cb,
                        std::sqrt(num3 / std::max(den, 1e-30)));
            for (void* p : {(void*) xd, (void*) y1, (void*) y2, (void*) pre, (void*) a16, (void*) w16}) cudaFree(p);
        }
    cublasDestroy(blas);
}

// --bench-experts: decode once + batched cuBLAS for a prompt batch's routed experts (64 experts, gate and up 2048 -> 512,
// down 512 -> 2048), us for all 64: the decode (each expert's three matrices to FP16), the rotations (one call over
// every row: what a kernel over all experts would cost), the three strided-batched FP16 GEMMs (F32 accumulation).
// Compare with --bench's set_gate_up + set_down at the same rows.
void bench_experts(cudaStream_t s) {
    constexpr int E = 64;
    cublasHandle_t blas;
    cublasCreate(&blas);
    cublasSetStream(blas, s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const auto time = [&](auto&& f, int reps) {
        std::vector<float> t;
        for (int r = 0; r < 6; ++r) {
            cudaEventRecord(e0, s);
            for (int i = 0; i < reps; ++i) f();
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            if (r > 0) t.push_back(ms * 1000.f / reps);
        }
        std::sort(t.begin(), t.end());
        return (double) t[t.size() / 2];
    };
    std::printf("%-5s %5s | %8s %8s %8s %8s %8s | %8s\n", "bits", "rows", "decode", "rot", "gemm gu", "gemm d", "sum",
                "Tw*r/s");
    for (int K2 : {7, 8}) {
        std::vector<DMat*> g, u, dn;
        for (int e = 0; e < E; ++e) {
            for (auto [v, k, n, sd] : {std::tuple{&g, kEmbd, kFf, 1}, std::tuple{&u, kEmbd, kFf, 2}, std::tuple{&dn, kFf, kEmbd, 3}}) {
                HMat h = make(k, n, K2, 7000u + (uint64_t) e * 8 + sd);
                std::vector<uint32_t> b(h.tr.size());
                G::to_bands(h.tr.data(), k, n, K2, b.data());
                h.tr = b;
                v->push_back(new DMat(h));
                v->back()->m.bands = true;
            }
        }
        uint16_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
        const size_t mw = (size_t) kEmbd * kFf;
        cudaMalloc(&wg, E * mw * 2);
        cudaMalloc(&wu, E * mw * 2);
        cudaMalloc(&wd, E * mw * 2);
        const double dq = time([&] {
            for (int e = 0; e < E; ++e) {
                G::reconstruct_inner_rows(g[e]->m, wg + e * mw, s);
                G::reconstruct_inner_rows(u[e]->m, wu + e * mw, s);
                G::reconstruct_inner_rows(dn[e]->m, wd + e * mw, s);
            }
        }, 3);
        for (int R : {64, 128, 256, 512}) {
            const size_t rows = (size_t) E * R;
            float *x = nullptr, *yg = nullptr, *yu = nullptr, *yd = nullptr;
            uint16_t *ag = nullptr, *au = nullptr, *ah = nullptr;
            cudaMalloc(&x, rows * kEmbd * 4);
            cudaMemset(x, 0, rows * kEmbd * 4);
            cudaMalloc(&yg, rows * kFf * 4);
            cudaMalloc(&yu, rows * kFf * 4);
            cudaMalloc(&yd, rows * kEmbd * 4);
            cudaMalloc(&ag, rows * kEmbd * 2);
            cudaMalloc(&au, rows * kEmbd * 2);
            cudaMalloc(&ah, rows * kFf * 2);
            // gate's and up's input rotations, their output rotations, h's input rotation for down, down's output's
            const double rot = time([&] {
                G::rows_rot_f16(x, kEmbd, nullptr, (int) rows, kEmbd, g[0]->m.suh, ag, s);
                G::rows_rot_f16(x, kEmbd, nullptr, (int) rows, kEmbd, u[0]->m.suh, au, s);
                G::rows_rot_out(yg, kFf, (int) rows, kFf, g[0]->m.svh, s);
                G::rows_rot_out(yu, kFf, (int) rows, kFf, u[0]->m.svh, s);
                G::rows_rot_f16(yg, kFf, nullptr, (int) rows, kFf, dn[0]->m.suh, ah, s);
                G::rows_rot_out(yd, kEmbd, (int) rows, kEmbd, dn[0]->m.svh, s);
            }, 3);
            const float one = 1.f, zero = 0.f;
            const auto gemm = [&](const uint16_t* w, const uint16_t* a, float* y, int k, int n) {
                cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, R, k, &one, w, CUDA_R_16F, k, (long long) mw, a,
                                           CUDA_R_16F, k, (long long) R * k, &zero, y, CUDA_R_32F, n, (long long) R * n, E,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            const double tgu = time([&] { gemm(wg, ag, yg, kEmbd, kFf); gemm(wu, au, yu, kEmbd, kFf); }, 3);
            const double td = time([&] { gemm(wd, ah, yd, kFf, kEmbd); }, 3);
            const double sum = dq + rot + tgu + td;
            std::printf("%-5.1f %5d | %8.1f %8.1f %8.1f %8.1f %8.1f | %8.2f\n", K2 / 2.0, R, dq, rot, tgu, td, sum,
                        3.0 * rows * mw / sum / 1e6);
            for (void* p : {(void*) x, (void*) yg, (void*) yu, (void*) yd, (void*) ag, (void*) au, (void*) ah}) cudaFree(p);
        }
        for (auto* v : {&g, &u, &dn})
            for (DMat* m : *v) delete m;
        for (void* p : {(void*) wg, (void*) wu, (void*) wd}) cudaFree(p);
    }
    cublasDestroy(blas);
}

// --bench-experts-pipe: a prompt read's routed experts on the decode-once path, expert-major, as a pipeline: sets of 64
// experts (gate and up 2048 -> 512, down 512 -> 2048) decoded with their Hadamards in (reconstruct_rows, FP16) on a
// second stream into one of two buffers while cuBLAS runs the previous set's three strided-batched GEMMs (FP16 in, F32
// accumulation) on the first.  us a set: the decode alone, the GEMMs alone, both on one stream, and the pipeline (wall
// over NS sets / NS).  The swiglu and the scatter-add are not in it (elementwise, rows x 1024 and rows x 2048).
void bench_experts_pipe(cudaStream_t s) {
    constexpr int E = 64, NS = 8;
    cudaStream_t s2;
    cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    cublasHandle_t blas;
    cublasCreate(&blas);
    cublasSetStream(blas, s);
    cudaEvent_t e0, e1, dec[NS], use[NS];
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < NS; ++i) {
        cudaEventCreateWithFlags(&dec[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&use[i], cudaEventDisableTiming);
    }
    const auto time = [&](auto&& f) {
        std::vector<float> t;
        for (int r = 0; r < 5; ++r) {
            cudaDeviceSynchronize();
            cudaEventRecord(e0, s);
            f();
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            if (r > 0) t.push_back(ms * 1000.f);
        }
        std::sort(t.begin(), t.end());
        return (double) t[t.size() / 2];
    };
    std::printf("%-5s %6s | %9s %9s %9s %9s | %10s %8s\n", "bits", "rows/e", "decode", "gemms", "serial", "pipeline",
                "overlap", "Tw*r/s");
    for (int K2 : {7, 8}) {
        std::vector<DMat*> g, u, dn;
        for (int e = 0; e < E; ++e)
            for (auto [v, k, n, sd] : {std::tuple{&g, kEmbd, kFf, 1}, std::tuple{&u, kEmbd, kFf, 2}, std::tuple{&dn, kFf, kEmbd, 3}})
                v->push_back(new DMat(make(k, n, K2, 9000u + (uint64_t) e * 8 + sd)));   // exllamav3 tile order
        const size_t mw = (size_t) kEmbd * kFf;
        uint16_t* wb[2][3];
        for (auto& b : wb)
            for (auto& m : b) cudaMalloc(&m, E * mw * 2);
        const auto decode = [&](int b, cudaStream_t st) {
            for (int e = 0; e < E; ++e) {
                G::reconstruct_rows(g[e]->m, wb[b][0] + e * mw, false, st);
                G::reconstruct_rows(u[e]->m, wb[b][1] + e * mw, false, st);
                G::reconstruct_rows(dn[e]->m, wb[b][2] + e * mw, false, st);
            }
        };
        for (int R : {64, 128, 256, 512}) {
            const size_t rows = (size_t) E * R;
            uint16_t *a = nullptr, *ah = nullptr;
            float *yg = nullptr, *yu = nullptr, *yd = nullptr;
            cudaMalloc(&a, rows * kEmbd * 2);
            cudaMalloc(&ah, rows * kFf * 2);
            cudaMemset(a, 0, rows * kEmbd * 2);
            cudaMemset(ah, 0, rows * kFf * 2);
            cudaMalloc(&yg, rows * kFf * 4);
            cudaMalloc(&yu, rows * kFf * 4);
            cudaMalloc(&yd, rows * kEmbd * 4);
            const float one = 1.f, zero = 0.f;
            const auto gemm = [&](const uint16_t* w, const uint16_t* x, float* y, int k, int n) {
                cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, R, k, &one, w, CUDA_R_16F, k, (long long) mw, x,
                                           CUDA_R_16F, k, (long long) R * k, &zero, y, CUDA_R_32F, n, (long long) R * n, E,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            const auto gemms = [&](int b) {
                gemm(wb[b][0], a, yg, kEmbd, kFf);
                gemm(wb[b][1], a, yu, kEmbd, kFf);
                gemm(wb[b][2], ah, yd, kFf, kEmbd);
            };
            const double td = time([&] { for (int i = 0; i < NS; ++i) decode(i & 1, s); }) / NS;
            const double tg = time([&] { for (int i = 0; i < NS; ++i) gemms(i & 1); }) / NS;
            const double ts = time([&] { for (int i = 0; i < NS; ++i) { decode(i & 1, s); gemms(i & 1); } }) / NS;
            const double tp = time([&] {
                cudaEventRecord(e0, s);   // s2 starts with s
                cudaStreamWaitEvent(s2, e0, 0);
                for (int i = 0; i < NS; ++i) {
                    if (i >= 2) cudaStreamWaitEvent(s2, use[i - 2], 0);   // its buffer's previous set is done
                    decode(i & 1, s2);
                    cudaEventRecord(dec[i], s2);
                }
                for (int i = 0; i < NS; ++i) {
                    cudaStreamWaitEvent(s, dec[i], 0);
                    gemms(i & 1);
                    cudaEventRecord(use[i], s);
                }
            }) / NS;
            std::printf("%-5.1f %6d | %9.1f %9.1f %9.1f %9.1f | %9.0f%% %8.2f\n", K2 / 2.0, R, td, tg, ts, tp,
                        100.0 * (ts - tp) / std::min(td, tg), 3.0 * rows * mw / tp / 1e6);
            for (void* p : {(void*) a, (void*) ah, (void*) yg, (void*) yu, (void*) yd}) cudaFree(p);
        }
        for (auto* v : {&g, &u, &dn})
            for (DMat* m : *v) delete m;
        for (auto& b : wb)
            for (auto& m : b) cudaFree(m);
    }
    for (int i = 0; i < NS; ++i) {
        cudaEventDestroy(dec[i]);
        cudaEventDestroy(use[i]);
    }
    cublasDestroy(blas);
    cudaStreamDestroy(s2);
}

// --bench: set_gate_up / set_down at Qwen4's widths, 64 experts of random trellis words (decode time does not depend on
// them), rows per expert 16 / 64 / 256 / 1024 sorted by expert; median of 9 launches (cudaEvent), us and the rate in
// weight-rows a second (Tw*r/s: weights times rows an expert, over time).  Also FNV hashes of the outputs at one
// shape per rate (a reference for kernel changes).
// EXL3_BENCH_OVERLAP=MB: a stand-in for a prompt pack's HC / norm passes (y = x * a + y over MB of floats: read two,
// write one, bandwidth-bound) beside the expert set on a second stream
__global__ void stream_fma_kernel(const float* __restrict__ x, float* __restrict__ y, size_t n, float a) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        y[i] = fmaf(x[i], a, y[i]);
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
void bench_set(cudaStream_t s) {
    constexpr int E = 64;   // (the most experts a case takes)
    std::printf("%-6s %4s %6s %10s %10s %10s %10s  %s\n", "bits", "exp", "rows/e", "gate_up us", "Tw*r/s", "down us", "Tw*r/s",
                "hash(h, y) at 70 rows/e");
    for (int K2 : {3, 4, 6, 7, 8}) {
        const size_t gu = G::gguf_bytes(kEmbd, kFf, K2), dn = G::gguf_bytes(kFf, kEmbd, K2), slot = 2 * gu + dn;
        std::vector<uint8_t> blob(slot * E);
        std::mt19937_64 r(99u + K2);
        for (auto& b : blob) b = (uint8_t) r();
        for (int e = 0; e < E; ++e)   // suh / svh: small halves (random bytes would be NaN / huge)
            for (int m = 0; m < 3; ++m) {
                const int k = m < 2 ? kEmbd : kFf, n = m < 2 ? kFf : kEmbd;
                uint16_t* p = (uint16_t*) &blob[e * slot + m * gu + G::trellis_bytes(k, n, K2)];
                for (int i = 0; i < k + n; ++i) p[i] = f16_from_f32((r() & 1 ? -1.f : 1.f) * (m < 2 && i < k ? 0.02f : 1.f) * (0.5f + (r() % 1000) / 1000.f));
            }
        for (int e = 0; e < E; ++e)   // the random words as exllamav3's row-major tiles, put in the GGUF form's bands
            for (int m = 0; m < 3; ++m) {
                const int k = m < 2 ? kEmbd : kFf, n = m < 2 ? kFf : kEmbd;
                uint32_t* t = (uint32_t*) &blob[e * slot + m * gu];
                const std::vector<uint32_t> rows(t, t + G::trellis_bytes(k, n, K2) / 4);
                G::to_bands(rows.data(), k, n, K2, t);
            }
        uint8_t* bd = dev(blob);
        G::SetArgs a;
        a.wbase = bd;
        a.stride = slot;
        a.lay.cb = 2;
        for (int m = 0; m < 3; ++m) {
            const int k = m < 2 ? kEmbd : kFf, n = m < 2 ? kFf : kEmbd;
            a.lay.K2[m] = K2;
            a.lay.trellis[m] = m * gu;
            a.lay.suh[m] = m * gu + G::trellis_bytes(k, n, K2);
            a.lay.svh[m] = a.lay.suh[m] + 2 * (size_t) k;
        }
        a.n_exp = E;
        a.n_embd = kEmbd;
        a.n_ff = kFf;
        a.limit = 1e9f;
        if (const char* f = std::getenv("EXL3_BENCH_BM")) a.bm = std::atoi(f);   // rows a block (0: the launcher's)
        if (const char* f = std::getenv("EXL3_BENCH_SPLIT")) a.split = std::atoi(f);   // gate / up apart (-1 auto)
        // (experts, rows each): staged rounds of the engine (few experts, few rows), then cached sets
        std::vector<std::array<int, 2>> cases = {{4, 4}, {8, 16}, {8, 32}, {64, 16}, {64, 64}, {64, 256}, {64, 1024}, {64, 70}};
        if (const char* f = std::getenv("EXL3_BENCH_ROWS")) {   // rows an expert, comma-separated (64 experts each)
            cases.clear();
            for (const char* q = f; *q;) {
                cases.push_back({64, std::atoi(q)});
                while (*q && *q != ',') ++q;
                if (*q) ++q;
            }
        }
        for (const auto& cs : cases) {
            const int ne = cs[0], per = cs[1];
            a.n_exp = ne;
            const int R = per * ne, T = std::max(per, 64);
            std::vector<int> bounds, idx, oidx;
            for (int e = 0; e <= ne; ++e) bounds.push_back(e * per);
            for (int i = 0; i < R; ++i) idx.push_back((i * 7 + 3) % T);
            for (int i = 0; i < R; ++i) oidx.push_back(i);
            std::vector<float> xs((size_t) T * kEmbd);
            for (int t = 0; t < T; ++t) {
                const auto x = act(kEmbd, 500 + t);
                std::copy(x.begin(), x.end(), xs.begin() + (size_t) t * kEmbd);
            }
            int *bdd = dev(bounds), *idd = dev(idx), *odd = dev(oidx);
            float* xd = dev(xs);
            uint16_t* h16 = nullptr;
            float* y = nullptr;
            cudaMalloc(&h16, (size_t) R * kFf * 2);
            cudaMalloc(&y, (size_t) R * kEmbd * 4);
            float* gu32 = nullptr;
            cudaMalloc(&gu32, (size_t) R * 2 * kFf * 4);
            a.gu32 = gu32;
            a.rows = R;
            a.dbase = std::getenv("EXL3_BENCH_NOPRE") ? nullptr : bd;
            a.dstride = slot;
            a.down_pre = a.dbase != nullptr;
            uint16_t *xa = nullptr, *xa2 = nullptr;
            cudaMalloc(&xa, (size_t) R * kEmbd * 2);
            cudaMalloc(&xa2, (size_t) R * kEmbd * 2);
            a.xa = std::getenv("EXL3_BENCH_NOPRE") ? nullptr : xa;
            a.xa2 = a.xa ? xa2 : nullptr;
            a.bounds = bdd;
            a.row0 = 0;
            a.max_rows = per;
            a.out_idx = odd;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            const auto time = [&](auto&& f) {
                std::vector<float> t;
                for (int i = 0; i < 10; ++i) {
                    cudaEventRecord(e0, s);
                    f();
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (i > 0) t.push_back(ms * 1000.f);
                }
                std::sort(t.begin(), t.end());
                return (double) t[t.size() / 2];
            };
            const double tg = time([&] { G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, s); });
            const double td = time([&] { G::set_down(a, h16, kFf, y, kEmbd, s); });
            if (const char* ov = std::getenv("EXL3_BENCH_OVERLAP")) {
                // the expert set (gate_up then down) on s; on s2 the stand-in, or (EXL3_BENCH_OVERLAP_TC=1) a second
                // expert set of its own buffers, for tensor work beside tensor work; alone, then both at once
                const size_t nf = (size_t) std::atof(ov) * (1u << 20) / 4;
                const bool tc2 = std::getenv("EXL3_BENCH_OVERLAP_TC") != nullptr;
                cudaStream_t s2;
                cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
                float *fx = nullptr, *fy = nullptr, *y2 = nullptr, *gu2 = nullptr;
                uint16_t* h2 = nullptr;
                cudaMalloc(&fx, nf * 4);
                cudaMalloc(&fy, nf * 4);
                cudaMemset(fx, 0, nf * 4);
                cudaMemset(fy, 0, nf * 4);
                cudaMalloc(&h2, (size_t) R * kFf * 2);
                cudaMalloc(&y2, (size_t) R * kEmbd * 4);
                cudaMalloc(&gu2, (size_t) R * 2 * kFf * 4);
                G::SetArgs a2 = a;
                a2.gu32 = gu2;
                const auto ex = [&](cudaStream_t st) {
                    G::set_gate_up(a, xd, kEmbd, idd, h16, kFf, st);
                    G::set_down(a, h16, kFf, y, kEmbd, st);
                };
                const auto other = [&](cudaStream_t st) {
                    if (tc2) {
                        G::set_gate_up(a2, xd, kEmbd, idd, h2, kFf, st);
                        G::set_down(a2, h2, kFf, y2, kEmbd, st);
                    } else {
                        stream_fma_kernel<<<46 * 8, 256, 0, st>>>(fx, fy, nf, 0.5f);
                    }
                };
                cudaEvent_t f0, f1;
                cudaEventCreate(&f0);
                cudaEventCreate(&f1);
                const auto both = [&] {   // s2 starts with s, s waits for s2's end
                    cudaEventRecord(f0, s);
                    cudaStreamWaitEvent(s2, f0, 0);
                    other(s2);
                    ex(s);
                    cudaEventRecord(f1, s2);
                    cudaStreamWaitEvent(s, f1, 0);
                };
                const double t_ex = time([&] { ex(s); }), t_ot = time([&] { other(s); }), t_both = time(both);
                std::printf("   overlap %s: experts %.1f us, other %.1f us, serial %.1f, both on two streams %.1f us "
                            "(%.0f%% of serial)\n", tc2 ? "tc+tc" : "tc+bw", t_ex, t_ot, t_ex + t_ot, t_both,
                            100.0 * t_both / (t_ex + t_ot));
                cudaEventDestroy(f0);
                cudaEventDestroy(f1);
                for (void* p : {(void*) fx, (void*) fy, (void*) h2, (void*) y2, (void*) gu2}) cudaFree(p);
                cudaStreamDestroy(s2);
            }
            const double w = (double) kEmbd * kFf * ne * per;
            if (per == 70 && ne == 64) {
                const auto hh = host(h16, (size_t) R * kFf);
                const auto yh = host(y, (size_t) R * kEmbd);
                std::printf("%-6.1f %4d %6d %10.1f %10.2f %10.1f %10.2f  %016llx %016llx\n", K2 / 2.0, ne, per, tg,
                            2 * w / tg / 1e6, td, w / td / 1e6, (unsigned long long) fnv(hh.data(), hh.size() * 2),
                            (unsigned long long) fnv(yh.data(), yh.size() * 4));
            } else {
                std::printf("%-6.1f %4d %6d %10.1f %10.2f %10.1f %10.2f\n", K2 / 2.0, ne, per, tg, 2 * w / tg / 1e6, td,
                            w / td / 1e6);
            }
            if (cudaGetLastError() != cudaSuccess || G::launch_errors() != 0) check(false, "bench launches");
            for (void* p : {(void*) bdd, (void*) idd, (void*) odd, (void*) xd, (void*) h16, (void*) y, (void*) gu32,
                            (void*) xa, (void*) xa2})
                cudaFree(p);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(bd);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench-experts") {
        cudaStream_t s;
        cudaStreamCreate(&s);
        bench_experts(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-experts-pipe") {
        cudaStream_t s;
        cudaStreamCreate(&s);
        bench_experts_pipe(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-dense") {
        cudaStream_t s;
        cudaStreamCreate(&s);
        bench_dense(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-mv") {
        cudaStream_t s;
        cudaStreamCreate(&s);
        bench_mv(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        cudaStream_t s;
        cudaStreamCreate(&s);
        G::prepare(s);
        bench_set(s);
        return g_fail ? 1 : 0;
    }
    std::printf("exl3_test: CPU tier %d, X1 tier %d\n", C::exl3_cpu_tier(), C::exl3_cpu_x1_tier());
    for (int K2 : kRates) cpu_part(K2);
    for (int K2 : {10, 12}) cpu_part(K2);   // 5 and 6 bits: the X1 group funnel at 5, p2's masked permutes
    for (int K2 : kHiHalf) cpu_part(K2);
    for (int K2 : {14, 16}) cpu_part(K2);   // 7 and 8 bits: X1's pairs of rows a funnel past 5 bits, p3's words
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("exl3_test: no GPU, GPU part skipped\n");
    } else {
        cudaStream_t s;
        cudaStreamCreate(&s);
        G::prepare(s);
        for (int K2 : kRates) {
            gpu_mv(K2, s);
            gpu_experts(K2, s);
            if (G::mv_ids_ok()) gpu_ids(K2, s);
            gpu_set(K2, s);
        }
        if (G::mv_ids_ok()) {
            gpu_ids_rates(s, 1);   // (grouped: every expert one entry, the ring body)
            gpu_ids_rates(s, 3);
            gpu_ids_rates(s, 12);
        }
        if (G::mv_ids_ok())   // (gate|up past ids_gemv's k: block_gemv's body)
            for (int K2 : {7, 10}) gpu_ids(K2, s, 4096, 512);
        gpu_set_rates(s);
        for (int K2 : {10, 12}) gpu_mv(K2, s);   // 5 and 6 bits: dense matrices (a quant's attention and the like)
        for (int K2 : kHiHalf) {   // 4.5 .. 7.5 bits: the four-window funnel at 4.5, pairs of windows from 5.5
            gpu_mv(K2, s);
            gpu_experts(K2, s);
            if (G::mv_ids_ok()) gpu_ids(K2, s);
            gpu_set(K2, s);
        }
        cudaStreamDestroy(s);
    }
    std::printf("exl3_test: %s (%d failed)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
