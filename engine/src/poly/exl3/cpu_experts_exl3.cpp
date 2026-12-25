// exl3/cpu_experts_exl3.cpp - cpu_experts() for EXL3 experts (exl3.hpp's GGUF form, types 200 + K2):
// X1 numerics (exl3_cpu.hpp) - each use's activation rotated by the matrix's suh and H, as int16
// with a scale per 128 inputs; exact int32 products with the trellis byte sums; one F32 FMA per 64 inputs a column -
// then the codebook's affine form, H and svh per 128 outputs.  Every CPU tier gives the same bits.
//
// An EXL3 matrix is computed by bands of 128 outputs (its output rotation's block), not by rows: a task here is one
// expert's band for all the uses of it, its tiles decoded once for them (up to kExl3CpuMaxN a pass).  The GGUF form
// keeps a band's tiles together (exl3_format.hpp: band-major), so a task streams one contiguous run of bytes.
#include "../cpu_experts.hpp"

#include "exl3_cpu.hpp"
#include "exl3_format.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::poly {

namespace C = strata::kernels::cpu;
namespace X = strata::kernels::exl3;

namespace {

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

// band c0 / 128 of m as a k x 128 matrix (the GGUF form's band-major trellis: exl3_format.hpp), its acc at acc + c0
C::Exl3Part band_of(const C::Exl3Part& m, int c0) {
    C::Exl3Part b = m;
    b.trellis = m.trellis + (size_t) (c0 / 128) * X::band_words(m.k, m.K2);
    b.n = 128;
    b.svh = m.svh + c0;
    return b;
}
// the uses of one expert a kernel call takes at most (its pointer arrays on the stack; more in passes, each use's
// arithmetic its own)
constexpr int kRunMax = 64;

}  // namespace

bool cpu_experts_exl3_ok(int gu_type, int u_type, int d_type, int n_embd, int n_ff, std::string& err) {
    if (!X::gguf_type(gu_type) || !X::gguf_type(u_type) || !X::gguf_type(d_type)) {
        err = "EXL3 experts need gate, up and down all EXL3 (types " + std::to_string(gu_type) + ", " +
              std::to_string(u_type) + ", " + std::to_string(d_type) + ")";
        return false;
    }
    if (n_embd % 128 || n_ff % 128 || 2 * (n_embd + n_ff) > (int64_t) n_embd * n_ff / 128) {
        err = "EXL3 experts of " + std::to_string(n_embd) + " x " + std::to_string(n_ff) + " are not covered";
        return false;
    }
    return true;
}

void cpu_experts_exl3(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type,
                      int d_type, int n_embd, int n_ff, const float* x, float limit, float* out,
                      const std::function<void()>* meanwhile, const uint8_t* late,
                      const std::function<void(int)>* wait) {
    const int kg = X::gguf_K2(gu_type), ku = X::gguf_K2(u_type), kd = X::gguf_K2(d_type);
    const int b_gu = n_ff / 128, b_d = n_embd / 128;

    // per use: the gate's and the up's activations (each matrix rotates its input with its own suh), then h's for down
    static thread_local std::vector<int16_t> qg, qu, qd;
    static thread_local std::vector<float> sg, su, sd, xg, xu, xd, acc, h, d;
    static thread_local std::vector<int> by, run, order;
    qg.resize((size_t) n * n_embd);
    qu.resize((size_t) n * n_embd);
    qd.resize((size_t) n * n_ff);
    sg.resize((size_t) n * n_embd / 128);
    su.resize((size_t) n * n_embd / 128);
    sd.resize((size_t) n * n_ff / 128);
    xg.resize((size_t) n);
    xu.resize((size_t) n);
    xd.resize((size_t) n);
    acc.resize((size_t) n * std::max(2 * n_ff, n_embd));
    h.resize((size_t) n * n_ff);
    d.resize((size_t) n * n_embd);

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run); the late
    // experts' runs last, so their reads go on meanwhile (cpu_experts' order)
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    int16_t *qgp = qg.data(), *qup = qu.data(), *qdp = qd.data();
    // (the workers reach these through the pointers: a thread_local named in their code would be their own)
    float *sgp = sg.data(), *sup = su.data(), *sdp = sd.data(), *accp = acc.data(), *hp = h.data(), *dp = d.data();
    float *xgp = xg.data(), *xup = xu.data(), *xdp = xd.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();

    // One pass of tasks (Workers hands them out in order, so a task waits only on earlier ones, taken already):
    //   gate and up - one matrix's band of 128 outputs of one expert, for all its uses.  They go band by band across
    //     the runs (early runs first, the late ones' last), so the first few tasks are each a different run's and
    //     quantize their own activations rather than wait for another's (a use's rows depend on its expert's suh; a
    //     late expert's bytes are read only after its wait).  The second of a band's two tasks to finish turns both
    //     into the clamped swiglu; the one that finishes a run's last band quantizes its h for down.
    //   down - one expert's band of 128 outputs, runs in the order their gate and up began, after the run's h is in.
    //     The last of a band's n_run tasks to finish adds the band's outputs up, each row's uses in their order.
    // Whichever thread does a step, its arithmetic is the same: the bits do not depend on the schedule.
    static thread_local std::vector<std::atomic<int>> quantized, halves, banded, downq, summed;
    const auto counters = [](std::vector<std::atomic<int>>& v, size_t size) {
        if (v.size() < size) v = std::vector<std::atomic<int>>(size);
        for (size_t i = 0; i < size; ++i) v[i].store(0, std::memory_order_relaxed);
        return v.data();
    };
    std::atomic<int>* qdone = counters(quantized, (size_t) 2 * n_run);   // a run's gate (2 u) and up (2 u + 1)
    std::atomic<int>* hdone = counters(halves, (size_t) n_run * b_gu);
    std::atomic<int>* bdone = counters(banded, (size_t) n_run);
    std::atomic<int>* ddone = counters(downq, (size_t) n_run);
    std::atomic<int>* sdone = counters(summed, (size_t) b_d);
    if (n_run == 0) {   // no uses: rows of zeros (the sums' step never comes), meanwhile still run
        std::fill(out, out + (size_t) rows * n_embd, 0.f);
        if (meanwhile) (*meanwhile)();
        return;
    }
    int n_early = n_run;
    if (late)
        while (n_early > 0 && late[byp[runp[orderp[n_early - 1]]]]) --n_early;
    const int per = 2 * b_gu;   // gate / up band tasks a run
    const int first = meanwhile ? 1 : 0, n_band = n_run * per;
    // A lone run's tail: its last band tasks, past the last whole round of the threads, are each cut in pc pieces of
    // columns (multiples of 16; a column's sums do not depend on which piece takes it, exl3_cpu_x1_acc_n), so the last
    // round keeps every thread busy instead of leaving most of them idle for a whole band.  With more runs the earlier
    // runs' down tasks fill that round, and narrow pieces only cost the kernel more a column, so they are cut only when
    // there is one.  pc: the shortest last round.
    const int n_th = workers.threads(), tail = n_run == 1 ? n_band % n_th : 0;
    int pc = 1;
    if (tail > 0) {
        int best = 8;   // the last round in units of 16 columns: a whole band uncut
        for (int q = 2; q <= 8; ++q) {
            const int len = (tail * q + n_th - 1) / n_th * ((8 + q - 1) / q);
            if (len < best) best = len, pc = q;
        }
    }
    const int n_whole = n_band - (pc > 1 ? tail : 0), n_gu = n_whole + (n_band - n_whole) * pc;
    // a band task's place in the order (u's place among the runs, as below), and the tasks a band's gate and up make
    static thread_local std::vector<int> place;
    place.resize((size_t) n_run);
    for (int i = 0; i < n_run; ++i) place[(size_t) orderp[i]] = i;
    const int* placep = place.data();
    const auto band_task = [&](int u, int v) {
        const int k = placep[u];
        return k < n_early ? v * n_early + k : n_early * per + v * (n_run - n_early) + (k - n_early);
    };
    const auto band_tasks = [&](int u, int band) {
        return (band_task(u, 2 * band) >= n_whole ? pc : 1) + (band_task(u, 2 * band + 1) >= n_whole ? pc : 1);
    };
    workers.run(first + n_gu + n_run * b_d, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        if (t >= n_gu) {   // down
            t -= n_gu;
            const int u = orderp[t / b_d], i0 = runp[u], i1 = runp[u + 1], c0 = (t % b_d) * 128, m = i1 - i0;
            const C::Exl3Part md = part_of(experts[byp[i0]].down, n_ff, n_embd, experts[byp[i0]].d_k2 ? experts[byp[i0]].d_k2 : kd);
            while (ddone[u].load(std::memory_order_acquire) == 0) {
            }
            const int16_t* qa[kRunMax];
            const float* sa[kRunMax];
            float* aa[kRunMax];
            for (int i = 0; i < m; i += kRunMax) {
                const int c = std::min(kRunMax, m - i);
                for (int k = 0; k < c; ++k) {
                    const int j = byp[i0 + i + k];
                    qa[k] = qdp + (size_t) j * n_ff;
                    sa[k] = sdp + (size_t) j * (n_ff / 128);
                    aa[k] = accp + (size_t) j * std::max(2 * n_ff, n_embd) + c0;
                }
                C::exl3_cpu_x1_acc_n(band_of(md, c0), qa, sa, c, 0, n_ff / 16, 0, 128, aa);
            }
            for (int k = 0; k < m; ++k) {
                const int j = byp[i0 + k];
                C::exl3_cpu_band_out(md, accp + (size_t) j * std::max(2 * n_ff, n_embd) + c0, xdp[j], c0,
                                     dp + (size_t) j * n_embd + c0);
            }
            if (sdone[t % b_d].fetch_add(1, std::memory_order_acq_rel) != n_run - 1) return;
            // the band's last: the weighted sum of a row's uses in their order (cpu_experts': experts[] is by row)
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float* o = out + (size_t) row * n_embd + c0;
                for (int q = 0; q < 128; ++q) o[q] = 0.f;
                for (; j < n && experts[j].row == row; ++j)
                    for (int q = 0; q < 128; ++q) o[q] += experts[j].weight * dp[(size_t) j * n_embd + c0 + q];
            }
            return;
        }
        int u, v;   // the run and its task (band v / 2, gate or up v % 2), and the columns of the band it takes
        int pc0 = 0, pc1 = 128;
        if (t >= n_whole) {   // a tail piece
            const int piece = (t - n_whole) % pc;
            pc0 = 16 * (piece * 8 / pc);
            pc1 = 16 * ((piece + 1) * 8 / pc);
            t = n_whole + (t - n_whole) / pc;
        }
        if (t < n_early * per) {
            u = orderp[t % n_early];
            v = t / n_early;
        } else {
            t -= n_early * per;
            u = orderp[n_early + t % (n_run - n_early)];
            v = t / (n_run - n_early);
        }
        const int i0 = runp[u], i1 = runp[u + 1], c0 = (v / 2) * 128, mat = v % 2, m = i1 - i0;
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const C::Exl3Part mg = part_of(e.gate, n_embd, n_ff, e.gu_k2 ? e.gu_k2 : kg),
                         mu = part_of(e.up, n_embd, n_ff, e.gu_k2 ? e.gu_k2 : ku);
        // the run's quantization of this matrix's activations: its first task does it, the others wait (a few us);
        // the gate's and the up's apart, so a run's first two tasks quantize side by side
        std::atomic<int>& qd = qdone[2 * u + mat];
        int expect = 0;
        if (qd.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) {
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                const float* xr = x + (size_t) experts[j].row * n_embd;
                if (mat)
                    xup[j] = C::exl3_cpu_quantize(mu, xr, qup + (size_t) j * n_embd, sup + (size_t) j * (n_embd / 128));
                else
                    xgp[j] = C::exl3_cpu_quantize(mg, xr, qgp + (size_t) j * n_embd, sgp + (size_t) j * (n_embd / 128));
            }
            qd.store(2, std::memory_order_release);
        } else {
            while (qd.load(std::memory_order_acquire) != 2) {
            }
        }
        const int16_t* qa[kRunMax];
        const float* sa[kRunMax];
        float* aa[kRunMax];
        for (int i = 0; i < m; i += kRunMax) {   // (a run of more uses than kRunMax: in passes, each use on its own)
            const int c = std::min(kRunMax, m - i);
            for (int k = 0; k < c; ++k) {
                const int j = byp[i0 + i + k];
                qa[k] = (mat ? qup : qgp) + (size_t) j * n_embd;
                sa[k] = (mat ? sup : sgp) + (size_t) j * (n_embd / 128);
                aa[k] = accp + (size_t) j * std::max(2 * n_ff, n_embd) + (size_t) mat * n_ff + c0;   // the band's slice
            }
            C::exl3_cpu_x1_acc_n(band_of(mat ? mu : mg, c0), qa, sa, c, 0, n_embd / 16, pc0, pc1, aa);
        }
        if (hdone[(size_t) u * b_gu + v / 2].fetch_add(1, std::memory_order_acq_rel) != band_tasks(u, v / 2) - 1) return;
        for (int k = 0; k < m; ++k) {   // both halves of the band are in (every piece): the swiglu
            const int j = byp[i0 + k];
            float gv[128], uv[128];
            const float* ag = accp + (size_t) j * std::max(2 * n_ff, n_embd);
            C::exl3_cpu_band_out(mg, ag + c0, xgp[j], c0, gv);
            C::exl3_cpu_band_out(mu, ag + n_ff + c0, xup[j], c0, uv);
            float* dst = hp + (size_t) j * n_ff + c0;
            for (int q = 0; q < 128; ++q) {
                const float g = std::min(gv[q] * e.gate_scale, limit);
                const float w = std::clamp(uv[q] * e.up_scale, -limit, limit);
                dst[q] = g / (1.f + std::exp(-g)) * w;
            }
        }
        if (bdone[u].fetch_add(1, std::memory_order_acq_rel) != b_gu - 1) return;
        // the run's last band: its h quantized through down's suh (a use's h is its own)
        const C::Exl3Part md = part_of(e.down, n_ff, n_embd, e.d_k2 ? e.d_k2 : kd);
        for (int i = i0; i < i1; ++i) {
            const int j = byp[i];
            xdp[j] = C::exl3_cpu_quantize(md, hp + (size_t) j * n_ff, qdp + (size_t) j * n_ff,
                                          sdp + (size_t) j * (n_ff / 128));
        }
        ddone[u].store(1, std::memory_order_release);
    });
}

}  // namespace strata::poly
