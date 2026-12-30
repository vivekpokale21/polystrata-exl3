// exl3/engine_exl3.cpp - the Engine's EXL3 functions (declared in fork/engine_fork.inc): per-expert rates from the
// file, the dense matrices' launches, the routed experts' launches on the card, a staging round's share of experts.

#include "exl3_experts.hpp"
#if defined(STRATA_POLY_EXL3_GPU)
#include "exl3_cpu.hpp"
#endif
#include "../engine.hpp"
#include "../dense_tc.hpp"
#include "../gguf_types.hpp"
#include "../runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly {
namespace {
size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }
}  // namespace

// EXL3 experts of their own rates (tools/exl3_experts_gguf.py: strata.exl3.rates.<tensor>, uint8 K2 an expert, the
// tensor's type the widest): each expert's rate and its place in the file; the layer's gu_bytes, u_bytes and d_bytes
// become the widest expert's (Layer::rate_gu).  A layer without the KV is left as it is.
void Engine::read_expert_rates(const Shards& g, int il, Layer& L) const {
    namespace X = strata::kernels::exl3;
    const auto rates = [&](const char* n) {
        std::vector<uint8_t> r;
        const TensorInfo* t = tensor_in(g, il, n);
        const MetaValue* m = t ? g.get("strata.exl3.rates." + t->name) : nullptr;
        if (!m) return r;
        if (m->items.size() != (size_t) n_expert_)
            throw std::runtime_error("strata.exl3.rates." + t->name + " has " + std::to_string(m->items.size()) +
                                     " rates, the layer " + std::to_string(n_expert_) + " experts");
        for (const MetaValue& v : m->items) r.push_back((uint8_t) v.u);
        return r;
    };
    std::vector<uint8_t> rg = rates("ffn_gate_exps.weight"), ru = rates("ffn_up_exps.weight"), rd = rates("ffn_down_exps.weight");
    if (rg.empty() && ru.empty() && rd.empty()) return;
    if (!exl3_experts(L.gu_type) || !exl3_experts(L.u_type) || !exl3_experts(L.d_type) || L.gu_stride != L.gu_bytes)
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: per-expert rates take separate EXL3 gate, up and down"));
    const auto fill = [&](std::vector<uint8_t> r, uint32_t type, int64_t k, int64_t n, const char* name,
                          std::vector<uint8_t>& out, std::vector<size_t>& off) {
        const int widest = X::gguf_K2((int) type);
        if (r.empty()) r.assign((size_t) n_expert_, (uint8_t) widest);
        off.assign((size_t) n_expert_ + 1, 0);
        for (size_t e = 0; e < r.size(); ++e) {
            if (!X::rate_ok(r[e]) || r[e] > widest)
                throw std::runtime_error(blk(il, name) + ": expert " + std::to_string(e) + " at K2 " +
                                         std::to_string(r[e]) + ", the tensor's type K2 " + std::to_string(widest));
            off[e + 1] = off[e] + X::gguf_bytes(k, n, r[e]);
        }
        const TensorInfo* t = tensor_in(g, il, name);   // (payload(): the widest rate's size, an upper bound)
        if (off.back() > g.payload(*t))
            throw std::runtime_error(blk(il, name) + ": its experts' rates make " + std::to_string(off.back()) +
                                     " bytes, more than the tensor's type holds (" + std::to_string(g.payload(*t)) + ")");
        out = std::move(r);
    };
    std::vector<uint8_t> ru_full;
    std::vector<size_t> off_u;
    fill(rg, L.gu_type, n_embd_, n_ff_exp_, "ffn_gate_exps.weight", L.rate_gu, L.off_gu);
    fill(ru, L.u_type, n_embd_, n_ff_exp_, "ffn_up_exps.weight", ru_full, off_u);
    fill(rd, L.d_type, n_ff_exp_, n_embd_, "ffn_down_exps.weight", L.rate_d, L.off_d);
    if (ru_full != L.rate_gu)   // (one offset table for both: an expert's gate and up the same size)
        throw std::runtime_error(blk(il, "ffn_up_exps.weight: an expert's up at another rate than its gate"));
    size_t gu = 0, d = 0;
    for (size_t e = 0; e < (size_t) n_expert_; ++e) gu = std::max(gu, L.gu_of(e)), d = std::max(d, L.d_of(e));
    L.gu_bytes = L.u_bytes = L.gu_stride = L.u_stride = gu;
    L.d_bytes = d;
    L.gu_mask = L.d_mask = 0;
    for (size_t e = 0; e < (size_t) n_expert_; ++e) L.gu_mask |= 1u << L.rate_gu[e], L.d_mask |= 1u << L.rate_d[e];
}

// x3_lin(): the parts of every matrix (to kMaxMvJobs) in one mv() launch for up to kMaxMvCols tokens at a time; a
// prompt batch of kStageRows or more through gemm_rows() (the tensor cores) on its rows made FP16 in the prompt's
// quantize buffer, as many rows at a time as it holds
bool Engine::x3_lin(const Dev* const* ws, float* const* ys, int count, const float* x, int n, void* on) {
#if defined(STRATA_POLY_EXL3_GPU)
    namespace X = strata::kernels::exl3;
    if (count < 1 || n < 1) return false;
    std::vector<X::Mat> ms;
    std::vector<float*> outs;
    std::vector<int> lds;
    const int n_in = ws[0]->n_in;
    for (int i = 0; i < count; ++i) {
        const auto it = x3_dense_.find(ws[i]->p);
        if (!exl3_experts(ws[i]->type) || it == x3_dense_.end() || ws[i]->n_in != n_in || ws[i]->scale != 1.0f)
            return false;
        // a view of the matrix's first rows (n_out short of its parts', e.g. the output's common tokens): its parts'
        // first bands of 128 outputs, which are the first rows in the band-major form
        int o = 0;
        for (const X3Part& p : it->second) {
            const int pn = std::min(p.n, ws[i]->n_out - o);
            if (pn <= 0) break;
            if (pn < p.n && pn % 128 != 0) return false;
            X::Mat m;
            m.trellis = p.trellis, m.suh = p.suh, m.svh = p.svh, m.k = p.k, m.n = p.n, m.K2 = p.K2, m.bands = true;
            ms.push_back(pn < p.n ? X::view(m, 0, pn) : m);
            outs.push_back(ys[i] + o);
            lds.push_back(ws[i]->n_out);
            o += pn;
        }
    }
    cudaStream_t const s = on ? (cudaStream_t) on : cs(st_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    // A prompt batch: each matrix decoded with its Hadamards in to FP16 (a tile of 128-output bands at a time) and
    // multiplied by the batch's rows made FP16 once, through cuBLAS - faster than gemm_rows_f32 for a full prompt batch,
    // not its bits (FP16 rounding of the rows), the same for every prompt.  STRATA_POLY_X3_CUBLAS=0:
    // gemm_rows_f32 below.
    static const bool x3_cublas = [] {
        const char* v = std::getenv("STRATA_POLY_X3_CUBLAS");
        return !(v && v[0] == '0');
    }();
    if (x3_cublas && n >= kStageRows && !on && dense_tc_ && blas_ && !recording_) {
        bool ok = true;
        for (size_t j = 0; j < ms.size() && ok; ++j) {
            const X::Mat& m = ms[j];
            // a read's next packs at this layer: the decode its first pack kept
            uint16_t* keep = nullptr;
            bool kept = false;
            if (dense_keep_on_) {
                const std::pair<const void*, int> key{m.trellis, m.n};
                const size_t bytes = up_to((size_t) m.n * n_in * sizeof(uint16_t), 256);
                for (const auto& kv : dense_keep_)
                    if (kv.first == key) keep = (uint16_t*) (dense_keep_map_.base + kv.second), kept = true;
                if (!keep && bytes <= dense_keep_map_.mapped) {
                    if (dense_keep_at_ + bytes > dense_keep_map_.mapped) dense_keep_.clear(), dense_keep_at_ = 0;
                    dense_keep_.push_back({key, dense_keep_at_});
                    keep = (uint16_t*) (dense_keep_map_.base + dense_keep_at_);
                    dense_keep_at_ += bytes;
                }
            }
            ok = dense_tc_->mul_decoded_f16(
                blas_, n_in, m.n, x, n, outs[j], lds[j], 128,
                [&](int row0, int rows, uint16_t* dst) { X::reconstruct_rows(X::view(m, row0, rows), dst, false, s); },
                j == 0, st_, keep, kept);
        }
        if (!ok) dense_keep_.clear(), dense_keep_at_ = 0;   // (a matrix half decoded: none kept)
        if (ok) return true;   // (else every matrix again below: the outputs are written whole)
    }
#endif
    if (n >= kStageRows && X::mma_supported() && !on) {
        // A's rows made once a matrix in the prompt's quantize buffer where it is there and holds them (else each
        // 128 outputs' blocks make their own)
        const size_t pre_rows = mqx_ && !prompt_lent_ && !work_lent_ ? mqx_bytes_ / ((size_t) n_in * 2) : 0;
        const int step = pre_rows >= (size_t) kStageRows ? (int) std::min<size_t>(pre_rows, (size_t) n) : n;
        for (int r0 = 0; r0 < n; r0 += step) {
            const int m = std::min(n - r0, step);
            for (size_t j = 0; j < ms.size(); ++j)
                X::gemm_rows_f32(ms[j], x + (size_t) r0 * n_in, n_in, m, outs[j] + (size_t) r0 * lds[j], lds[j],
                                 pre_rows >= (size_t) kStageRows ? (uint16_t*) mqx_ : nullptr, s);
        }
        if (pre_rows >= (size_t) kStageRows) held_x_ = nullptr;   // (mqx_ holds other rows now than Mmq::quantize()'s)
        return true;
    }
    for (int c0 = 0; c0 < n; c0 += X::kMaxMvCols) {
        const int nc = std::min(X::kMaxMvCols, n - c0);
        for (size_t j0 = 0; j0 < ms.size(); j0 += X::kMaxMvJobs) {
            X::MvJob jobs[X::kMaxMvJobs];
            const int nj = (int) std::min<size_t>(X::kMaxMvJobs, ms.size() - j0);
            for (int j = 0; j < nj; ++j) {
                jobs[j].m = &ms[j0 + j];
                jobs[j].xf = x + (size_t) c0 * n_in;
                jobs[j].xf_cs = (size_t) n_in;
                jobs[j].ncol = nc;
                jobs[j].y = outs[j0 + j] + (size_t) c0 * lds[j0 + j];
                jobs[j].y_cs = (size_t) lds[j0 + j];
            }
            if (!X::mv(jobs, nj, s)) throw std::runtime_error("EXL3 dense: mv() refused its launch");
        }
    }
    return true;
#else
    (void) ws, (void) ys, (void) count, (void) x, (void) n, (void) on;
    return false;
#endif
}

#if defined(STRATA_POLY_EXL3_GPU)
// moe_card()'s routed experts for EXL3 layers: gate | up over each pick's F32 row of xn_ (mv_ids: its slot from the
// table by the pick, a miss's slot of zeros giving zeros), the clamped swiglu, down over h_ into d_'s rows - the
// shape native_mmvq_ids()' launches leave for moe_sum().
void Engine::exl3_card(const Layer& L, int il, int rr, const void* const* table, const int32_t* ids) {
    namespace X = strata::kernels::exl3;
    const size_t ff = (size_t) n_ff_exp_;
    X::IdsArgs a;
    a.table = table;
    a.ids = ids;
    a.x = xn_;
    a.x_stride = (size_t) n_embd_;
    a.x_every = n_used_;
    a.y = g_;
    a.y_stride = 2 * ff;
    a.k = n_embd_;
    a.n = n_ff_exp_;
    a.K2 = X::gguf_K2((int) L.gu_type);
    a.parts = L.mixed() ? 1 : 2;
    a.part_bytes = L.gu_bytes;
    a.y_part = ff;
    // a verify window: each picked expert decoded once for its entries, a miss's entry zeros without a read (same values)
    const bool grouped = L.per_expert() && rr > n_used_ && d_ids_grp_ &&
                         X::ids_group(ids, table, zero_slot_, rr, d_ids_grp_, cs(st_));
    if (L.per_expert()) {   // each pick at its expert's rate (gate = up)
        a.rates = d_rates_ + 2 * (size_t) il * n_expert_;
        a.K2_lo = std::countr_zero(L.gu_mask);
        a.groups = grouped ? d_ids_grp_ : nullptr;
    }
    bool ok = X::mv_ids(a, rr, cs(st_));
    if (L.mixed()) {
        a.offset = L.gu_bytes;
        a.y = g_ + ff;
        a.K2 = X::gguf_K2((int) L.u_type);
        ok = X::mv_ids(a, rr, cs(st_)) && ok;
    }
    const ExpertScales es = expert_scales(L, ids);
    swiglu_clamp_rows(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_, &es);
    a = X::IdsArgs{};
    a.table = table;
    a.ids = ids;
    a.offset = L.gu2();
    a.x = h_;
    a.x_stride = ff;
    a.x_every = 1;
    a.y = d_;
    a.y_stride = (size_t) n_embd_;
    a.k = n_ff_exp_;
    a.n = n_embd_;
    a.K2 = X::gguf_K2((int) L.d_type);
    if (L.per_expert()) {   // (down after its expert's gate and up, compact)
        a.rates = d_rates_ + (2 * (size_t) il + 1) * n_expert_;
        a.orates = d_rates_ + 2 * (size_t) il * n_expert_;
        a.K2_lo = std::countr_zero(L.d_mask);
        a.groups = grouped ? d_ids_grp_ : nullptr;
    }
    ok = X::mv_ids(a, rr, cs(st_)) && ok;
    if (!ok) throw std::runtime_error("EXL3 experts: the card's launches were refused (layer " + std::to_string(il) + ")");
}

// moe()'s cached experts of an EXL3 layer, m of them (m <= kSlots): gate | up over each one's F32 row of xn_, the
// clamped swiglu into h_, down into the given rows (mv_slots)
void Engine::exl3_slots(const Layer& L, int il, const uint8_t* const* slot, const int* row, const int* ex, int m,
                        float* const* y, const ExpertScales& es) {
    namespace X = strata::kernels::exl3;
    const size_t ff = (size_t) n_ff_exp_;
    X::SlotsArgs a;
    for (int j = 0; j < m; ++j) {
        a.w[j] = slot[j];
        a.x[j] = xn_ + (size_t) row[j] * n_embd_;
        a.y[j] = g_ + (size_t) j * 2 * ff;
        a.K2s[j] = L.k2_gu((size_t) ex[j]);
    }
    a.k = n_embd_;
    a.n = n_ff_exp_;
    a.K2 = X::gguf_K2((int) L.gu_type);
    a.parts = L.mixed() ? 1 : 2;
    a.part_bytes = L.gu_bytes;
    a.y_part = ff;
    bool ok = X::mv_slots(a, m, cs(st_));
    if (L.mixed()) {
        X::SlotsArgs u = a;
        u.offset = L.gu_bytes;
        for (int j = 0; j < m; ++j) u.y[j] = a.y[j] + ff;
        u.K2 = X::gguf_K2((int) L.u_type);
        ok = X::mv_slots(u, m, cs(st_)) && ok;
    }
    swiglu_clamp_rows(g_, h_, n_ff_exp_, m, clamp_exp_[(size_t) il], st_, &es);
    X::SlotsArgs d;
    for (int j = 0; j < m; ++j) {
        d.w[j] = slot[j] + L.down_in((size_t) ex[j]);
        d.x[j] = h_ + (size_t) j * ff;
        d.y[j] = y[j];
        d.K2s[j] = L.k2_d((size_t) ex[j]);
    }
    d.k = n_ff_exp_;
    d.n = n_embd_;
    d.K2 = X::gguf_K2((int) L.d_type);
    ok = X::mv_slots(d, m, cs(st_)) && ok;
    if (!ok) throw std::runtime_error("EXL3 experts: the slots' launches were refused (layer " + std::to_string(il) + ")");
}
#endif

std::vector<float> Engine::exl3_floats(const TensorInfo* t, int64_t n_in, int64_t n_out) const {
    namespace X = strata::kernels::exl3;
    std::vector<float> w;
    if (!exl3_experts(t->type) || (int64_t) t->shape[0] != n_in || (int64_t) (t->elements() / t->shape[0]) != n_out ||
        n_out % 128 != 0 || home(*t).get("strata.exl3.parts." + t->name) || home(*t).get("strata.exl3.rates." + t->name))
        throw std::runtime_error(t->name + " is " + shape_of(*t) + " type " + std::to_string(t->type) +
                                 ", expected one EXL3 matrix [" + std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
#if defined(STRATA_POLY_EXL3_GPU)
    if (!dense_) return w;
    const int K2 = X::gguf_K2((int) t->type);
    if (home(*t).payload(*t) < X::gguf_bytes(n_in, n_out, K2)) throw std::runtime_error(t->name + ": short of its bytes");
    const uint8_t* b = (const uint8_t*) home(*t).data(*t);
    const uint16_t* suh = (const uint16_t*) (b + X::trellis_bytes(n_in, n_out, K2));
    w.resize((size_t) n_in * (size_t) n_out);
    strata::kernels::cpu::exl3_cpu_dequant((const uint32_t*) b, suh, suh + n_in, (int) n_in, (int) n_out, K2, w.data(),
                                           (int) std::max(1u, std::thread::hardware_concurrency() / 2));
    return w;
#else
    throw std::runtime_error(t->name + ": an EXL3 matrix needs a build with the EXL3 library (CUDA or HIP)");
#endif
}

Dev Engine::upload_bf16(const float* w, const std::string& name, int64_t n_in, int64_t n_out) {
    const size_t count = (size_t) n_in * (size_t) n_out, out = count * sizeof(uint16_t);
    bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, kTypeBF16, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + name);
    if (!w) throw std::logic_error(name + ": no values to upload");
    std::vector<uint16_t> h(count);
    for (size_t i = 0; i < count; ++i) h[i] = bf16_of(w[i]);
    h2d(d.p, h.data(), out);
    return d;
}

int Engine::stage_take(const Layer& L, const int32_t* ex, int m, int count, size_t bytes) {
    if (!L.per_expert()) return std::min(count, m);
    int k = 0;
    for (size_t at = 0; k < m && at + stage_blob(L, ex[k]) + kTail <= bytes; ++k) at += stage_blob(L, ex[k]);
    return k;
}

}  // namespace strata::poly
