// fork/engine_fork.cpp - the fork's Engine functions that are wholly its own (declared in fork/engine_fork.inc).

#include "../exl3/exl3_experts.hpp"
#include "../engine.hpp"
#include "../expert_card.hpp"
#include "../runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace strata::poly {

// A read's checkpoints go through the pinned ring when the model saves its state through save_d2h() alone and a mark
// keeps one.  STRATA_POLY_CKPT_RING=0: upstream's pinned buffer a checkpoint (stage_marks()).
bool Engine::ckpt_ring_wanted(const Mark* marks, int n_marks) const {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_POLY_CKPT_RING");
        return !(v && v[0] == '0');
    }();
    if (!env || !ckpt_ring_ok()) return false;
    for (int m = 0; m < n_marks; ++m)
        if (marks[m].state) return true;
    return false;
}

namespace {
// STRATA_POLY_CPU_PREFETCH=K: bell_prefetch() reads those of the next layer's K likeliest experts that are outside
// VRAM (default 0: off, opt in with 8; it reads ~half a call's bytes again, no gain under memory-bandwidth pressure)
int cpu_prefetch_k() {
    static const int k = std::getenv("STRATA_POLY_CPU_PREFETCH") ? std::atoi(std::getenv("STRATA_POLY_CPU_PREFETCH")) : 0;
    return k;
}
}  // namespace

// bell_prefetch()'s guesses of an EXL3 layer: its router on the host, as BF16 (STRATA_POLY_CPU_PREFETCH=K)
void Engine::load_h_router(int il, Layer& L) {
    if (cpu_prefetch_k() <= 0 || !exl3_experts(L.gu_type)) return;
    const Shards& g = block_ && il >= n_layer_ ? *block_ : *gg_;
    const TensorInfo* t = tensor_in(g, il, "ffn_gate_inp.weight");
    if (t && (t->type == kTypeF32 || t->type == kTypeBF16) && t->elements() == (uint64_t) n_embd_ * n_expert_) {
        const uint8_t* p = g.data(*t);
        L.h_router.resize((size_t) n_embd_ * n_expert_);
        if (t->type == kTypeBF16) {
            std::memcpy(L.h_router.data(), p, L.h_router.size() * 2);
        } else {
            for (size_t i = 0; i < L.h_router.size(); ++i) {
                uint32_t u;
                std::memcpy(&u, p + 4 * i, 4);
                L.h_router[i] = (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
            }
        }
    }
}

void Engine::experts_take_freed() {
    const int had = cached_experts();
    // mind_card_vram() leaves its first call of a run alone (nothing is recorded before the first request): this is a
    // request's, and the VRAM the cut gave back is for the expert cache
    if (minds_ == 0) minds_ = 1;
    // The poll limiter lets a poll through when the KV step grew or its interval has passed, and a cut makes the step smaller: a cut
    // that follows a poll within the interval (the forced cut of cover() comes straight after the one that found the card full)
    // would give the VRAM back to nobody.  The cut changes the card's free VRAM by gigabytes: poll now.
    for (Engine* e = this; e; e = e->next_.get()) e->vram_limiter_.reset();
    mind_vram();
    if (cached_experts() == had)
        for (Engine* e = this; e; e = e->next_.get()) e->grow_from_pool();
}

// STRATA_POLY_CPU_PREFETCH=K: after a decode doorbell (one row), the next layer's router on the call's input (this
// layer's FFN input) guesses that layer's experts, and the workers read those of the K likeliest that are outside VRAM
// into the caches, the likeliest first, until the next ring or the card's end: a call some time after the last one
// reads its experts slower than one right behind it.  Larger K reads past what the caches keep.  Cache contents
// only: the same bits.  Off by default.
void Engine::bell_prefetch(int il, const float* x) {
#if defined(STRATA_GPU_METAL)
    (void) il;
    (void) x;
#else
    const int k = cpu_prefetch_k();
    const size_t j = (size_t) il + 1;
    if (k <= 0 || !exl3_ || il < 0 || j >= (size_t) n_layer_ || !layers_[j].moe || layers_[j].h_router.empty() ||
        layers_[j].slot.size() != (size_t) n_expert_ || pool_ || !workers_)
        return;
    const Layer& J = layers_[j];
    const int ne = n_expert_, nd = n_embd_, nt = workers_->threads();
    static thread_local std::vector<float> xs, lg;
    static thread_local std::vector<int> ord;
    static thread_local std::vector<std::pair<const uint8_t*, size_t>> pieces;
    xs.assign(x, x + nd);
    lg.resize((size_t) ne);
    const float* xp = xs.data();
    float* lp = lg.data();
    const uint16_t* rp = J.h_router.data();
    const uint32_t seen = bell_seen_, seen2 = bell_seen2_;
    const auto rang = [&] { return h_bell_->ring != seen || (h_bell2_ && h_bell2_->ring != seen2); };
    workers_->run(nt, [&](int t) {
        if (rang()) return;
        for (int e = ne * t / nt; e < ne * (t + 1) / nt; ++e) {
            const uint16_t* r = rp + (size_t) e * nd;
            float acc[16] = {};
            for (int i = 0; i + 16 <= nd; i += 16)
                for (int l = 0; l < 16; ++l) {
                    const uint32_t u = (uint32_t) r[i + l] << 16;
                    float w;
                    std::memcpy(&w, &u, 4);
                    acc[l] += w * xp[i + l];
                }
            float a = 0;
            for (float v : acc) a += v;
            lp[e] = a == a ? a : -INFINITY;
        }
    });
    if (rang()) return;
    ord.resize((size_t) ne);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return lp[a] > lp[b] || (lp[a] == lp[b] && a < b); });
    // the guesses' bytes in 64 KiB pieces, the likeliest expert's first
    pieces.clear();
    for (int r = 0; r < std::min(k, ne); ++r) {   // the K likeliest; those in VRAM need nothing
        const int e = ord[(size_t) r];
        if (J.slot[(size_t) e] || (ecard_ && ecard_->slot((int) j, e))) continue;
        const uint8_t* m = mirror((int) j, e);
        const uint8_t* part[3] = {m ? m : J.gate_at(e), m ? m + J.up_in((size_t) e) : J.up_at(e),
                                  m ? m + J.down_in((size_t) e) : J.down_at(e)};
        const size_t bytes[3] = {J.gu_of((size_t) e), J.u_of((size_t) e), J.d_of((size_t) e)};
        for (int w = 0; w < 3; ++w)
            for (size_t o = 0; o < bytes[w]; o += 65536) pieces.push_back({part[w] + o, std::min<size_t>(65536, bytes[w] - o)});
    }
    // (the workers reach the pieces through a pointer: a thread_local named in their code would be their own)
    const std::pair<const uint8_t*, size_t>* pp = pieces.data();
    std::atomic<bool> stop{false};
    static std::atomic<uint32_t> sink{0};
    workers_->run((int) pieces.size(), [&](int i) {
        if (stop.load(std::memory_order_relaxed)) return;
        if (rang() || (i % 16 == 0 && cudaEventQuery((cudaEvent_t) ev_bell_) == cudaSuccess)) {
            stop.store(true, std::memory_order_relaxed);
            return;
        }
        const uint8_t* p = pp[i].first;
        uint32_t s = 0;
        for (size_t o = 0; o < pp[i].second; o += 64) s += p[o];
        sink.fetch_add(s, std::memory_order_relaxed);
    });
#endif
}

// STRATA_POLY_STAGE_GUESS: layer j's experts by the guess moe_rows() took on layer il (h_eguess_, j's router on il's
// FFN input), the missing ones with at least `least` rows, most first, as many as one round of the buffer holds and
// at most k, copied on the upload stream once il's call is done with the buffer (next_copy()'s way)
void Engine::guess_pick(int j, int n, int k, int least) {
    Layer& LJ = layers_[(size_t) j];
    guess_ex_.clear();
    ck(cudaEventSynchronize((cudaEvent_t) ev_eguess_), "router");
    std::vector<int32_t> cnt((size_t) n_expert_, 0);
    for (int r = 0; r < n; ++r) {   // a row's top n_used_ by insertion (n_used_ is small)
        const float* row = h_eguess_ + (size_t) r * n_expert_;
        float tv[32];
        int32_t te[32];
        int c = 0;
        const int u = std::min(n_used_, 32);
        for (int e = 0; e < n_expert_; ++e) {
            const float v = row[e];
            if (c == u && !(v > tv[c - 1])) continue;
            int at = c < u ? c++ : u - 1;
            while (at > 0 && v > tv[at - 1]) {
                tv[at] = tv[at - 1];
                te[at] = te[at - 1];
                --at;
            }
            tv[at] = v;
            te[at] = e;
        }
        for (int q = 0; q < c; ++q) ++cnt[(size_t) te[q]];
    }
    std::vector<int32_t> ex;
    for (int e = 0; e < n_expert_; ++e)
        if (cnt[(size_t) e] >= least && !LJ.slot[(size_t) e] && mirror_of_[(size_t) j * n_expert_ + e]) ex.push_back(e);
    std::stable_sort(ex.begin(), ex.end(), [&](int32_t a, int32_t b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
    const int per_round = (int) (stage_bytes_ / (LJ.gu_step + LJ.d_bytes));
    ex.resize(std::min(ex.size(), (size_t) std::max(0, std::min(k, per_round))));
    guess_ex_ = std::move(ex);
}

void Engine::guess_copy(int j) {
    Layer& LJ = layers_[(size_t) j];
    std::vector<int32_t> ex = std::move(guess_ex_);
    guess_ex_.clear();
    if (ex.empty()) return;
    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
    stage(LJ, ex.data(), (int) ex.size(), up_);
    ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
    staged_ = std::move(ex);
    staged_il_ = j;
    next_up_il_ = j;
    guess_il_ = j;
}

}  // namespace strata::poly
