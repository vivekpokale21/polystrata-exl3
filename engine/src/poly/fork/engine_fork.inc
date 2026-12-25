// fork/engine_fork.inc - the fork's members of class Engine (engine.hpp includes it in the class, protected).
//
// exl3_: the model has EXL3 routed experts or dense matrices.  The engine's prompt and generation changes made for
// them (BF16 residual, GR planes, read groups, two-layer staging of 3-8 packs, PLE rows ahead, the read end's handle
// handover and single grow, the caller off the workers' cores, STAGE_GUESS / LAST_NO_SETTLE / RES_CARD (on unless
// =0) and the opt-in CPU_PREFETCH) are theirs.  A GGUF-only model runs as upstream's engine does, but for Qwen4's
// fused HC up and gate mean (STRATA_POLY_HC_UP_FUSED, on unless =0) and wide dequantization on sm_89.
bool exl3_ = false;

// ---- EXL3 experts and dense matrices
/// EXL3 experts of their own rates (strata.exl3.rates.<tensor>): Layer::rate_gu / rate_d and their file offsets
void read_expert_rates(const Shards& source, int il, Layer& L) const;
void load_h_router(int il, Layer& L);   ///< load_moe(): bell_prefetch()'s router on the host
/// ws[i] x -> ys[i] for n tokens where every ws[i] is an EXL3 dense matrix on one input width (one launch of their
/// parts a few tokens at a time; a prompt batch through the tensor cores); false (nothing done) otherwise.
bool x3_lin(const Dev* const* ws, float* const* ys, int count, const float* x, int n, void* on = nullptr);
/// EXL3 experts (exl3_experts.hpp): moe_card()'s launches for a layer of them, and moe()'s for m cached ones
void exl3_card(const Layer& L, int il, int rr, const void* const* table, const int32_t* ids);
void exl3_slots(const Layer& L, int il, const uint8_t* const* slot, const int* row, const int* ex, int m,
                float* const* y, const ExpertScales& es);
// EXL3 experts' prompt products: the gate's and the up's input rows (H(x * suh) in FP16) made once a row, in mq_
// and x3_up_ (the mixed layers' slot, mqu_'s, held for them): rr x n_embd halves each (x3_rows_: rr; 0 none)
bool prompt_x3_ = false;
uint8_t* x3_up_ = nullptr;
size_t x3_rows_ = 0;
// EXL3 dense matrices (types 200 + K2 outside the routed experts: tools/exl3_experts_gguf.py --dense), on the card
// as the file has them: by a matrix's address, its EXL3 parts (the tensor's rows, stacked) - exl3::Mat's fields
struct X3Part {
    const uint32_t* trellis;
    const uint16_t *suh, *svh;
    int k, n, K2;
};
std::map<const void*, std::vector<X3Part>> x3_dense_;
/// A read of several packs: the EXL3 dense matrices' FP16 decodes kept for the layer's next packs (lent; by the
/// matrix's trellis and outputs, where in the map; begun again when full)
Mapped dense_keep_map_;
bool dense_keep_on_ = false;
size_t dense_keep_at_ = 0;
std::vector<std::pair<std::pair<const void*, int>, size_t>> dense_keep_;
uint8_t* d_rates_ = nullptr;   ///< per-expert EXL3 rates, a layer's gate then down (exl3_card())
int* d_ids_grp_ = nullptr;     ///< exl3::ids_group's grouping of a verify window (EXL3 experts of their own rates)

// ---- staging experts of their own sizes
std::vector<size_t> stage_off_;   ///< stage()'s places of a per-expert layer's experts (stage_offs())
// A per-expert layer's staged experts (Layer::per_expert()) lie back to back as their compact blobs, each 16-byte
// aligned (stage_blob()); stage_offs() gives their places (off[m]: the end), stage_take() how many of ex[0..m) a round
// of `bytes` holds.  A uniform layer's are step apart with the downs behind them, `count` a round.
static size_t stage_blob(const Layer& L, int32_t e) { return (L.blob_of((size_t) e) + 15) / 16 * 16; }
static void stage_offs(const Layer& L, const int32_t* ex, int m, std::vector<size_t>& off) {
    off.resize((size_t) m + 1);
    off[0] = 0;
    for (int j = 0; j < m; ++j) off[(size_t) j + 1] = off[(size_t) j] + stage_blob(L, ex[j]);
}
static int stage_take(const Layer& L, const int32_t* ex, int m, int count, size_t bytes);
/// bytes behind a mirror piece's last slot: far_pull() reads a layer's widest slot from each, and the slots of
/// experts of their own rates (Layer::per_expert()) are narrower
size_t mirror_tail() const {
    for (const Layer& L : layers_)
        if (L.per_expert()) return slot_max_;
    return 0;
}

// ---- STRATA_POLY_STAGE_GUESS: the next MoE layer's guessed experts copied ahead
void guess_pick(int j, int n, int k, int least);
void guess_copy(int j);
int guess_il_ = -1;                 ///< staged_il_'s experts are a guess's (guess_copy())
float* d_eguess_ = nullptr;         ///< the next MoE layer's router on a batch's FFN input
float* h_eguess_ = nullptr;         ///< (pinned) its copy
size_t eguess_cap_ = 0;             ///< floats each holds
void* ev_eguess_ = nullptr;         ///< marks h_eguess_ filled
std::vector<int32_t> guess_ex_;     ///< guess_pick()'s experts for guess_copy()
std::vector<uint8_t> guess_mark_;   ///< per expert: copied by the guess, so not the CPU's

// ---- a read's end
/// a read's buffers' map pieces: the expert cache's own for an EXL3 model (end_read() hands them over), else one
size_t read_piece() const;
/// end_read(): the handles its buffers gave up (vmm_unmap() while handing_), for the expert cache's grow
std::vector<std::pair<unsigned long long, size_t>> hand_;
bool handing_ = false;
bool defer_settle_ = false;     ///< STRATA_POLY_LAST_NO_SETTLE: end_read() asks the next run() not to settle
bool kv_cut_in_read_ = false;   ///< cover() cut the cache in a read: the prompt's end gives the experts what the read held
void experts_take_freed();      ///< demote_kv(): the VRAM a cut (or a cut read's end) left free goes to the expert cache
Mapped res_card_map_;           ///< STRATA_POLY_RES_CARD: a read's packs' rows, lent by the expert cache (lend_map())

// ---- read()'s checkpoint copies through a pinned ring (fork/ckpt_ring.hpp), for a model that saves its state
// through save_d2h() alone (ckpt_ring_ok()); STRATA_POLY_CKPT_RING=0: upstream's pinned buffers a checkpoint
CkptRing ckpt_;
virtual bool ckpt_ring_ok() const { return false; }
bool ckpt_ring_wanted(const Mark* marks, int n_marks) const;

// ---- prompt: BF16 residual and expert outputs (Qwen4)
/// a model's layers add the rows of a call they leave as BF16 at the start of each F32 row (Qwen4's prompt
/// residual): when a pack's rows all are, the read's host round trip moves those halves alone
int64_t half_rows_ = 0;
const uint16_t* moe_left16_ = nullptr;   ///< moe_sum_bf16_later(): the call's BF16 expert rows, unsummed
const float* moe_left16_w_ = nullptr;    ///< ... and their weights (both in the stream's order: read before the next)
/// True: moe_rows()' BF16 expert outputs (STRATA_POLY_DM_BF16) of a call of n tokens are left to the family
/// unsummed, at moe_left16_ with their weights at moe_left16_w_ (n_used a token): it folds the sum into what
/// follows (Qwen4's residual write), or sums them onto fo_ with moe_sum_bf16() first.
virtual bool moe_sum_bf16_later(int n) const {
    (void) n;
    return false;
}
/// run()'s first look at a call's tokens, before the host work ahead of begin_step(): a model may start reads
/// the call will need there (Qwen4: a token's PLE rows from the SSD).
virtual void issue_step(const int32_t* tokens, int n) {
    (void) tokens;
    (void) n;
}

// ---- STRATA_POLY_CPU_PREFETCH (opt-in): the next layer's guessed CPU experts read into the caches
void bell_prefetch(int il, const float* x);
