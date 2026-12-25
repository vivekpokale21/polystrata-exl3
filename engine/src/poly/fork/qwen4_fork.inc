// Qwen4 members of the fork (EXL3 models, a BF16 residual, the planes norm, PLE reads ahead), pulled into the class
// (qwen4.hpp) so the upstream header keeps its own lines.

public:
void issue_step(const int32_t* tokens, int n) override;
// (rb_now_: the call's residual is BF16, whose write takes the sum: q4_moe_sum_gr_write_bf16())
bool moe_sum_bf16_later(int n) const override { return rb_now_ && n > 8; }
// its state leaves through save_d2h() alone (save_slots(), save_last()): a read's checkpoints may take the ring
bool ckpt_ring_ok() const override { return true; }

private:
bool gr_norm_planes(const GrWeights& w, float* r, const float* block_out, const float* prev_inj, int n, bool rb = false);
/// A prompt call's residual held in BF16 through the card's layers (q4_r_narrow()): STRATA_POLY_R_BF16=0 off.
bool r_bf16(int n) const;
/// gr_read() / gr_read_after_write() (block_out set) on the BF16 rows: the planes path only; false (nothing launched)
/// when it does not apply, and the caller widens the rows for the FP32 path.
bool gr_read_rb(const GrWeights& w, const float* block_out, const float* prev_inj, float* out_mixed, void* out_xq,
                float* out_inj, int n);
void r_widen_rows(int n);
void r_narrow_rows(int n);
bool rb_now_ = false;   ///< this call's r_ rows are BF16 (layer_head() .. the card's last layer_tail())
bool r_wide_ = false;   ///< r_widen_rows() made them FP32 for a path that reads FP32, until r_narrow_rows()
void gr_planes_used();
bool gr_no_xn_ = false;   ///< gr_norm_planes() wrote no xn for the gr_finish() under way

void ple_drain_early();   ///< collects issue_step()'s read, if one is out (its rows are not used)
/// A prompt's tokens asked for ahead of the call being read: an EXL3 model's layer-major read reaches every pack's
/// PLE layer right after the read's layer 0, so its rows are asked for at its start (kPleAheadToksExl3)
int ple_ahead_toks() const;
static constexpr int kPleAheadToksExl3 = 65536;
PleKeepAlive ple_keep_;   ///< a page a millisecond while ple_reader_ is asked for rows (STRATA_PLE_FAST_KEEPALIVE_MS)
