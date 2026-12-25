// fork/layer_fork.inc - the fork's fields of struct Layer (engine.hpp includes it in the struct).
//
// EXL3 experts of their own rates (strata.exl3.rates.*): each expert's K2 for gate (= up) and down, and its byte
// offsets in the file's tensors (n_expert + 1 running sums).  Empty: one rate a layer matrix, every expert gu_bytes /
// d_bytes.  Set, gu_bytes, u_bytes and d_bytes are the widest expert's, and an expert's blob (a slot, a pool or mirror
// copy, a stage's gate | up) is compact: its gate, up and down back to back at their own sizes (up_in(), down_in(),
// blob_of()); containers of a layer's experts keep the widest stride.
std::vector<uint8_t> rate_gu, rate_d;
std::vector<size_t> off_gu, off_d;
unsigned gu_mask = 0, d_mask = 0;   ///< (per_expert()) the rates present: bit K2
bool per_expert() const { return !rate_gu.empty(); }
uint8_t k2_gu(size_t e) const { return per_expert() ? rate_gu[e] : 0; }   ///< (CpuExpert::gu_k2)
uint8_t k2_d(size_t e) const { return per_expert() ? rate_d[e] : 0; }
size_t gu_of(size_t e) const { return per_expert() ? off_gu[e + 1] - off_gu[e] : gu_bytes; }
size_t u_of(size_t e) const { return per_expert() ? off_gu[e + 1] - off_gu[e] : u_bytes; }
size_t d_of(size_t e) const { return per_expert() ? off_d[e + 1] - off_d[e] : d_bytes; }
size_t up_in(size_t e) const { return per_expert() ? gu_of(e) : gu_bytes; }   ///< up's place in a blob
size_t down_in(size_t e) const { return per_expert() ? 2 * gu_of(e) : gu2(); }   ///< down's
size_t blob_of(size_t e) const { return per_expert() ? 2 * gu_of(e) + d_of(e) : gu2() + d_bytes; }
const uint8_t* gate_at(size_t e) const { return exp_gate + (per_expert() ? off_gu[e] : e * gu_stride); }
const uint8_t* up_at(size_t e) const { return exp_up + (per_expert() ? off_gu[e] : e * u_stride); }
const uint8_t* down_at(size_t e) const { return exp_down + (per_expert() ? off_d[e] : e * d_bytes); }
/// the file bytes of experts [e0, e1) of gate (up has the same), and of down
size_t gu_span(size_t e0, size_t e1) const { return per_expert() ? off_gu[e1] - off_gu[e0] : (e1 - e0) * gu_stride; }
size_t d_span(size_t e0, size_t e1) const { return per_expert() ? off_d[e1] - off_d[e0] : (e1 - e0) * d_bytes; }
/// the expert whose gate in the file starts at p (n experts), or SIZE_MAX: p is not one's
size_t expert_of_gate(const uint8_t* p, size_t n) const {
    if (p < exp_gate || p >= exp_gate + gu_span(0, n)) return SIZE_MAX;
    const size_t o = (size_t) (p - exp_gate);
    if (!per_expert()) return o % gu_stride ? SIZE_MAX : o / gu_stride;
    const auto it = std::lower_bound(off_gu.begin(), off_gu.begin() + (std::ptrdiff_t) n, o);
    return it != off_gu.begin() + (std::ptrdiff_t) n && *it == o ? (size_t) (it - off_gu.begin()) : SIZE_MAX;
}
// (per_expert()) each expert's slot bytes and trade number: experts of the same number, in any layer, take each
// other's slots (slot_bytes and trade then the widest expert's)
std::vector<size_t> slot_e;
std::vector<int> trade_e;
size_t slot_size(size_t e) const { return slot_e.empty() ? slot_bytes : slot_e[e]; }
int trade_of(size_t e) const { return trade_e.empty() ? trade : trade_e[e]; }
std::vector<uint16_t> h_router;   ///< the router (ffn_gate_inp) as BF16 on the host, for bell_prefetch()
