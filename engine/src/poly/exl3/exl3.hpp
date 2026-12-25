// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; engine/third_party/project-maya).
// exl3/exl3.hpp - EXL3 (exllamav3) quantized weights on the device: the decode GEMV, the routed experts, and the
// full reconstruction for the prompt path.
//
// The format (exllamav3, MIT, turboderp; engine/third_party/exllamav3).  A weight with k inputs and n outputs (y = x W) is stored as
//   trellis  int16 [k/16][n/16][8 K2]: each 16x16 tile is a tail-biting trellis of 256 steps of K2 / 2 bits on
//            average read MSB-first from its 4 K2 uint32 words (little-endian pairs of the int16s), K2 the rate in
//            half bits (2..16: 1 to 8 bits); an odd K2's steps advance K2 / 2 and K2 / 2 + 1 bits alternately.  Step p's state is the 16-bit window that ends at bit
//            floor((p + 1) K2 / 2), modulo the tile's 128 K2 bits; the codebook turns the state into a value:
//              mul1 (cb 2):  fp16(1024 + bytesum(state * 0x83DCD12D)) * fp16(0x1eee) + fp16(0xc931), one FP16 FMA
//              mcg (cb 1):   x = state * 0xCBAC1FED, 3inst (cb 0): x = state * 89226354 + 64248484; then
//                            x = (x & 0x8fff8fff) ^ 0x3b603b60 and the value is the FP16 sum of x's two halves.
//            Step p sits at tile row (p/8 % 4) * 2 + (p & 1) + 8 (p/2 & 1), column p/32 + 8 (p/4 & 1) (the tensor-
//            core fragment order).
//   suh, svh FP16 [k], [n]: the input and output channel scales (signs and magnitudes).
// With H the 128-point Sylvester Hadamard over sqrt(128), applied to each 128 consecutive values:
//   y = H(H(x * suh) W') * svh,   W' the decoded k x n matrix.
//
// Activations enter as F32 or as the engine's q8_1 blocks; the kernels rotate them on the fly (each block rotates
// the slice it reads), so callers keep their existing buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#include "exl3_format.hpp"

namespace strata::kernels::exl3 {

/// The weight type the engine's MvJob / WSlot carry for EXL3: their weight pointer is a (host) const Mat*.
constexpr int kTypeEXL3 = 200;

/// One EXL3 matrix, or a column range of one (a view: trellis/svh advanced to its first column, ld the row stride).
struct Mat {
    const uint32_t* trellis = nullptr;   // device; 4-byte aligned
    const uint16_t* suh = nullptr;       // device FP16 bits [k]
    const uint16_t* svh = nullptr;       // device FP16 bits [n]
    int k = 0, n = 0;
    int K2 = 0;                          // the rate in half bits, 2..16 (rate_ok)
    int cb = 2;                          // codebook: 0 3inst, 1 mcg, 2 mul1
    int ld = 0;                          // tiles per 16-row slice in memory (the full matrix's n / 16); 0: n / 16
    bool bands = false;                  // the GGUF form's band-major tiles (exl3_format.hpp): 128 outputs' tiles
                                         // together, a k x 128 matrix each (ld not used)
};

/// The columns [c0, c0 + nc) of m (c0 and nc multiples of 128: the output rotation's blocks stay whole).
Mat view(const Mat& m, int c0, int nc);
/// Whether the kernels take this matrix (k, n multiples of 128, rate_ok(K2), cb 0..2).
bool supported(const Mat& m);

/// y[r] = alpha * (x W)[r] + (bias ? bias[r] : 0).  x: xf (F32) when given, else xq (q8_1 blocks of k values).
/// ncol > 1: as many activations (a verify window's tokens), activation c at xf + c xf_cs / xq + c xq_cs bytes, its
/// y at y + c y_cs - the weights read and decoded once for up to 8 of them, and each y bit for bit its own job's.
struct MvJob {
    const Mat* m = nullptr;
    const float* xf = nullptr;
    const void* xq = nullptr;
    float* y = nullptr;
    const float* bias = nullptr;
    float alpha = 1.0f;
    int ncol = 1;
    size_t xf_cs = 0, xq_cs = 0, y_cs = 0;
};
constexpr int kMaxMvJobs = 8;
constexpr int kMaxMvCols = 16;   // a job's activations at most
bool mv(const MvJob* jobs, int n, cudaStream_t s);
/// The calling thread's launches of mv(), moe_gate_up() and moe_down() read `flag` (a device int) first and do no work
/// while it is non-zero (the caller's: e.g. a pipelined window's tokens past a wrong draft); nullptr (the
/// default): no check.  The flag changes only between launches (skip_gate, on the same stream).  (The legacy kernels
/// before sm_80 do not read it.)
void set_skip(const int* flag);
/// How many pieces mv cuts m's inputs into on the current device (0: not covered) - one piece, and every column's
/// sum is the same whatever columns the job holds (a view's, or the whole matrix's).
int mv_splits(const Mat& m);
/// How many activations a lone job of m can take with its weights read once on the current device (the input split's
/// partials of them in the scratch; 0: not covered) - a caller with more cuts them in runs of this many.
int mv_cols(const Mat& m);

/// Matrices the device picks (a decode step's routed experts, its slot table and picks on the card): matrix j is the
/// blob at table[ids[j]] + offset bytes - trellis | FP16 suh [k] | FP16 svh [n] (gguf_bytes() a part, the GGUF form
/// below) - times the F32 activation x + (j / x_every) x_stride floats, into y + j y_stride floats.  parts 2: a
/// second matrix of the same shape part_bytes after the first (an expert's up after its gate), into y + y_part floats.
/// Each output is moe_gate_up()'s for that expert, bit for bit.  An all-zero blob (the engine's expert of zeros for a
/// miss) gives zeros (suh and svh are 0).  False, with nothing launched: not covered (k, n multiples of 128, k <= 8192,
/// rate_ok, a device with this file's kernels).
struct IdsArgs {
    const void* const* table = nullptr;
    const int32_t* ids = nullptr;
    size_t offset = 0;
    const float* x = nullptr;
    size_t x_stride = 0;
    int x_every = 1;
    float* y = nullptr;
    size_t y_stride = 0;
    int k = 0, n = 0, K2 = 0, cb = 2;
    int parts = 1;
    size_t part_bytes = 0, y_part = 0;
    /// matrices of their own rates (mul1): rates[ids[j]] (device, an entry per table slot) is matrix j's K2, from K2_lo
    /// to K2 (the widest), in a compact blob: its second part gguf_bytes() at its own rate after the first (part_bytes
    /// not read), and given orates (device, as rates) at offset 2 gguf_bytes() at orates[ids[j]] - an expert's down
    /// after its gate and up - in place of offset.  Null: every matrix at K2
    const uint8_t* rates = nullptr;
    const uint8_t* orates = nullptr;
    int K2_lo = 0;
    /// with rates: the grouping ids_group() wrote for these ids, table and count (device), each picked expert decoded
    /// once for its entries and a zero entry's outputs written as zeros - the same values as without (an entry's sums do
    /// not depend on the others; the expert of zeros gives zeros).  Null: one block an entry
    const int* groups = nullptr;
};
bool mv_ids(const IdsArgs& a, int count, cudaStream_t s);
/// Groups a verify window's mv_ids entries (count <= 256) into groups (device, kIdsGroupInts ints), once for the
/// layer's mv_ids calls: each expert the entries picked with its entries, and the entries whose table slot is `zero`
/// (null: none).  False: not covered, nothing launched.
constexpr int kIdsGroupInts = 4 * 256 + 3;
bool ids_group(const int32_t* ids, const void* const* table, const void* zero, int count, int* groups, cudaStream_t s);
/// mv_ids with the matrices listed by the host (a call's cached experts, up to kMaxSlotsArgs): matrix j is the blob at
/// w[j] + offset, its F32 activation x[j], its output y[j] (+ y_part floats for parts 2's second matrix).  The same
/// bits as mv_ids for the same matrix and activation.
constexpr int kMaxSlotsArgs = 32;
struct SlotsArgs {
    const void* w[kMaxSlotsArgs] = {};
    const float* x[kMaxSlotsArgs] = {};
    float* y[kMaxSlotsArgs] = {};
    size_t offset = 0;
    int k = 0, n = 0, K2 = 0, cb = 2;
    int parts = 1;
    size_t part_bytes = 0, y_part = 0;
    uint8_t K2s[kMaxSlotsArgs] = {};   ///< matrix j's own rate (mul1; part_bytes then gguf_bytes() at it), 0: K2
};
bool mv_slots(const SlotsArgs& a, int count, cudaStream_t s);
/// Whether the current device runs mv_ids (not with the legacy kernels: NVIDIA before sm_80, or STRATA_EXL3_DECODE=legacy).
bool mv_ids_ok();


/// Allocates the per-stream scratch of mv / moe / win_experts on the current device (call once per stream before a
/// graph capture; the first use does it otherwise).
bool prepare(cudaStream_t s);

/// One routed expert's blob: three parts (gate, up, down) at byte offsets from the blob base, each holding the FP16
/// suh, the FP16 svh and the trellis of that matrix.
struct ExpertLayout {
    size_t suh[3] = {0, 0, 0}, svh[3] = {0, 0, 0}, trellis[3] = {0, 0, 0};
    int K2[3] = {0, 0, 0};   // each part's rate in half bits
    int cb = 2;
};
/// The routed experts of one token (the engine's device plan: plan_ptr[i] = the blob in VRAM, 0 = not on the device;
/// plan_w[i] its weight).  gate/up over x (n_embd F32) -> clamped swiglu -> h (F32 [k][n_ff], scratch the caller
/// owns), then down over h, the weighted sum in plan order, + cpu_part when *cpu_flag, + sh_out when given -> out.
struct MoeArgs {
    const unsigned long long* plan_ptr = nullptr;
    const float* plan_w = nullptr;
    const float* cpu_part = nullptr;
    const int* cpu_flag = nullptr;
    ExpertLayout lay;
    int k = 8, n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;   // 0: no clamp
};
void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);

/// A verify window's routed experts, each distinct expert read once for all the tokens it serves (after exllamav3's
/// fused MoE, which runs the slots that picked one expert as the rows of one tile): T tokens' plans [T][8] grouped by
/// expert (grouped by the caller: group g's blob at grp_ptr[g], its entries e = t * 8 + i at grp_ent[grp_start[g] ..
/// grp_start[g + 1])), token t's F32 input at x + t x_stride, its output at out + t out_stride (plus the CPU lane's
/// part when cpu_flag[t], plus sh_out's row t) - every token's output is moe_gate_up + moe_down's for it alone, bit for
/// bit.  h [T * 8][n_ff] and part [T * 8][n_embd] are the caller's scratch.
struct WinArgs {
    const unsigned long long* grp_ptr = nullptr;
    const int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    const unsigned long long* plan_ptr = nullptr;   // [T][8]
    const float* plan_w = nullptr;                  // [T][8]
    const float* cpu_part = nullptr;                // [T][n_embd] (rows cpu_stride apart when given)
    size_t cpu_stride = 0;
    const int* cpu_flag = nullptr;                  // [T]
    const float* x = nullptr;
    size_t x_stride = 0;
    float* h = nullptr;
    float* part = nullptr;
    const float* sh_out = nullptr;                  // [T][n_embd] or null
    float* out = nullptr;
    size_t out_stride = 0;
    ExpertLayout lay;
    int T = 0, k = 8, n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
    // (given) the combine first waits on the device until *wait_ptr == wait_val (the host's answer to the CPU lane's
    // part arrives while the device computes the experts); cpu_flag may be null (no CPU part)
    const unsigned* wait_ptr = nullptr;
    unsigned wait_val = 0;
};
bool win_experts(const WinArgs& a, cudaStream_t s);
/// Whether the current device runs the several-activation kernels (win_experts; mv's ncol > 1): every device does
/// (they take ~10 KB of shared memory a block).
bool several_ok();

/// The prompt path's tensor-core GEMMs (sm_80 and later; mma_supported() says whether this device runs them).
bool mma_supported();
/// A set of n_exp routed experts in VRAM, expert e's blob at wbase + e * stride (the layout in lay), owning the sorted
/// rows [bounds[e], bounds[e + 1]) (device, n_exp + 1 entries); a sorted row's LOCAL row is bounds[e] - row0 + r.
struct SetArgs {
    const uint8_t* wbase = nullptr;
    size_t stride = 0;
    // (given, device) expert e's blob at wbase + woff[e] in place of wbase + e * stride: experts anywhere in a cache
    const int64_t* woff = nullptr;
    ExpertLayout lay;
    int n_exp = 0;
    const int* bounds = nullptr;
    int row0 = 0;
    int max_rows = 0;   // the most rows one expert of the set has
    int n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
    // gate / up: the caller's F16 copy of the activations (row_idx picks the rows).  The tiles round F32 to F16 for
    // their shared-memory tile anyway, so the same values come out; this only saves the F32 read of the same rows by
    // every column block of an expert.
    const uint16_t* x16 = nullptr;
    // set_down: (given) a local row's output row in y is out_idx[local row] (the engine's place of the row's pick)
    const int* out_idx = nullptr;
    // set_down: y's rows as BF16 (round to nearest even; y is uint16_t rows of ldy values)
    bool down_bf16 = false;
    // rows a block (32 / 64; 0: by max_rows).  The same bits at any: it only sets how many rows share a decode
    int bm = 0;
    // set_gate_up: (given) F32 scratch of rows x 2 n_ff: gate and up in blocks of their own, then the swiglu (rows: the
    // local rows to cover, the set's last bound - row0); split 0 keeps the one-block pair.  The same bits either way
    float* gu32 = nullptr;
    int rows = 0;
    int split = -1;
    // set_gate_up with gu32 (split): given dbase, h16 gets the down products' input rows instead of h (H(h * suh_down)
    // in FP16, made once a row rather than in each of down's column blocks); the experts' downs at dbase + e dstride
    // (or + woff[e]).  set_down then takes them as they are: down_pre.  The same bits as h and set_down
    const uint8_t* dbase = nullptr;
    size_t dstride = 0;
    bool down_pre = false;
    // set_gate_up with gu32: (given) gate's and up's input rows (H(x * suh) in FP16, rows x n_embd halves each) made
    // once a row here, so the products read them as they are.  The same bits
    uint16_t* xa = nullptr;
    uint16_t* xa2 = nullptr;
    // experts of their own rates (mul1; Layer::rate_gu): (given, device) set expert e's K2 of gate = up (rates) and of
    // down (drates), and the rates they may hold (bit K2 of gu_mask / d_mask: a launch each, a block of another rate's
    // expert returning at once).  Each blob is compact: up gguf_bytes() at the gate's rate after the gate (lay's
    // trellis[1] not read), and with down_in_blob the down 2 gguf_bytes() at it after the gate - set_down's wbase /
    // stride / woff and the swiglu's dbase / dstride then the experts' blobs (their gates); lay's K2 the widest.  Each
    // expert's output the same bits as a set of its rate alone.  Null / 0: every expert at lay.K2
    const uint8_t* rates = nullptr;
    const uint8_t* drates = nullptr;
    unsigned gu_mask = 0, d_mask = 0;
    bool down_in_blob = false;
};
/// h[local row] = FP16 clamped swiglu of gate and up over x[row_idx[local row]] (F32 rows, ldx floats apart).
void set_gate_up(const SetArgs& a, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh, cudaStream_t s);
/// y[local row] = down(h[local row]) (F32 rows, ldy floats apart).
void set_down(const SetArgs& a, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s);
/// Y[r] = beta Y[r] + (X[r] W) for r < rows: one matrix over FP16 rows (ldx), F32 output rows (ldy).
void gemm_rows(const Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s);
/// y = x W for rows F32 rows of x (ldx floats apart) through the tensor cores; pre (rows x m.k halves, or null) holds
/// A's rows made once each first, H(x suh) in FP16 - without it every 128 outputs' blocks make them again.
void gemm_rows_f32(const Mat& m, const float* x, int ldx, int rows, float* y, int ldy, uint16_t* pre, cudaStream_t s);

/// The full weight in the engine's row layout: dst[r][c] = W[c][r] (n rows of k values), BF16 or F16 bits.  Takes
/// Mat::bands.
void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s);
/// The decoded W' alone in that layout: dst[c][r] = W'[r][c], F16 bits (exactly the decoded values) - for a product
/// that rotates its activations and outputs instead of the weight (x W = H(H(x * suh) W') * svh): rows_rot_f16 before
/// the GEMM, rows_rot_out after it.  No Hadamard over the k x n weight: a plain decode, at the memory's speed.  Takes
/// Mat::bands.
void reconstruct_inner_rows(const Mat& m, uint16_t* dst, cudaStream_t s);
/// out[r][c] = FP16(H(x_r * suh)[c]) for r < nrows, c < ncols (ncols % 128 == 0), x_r = x[idx ? idx[r] : r] (F32, ldx
/// floats a row): an EXL3 matrix's rotated input rows, as the decode kernels rotate theirs.
void rows_rot_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, const uint16_t* suh, uint16_t* out,
                  cudaStream_t s);
/// y[r][c] = H(y_r)[c] * svh[c] in place for r < nrows, c < ncols (each 128 values one block; ldy floats a row).
void rows_rot_out(float* y, int ldy, int nrows, int ncols, const uint16_t* svh, cudaStream_t s);
/// The decoded W' alone, row-major [k][n] F16 bits (tests).
void reconstruct_inner(const Mat& m, uint16_t* dst, cudaStream_t s);

/// out[r][c] = FP16(x[idx ? idx[r] : r][c]) for r < nrows, c < ncols (x: ldx floats a row): the prompt path's rows of
/// one expert, gathered for its GEMMs.
void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s);

/// Launch failures of this family since the process started (each is also printed).
int launch_errors();

}  // namespace strata::kernels::exl3
