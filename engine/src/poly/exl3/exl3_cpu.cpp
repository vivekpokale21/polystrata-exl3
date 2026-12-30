#if !(defined(__x86_64__) || defined(_M_X64))   // (x86 defines it below, inside its guard)
// the band GEMM's chunk width, defined here because the uses are outside the AVX-512 guard
constexpr int kGemmK = 256;
#endif
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; engine/third_party/project-maya).
// exl3/exl3_cpu.cpp - EXL3 routed experts on the CPU (see exl3_cpu.hpp).
//
// The vector kernels follow exllamav3's CPU expert kernel (MIT, turboderp; engine/third_party/exllamav3 -
// exllamav3_ext/cpu/moe_mul1.cpp, its
// AVX-512 BW and AVX2 tiers): a tile row's 16 states come out of the tile's words with cross-lane permutes and a
// per-lane funnel shift from compile-time tables, the codebook product's bytes are added with vpmaddubsw against ones
// and vpmaddwd against ones.  Unlike there, the activations stay F32 (no int8 rows) and the affine offset is the
// device's FP16 constant, so the CPU lane computes what the device kernels compute up to the FP16 rounding of each
// weight.  The AVX-512 and AVX2 tiers do the same FMAs in the same order: they give the same bits (the bands,
// the split-Q pieces, the GEMM's sums and the vectorised transforms alike).
#include "exl3_cpu.hpp"
#include "exl3_format.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define EXL3_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(EXL3_X86) && (defined(__GNUC__) || defined(__clang__))
#define EXL3_AVX512 __attribute__((target("avx512f,avx512bw,fma")))
#define EXL3_AVX2 __attribute__((target("avx2,fma,f16c")))
#define EXL3_AVX2_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) inline
#elif defined(_MSC_VER)
#define EXL3_AVX512
#define EXL3_AVX2
#define EXL3_AVX2_INLINE __forceinline
#else
#define EXL3_AVX512
#define EXL3_AVX2
#define EXL3_AVX2_INLINE inline
#endif

namespace strata::kernels::cpu {
// Strata's cpu_avx2_ok lives in strata_kernels_cpu, which this path does not link: AVX2 + FMA here
static bool cpu_avx2_ok() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
using strata::kernels::f32_from_f16;
using strata::kernels::f16_from_f32;
namespace {

constexpr uint32_t kMul1 = 0x83DCD12Du;

float k_inv() { return f32_from_f16(0x1eee); }
float k_zero() { return 1024.0f * f32_from_f16(0x1eee) + f32_from_f16(0xc931); }   // w = s * k_inv + k_zero

// the 128-point Sylvester transform over sqrt(128), in place
void had128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
    const float s = 0.088388347648f;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

// step p of a tile: row (p/8 % 4) * 2 + (p & 1) + 8 (p/2 & 1), column p/32 + 8 (p/4 & 1); inv[row * 16 + col] = p
constexpr std::array<uint16_t, 256> make_inv() {
    std::array<uint16_t, 256> inv{};
    for (int p = 0; p < 256; ++p) {
        const int lane = p >> 3, j = p & 7;
        const int r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
        const int c = (lane >> 2) + 8 * (j >> 2);
        inv[(size_t) (r * 16 + c)] = (uint16_t) p;
    }
    return inv;
}

// a tile row's 16 states: column c's 16-bit window ends at bit b1 = floor((p + 1) Q / 2) (Q the rate in half bits:
// 2 K, or 2 K + 1 at the half-integer rates) of the tile's MSB-first stream (its 4 Q words);
// its words i0 (the window's first bit) and i1 (its last), and the right shift of (w[i0] : w[i1]) that aligns it
template <int Q>
struct RowTab {
    int32_t i0[16][16] = {}, i1[16][16] = {}, sr[16][16] = {}, sl[16][16] = {};
    uint16_t hi0[16] = {}, hi1[16] = {};   // columns whose word is in the second register pair (>= 32)
};
template <int Q>
constexpr RowTab<Q> make_rowtab() {
    RowTab<Q> t{};
    constexpr int W = 4 * Q;
    const auto inv = make_inv();
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            const int p = inv[(size_t) (r * 16 + c)];
            const int b1 = (((p + 1) * Q) >> 1) + 128 * Q;   // one ring on: the window's start stays >= 0
            const int w1 = ((b1 - 1) >> 5) % W, w0 = ((b1 - 16) >> 5) % W;
            const int sh = (((b1 - 1) >> 5) + 1) * 32 - b1;
            t.i0[r][c] = w0;
            t.i1[r][c] = w1;
            t.sr[r][c] = sh;
            t.sl[r][c] = 32 - sh;   // a shift by 32 clears the lane: a window inside one word
            if (w0 >= 32) t.hi0[r] = (uint16_t) (t.hi0[r] | (1u << c));
            if (w1 >= 32) t.hi1[r] = (uint16_t) (t.hi1[r] | (1u << c));
        }
    return t;
}

// ---------------------------------------------------------------- scalar
template <int Q>
void band_scalar(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* acc /* 128 */) {
    constexpr int W = 4 * Q;
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    const int ld = m.n / 16;
    for (int i = 0; i < 128; ++i) acc[i] = 0.0f;
    for (int ks = ks0; ks < ks1; ++ks)
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = m.trellis + ((size_t) ks * ld + tc0 + t) * W;
            for (int r = 0; r < 16; ++r) {
                const float xv = xh[ks * 16 + r];
                for (int c = 0; c < 16; ++c) {
                    const uint64_t a = w[T.i0[r][c]], b = w[T.i1[r][c]];
                    const uint32_t st = (uint32_t) (((a << 32) | b) >> T.sr[r][c]) & 0xffffu;
                    const uint32_t x = st * kMul1;
                    const int s = (int) ((x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24));
                    acc[t * 16 + c] = std::fma((float) s, xv, acc[t * 16 + c]);   // the vector tiers' FMA, whatever -ffp-contract
                }
            }
        }
}

// band_gemm's chunk of inputs (see below); outside the x86 section, as exl3_cpu_gemm_scratch() sizes by it on any CPU
constexpr int kGemmK = 256;

// ---------------------------------------------------------------- AVX-512
#if defined(EXL3_X86)
template <int Q>
EXL3_AVX512 inline __m512i gather_words(const RowTab<Q>& T, const int32_t (&idx)[16][16], const uint16_t* hi, int r,
                                        __m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i ix = _mm512_loadu_si512((const void*) idx[r]);
    __m512i v = _mm512_permutex2var_epi32(p0, ix, p1);
    if constexpr (4 * Q > 48) {
        if (hi[r] != 0) v = _mm512_mask_blend_epi32((__mmask16) hi[r], v, _mm512_permutex2var_epi32(p2, ix, p3));
    } else if constexpr (4 * Q > 32) {   // words 32 .. 47 are p2's alone: one masked permute (index mod 16)
        if (hi[r] != 0) v = _mm512_mask_permutexvar_epi32(v, (__mmask16) hi[r], ix, p2);
    }
    (void) T;
    return v;
}

template <int Q>
EXL3_AVX512 void band_avx512(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* out /* 128 */) {
    constexpr int W = 4 * Q;
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    __m512 acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = _mm512_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        // the band's 8 tiles of this slice are contiguous; the next slices' are one row of tiles on
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk = xh + ks * 16;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = row + t * W;
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
            __m512 a = acc[t];
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<Q>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<Q>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512i bs = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_mullo_epi32(st, mult), ones8), ones16);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bs), _mm512_set1_ps(xk[r]), a);
            }
            acc[t] = a;
        }
    }
    for (int t = 0; t < 8; ++t) _mm512_storeu_ps(out + t * 16, acc[t]);
}

// band_avx512 for N activations at once (xh[i] -> out[i]), as exllamav3's CPU kernel takes up to 4 token rows: each
// tile row's 16 states are pulled out and byte-summed once, then one FMA per activation - activation i's FMAs are
// band_avx512's for it alone, in its order, so out[i] is the same bit for bit.  An extra activation costs one FMA of
// the row's ~12 instructions.  (The tiles' accumulators live in memory, loaded once a tile and slice as there: only
// the N of the tile in hand take registers.)
template <int Q, int N>
EXL3_AVX512 void band_avx512_n(const Exl3Part& m, const float* const* xh, int tc0, int ks0, int ks1,
                               float* const* out /* N x 128 */) {
    constexpr int W = 4 * Q;
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    __m512 acc[8][N];
    for (int t = 0; t < 8; ++t)
        for (int i = 0; i < N; ++i) acc[t][i] = _mm512_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = row + t * W;
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
            __m512 a[N];
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) a[i] = acc[t][i];
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<Q>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<Q>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512 f = _mm512_cvtepi32_ps(
                    _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_mullo_epi32(st, mult), ones8), ones16));
#pragma GCC unroll 8
                for (int i = 0; i < N; ++i) a[i] = _mm512_fmadd_ps(f, _mm512_set1_ps(xk[i][r]), a[i]);
            }
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) acc[t][i] = a[i];
        }
    }
    for (int i = 0; i < N; ++i)
        for (int t = 0; t < 8; ++t) _mm512_storeu_ps(out[i] + t * 16, acc[t][i]);
}

// rows_avx512_n: slices [ks0, ks1) of the tile columns [t0, t1) - a split-Q piece, or a run of its columns - for N
// activations (xh[i] -> acc[i], indexed by column; columns 16 t0 .. 16 t1 overwritten).  The tile rows are read in
// memory order, where a band's tiles are 1 KB runs a whole tile row apart (faster from DRAM than band by band, the
// kernel the same).  A tile's 16 sums per
// activation live in acc between slices; each row's decode and FMAs are band_avx512's, so acc[i] is the N = 1 call's
// for xh[i] alone, bit for bit, whatever the columns' run.  The prefetch runs 16 tiles ahead in the job's own order
// (into the next slice past the run's end, not the next job's columns)
template <int Q, int N>
EXL3_AVX512 void rows_avx512_n(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                               float* const* acc) {
    constexpr int W = 4 * Q;
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    for (int i = 0; i < N; ++i)
        for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        float xk[N][16];
        for (int i = 0; i < N; ++i)
            for (int r = 0; r < 16; ++r) xk[i][r] = xh[i][ks * 16 + r];
        for (int t = t0; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * W;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * W : row + row_words + (size_t) (t + 16 - span) * W;
            for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
            __m512 a[N];
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<Q>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<Q>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512 f = _mm512_cvtepi32_ps(
                    _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_mullo_epi32(st, mult), ones8), ones16));
#pragma GCC unroll 8
                for (int i = 0; i < N; ++i) a[i] = _mm512_fmadd_ps(f, _mm512_set1_ps(xk[i][r]), a[i]);
            }
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
    }
}

// band_gemm: a band's byte-sum products for many activations - each chunk of kGemmK inputs decoded ONCE into F32
// (wc, in L2), then multiplied as a GEMM: tiles of TB activations x 64 columns, the sums in registers, two FMAs a
// load.  The prompt path's CPU rows, where an expert serves tens to hundreds of tokens: one decode (~6 instructions a
// 16-weight row) for all of them instead of one per kExl3CpuMaxN.  (kGemmK is defined above the AVX-512 section.)

template <int Q>
EXL3_AVX512 void decode_chunk(const Exl3Part& m, int tc0, int ks0, int ks1, float* wc /* (ks1 - ks0) 16 x 128 */) {
    constexpr int W = 4 * Q;
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const size_t row_words = (size_t) (m.n / 16) * W;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        float* wr = wc + (size_t) (ks - ks0) * 16 * 128;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = row + t * W;
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<Q>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<Q>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512i bs =
                    _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_mullo_epi32(st, mult), ones8), ones16);
                _mm512_store_ps(wr + r * 128 + t * 16, _mm512_cvtepi32_ps(bs));
            }
        }
    }
}

// acc[t][0..128) += sum_{k < kr} x[t][k] wc[k][..] for TB activations
template <int TB>
EXL3_AVX512 void gemm_tile(const float* wc, int kr, const float* const* x, float* const* acc) {
    for (int cb = 0; cb < 128; cb += 64) {
        __m512 a[TB][4];
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) a[t][j] = _mm512_loadu_ps(acc[t] + cb + j * 16);
        const float* w = wc + cb;
        for (int k = 0; k < kr; ++k, w += 128) {
            const __m512 w0 = _mm512_load_ps(w), w1 = _mm512_load_ps(w + 16), w2 = _mm512_load_ps(w + 32),
                         w3 = _mm512_load_ps(w + 48);
#pragma GCC unroll 8
            for (int t = 0; t < TB; ++t) {
                const __m512 xv = _mm512_set1_ps(x[t][k]);
                a[t][0] = _mm512_fmadd_ps(xv, w0, a[t][0]);
                a[t][1] = _mm512_fmadd_ps(xv, w1, a[t][1]);
                a[t][2] = _mm512_fmadd_ps(xv, w2, a[t][2]);
                a[t][3] = _mm512_fmadd_ps(xv, w3, a[t][3]);
            }
        }
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) _mm512_storeu_ps(acc[t] + cb + j * 16, a[t][j]);
    }
}

// nb bands from tile column tc0 (acc[t]: the activation's 128 nb outputs from there): each chunk of the inputs is
// taken for every band in turn, so the activations' chunk (n x kGemmK floats) comes from L2 for the nb bands - an
// expert's rows are its own tokens, and with a job a band they came from DRAM again for every band (~16x the
// expert's weights in bytes)
template <int Q>
EXL3_AVX512 void band_gemm_avx512(const Exl3Part& m, const float* const* xh, int n, int tc0, int nb,
                                  float* const* acc, float* wc) {
    constexpr int KS = kGemmK / 16;
    constexpr int TB = 6;   // 24 sums + 4 weights + the activation: 29 of the 32 registers
    for (int t = 0; t < n; ++t) std::memset(acc[t], 0, (size_t) nb * 128 * sizeof(float));
    std::vector<float*> ab((size_t) n);
    for (int ks0 = 0; ks0 < m.k / 16; ks0 += KS) {
        const int ks1 = std::min(m.k / 16, ks0 + KS), kr = (ks1 - ks0) * 16;
        for (int bb = 0; bb < nb; ++bb) {
            decode_chunk<Q>(m, tc0 + 8 * bb, ks0, ks1, wc);
            for (int t = 0; t < n; ++t) ab[(size_t) t] = acc[t] + bb * 128;
            float* const* ap = ab.data();
            int t = 0;
            for (; t + TB <= n; t += TB) {
                const float* xp[TB];
                for (int i = 0; i < TB; ++i) xp[i] = xh[t + i] + ks0 * 16;
                gemm_tile<TB>(wc, kr, xp, ap + t);
            }
            if (t < n) {   // the last 1..TB-1 activations in one pass too
                const float* xp[TB];
                for (int i = 0; i < n - t; ++i) xp[i] = xh[t + i] + ks0 * 16;
                switch (n - t) {
                    case 1: gemm_tile<1>(wc, kr, xp, ap + t); break;
                    case 2: gemm_tile<2>(wc, kr, xp, ap + t); break;
                    case 3: gemm_tile<3>(wc, kr, xp, ap + t); break;
                    case 4: gemm_tile<4>(wc, kr, xp, ap + t); break;
                    default: gemm_tile<5>(wc, kr, xp, ap + t); break;
                }
            }
        }
    }
}

// had128 in 8 registers: every butterfly takes the operands the scalar loop takes (a lane's partner by a permute; the
// lower lane a + b, the upper b's lane t - r = a - b), so the result is had128's bit for bit
EXL3_AVX512 inline __m512 bfly(__m512 r, __m512 t, __mmask16 upper) {
    return _mm512_mask_sub_ps(_mm512_add_ps(r, t), upper, t, r);
}
EXL3_AVX512 void had128_avx512(float* v) {
    __m512 r[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + 16 * i);
    for (int i = 0; i < 8; ++i) {
        r[i] = bfly(r[i], _mm512_permute_ps(r[i], 0b10110001), (__mmask16) 0xAAAA);              // h = 1
        r[i] = bfly(r[i], _mm512_permute_ps(r[i], 0b01001110), (__mmask16) 0xCCCC);              // h = 2
        r[i] = bfly(r[i], _mm512_shuffle_f32x4(r[i], r[i], 0b10110001), (__mmask16) 0xF0F0);   // h = 4
        r[i] = bfly(r[i], _mm512_shuffle_f32x4(r[i], r[i], 0b01001110), (__mmask16) 0xFF00);   // h = 8
    }
    for (int h = 1; h < 8; h <<= 1)   // h = 16, 32, 64: whole registers
        for (int i = 0; i < 8; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const __m512 a = r[j], b = r[j + h];
                r[j] = _mm512_add_ps(a, b);
                r[j + h] = _mm512_sub_ps(a, b);
            }
    const __m512 s = _mm512_set1_ps(0.088388347648f);
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + 16 * i, _mm512_mul_ps(r[i], s));
}

// exl3_cpu_prepare_block / exl3_cpu_band_out with the FP16 scales converted 16 at a time (vcvtph2ps: exact, as
// f32_from_f16) and the block's sum in eight double lanes
EXL3_AVX512 float prepare_block_avx512(const uint16_t* suh, const float* x, float* xh) {
    for (int i = 0; i < 128; i += 16) {
        const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (suh + i)));
        _mm512_storeu_ps(xh + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), sc));
    }
    had128_avx512(xh);
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    for (int i = 0; i < 128; i += 16) {
        s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm256_loadu_ps(xh + i)));
        s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm256_loadu_ps(xh + i + 8)));
    }
    return (float) _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
}
// exl3_cpu_quantize's block (after the max |v| is known finite and above 0): q = clamp(nearbyint(v * inv)) and the
// sum of q.  vrndscaleps to nearest even is nearbyint in the default rounding mode, and min / max take their operands
// in std::min / std::max's order (a NaN lane comes out 32767, as there): the same q, the same exact int32 sum.
EXL3_AVX512 int32_t quantize_block_avx512(const float* v, float inv, int16_t* q) {
    const __m512 vi = _mm512_set1_ps(inv), hi = _mm512_set1_ps(32767.0f), lo = _mm512_set1_ps(-32767.0f);
    __m512i sum = _mm512_setzero_si512();
    for (int i = 0; i < 128; i += 16) {
        const __m512 r = _mm512_roundscale_ps(_mm512_mul_ps(_mm512_loadu_ps(v + i), vi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512i qi = _mm512_cvtps_epi32(_mm512_max_ps(_mm512_min_ps(r, hi), lo));
        _mm256_storeu_si256((__m256i*) (q + i), _mm512_cvtepi32_epi16(qi));
        sum = _mm512_add_epi32(sum, qi);
    }
    return _mm512_reduce_add_epi32(sum);
}
// the block's max |v| (a NaN lane is passed over, as std::max(mx, NaN) keeps mx)
EXL3_AVX512 float absmax_block_avx512(const float* v) {
    __m512 mx = _mm512_setzero_ps();
    for (int i = 0; i < 128; i += 16) mx = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(v + i)), mx);
    return _mm512_reduce_max_ps(mx);
}
EXL3_AVX512 void band_out_avx512(const float* acc, float ki, float kz, const uint16_t* svh, float* y) {
    const __m512 vk = _mm512_set1_ps(ki), vz = _mm512_set1_ps(kz);
    for (int i = 0; i < 128; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(_mm512_loadu_ps(acc + i), vk, vz));
    had128_avx512(y);
    for (int i = 0; i < 128; i += 16) {
        const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (svh + i)));
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), sc));
    }
}

// ---------------------------------------------------------------- AVX2
// The AVX-512 tier on 8-lane registers, a tile row's 16 columns as two halves of 8 (after exllamav3's AVX2 tier).
// Column c' of a half reads the tile's words K c' + base (mod 8K) - its 8 words lie in one residue class of the word
// index mod K, and its funnel shift is the same for all 8 (the layout's row-shift invariant).  So each tile's K
// registers are regrouped once into its K classes, and every half's gather is then ONE vpermd of a class register
// (none where the lanes are in order already) instead of a permute and a blend per register the half reads: odd K
// takes each class lane from exactly one register (blends only), K 2 / 4 / 8 are shuffles / a 4x4 / an 8x8 transpose,
// K 6 a permute and a blend per register.  exllamav3 gets the same single permute from a planar order repacked at load
// (`_copy_repacked`); here the regrouping costs a few register ops a tile and the RAM tier and the GPUs keep the
// tiles as they are.  The shifts are immediates, and the byte sum and the FMA are the AVX-512 tier's, lane for lane
// in the same (slice, row) order: the two tiers give the same bits.

// the lane of tile word w in its class register (class w % K; avx2_classes builds them)
constexpr int avx2_slot(int K, int w) {
    return (K & 1)    ? (w & 7)
           : K == 2   ? (w & 4) | ((w >> 2) & 2) | ((w >> 1) & 1)
           : K == 4   ? (w >> 3) + 4 * ((w >> 2) & 1)
           : K == 8   ? (w >> 3)
                      : w / K;
}

// per row and half: the right shift, whether the 16-bit windows sit in one word (no second gather), and for the
// window's first and last word the class register and the vpermd lanes that put its 8 words in column order
template <int K>
struct Avx2Tab {
    int sh[16][2] = {};
    bool one[16][2] = {};
    int cls[16][2][2] = {};
    bool ident[16][2][2] = {};
    int32_t idx[16][2][2][8] = {};
    bool ok = true;   // the invariants above hold for every row and half
};
template <int K>
constexpr Avx2Tab<K> make_avx2tab() {
    Avx2Tab<K> t{};
    const RowTab<2 * K> rt = make_rowtab<2 * K>();   // (the shared table is by half bits)
    for (int r = 0; r < 16; ++r)
        for (int h = 0; h < 2; ++h) {
            const int c0 = 8 * h;
            t.sh[r][h] = rt.sr[r][c0];
            t.one[r][h] = true;
            for (int c = c0; c < c0 + 8; ++c) {
                if (rt.sr[r][c] != t.sh[r][h]) t.ok = false;
                if (rt.i0[r][c] != rt.i1[r][c]) t.one[r][h] = false;
            }
            if (t.one[r][h] != (t.sh[r][h] <= 16)) t.ok = false;
            for (int wd = 0; wd < 2; ++wd) {
                const auto& ix = wd == 0 ? rt.i0 : rt.i1;
                t.cls[r][h][wd] = ix[r][c0] % K;
                t.ident[r][h][wd] = true;
                for (int c = 0; c < 8; ++c) {
                    if (ix[r][c0 + c] % K != t.cls[r][h][wd]) t.ok = false;
                    t.idx[r][h][wd][c] = avx2_slot(K, ix[r][c0 + c]);
                    if (t.idx[r][h][wd][c] != c) t.ident[r][h][wd] = false;
                }
            }
        }
    return t;
}
template <int K>
inline constexpr Avx2Tab<K> kAvx2Tab = make_avx2tab<K>();

// odd K: lane l of class rho is register j's, the one j with (8 j + l) % K == rho
template <int K, int RHO, int J>
constexpr int avx2_odd_mask() {
    int m = 0;
    for (int l = 0; l < 8; ++l)
        if ((8 * J + l) % K == RHO) m |= 1 << l;
    return m;
}
template <int K, int RHO, int J = 1>
EXL3_AVX2_INLINE __m256i avx2_odd_class(const __m256i (&R)[K], __m256i acc) {
    if constexpr (J == K) {
        return acc;
    } else {
        constexpr int m = avx2_odd_mask<K, RHO, J>();   // (clang's _mm256_blend_epi32 is a macro: no template commas)
        return avx2_odd_class<K, RHO, J + 1>(R, _mm256_blend_epi32(acc, R[J], m));
    }
}
template <int K, int... RHO>
EXL3_AVX2_INLINE void avx2_odd_classes(const __m256i (&R)[K], __m256i (&C)[K], std::integer_sequence<int, RHO...>) {
    ((C[RHO] = avx2_odd_class<K, RHO>(R, R[0])), ...);
}
// any K (used for K 6): class rho's word rho + K s at lane s - each register's words permuted there, then blended
template <int K, int RHO, int J>
constexpr int avx2_gen_mask() {
    int m = 0;
    for (int s = 0; s < 8; ++s)
        if ((RHO + K * s) / 8 == J) m |= 1 << s;
    return m;
}
template <int K, int RHO, int J, int S>
constexpr int avx2_gen_lane() {
    return (RHO + K * S) / 8 == J ? (RHO + K * S) % 8 : 0;
}
template <int K, int RHO, int J = 0>
EXL3_AVX2_INLINE __m256i avx2_gen_class(const __m256i (&R)[K], __m256i acc) {
    if constexpr (J == K) {
        return acc;
    } else if constexpr (avx2_gen_mask<K, RHO, J>() == 0) {
        return avx2_gen_class<K, RHO, J + 1>(R, acc);
    } else {
        const __m256i p = _mm256_permutevar8x32_epi32(
            R[J], _mm256_setr_epi32(avx2_gen_lane<K, RHO, J, 0>(), avx2_gen_lane<K, RHO, J, 1>(),
                                    avx2_gen_lane<K, RHO, J, 2>(), avx2_gen_lane<K, RHO, J, 3>(),
                                    avx2_gen_lane<K, RHO, J, 4>(), avx2_gen_lane<K, RHO, J, 5>(),
                                    avx2_gen_lane<K, RHO, J, 6>(), avx2_gen_lane<K, RHO, J, 7>()));
        constexpr int m = avx2_gen_mask<K, RHO, J>();   // (a macro under clang, as above)
        return avx2_gen_class<K, RHO, J + 1>(R, _mm256_blend_epi32(acc, p, m));
    }
}
template <int K, int... RHO>
EXL3_AVX2_INLINE void avx2_gen_classes(const __m256i (&R)[K], __m256i (&C)[K], std::integer_sequence<int, RHO...>) {
    ((C[RHO] = avx2_gen_class<K, RHO>(R, _mm256_setzero_si256())), ...);
}
// a 4x4 transpose in each 128-bit half: o[q] = lanes q and q + 4 of r0..r3
EXL3_AVX2_INLINE void avx2_t4(__m256i r0, __m256i r1, __m256i r2, __m256i r3, __m256i (&o)[4]) {
    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1), t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3), t3 = _mm256_unpackhi_epi32(r2, r3);
    o[0] = _mm256_unpacklo_epi64(t0, t2);
    o[1] = _mm256_unpackhi_epi64(t0, t2);
    o[2] = _mm256_unpacklo_epi64(t1, t3);
    o[3] = _mm256_unpackhi_epi64(t1, t3);
}
// a tile's 8K words as its K class registers (word w in C[w % K] at lane avx2_slot(K, w))
template <int K>
EXL3_AVX2_INLINE void avx2_classes(const uint32_t* w, __m256i (&C)[K]) {
    __m256i R[K];
    for (int j = 0; j < K; ++j) R[j] = _mm256_loadu_si256((const __m256i*) (w + 8 * j));
    if constexpr (K == 1) {
        C[0] = R[0];
    } else if constexpr (K % 2 == 1) {
        avx2_odd_classes<K>(R, C, std::make_integer_sequence<int, K>{});
    } else if constexpr (K == 2) {
        const __m256 a = _mm256_castsi256_ps(R[0]), b = _mm256_castsi256_ps(R[1]);
        C[0] = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));   // words 0 2 8 10 | 4 6 12 14
        C[1] = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));   // words 1 3 9 11 | 5 7 13 15
    } else if constexpr (K == 4) {
        avx2_t4(R[0], R[1], R[2], R[3], C);
    } else if constexpr (K == 8) {
        __m256i A[4], B[4];
        avx2_t4(R[0], R[1], R[2], R[3], A);
        avx2_t4(R[4], R[5], R[6], R[7], B);
        for (int q = 0; q < 4; ++q) {
            C[q] = _mm256_permute2x128_si256(A[q], B[q], 0x20);
            C[q + 4] = _mm256_permute2x128_si256(A[q], B[q], 0x31);
        }
    } else {
        avx2_gen_classes<K>(R, C, std::make_integer_sequence<int, K>{});
    }
}

// the 8 words (first or last of each window) of row R's half H, in column order
template <int K, int R, int H, int WD>
EXL3_AVX2_INLINE __m256i avx2_gather(const __m256i (&C)[K]) {
    constexpr const Avx2Tab<K>& T = kAvx2Tab<K>;
    if constexpr (T.ident[R][H][WD]) {
        return C[T.cls[R][H][WD]];
    } else {
        return _mm256_permutevar8x32_epi32(C[T.cls[R][H][WD]],
                                           _mm256_loadu_si256((const __m256i*) T.idx[R][H][WD]));
    }
}

struct Avx2Consts {
    __m256i mult, ones8, ones16, low16;
};
EXL3_AVX2_INLINE Avx2Consts avx2_consts() {
    return {_mm256_set1_epi32((int) kMul1), _mm256_set1_epi8(1), _mm256_set1_epi16(1), _mm256_set1_epi32(0xffff)};
}

// row R's half H: its 8 states, and their codebook byte sums as F32
// a half row's 8 byte sums as int16 pairs (each 32-bit lane: bytes 0 + 1 | bytes 2 + 3 of state * kMul1), and as F32
template <int K, int R, int H>
EXL3_AVX2_INLINE __m256i avx2_ubs(const __m256i (&C)[K], const Avx2Consts& k) {
    constexpr const Avx2Tab<K>& T = kAvx2Tab<K>;
    constexpr int sh = T.sh[R][H];
    const __m256i b = avx2_gather<K, R, H, 1>(C);
    __m256i st;
    if constexpr (T.one[R][H] && sh == 16) {
        st = _mm256_srli_epi32(b, 16);
    } else if constexpr (T.one[R][H]) {
        st = _mm256_and_si256(_mm256_srli_epi32(b, sh), k.low16);
    } else {
        const __m256i a = avx2_gather<K, R, H, 0>(C);
        st = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(b, sh), _mm256_slli_epi32(a, 32 - sh)), k.low16);
    }
    return _mm256_maddubs_epi16(_mm256_mullo_epi32(st, k.mult), k.ones8);
}
template <int K, int R, int H>
EXL3_AVX2_INLINE __m256 avx2_sums(const __m256i (&C)[K], const Avx2Consts& k) {
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(avx2_ubs<K, R, H>(C, k), k.ones16));
}

template <int K, int R>
EXL3_AVX2_INLINE void avx2_rows(const __m256i (&C)[K], const float* xk, __m256& lo, __m256& hi, const Avx2Consts& k) {
    if constexpr (R < 16) {
        const __m256 xv = _mm256_broadcast_ss(xk + R);
        lo = _mm256_fmadd_ps(avx2_sums<K, R, 0>(C, k), xv, lo);
        hi = _mm256_fmadd_ps(avx2_sums<K, R, 1>(C, k), xv, hi);
        avx2_rows<K, R + 1>(C, xk, lo, hi, k);
    }
}

template <int K>
EXL3_AVX2 void band_avx2(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* out /* 128 */) {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    constexpr int W = 8 * K;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    __m256 acc[8][2];   // the band's 8 tiles (16 registers: in memory, a tile's two taken at a time)
    for (int t = 0; t < 8; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        // the band's 8 tiles of this slice are contiguous; the next slices' are one row of tiles on
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk = xh + ks * 16;
        for (int t = 0; t < 8; ++t) {
            __m256i C[K];
            avx2_classes<K>(row + t * W, C);
            __m256 lo = acc[t][0], hi = acc[t][1];
            avx2_rows<K, 0>(C, xk, lo, hi, k);
            acc[t][0] = lo;
            acc[t][1] = hi;
        }
    }
    for (int t = 0; t < 8; ++t) {
        _mm256_storeu_ps(out + t * 16, acc[t][0]);
        _mm256_storeu_ps(out + t * 16 + 8, acc[t][1]);
    }
}

// band_avx2 for N activations at once, as band_avx512_n: a half row's states summed once, then one FMA per
// activation - activation i's FMAs are band_avx2's for it alone, in its order, so out[i] is the same bit for bit.
// Up to 3 activations both halves of a tile at once (2N accumulators, one broadcast a row and activation); more, a
// tile's halves one after the other (N accumulators, not 2N: 16 registers).
template <int N, int... I>
EXL3_AVX2_INLINE void avx2_fma_n(__m256 f, const float* const (&xk)[N], int r, __m256 (&a)[N],
                                 std::integer_sequence<int, I...>) {
    ((a[I] = _mm256_fmadd_ps(f, _mm256_broadcast_ss(xk[I] + r), a[I])), ...);
}
template <int K, int N, int H, int R>
EXL3_AVX2_INLINE void avx2_rows_n(const __m256i (&C)[K], const float* const (&xk)[N], __m256 (&a)[N],
                                  const Avx2Consts& k) {
    if constexpr (R < 16) {
        avx2_fma_n<N>(avx2_sums<K, R, H>(C, k), xk, R, a, std::make_integer_sequence<int, N>{});
        avx2_rows_n<K, N, H, R + 1>(C, xk, a, k);
    }
}
template <int N, int... I>
EXL3_AVX2_INLINE void avx2_fma_n2(__m256 f0, __m256 f1, const float* const (&xk)[N], int r, __m256 (&lo)[N],
                                  __m256 (&hi)[N], std::integer_sequence<int, I...>) {
    ((lo[I] = _mm256_fmadd_ps(f0, _mm256_broadcast_ss(xk[I] + r), lo[I]),
      hi[I] = _mm256_fmadd_ps(f1, _mm256_broadcast_ss(xk[I] + r), hi[I])),
     ...);
}
template <int K, int N, int R>
EXL3_AVX2_INLINE void avx2_rows_n2(const __m256i (&C)[K], const float* const (&xk)[N], __m256 (&lo)[N],
                                   __m256 (&hi)[N], const Avx2Consts& k) {
    if constexpr (R < 16) {
        avx2_fma_n2<N>(avx2_sums<K, R, 0>(C, k), avx2_sums<K, R, 1>(C, k), xk, R, lo, hi,
                       std::make_integer_sequence<int, N>{});
        avx2_rows_n2<K, N, R + 1>(C, xk, lo, hi, k);
    }
}
template <int K, int N>
EXL3_AVX2 void band_avx2_n(const Exl3Part& m, const float* const* xh, int tc0, int ks0, int ks1,
                           float* const* out /* N x 128 */) {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    constexpr int W = 8 * K;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    __m256 acc[8][2][N];
    for (int t = 0; t < 8; ++t)
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < N; ++i) acc[t][h][i] = _mm256_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = 0; t < 8; ++t) {
            __m256i C[K];
            avx2_classes<K>(row + t * W, C);
            if constexpr (N <= 3) {
                __m256 lo[N], hi[N];
                for (int i = 0; i < N; ++i) lo[i] = acc[t][0][i], hi[i] = acc[t][1][i];
                avx2_rows_n2<K, N, 0>(C, xk, lo, hi, k);
                for (int i = 0; i < N; ++i) acc[t][0][i] = lo[i], acc[t][1][i] = hi[i];
            } else {
                __m256 a[N];
                for (int i = 0; i < N; ++i) a[i] = acc[t][0][i];
                avx2_rows_n<K, N, 0, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) acc[t][0][i] = a[i], a[i] = acc[t][1][i];
                avx2_rows_n<K, N, 1, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) acc[t][1][i] = a[i];
            }
        }
    }
    for (int i = 0; i < N; ++i)
        for (int t = 0; t < 8; ++t) {
            _mm256_storeu_ps(out[i] + t * 16, acc[t][0][i]);
            _mm256_storeu_ps(out[i] + t * 16 + 8, acc[t][1][i]);
        }
}

// #188's split-K piece (rows_avx512_n) on the AVX2 tier: slices [ks0, ks1) of EVERY column for N activations, the
// tile rows in memory order, a tile's sums in acc between slices; each row's decode and FMAs are band_avx2's, so acc[i]
// is the band kernel's for its columns and xh[i] alone, bit for bit (and rows_avx512_n's)
template <int K, int N>
EXL3_AVX2 void rows_avx2_n(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                           float* const* acc) {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    constexpr int W = 8 * K;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    for (int i = 0; i < N; ++i)
        for (int c = 16 * t0; c < 16 * t1; c += 8) _mm256_storeu_ps(acc[i] + c, _mm256_setzero_ps());
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = t0; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * W;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * W : row + row_words + (size_t) (t + 16 - span) * W;
            for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
            __m256i C[K];
            avx2_classes<K>(w, C);
            if constexpr (N == 1) {
                __m256 lo = _mm256_loadu_ps(acc[0] + t * 16), hi = _mm256_loadu_ps(acc[0] + t * 16 + 8);
                avx2_rows<K, 0>(C, xk[0], lo, hi, k);
                _mm256_storeu_ps(acc[0] + t * 16, lo);
                _mm256_storeu_ps(acc[0] + t * 16 + 8, hi);
            } else if constexpr (N <= 3) {
                __m256 lo[N], hi[N];
                for (int i = 0; i < N; ++i)
                    lo[i] = _mm256_loadu_ps(acc[i] + t * 16), hi[i] = _mm256_loadu_ps(acc[i] + t * 16 + 8);
                avx2_rows_n2<K, N, 0>(C, xk, lo, hi, k);
                for (int i = 0; i < N; ++i)
                    _mm256_storeu_ps(acc[i] + t * 16, lo[i]), _mm256_storeu_ps(acc[i] + t * 16 + 8, hi[i]);
            } else {
                __m256 a[N];
                for (int i = 0; i < N; ++i) a[i] = _mm256_loadu_ps(acc[i] + t * 16);
                avx2_rows_n<K, N, 0, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) _mm256_storeu_ps(acc[i] + t * 16, a[i]), a[i] = _mm256_loadu_ps(acc[i] + t * 16 + 8);
                avx2_rows_n<K, N, 1, 0>(C, xk, a, k);
                for (int i = 0; i < N; ++i) _mm256_storeu_ps(acc[i] + t * 16 + 8, a[i]);
            }
        }
    }
}

// #188's band GEMM (decode_chunk + gemm_tile) on the AVX2 tier: a chunk of a band's byte sums decoded once into F32,
// then TB activations x 32 columns a pass, the sums in registers (12 of the 16 with TB 3) - each column's FMAs in the
// band kernel's order (k ascending; x w + a as band_avx2's s x + a), so the same bits as gemm_tile on AVX-512
template <int K, int R>
EXL3_AVX2_INLINE void avx2_decode_rows(const __m256i (&C)[K], float* wr, int t, const Avx2Consts& k) {
    if constexpr (R < 16) {
        _mm256_store_ps(wr + R * 128 + t * 16, avx2_sums<K, R, 0>(C, k));
        _mm256_store_ps(wr + R * 128 + t * 16 + 8, avx2_sums<K, R, 1>(C, k));
        avx2_decode_rows<K, R + 1>(C, wr, t, k);
    }
}
template <int K>
EXL3_AVX2 void decode_chunk_avx2(const Exl3Part& m, int tc0, int ks0, int ks1, float* wc /* (ks1 - ks0) 16 x 128 */) {
    constexpr int W = 8 * K;
    const size_t row_words = (size_t) (m.n / 16) * W;
    const Avx2Consts k = avx2_consts();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        float* wr = wc + (size_t) (ks - ks0) * 16 * 128;
        for (int t = 0; t < 8; ++t) {
            __m256i C[K];
            avx2_classes<K>(row + t * W, C);
            avx2_decode_rows<K, 0>(C, wr, t, k);
        }
    }
}
// acc[t][0..128) += sum_{k < kr} x[t][k] wc[k][..] for TB activations
template <int TB>
EXL3_AVX2 void gemm_tile_avx2(const float* wc, int kr, const float* const* x, float* const* acc) {
    for (int cb = 0; cb < 128; cb += 32) {
        __m256 a[TB][4];
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) a[t][j] = _mm256_loadu_ps(acc[t] + cb + j * 8);
        const float* w = wc + cb;
        for (int q = 0; q < kr; ++q, w += 128) {
            const __m256 w0 = _mm256_load_ps(w), w1 = _mm256_load_ps(w + 8), w2 = _mm256_load_ps(w + 16),
                         w3 = _mm256_load_ps(w + 24);
            for (int t = 0; t < TB; ++t) {
                const __m256 xv = _mm256_broadcast_ss(x[t] + q);
                a[t][0] = _mm256_fmadd_ps(xv, w0, a[t][0]);
                a[t][1] = _mm256_fmadd_ps(xv, w1, a[t][1]);
                a[t][2] = _mm256_fmadd_ps(xv, w2, a[t][2]);
                a[t][3] = _mm256_fmadd_ps(xv, w3, a[t][3]);
            }
        }
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) _mm256_storeu_ps(acc[t] + cb + j * 8, a[t][j]);
    }
}
template <int K>
EXL3_AVX2 void band_gemm_avx2(const Exl3Part& m, const float* const* xh, int n, int tc0, int nb, float* const* acc,
                              float* wc) {
    constexpr int KS = kGemmK / 16;
    constexpr int TB = 3;   // 12 sums + 4 weights of the 16 registers
    for (int t = 0; t < n; ++t) std::memset(acc[t], 0, (size_t) nb * 128 * sizeof(float));
    std::vector<float*> ab((size_t) n);
    for (int ks0 = 0; ks0 < m.k / 16; ks0 += KS) {
        const int ks1 = std::min(m.k / 16, ks0 + KS), kr = (ks1 - ks0) * 16;
        for (int bb = 0; bb < nb; ++bb) {
            decode_chunk_avx2<K>(m, tc0 + 8 * bb, ks0, ks1, wc);
            for (int t = 0; t < n; ++t) ab[(size_t) t] = acc[t] + bb * 128;
            float* const* ap = ab.data();
            int t = 0;
            for (; t + TB <= n; t += TB) {
                const float* xp[TB];
                for (int i = 0; i < TB; ++i) xp[i] = xh[t + i] + ks0 * 16;
                gemm_tile_avx2<TB>(wc, kr, xp, ap + t);
            }
            if (t < n) {
                const float* xp[TB];
                for (int i = 0; i < n - t; ++i) xp[i] = xh[t + i] + ks0 * 16;
                if (n - t == 1) gemm_tile_avx2<1>(wc, kr, xp, ap + t);
                else gemm_tile_avx2<2>(wc, kr, xp, ap + t);
            }
        }
    }
}

// had128 on 16 registers (exllamav3's hadamard_128_avx2): every butterfly takes the scalar loop's operands (a lane's
// partner by a permute; the lower lane a + b, the upper t - r = a - b), so the result is had128's bit for bit
EXL3_AVX2 void had128_avx2(float* v) {
    __m256 r[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + 8 * i);
    for (int i = 0; i < 16; ++i) {
        __m256 t = _mm256_permute_ps(r[i], 0b10110001);   // h = 1
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b10101010);
        t = _mm256_permute_ps(r[i], 0b01001110);          // h = 2
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11001100);
        t = _mm256_permute2f128_ps(r[i], r[i], 0x01);     // h = 4
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11110000);
    }
    for (int h = 1; h < 16; h <<= 1)   // h = 8 .. 64: whole registers
        for (int i = 0; i < 16; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const __m256 a = r[j], b = r[j + h];
                r[j] = _mm256_add_ps(a, b);
                r[j + h] = _mm256_sub_ps(a, b);
            }
    const __m256 s = _mm256_set1_ps(0.088388347648f);
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + 8 * i, _mm256_mul_ps(r[i], s));
}

// prepare_block_avx512 / band_out_avx512 on the AVX2 tier, the same operations in the same order: the FP16 scales by
// vcvtph2ps (exact), the block's sum in the same eight double lanes (lanes 0-7 of the 16-float steps' first half, 8-15
// of the second, added) and reduced as GCC's _mm512_reduce_add_pd does (upper four + lower four, then the two pairs,
// then the last two), band_out's FMA - the same bits as the AVX-512 tier
EXL3_AVX2 float prepare_block_avx2(const uint16_t* suh, const float* x, float* xh) {
    for (int i = 0; i < 128; i += 8) {
        const __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (suh + i)));
        _mm256_storeu_ps(xh + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sc));
    }
    had128_avx2(xh);
    __m256d s0a = _mm256_setzero_pd(), s0b = _mm256_setzero_pd(), s1a = _mm256_setzero_pd(), s1b = _mm256_setzero_pd();
    for (int i = 0; i < 128; i += 16) {
        s0a = _mm256_add_pd(s0a, _mm256_cvtps_pd(_mm_loadu_ps(xh + i)));
        s0b = _mm256_add_pd(s0b, _mm256_cvtps_pd(_mm_loadu_ps(xh + i + 4)));
        s1a = _mm256_add_pd(s1a, _mm256_cvtps_pd(_mm_loadu_ps(xh + i + 8)));
        s1b = _mm256_add_pd(s1b, _mm256_cvtps_pd(_mm_loadu_ps(xh + i + 12)));
    }
    const __m256d lo = _mm256_add_pd(s0a, s1a), hi = _mm256_add_pd(s0b, s1b);   // the 8 lanes of s0 + s1
    const __m256d t3 = _mm256_add_pd(hi, lo);
    const __m128d t6 = _mm_add_pd(_mm256_extractf128_pd(t3, 1), _mm256_castpd256_pd128(t3));
    return (float) (_mm_cvtsd_f64(t6) + _mm_cvtsd_f64(_mm_unpackhi_pd(t6, t6)));
}
EXL3_AVX2 void band_out_avx2(const float* acc, float ki, float kz, const uint16_t* svh, float* y) {
    const __m256 vk = _mm256_set1_ps(ki), vz = _mm256_set1_ps(kz);
    for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(acc + i), vk, vz));
    had128_avx2(y);
    for (int i = 0; i < 128; i += 8) {
        const __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (svh + i)));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), sc));
    }
}

// AVX-512 F and BW with FMA, the OS saving the state (STRATA_FORCE_AVX2 is the tier choice's, below)
// ---------------------------------------------------------------- X1: int16 activations
// The activations of each 128-input block as int16 q (|q| <= 32767) with one F32 scale (exl3_cpu_quantize); a weight's
// byte sum bs (0..1020) times q summed EXACTLY in int32 over 64 inputs (four 16-input slices: 1020 * 32767 * 64 =
// 2.139e9 < 2^31), then acc = fma(float(sum), scale, acc) - one rounding per 64 inputs a column, groups in input order.
// Every tier computes the same integers and the same flushes, so the same bits; the scalar loop is the definition.
constexpr int kX1Group = 4;    // slices per int32 sum
constexpr int kX1Chunk = 32;   // tile columns whose int32 sums a pass keeps (N x 512 ints)

template <int Q>
void x1_scalar(const Exl3Part& m, const int16_t* const* q, const float* const* scale, int n, int ks0, int ks1, int t0,
               int t1, float* const* acc) {
    constexpr int W = 4 * Q;
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    const int ld = m.n / 16;
    for (int i = 0; i < n; ++i)
        for (int c = 16 * t0; c < 16 * t1; ++c) acc[i][c] = 0.0f;
    for (int g = ks0; g < ks1; g += kX1Group)
        for (int t = t0; t < t1; ++t) {
            int32_t part[kExl3CpuMaxN][16] = {};
            for (int ks = g; ks < g + kX1Group; ++ks) {
                const uint32_t* w = m.trellis + ((size_t) ks * ld + t) * W;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c) {
                        const uint64_t a = w[T.i0[r][c]], b = w[T.i1[r][c]];
                        const uint32_t st = (uint32_t) (((a << 32) | b) >> T.sr[r][c]) & 0xffffu;
                        const uint32_t x = st * kMul1;
                        const int32_t bs = (int32_t) ((x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24));
                        for (int i = 0; i < n; ++i) part[i][c] += bs * q[i][ks * 16 + r];
                    }
            }
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < 16; ++c)
                    acc[i][16 * t + c] = std::fma((float) part[i][c], scale[i][g / 8], acc[i][16 * t + c]);
        }
}

#if defined(EXL3_X86)
#define EXL3_AVX512_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni,fma")))
// Rows r0, r0 + 1, r0 + 8, r0 + 9 (r0 = 0, 2, 4, 6) of a column are 4 consecutive steps p .. p + 3 (p even; the
// tensor-core order), whose windows end within 16 + 3 K (+ 2 at a half rate) <= 31 bits at rates <= 5 bits: ONE 32-bit
// funnel per column (the window ending with step p + 3), each row's state a constant shift of it (exllamav3's dq8
// grouping, here across the 16 columns of a row) - against two gathers and two variable shifts a row.
template <int Q>
struct GrpTab {
    int32_t i0[4][16] = {}, i1[4][16] = {}, sr[4][16] = {}, sl[4][16] = {};
    uint16_t hi0[4] = {}, hi1[4] = {};   // columns whose word is >= 32 (5 bits: words 32 .. 39, in p2)
};
template <int Q>
constexpr GrpTab<Q> make_grptab() {
    GrpTab<Q> t{};
    constexpr int W = 4 * Q;
    for (int g = 0; g < 4; ++g)
        for (int c = 0; c < 16; ++c) {
            const int lane = 4 * (c & 7) + g, p = lane * 8 + 4 * (c >> 3) + 3;   // the group's last step
            const int b1 = (((p + 1) * Q) >> 1) + 128 * Q, i1 = (b1 - 1) >> 5;
            t.i1[g][c] = i1 % W;
            t.i0[g][c] = (i1 + W - 1) % W;
            t.sr[g][c] = ((i1 + 1) << 5) - b1;
            t.sl[g][c] = 32 - t.sr[g][c];
            if (t.i0[g][c] >= 32) t.hi0[g] = (uint16_t) (t.hi0[g] | (1u << c));
            if (t.i1[g][c] >= 32) t.hi1[g] = (uint16_t) (t.hi1[g] | (1u << c));
        }
    return t;
}
// the shift of row r0 + d (d = 0, 1, 8, 9) in its group's 32-bit funnel
template <int Q>
constexpr int grp_shift(int d) {
    constexpr int K = Q / 2, h = Q % 2;
    return d == 9 ? 0 : d == 8 ? K + h : d == 1 ? 2 * K + h : 3 * K + 2 * h;
}
template <int Q>
EXL3_AVX512 inline __m512i x1_grp512(const GrpTab<Q>& G, int g, __m512i p0, __m512i p1, __m512i p2) {
    static_assert(4 * Q <= 48, "a group's words in p0 .. p2");
    const __m512i ia = _mm512_loadu_si512((const void*) G.i0[g]), ib = _mm512_loadu_si512((const void*) G.i1[g]);
    __m512i wa = _mm512_permutex2var_epi32(p0, ia, p1), wb = _mm512_permutex2var_epi32(p0, ib, p1);
    if constexpr (4 * Q > 32) {
        if (G.hi0[g] != 0) wa = _mm512_mask_permutexvar_epi32(wa, (__mmask16) G.hi0[g], ia, p2);
        if (G.hi1[g] != 0) wb = _mm512_mask_permutexvar_epi32(wb, (__mmask16) G.hi1[g], ib, p2);
    }
    return _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) G.sr[g])),
                           _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) G.sl[g])));
}
// Past 5 bits four steps no longer fit a funnel, two do: rows 2j and 2j + 1 of a column are steps p and p + 1 (p even),
// whose windows end K + h apart - one 32-bit funnel ending with step p + 1 a column (the words before and at its end,
// always two), row 2j + 1 its low 16 bits and row 2j those K + h higher: 8 funnels a tile, against 16 a row at a time
template <int Q>
struct PairTab {
    int32_t i0[8][16] = {}, i1[8][16] = {}, sr[8][16] = {}, sl[8][16] = {};
    uint16_t hi0[8] = {}, hi1[8] = {};   // columns whose word is in the second register pair (>= 32)
};
template <int Q>
constexpr PairTab<Q> make_pairtab() {
    PairTab<Q> t{};
    constexpr int W = 4 * Q;
    const auto inv = make_inv();
    for (int j = 0; j < 8; ++j)
        for (int c = 0; c < 16; ++c) {
            const int p = inv[(size_t) ((2 * j + 1) * 16 + c)];   // row 2j + 1's step (odd)
            const int b1 = (((p + 1) * Q) >> 1) + 128 * Q, i1 = (b1 - 1) >> 5;
            t.i1[j][c] = i1 % W;
            t.i0[j][c] = (i1 + W - 1) % W;
            t.sr[j][c] = ((i1 + 1) << 5) - b1;
            t.sl[j][c] = 32 - t.sr[j][c];
            if (t.i0[j][c] >= 32) t.hi0[j] = (uint16_t) (t.hi0[j] | (1u << c));
            if (t.i1[j][c] >= 32) t.hi1[j] = (uint16_t) (t.hi1[j] | (1u << c));
        }
    return t;
}
template <int Q>
EXL3_AVX512 inline __m512i x1_pair_words(const int32_t (&idx)[16], uint16_t hi, __m512i p0, __m512i p1, __m512i p2,
                                         __m512i p3) {
    const __m512i ix = _mm512_loadu_si512((const void*) idx);
    __m512i v = _mm512_permutex2var_epi32(p0, ix, p1);
    if constexpr (4 * Q > 48) {
        if (hi != 0) v = _mm512_mask_blend_epi32((__mmask16) hi, v, _mm512_permutex2var_epi32(p2, ix, p3));
    } else if constexpr (4 * Q > 32) {
        if (hi != 0) v = _mm512_mask_permutexvar_epi32(v, (__mmask16) hi, ix, p2);
    }
    return v;
}
template <int Q>
EXL3_AVX512 inline __m512i x1_pair512(const PairTab<Q>& P, int j, __m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i wa = x1_pair_words<Q>(P.i0[j], P.hi0[j], p0, p1, p2, p3);
    const __m512i wb = x1_pair_words<Q>(P.i1[j], P.hi1[j], p0, p1, p2, p3);
    return _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) P.sr[j])),
                           _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) P.sl[j])));
}
template <int SH>
EXL3_AVX512 inline __m512i x1_ubs_sh(__m512i t) {
    const __m512i st = _mm512_and_si512(_mm512_srli_epi32(t, SH), _mm512_set1_epi32(0xffff));
    return _mm512_maddubs_epi16(_mm512_mullo_epi32(st, _mm512_set1_epi32((int) kMul1)), _mm512_set1_epi8(1));
}
// two rows' states (shifts S0 and S1 in the funnel) in a column's 16-bit halves, S0's low: each state times kMul1 mod
// 2^32 by 16-bit multiplies (low half s * Klo, high half its high bits + s * Khi), the four bytes summed into the
// half: one vpdpwssd against (q_S0 | q_S1 << 16) then adds both rows' products (the same int32 sums as a row at a time)
template <int S0, int S1>
EXL3_AVX512 inline __m512i x1_pair_sh(__m512i t) {
    static_assert(S0 <= 16 && S1 <= 16, "a row's 16 bits within the 32-bit funnel");
    const __m512i st = _mm512_mask_blend_epi16((__mmask32) 0xAAAAAAAAu, _mm512_srli_epi32(t, S0), _mm512_slli_epi32(t, 16 - S1));
    const __m512i klo = _mm512_set1_epi16((short) (kMul1 & 0xffffu)), khi = _mm512_set1_epi16((short) (kMul1 >> 16));
    const __m512i lo = _mm512_mullo_epi16(st, klo);
    const __m512i hi = _mm512_add_epi16(_mm512_mulhi_epu16(st, klo), _mm512_mullo_epi16(st, khi));
    const __m512i ones8 = _mm512_set1_epi8(1);
    return _mm512_add_epi16(_mm512_maddubs_epi16(lo, ones8), _mm512_maddubs_epi16(hi, ones8));
}

// the tier's body: VNNI's vpdpwssd or vpmaddwd + vpaddd (the same int32 sums)
#define EXL3_X1_512_BODY(DOT)                                                                                          \
    constexpr int W = 4 * Q;                                                                                           \
    constexpr auto ld_mask = [](int n) -> __mmask16 {                                                                  \
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);                 \
    };                                                                                                                 \
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);             \
    const int ld = m.n / 16;                                                                                           \
    const size_t row_words = (size_t) ld * W;                                                                          \
    alignas(64) int32_t part[N][kX1Chunk * 16];                                                                        \
    for (int c0 = t0; c0 < t1; c0 += kX1Chunk) {                                                                       \
        const int c1 = std::min(t1, c0 + kX1Chunk);                                                                    \
        for (int i = 0; i < N; ++i)                                                                                    \
            for (int t = c0; t < c1; ++t) _mm512_storeu_ps(acc[i] + 16 * t, _mm512_setzero_ps());                      \
        for (int g = ks0; g < ks1; g += kX1Group) {                                                                    \
            for (int ks = g; ks < g + kX1Group; ++ks) {                                                                \
                int32_t qq[N][16], qp[N][8];                                                                           \
                for (int i = 0; i < N; ++i) {                                                                          \
                    for (int r = 0; r < 16; ++r) {                                                                     \
                        const uint32_t v = (uint16_t) q[i][ks * 16 + r];                                               \
                        qq[i][r] = (int32_t) (v | (v << 16));                                                          \
                    }                                                                                                  \
                    if constexpr (N >= 2) for (int g = 0; g < 4; ++g) { /* rows 2g | 2g+1 << 16, 2g+8 | 2g+9 << 16 */ \
                        qp[i][2 * g] = (int32_t) ((uint16_t) q[i][ks * 16 + 2 * g] | (uint32_t) (uint16_t) q[i][ks * 16 + 2 * g + 1] << 16); \
                        qp[i][2 * g + 1] = (int32_t) ((uint16_t) q[i][ks * 16 + 2 * g + 8] | (uint32_t) (uint16_t) q[i][ks * 16 + 2 * g + 9] << 16); \
                    }                                                                                                  \
                }                                                                                                      \
                const uint32_t* row = m.trellis + (size_t) ks * row_words;                                             \
                for (int t = c0; t < c1; ++t) {                                                                        \
                    const uint32_t* w = row + (size_t) t * W;                                                          \
                    _mm_prefetch((const char*) (w + (t + 8 < c1 ? 8 * W : row_words)), _MM_HINT_T0);                   \
                    const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);                                                \
                    const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();             \
                    const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();             \
                    const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();             \
                    __m512i a[N];                                                                                      \
                    for (int i = 0; i < N; ++i)                                                                        \
                        a[i] = ks == g ? _mm512_setzero_si512() : _mm512_load_si512(part[i] + 16 * (t - c0));          \
                    if constexpr (Q <= 10) {                                                                           \
                        static constexpr GrpTab<Q> GT = make_grptab<Q>();                                              \
                        _Pragma("GCC unroll 4") for (int g = 0; g < 4; ++g) {                                          \
                            const __m512i tt = x1_grp512<Q>(GT, g, p0, p1, p2);                                        \
                            if constexpr (N >= 2) { /* two rows a dot: fewer dots than the 16-bit decode costs */      \
                                const __m512i v01 = x1_pair_sh<grp_shift<Q>(0), grp_shift<Q>(1)>(tt);                  \
                                const __m512i v89 = x1_pair_sh<grp_shift<Q>(8), grp_shift<Q>(9)>(tt);                  \
                                _Pragma("GCC unroll 8") for (int i = 0; i < N; ++i) {                                  \
                                    a[i] = DOT(a[i], v01, _mm512_set1_epi32(qp[i][2 * g]));                            \
                                    a[i] = DOT(a[i], v89, _mm512_set1_epi32(qp[i][2 * g + 1]));                        \
                                }                                                                                      \
                            } else {                                                                                   \
                                const __m512i u0 = x1_ubs_sh<grp_shift<Q>(0)>(tt), u1 = x1_ubs_sh<grp_shift<Q>(1)>(tt); \
                                const __m512i u8 = x1_ubs_sh<grp_shift<Q>(8)>(tt), u9 = x1_ubs_sh<grp_shift<Q>(9)>(tt); \
                                a[0] = DOT(a[0], u0, _mm512_set1_epi32(qq[0][2 * g]));                                 \
                                a[0] = DOT(a[0], u1, _mm512_set1_epi32(qq[0][2 * g + 1]));                             \
                                a[0] = DOT(a[0], u8, _mm512_set1_epi32(qq[0][2 * g + 8]));                             \
                                a[0] = DOT(a[0], u9, _mm512_set1_epi32(qq[0][2 * g + 9]));                             \
                            }                                                                                          \
                        }                                                                                              \
                    } else { /* two rows a funnel (the int32 sums do not depend on the rows' order) */                 \
                        static constexpr PairTab<Q> PT = make_pairtab<Q>();                                            \
                        _Pragma("GCC unroll 8") for (int j = 0; j < 8; ++j) {                                          \
                            const __m512i tt = x1_pair512<Q>(PT, j, p0, p1, p2, p3);                                   \
                            const __m512i u1 = x1_ubs_sh<0>(tt), u0 = x1_ubs_sh<grp_shift<Q>(8)>(tt);                  \
                            _Pragma("GCC unroll 8") for (int i = 0; i < N; ++i) {                                      \
                                a[i] = DOT(a[i], u1, _mm512_set1_epi32(qq[i][2 * j + 1]));                             \
                                a[i] = DOT(a[i], u0, _mm512_set1_epi32(qq[i][2 * j]));                                 \
                            }                                                                                          \
                        }                                                                                              \
                    }                                                                                                  \
                    for (int i = 0; i < N; ++i) _mm512_store_si512(part[i] + 16 * (t - c0), a[i]);                     \
                }                                                                                                      \
            }                                                                                                          \
            for (int i = 0; i < N; ++i) {                                                                              \
                const __m512 sc = _mm512_set1_ps(scale[i][g / 8]);                                                     \
                for (int t = c0; t < c1; ++t) {                                                                        \
                    float* o = acc[i] + 16 * t;                                                                        \
                    _mm512_storeu_ps(o, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(part[i] + 16 * (t - c0))), sc, \
                                                        _mm512_loadu_ps(o)));                                          \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    }

#define EXL3_DOT_VNNI(a, u, q) _mm512_dpwssd_epi32(a, u, q)
#define EXL3_DOT_BW(a, u, q) _mm512_add_epi32(a, _mm512_madd_epi16(u, q))
template <int Q, int N>
EXL3_AVX512_VNNI void x1_avx512_vnni(const Exl3Part& m, const int16_t* const* q, const float* const* scale, int ks0,
                                     int ks1, int t0, int t1, float* const* acc) {
    EXL3_X1_512_BODY(EXL3_DOT_VNNI)
}
template <int Q, int N>
EXL3_AVX512 void x1_avx512_bw(const Exl3Part& m, const int16_t* const* q, const float* const* scale, int ks0, int ks1,
                              int t0, int t1, float* const* acc) {
    EXL3_X1_512_BODY(EXL3_DOT_BW)
}
#undef EXL3_X1_512_BODY

// AVX2: a tile row's two halves; whole rates from the word classes (avx2_ubs), half rates by gathers from the tile
template <int Q, int R, int H>
EXL3_AVX2_INLINE __m256i x1_ubs_gather(const uint32_t* w, const Avx2Consts& k) {
    static constexpr RowTab<Q> T = make_rowtab<Q>();
    const __m256i i0 = _mm256_loadu_si256((const __m256i*) (T.i0[R] + 8 * H));
    const __m256i i1 = _mm256_loadu_si256((const __m256i*) (T.i1[R] + 8 * H));
    const __m256i wa = _mm256_i32gather_epi32((const int*) w, i0, 4), wb = _mm256_i32gather_epi32((const int*) w, i1, 4);
    const __m256i st =
        _mm256_and_si256(_mm256_or_si256(_mm256_srlv_epi32(wb, _mm256_loadu_si256((const __m256i*) (T.sr[R] + 8 * H))),
                                         _mm256_sllv_epi32(wa, _mm256_loadu_si256((const __m256i*) (T.sl[R] + 8 * H)))),
                         k.low16);
    return _mm256_maddubs_epi16(_mm256_mullo_epi32(st, k.mult), k.ones8);
}
template <int Q, int N, int R>
EXL3_AVX2_INLINE void x1_rows_avx2(const uint32_t* w, const __m256i* C, const int32_t (&qq)[N][16], __m256i (&lo)[N],
                                   __m256i (&hi)[N], const Avx2Consts& k) {
    if constexpr (R < 16) {
        __m256i u0, u1;
        if constexpr (Q % 2 == 0) {
            using CA = const __m256i[Q / 2];
            u0 = avx2_ubs<Q / 2, R, 0>(*reinterpret_cast<CA*>(C), k);
            u1 = avx2_ubs<Q / 2, R, 1>(*reinterpret_cast<CA*>(C), k);
        } else {
            u0 = x1_ubs_gather<Q, R, 0>(w, k);
            u1 = x1_ubs_gather<Q, R, 1>(w, k);
        }
        for (int i = 0; i < N; ++i) {
            const __m256i qv = _mm256_set1_epi32(qq[i][R]);
            lo[i] = _mm256_add_epi32(lo[i], _mm256_madd_epi16(u0, qv));
            hi[i] = _mm256_add_epi32(hi[i], _mm256_madd_epi16(u1, qv));
        }
        x1_rows_avx2<Q, N, R + 1>(w, C, qq, lo, hi, k);
    }
}
template <int Q, int N>
EXL3_AVX2 void x1_avx2(const Exl3Part& m, const int16_t* const* q, const float* const* scale, int ks0, int ks1, int t0,
                       int t1, float* const* acc) {
    constexpr int W = 4 * Q, NC = Q % 2 == 0 ? Q / 2 : 1;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    alignas(32) int32_t part[N][kX1Chunk * 16];
    for (int c0 = t0; c0 < t1; c0 += kX1Chunk) {
        const int c1 = std::min(t1, c0 + kX1Chunk);
        for (int i = 0; i < N; ++i)
            for (int c = 16 * c0; c < 16 * c1; c += 8) _mm256_storeu_ps(acc[i] + c, _mm256_setzero_ps());
        for (int g = ks0; g < ks1; g += kX1Group) {
            for (int ks = g; ks < g + kX1Group; ++ks) {
                int32_t qq[N][16];
                for (int i = 0; i < N; ++i)
                    for (int r = 0; r < 16; ++r) {
                        const uint32_t v = (uint16_t) q[i][ks * 16 + r];
                        qq[i][r] = (int32_t) (v | (v << 16));
                    }
                const uint32_t* row = m.trellis + (size_t) ks * row_words;
                for (int t = c0; t < c1; ++t) {
                    const uint32_t* w = row + (size_t) t * W;
                    _mm_prefetch((const char*) (w + (t + 8 < c1 ? 8 * W : row_words)), _MM_HINT_T0);
                    __m256i C[NC];
                    if constexpr (Q % 2 == 0) avx2_classes<Q / 2>(w, C);
                    __m256i lo[N], hi[N];
                    for (int i = 0; i < N; ++i) {
                        int32_t* pp = part[i] + 16 * (t - c0);
                        lo[i] = ks == g ? _mm256_setzero_si256() : _mm256_load_si256((const __m256i*) pp);
                        hi[i] = ks == g ? _mm256_setzero_si256() : _mm256_load_si256((const __m256i*) (pp + 8));
                    }
                    x1_rows_avx2<Q, N, 0>(w, C, qq, lo, hi, k);
                    for (int i = 0; i < N; ++i) {
                        int32_t* pp = part[i] + 16 * (t - c0);
                        _mm256_store_si256((__m256i*) pp, lo[i]);
                        _mm256_store_si256((__m256i*) (pp + 8), hi[i]);
                    }
                }
            }
            for (int i = 0; i < N; ++i) {
                const __m256 sc = _mm256_set1_ps(scale[i][g / 8]);
                for (int c = 16 * c0; c < 16 * c1; c += 8) {
                    const __m256 v = _mm256_cvtepi32_ps(_mm256_load_si256((const __m256i*) (part[i] + c - 16 * c0)));
                    _mm256_storeu_ps(acc[i] + c, _mm256_fmadd_ps(v, sc, _mm256_loadu_ps(acc[i] + c)));
                }
            }
        }
    }
}
#endif

bool cpu_avx512_exl3() {
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return false;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u) || !((r[2] >> 12) & 1u)) return false;   // OSXSAVE, FMA
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0xE6) != 0xE6) return false;   // the OS saves the AVX-512 state
    cpuid(7, 0);
    return ((r[1] >> 16) & 1u) && ((r[1] >> 30) & 1u);   // AVX-512F, AVX-512BW
}
// F16C (the AVX2 tier's FP16 scale conversions; every AVX2 CPU has it, asked anyway)
bool cpu_f16c() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 1, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
#endif
    return ((r[2] >> 29) & 1u) != 0;
}
// AVX-512 VNNI (the X1 tier's vpdpwssd), on a CPU that runs the AVX-512 tier
bool cpu_avx512_vnni() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 7, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
    return cpu_avx512_exl3() && ((r[2] >> 11) & 1u) != 0;
}
#endif

// the tiers this CPU runs (bit t: tier t - 0 scalar, 1 AVX2 + FMA + F16C, 2 AVX-512 F/BW), and the one the lane takes:
// the widest, but AVX2 on an AVX-512 CPU with STRATA_FORCE_AVX2=1 (to compare the two vector tiers)
int tier_mask() {
    static const int mask = [] {
        int t = 1;
#if defined(EXL3_X86)
        if (cpu_avx2_ok() && cpu_f16c()) t |= 2;
        if (cpu_avx512_exl3()) t |= 4;
#endif
        return t;
    }();
    return mask;
}
int detect_tier() {
    const int t = tier_mask();
    const char* f = std::getenv("STRATA_FORCE_AVX2");
    if ((t & 4) && !(f != nullptr && f[0] == '1')) return 2;
    return (t & 2) ? 1 : 0;
}

// f(std::integral_constant<int, Q>) for the rates the kernels take (exl3::rate_ok); false for any other
template <class F>
bool on_rate(int Q, F&& f) {
    switch (Q) {
#define EXL3_RATE(R) \
    case R: f(std::integral_constant<int, R>{}); return true;
        EXL3_RATE(2) EXL3_RATE(3) EXL3_RATE(4) EXL3_RATE(5) EXL3_RATE(6) EXL3_RATE(7) EXL3_RATE(8) EXL3_RATE(9) EXL3_RATE(10) EXL3_RATE(11)
        EXL3_RATE(12) EXL3_RATE(13) EXL3_RATE(14) EXL3_RATE(15) EXL3_RATE(16)
#undef EXL3_RATE
        default: return false;
    }
}

// f(std::integral_constant<int, N>) for N = n in 1..kExl3CpuMaxN
template <class F>
void on_n(int n, F&& f) {
    switch (n) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}

// the X1 tiers: 0 scalar, 1 AVX2, 2 AVX-512 BW, 3 AVX-512 VNNI (the same bits); the widest the vector tier allows
int x1_tier_mask() {
    int t = 1;
#if defined(EXL3_X86)
    const int v = tier_mask();
    if (v & 2) t |= 2;
    if (v & 4) t |= 4;
    if ((v & 4) && cpu_avx512_vnni()) t |= 8;
#endif
    return t;
}
template <int Q>
void x1_on(int tier, const Exl3Part& m, const int16_t* const* q, const float* const* scale, int n, int ks0, int ks1,
           int t0, int t1, float* const* acc) {
#if defined(EXL3_X86)
    if (tier >= 1) {
        on_n(n, [&](auto nn) {
            constexpr int N = decltype(nn)::value;
            if (tier == 3) x1_avx512_vnni<Q, N>(m, q, scale, ks0, ks1, t0, t1, acc);
            else if (tier == 2) x1_avx512_bw<Q, N>(m, q, scale, ks0, ks1, t0, t1, acc);
            else x1_avx2<Q, N>(m, q, scale, ks0, ks1, t0, t1, acc);
        });
        return;
    }
#endif
    x1_scalar<Q>(m, q, scale, n, ks0, ks1, t0, t1, acc);
}
bool x1_run(int tier, const Exl3Part& m, const int16_t* const* q, const float* const* scale, int n, int ks0, int ks1,
            int c0, int c1, float* const* acc) {
    if (ks0 % kX1Group != 0 || ks1 % kX1Group != 0 || c0 % 16 != 0 || c1 % 16 != 0 || ks0 >= ks1 || c0 >= c1 ||
        !(x1_tier_mask() >> tier & 1))
        return false;
    for (int i0 = 0; i0 < n; i0 += kExl3CpuMaxN) {
        const int c = std::min(kExl3CpuMaxN, n - i0);
        if (!on_rate(m.K2, [&](auto qq) {
                x1_on<decltype(qq)::value>(tier, m, q + i0, scale + i0, c, ks0, ks1, c0 / 16, c1 / 16, acc + i0);
            }))
            return false;
    }
    return true;
}

// Q: the rate in half bits.  The AVX2 kernels take the whole-bit rates (their word classes need K bits a step); at
// half-integer rates an AVX2-only CPU runs the scalar loop (the same bits, slower).
template <int Q>
void band_on(int tier, const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* acc) {
#if defined(EXL3_X86)
    if (tier == 2) {
        band_avx512<Q>(m, xh, tc0, ks0, ks1, acc);
        return;
    }
    if constexpr (Q % 2 == 0) {
        if (tier == 1) {
            band_avx2<Q / 2>(m, xh, tc0, ks0, ks1, acc);
            return;
        }
    }
#endif
    band_scalar<Q>(m, xh, tc0, ks0, ks1, acc);
}

// n activations (1..kExl3CpuMaxN) on one band
template <int Q>
void band_on_n(int tier, const Exl3Part& m, const float* const* xh, int n, int tc0, int ks0, int ks1,
               float* const* acc) {
#if defined(EXL3_X86)
    if (tier == 2 && n > 1) {
        switch (n) {
            case 2: band_avx512_n<Q, 2>(m, xh, tc0, ks0, ks1, acc); return;
            case 3: band_avx512_n<Q, 3>(m, xh, tc0, ks0, ks1, acc); return;
            case 4: band_avx512_n<Q, 4>(m, xh, tc0, ks0, ks1, acc); return;
            case 5: band_avx512_n<Q, 5>(m, xh, tc0, ks0, ks1, acc); return;
            case 6: band_avx512_n<Q, 6>(m, xh, tc0, ks0, ks1, acc); return;
            case 7: band_avx512_n<Q, 7>(m, xh, tc0, ks0, ks1, acc); return;
            default: band_avx512_n<Q, 8>(m, xh, tc0, ks0, ks1, acc); return;
        }
    }
    if constexpr (Q % 2 == 0) {
        if (tier == 1 && n > 1) {
            switch (n) {
                case 2: band_avx2_n<Q / 2, 2>(m, xh, tc0, ks0, ks1, acc); return;
                case 3: band_avx2_n<Q / 2, 3>(m, xh, tc0, ks0, ks1, acc); return;
                case 4: band_avx2_n<Q / 2, 4>(m, xh, tc0, ks0, ks1, acc); return;
                case 5: band_avx2_n<Q / 2, 5>(m, xh, tc0, ks0, ks1, acc); return;
                case 6: band_avx2_n<Q / 2, 6>(m, xh, tc0, ks0, ks1, acc); return;
                case 7: band_avx2_n<Q / 2, 7>(m, xh, tc0, ks0, ks1, acc); return;
                default: band_avx2_n<Q / 2, 8>(m, xh, tc0, ks0, ks1, acc); return;
            }
        }
    }
#endif
    for (int i = 0; i < n; ++i) band_on<Q>(tier, m, xh[i], tc0, ks0, ks1, acc[i]);
}

// a split-K piece's tile columns [t0, t1) for n activations (1..kExl3CpuMaxN); the scalar loop: each band's
// band_scalar (t0, t1 multiples of 8 there)
template <int Q>
void rows_on_n(int tier, const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
               float* const* acc) {
#if defined(EXL3_X86)
    if (tier == 2) {
        switch (n) {
            case 1: rows_avx512_n<Q, 1>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 2: rows_avx512_n<Q, 2>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 3: rows_avx512_n<Q, 3>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 4: rows_avx512_n<Q, 4>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 5: rows_avx512_n<Q, 5>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 6: rows_avx512_n<Q, 6>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 7: rows_avx512_n<Q, 7>(m, xh, ks0, ks1, t0, t1, acc); return;
            default: rows_avx512_n<Q, 8>(m, xh, ks0, ks1, t0, t1, acc); return;
        }
    }
    if constexpr (Q % 2 == 0) {
        if (tier == 1) {
            switch (n) {
                case 1: rows_avx2_n<Q / 2, 1>(m, xh, ks0, ks1, t0, t1, acc); return;
                case 2: rows_avx2_n<Q / 2, 2>(m, xh, ks0, ks1, t0, t1, acc); return;
                case 3: rows_avx2_n<Q / 2, 3>(m, xh, ks0, ks1, t0, t1, acc); return;
                case 4: rows_avx2_n<Q / 2, 4>(m, xh, ks0, ks1, t0, t1, acc); return;
                case 5: rows_avx2_n<Q / 2, 5>(m, xh, ks0, ks1, t0, t1, acc); return;
                case 6: rows_avx2_n<Q / 2, 6>(m, xh, ks0, ks1, t0, t1, acc); return;
                case 7: rows_avx2_n<Q / 2, 7>(m, xh, ks0, ks1, t0, t1, acc); return;
                default: rows_avx2_n<Q / 2, 8>(m, xh, ks0, ks1, t0, t1, acc); return;
            }
        }
    }
#endif
    for (int i = 0; i < n; ++i)
        for (int c0 = 16 * t0; c0 < 16 * t1; c0 += 128) band_scalar<Q>(m, xh[i], c0 / 16, ks0, ks1, acc[i] + c0);
}

void band_acc_tier(int tier, const Exl3Part& m, const float* xh, int c0, int ks0, int ks1, float* acc) {
    const int tc0 = c0 / 16;
    if (!on_rate(m.K2, [&](auto q) { band_on<decltype(q)::value>(tier, m, xh, tc0, ks0, ks1, acc); }))
        for (int i = 0; i < 128; ++i) acc[i] = 0.0f;
}

void band_acc_n_tier(int tier, const Exl3Part& m, const float* const* xh, int n, int c0, int ks0, int ks1,
                     float* const* acc) {
    const int tc0 = c0 / 16;
    for (int i0 = 0; i0 < n; i0 += kExl3CpuMaxN) {
        const int c = std::min(kExl3CpuMaxN, n - i0);
        if (!on_rate(m.K2, [&](auto q) { band_on_n<decltype(q)::value>(tier, m, xh + i0, c, tc0, ks0, ks1, acc + i0); }))
            for (int i = 0; i < c; ++i)
                for (int j = 0; j < 128; ++j) acc[i0 + i][j] = 0.0f;
    }
}

}  // namespace

int exl3_cpu_tier() {
    static const int tier = detect_tier();
    return tier;
}

bool exl3_cpu_vector() { return exl3_cpu_tier() > 0; }

float exl3_cpu_prepare_block(const uint16_t* suh, const float* x, float* xh) {
#if defined(EXL3_X86)
    if (exl3_cpu_tier() == 2) return prepare_block_avx512(suh, x, xh);
    if (exl3_cpu_tier() == 1) return prepare_block_avx2(suh, x, xh);
#endif
    for (int i = 0; i < 128; ++i) xh[i] = x[i] * f32_from_f16(suh[i]);
    had128(xh);
    double sum = 0.0;
    for (int i = 0; i < 128; ++i) sum += xh[i];
    return (float) sum;
}

float exl3_cpu_prepare(const Exl3Part& m, const float* x, float* xh) {
    double sum = 0.0;
    for (int b = 0; b < m.k; b += 128) sum += exl3_cpu_prepare_block(m.suh + b, x + b, xh + b);
    return (float) sum;
}

void exl3_cpu_band_acc(const Exl3Part& m, const float* xh, int c0, int ks0, int ks1, float* acc) {
    band_acc_tier(exl3_cpu_tier(), m, xh, c0, ks0, ks1, acc);
}

void exl3_cpu_band_acc_n(const Exl3Part& m, const float* const* xh, int n, int c0, int ks0, int ks1,
                         float* const* acc) {
    band_acc_n_tier(exl3_cpu_tier(), m, xh, n, c0, ks0, ks1, acc);
}

bool exl3_cpu_band_acc_on(int tier, const Exl3Part& m, const float* const* xh, int n, int c0, int ks0, int ks1,
                          float* const* acc) {
    if (tier < 0 || tier > 2 || ((tier_mask() >> tier) & 1) == 0 || n < 1) return false;
    if (n == 1) band_acc_tier(tier, m, xh[0], c0, ks0, ks1, acc[0]);
    else band_acc_n_tier(tier, m, xh, n, c0, ks0, ks1, acc);
    return true;
}

void exl3_cpu_rows_acc_cols_n(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int c0, int c1,
                              float* const* acc) {
    const int tier = exl3_cpu_tier();
    const int t0 = c0 / 16, t1 = c1 / 16;
    for (int i0 = 0; i0 < n; i0 += kExl3CpuMaxN) {
        const int c = std::min(kExl3CpuMaxN, n - i0);
        if (!on_rate(m.K2, [&](auto q) { rows_on_n<decltype(q)::value>(tier, m, xh + i0, c, ks0, ks1, t0, t1, acc + i0); }))
            for (int i = 0; i < c; ++i)
                for (int j = c0; j < c1; ++j) acc[i0 + i][j] = 0.0f;
    }
}

void exl3_cpu_rows_acc_n(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, float* const* acc) {
    exl3_cpu_rows_acc_cols_n(m, xh, n, ks0, ks1, 0, m.n, acc);
}

size_t exl3_cpu_gemm_scratch() { return (size_t) kGemmK * 128; }

void exl3_cpu_band_gemm(const Exl3Part& m, const float* const* xh, int n, int c0, int nb, float* const* acc,
                        float* wc) {
#if defined(EXL3_X86)
    if (exl3_cpu_tier() == 2 &&
        on_rate(m.K2, [&](auto q) { band_gemm_avx512<decltype(q)::value>(m, xh, n, c0 / 16, nb, acc, wc); }))
        return;
    if (exl3_cpu_tier() == 1 && m.K2 % 2 == 0 && on_rate(m.K2, [&](auto q) {
            if constexpr (decltype(q)::value % 2 == 0) band_gemm_avx2<decltype(q)::value / 2>(m, xh, n, c0 / 16, nb, acc, wc);
        }))
        return;
#endif
    (void) wc;
    for (int i = 0; i < n; ++i)
        for (int b = 0; b < nb; ++b) exl3_cpu_band_acc(m, xh[i], c0 + 128 * b, 0, m.k / 16, acc[i] + 128 * b);
}

void exl3_cpu_rows_acc(const Exl3Part& m, const float* xh, int ks0, int ks1, float* acc) {
    exl3_cpu_rows_acc_n(m, &xh, 1, ks0, ks1, &acc);
}

void exl3_cpu_band_out(const Exl3Part& m, const float* acc, float xsum, int c0, float* y) {
    const float ki = k_inv(), kz = k_zero() * xsum;
#if defined(EXL3_X86)
    if (exl3_cpu_tier() == 2) {
        band_out_avx512(acc, ki, kz, m.svh + c0, y);
        return;
    }
    if (exl3_cpu_tier() == 1) {
        band_out_avx2(acc, ki, kz, m.svh + c0, y);
        return;
    }
#endif
    for (int i = 0; i < 128; ++i) y[i] = acc[i] * ki + kz;
    had128(y);
    for (int i = 0; i < 128; ++i) y[i] *= f32_from_f16(m.svh[c0 + i]);
}

void exl3_cpu_dequant(const uint32_t* bands, const uint16_t* suh, const uint16_t* svh, int k, int n, int K2, float* w,
                      int threads) {
    constexpr int kChunk = 256;   // inputs a GEMM: the band's tiles decoded once for them
    const int chunks = k / kChunk + (k % kChunk ? 1 : 0);
    std::atomic<int> next{0};
    auto work = [&] {
        std::vector<float> xh((size_t) kChunk * (size_t) k), acc((size_t) kChunk * 128), x((size_t) k, 0.f), y(128);
        std::vector<float> xsum(kChunk);
        std::vector<const float*> xp(kChunk);
        std::vector<float*> ap(kChunk);
        std::vector<float> scratch(exl3_cpu_gemm_scratch() + 16);   // 64-byte aligned within
        float* wc = (float*) (((uintptr_t) scratch.data() + 63) & ~(uintptr_t) 63);
        for (int c; (c = next++) < chunks;) {
            const int i0 = c * kChunk, m = std::min(kChunk, k - i0);
            Exl3Part p;
            p.suh = suh, p.k = k, p.n = 128, p.K2 = K2;
            for (int j = 0; j < m; ++j) {   // input i0 + j's unit vector, rotated
                x[(size_t) (i0 + j)] = 1.f;
                xsum[(size_t) j] = exl3_cpu_prepare(p, x.data(), xh.data() + (size_t) j * k);
                x[(size_t) (i0 + j)] = 0.f;
                xp[(size_t) j] = xh.data() + (size_t) j * k;
                ap[(size_t) j] = acc.data() + (size_t) j * 128;
            }
            for (int b = 0; b < n / 128; ++b) {   // a band: a k x 128 matrix in exllamav3's order
                p.trellis = bands + (size_t) b * strata::kernels::exl3::band_words(k, K2);
                p.svh = svh + (size_t) b * 128;
                exl3_cpu_band_gemm(p, xp.data(), m, 0, 1, ap.data(), wc);
                for (int j = 0; j < m; ++j) {
                    exl3_cpu_band_out(p, ap[(size_t) j], xsum[(size_t) j], 0, y.data());
                    for (int o = 0; o < 128; ++o) w[(size_t) (b * 128 + o) * (size_t) k + (size_t) (i0 + j)] = y[(size_t) o];
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < std::max(1, std::min(threads, chunks)); ++i) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
}

int exl3_cpu_x1_tier() {
    static const int tier = [] {
        const int mask = x1_tier_mask(), v = exl3_cpu_tier();   // (exl3_cpu_tier: STRATA_FORCE_AVX2 keeps AVX2)
        if (v == 2) return (mask & 8) ? 3 : 2;
        return v;
    }();
    return tier;
}

// exl3_cpu_quantize after the prepare: the blocks of xh (k values) as q and scale; tier 2 the AVX-512 blocks, any
// other the scalar loop (the definition) - the same bits
static float quantize_xh_tier(int tier, const float* xh, int k, int16_t* q, float* scale) {
#if defined(EXL3_X86)
    const bool vec = tier == 2;
#else
    (void) tier;
#endif
    float xsum = 0.0f;
    for (int b = 0; b < k / 128; ++b) {
        const float* v = xh + 128 * b;
        float mx = 0.0f;
#if defined(EXL3_X86)
        if (vec) mx = absmax_block_avx512(v);
        else
#endif
            for (int i = 0; i < 128; ++i) mx = std::max(mx, std::fabs(v[i]));
        int16_t* qb = q + 128 * b;
        if (!(mx > 0.0f) || !std::isfinite(mx)) {   // a zero block (or a broken one: its outputs stay finite)
            for (int i = 0; i < 128; ++i) qb[i] = 0;
            scale[b] = 0.0f;
            continue;
        }
        const float inv = 32767.0f / mx;
        int32_t sum = 0;
#if defined(EXL3_X86)
        if (vec) sum = quantize_block_avx512(v, inv, qb);
        else
#endif
            for (int i = 0; i < 128; ++i) {
                const float r = std::nearbyint(v[i] * inv);
                qb[i] = (int16_t) std::max(-32767.0f, std::min(32767.0f, r));
                sum += qb[i];
            }
        scale[b] = mx / 32767.0f;
        xsum = std::fma((float) sum, scale[b], xsum);   // |sum| <= 128 * 32767 < 2^24: exact
    }
    return xsum;
}
float exl3_cpu_quantize_xh(const float* xh, int k, int16_t* q, float* scale) {
    return quantize_xh_tier(exl3_cpu_tier(), xh, k, q, scale);
}
bool exl3_cpu_quantize_xh_on(int tier, const float* xh, int k, int16_t* q, float* scale, float* xsum) {
    if (tier < 0 || tier > 2 || k % 128 || (tier == 2 && exl3_cpu_tier() != 2)) return false;
    *xsum = quantize_xh_tier(tier, xh, k, q, scale);
    return true;
}
float exl3_cpu_quantize(const Exl3Part& m, const float* x, int16_t* q, float* scale) {
    static thread_local std::vector<float> xh_buf;   // (a heap buffer a call cost a few us of a one-expert job)
    if (xh_buf.size() < (size_t) m.k) xh_buf.resize((size_t) m.k);
    float* const xh = xh_buf.data();
    for (int b = 0; b < m.k; b += 128) exl3_cpu_prepare_block(m.suh + b, x + b, xh + b);   // (its sum is not used)
    return exl3_cpu_quantize_xh(xh, m.k, q, scale);
}

void exl3_cpu_x1_acc_n(const Exl3Part& m, const int16_t* const* q, const float* const* scale, int n, int ks0, int ks1,
                       int c0, int c1, float* const* acc) {
    if (!x1_run(exl3_cpu_x1_tier(), m, q, scale, n, ks0, ks1, c0, c1, acc))
        for (int i = 0; i < n; ++i)
            for (int c = c0; c < c1; ++c) acc[i][c] = 0.0f;
}

bool exl3_cpu_x1_acc_on(int tier, const Exl3Part& m, const int16_t* const* q, const float* const* scale, int n, int ks0,
                        int ks1, int c0, int c1, float* const* acc) {
    return tier >= 0 && tier <= 3 && x1_run(tier, m, q, scale, n, ks0, ks1, c0, c1, acc);
}

void exl3_cpu_band(const Exl3Part& m, const float* xh, float xsum, int c0, float* y) {
    float acc[128];
    exl3_cpu_band_acc(m, xh, c0, 0, m.k / 16, acc);
    exl3_cpu_band_out(m, acc, xsum, c0, y);
}

}  // namespace strata::kernels::cpu
