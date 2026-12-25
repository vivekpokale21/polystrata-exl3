// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; engine/third_party/project-maya).
// exl3/exl3.cu - the EXL3 device kernels (the format: exl3.hpp).
//
// The codebooks and the trellis window arithmetic follow exllamav3 (MIT, turboderp; engine/third_party/exllamav3 -
// exllamav3_ext/quant/
// codebook.cuh, exl3_dq.cuh, hadamard_inner.cuh), and so does decoding a tile straight into tensor-core fragments
// (its small-m GEMV and GEMM); the kernels around them are shaped for this engine's decode:
//
//   * a block owns 128 outputs (8 tiles - exactly one output rotation block) over a slice of at most 4096 inputs;
//     warp w takes tile column w through every 16-row slice, decoding 8 weights per lane (one fragment: 2 columns x
//     4 rows) - on sm_80 and later straight into one mma.m16n8k16 a tile with up to 8 activations as its columns,
//     F32 accumulation; before sm_80 (and on HIP) F32 FMAs on the CUDA cores;
//   * the input rotation runs per block, 128 inputs at a time (F32 or q8_1 in, FP16 in shared memory), so the
//     engine's activation buffers are used as they are; the next 128 inputs' tile words load while these decode;
//   * a matrix with more than 4096 inputs, or too few output blocks to fill the device, splits its inputs over
//     blocks: the partial sums go to a per-stream scratch and the LAST block of an output block adds them up in
//     split order (deterministic) and runs the output rotation.
//
// NVIDIA GPUs before sm_80 (V100, T4, RTX 20) decode with the legacy kernels instead (exl3_legacy.cu, use_legacy
// below), which are faster there than this file's CUDA-core fallback.  The prompt path below is this file's on every
// GPU.
#include "exl3_launch.cuh"   // exl3_launch: <<<>>> on CUDA and HIP
#include "exl3.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#if !defined(STRATA_USE_HIP)
namespace strata::kernels::exl3::legacy {   // exl3_legacy.cu: the pre-sm_80 decode kernels
int launch_errors();
bool prepare(cudaStream_t s);
bool several_ok();
bool mv(const MvJob* jobs, int n, cudaStream_t s);
void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);
bool win_experts(const WinArgs& a, cudaStream_t s);
}  // namespace strata::kernels::exl3::legacy
#define EXL3_LEGACY(call) \
    if (use_legacy()) return legacy::call
#else
#define EXL3_LEGACY(call) (void) 0
#endif

namespace strata::kernels::exl3 {
namespace {

constexpr int kThreads = 256, kWarps = 8;
constexpr int kCols = 128;                // outputs per block: 8 tiles, one rotation block
constexpr int kMaxKR = 4096;              // inputs per block at most (mv's split)
// a routed expert's widths at most (moe_* / win_*: a block streams its inputs through block_gemv's two 128-value chunk
// buffers, so the shared memory does not grow with them)
constexpr int kMaxMoeK = 8192;
constexpr float kHad = 0.088388347648f;   // 1 / sqrt(128)

struct Q81 {   // the engine's q8_1 block (ggml block_q8_1): d, sum, 32 int8
    __half2 ds;
    int8_t qs[32];
};

std::atomic<int> g_launch_errors{0};
thread_local const int* g_skip = nullptr;   // set_skip: the calling thread's flag (nullptr: none)
void launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3 %s: %s\n", what, cudaGetErrorString(e));
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------- the codebooks
__device__ __forceinline__ uint32_t bytesum_plus(uint32_t x, uint32_t acc) {
#if defined(STRATA_USE_HIP)
    return acc + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
#else
    return __dp4a(x, 0x01010101u, acc);
#endif
}

// two states -> two values, FP16 arithmetic as exllamav3's decode_3inst_2 (the tensor-core kernels take the half2)
template <int cb>
__device__ __forceinline__ __half2 decode2h(uint32_t s0, uint32_t s1) {
    if constexpr (cb == 2) {
        const uint32_t a = bytesum_plus(s0 * 0x83DCD12Du, 0x6400u);
        const uint32_t b = bytesum_plus(s1 * 0x83DCD12Du, 0x6400u);
        const __half2 h = __halves2half2(__ushort_as_half((unsigned short) a), __ushort_as_half((unsigned short) b));
        return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    } else {
        uint32_t x0 = cb == 1 ? s0 * 0xCBAC1FEDu : s0 * 89226354u + 64248484u;
        uint32_t x1 = cb == 1 ? s1 * 0xCBAC1FEDu : s1 * 89226354u + 64248484u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const __half2 lo = __halves2half2(__ushort_as_half((unsigned short) (x0 & 0xffffu)),
                                          __ushort_as_half((unsigned short) (x1 & 0xffffu)));
        const __half2 hi = __halves2half2(__ushort_as_half((unsigned short) (x0 >> 16)),
                                          __ushort_as_half((unsigned short) (x1 >> 16)));
        return __hadd2(lo, hi);
    }
}
template <int cb>
__device__ __forceinline__ float2 decode2(uint32_t s0, uint32_t s1) {
    return __half22float2(decode2h<cb>(s0, s1));
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

// (hi : lo) >> s, the low 32 bits
__device__ __forceinline__ uint32_t fsh(uint32_t lo, uint32_t hi, int s) {
    return (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> s);
}

// The rate in half bits Q = 2 K (K = 1..8 bits) or 2 K + 1 (the half-integer rates,
// whose steps advance K and K + 1 bits alternately).  Step p's state is the 16-bit window ending at bit (p + 1) Q / 2
// (rounded down) of the tile's MSB-first bit stream (w: its 4 Q words), wrapping around the tile.  A lane decodes its
// 8 consecutive steps lane * 8 .. + 7 together, the windows of a group of steps cut from one or two words with funnel
// shifts - exllamav3's grouping per K (exl3_dq.cuh: dq8_aligned_*bits, dq8, dq4, dq2x2), which the steps' fixed
// offsets keep within two words; a half-integer rate's steps one at a time.  f[i]: steps 2i, 2i + 1 as FP16 values.
// Step lane * 8 + j sits at tile row (lane & 3) * 2 + (j & 1) + 8 (j >> 1 & 1), column (lane >> 2) + 8 (j >> 2).
template <int cb>
__device__ __forceinline__ void decode_states(const uint32_t (&s)[8], uint32_t (&f)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = h2u(decode2h<cb>(s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu));
}
// the end of step p's window in the tile's ring, one ring on (so that the start stays non-negative)
template <int Q>
__device__ __forceinline__ int state_end(int p) {
    return (((p + 1) * Q) >> 1) + 128 * Q;
}
// K = 4: the lane's steps end in its own word b (word lane), the first three reach into a (word lane - 1)
__device__ __forceinline__ void states4(uint32_t a, uint32_t b, uint32_t (&s)[8]) {
    const uint32_t x = fsh(b, a, 20);
    s[0] = x >> 8;
    s[1] = x >> 4;
    s[2] = x;
    s[3] = b >> 16;
    s[4] = b >> 12;
    s[5] = b >> 8;
    s[6] = b >> 4;
    s[7] = b;
}
// step p .. p + G - 1's windows (G = 4 or 2) from the two words that hold them (an integer rate: K = Q / 2 apart)
template <int Q, int G>
__device__ __forceinline__ void states_group(const uint32_t* w, int p, uint32_t* s) {
    constexpr int NW = 4 * Q, K = Q / 2;
    const int b0 = state_end<Q>(p) - 16, b2 = b0 + (G - 1) * K + 16;
    const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
    const uint32_t a = w[i0 % NW], b = w[i2 % NW];
#pragma unroll
    for (int j = 0; j < G; ++j) s[G - 1 - j] = fsh(b, a, s2 + j * K);
}
template <int Q, int cb>
__device__ __forceinline__ void frag8(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    const int p = lane * 8;
    uint32_t s[8];
    if constexpr (Q % 2 != 0 && 18 + 3 * (Q / 2) > 32) {
        // a half-integer rate from 5.5 bits: four windows no longer fit 32 bits; an even step's window ends K + 1 bits
        // before the next step's, so a pair lies in 17 + K <= 24 bits - one funnel shift each two
        constexpr int K = Q / 2, NW = 4 * Q, span = 17 + K;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int e = state_end<Q>(p + 2 * g + 1), i0 = (e - span) >> 5, i1 = (e - 1) >> 5;
            const uint32_t t = fsh(w[i1 % NW], w[i0 % NW], ((i1 + 1) << 5) - e);
            s[2 * g + 1] = t;
            s[2 * g] = t >> (K + 1);
        }
    } else if constexpr (Q % 2 != 0) {
        // a half-integer rate (K + 0.5): from an even step the next four windows end K, 2 K + 1, 3 K + 1, 4 K + 2 bits on,
        // so the four lie in 18 + 3 K <= 30 bits (to 4.5 bits) - one funnel shift each four (exllamav3's dq8_half)
        constexpr int K = Q / 2, NW = 4 * Q, span = 18 + 3 * K;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int e = state_end<Q>(p + 4 * g + 3), i0 = (e - span) >> 5, i1 = (e - 1) >> 5;
            const uint32_t t = fsh(w[i1 % NW], w[i0 % NW], ((i1 + 1) << 5) - e);
            s[4 * g + 3] = t;
            s[4 * g + 2] = t >> (K + 1);
            s[4 * g + 1] = t >> (2 * K + 1);
            s[4 * g] = t >> (3 * K + 2);
        }
    } else if constexpr (Q == 8) {
        states4(w[(lane + 31) & 31], w[lane], s);
    } else if constexpr (Q == 2 || Q == 4) {
        // the 8 windows overlap in one 32-bit window: steps p + j end 8 - 1 - j K bits apart
        constexpr int K = Q / 2, NW = 8 * K, per = 32 / (8 * K);   // lanes per word
        const int i1 = lane / per, i0 = (i1 + NW - 1) % NW;
        const uint32_t b = fsh(w[i1], w[i0], (per - 1 - lane % per) * 8 * K);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = b >> ((7 - j) * K);
    } else if constexpr (Q == 6) {
        // all 8 windows within two words: two funnel shifts, the rest by shifting
        constexpr int NW = 24;
        const int b1 = (p + 257) * 3, b0 = b1 - 16, b2 = b1 + 21;
        const int i0 = b0 >> 5, i2 = (b2 - 1) >> 5, s2 = ((i2 + 1) << 5) - b2;
        const uint32_t a = w[i0 % NW], b = w[i2 % NW];
        const uint32_t hi = fsh(b, a, s2), lo = fsh(b, a, s2 + 12);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
    } else if constexpr (Q == 14) {
#pragma unroll
        for (int g = 0; g < 4; ++g) states_group<Q, 2>(w, p + 2 * g, s + 2 * g);
    } else {   // K 5, 6, 8
        states_group<Q, 4>(w, p, s);
        states_group<Q, 4>(w, p + 4, s + 4);
    }
    decode_states<cb>(s, f);
}

// the lane's 8 steps as F32: v[j] = step lane * 8 + j
template <int Q, int cb>
__device__ __forceinline__ void decode8(const uint32_t* w, int lane, float* v) {
    uint32_t f[4];
    frag8<Q, cb>(w, lane, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 d = __half22float2(u2h(f[i]));
        v[2 * i] = d.x;
        v[2 * i + 1] = d.y;
    }
}

// ---------------------------------------------------------------- the rotation
// the 128-point transform of the 128 values a warp holds 4 per lane (value lane * 4 + i), over sqrt(128)
__device__ __forceinline__ void had128(float* v, int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kHad;
}

__device__ __forceinline__ float h2f(uint16_t b) { return __half2float(__ushort_as_half(b)); }

// a lane's 4 consecutive values in one access where the address allows (16 bytes F32, 8 bytes F16; else one by one):
// the same values, a quarter of the instructions and of the sectors (a warp's 4 per lane are 512 contiguous bytes)
__device__ __forceinline__ void ld4(const float* p, float (&v)[4]) {
    if (((uintptr_t) p & 15u) == 0) {
        const float4 q = *reinterpret_cast<const float4*>(p);
        v[0] = q.x, v[1] = q.y, v[2] = q.z, v[3] = q.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[i];
    }
}
__device__ __forceinline__ void ld4h(const uint16_t* __restrict__ p, float (&v)[4]) {
    if (((uintptr_t) p & 7u) == 0) {
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(p));
        v[0] = h2f((uint16_t) q.x), v[1] = h2f((uint16_t) (q.x >> 16)), v[2] = h2f((uint16_t) q.y),
        v[3] = h2f((uint16_t) (q.y >> 16));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = h2f(p[i]);
    }
}
__device__ __forceinline__ void st4(float* p, const float (&v)[4]) {
    if (((uintptr_t) p & 15u) == 0) {
        *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = v[i];
    }
}

// the activation a warp rotates into its block's FP16 chunks: F32 (f) or the engine's q8_1 blocks (q)
struct Xin {
    const float* f = nullptr;
    const Q81* q = nullptr;
};

// the 128-input chunk of x from k0 on: the lane's 4 values and their suh ...
// (kVec: the 4 values and their signs by one load each where the addresses allow - the routed experts from 3 bits;
// in mv the fallback's registers cost a block an SM at 3 bits)
template <bool kVec = false>
__device__ __forceinline__ void chunk_load(const Xin& x, const uint16_t* __restrict__ suh, int k0, int lane,
                                           float (&v)[4], float (&s)[4]) {
    const int base = k0 + lane * 4;
    if (x.f != nullptr) {
        if constexpr (kVec) ld4(x.f + base, v);
        else
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = x.f[base + i];
    } else {
        const Q81* b = x.q + base / 32;
        const float d = __low2float(b->ds);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = d * (float) b->qs[base % 32 + i];
    }
    if constexpr (kVec) ld4h(suh + base, s);
    else
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = h2f(suh[base + i]);
}
// ... and H(x * suh) of the chunk, FP16, into dst[0..127]
__device__ __forceinline__ void chunk_store(float (&v)[4], const float (&s)[4], int lane, __half* dst) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= s[i];
    had128(v, lane);
    __half2* d = reinterpret_cast<__half2*>(dst + lane * 4);
    d[0] = __floats2half2_rn(v[0], v[1]);
    d[1] = __floats2half2_rn(v[2], v[3]);
}

// ---------------------------------------------------------------- the block GEMV
// A block owns 128 outputs - 8 tiles, warp w the tile column tc0 + w through all of the block's inputs [k0, k1) - for
// nc <= kTok activations at once.  Per 128-input chunk, warp c (< nc) scales activation c's chunk by suh and rotates
// it into FP16 (xb, two buffers), then each warp decodes its tile of each of the chunk's 8 slices and multiplies it
// with every activation: on sm_80 and later as one mma.m16n8k16 a tile (the decoded tile is the A operand - a lane's 8
// steps are its A fragment - and the activations are the B operand's columns, as exllamav3's small-m GEMV and its
// tensor-core GEMM decode tiles straight into fragments), F32 accumulation; elsewhere on the CUDA cores, in F32.  An
// activation's sums do not depend on the other columns, so a window's token gets the token path's bits.  The next
// chunk's tile words are loaded while this one is decoded.  out[c * 128 + i]: activation c's sum for output i.  Ends
// with a __syncthreads (out complete).
constexpr int kTok = 8;   // activations a block takes at once (the MMA's n)

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EXL3_TC 1
#endif

#if !defined(EXL3_TC)
// a lane's 4 weights of one column times the activation's 4 inputs, added to a (the CUDA-core product)
__device__ __forceinline__ float dot4_acc(float a, const float* v, float x0, float x1, float x2, float x3) {
    return __fadd_rn(a, __fmaf_rn(v[3], x3, __fmaf_rn(v[2], x2, __fmaf_rn(v[1], x1, __fmul_rn(v[0], x0)))));
}
#else
__device__ __forceinline__ void mma_f32(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// a tile's words, and a lane's share of them (word lane + 32 r)
template <int Q>
struct Words {
    static constexpr int W = 4 * Q, R = (W + 31) / 32;
};

// the warp's tile of each of a chunk's 8 slices (slice s at tile0 + s sstride)
template <int Q>
__device__ __forceinline__ void load_tiles(const uint32_t* __restrict__ tile0, size_t sstride, int lane,
                                           uint32_t (&w)[8][Words<Q>::R]) {
    constexpr int W = Words<Q>::W, R = Words<Q>::R;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lane + 32 * r;
            w[s][r] = (W % 32 == 0 || i < W) ? __ldg(tile0 + (size_t) s * sstride + i) : 0u;
        }
}

// one slice's fragment from the lane's words: K = 4 (Q = 8) straight from the registers (the lane's steps end in its own word,
// the first three reach into the previous lane's), other rates through the warp's stage (4 Q words)
template <int Q, int cb>
__device__ __forceinline__ void slice_frags(const uint32_t (&w)[Words<Q>::R], uint32_t* st, int lane, uint32_t (&f)[4]) {
    if constexpr (Q == 8) {
        uint32_t s[8];
        states4(__shfl_sync(0xffffffffu, w[0], (lane + 31) & 31), w[0], s);
        decode_states<cb>(s, f);
    } else {
        constexpr int W = Words<Q>::W, R = Words<Q>::R;
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (W % 32 == 0 || lane + 32 * r < W) st[lane + 32 * r] = w[r];
        __syncwarp();
        frag8<Q, cb>(st, lane, f);
    }
}

// the blocks an SM keeps of the block_gemv kernels (their registers), chosen by measurement:
// the routed experts four at K <= 4 (a token's 8 experts, 256 blocks, are one wave on 82 SMs), two at wider codes;
// mv two, three at K > 4 on sm_80 .. sm_90 (sm_120 spills at the 80 registers that takes).  Before sm_80 (the CUDA
// cores' product, more registers) two; HIP reads the second bound differently and keeps its default.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int Q>
constexpr int kMinBlocksX = Q <= 8 ? 4 : 2;
#else
template <int Q>
constexpr int kMinBlocksX = 2;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000
template <int Q>
constexpr int kMinBlocksMv = Q <= 8 ? 2 : 3;
#else
template <int Q>
constexpr int kMinBlocksMv = 2;
#endif
#if defined(STRATA_USE_HIP)
#define EXL3_BOUNDS(n) __launch_bounds__(kThreads)
#else
#define EXL3_BOUNDS(n) __launch_bounds__(kThreads, n)
#endif

// words to band g of a k-input matrix in the GGUF form (band-major: band g, 128 outputs, a k x 128 matrix of its own;
// exl3_format.hpp): block_gemv over it with ld 8 and tile column 0
template <int Q>
__device__ __forceinline__ size_t band_at(int g, int k) { return (size_t) g * (k / 16) * 8 * Words<Q>::W; }

// the shared memory of a block_gemv block
template <int Q>
struct BlockSmem {
    __half xb[2 * kTok * kCols];       // two chunk buffers, kTok activations each
    uint32_t stage[kWarps * 4 * Q];    // a tile per warp (Q != 8)
    float out[kTok * kCols];
};

template <int Q, int cb>
__device__ void block_gemv(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Xin& x,
                           const uint16_t* __restrict__ suh, int nc, BlockSmem<Q>& sm) {
    constexpr int W = Words<Q>::W, R = Words<Q>::R;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    const bool rot = warp < nc;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[4], xs4[4];
    load_tiles<Q>(tile, sstride, lane, wc);
    if (rot) chunk_load(x, suh, k0, lane, xv, xs4);
#if defined(EXL3_TC)
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    float acc[kTok][2];
#pragma unroll
    for (int cc = 0; cc < kTok; ++cc) acc[cc][0] = acc[cc][1] = 0.0f;
#endif
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (kTok * kCols);
        if (rot) chunk_store(xv, xs4, lane, xq + warp * kCols);
        __syncthreads();
        if (q + 1 < nq) {
            load_tiles<Q>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
            if (rot) chunk_load(x, suh, k0 + (q + 1) * kCols, lane, xv, xs4);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<Q, cb>(wc[s], st, lane, f);
#if defined(EXL3_TC)
            uint32_t b0 = 0u, b1 = 0u;
            if (g < nc) {
                const __half* xr = xq + g * kCols + s * 16 + 2 * t;
                b0 = *reinterpret_cast<const uint32_t*>(xr);
                b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
            }
            // A: rows (outputs) g / g + 8, columns (inputs) 2t.. / 2t + 8..: steps 0,1 / 4,5 / 2,3 / 6,7
            mma_f32(c, f[0], f[2], f[1], f[3], b0, b1);
#else
            float v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 d = __half22float2(u2h(f[i]));
                v[2 * i] = d.x;
                v[2 * i + 1] = d.y;
            }
#pragma unroll
            for (int cc = 0; cc < kTok; ++cc)
                if (cc < nc) {
                    const __half* xr = xq + cc * kCols + s * 16 + 2 * t;
                    const float x0 = __half2float(xr[0]), x1 = __half2float(xr[1]);
                    const float x2 = __half2float(xr[8]), x3 = __half2float(xr[9]);
                    acc[cc][0] = dot4_acc(acc[cc][0], v, x0, x1, x2, x3);
                    acc[cc][1] = dot4_acc(acc[cc][1], v + 4, x0, x1, x2, x3);
                }
#endif
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    const int o = warp * 16 + g;
#if defined(EXL3_TC)
    // c: the tile's outputs g (c[0], c[1]) and g + 8 (c[2], c[3]) for activations 2t (c[0], c[2]) and 2t + 1
    if (2 * t < nc) {
        sm.out[(2 * t) * kCols + o] = c[0];
        sm.out[(2 * t) * kCols + o + 8] = c[2];
    }
    if (2 * t + 1 < nc) {
        sm.out[(2 * t + 1) * kCols + o] = c[1];
        sm.out[(2 * t + 1) * kCols + o + 8] = c[3];
    }
#else
    // the 4 lanes of one g hold parts of the same two outputs
#pragma unroll
    for (int cc = 0; cc < kTok; ++cc)
        if (cc < nc) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[cc][h] += __shfl_xor_sync(0xffffffffu, acc[cc][h], 1);
                acc[cc][h] += __shfl_xor_sync(0xffffffffu, acc[cc][h], 2);
            }
            if (t == 0) {
                sm.out[cc * kCols + o] = acc[cc][0];
                sm.out[cc * kCols + o + 8] = acc[cc][1];
            }
        }
#endif
    __syncthreads();
}

// one warp: y[c] = alpha * (H(red) * svh)[c] + bias[c] for the block's 128 outputs
__device__ __forceinline__ void epilogue(const float* red, const uint16_t* svh, float alpha, const float* bias,
                                         float* y) {
    const int lane = threadIdx.x & 31;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[lane * 4 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        y[c] = __fmaf_rn(__fmul_rn(alpha, v[i]), h2f(svh[c]), bias != nullptr ? bias[c] : 0.0f);
    }
}

// ---------------------------------------------------------------- mv
struct KJob {
    const uint32_t* tr;
    size_t bw;   // band-major (Mat::bands): words from one 128 outputs' band to the next; 0: row-major (ld)
    const uint16_t* suh;
    const uint16_t* svh;
    const float* xf;
    const Q81* xq;
    float* y;
    const float* bias;
    float* part;       // nc x S x n partial sums (S > 1)
    unsigned* cnt;     // n / 128 counters, zero between launches
    float alpha;
    int k, n, ld, S, kr;
    int nc;            // the activations (1..kTok), xf / xq / y advanced by these per activation
    int ring;          // the blocks run ids_gemv (one activation, band-major, kr <= kRingK: mv() picks)
    size_t xf_cs, xq_cs, y_cs;   // (floats, bytes, floats)
};
// a launch's jobs, NJ slots (the launch's own count rounded up to 1, 2, 4 or 8: the kernel's parameters are only as
// large as the launch needs, and the first constant loads miss less); the block ends ahead of the jobs
template <int NJ>
struct KBatchT {
    int blk_end[NJ];
    int n;
    const int* skip;   // set_skip's flag: non-zero = a pipelined window's token past a wrong draft (nullptr: none)
    KJob j[NJ];
};
using KBatch = KBatchT<kMaxMvJobs>;

// a launch's blocks: its jobs' (output block, input split) pairs, each for all of the job's nc activations at once
// (block_gemv).  S > 1: the partial sums go to the scratch and the last block of an output block adds them up in split
// order (deterministic) and runs the epilogue
// ---------------------------------------------------------------- the routed experts
struct KMoe {
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const float* cpu_part;
    const int* cpu_flag;
    const float* x;
    float* h;            // [k][n_ff]: the gate's values, then the swiglu
    float* u;            // [k][n_ff]: the up's values
    const float* sh_out;
    float* out;
    float* part;         // [k][n_embd]
    unsigned* cnt;       // n_embd / 128
    unsigned* cnt_gu;    // k x n_ff / 128: the gate / up pairs
    size_t suh[3], svh[3], tr[3];
    int k, n_embd, n_ff;
    float limit;
    const int* skip;     // set_skip's flag (nullptr: none)
};

// the pieces the token's experts (moe_*_kernel) and a window's grouped experts (win_*_kernel) share, so each window
// token gets the token path's bits: one warp's output block of 128 (H, then svh) ...
__device__ __forceinline__ void block_out(const float* red, const uint16_t* svh, float* dst) {
    const int lane = threadIdx.x & 31;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[lane * 4 + i];
    had128(v, lane);
    float sv[4];
    ld4h(svh + lane * 4, sv);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], sv[i]);
    st4(dst + lane * 4, v);
}
// ... the clamped swiglu ...
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv);
}
// ... the second block of a (gate, up) pair to finish (its counter back at zero for the next launch) ...
__device__ __forceinline__ bool pair_last(unsigned* cnt, int& last) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == 1u;
    __syncthreads();
    if (!last) return false;
    __threadfence();
    if (threadIdx.x == 0) *cnt = 0u;
    return true;
}
// ... and one output's sum: the experts' rows in plan order (p[i]: expert i's, 0 for one not on the device), the CPU
// lane's part when flagged (cpu_part: null when not), the shared expert's row (sh: 0 without one)
__device__ __forceinline__ float combine(const float* plan_w, const float* p, int k, const float* cpu_part, float sh) {
    float m = 0.0f;
    for (int i = 0; i < k; ++i) m = __fmaf_rn(plan_w[i], p[i], m);
    if (cpu_part != nullptr) m = __fadd_rn(m, *cpu_part);
    return __fadd_rn(m, sh);
}

// grid (n_ff / 128, k, 2): expert blockIdx.y's gate (z 0, into h) or up (z 1, into u) for 128 h values; the pair's
// second block to finish turns them into the clamped swiglu, in h
template <int Q, int cb>
__global__ void EXL3_BOUNDS(kMinBlocksX<Q>) moe_gate_up_kernel(const KMoe a) {
    __shared__ __align__(16) BlockSmem<Q> sm;
    __shared__ int last;
    const int ei = blockIdx.y, g = blockIdx.x, r = blockIdx.z;
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    if (a.skip != nullptr && *a.skip) return;   // a skipped token (set_skip, as mv_kernel)
    const uint8_t* blob = (const uint8_t*) ptr;
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x;
    block_gemv<Q, cb>((const uint32_t*) (blob + a.tr[r]) + band_at<Q>(g, a.n_embd), 8, 0, 0, a.n_embd, x,
                      (const uint16_t*) (blob + a.suh[r]), 1, sm);
    const size_t row = (size_t) ei * a.n_ff + g * kCols;
    if (warp == 0) block_out(sm.out, (const uint16_t*) (blob + a.svh[r]) + g * kCols, (r == 0 ? a.h : a.u) + row);
    if (!pair_last(a.cnt_gu + ei * (a.n_ff / kCols) + g, last)) return;
    if (threadIdx.x < kCols)
        a.h[row + threadIdx.x] = swiglu(*(volatile const float*) &a.h[row + threadIdx.x],
                                        *(volatile const float*) &a.u[row + threadIdx.x], a.limit);
}

// grid (n_embd / 128, k): expert blockIdx.y's down rows for 128 outputs; the last block of each output block adds
// the experts up in plan order (as the engine's moe_down), then the CPU lane's part and the shared expert
template <int Q, int cb>
__global__ void EXL3_BOUNDS(kMinBlocksX<Q>) moe_down_kernel(const KMoe a) {
    __shared__ __align__(16) BlockSmem<Q> sm;
    __shared__ int last;
    const int ei = blockIdx.y, g = blockIdx.x;
    const unsigned long long ptr = a.plan_ptr[ei];
    const int warp = threadIdx.x >> 5;
    float* part = a.part + (size_t) ei * a.n_embd + g * kCols;
    if (a.skip != nullptr && *a.skip) return;   // a skipped token (set_skip, as mv_kernel)
    if (ptr != 0ull) {
        const uint8_t* blob = (const uint8_t*) ptr;
        Xin x;
        x.f = a.h + (size_t) ei * a.n_ff;
        block_gemv<Q, cb>((const uint32_t*) (blob + a.tr[2]) + band_at<Q>(g, a.n_ff), 8, 0, 0, a.n_ff, x,
                          (const uint16_t*) (blob + a.suh[2]), 1, sm);
        if (warp == 0) block_out(sm.out, (const uint16_t*) (blob + a.svh[2]) + g * kCols, part);
    } else if (threadIdx.x < kCols) {
        part[threadIdx.x] = 0.0f;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&a.cnt[g], 1u) == (unsigned) (a.k - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < kCols) {
        const int r = g * kCols + threadIdx.x;
        float p[8];
        for (int i = 0; i < a.k; ++i) p[i] = *(volatile const float*) &a.part[(size_t) i * a.n_embd + r];
        a.out[r] = combine(a.plan_w, p, a.k, a.cpu_flag != nullptr && *a.cpu_flag ? a.cpu_part + r : nullptr,
                           a.sh_out != nullptr ? a.sh_out[r] : 0.0f);
    }
    if (threadIdx.x == 0) a.cnt[g] = 0u;
}

// ---------------------------------------------------------------- matrices picked on the device (mv_ids) or listed
constexpr int kMaxSlots = 32;   // mv_slots' matrices a launch
struct KIds {
    const void* const* table;   // null: the matrices are w[j], x[j], y[j] (mv_slots)
    const int32_t* ids;
    const void* w[kMaxSlots];
    const float* xs[kMaxSlots];
    float* ys[kMaxSlots];
    size_t off, part_bytes, tr_bytes;
    const float* x;
    size_t x_stride;
    int x_every;
    float* y;
    size_t y_stride, y_part;
    int k, n;
    const int* skip;
    // matrices of their own rates (an expert's, Layer::rate_gu): rates[ids[j]] (device, mv_ids) or k2s[j] (mv_slots)
    // is matrix j's K2; tr_bytes and part_bytes are then its own, and with orates (mv_ids) its offset is 2 gguf_bytes at
    // orates[ids[j]] (a compact blob's down: after its expert's gate and up at their rate)
    const uint8_t* rates;
    const uint8_t* orates;
    uint8_t k2s[kMaxSlots];
    // a verify window's grouping (ids_group_kernel), null: one block an entry.  [0] groups, [1] zero entries, then
    // start[count + 1], the entries of group i at ent[start[i] .. start[i + 1]) in entry order, the zero entries' list
    const int* grp;
    int count;
};
// a k x n matrix's GGUF bytes at K2 (gguf_bytes()), on the card
__device__ __forceinline__ size_t gguf_bytes_at(int k, int n, int K2) {
    return (size_t) k * (size_t) n / 256u * (16u * (size_t) K2 + 2u);
}

// 16 bytes global -> shared without the registers (bytes 0: zeros), and the waits on them (sm_80+)
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(bytes));
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

constexpr int kRing = 2;                   // chunks of tile words a warp holds (ids_gemv): one in flight
constexpr int kRingK = 2 * kTok * kCols;   // ids_gemv's inputs at most (its rotated chunks: block_gemv's xb)
// ids_gemv's shared memory: the activation's chunks rotated (all of k), the warps' rings of tile words, the sums
template <int Q>
struct IdsSmem {
    __half xb[kRingK];
    uint32_t ring[kWarps * kRing * 8 * 4 * Q];
    float out[kCols];
};
// ids_gemv_n's: the rings, kNcRing activations' sums, then (after the struct) kNcRing activations' rotated inputs,
// k each - the launch's shared memory sized by its k (a down's 512 inputs: a quarter of a gate's, more blocks an SM)
constexpr int kNcRing = 4;
template <int Q>
struct IdsNSmem {
    uint32_t ring[kWarps * kRing * 8 * 4 * Q];
    float out[kNcRing * kCols];
};
template <int Q>
constexpr size_t idsn_bytes(int k) { return sizeof(IdsNSmem<Q>) + (size_t) kNcRing * k * sizeof(__half); }
#if defined(EXL3_TC)
// block_gemv for one activation and k <= 16 chunks (a decode's experts): the activation rotated up front, all chunks,
// the warps one each in turn, and each warp's tile words copied into its ring a chunk ahead (cp.async, not through
// the registers), so a warp runs through k without a barrier, and the body takes 64 registers to 5 bits (block_gemv's
// up to 116) and fewer instructions a weight.  The same fragments, activations and MMA order as block_gemv's: the
// same bits.  tr: band-major (ld 8, tile column 0), 16-byte aligned (as every k x n of the format at a matrix's or a
// blob's start: k and n multiples of 128).  k <= kRingK.  Ends with a __syncthreads (out complete).
template <int Q, int cb, bool kVec = false>
__device__ void ids_gemv(const uint32_t* __restrict__ tr, int k, const Xin& x, const uint16_t* __restrict__ suh,
                         IdsSmem<Q>& sm) {
    constexpr int W = Words<Q>::W, P = W / 4;   // a tile's words, its 16-byte pieces
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nq = k / kCols;
    const uint32_t* tile = tr + (size_t) warp * W;
    uint32_t* ring = sm.ring + warp * (kRing * 8 * W);
    auto issue = [&](int q) {
        if (q < nq) {
            const uint32_t* src = tile + (size_t) q * 64 * W;   // a chunk: 8 slices of 8 tiles
            uint32_t* dst = ring + (q % kRing) * 8 * W;
            for (int i = lane; i < 8 * P; i += 32) cp16(dst + 4 * i, src + (size_t) (i / P) * 8 * W + 4 * (i % P), 16);
        }
        cp_commit();
    };
#pragma unroll
    for (int q = 0; q < kRing - 1; ++q) issue(q);
    float xv[4], xs4[4];
    for (int q = warp; q < nq; q += kWarps) {
        chunk_load<kVec>(x, suh, q * kCols, lane, xv, xs4);
        chunk_store(xv, xs4, lane, sm.xb + q * kCols);
    }
    __syncthreads();
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int q = 0; q < nq; ++q) {
        __syncwarp();   // (the slot issue() refills was read at q - 1)
        issue(q + kRing - 1);
        cp_wait<kRing - 1>();
        __syncwarp();
        const uint32_t* wq = ring + (q % kRing) * 8 * W;
        const __half* xq = sm.xb + q * kCols;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            frag8<Q, cb>(wq + s * W, lane, f);
            uint32_t b0 = 0u, b1 = 0u;
            if (g == 0) {
                const __half* xr = xq + s * 16 + 2 * t;
                b0 = *reinterpret_cast<const uint32_t*>(xr);
                b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
            }
            mma_f32(c, f[0], f[2], f[1], f[3], b0, b1);
        }
    }
    if (t == 0) {
        sm.out[warp * 16 + g] = c[0];
        sm.out[warp * 16 + g + 8] = c[2];
    }
    __syncthreads();
}
// ids_gemv for nc <= kNcRing activations at once (a verify window's entries of one expert): the activations in the
// MMA's columns 0..nc-1 (b0 / b1 of the lanes with g < nc), each column's sums the single activation's bits (a column of
// an MMA does not depend on the others).  out[c * kCols + i]: activation c's sum for output i.
template <int Q, int cb>
__device__ void ids_gemv_n(const uint32_t* __restrict__ tr, int k, const float* x0, const int* ent, int x_every,
                           size_t x_stride, int nc, const uint16_t* __restrict__ suh, IdsNSmem<Q>& sm) {
    constexpr int W = Words<Q>::W, P = W / 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nq = k / kCols;
    const uint32_t* tile = tr + (size_t) warp * W;
    uint32_t* ring = sm.ring + warp * (kRing * 8 * W);
    __half* xb = reinterpret_cast<__half*>(&sm + 1);
    auto issue = [&](int q) {
        if (q < nq) {
            const uint32_t* src = tile + (size_t) q * 64 * W;
            uint32_t* dst = ring + (q % kRing) * 8 * W;
            for (int i = lane; i < 8 * P; i += 32) cp16(dst + 4 * i, src + (size_t) (i / P) * 8 * W + 4 * (i % P), 16);
        }
        cp_commit();
    };
#pragma unroll
    for (int q = 0; q < kRing - 1; ++q) issue(q);
    float xv[4], xs4[4];
    for (int i = warp; i < nc * nq; i += kWarps) {   // (activation c's chunk q, as ids_gemv's)
        const int c = i / nq, q = i % nq;
        Xin x;
        x.f = x0 + (size_t) (ent[c] / x_every) * x_stride;   // (activation c: entry ent[c]'s; no array, no stack)
        chunk_load(x, suh, q * kCols, lane, xv, xs4);
        chunk_store(xv, xs4, lane, xb + c * k + q * kCols);
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int q = 0; q < nq; ++q) {
        __syncwarp();
        issue(q + kRing - 1);
        cp_wait<kRing - 1>();
        __syncwarp();
        const uint32_t* wq = ring + (q % kRing) * 8 * W;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            frag8<Q, cb>(wq + s * W, lane, f);
            uint32_t b0 = 0u, b1 = 0u;
            if (g < nc) {
                const __half* xr = xb + g * k + q * kCols + s * 16 + 2 * t;
                b0 = *reinterpret_cast<const uint32_t*>(xr);
                b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
            }
            mma_f32(acc, f[0], f[2], f[1], f[3], b0, b1);
        }
    }
    // lane (g, t): rows g and g + 8 of columns 2t and 2t + 1
    if (2 * t < nc) {
        sm.out[(2 * t) * kCols + warp * 16 + g] = acc[0];
        sm.out[(2 * t) * kCols + warp * 16 + g + 8] = acc[2];
    }
    if (2 * t + 1 < nc) {
        sm.out[(2 * t + 1) * kCols + warp * 16 + g] = acc[1];
        sm.out[(2 * t + 1) * kCols + warp * 16 + g + 8] = acc[3];
    }
    __syncthreads();
}
#endif

// mv's shared memory: ids_gemv's (one activation) or block_gemv's, the larger (37 KiB at 8 bits)
template <int Q>
constexpr size_t kMvSmem = sizeof(IdsSmem<Q>) > sizeof(BlockSmem<Q>) ? sizeof(IdsSmem<Q>) : sizeof(BlockSmem<Q>);
template <int Q, int cb>
__device__ __forceinline__ void mv_body(const KJob& J, int local, const int* skip, unsigned char* raw, int& last) {
    const int g = local / J.S, sp = local % J.S;
    const int k0 = sp * J.kr, k1 = min(J.k, k0 + J.kr);
    const int warp = threadIdx.x >> 5;
    // a skipped token (set_skip): no work.  The flag changes only between launches (skip_gate, on the same stream), so
    // every block of the launch returns and no split counter moves
    if (skip != nullptr && *skip) return;
    Xin x;
    if (warp < J.nc) {
        if (J.xf != nullptr) x.f = J.xf + warp * J.xf_cs;
        else x.q = (const Q81*) ((const uint8_t*) J.xq + warp * J.xq_cs);
    }
    float* out;
#if defined(EXL3_TC)
    if (J.ring) {
        // one activation over at most kRingK inputs: ids_gemv over the block's inputs (the same fragments, activations
        // and MMA order as block_gemv's - the same bits - with one barrier, not one a chunk)
        IdsSmem<Q>& sm = *reinterpret_cast<IdsSmem<Q>*>(raw);
        Xin xb;
        if (J.xf != nullptr) xb.f = J.xf + k0;
        else xb.q = J.xq + k0 / 32;
        ids_gemv<Q, cb>(J.tr + (size_t) g * J.bw + (size_t) (k0 / 16) * 8 * Words<Q>::W, k1 - k0, xb, J.suh + k0, sm);
        out = sm.out;
    } else
#endif
    {
        BlockSmem<Q>& sm = *reinterpret_cast<BlockSmem<Q>*>(raw);
        if (J.bw != 0) block_gemv<Q, cb>(J.tr + (size_t) g * J.bw, 8, 0, k0, k1, x, J.suh, J.nc, sm);
        else block_gemv<Q, cb>(J.tr, J.ld, g * 8, k0, k1, x, J.suh, J.nc, sm);
        out = sm.out;
    }
    const float* bias = J.bias != nullptr ? J.bias + g * kCols : nullptr;
    if (J.S == 1) {
        if (warp < J.nc)
            epilogue(out + warp * kCols, J.svh + g * kCols, J.alpha, bias, J.y + warp * J.y_cs + g * kCols);
        return;
    }
    if (threadIdx.x < kCols)
        for (int c = 0; c < J.nc; ++c)
            J.part[((size_t) c * J.S + sp) * J.n + g * kCols + threadIdx.x] = out[c * kCols + threadIdx.x];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&J.cnt[g], 1u) == (unsigned) (J.S - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < kCols)
        for (int c = 0; c < J.nc; ++c) {
            float s = 0.0f;
            for (int i = 0; i < J.S; ++i)
                s += *(volatile const float*) &J.part[((size_t) c * J.S + i) * J.n + g * kCols + threadIdx.x];
            out[c * kCols + threadIdx.x] = s;
        }
    __syncthreads();
    if (warp < J.nc)
        epilogue(out + warp * kCols, J.svh + g * kCols, J.alpha, bias, J.y + warp * J.y_cs + g * kCols);
    if (threadIdx.x == 0) J.cnt[g] = 0u;
}
template <int Q, int cb, int NJ>
__global__ void EXL3_BOUNDS(kMinBlocksMv<Q>) mv_kernel(const KBatchT<NJ> b) {
    __shared__ __align__(16) unsigned char sm[kMvSmem<Q>];
    __shared__ int last;
    if constexpr (NJ == 1) {
        mv_body<Q, cb>(b.j[0], (int) blockIdx.x, b.skip, sm, last);
    } else {
        // the block's job by compile-time indices only: each slot's fields are then the instructions' constant
        // operands (a runtime index into the parameters makes every field a dependent load at the block's start)
        static_assert(NJ <= kMaxMvJobs);
        const int bx = (int) blockIdx.x;
#pragma unroll
        for (int q = 0; q < NJ; ++q) {
            const int lo = q > 0 ? b.blk_end[q - 1] : 0;
            if (q < b.n && bx >= lo && bx < b.blk_end[q]) {
                mv_body<Q, cb>(b.j[q], bx - lo, b.skip, sm, last);
                return;
            }
        }
    }
}

// matrix j's part p for the 128 outputs of band g at rate Q, its trellis tr_bytes long
// (kR: by ids_gemv, k <= kRingK - the host's pick, so that each body takes only its own registers)
template <int Q, int cb, bool kR>
__device__ __forceinline__ void ids_body(const KIds& a, int j, int g, int p, size_t off, size_t part_bytes,
                                         size_t tr_bytes, void* raw) {
    const uint8_t* blob = (const uint8_t*) (a.table != nullptr ? a.table[a.ids[j]] : a.w[j]) + off +
                          (size_t) p * part_bytes;
    Xin x;
    x.f = a.table != nullptr ? a.x + (size_t) (j / a.x_every) * a.x_stride : a.xs[j];
    float* y = a.table != nullptr ? a.y + (size_t) j * a.y_stride : a.ys[j];
    // (the GGUF form's band-major trellis: band g is a k x 128 matrix of its own, exl3_format.hpp)
    const uint32_t* tr = (const uint32_t*) blob + band_at<Q>(g, a.k);
    const float* out;
#if defined(EXL3_TC)
    if constexpr (kR) {
        IdsSmem<Q>& sm = *reinterpret_cast<IdsSmem<Q>*>(raw);
        // (the activation and its signs by 16-byte loads from 3 bits; narrower rates gain nothing from them)
        ids_gemv<Q, cb, (Q >= 6)>(tr, a.k, x, (const uint16_t*) (blob + tr_bytes), sm);
        out = sm.out;
    } else
#endif
    {
        BlockSmem<Q>& sm = *reinterpret_cast<BlockSmem<Q>*>(raw);
        block_gemv<Q, cb>(tr, 8, 0, 0, a.k, x, (const uint16_t*) (blob + tr_bytes), 1, sm);
        out = sm.out;
    }
    if ((threadIdx.x >> 5) == 0)
        block_out(out, (const uint16_t*) (blob + tr_bytes + 2 * (size_t) a.k) + g * kCols,
                  y + (size_t) p * a.y_part + g * kCols);
}

// the shared memory of an expert body at rate Q, by ids_gemv (kR) or block_gemv
template <int Q, bool kR>
constexpr size_t kIdsSmem = kR && sizeof(IdsSmem<Q>) > sizeof(BlockSmem<Q>) ? sizeof(IdsSmem<Q>) : sizeof(BlockSmem<Q>);
// the rates of ids_rates_kernel's narrow launch: K2 <= 8, or by ids_gemv to 10 (64 registers: four blocks an SM)
template <bool kR>
constexpr int kNarrowTop = kR ? 10 : 8;

// grid (n / 128, count, parts): matrix j's part blockIdx.z for 128 outputs - moe_gate_up_kernel's arithmetic for one
// expert, so an expert's values are the same bits by either path
template <int Q, int cb, bool kR>
__global__ void EXL3_BOUNDS(kMinBlocksX<Q <= kNarrowTop<kR> ? 8 : Q>) ids_kernel(const KIds a) {
    __shared__ __align__(16) unsigned char raw[kIdsSmem<Q, kR>];
    if (a.skip != nullptr && *a.skip) return;   // a skipped token (set_skip, as mv_kernel)
    ids_body<Q, cb, kR>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.off, a.part_bytes, a.tr_bytes, raw);
}

// ids_kernel for matrices of their own rates (mul1): each block reads its matrix's K2 and runs that rate's body, the
// same code as ids_kernel's, so each output is the same bits as a launch of its rate alone.  Two launches of the
// whole grid share the rates - kWide false the ones to kNarrowTop (ids_kernel's four blocks an SM), true the wider
// (two) - and a block of the other's returns at once.  Shared memory: the launch's widest rate's (dynamic).
template <bool kWide, bool kR>
__global__ void EXL3_BOUNDS(kWide ? 2 : kMinBlocksX<8>) ids_rates_kernel(const KIds a) {
    extern __shared__ __align__(16) unsigned char raw[];
    if (a.skip != nullptr && *a.skip) return;
    const int j = blockIdx.y, g = blockIdx.x, p = blockIdx.z;
    const int K2 = a.rates != nullptr ? a.rates[a.ids[j]] : a.k2s[j];
    if ((K2 > kNarrowTop<kR>) != kWide) return;
    const size_t tb = (size_t) (a.k / 16) * (size_t) (a.n / 16) * 16u * (size_t) K2, pb = gguf_bytes_at(a.k, a.n, K2);
    const size_t off = a.orates != nullptr ? 2 * gguf_bytes_at(a.k, a.n, a.orates[a.ids[j]]) : a.off;
#define EXL3_RATE(KK)                                                                              \
    case KK:                                                                                       \
        if constexpr ((KK > kNarrowTop<kR>) == kWide)                                              \
            ids_body<KK, 2, kR>(a, j, g, p, off, pb, tb, raw);                                     \
        break;
    switch (K2) {
        EXL3_RATE(2) EXL3_RATE(3) EXL3_RATE(4) EXL3_RATE(5) EXL3_RATE(6) EXL3_RATE(7) EXL3_RATE(8) EXL3_RATE(9) EXL3_RATE(10) EXL3_RATE(11)
        EXL3_RATE(12) EXL3_RATE(13) EXL3_RATE(14) EXL3_RATE(15) EXL3_RATE(16)
        default: break;
    }
#undef EXL3_RATE
}

// ---------------------------------------------------------------- mv_ids over a verify window, grouped
// A window of T tokens has T * k entries; on the drafted 8K runs about half repeat an expert another entry of the call
// already picked, and the misses' entries read the engine's expert of zeros.  ids_group_kernel lists, once a layer
// call, each expert the entries picked (in the order of its first entry) with its entries, and the entries whose
// slot is `zero`.  ids_win_rates_kernel then decodes each picked expert's tiles once for up to kTok of its entries
// (block_gemv's activations as the MMA's columns: an activation's sums do not depend on the others, the bits of
// ids_rates_kernel's entry alone) and writes the zero entries' zeros without reading the blob.
constexpr int kGrpMax = 256;   // entries a grouped call takes (16 rows x 8 picks x 2)
// grp[kGrpRec + y]: group y's expert, -1 past the groups - a block's expert in one load, not after start / ent / ids
constexpr int kGrpRec = 3 * kGrpMax + 3;
// a kGrpMax-thread block's exclusive prefix sum of v (every thread calls it), and the total
__device__ __forceinline__ int grp_scan(int v, int* ws, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = lane < kGrpMax / 32 ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        if (lane < kGrpMax / 32) ws[lane] = t;
    }
    __syncthreads();
    total = ws[kGrpMax / 32 - 1];
    const int r = x - v + (w > 0 ? ws[w - 1] : 0);
    __syncthreads();   // (ws again)
    return r;
}
__global__ void __launch_bounds__(kGrpMax) ids_group_kernel(const int32_t* __restrict__ ids, const void* const* table,
                                                            const void* zero, int count, int* __restrict__ grp) {
    __shared__ int sid[kGrpMax], gis[kGrpMax], cnt[kGrpMax], sst[kGrpMax], ws[kGrpMax / 32];
    const int j = threadIdx.x;
    const int e = j < count ? ids[j] : -1;
    const bool z = j < count && zero != nullptr && table[e] == zero;
    sid[j] = e;
    cnt[j] = 0;
    __syncthreads();
    // the entry's first entry of its expert (f) and the earlier entries of it (rank)
    int f = j, rank = 0;
    if (j < count && !z)
        for (int i = 0; i < j; ++i)
            if (sid[i] == e) {
                if (f == j) f = i;
                ++rank;
            }
    const bool lead = j < count && !z && f == j;
    int ng = 0, nz = 0, tot = 0;
    const int gi = grp_scan(lead, ws, ng);   // groups in the order of their first entries
    const int zi = grp_scan(z, ws, nz);
    if (z) grp[2 + (count + 1) + count + zi] = j;
    if (j == 0) grp[0] = ng, grp[1] = nz;
    gis[j] = gi;
    __syncthreads();
    const int g = j < count && !z ? gis[f] : -1;
    if (g >= 0) atomicAdd(&cnt[g], 1);
    __syncthreads();
    const int st = grp_scan(j < ng ? cnt[j] : 0, ws, tot);
    if (j < ng) grp[2 + j] = st;
    if (j == 0) grp[2 + ng] = tot;
    sst[j] = st;
    __syncthreads();
    if (g >= 0) grp[2 + (count + 1) + sst[g] + rank] = j;
    if (lead) grp[kGrpRec + gi] = e;
    if (j >= ng && j < count) grp[kGrpRec + j] = -1;
}

// group blockIdx.y's expert at its rate for up to kTok of its entries a pass (the rows of ids_body's one), or past the
// groups a zero entry's 128 outputs of part blockIdx.z
template <int Q, int cb>
__device__ __forceinline__ void win_rates_body(const KIds& a, int g, int p, int e, int m0, int m1, size_t off,
                                               size_t part_bytes, size_t tr_bytes, void* raw) {
    const uint8_t* blob = (const uint8_t*) a.table[e] + off + (size_t) p * part_bytes;
    const uint32_t* tr = (const uint32_t*) blob + band_at<Q>(g, a.k);
    const uint16_t* suh = (const uint16_t*) (blob + tr_bytes);
    const uint16_t* svh = (const uint16_t*) (blob + tr_bytes + 2 * (size_t) a.k) + g * kCols;
    const int* ent = a.grp + 2 + (a.count + 1);
    const int warp = threadIdx.x >> 5;
#if defined(EXL3_TC)
    if constexpr (Q <= kNarrowTop<true>) {
        if (m1 - m0 <= kNcRing && a.k <= kRingK) {   // up to kNcRing entries: the ring body, its columns, one pass
            // (more: block_gemv's kTok entries a pass - ring passes would decode the bits again)
            IdsNSmem<Q>& sn = *reinterpret_cast<IdsNSmem<Q>*>(raw);
            const int nc = m1 - m0;
            ids_gemv_n<Q, cb>(tr, a.k, a.x, ent + m0, a.x_every, a.x_stride, nc, suh, sn);
            if (warp < nc) {
                const int j = ent[m0 + warp];
                block_out(sn.out + warp * kCols, svh, a.y + (size_t) j * a.y_stride + (size_t) p * a.y_part + g * kCols);
            }
            return;
        }
    }
#endif
    BlockSmem<Q>& sm = *reinterpret_cast<BlockSmem<Q>*>(raw);
    for (int mm = m0; mm < m1; mm += kTok) {
        const int nc = min(kTok, m1 - mm);
        Xin x;
        const int j = warp < nc ? ent[mm + warp] : 0;
        if (warp < nc) x.f = a.x + (size_t) (j / a.x_every) * a.x_stride;
        block_gemv<Q, cb>(tr, 8, 0, 0, a.k, x, suh, nc, sm);
        if (warp < nc) block_out(sm.out + warp * kCols, svh, a.y + (size_t) j * a.y_stride + (size_t) p * a.y_part + g * kCols);
        __syncthreads();
    }
}
template <bool kWide>
__global__ void EXL3_BOUNDS(kWide ? 2 : kMinBlocksX<8>) ids_win_rates_kernel(const KIds a) {
    extern __shared__ __align__(16) unsigned char raw[];
    if (a.skip != nullptr && *a.skip) return;
    const int y = blockIdx.y, g = blockIdx.x, p = blockIdx.z;
    const int ng = a.grp[0], e = a.grp[kGrpRec + y];
    if (e < 0) {   // a zero entry (the narrow launch writes them)
        if (kWide || y - ng >= a.grp[1]) return;
        const int j = a.grp[2 + (a.count + 1) + a.count + (y - ng)];
        if (threadIdx.x < kCols) a.y[(size_t) j * a.y_stride + (size_t) p * a.y_part + g * kCols + threadIdx.x] = 0.0f;
        return;
    }
    const int* start = a.grp + 2;
    const int m0 = start[y], m1 = start[y + 1];
    const int K2 = a.rates[e];
    if ((K2 > kNarrowTop<false>) != kWide) return;
    const size_t tb = (size_t) (a.k / 16) * (size_t) (a.n / 16) * 16u * (size_t) K2, pb = gguf_bytes_at(a.k, a.n, K2);
    const size_t off = a.orates != nullptr ? 2 * gguf_bytes_at(a.k, a.n, a.orates[e]) : a.off;
#define EXL3_RATE(KK)                                                                              \
    case KK:                                                                                       \
        if constexpr ((KK > kNarrowTop<false>) == kWide) win_rates_body<KK, 2>(a, g, p, e, m0, m1, off, pb, tb, raw); \
        break;
    switch (K2) {
        EXL3_RATE(2) EXL3_RATE(3) EXL3_RATE(4) EXL3_RATE(5) EXL3_RATE(6) EXL3_RATE(7) EXL3_RATE(8) EXL3_RATE(9) EXL3_RATE(10) EXL3_RATE(11)
        EXL3_RATE(12) EXL3_RATE(13) EXL3_RATE(14) EXL3_RATE(15) EXL3_RATE(16)
        default: break;
    }
#undef EXL3_RATE
}

// ---------------------------------------------------------------- a verify window's routed experts
// gf::moe_win_experts' grouping (group g: one expert, its blob at grp_ptr[g]; its entries e = t * 8 + i at
// grp_ent[grp_start[g] ..)), each group's weights read and decoded once for up to kTok of its tokens at a time (as
// exllamav3's fused MoE runs a run of slots that picked one expert as the rows of one MMA tile), with the token
// path's arithmetic per entry: every token's output is moe_gate_up + moe_down's for it alone, bit for bit
struct KWin {
    const unsigned long long* grp_ptr;
    const int *grp_start, *grp_ent, *n_groups;
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const float* cpu_part;
    size_t cpu_stride;
    const int* cpu_flag;
    const float* x;
    size_t x_stride;
    float* h;            // [T * 8][n_ff]: the gate's values, then the swiglu
    float* u;            // [T * 8][n_ff]: the up's values
    float* part;         // [T * 8][n_embd]
    const float* sh_out; // [T][n_embd]
    float* out;
    size_t out_stride;
    unsigned* cnt_gu;    // groups x n_ff / 128: the gate / up pairs
    size_t suh[3], svh[3], tr[3];
    int k, n_embd, n_ff;
    float limit;
};

// grid (n_ff / 128, groups at most, 2): group blockIdx.y's gate (z 0, into h) or up (z 1, into u) for 128 h values of
// each of its entries, kTok entries a pass; the pair's second block to finish turns them into the clamped swiglu
template <int Q, int cb>
__global__ void EXL3_BOUNDS(kMinBlocksX<Q>) win_gu_kernel(const KWin a) {
    __shared__ __align__(16) BlockSmem<Q> sm;
    __shared__ int last;
    const int grp = blockIdx.y, g = blockIdx.x, r = blockIdx.z;
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    float* dst = r == 0 ? a.h : a.u;
    for (int mm = m0; mm < m1; mm += kTok) {
        const int nc = min(kTok, m1 - mm);
        Xin x;
        if (warp < nc) x.f = a.x + (size_t) (a.grp_ent[mm + warp] >> 3) * a.x_stride;
        block_gemv<Q, cb>((const uint32_t*) (blob + a.tr[r]) + band_at<Q>(g, a.n_embd), 8, 0, 0, a.n_embd, x,
                          (const uint16_t*) (blob + a.suh[r]), nc, sm);
        if (warp < nc)
            block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[r]) + g * kCols,
                      dst + (size_t) a.grp_ent[mm + warp] * a.n_ff + g * kCols);
        __syncthreads();
    }
    if (!pair_last(a.cnt_gu + grp * (a.n_ff / kCols) + g, last)) return;
    if (threadIdx.x < kCols)
        for (int m = m0; m < m1; ++m) {
            const size_t row = (size_t) a.grp_ent[m] * a.n_ff + g * kCols + threadIdx.x;
            a.h[row] = swiglu(*(volatile const float*) &a.h[row], *(volatile const float*) &a.u[row], a.limit);
        }
}

// grid (n_embd / 128, groups at most): group blockIdx.y's down rows for 128 outputs of each entry into its part rows
template <int Q, int cb>
__global__ void EXL3_BOUNDS(kMinBlocksX<Q>) win_down_kernel(const KWin a) {
    __shared__ __align__(16) BlockSmem<Q> sm;
    const int grp = blockIdx.y, g = blockIdx.x;
    if (grp >= *a.n_groups) return;
    const uint8_t* blob = (const uint8_t*) a.grp_ptr[grp];
    const int warp = threadIdx.x >> 5;
    const int m0 = a.grp_start[grp], m1 = a.grp_start[grp + 1];
    for (int mm = m0; mm < m1; mm += kTok) {
        const int nc = min(kTok, m1 - mm);
        Xin x;
        if (warp < nc) x.f = a.h + (size_t) a.grp_ent[mm + warp] * a.n_ff;
        block_gemv<Q, cb>((const uint32_t*) (blob + a.tr[2]) + band_at<Q>(g, a.n_ff), 8, 0, 0, a.n_ff, x,
                          (const uint16_t*) (blob + a.suh[2]), nc, sm);
        if (warp < nc)
            block_out(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh[2]) + g * kCols,
                      a.part + (size_t) a.grp_ent[mm + warp] * a.n_embd + g * kCols);
        __syncthreads();
    }
}

// grid (n_embd / 128, T): each token's outputs, moe_down_kernel's combine (an entry off the device adds 0)
__global__ void __launch_bounds__(kCols) win_combine_kernel(const KWin a) {
    const int t = blockIdx.y, r = blockIdx.x * kCols + threadIdx.x;
    float p[8];
    for (int i = 0; i < a.k; ++i) {
        const int e = t * 8 + i;
        p[i] = a.plan_ptr[e] != 0ull ? a.part[(size_t) e * a.n_embd + r] : 0.0f;
    }
    a.out[(size_t) t * a.out_stride + r] =
        combine(a.plan_w + t * 8, p, a.k,
                a.cpu_flag != nullptr && a.cpu_flag[t] ? a.cpu_part + (size_t) t * a.cpu_stride + r : nullptr,
                a.sh_out != nullptr ? a.sh_out[(size_t) t * a.n_embd + r] : 0.0f);
}

__global__ void win_wait_kernel(const unsigned* p, unsigned v) {
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) p != v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
}

// ---------------------------------------------------------------- reconstruction
// grid (n / 128, k / 128): the 128 x 128 block of W = diag(suh) H W' H diag(svh), written transposed (dst[c][r]).
// bw != 0: the GGUF form's band-major tiles (band nb a k x 128 matrix bw words long), as inner_rows_kernel reads them
template <int Q, int cb>
__global__ void __launch_bounds__(kThreads) recon_rows_kernel(const uint32_t* __restrict__ tr, int ld, size_t bw,
                                                              const uint16_t* __restrict__ suh,
                                                              const uint16_t* __restrict__ svh, int k, uint16_t* dst,
                                                              bool bf16) {
    constexpr int W = 4 * Q;
    constexpr int P = kCols + 2;   // padded row (halves)
    __shared__ __half tile[kCols * P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = blockIdx.x, kb = blockIdx.y;
    // decode: warp w takes the 16-row slices w (8 tiles each)
    for (int ks = warp; ks < 8; ks += kWarps) {
        const uint32_t* src = bw != 0 ? tr + (size_t) nb * bw + (size_t) (kb * 8 + ks) * 8 * W
                                      : tr + ((size_t) (kb * 8 + ks) * ld + nb * 8) * W;
        for (int t = 0; t < 8; ++t) {
            float v[8];
            decode8<Q, cb>(src + t * W, lane, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = ks * 16 + (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
                const int c = t * 16 + (lane >> 2) + 8 * (j >> 2);
                tile[r * P + c] = __float2half_rn(v[j]);
            }
        }
    }
    __syncthreads();
    // H along the outputs (each row of 128 is one block)
    for (int r = warp; r < kCols; r += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[r * P + lane * 4 + i]);
        had128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) tile[r * P + lane * 4 + i] = __float2half_rn(v[i]);
    }
    __syncthreads();
    // H along the inputs, the scales, the transposed store
    for (int c = warp; c < kCols; c += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[(lane * 4 + i) * P + c]);
        had128(v, lane);
        const float sv = h2f(svh[nb * kCols + c]);
        uint16_t* d = dst + (size_t) (nb * kCols + c) * k + kb * kCols + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float w = v[i] * sv * h2f(suh[kb * kCols + lane * 4 + i]);
            if (bf16) {
                const uint32_t u = __float_as_uint(w);
                d[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
            } else {
                d[i] = __half_as_ushort(__float2half_rn(w));
            }
        }
    }
}

// grid (n / 128, k / 16): W' row-major, one tile per warp
template <int Q, int cb>
__global__ void __launch_bounds__(kThreads) recon_inner_kernel(const uint32_t* __restrict__ tr, int ld, int n,
                                                               uint16_t* dst) {
    constexpr int W = 4 * Q;
    const int lane = threadIdx.x & 31, t = threadIdx.x >> 5;
    const int tc = blockIdx.x * 8 + t, ks = blockIdx.y;
    float v[8];
    decode8<Q, cb>(tr + ((size_t) ks * ld + tc) * W, lane, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = ks * 16 + (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
        const int c = tc * 16 + (lane >> 2) + 8 * (j >> 2);
        dst[(size_t) r * n + c] = __half_as_ushort(__float2half_rn(v[j]));
    }
}

// grid (n / 128, k / 128): W' of the 128 x 128 block, transposed (dst[c][r]) - the decoded values alone.  Each warp
// decodes its slice's 8 tiles into the block's tile (half2 pairs of rows, conflict-free), then writes 256-byte rows.
template <int Q, int cb>
__global__ void __launch_bounds__(kThreads) inner_rows_kernel(const uint32_t* __restrict__ tr, int ld, size_t bw, int k,
                                                              uint16_t* __restrict__ dst) {
    constexpr int W = 4 * Q;
    constexpr int P = kCols + 8;   // a column's 128 rows, padded (halves; 16-byte rows)
    __shared__ __align__(16) __half tile[kCols * P];   // tile[c * P + r]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = blockIdx.x, kb = blockIdx.y;
    for (int ks = warp; ks < 8; ks += kWarps) {
        // (bw: the GGUF form's band-major tiles, band nb a k x 128 matrix bw words long)
        const uint32_t* src = bw != 0 ? tr + (size_t) nb * bw + (size_t) (kb * 8 + ks) * 8 * W
                                      : tr + ((size_t) (kb * 8 + ks) * ld + nb * 8) * W;
        const int r = ks * 16 + 2 * t;
#pragma unroll
        for (int tc = 0; tc < 8; ++tc) {
            uint32_t f[4];
            frag8<Q, cb>(src + tc * W, lane, f);
            const int c = tc * 16 + g;
            *reinterpret_cast<uint32_t*>(&tile[c * P + r]) = f[0];
            *reinterpret_cast<uint32_t*>(&tile[c * P + r + 8]) = f[1];
            *reinterpret_cast<uint32_t*>(&tile[(c + 8) * P + r]) = f[2];
            *reinterpret_cast<uint32_t*>(&tile[(c + 8) * P + r + 8]) = f[3];
        }
    }
    __syncthreads();
    for (int c = warp; c < kCols; c += kWarps)
        *reinterpret_cast<uint2*>(dst + (size_t) (nb * kCols + c) * k + kb * kCols + lane * 4) =
            *reinterpret_cast<const uint2*>(&tile[c * P + lane * 4]);
}

// one warp per 128 values of a row: the rotated FP16 input of an EXL3 matrix (rows_rot_f16) ...
__global__ void __launch_bounds__(kThreads) rows_rot_f16_kernel(const float* __restrict__ x, int ldx,
                                                                const int* __restrict__ idx, int nrows, int ncols,
                                                                const uint16_t* __restrict__ suh, uint16_t* out) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    Xin xin;
    xin.f = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx;
    float v[4], sc[4];
    chunk_load(xin, suh, b * kCols, lane, v, sc);
    chunk_store(v, sc, lane, reinterpret_cast<__half*>(out) + (size_t) r * ncols + b * kCols);
}
// ... and its output rotation in place (block_out's arithmetic)
__global__ void __launch_bounds__(kThreads) rows_rot_out_kernel(float* y, int ldy, int nrows, int ncols,
                                                                const uint16_t* __restrict__ svh) {
    const int lane = threadIdx.x & 31, nb = ncols / kCols;
    const int w = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (w >= nrows * nb) return;
    const int r = w / nb, b = w % nb;
    float* p = y + (size_t) r * ldy + b * kCols;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = p[lane * 4 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) p[lane * 4 + i] = __fmul_rn(v[i], h2f(svh[b * kCols + lane * 4 + i]));
}

__global__ void rows_f16_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ idx, int ncols,
                                uint16_t* __restrict__ out) {
    const int r = blockIdx.y;
    const float* src = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx;
    uint16_t* dst = out + (size_t) r * ncols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ncols; c += gridDim.x * blockDim.x)
        dst[c] = __half_as_ushort(__float2half_rn(src[c]));
}

// ---------------------------------------------------------------- the prompt path's tensor-core GEMMs (sm_80+)
// A block: BM rows x 128 outputs (one output rotation block).  Per 128 inputs the block's rows are scaled by suh,
// rotated and stored FP16 in shared memory (the A operands); per 16-row slice each warp decodes its 16 x 16 tile
// straight into mma.m16n8k16's B fragments - a lane's 8 steps ARE the fragment order (steps 0,1 / 2,3 rows 2t+{0,1} /
// 2t+8+{0,1} of column g, steps 4..7 the same of column g + 8) - and multiplies every m-tile of the block with them.
// The output rotation and svh run on the F32 tile in shared memory.
#if !defined(STRATA_USE_HIP)
namespace tc {

constexpr int AP = 136;   // the A rows' pitch (halves)
constexpr int TP = 136;   // the F32 chunk's row pitch (floats): 8-byte stores of 4 rows land on distinct banks, rows stay 16-byte aligned
constexpr int EP = 32;    // rows of the F32 output tile at a time (the epilogue's chunk): its shared memory is the same at any BM

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// the lane's 4 B registers of tile t (words staged in st): b[0..1] columns 0..7, b[2..3] columns 8..15
template <int Q, int cb>
__device__ __forceinline__ void tile_frags(const uint32_t* st, int lane, uint32_t* b) {
    uint32_t f[4];
    frag8<Q, cb>(st, lane, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = f[i];
}

// A[r][j] = FP16(H(x_r * suh)[j]), j < 128, for the block's rows (zero past nrows).  x_r: F32 row idx[r] of xf (ldx)
// when xf is given, else FP16 row r of xh (ldx).  Every warp, BM / 8 rows each.
template <int BM>
__device__ __forceinline__ void load_a(const float* __restrict__ xf, const int* __restrict__ idx,
                                       const __half* __restrict__ xh, int ldx, int r0, int nrows, int k0,
                                       const uint16_t* __restrict__ suh, __half* A) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int rr = warp; rr < BM; rr += kWarps) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r = r0 + rr;
        if (rr < nrows) {
            const int c = k0 + lane * 4;
            if (xf != nullptr) {
                const float* src = xf + (size_t) (idx != nullptr ? idx[r] : r) * ldx + c;   // (null idx: row r)
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = src[i];
            } else {
                const __half* src = xh + (size_t) r * ldx + c;
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __half2float(src[i]);
            }
            if (suh != nullptr) {   // (null: xh holds A's rows already, H(x * suh) rounded to FP16: exact back and forth)
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= h2f(suh[c + i]);
                had128(v, lane);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) A[rr * AP + lane * 4 + i] = __float2half_rn(v[i]);
    }
}

// a_frags for A rows P halves apart (the pipelined stages' narrower rows)
template <int P>
__device__ __forceinline__ void a_frags_p(const __half* A, int mt, int s, int lane, uint32_t* a) {
    // one ldmatrix.x4: lanes 0-7 / 8-15 / 16-23 / 24-31 give the rows of a[0] (rows 0-7, columns 0-7) / a[1] (rows
    // 8-15) / a[2] (rows 0-7, columns 8-15) / a[3]: the same values in the same registers as four 32-bit loads
    const __half* p = A + (mt * 16 + (lane & 15)) * P + s * 16 + (lane >> 4) * 8;
    const uint32_t ad = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(ad));
}

// the m-tile's A registers for the 16-column slice s of A
__device__ __forceinline__ void a_frags(const __half* A, int mt, int s, int lane, uint32_t* a) {
    a_frags_p<AP>(A, mt, s, lane, a);
}

// acc's rows [c0, c0 + EP) (this warp's 16 columns of them) -> T[EP][128] F32
template <int MT>
__device__ __forceinline__ void store_acc(const float (&acc)[MT][2][4], int c0, float* T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt * 16 < c0 || mt * 16 >= c0 + EP) continue;
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c = warp * 16 + ns * 8 + 2 * t, r = mt * 16 - c0 + g;
            *reinterpret_cast<float2*>(T + r * TP + c) = make_float2(acc[mt][ns][0], acc[mt][ns][1]);
            *reinterpret_cast<float2*>(T + (r + 8) * TP + c) = make_float2(acc[mt][ns][2], acc[mt][ns][3]);
        }
    }
}

// shared memory of a kernel at BM rows: the A rows (1 or 2 matrices), then (reused) the epilogue's F32 chunk
// gemm_kernel at BM 64 on A's rows already made (GArgs::xpre): the A rows twice, the chunk the mma steps read and the
// next one's landing (cp.async)
constexpr int KC = 64, KP = KC + 8;   // the pipeline's stage: 64 inputs of each row (4 mma steps), rows KP halves apart
constexpr size_t smem_bytes_pre(int BM) {
    return (size_t) 2 * BM * KP * 2 > (size_t) EP * TP * 4 ? (size_t) 2 * BM * KP * 2 : (size_t) EP * TP * 4;
}
constexpr size_t smem_bytes(int BM, int mats) {
    return (size_t) mats * BM * AP * 2 > (size_t) mats * EP * TP * 4 ? (size_t) mats * BM * AP * 2
                                                                        : (size_t) mats * EP * TP * 4;
}

struct GArgs {
    const uint8_t* wbase;     // expert e's blob at wbase + e * stride (dense: 0, the offsets are pointers) ...
    size_t stride;
    const int64_t* woff;      // ... or (given, device) at wbase + woff[e]
    size_t tr[3], suh[3], svh[3];
    int ld[3];                // tiles per 16-row slice of each matrix ...
    size_t gs[3];             // ... and words from one 128-column block's tiles to the next's: row-major 8 tiles (ld =
                              // n / 16), the GGUF form's band-major a band (ld = 8, gs = band_words)
    const int* bounds;        // device: expert e's rows [bounds[e], bounds[e + 1]) (null: one matrix, rows [0, m))
    int row0, m;              // local row of a sorted row: bounds[e] - row0 + r
    int k, n;                 // of the matrix (gate/up: n_embd, n_ff)
    const float* xf;          // F32 input rows by index (idx[local row]) ...
    const int* idx;
    const __half* xh;         // ... or FP16 rows by local row
    int ldx;
    float* y;                 // F32 output rows (ldy), y = beta y + out ...
    const int* oidx;          // (given) local row r's output row is oidx[r]
    int ldy;
    float beta;
    bool y16;                 // gemm_kernel, beta 0: y as BF16 rows (uint16_t, ldy), round to nearest even
    int mats;                 // gemm_kernel: 1, or 2 (blockIdx.z = 2 e + m: matrix m's output at column m * n)
    bool xpre;                // gemm_kernel: xh's rows are A's already (H(x * suh) in FP16, swiglu_kernel's down rows)
    const __half* xh2;        // gemm_kernel, mats 2 with xpre: matrix 1's rows (xh: matrix 0's)
    __half* h;                // ... or (gate/up) the swiglu as FP16 rows (ldh)
    int ldh;
    float limit;
    const uint8_t* rates;     // (given, device) expert e's K2: a launch at rate Q covers only those at Q (the offsets
                              // above are Q's); null: every expert
    const uint8_t* orates;    // (given, device) expert e's blob 2 gguf_bytes() at orates[e] further (its compact down)
};

// one matrix: y = beta y + H(H(x * suh) W') * svh.  grid (row blocks of BM, n / 128, experts); dynamic shared
// memory smem_bytes(BM, 1).  BM only sets how many rows share one decode of the trellis: every output's sum is the
// same mma sequence at any BM, so the bits are too
// Blocks an SM the compiler is held to, by BM: 4 to BM 64 (64 registers; on its own BM 64 at K2 >= 8 takes 80-90 and
// keeps 3 blocks, which measured slower), 2 at BM 128.
template <int Q, int BM>
constexpr int kGemmBlocks = BM > 64 ? 2 : 4;
template <int Q, int cb, int BM>
__global__ void EXL3_BOUNDS((kGemmBlocks<Q, BM>)) gemm_kernel(const GArgs a) {
    constexpr int W = 4 * Q, MT = BM / 16;
    extern __shared__ __align__(16) unsigned char sm[];   // A (BM x AP halves), then the F32 chunks
    __shared__ uint32_t stage[kWarps][64];
    __half* A = reinterpret_cast<__half*>(sm);
    float* T = reinterpret_cast<float*>(sm);
    const int mi = a.mats == 2 ? (int) blockIdx.z & 1 : 0;
    const int e = a.mats == 2 ? (int) blockIdx.z >> 1 : (int) blockIdx.z, rb = blockIdx.x, g = blockIdx.y;
    if (a.rates != nullptr && a.rates[e] != Q) return;
    const int e0 = a.bounds != nullptr ? a.bounds[e] - a.row0 : 0;
    const int ne = a.bounds != nullptr ? a.bounds[e + 1] - a.bounds[e] : a.m;
    const int r0 = e0 + rb * BM, nrows = min(BM, ne - rb * BM);
    if (nrows <= 0) return;
    const uint8_t* blob = a.wbase + (a.woff != nullptr ? (size_t) a.woff[e] : (size_t) e * a.stride) +
                          (a.orates != nullptr ? 2 * gguf_bytes_at(a.k, a.n, a.orates[e]) : 0);
    const uint32_t* tr = (const uint32_t*) (blob + a.tr[mi]);
    const uint16_t* suh = (const uint16_t*) (blob + a.suh[mi]);
    const uint16_t* svh = (const uint16_t*) (blob + a.svh[mi]);
    const int ldw = a.ld[mi];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mt_used = (nrows + 15) / 16;   // (m-tiles past the rows: no mma)
    float acc[MT][2][4] = {};
    // the next step's trellis words in registers while this step's decode and mma run (a lane loads W / 32 words,
    // at most 2: W <= 64)
    uint32_t nx[2] = {0u, 0u};
    // (steps are fetched in order, 0, 1, 2, ...: a running pointer, a step's words ldw * W on)
    const uint32_t* wsrc = tr + (size_t) g * a.gs[mi] + (size_t) warp * W + lane;
    const size_t wstep = (size_t) ldw * W;
    const auto fetch = [&](int) {
        if (lane < W) nx[0] = __ldg(wsrc);
        if (lane + 32 < W) nx[1] = __ldg(wsrc + 32);
        wsrc += wstep;
    };
    fetch(0);
    bool piped = false;
    if constexpr (BM >= 64) {
        // A's rows as they are (FP16, xpre): the next stage's 64 inputs of them copied in (cp.async, two buffers of
        // KP-half rows: smem_bytes_pre, about the one 128-input buffer's size, so the blocks an SM stay) while this
        // stage's 4 mma steps run.  The same halves as load_a's (an FP16 value back and forth through F32), rows past
        // nrows zeros as there, and the same steps in the same order: the same sums.
        const __half* xh = (mi == 1 && a.xh2 != nullptr) ? a.xh2 : a.xh;
        if (a.xpre && a.xf == nullptr && (reinterpret_cast<uintptr_t>(xh) & 15) == 0 && (a.ldx & 7) == 0) {
            piped = true;
            const auto issue = [&](int k0, __half* dst) {
                for (int i = threadIdx.x; i < BM * (KC / 8); i += kThreads) {
                    const int rr = i / (KC / 8), q = i % (KC / 8);
                    const bool in = rr < nrows;
                    cp16(dst + rr * KP + q * 8, in ? xh + (size_t) (r0 + rr) * a.ldx + k0 + q * 8 : xh, in ? 16 : 0);
                }
                cp_commit();
            };
            issue(0, A);
            // (a block of BM rows: every m-tile's mma, no test a step; the same mma sequence)
            const auto run = [&](auto full) {
                for (int k0 = 0; k0 < a.k; k0 += KC) {
                    const int c = k0 / KC;
                    if (k0 + KC < a.k) {
                        issue(k0 + KC, A + ((c + 1) & 1) * BM * KP);   // (that buffer's last reads: behind the barrier below)
                        cp_wait<1>();
                    } else {
                        cp_wait<0>();
                    }
                    __syncthreads();
                    const __half* Ac = A + (c & 1) * BM * KP;
#pragma unroll 1
                    for (int s = 0; s < KC / 16; ++s) {
                        const int ks = k0 / 16 + s;
                        __syncwarp();
                        if (lane < W) stage[warp][lane] = nx[0];
                        if (lane + 32 < W) stage[warp][lane + 32] = nx[1];
                        __syncwarp();
                        if (ks + 1 < a.k / 16) fetch(ks + 1);
                        uint32_t b[4];
                        tile_frags<Q, cb>(stage[warp], lane, b);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            if (!decltype(full)::value && mt >= mt_used) break;
                            uint32_t af[4];
                            a_frags_p<KP>(Ac, mt, s, lane, af);
                            mma16816(acc[mt][0], af, b[0], b[1]);
                            mma16816(acc[mt][1], af, b[2], b[3]);
                        }
                    }
                    __syncthreads();
                }
            };
            if (mt_used == MT) run(std::true_type{});
            else run(std::false_type{});
        }
    }
    for (int k0 = 0; !piped && k0 < a.k; k0 += 128) {
        __syncthreads();
        load_a<BM>(a.xf, a.idx, (mi == 1 && a.xh2 != nullptr) ? a.xh2 : a.xh, a.ldx, r0, nrows, k0, a.xpre ? nullptr : suh,
                   A);
        __syncthreads();
#pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            const int ks = k0 / 16 + s;
            __syncwarp();
            if (lane < W) stage[warp][lane] = nx[0];
            if (lane + 32 < W) stage[warp][lane + 32] = nx[1];
            __syncwarp();
            if (ks + 1 < a.k / 16) fetch(ks + 1);
            uint32_t b[4];
            tile_frags<Q, cb>(stage[warp], lane, b);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt >= mt_used) break;
                uint32_t af[4];
                a_frags(A, mt, s, lane, af);
                mma16816(acc[mt][0], af, b[0], b[1]);
                mma16816(acc[mt][1], af, b[2], b[3]);
            }
        }
    }
    const bool vec = (reinterpret_cast<uintptr_t>(a.y) & 15) == 0 && (a.ldy & 3) == 0 && (a.n & 3) == 0;
    for (int c0 = 0; c0 < nrows; c0 += EP) {
        __syncthreads();
        store_acc(acc, c0, T);
        __syncthreads();
        for (int rr = c0 + warp; rr < min(nrows, c0 + EP); rr += kWarps) {
            const float4 tv = *reinterpret_cast<const float4*>(T + (rr - c0) * TP + lane * 4);
            float v[4] = {tv.x, tv.y, tv.z, tv.w};
            had128(v, lane);
            float* yr = a.y + (size_t) (a.oidx != nullptr ? a.oidx[r0 + rr] : r0 + rr) * a.ldy + mi * a.n + g * 128 +
                        lane * 4;
            float o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = v[i] * h2f(svh[g * 128 + lane * 4 + i]);
            if (a.y16) {   // (8 bytes a lane)
                uint16_t* yb = reinterpret_cast<uint16_t*>(a.y) +
                               (size_t) (a.oidx != nullptr ? a.oidx[r0 + rr] : r0 + rr) * a.ldy + mi * a.n + g * 128 +
                               lane * 4;
                uint16_t b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = __float_as_uint(o[i]);
                    b[i] = (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((u >> 16) | 0x40u)
                                                           : (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                }
                if ((reinterpret_cast<uintptr_t>(yb) & 7) == 0)
                    *reinterpret_cast<uint2*>(yb) = make_uint2(b[0] | (uint32_t) b[1] << 16, b[2] | (uint32_t) b[3] << 16);
                else
                    for (int i = 0; i < 4; ++i) yb[i] = b[i];
                continue;
            }
            if (vec) {   // (one 16-byte access a lane: the same values as four)
                float4 w = make_float4(o[0], o[1], o[2], o[3]);
                if (a.beta != 0.0f) {
                    const float4 q = *reinterpret_cast<const float4*>(yr);
                    w = make_float4(a.beta * q.x + o[0], a.beta * q.y + o[1], a.beta * q.z + o[2], a.beta * q.w + o[3]);
                }
                *reinterpret_cast<float4*>(yr) = w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) yr[i] = a.beta != 0.0f ? a.beta * yr[i] + o[i] : o[i];
            }
        }
    }
}

// gate and up (matrices 0 and 1) over the same rows, the clamped swiglu, FP16 h.  grid (row blocks of BM, n / 128,
// experts); dynamic shared memory smem_bytes(BM, 2)
template <int Q, int cb, int BM>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const GArgs a) {
    constexpr int W = 4 * Q, MT = BM / 16;
    extern __shared__ __align__(16) unsigned char sm[];   // A_g, A_u, then the two F32 chunks
    __shared__ uint32_t stage[kWarps][64];
    __half* A[2] = {reinterpret_cast<__half*>(sm), reinterpret_cast<__half*>(sm) + BM * AP};
    float* T[2] = {reinterpret_cast<float*>(sm), reinterpret_cast<float*>(sm) + EP * TP};
    const int e = blockIdx.z, rb = blockIdx.x, g = blockIdx.y;
    if (a.rates != nullptr && a.rates[e] != Q) return;
    const int e0 = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
    const int r0 = e0 + rb * BM, nrows = min(BM, ne - rb * BM);
    if (nrows <= 0) return;
    const uint8_t* blob = a.wbase + (a.woff != nullptr ? (size_t) a.woff[e] : (size_t) e * a.stride);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mt_used = (nrows + 15) / 16;
    float acc[2][MT][2][4] = {};
    uint32_t nx[2][2] = {};   // the next step's trellis words of gate and up (gemm_kernel's prefetch)
    const auto fetch = [&](int ks) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const uint32_t* src =
                (const uint32_t*) (blob + a.tr[m]) + (size_t) g * a.gs[m] + ((size_t) ks * a.ld[m] + warp) * W;
            if (lane < W) nx[m][0] = __ldg(src + lane);
            if (lane + 32 < W) nx[m][1] = __ldg(src + lane + 32);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < a.k; k0 += 128) {
        __syncthreads();
        for (int m = 0; m < 2; ++m)
            load_a<BM>(a.xf, a.idx, a.xh, a.ldx, r0, nrows, k0, (const uint16_t*) (blob + a.suh[m]), A[m]);
        __syncthreads();
#pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            const int ks = k0 / 16 + s;
            uint32_t cur[2][2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                cur[m][0] = nx[m][0];
                cur[m][1] = nx[m][1];
            }
            if (ks + 1 < a.k / 16) fetch(ks + 1);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                __syncwarp();
                if (lane < W) stage[warp][lane] = cur[m][0];
                if (lane + 32 < W) stage[warp][lane + 32] = cur[m][1];
                __syncwarp();
                uint32_t b[4];
                tile_frags<Q, cb>(stage[warp], lane, b);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt >= mt_used) break;
                    uint32_t af[4];
                    a_frags(A[m], mt, s, lane, af);
                    mma16816(acc[m][mt][0], af, b[0], b[1]);
                    mma16816(acc[m][mt][1], af, b[2], b[3]);
                }
            }
        }
    }
    const uint16_t* svg = (const uint16_t*) (blob + a.svh[0]) + g * 128;
    const uint16_t* svu = (const uint16_t*) (blob + a.svh[1]) + g * 128;
    for (int c0 = 0; c0 < nrows; c0 += EP) {
        __syncthreads();
        store_acc(acc[0], c0, T[0]);
        store_acc(acc[1], c0, T[1]);
        __syncthreads();
        for (int rr = c0 + warp; rr < min(nrows, c0 + EP); rr += kWarps) {
            float vg[4], vu[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vg[i] = T[0][(rr - c0) * TP + lane * 4 + i];
                vu[i] = T[1][(rr - c0) * TP + lane * 4 + i];
            }
            had128(vg, lane);
            had128(vu, lane);
            __half* hr = a.h + (size_t) (r0 + rr) * a.ldh + g * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = vg[i] * h2f(svg[lane * 4 + i]), uv = vu[i] * h2f(svu[lane * 4 + i]);
                if (a.limit > 0.0f) {
                    gv = fminf(gv, a.limit);
                    uv = fminf(fmaxf(uv, -a.limit), a.limit);
                }
                hr[i] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
            }
        }
    }
}

// h = FP16 clamped swiglu of gate and up's F32 rows (gu: gate at column c, up at n + c, ldgu apart): gate_up_kernel's
// epilogue, the same float operations, for gemm_kernel's two-matrix launch.  With dsuh given, the row's down input
// instead: H(h * suh_down) in FP16, the transform load_a would make of h in every one of down's column blocks, once
// (the same operations: the down products' bits do not change).  Local row r's expert: bounds[e] - row0 <= r <
// bounds[e + 1] - row0; its down blob at dbase + (dwoff ? dwoff[e] : e * dstride), suh at + dsuh.  grid (rows), 128
struct SwiArgs {
    const float* gu;
    int ldgu, n;
    float limit;
    __half* h;
    int ldh;
    const int* bounds;
    int row0, n_exp;
    const uint8_t* dbase;
    size_t dstride;
    const int64_t* dwoff;
    size_t dsuh;              // 0: plain h
    // (given, device) expert e's down K2 (down n_ff x dn, its part at dtr in the blob): its suh after its own trellis,
    // in dsuh's place (down rows whatever dsuh)
    const uint8_t* drates;
    size_t dtr;
    int dn;
    const uint8_t* dorates;   // (given, device) expert e's down 2 gguf_bytes() at dorates[e] into its blob (compact)
};
// a k x n matrix's trellis bytes at K2 (trellis_bytes()), on the card
__device__ __forceinline__ size_t tr_bytes_at(int k, int n, int K2) {
    return (size_t) (k / 16) * (size_t) (n / 16) * 16u * (size_t) K2;
}
__global__ void swiglu_kernel(const SwiArgs a) {
    const int r = blockIdx.x;
    const float* row = a.gu + (size_t) r * a.ldgu;
    __half* hr = a.h + (size_t) r * a.ldh;
    if (a.dsuh == 0 && a.drates == nullptr) {
        for (int c = threadIdx.x; c < a.n; c += blockDim.x) {
            float gv = row[c], uv = row[a.n + c];
            if (a.limit > 0.0f) {
                gv = fminf(gv, a.limit);
                uv = fminf(fmaxf(uv, -a.limit), a.limit);
            }
            hr[c] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
        }
        return;
    }
    int lo = 0, hi = a.n_exp;   // the expert whose rows hold r (bounds sorted)
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (a.bounds[mid] - a.row0 <= r) lo = mid;
        else hi = mid;
    }
    if (r < a.bounds[lo] - a.row0 || r >= a.bounds[lo + 1] - a.row0) return;   // (a row of no expert)
    const uint8_t* blob = a.dbase + (a.dwoff != nullptr ? (size_t) a.dwoff[lo] : (size_t) lo * a.dstride) +
                          (a.dorates != nullptr ? 2 * gguf_bytes_at(a.n, a.dn, a.dorates[lo]) : 0);
    const uint16_t* suh = (const uint16_t*) (blob + (a.drates != nullptr ? a.dtr + tr_bytes_at(a.n, a.dn, a.drates[lo])
                                                                          : a.dsuh));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int b = warp; b < a.n / 128; b += (int) blockDim.x / 32) {
        const int c = b * 128 + lane * 4;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float gv = row[c + i], uv = row[a.n + c + i];
            if (a.limit > 0.0f) {
                gv = fminf(gv, a.limit);
                uv = fminf(fmaxf(uv, -a.limit), a.limit);
            }
            v[i] = __half2float(__float2half_rn((gv / (1.0f + expf(-gv))) * uv));
            v[i] *= h2f(suh[c + i]);
        }
        had128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) hr[c + i] = __float2half_rn(v[i]);
    }
}

// gate's and up's input rows, once a row: A_m[r] = FP16(H(x[idx[r]] * suh_m)) (load_a's operations, so the same
// values).  Local row r's expert by bounds (swiglu_kernel's search); rows of no expert are left.  grid (rows), 128
struct PrepArgs {
    const float* x;
    int ldx;
    const int* idx;
    const int* bounds;
    int row0, n_exp, k;
    const uint8_t* wbase;
    size_t stride;
    const int64_t* woff;
    size_t suh[2];
    __half* out[2];           // rows of k halves
    // (given, device) expert e's K2 (gate = up, k x n each; a compact blob: gate at 0, up gguf_bytes() at it on): their
    // suh in place of the suh above
    const uint8_t* rates;
    int n;
};
// a dense matrix's A rows made once a row (gemm_rows_f32()): out[r] = fp16(had128(x[r] * suh)), block r one row
__global__ void dense_prep_kernel(const float* __restrict__ x, int ldx, const uint16_t* __restrict__ suh, int k,
                                  __half* __restrict__ out) {
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (int) blockDim.x / 32;
    const float* xr = x + (size_t) r * ldx;
    for (int b = warp; b < k / 128; b += nw) {
        const int c = b * 128 + lane * 4;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = xr[c + i] * h2f(suh[c + i]);
        had128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) out[(size_t) r * k + c + i] = __float2half_rn(v[i]);
    }
}
__global__ void prep_kernel(const PrepArgs a) {
    const int r = blockIdx.x;
    int lo = 0, hi = a.n_exp;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (a.bounds[mid] - a.row0 <= r) lo = mid;
        else hi = mid;
    }
    if (r < a.bounds[lo] - a.row0 || r >= a.bounds[lo + 1] - a.row0) return;
    const uint8_t* blob = a.wbase + (a.woff != nullptr ? (size_t) a.woff[lo] : (size_t) lo * a.stride);
    const float* xr = a.x + (size_t) a.idx[r] * a.ldx;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (int) blockDim.x / 32;
    for (int m = 0; m < 2; ++m) {
        const uint16_t* suh =
            (const uint16_t*) (blob + (a.rates != nullptr ? (m ? gguf_bytes_at(a.k, a.n, a.rates[lo]) : 0) +
                                                                tr_bytes_at(a.k, a.n, a.rates[lo])
                                                          : a.suh[m]));
        __half* o = a.out[m] + (size_t) r * a.k;
        for (int b = warp; b < a.k / 128; b += nw) {
            const int c = b * 128 + lane * 4;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = xr[c + i];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= h2f(suh[c + i]);
            had128(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[c + i] = __float2half_rn(v[i]);
        }
    }
}

}  // namespace tc
#endif

// ---------------------------------------------------------------- dispatch
// F(K2, cb) for the rates rate_ok takes and the three codebooks
template <template <int, int> class F, typename... A>
bool dispatch(int K2, int cb, A&&... args) {
#define EXL3_CASE(KK)                                                    \
    case KK:                                                             \
        if (cb == 2) F<KK, 2>::run(std::forward<A>(args)...);            \
        else if (cb == 1) F<KK, 1>::run(std::forward<A>(args)...);       \
        else F<KK, 0>::run(std::forward<A>(args)...);                    \
        return true;
    switch (K2) {
        EXL3_CASE(2) EXL3_CASE(3) EXL3_CASE(4) EXL3_CASE(5) EXL3_CASE(6) EXL3_CASE(7) EXL3_CASE(8) EXL3_CASE(9) EXL3_CASE(10) EXL3_CASE(11)
        EXL3_CASE(12) EXL3_CASE(13) EXL3_CASE(14) EXL3_CASE(15) EXL3_CASE(16)
        default: return false;
    }
#undef EXL3_CASE
}

template <int Q, int cb> struct RunMv {
    template <int NJ>
    static void as(const KBatch& b, int blocks, cudaStream_t s) {
        KBatchT<NJ> c{};
        for (int i = 0; i < NJ && i < b.n; ++i) c.blk_end[i] = b.blk_end[i], c.j[i] = b.j[i];
        c.n = b.n;
        c.skip = b.skip;
        exl3_launch(mv_kernel<Q, cb, NJ>, blocks, kThreads, 0, s, c);
    }
    static void run(const KBatch& b, int blocks, cudaStream_t s) {
        if (b.n <= 1) as<1>(b, blocks, s);
        else if (b.n <= 2) as<2>(b, blocks, s);
        else if (b.n <= 4) as<4>(b, blocks, s);
        else exl3_launch(mv_kernel<Q, cb, kMaxMvJobs>, blocks, kThreads, 0, s, b);
    }
};
template <int Q, int cb> struct RunWin {
    static void run(const KWin& a, int groups, cudaStream_t s) {
        exl3_launch(win_gu_kernel<Q, cb>, dim3((unsigned) (a.n_ff / kCols), (unsigned) groups, 2u), kThreads, 0, s, a);
    }
};
template <int Q, int cb> struct RunWinDown {
    static void run(const KWin& a, int groups, cudaStream_t s) {
        exl3_launch(win_down_kernel<Q, cb>, dim3((unsigned) (a.n_embd / kCols), (unsigned) groups), kThreads, 0, s, a);
    }
};
template <int Q, int cb> struct RunIds {
    static void run(const KIds& a, int count, int parts, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n / kCols), (unsigned) count, (unsigned) parts);
        if (a.k <= kRingK) exl3_launch(ids_kernel<Q, cb, true>, grid, kThreads, 0, s, a);
        else exl3_launch(ids_kernel<Q, cb, false>, grid, kThreads, 0, s, a);
    }
};
template <int Q, int cb> struct RunGU {
    static void run(const KMoe& a, cudaStream_t s) {
        exl3_launch(moe_gate_up_kernel<Q, cb>, dim3((unsigned) (a.n_ff / kCols), (unsigned) a.k, 2u), kThreads, 0, s, a);
    }
};
template <int Q, int cb> struct RunDown {
    static void run(const KMoe& a, cudaStream_t s) {
        exl3_launch(moe_down_kernel<Q, cb>, dim3((unsigned) (a.n_embd / kCols), (unsigned) a.k), kThreads, 0, s, a);
    }
};
template <int Q, int cb> struct RunRows {
    static void run(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
        exl3_launch(recon_rows_kernel<Q, cb>, dim3((unsigned) (m.n / kCols), (unsigned) (m.k / kCols)), kThreads, 0, s, 
            m.trellis, m.ld > 0 ? m.ld : m.n / 16, m.bands ? band_words(m.k, m.K2) : (size_t) 0, m.suh, m.svh, m.k, dst,
            bf16);
    }
};
#if !defined(STRATA_USE_HIP)
// the tensor-core kernels at BM rows a block (32 / 64): rows / BM blocks an expert and column block.  (BM 128's
// accumulators cost the occupancy: slower than 64 for experts)
template <class K>
void tc_launch(K kernel, size_t smem, dim3 grid, cudaStream_t s, const tc::GArgs& a) {
    if (smem > 48 * 1024) {
        static thread_local std::map<const void*, bool> set;   // (an attribute a kernel and device: once is enough)
        bool& done = set[(const void*) kernel];
        if (!done) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        done = true;
    }
    exl3_launch(kernel, grid, kThreads, smem, s, a);
}
template <int Q, int cb> struct RunGemm {
    static void run(const tc::GArgs& a, int bm, dim3 grid, cudaStream_t s) {
        if (bm == 128) tc_launch(tc::gemm_kernel<Q, cb, 128>, a.xpre ? tc::smem_bytes_pre(128) : tc::smem_bytes(128, 1), grid, s, a);
        else if (bm == 64) tc_launch(tc::gemm_kernel<Q, cb, 64>, a.xpre ? tc::smem_bytes_pre(64) : tc::smem_bytes(64, 1), grid, s, a);
        else tc_launch(tc::gemm_kernel<Q, cb, 32>, tc::smem_bytes(32, 1), grid, s, a);
    }
};
template <int Q, int cb> struct RunGateUp {
    static void run(const tc::GArgs& a, int bm, dim3 grid, cudaStream_t s) {
        if (bm == 64) tc_launch(tc::gate_up_kernel<Q, cb, 64>, tc::smem_bytes(64, 2), grid, s, a);
        else tc_launch(tc::gate_up_kernel<Q, cb, 32>, tc::smem_bytes(32, 2), grid, s, a);
    }
};
// BM for a set whose largest expert has `rows` rows: 32 up to 32 rows, else 64 (SetArgs::bm forces one)
int tc_bm(int forced, int rows) {
    if (forced == 32 || forced == 64 || forced == 128) return forced;
    return rows <= 32 ? 32 : 64;
}
// a dense matrix's rows (one weight for all of them): 128 a block past 64 (the trellis decoded once for twice the
// rows; an expert set's few rows are better served by 64)
int dense_bm(int rows) {
    return rows > 64 ? 128 : tc_bm(0, rows);
}
#endif
template <int Q, int cb> struct RunInnerRows {
    static void run(const Mat& m, uint16_t* dst, cudaStream_t s) {
        exl3_launch(inner_rows_kernel<Q, cb>, dim3((unsigned) (m.n / kCols), (unsigned) (m.k / kCols)), kThreads, 0, s, 
            m.trellis, m.ld > 0 ? m.ld : m.n / 16, m.bands ? band_words(m.k, m.K2) : (size_t) 0, m.k, dst);
    }
};
template <int Q, int cb> struct RunInner {
    static void run(const Mat& m, uint16_t* dst, cudaStream_t s) {
        exl3_launch(recon_inner_kernel<Q, cb>, dim3((unsigned) (m.n / kCols), (unsigned) (m.k / 16)), kThreads, 0, s, 
            m.trellis, m.ld > 0 ? m.ld : m.n / 16, m.n, dst);
    }
};

// ---------------------------------------------------------------- per-stream scratch
constexpr size_t kPartFloats = (size_t) 2 << 20;   // split partials: 8 MB
constexpr size_t kCounters = 16384;
constexpr size_t kCntGU = 8192;                    // the counters from here on: the experts' gate / up pairs
constexpr size_t kHFloats = (size_t) 8 * 8192;     // the experts' h
constexpr size_t kUFloats = (size_t) 128 * 4096;   // the experts' up values: a window's 16 tokens x 8, n_ff <= 4096
struct Scratch {
    float* part = nullptr;
    unsigned* cnt = nullptr;
    float* h = nullptr;
    float* u = nullptr;
};
std::mutex g_mu;
std::map<std::pair<int, cudaStream_t>, Scratch> g_scratch;

Scratch* scratch(cudaStream_t s) {
    int dev = 0;
    cudaGetDevice(&dev);
    // (the last stream this thread used: an engine thread per device launches without the lock)
    thread_local int t_dev = -1;
    thread_local cudaStream_t t_s = nullptr;
    thread_local Scratch* t_sc = nullptr;
    if (t_sc != nullptr && t_dev == dev && t_s == s) return t_sc;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_scratch.find({dev, s});
    if (it != g_scratch.end()) {
        t_dev = dev, t_s = s, t_sc = &it->second;
        return &it->second;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "exl3: scratch for a stream first seen inside a graph capture (call exl3::prepare)\n");
        return nullptr;
    }
    Scratch sc;
    if (cudaMalloc(&sc.part, kPartFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.cnt, kCounters * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&sc.h, kHFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.u, kUFloats * sizeof(float)) != cudaSuccess ||
        cudaMemsetAsync(sc.cnt, 0, kCounters * sizeof(unsigned), s) != cudaSuccess) {
        std::fprintf(stderr, "exl3: scratch did not allocate\n");
        return nullptr;
    }
    cudaStreamSynchronize(s);
    return &(g_scratch[{dev, s}] = sc);
}

int sm_count() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return std::max(1, sms);
}

// Whether the current device decodes with the legacy kernels (exl3_legacy.cu): NVIDIA before sm_80, where this file's
// tiles run on the CUDA cores and were slower; STRATA_EXL3_DECODE=legacy | new picks one on any GPU (A/B).  The
// token path and the verify windows take the same family on a device, so a window stays bit for bit its token path.
// Asked once per device.
bool use_legacy() {
#if defined(STRATA_USE_HIP)
    // HIP has no legacy kernels.
    return false;
#else
    static std::atomic<int> cache[64];   // 0 not asked, 1 the legacy kernels, 2 this file's
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const char* v = std::getenv("STRATA_EXL3_DECODE");
        c = v != nullptr && std::strcmp(v, "legacy") == 0 ? 1 : v != nullptr && std::strcmp(v, "new") == 0 ? 2
            : major < 8                                    ? 1
                                                           : 2;
        if (c == 1) std::fprintf(stderr, "exl3: CUDA%d decodes with the legacy kernels\n", dev);
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 1;
#endif
}

// the blocks of mv_kernel<K> an SM of the current device keeps at once (its registers and shared memory), asked once
// per device and K
template <int Q, int cb> struct OccMv {
    static void run(int& n) {
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mv_kernel<Q, cb, kMaxMvJobs>, kThreads, 0) != cudaSuccess) {
            cudaGetLastError();
            n = 2;
        }
    }
};
int mv_occ(int K2) {
    static std::atomic<int> cache[64][17];   // 0: not asked
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !rate_ok(K2)) return 2;
    int n = cache[dev][K2].load(std::memory_order_acquire);
    if (n == 0) {
        n = 2;
        dispatch<OccMv>(K2, 2, n);
        n = std::max(1, n);
        cache[dev][K2].store(n, std::memory_order_release);
    }
    return n;
}

// mv's input split for m: S blocks of kr inputs per output block, at most kMaxKR inputs a block (the same for every
// activation count, so a job of several sums each activation as a job of one).  About two blocks per SM; where an SM
// keeps three or more (`occ`) four a SM, down to 128 inputs a block - its decode sets the pace there, and the more,
// shorter blocks balance it over the SMs; with two a SM, a launch that would spill a short second wave (more blocks
// than the SMs keep, less than one and a half times) takes twice the splits.
// call_groups: the output blocks the call's jobs of this code count together against the target, not the job's own -
// where an SM keeps three or more, all of them; at two a SM only jobs of the same shape.  Never the
// activations: a window's token gets the token path's split
void mv_split(const Mat& m, int sms, int occ, int& S, int& kr, int call_groups = 0) {
    const bool many = occ >= 3;
    const int groups = std::max(m.n / kCols, call_groups);
    const int kr_min = many ? 128 : 256, target = (many ? 4 : 2) * sms, P = occ * sms;
    S = (m.k + kMaxKR - 1) / kMaxKR;
    while (groups * S < target && m.k / (S * 2) >= kr_min) S *= 2;
    if (!many && groups * S > P && 2 * groups * S < 3 * P && m.k / (S * 2) >= kr_min) S *= 2;
    kr = ((m.k + S - 1) / S + 127) / 128 * 128;
    S = (m.k + kr - 1) / kr;
}

}  // namespace

Mat view(const Mat& m, int c0, int nc) {
    Mat v = m;
    v.ld = m.ld > 0 ? m.ld : m.n / 16;
    v.trellis = m.bands ? m.trellis + (size_t) (c0 / 128) * band_words(m.k, m.K2) : m.trellis + (size_t) (c0 / 16) * 4 * m.K2;
    v.svh = m.svh + c0;
    v.n = nc;
    return v;
}

bool supported(const Mat& m) {
    return m.trellis != nullptr && m.suh != nullptr && m.svh != nullptr && m.k > 0 && m.n > 0 && m.k % 128 == 0 &&
           m.n % 128 == 0 && rate_ok(m.K2) && m.cb >= 0 && m.cb <= 2;
}

void set_skip(const int* flag) { g_skip = flag; }

int mv_splits(const Mat& m) {
    if (!supported(m)) return 0;
    int S = 1, kr = 0;
    mv_split(m, sm_count(), mv_occ(m.K2), S, kr);
    return S;
}

int mv_cols(const Mat& m) {
    if (!supported(m)) return 0;
#if !defined(STRATA_USE_HIP)
    if (use_legacy()) return 4;   // (the legacy kernels: runs of four)
#endif
    const int S = mv_splits(m);
    if (S <= 0) return 0;
    if (S == 1) return kTok;
    return (int) std::max<size_t>(1, std::min<size_t>(kTok, kPartFloats / ((size_t) S * m.n)));
}

int launch_errors() {
#if !defined(STRATA_USE_HIP)
    return g_launch_errors.load(std::memory_order_relaxed) + legacy::launch_errors();
#else
    return g_launch_errors.load(std::memory_order_relaxed);
#endif
}

bool prepare(cudaStream_t s) {
    EXL3_LEGACY(prepare(s));
    return scratch(s) != nullptr;
}

bool several_ok() {
    EXL3_LEGACY(several_ok());
    return true;
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    EXL3_LEGACY(mv(jobs, n, s));
    if (n <= 0 || n > kMaxMvJobs) return false;
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    const int sms = sm_count();
    // the launch units: a job's activations in runs of up to kTok (one pass over its weights each)
    struct Unit {
        int j, c0, nc;
    };
    Unit units[kMaxMvJobs * kMaxMvCols];
    int nu = 0;
    const int run = kTok;
    for (int j = 0; j < n; ++j) {
        const Mat& m = *jobs[j].m;
        if (!supported(m) || jobs[j].y == nullptr || (jobs[j].xf == nullptr && jobs[j].xq == nullptr) ||
            jobs[j].ncol < 1 || jobs[j].ncol > kMaxMvCols) {
            std::fprintf(stderr, "exl3 mv: job %d unsupported (k %d n %d K2 %d cb %d, %d activations)\n", j, m.k, m.n,
                         m.K2, m.cb, jobs[j].ncol);
            return false;
        }
        for (int c0 = 0; c0 < jobs[j].ncol; c0 += run) units[nu++] = {j, c0, std::min(run, jobs[j].ncol - c0)};
    }
    // each job's call_groups (mv_split): the output blocks of the call's jobs of its code - of its shape too where an SM
    // keeps fewer than three
    int cg[kMaxMvJobs] = {};
    for (int j = 0; j < n; ++j) {
        const Mat& a = *jobs[j].m;
        const bool many = mv_occ(a.K2) >= 3;
        for (int q = 0; q < n; ++q) {
            const Mat& b = *jobs[q].m;
            if (b.K2 == a.K2 && b.cb == a.cb && (many || (b.k == a.k && b.n == a.n))) cg[j] += b.n / kCols;
        }
    }
    bool done[sizeof(units) / sizeof(units[0])] = {};
    for (int i = 0; i < nu; ++i) {
        if (done[i]) continue;
        const Mat& m0 = *jobs[units[i].j].m;
        // a launch: the units of one (K, codebook), as many as KBatch and the split scratch take (the next launch on
        // the stream may use the scratch again: this one's last blocks are done with it by then)
        KBatch b{};
        int blocks = 0, nb = 0;
        size_t part_at = 0, cnt_at = 0;
        for (int u = i; u < nu && nb < kMaxMvJobs; ++u) {
            const MvJob& job = jobs[units[u].j];
            const Mat& m = *job.m;
            if (done[u] || m.K2 != m0.K2 || m.cb != m0.cb) continue;
            const int c0 = units[u].c0, nc = units[u].nc, groups = m.n / kCols;
            int S = 1, kr = 0;
            mv_split(m, sms, mv_occ(m.K2), S, kr, cg[units[u].j]);
            const size_t need = S > 1 ? (size_t) S * m.n * nc : 0;
            if (S > 1 && (part_at + need > kPartFloats || cnt_at + (size_t) groups > kCounters)) {
                if (nb > 0) continue;   // the next launch
                std::fprintf(stderr, "exl3 mv: scratch too small for k %d n %d (%d activations)\n", m.k, m.n, nc);
                return false;
            }
            done[u] = true;
            KJob& J = b.j[nb];
            J.tr = m.trellis;
            J.bw = m.bands ? band_words(m.k, m.K2) : 0;
            J.suh = m.suh;
            J.svh = m.svh;
            J.xf = job.xf != nullptr ? job.xf + c0 * job.xf_cs : nullptr;
            J.xq = job.xq != nullptr ? (const Q81*) ((const uint8_t*) job.xq + c0 * job.xq_cs) : nullptr;
            J.y = job.y + c0 * job.y_cs;
            J.bias = job.bias;
            J.alpha = job.alpha;
            J.k = m.k;
            J.n = m.n;
            J.ld = m.ld > 0 ? m.ld : m.n / 16;
            J.S = S;
            J.kr = kr;
            J.part = sc->part + part_at;
            J.cnt = sc->cnt + cnt_at;
            J.nc = nc;
            // ids_gemv for one activation; a block of one chunk only at the rates where it beats block_gemv's
            // register loads (its ring then hides nothing: <= 3.5 bits, block_gemv's staging costs more; >= 7 bits,
            // block_gemv runs short of registers)
            J.ring = m.bands && nc == 1 && kr <= kRingK && (kr > kCols || m.K2 <= 7 || m.K2 >= 14) &&
                     (job.xf != nullptr || job.xq != nullptr);
            J.xf_cs = job.xf_cs;
            J.xq_cs = job.xq_cs;
            J.y_cs = job.y_cs;
            part_at += need;
            if (S > 1) cnt_at += (size_t) groups;
            blocks += groups * S;
            b.blk_end[nb++] = blocks;
        }
        b.n = nb;
        b.skip = g_skip;
        if (!dispatch<RunMv>(m0.K2, m0.cb, b, blocks, s)) return false;
    }
    launch_check("mv");
    return true;
}

static bool moe_args(const MoeArgs& a, KMoe& m, cudaStream_t s) {
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    if (a.k < 1 || a.k > 8 || a.n_embd % kCols != 0 || a.n_ff % kCols != 0 || a.n_embd > kMaxMoeK ||
        a.n_ff > kMaxMoeK || (size_t) a.k * a.n_ff > kHFloats || (size_t) a.k * a.n_embd > kPartFloats ||
        (size_t) (a.n_embd / kCols) > kCntGU || kCntGU + (size_t) a.k * (a.n_ff / kCols) > kCounters) {
        std::fprintf(stderr, "exl3 moe: geometry not covered (k %d n_embd %d n_ff %d)\n", a.k, a.n_embd, a.n_ff);
        return false;
    }
    m = KMoe{};
    m.plan_ptr = a.plan_ptr;
    m.plan_w = a.plan_w;
    m.cpu_part = a.cpu_part;
    m.cpu_flag = a.cpu_flag;
    m.h = sc->h;
    m.u = sc->u;
    m.part = sc->part;
    m.cnt = sc->cnt;
    m.cnt_gu = sc->cnt + kCntGU;
    for (int r = 0; r < 3; ++r) {
        m.suh[r] = a.lay.suh[r];
        m.svh[r] = a.lay.svh[r];
        m.tr[r] = a.lay.trellis[r];
    }
    m.k = a.k;
    m.n_embd = a.n_embd;
    m.n_ff = a.n_ff;
    m.limit = a.limit;
    m.skip = g_skip;
    return true;
}

void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s) {
    EXL3_LEGACY(moe_gate_up(a, x, h, s));
    KMoe m;
    if (!moe_args(a, m, s)) return;
    if (a.lay.K2[0] != a.lay.K2[1]) {
        std::fprintf(stderr, "exl3 moe_gate_up: gate K2 %d != up K2 %d\n", a.lay.K2[0], a.lay.K2[1]);
        return;
    }
    m.x = x;
    if (h != nullptr) m.h = h;
    if (!dispatch<RunGU>(a.lay.K2[0], a.lay.cb, m, s)) std::fprintf(stderr, "exl3 moe_gate_up: K2 %d\n", a.lay.K2[0]);
    launch_check("moe_gate_up");
}

void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s) {
    EXL3_LEGACY(moe_down(a, h, sh_out, out, s));
    KMoe m;
    if (!moe_args(a, m, s)) return;
    if (h != nullptr) m.h = const_cast<float*>(h);
    m.sh_out = sh_out;
    m.out = out;
    if (!dispatch<RunDown>(a.lay.K2[2], a.lay.cb, m, s)) std::fprintf(stderr, "exl3 moe_down: K2 %d\n", a.lay.K2[2]);
    launch_check("moe_down");
}

bool mv_ids_ok() { return !use_legacy(); }

// ids_rates_kernel's launches for rates lo..hi (each only where a matrix may be at its rates); mul1 only
static bool ids_rates(const KIds& m, int count, int parts, int cb, int lo, int hi, cudaStream_t s) {
    if (cb != 2 || !rate_ok(lo) || !rate_ok(hi) || lo > hi) {
        std::fprintf(stderr, "exl3: matrices of their own rates take mul1 at rates the kernels take (cb %d K2 %d..%d)\n",
                     cb, lo, hi);
        return false;
    }
    const dim3 grid((unsigned) (m.n / kCols), (unsigned) count, (unsigned) parts);
    const auto two = [&](auto kr) {
        constexpr bool kR = decltype(kr)::value;
        constexpr int top = kNarrowTop<kR>;
        const auto smem = [](int K2) {   // (a launch's shared memory: its widest rate's)
            size_t b = 0;
#define EXL3_RATE(KK) \
    if (K2 >= KK) b = kIdsSmem<KK, kR>;
            EXL3_RATE(2) EXL3_RATE(3) EXL3_RATE(4) EXL3_RATE(5) EXL3_RATE(6) EXL3_RATE(7) EXL3_RATE(8) EXL3_RATE(9) EXL3_RATE(10) EXL3_RATE(11)
            EXL3_RATE(12) EXL3_RATE(13) EXL3_RATE(14) EXL3_RATE(15) EXL3_RATE(16)
#undef EXL3_RATE
            return b;
        };
        if (lo <= top) exl3_launch(ids_rates_kernel<false, kR>, grid, kThreads, smem(std::min(hi, top)), s, m);
        if (hi > top) exl3_launch(ids_rates_kernel<true, kR>, grid, kThreads, smem(hi), s, m);
    };
    if (m.k <= kRingK) two(std::true_type{});
    else two(std::false_type{});
    return true;
}   // (the legacy kernels have no such launch)

// ids_win_rates_kernel's launches for rates lo..hi, as ids_rates' (grid y: every entry may be a group or a zero entry)
static bool ids_win_rates(const KIds& m, int count, int parts, int cb, int lo, int hi, cudaStream_t s) {
    if (cb != 2 || !rate_ok(lo) || !rate_ok(hi) || lo > hi) return false;
    const dim3 grid((unsigned) (m.n / kCols), (unsigned) count, (unsigned) parts);
    constexpr int top = kNarrowTop<false>;
    const auto smem = [k = m.k](int K2) {
        size_t b = 0;
#define EXL3_RATE(KK) \
    if (K2 >= KK) b = std::max({b, sizeof(BlockSmem<KK>), KK <= kNarrowTop<true> && k <= kRingK ? idsn_bytes<KK>(k) : (size_t) 0});
        EXL3_RATE(2) EXL3_RATE(3) EXL3_RATE(4) EXL3_RATE(5) EXL3_RATE(6) EXL3_RATE(7) EXL3_RATE(8) EXL3_RATE(9) EXL3_RATE(10) EXL3_RATE(11)
        EXL3_RATE(12) EXL3_RATE(13) EXL3_RATE(14) EXL3_RATE(15) EXL3_RATE(16)
#undef EXL3_RATE
        return b;
    };
    exl3_launch(ids_win_rates_kernel<false>, grid, kThreads, smem(std::min(hi, top)), s, m);   // (also the zeros)
    if (hi > top) exl3_launch(ids_win_rates_kernel<true>, grid, kThreads, smem(hi), s, m);
    return true;
}

bool ids_group(const int32_t* ids, const void* const* table, const void* zero, int count, int* groups, cudaStream_t s) {
    static_assert(kIdsGroupInts >= kGrpRec + kGrpMax, "ids_group's buffer");
    if (use_legacy() || count < 1 || count > kGrpMax || ids == nullptr || table == nullptr || groups == nullptr) return false;
    exl3_launch(ids_group_kernel, 1, kGrpMax, 0, s, ids, table, zero, count, groups);
    launch_check("ids_group");
    return true;
}

bool mv_ids(const IdsArgs& a, int count, cudaStream_t s) {
    if (use_legacy()) return false;
    if (count < 1 || count > 65535 || a.x_every < 1 || a.parts < 1 || a.parts > 2 || !rate_ok(a.K2) || a.cb < 0 ||
        a.cb > 2 || a.k % kCols != 0 || a.n % kCols != 0 || a.k > kMaxMoeK || a.table == nullptr || a.ids == nullptr ||
        a.x == nullptr || a.y == nullptr) {
        std::fprintf(stderr, "exl3 mv_ids: not covered (count %d k %d n %d K2 %d parts %d)\n", count, a.k, a.n, a.K2,
                     a.parts);
        return false;
    }
    KIds m{};
    m.table = a.table;
    m.ids = a.ids;
    m.off = a.offset;
    m.part_bytes = a.part_bytes;
    m.tr_bytes = trellis_bytes(a.k, a.n, a.K2);
    m.x = a.x;
    m.x_stride = a.x_stride;
    m.x_every = a.x_every;
    m.y = a.y;
    m.y_stride = a.y_stride;
    m.y_part = a.y_part;
    m.k = a.k;
    m.n = a.n;
    m.skip = g_skip;
    if (a.rates != nullptr) {   // matrices of their own rates (K2 the widest, K2_lo the narrowest of them)
        m.rates = a.rates;
        m.orates = a.orates;
        if (a.groups != nullptr) {   // ids_group's grouping of this window
            if (count > kGrpMax) return false;
            m.grp = a.groups;
            m.count = count;
            const bool ok = ids_win_rates(m, count, a.parts, a.cb, a.K2_lo, a.K2, s);
            launch_check("mv_ids");
            return ok;
        }
        const bool ok = ids_rates(m, count, a.parts, a.cb, a.K2_lo, a.K2, s);
        launch_check("mv_ids");
        return ok;
    }
    const bool ok = dispatch<RunIds>(a.K2, a.cb, m, count, a.parts, s);
    launch_check("mv_ids");
    return ok;
}

bool mv_slots(const SlotsArgs& a, int count, cudaStream_t s) {
    if (use_legacy()) return false;
    if (count < 1 || count > kMaxSlots || a.parts < 1 || a.parts > 2 || !rate_ok(a.K2) || a.cb < 0 || a.cb > 2 ||
        a.k % kCols != 0 || a.n % kCols != 0 || a.k > kMaxMoeK) {
        std::fprintf(stderr, "exl3 mv_slots: not covered (count %d k %d n %d K2 %d parts %d)\n", count, a.k, a.n, a.K2,
                     a.parts);
        return false;
    }
    KIds m{};
    for (int j = 0; j < count; ++j) {
        if (a.w[j] == nullptr || a.x[j] == nullptr || a.y[j] == nullptr) return false;
        m.w[j] = a.w[j];
        m.xs[j] = a.x[j];
        m.ys[j] = a.y[j];
    }
    m.off = a.offset;
    m.part_bytes = a.part_bytes;
    m.tr_bytes = trellis_bytes(a.k, a.n, a.K2);
    m.y_part = a.y_part;
    m.x_every = 1;
    m.k = a.k;
    m.n = a.n;
    m.skip = g_skip;
    int lo = 99, hi = 0;
    for (int j = 0; j < count; ++j) {
        m.k2s[j] = (uint8_t) (a.K2s[j] ? a.K2s[j] : a.K2);
        lo = std::min(lo, (int) m.k2s[j]), hi = std::max(hi, (int) m.k2s[j]);
    }
    if (lo != hi) {   // matrices of their own rates
        const bool ok = ids_rates(m, count, a.parts, a.cb, lo, hi, s);
        launch_check("mv_slots");
        return ok;
    }
    m.tr_bytes = trellis_bytes(a.k, a.n, lo);
    if (a.K2s[0] != 0) m.part_bytes = gguf_bytes(a.k, a.n, lo);   // (compact blobs, all at one rate)
    const bool ok = dispatch<RunIds>(lo, a.cb, m, count, a.parts, s);
    launch_check("mv_slots");
    return ok;
}

bool win_experts(const WinArgs& a, cudaStream_t s) {
    EXL3_LEGACY(win_experts(a, s));
    if (a.T < 1 || a.k < 1 || a.k > 8 || a.n_embd % kCols != 0 || a.n_ff % kCols != 0 || a.n_embd > kMaxMoeK ||
        a.n_ff > kMaxMoeK || a.lay.K2[0] != a.lay.K2[1] || a.h == nullptr || a.part == nullptr || a.out == nullptr) {
        std::fprintf(stderr, "exl3 win_experts: not covered (T %d k %d n_embd %d n_ff %d, gate K2 %d up K2 %d)\n", a.T,
                     a.k, a.n_embd, a.n_ff, a.lay.K2[0], a.lay.K2[1]);
        return false;
    }
    Scratch* sc = scratch(s);
    if (sc == nullptr) return false;
    const int groups = a.T * a.k;   // at most (the blocks past the real count return at once)
    if ((size_t) a.T * 8 * a.n_ff > kUFloats || kCntGU + (size_t) groups * (a.n_ff / kCols) > kCounters) {
        std::fprintf(stderr, "exl3 win_experts: %d tokens are more than the scratch takes\n", a.T);
        return false;
    }
    KWin w{};
    w.grp_ptr = a.grp_ptr;
    w.grp_start = a.grp_start;
    w.grp_ent = a.grp_ent;
    w.n_groups = a.n_groups;
    w.plan_ptr = a.plan_ptr;
    w.plan_w = a.plan_w;
    w.cpu_part = a.cpu_part;
    w.cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : (size_t) a.n_embd;
    w.cpu_flag = a.cpu_flag;
    w.x = a.x;
    w.x_stride = a.x_stride;
    w.h = a.h;
    w.u = sc->u;
    w.cnt_gu = sc->cnt + kCntGU;
    w.part = a.part;
    w.sh_out = a.sh_out;
    w.out = a.out;
    w.out_stride = a.out_stride;
    for (int r = 0; r < 3; ++r) {
        w.suh[r] = a.lay.suh[r];
        w.svh[r] = a.lay.svh[r];
        w.tr[r] = a.lay.trellis[r];
    }
    w.k = a.k;
    w.n_embd = a.n_embd;
    w.n_ff = a.n_ff;
    w.limit = a.limit;
    if (!dispatch<RunWin>(a.lay.K2[0], a.lay.cb, w, groups, s) ||
        !dispatch<RunWinDown>(a.lay.K2[2], a.lay.cb, w, groups, s))
        return false;
    if (a.wait_ptr != nullptr) exl3_launch(win_wait_kernel, 1, 32, 0, s, a.wait_ptr, a.wait_val);
    exl3_launch(win_combine_kernel, dim3((unsigned) (a.n_embd / kCols), (unsigned) a.T), kCols, 0, s, w);
    launch_check("win_experts");
    return true;
}

bool mma_supported() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major >= 8;
#endif
}

// a's gate / up offsets at rate K2 for the experts at it (sa.rates; a uniform set: a as it is)
tc::GArgs rate_args(const tc::GArgs& a, const SetArgs& sa, int K2) {
    if (sa.rates == nullptr) return a;
    tc::GArgs b = a;
    b.rates = sa.rates;
    b.tr[0] = 0;
    b.tr[1] = gguf_bytes(sa.n_embd, sa.n_ff, K2);   // (a compact blob: up after the gate at its rate)
    for (int r = 0; r < 2; ++r) {
        b.suh[r] = b.tr[r] + trellis_bytes(sa.n_embd, sa.n_ff, K2);
        b.svh[r] = b.suh[r] + 2 * (size_t) sa.n_embd;
        b.gs[r] = band_words(sa.n_embd, K2);
    }
    return b;
}

dim3 grid_of(const SetArgs& sa, int bm) {
    return dim3((unsigned) ((sa.max_rows + bm - 1) / bm), (unsigned) (sa.n_ff / kCols), (unsigned) sa.n_exp);
}

// the rates (bits K2 of mask) a set of experts of their own rates (SetArgs::rates) launches, lowest first, each with
// the layout's offsets at that rate (part r of the blob at lay.trellis[r], k x n); a uniform set: its own rate alone
template <class F>
static void each_rate(unsigned mask, const ExpertLayout& lay, int r, int k, int n, F&& f) {
    if (mask == 0) {
        f(lay.K2[r], lay.suh[r], lay.svh[r]);
        return;
    }
    for (int K2 = 1; K2 < 32; ++K2)
        if (mask >> K2 & 1u) {
            const size_t suh = lay.trellis[r] + trellis_bytes(k, n, K2);
            f(K2, suh, suh + 2 * (size_t) k);
        }
}

static bool rates_ok(const SetArgs& sa, unsigned mask) {
    if (mask == 0) return true;
    for (int K2 = 0; K2 < 32; ++K2)
        if ((mask >> K2 & 1u) && !rate_ok(K2)) return false;
    return sa.lay.cb == 2;
}

void set_gate_up(const SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s) {
#if !defined(STRATA_USE_HIP)
    if ((sa.rates != nullptr) != (sa.gu_mask != 0) || (sa.drates != nullptr) != (sa.d_mask != 0) ||
        !rates_ok(sa, sa.gu_mask) || !rates_ok(sa, sa.d_mask)) {
        std::fprintf(stderr, "exl3 set_gate_up: experts of their own rates take mul1, rates and their masks\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (sa.lay.K2[0] != sa.lay.K2[1]) {
        std::fprintf(stderr, "exl3 set_gate_up: gate K2 %d != up K2 %d\n", sa.lay.K2[0], sa.lay.K2[1]);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    tc::GArgs a{};
    a.wbase = sa.wbase;
    a.stride = sa.stride;
    a.woff = sa.woff;
    for (int r = 0; r < 2; ++r) {
        a.tr[r] = sa.lay.trellis[r];
        a.suh[r] = sa.lay.suh[r];
        a.svh[r] = sa.lay.svh[r];
        a.ld[r] = 8;   // (band-major: exl3_format.hpp)
        a.gs[r] = band_words(sa.n_embd, sa.lay.K2[r]);
    }
    a.bounds = sa.bounds;
    a.row0 = sa.row0;
    a.k = sa.n_embd;
    a.n = sa.n_ff;
    a.mats = 1;
    a.xf = x;
    a.idx = row_idx;
    a.ldx = ldx;
    a.h = (__half*) h16;
    a.ldh = ldh;
    a.limit = sa.limit;
    const int bm = tc_bm(sa.bm, sa.max_rows);
    // gate and up in blocks of their own (twice the blocks, half the chain each: most useful where a set leaves the
    // card short of blocks), their F32 rows into gu32, then the swiglu (the same bits)
    const bool split = sa.gu32 != nullptr && sa.rows > 0 && sa.split != 0;
    if (split) {
        a.mats = 2;
        if (sa.xa != nullptr && sa.xa2 != nullptr) {   // the input rows once a row, then plain FP16 rows
            tc::PrepArgs p{};
            p.x = x;
            p.ldx = ldx;
            p.idx = row_idx;
            p.bounds = sa.bounds;
            p.row0 = sa.row0;
            p.n_exp = sa.n_exp;
            p.k = sa.n_embd;
            p.wbase = sa.wbase;
            p.stride = sa.stride;
            p.woff = sa.woff;
            p.suh[0] = sa.lay.suh[0];
            p.suh[1] = sa.lay.suh[1];
            p.rates = sa.rates;
            p.n = sa.n_ff;
            p.out[0] = (__half*) sa.xa;
            p.out[1] = (__half*) sa.xa2;
            exl3_launch(tc::prep_kernel, dim3((unsigned) sa.rows), 128, 0, s, p);
            a.xf = nullptr;
            a.xh = (const __half*) sa.xa;
            a.xh2 = (const __half*) sa.xa2;
            a.ldx = sa.n_embd;
            a.xpre = true;
        }
        a.y = sa.gu32;
        a.ldy = 2 * sa.n_ff;
        a.beta = 0.0f;
        const dim3 g2((unsigned) ((sa.max_rows + bm - 1) / bm), (unsigned) (sa.n_ff / kCols), (unsigned) (2 * sa.n_exp));
        each_rate(sa.gu_mask, sa.lay, 0, sa.n_embd, sa.n_ff, [&](int K2, size_t, size_t) {
            tc::GArgs b = rate_args(a, sa, K2);
            if (!dispatch<RunGemm>(K2, sa.lay.cb, b, bm, g2, s)) std::fprintf(stderr, "exl3 set_gate_up: K\n");
        });
        tc::SwiArgs w{};
        w.gu = sa.gu32;
        w.ldgu = 2 * sa.n_ff;
        w.n = sa.n_ff;
        w.limit = sa.limit;
        w.h = (__half*) h16;
        w.ldh = ldh;
        w.bounds = sa.bounds;
        w.row0 = sa.row0;
        w.n_exp = sa.n_exp;
        if (sa.dbase != nullptr) {   // h16 gets down's A rows
            w.dbase = sa.dbase;
            w.dstride = sa.dstride;
            w.dwoff = sa.woff;
            w.dsuh = sa.lay.suh[2];
            w.drates = sa.drates;
            w.dtr = sa.lay.trellis[2];
            w.dn = sa.n_embd;
            if (sa.down_in_blob) w.dorates = sa.rates;
        }
        exl3_launch(tc::swiglu_kernel, dim3((unsigned) sa.rows), 128, 0, s, w);
    } else {
        each_rate(sa.gu_mask, sa.lay, 0, sa.n_embd, sa.n_ff, [&](int K2, size_t, size_t) {
            const tc::GArgs b = rate_args(a, sa, K2);
            if (!dispatch<RunGateUp>(K2, sa.lay.cb, b, std::min(bm, 64), grid_of(sa, std::min(bm, 64)), s))   // (no BM 128 instance)
                std::fprintf(stderr, "exl3 set_gate_up: K\n");
        });
    }
    launch_check("set_gate_up");
#else
    (void) sa; (void) x; (void) ldx; (void) row_idx; (void) h16; (void) ldh; (void) s;
#endif
}

void set_down(const SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
#if !defined(STRATA_USE_HIP)
    if (sa.n_exp <= 0 || sa.max_rows <= 0) return;
    tc::GArgs a{};
    a.wbase = sa.wbase;
    a.stride = sa.stride;
    a.woff = sa.woff;
    a.tr[0] = sa.lay.trellis[2];
    a.suh[0] = sa.lay.suh[2];
    a.svh[0] = sa.lay.svh[2];
    a.ld[0] = 8;
    a.gs[0] = band_words(sa.n_ff, sa.lay.K2[2]);
    a.bounds = sa.bounds;
    a.row0 = sa.row0;
    a.k = sa.n_ff;
    a.n = sa.n_embd;
    a.xh = (const __half*) h16;
    a.xpre = sa.down_pre;
    a.ldx = ldh;
    a.y = y;
    a.y16 = sa.down_bf16;
    a.oidx = sa.out_idx;
    a.ldy = ldy;
    const int bm = tc_bm(sa.bm, sa.max_rows);
    const dim3 grid((unsigned) ((sa.max_rows + bm - 1) / bm), (unsigned) (sa.n_embd / kCols), (unsigned) sa.n_exp);
    each_rate(sa.d_mask, sa.lay, 2, sa.n_ff, sa.n_embd, [&](int K2, size_t suh, size_t svh) {
        tc::GArgs b = a;
        if (sa.drates != nullptr) {
            b.rates = sa.drates;
            if (sa.down_in_blob) b.orates = sa.rates;
            b.suh[0] = suh;
            b.svh[0] = svh;
            b.gs[0] = band_words(sa.n_ff, K2);
        }
        if (!dispatch<RunGemm>(K2, sa.lay.cb, b, bm, grid, s)) std::fprintf(stderr, "exl3 set_down: K\n");
    });
    launch_check("set_down");
#else
    (void) sa; (void) h16; (void) ldh; (void) y; (void) ldy; (void) s;
#endif
}

void gemm_rows(const Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
#if !defined(STRATA_USE_HIP)
    if (rows <= 0) return;
    tc::GArgs a{};
    a.wbase = nullptr;
    a.tr[0] = (size_t) m.trellis;
    a.suh[0] = (size_t) m.suh;
    a.svh[0] = (size_t) m.svh;
    a.ld[0] = m.bands ? 8 : m.ld > 0 ? m.ld : m.n / 16;   // (exllamav3's row-major tiles, or the GGUF form's bands)
    a.gs[0] = m.bands ? band_words(m.k, m.K2) : (size_t) 8 * 4 * m.K2;
    a.m = rows;
    a.k = m.k;
    a.n = m.n;
    a.xh = (const __half*) x16;
    a.ldx = ldx;
    a.y = y;
    a.ldy = ldy;
    a.beta = beta;
    const int bm = dense_bm(rows);
    const dim3 grid((unsigned) ((rows + bm - 1) / bm), (unsigned) (m.n / kCols), 1);
    if (!supported(m) || !dispatch<RunGemm>(m.K2, m.cb, a, bm, grid, s)) {
        std::fprintf(stderr, "exl3 gemm_rows: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("gemm_rows");
#else
    (void) m; (void) x16; (void) ldx; (void) rows; (void) y; (void) ldy; (void) beta; (void) s;
#endif
}

void gemm_rows_f32(const Mat& m, const float* x, int ldx, int rows, float* y, int ldy, uint16_t* pre, cudaStream_t s) {
#if !defined(STRATA_USE_HIP)
    if (rows <= 0) return;
    if (!supported(m)) {
        std::fprintf(stderr, "exl3 gemm_rows_f32: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    tc::GArgs a{};
    a.wbase = nullptr;
    a.tr[0] = (size_t) m.trellis;
    a.suh[0] = (size_t) m.suh;
    a.svh[0] = (size_t) m.svh;
    a.ld[0] = m.bands ? 8 : m.ld > 0 ? m.ld : m.n / 16;
    a.gs[0] = m.bands ? band_words(m.k, m.K2) : (size_t) 8 * 4 * m.K2;
    a.m = rows;
    a.k = m.k;
    a.n = m.n;
    if (pre != nullptr) {   // A's rows once each, then the products read them as they are
        exl3_launch(tc::dense_prep_kernel, dim3((unsigned) rows), 128, 0, s, x, ldx, m.suh, m.k, (__half*) pre);
        a.xh = (const __half*) pre;
        a.ldx = m.k;
        a.xpre = true;
    } else {
        a.xf = x;
        a.idx = nullptr;
        a.ldx = ldx;
    }
    a.y = y;
    a.ldy = ldy;
    a.beta = 0.f;
    const int bm = dense_bm(rows);
    const dim3 grid((unsigned) ((rows + bm - 1) / bm), (unsigned) (m.n / kCols), 1);
    if (!dispatch<RunGemm>(m.K2, m.cb, a, bm, grid, s)) {
        std::fprintf(stderr, "exl3 gemm_rows_f32: unsupported rate\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("gemm_rows_f32");
#else
    (void) m; (void) x; (void) ldx; (void) rows; (void) y; (void) ldy; (void) pre; (void) s;
#endif
}

void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (!supported(m) || !dispatch<RunRows>(m.K2, m.cb, m, dst, bf16, s)) {
        std::fprintf(stderr, "exl3 reconstruct_rows: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("reconstruct_rows");
}

void reconstruct_inner_rows(const Mat& m, uint16_t* dst, cudaStream_t s) {
    if (!supported(m) || !dispatch<RunInnerRows>(m.K2, m.cb, m, dst, s)) {
        std::fprintf(stderr, "exl3 reconstruct_inner_rows: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("reconstruct_inner_rows");
}

void rows_rot_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, const uint16_t* suh, uint16_t* out,
                  cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    exl3_launch(rows_rot_f16_kernel, (unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s, x, ldx, idx, nrows, ncols, suh,
                                                                                         out);
    launch_check("rows_rot_f16");
}

void rows_rot_out(float* y, int ldy, int nrows, int ncols, const uint16_t* svh, cudaStream_t s) {
    if (nrows <= 0) return;
    const long long warps = (long long) nrows * (ncols / kCols);
    exl3_launch(rows_rot_out_kernel, (unsigned) ((warps + kWarps - 1) / kWarps), kThreads, 0, s, y, ldy, nrows, ncols, svh);
    launch_check("rows_rot_out");
}

void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s) {
    if (nrows <= 0) return;
    exl3_launch(rows_f16_kernel, dim3((unsigned) std::min(8, (ncols + 255) / 256), (unsigned) nrows), 256, 0, s, x, ldx, idx,
                                                                                                         ncols, out);
    launch_check("rows_f16");
}

void reconstruct_inner(const Mat& m, uint16_t* dst, cudaStream_t s) {
    if (m.bands) {   // (exllamav3's row-major tiles only)
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!supported(m) || !dispatch<RunInner>(m.K2, m.cb, m, dst, s)) {
        std::fprintf(stderr, "exl3 reconstruct_inner: unsupported matrix\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    launch_check("reconstruct_inner");
}

}  // namespace strata::kernels::exl3
