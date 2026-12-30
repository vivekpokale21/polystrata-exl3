// exl3/exl3_ngram.hpp - an EXL3 n-gram table's rows (exllamav3's exl3_ngram_trellis, its ngram_codec.py), without
// CUDA: the GGUF type the converter (tools/exl3_experts_gguf.py) writes such a table as, and a row as floats.
//
// A row of `dim` values at K bits is (1 + dim K / 16) little-endian 16-bit words: word 0 an FP16 scale, then a
// tail-biting ring of dim K bits, symbol i its bits [i K, i K + K).  Value i's 16-bit trellis state stacks symbols
// i, i - 1, ... (mod dim) from bit 0 up; the value is the mul1 codebook's at that state, in FP16, times the scale:
//     row[i] = fp16(mul1(state_i)) * scale              (the table's per-head bias is added by the engine)
// mul1(s) = (1024 + bytesum(s * 0x83DCD12D)) * k_inv + k_bias in FP32, k_inv = fp16 0x1eee, k_bias = fp16 0xc931.
// Each step is rounded as exllamav3's torch code rounds it (FP32 multiply, FP32 add, FP16, FP32 multiply).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "strata/quant/fp16.hpp"

namespace strata::kernels::exl3 {

/// The GGUF type of an n-gram table of K bits a value: kNgramBase + K (225..232), a block a row of kNgramDim values.
constexpr int kNgramBase = 224;
constexpr int kNgramDim = 128;
constexpr bool ngram_type(int type) { return type > kNgramBase && type <= kNgramBase + 8; }
constexpr int ngram_K(int type) { return ngram_type(type) ? type - kNgramBase : 0; }
constexpr size_t ngram_row_bytes(int K) { return 2u + (size_t) kNgramDim * (size_t) K / 8u; }

/// The mul1 codebook's 65536 values, as exllamav3's mul1_codebook() makes them (FP16), held as floats.
inline const std::vector<float>& ngram_codebook() {
    static const std::vector<float> cb = [] {
        std::vector<float> v(65536);
        const float k_inv = strata::quant::fp16_to_fp32(0x1eee), k_bias = strata::quant::fp16_to_fp32(0xc931);
        for (uint32_t s = 0; s < 65536; ++s) {
            const uint32_t p = s * 0x83DCD12Du;
            const float h = (float) (1024u + (p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + (p >> 24));
            const float m = (float) ((double) h * (double) k_inv);   // FP32 multiply
            const float a = (float) ((double) m + (double) k_bias);  // FP32 add
            v[s] = strata::quant::fp16_to_fp32(strata::quant::fp32_to_fp16(a));
        }
        return v;
    }();
    return cb;
}

/// One row (ngram_row_bytes(K) bytes at src) as kNgramDim floats, without the head's bias.  (The product of two FP16
/// values is exact in FP32: the scale's multiply rounds as exllamav3's FP32 one.)
inline void ngram_row_to_floats(int K, const void* src, float* dst) {
    const uint16_t* w = (const uint16_t*) src;
    const float scale = strata::quant::fp16_to_fp32(w[0]);
    const float* cb = ngram_codebook().data();
    if (K == 8) {   // a symbol a byte: state i = byte i | byte i - 1 << 8
        const uint8_t* s = (const uint8_t*) (w + 1);
        uint32_t prev = s[kNgramDim - 1];
        for (int i = 0; i < kNgramDim; ++i) {
            const uint32_t cur = s[i];
            dst[i] = cb[cur | (prev << 8)] * scale;
            prev = cur;
        }
        return;
    }
    const int words = kNgramDim * K / 16;   // the ring's
    const uint16_t* ring = w + 1;
    const uint32_t mask = (1u << K) - 1u;
    const int stack = (15 + K) / K;
    uint32_t sym[kNgramDim + 16];   // the ring's last stack - 1 symbols, then the ring's
    uint32_t* at = sym + (stack - 1);
    for (int i = 0; i < kNgramDim; ++i) {
        const int bit = i * K, wd = bit >> 4;
        const uint32_t window = (uint32_t) ring[wd] | ((uint32_t) ring[wd + 1 < words ? wd + 1 : 0] << 16);
        at[i] = (window >> (bit & 15)) & mask;
    }
    for (int j = 1; j < stack; ++j) at[-j] = at[kNgramDim - j];
    for (int i = 0; i < kNgramDim; ++i) {
        uint32_t state = 0;
        for (int j = 0; j < stack; ++j) state |= at[i - j] << (j * K);
        dst[i] = cb[state & 0xFFFFu] * scale;
    }
}

}  // namespace strata::kernels::exl3
