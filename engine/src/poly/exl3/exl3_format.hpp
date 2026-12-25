// exl3/exl3_format.hpp - the EXL3 (exllamav3) format's sizes and its GGUF form, without CUDA: what
// the loader, the CPU experts and the GPU kernels (exl3.hpp) agree on.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::exl3 {

/// Whether the kernels take a rate of K2 half bits: 1 to 8 bits in half-bit steps.
constexpr bool rate_ok(int K2) { return K2 >= 2 && K2 <= 16; }   // 1 .. 8 bits in half bits
/// Trellis bytes of a k x n matrix at K2 half bits (a tile: 16 K2 bytes).
inline size_t trellis_bytes(int64_t k, int64_t n, int K2) { return (size_t) (k / 16) * (size_t) (n / 16) * 16u * K2; }

/// EXL3 matrices in a GGUF (tools/exl3_experts_gguf.py): type kGgufBase + K2, the GGUF's dims [k, n(, experts)],
/// blocks of 256 values, gguf_block_bytes(K2) a block; one matrix is its trellis, then suh, then svh, then zeros to
/// its whole blocks (suh and svh fit the 2 bytes a block whenever 2 (k + n) <= k n / 128).  Only mul1 quants (cb 2).
/// The trellis is band-major (kGgufLayout): the n / 128 bands of 128 outputs one after the other, each a k x 128
/// matrix in the exllamav3 tile order (k / 16 rows of 8 tiles), so a band - what the CPU and GPU kernels take at a
/// time, its output rotation's block - is one contiguous read (exllamav3's own order, rows of n / 16 tiles, leaves a
/// band in pieces of 8 tiles a row apart, slower to read from RAM).
constexpr const char* kGgufLayout = "band128";   // the GGUF key strata.exl3.layout's value
/// A band's trellis words (k / 16 rows of 8 tiles of 4 K2 words).
inline size_t band_words(int64_t k, int K2) { return (size_t) (k / 16) * 8u * 4u * (size_t) K2; }
/// exllamav3's row-major tile order -> the band-major one (n % 128 == 0).
inline void to_bands(const uint32_t* rows, int64_t k, int64_t n, int K2, uint32_t* bands) {
    const size_t W = 4u * (size_t) K2, ld = (size_t) (n / 16);
    for (int64_t b = 0; b < n / 128; ++b)
        for (int64_t ks = 0; ks < k / 16; ++ks)
            for (size_t i = 0; i < 8 * W; ++i)
                bands[(size_t) b * band_words(k, K2) + (size_t) ks * 8 * W + i] = rows[((size_t) ks * ld + 8 * b) * W + i];
}
constexpr int kGgufBase = 200;
constexpr bool gguf_type(int type) { return type > kGgufBase && rate_ok(type - kGgufBase); }
constexpr int gguf_K2(int type) { return gguf_type(type) ? type - kGgufBase : 0; }
constexpr size_t gguf_block_bytes(int K2) { return 16u * (size_t) K2 + 2u; }
inline size_t gguf_bytes(int64_t k, int64_t n, int K2) { return (size_t) (k * n / 256) * gguf_block_bytes(K2); }

}  // namespace strata::kernels::exl3
