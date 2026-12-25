// exl3/exl3_experts.hpp - which routed-expert types the card's launches take: the GGUF types native_mmvq has
// kernels for, and EXL3 experts (types 200 + K2, tools/exl3_experts_gguf.py; exl3/exl3*.hpp) where this build
// has the EXL3 library and the device runs its kernels.
#pragma once

#include <cstdint>

#include "exl3_format.hpp"
#include "strata/kernels/native_mmvq.hpp"

#if defined(STRATA_POLY_HAVE_EXL3) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "exl3.hpp"
#define STRATA_POLY_EXL3_GPU 1
#endif

namespace strata::poly {

/// An EXL3 expert type (the layer's gate, up and down are all EXL3 or none: cpu_expert_types_ok()).
inline bool exl3_experts(uint32_t type) { return strata::kernels::exl3::gguf_type((int) type); }

/// The card runs experts of this type picked on the card (native_mmvq_ids(); EXL3: mv_ids()).
inline bool expert_ids_ok(uint32_t type) {
    if (exl3_experts(type)) {
#if defined(STRATA_POLY_EXL3_GPU)
        return strata::kernels::exl3::mv_ids_ok();
#else
        return false;
#endif
    }
    return strata::kernels::native_mmvq_ids_supported((int) type);
}

/// The card runs experts of this type from its VRAM slots (native_mmvq() / native_mmvq_slots(); EXL3: mv_slots()).
inline bool expert_slots_ok(uint32_t type) {
    if (exl3_experts(type)) return expert_ids_ok(type);
    return strata::kernels::native_mmvq_supported((int) type);
}

}  // namespace strata::poly
