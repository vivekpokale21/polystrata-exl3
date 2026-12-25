// exl3_launch: the EXL3 kernels' launches (<<<>>> on CUDA and HIP).  STRATA_EXL3_LAUNCH_CHECK=1 reports the launch
// that failed at its own call site rather than at a later call.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

template <class... KA, class... CA>
inline void exl3_launch_at(const char* file, int line, void (*kernel)(KA...), dim3 grid, dim3 block, size_t shared,
                           cudaStream_t stream, CA&&... args) {
    kernel<<<grid, block, shared, stream>>>(static_cast<KA>(args)...);
    static const bool check = std::getenv("STRATA_EXL3_LAUNCH_CHECK") != nullptr;
    if (check) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            std::fprintf(stderr, "exl3 launch failed at %s:%d: %s (grid %u,%u,%u block %u,%u,%u shared %zu)\n", file,
                         line, cudaGetErrorString(e), grid.x, grid.y, grid.z, block.x, block.y, block.z, shared);
    }
}
#define exl3_launch(...) exl3_launch_at(__FILE__, __LINE__, __VA_ARGS__)
