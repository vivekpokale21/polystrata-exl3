# exllamav3: the EXL3 format

https://github.com/turboderp-org/exllamav3 (MIT, `LICENSE` beside this file, from its repository's `LICENSE`).

The EXL3 kernels in `engine/src/poly/exl3/` follow exllamav3's format and arithmetic: the trellis layout, the codebooks
(3inst, mcg, mul1), the trellis window decoding (`exllamav3_ext/quant/codebook.cuh`, `exl3_dq.cuh`), the Hadamard
rotations (`hadamard_inner.cuh`), decoding tiles into tensor-core fragments (its GEMV and GEMM), and the CPU expert
kernel's permute and funnel-shift decode (`exllamav3_ext/cpu/moe_mul1.cpp`).  Many of these kernels came through
Project Maya (`../project-maya/NOTICE.md`).  `tools/exl3_experts_gguf.py` reads exllamav3's checkpoint layout.

Copyright (c) 2025 Turboderp.  MIT License; the notice stays with every copy.
