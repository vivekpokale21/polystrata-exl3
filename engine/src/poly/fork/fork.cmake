# The fork's parts of strata-poly, kept out of cmake/strata_poly.cmake: EXL3 matrices (exl3/exl3.cmake) and the
# engine's own translation units and tests (fork/).  strata_poly.cmake includes this file and calls
# strata_poly_exl3_kernels() once the GPU variables are set, and strata_poly_fork_attach() after its targets exist.
include(${CMAKE_CURRENT_LIST_DIR}/../exl3/exl3.cmake)

macro(strata_poly_fork_attach)
  strata_poly_exl3_attach()
  if(TARGET poly_qwen4_test AND STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
    # its planes norm and BF16 residual tests quantize through prefill_q8
    target_sources(poly_qwen4_test PRIVATE src/poly/prefill_q8_gemm.cu)
  endif()
endmacro()

