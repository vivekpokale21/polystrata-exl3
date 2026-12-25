# The fork's parts of strata-poly, kept out of cmake/strata_poly.cmake: EXL3 matrices (exl3/exl3.cmake) and the
# engine's own translation units and tests (fork/).  strata_poly.cmake includes this file and calls
# strata_poly_exl3_kernels() once the GPU variables are set, and strata_poly_fork_attach() after its targets exist.
include(${CMAKE_CURRENT_LIST_DIR}/../exl3/exl3.cmake)

macro(strata_poly_fork_attach)
  strata_poly_exl3_attach()
  get_directory_property(_strata_fork_targets BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _strata_fork_targets)
    get_target_property(_srcs ${_t} SOURCES)
    set(_at -1)
    if(_srcs)
      list(FIND _srcs "src/poly/engine.cpp" _at)
    endif()
    if(_at GREATER -1)
      target_sources(${_t} PRIVATE ${STRATA_POLY_FORK_ENGINE_SOURCES})
    endif()
  endforeach()
  if(TARGET poly_qwen4_test AND STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
    # its planes norm and BF16 residual tests quantize through prefill_q8
    target_sources(poly_qwen4_test PRIVATE src/poly/prefill_q8_gemm.cu)
  endif()
  if(STRATA_BUILD_TESTS AND STRATA_BUILD_POLY)
    # Qwen4's PLE fast keep-alive: a page every period while poked, none past the window or stop()
    add_executable(poly_ple_keepalive_test src/poly/fork/ple_keepalive_test.cpp)
    target_include_directories(poly_ple_keepalive_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(poly_ple_keepalive_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME poly_ple_keepalive_test COMMAND poly_ple_keepalive_test)
    set_tests_properties(poly_ple_keepalive_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endmacro()

# what every target built from engine.cpp gets beside it
set(STRATA_POLY_FORK_ENGINE_SOURCES src/poly/fork/ckpt_ring.cpp src/poly/fork/engine_fork.cpp
                                     src/poly/exl3/engine_exl3.cpp)
