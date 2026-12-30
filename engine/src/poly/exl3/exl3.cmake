# EXL3 (exllamav3 trellis) matrices for strata-poly: the kernel library, its tests, and the CPU-expert hook.
# Included by cmake/strata_poly.cmake; kernels from Project Maya (MIT, third_party/project-maya), the format from
# exllamav3 (MIT, third_party/exllamav3).

# strata_exl3 (GPU and CPU kernels) and its tests.  Call inside strata_poly() once the GPU include and runtime
# variables are set.
macro(strata_poly_exl3_kernels)
  if(STRATA_BUILD_POLY AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    add_library(strata_exl3 STATIC src/poly/exl3/exl3.cu src/poly/exl3/exl3_cpu.cpp)
    if(NOT STRATA_ENABLE_HIP)   # the pre-sm_80 NVIDIA decode kernels exl3.cu dispatches to
      target_sources(strata_exl3 PRIVATE src/poly/exl3/exl3_legacy.cu)
    endif()
    target_include_directories(strata_exl3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                           PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(strata_exl3 PUBLIC ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS)
      # decode vs an fp64 reference of the format, CPU tiers bit for bit, GPU mv / experts / verify windows bit for bit
      # their single-token launches, GPU vs CPU (synthetic, no model; the GPU part skips without a device)
      add_executable(exl3_test src/poly/exl3/exl3_test.cu)
      target_include_directories(exl3_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(exl3_test PRIVATE strata_exl3 CUDA::cublas)
      add_test(NAME exl3_test COMMAND exl3_test)
      set_tests_properties(exl3_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      if(NOT STRATA_ENABLE_HIP)   # the same checks on the pre-sm_80 kernels, forced on any NVIDIA GPU
        add_test(NAME exl3_test_legacy COMMAND exl3_test)
        set_tests_properties(exl3_test_legacy PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
                                                         ENVIRONMENT "STRATA_EXL3_DECODE=legacy")
      endif()
    endif()
  endif()
endmacro()

# EXL3 experts on the CPU (exl3/cpu_experts_exl3.cpp) in every target that computes routed experts on the CPU, and
# their test.  Call at the end of strata_poly(), after every target is defined.
macro(strata_poly_exl3_attach)
  if(TARGET strata_exl3)
    get_directory_property(_strata_poly_targets BUILDSYSTEM_TARGETS)
    foreach(_t IN LISTS _strata_poly_targets)
      get_target_property(_srcs ${_t} SOURCES)
      set(_at -1)
      if(_srcs)
        list(FIND _srcs "src/poly/cpu_experts.cpp" _at)
      endif()
      if(_at GREATER -1)
        target_sources(${_t} PRIVATE src/poly/exl3/cpu_experts_exl3.cpp)
        target_link_libraries(${_t} PRIVATE strata_exl3)
        target_compile_definitions(${_t} PRIVATE STRATA_POLY_HAVE_EXL3=1)
      endif()
    endforeach()
    if(STRATA_BUILD_TESTS AND TARGET strata_poly_cpu_iq8)
      # EXL3 experts on the CPU against the F32 band kernels, bit for bit across workers, no model
      add_executable(poly_cpu_exl3_test src/poly/exl3/cpu_exl3_test.cpp src/poly/cpu_experts.cpp
                                        src/poly/exl3/cpu_experts_exl3.cpp)
      target_link_libraries(poly_cpu_exl3_test PRIVATE strata_poly_cpu_iq8 strata_quant strata_exl3 Threads::Threads)
      target_compile_definitions(poly_cpu_exl3_test PRIVATE STRATA_POLY_HAVE_EXL3=1)
      add_test(NAME poly_cpu_exl3_test COMMAND poly_cpu_exl3_test)
    endif()
    if(STRATA_BUILD_TESTS)
      # an EXL3 n-gram table's rows against exllamav3's decoder, bit for bit, no model
      add_executable(poly_exl3_ngram_test src/poly/exl3/exl3_ngram_test.cpp)
      target_include_directories(poly_exl3_ngram_test PRIVATE src/poly)
      target_link_libraries(poly_exl3_ngram_test PRIVATE strata_quant)
      add_test(NAME poly_exl3_ngram_test COMMAND poly_exl3_ngram_test)
    endif()
  endif()
endmacro()
