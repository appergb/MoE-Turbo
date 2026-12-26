# Reusable CMake fragment for the CPU cold-expert real-weights verifier.
# Include from the root CMakeLists.txt inside `if(POLY_ENGINE)` after
# `verified_cpu_experts` is defined:
#
#   include(verification/experts/real_weights/real_weights.cmake)
#
# Inherits the caller's MSVC runtime (/MT under MOE_NATIVE_EXPERT_TESTS /
# STRATA_PORTABLE), C++20 standard, and verified_cpu_experts + strata_quant
# (+ strata_poly_cpu_iq8 when enabled).

if(TARGET real_weight_cpu_bench)
  return()
endif()

if(NOT TARGET verified_cpu_experts)
  message(FATAL_ERROR
    "real_weights.cmake must be included after target 'verified_cpu_experts' "
    "is defined (inside root CMakeLists.txt's if(POLY_ENGINE) block).")
endif()

find_package(Threads REQUIRED)

set(_moe_rw_dir "${CMAKE_CURRENT_LIST_DIR}")

add_library(real_weight_bench_core STATIC
  "${_moe_rw_dir}/native/gguf/gguf_weight_store.cpp"
  "${_moe_rw_dir}/native/manifest/json_manifest_reader.cpp"
  "${_moe_rw_dir}/native/runner/cpu_expert_kernel.cpp"
  "${_moe_rw_dir}/native/runner/benchmark_service.cpp"
  "${_moe_rw_dir}/native/output/jsonl_sink.cpp")

target_include_directories(real_weight_bench_core PUBLIC "${_moe_rw_dir}/native")
target_compile_features(real_weight_bench_core PUBLIC cxx_std_20)
target_link_libraries(real_weight_bench_core PUBLIC verified_cpu_experts Threads::Threads)
if(TARGET strata_artifact)
  target_link_libraries(real_weight_bench_core PUBLIC strata_artifact)
elseif(DEFINED POLY_ENGINE AND EXISTS "${POLY_ENGINE}/include")
  target_include_directories(real_weight_bench_core PUBLIC "${POLY_ENGINE}/include")
endif()

if(MSVC)
  target_compile_options(real_weight_bench_core PRIVATE /utf-8 /permissive- /W4 /EHsc)
  target_compile_definitions(real_weight_bench_core PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(real_weight_bench_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(real_weight_cpu_bench "${_moe_rw_dir}/native/main.cpp")
target_link_libraries(real_weight_cpu_bench PRIVATE real_weight_bench_core)
target_compile_features(real_weight_cpu_bench PRIVATE cxx_std_20)
if(MSVC)
  target_compile_options(real_weight_cpu_bench PRIVATE /utf-8 /permissive- /W4 /EHsc)
  target_compile_definitions(real_weight_cpu_bench PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(real_weight_cpu_bench)
  endif()
else()
  target_compile_options(real_weight_cpu_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
  add_executable(real_weight_cpu_bench_test "${_moe_rw_dir}/tests/native_tests.cpp")
  target_link_libraries(real_weight_cpu_bench_test PRIVATE real_weight_bench_core)
  target_compile_features(real_weight_cpu_bench_test PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(real_weight_cpu_bench_test PRIVATE /utf-8 /permissive- /W4 /EHsc)
    target_compile_definitions(real_weight_cpu_bench_test PRIVATE
      NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(real_weight_cpu_bench_test PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME real_weight_cpu_bench_test COMMAND real_weight_cpu_bench_test)
  set_tests_properties(real_weight_cpu_bench_test PROPERTIES TIMEOUT 120 LABELS "moe-turbo")
endif()
