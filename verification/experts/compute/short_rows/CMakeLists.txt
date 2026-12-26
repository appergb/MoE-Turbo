cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(MoeShortRowsChecks LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(SOURCE "${ROOT}/.work/upstream/polystrata/engine" CACHE PATH "Patched engine source")
set(NATIVE "${ROOT}/build/native" CACHE PATH "Production libraries from build.cmd")
if(NOT EXISTS "${NATIVE}/strata_poly_moe_grouped.lib")
  message(FATAL_ERROR "Build the Windows native backend with short-rows.patch applied first")
endif()

enable_testing()

# 1. Pure host offline contract test (no GPU required)
add_executable(short_rows_offline_contract short_rows_offline_test.cpp)
target_compile_features(short_rows_offline_contract PRIVATE cxx_std_20)
target_include_directories(short_rows_offline_contract PRIVATE "${ROOT}")
if(MSVC)
  set_property(TARGET short_rows_offline_contract PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
  target_compile_options(short_rows_offline_contract PRIVATE /utf-8 /W4 /WX /permissive-)
else()
  target_compile_options(short_rows_offline_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
add_test(NAME short_rows_offline_contract COMMAND short_rows_offline_contract)

# 2. Pure C++20 GPU device parity + Graph replay + microbenchmark driver
add_executable(short_rows_check short_rows_check.cpp)
target_compile_features(short_rows_check PRIVATE cxx_std_20)
if(MSVC)
  target_compile_options(short_rows_check PRIVATE /utf-8 /W4)
endif()

# 3. Standalone CUDA GPU loader + misaligned-blob (+2B/+1B) + Graph replay verification
add_executable(short_rows_check_cuda short_rows_check.cu)
set_property(TARGET short_rows_check_cuda PROPERTY CUDA_RUNTIME_LIBRARY Shared)
target_compile_features(short_rows_check_cuda PRIVATE cuda_std_17)
if(MSVC)
  target_compile_options(short_rows_check_cuda PRIVATE -Xcompiler=/utf-8)
endif()

foreach(target IN ITEMS short_rows_check short_rows_check_cuda)
  if(MSVC)
    set_property(TARGET ${target} PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
  endif()
  target_compile_definitions(${target} PRIVATE NOMINMAX)
  target_include_directories(${target} PRIVATE "${ROOT}" "${SOURCE}/include" "${SOURCE}/src/poly")
  target_link_libraries(${target} PRIVATE
    "${NATIVE}/strata_poly_moe_grouped.lib"
    "${NATIVE}/strata_poly_kernels.lib"
    "${NATIVE}/strata_poly_upstream_min.lib"
    "${NATIVE}/strata_poly_mmq.lib"
    "${NATIVE}/strata_quant.lib"
    "${NATIVE}/strata_spec.lib"
    "${NATIVE}/strata_gdn_mma.lib"
    CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt)
endforeach()

add_test(NAME short_rows_check_cuda COMMAND short_rows_check_cuda)
set_tests_properties(short_rows_check_cuda PROPERTIES ENVIRONMENT "MOE_TURBO_SHORT_ROWS=1")
foreach(mode IN ITEMS 0 1)
  add_test(NAME short_rows_check_${mode} COMMAND short_rows_check)
  set_tests_properties(short_rows_check_${mode} PROPERTIES ENVIRONMENT "MOE_TURBO_SHORT_ROWS=${mode}")
endforeach()
