cmake_minimum_required(VERSION 3.24)

# Supports both add_subdirectory(windows/machine/transfer) from the root
# CMakeLists.txt and isolated standalone configuration for offline checks.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(MoETurboTransfer LANGUAGES CXX)
  include(CTest)
  get_filename_component(MOE_TRANSFER_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
else()
  set(MOE_TRANSFER_REPO_ROOT "${CMAKE_SOURCE_DIR}")
endif()

add_library(moe_transfer_core INTERFACE)
target_compile_features(moe_transfer_core INTERFACE cxx_std_17)
target_include_directories(moe_transfer_core INTERFACE "${MOE_TRANSFER_REPO_ROOT}")

# Pure-host contract test: always available without CUDA or GPU.
if(BUILD_TESTING)
  set(_transfer_contract_src "${MOE_TRANSFER_REPO_ROOT}/verification/machine/transfer/contract.cpp")
  if(EXISTS "${_transfer_contract_src}")
    add_executable(transfer_contract "${_transfer_contract_src}")
    target_link_libraries(transfer_contract PRIVATE moe_transfer_core)
    if(MSVC)
      target_compile_options(transfer_contract PRIVATE /W4 /WX /utf-8 /permissive-)
    else()
      target_compile_options(transfer_contract PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME transfer_contract COMMAND transfer_contract)
    set_tests_properties(transfer_contract PROPERTIES LABELS "moe-turbo")
  endif()
endif()

# Optional CUDA microbenchmark: cleanly skipped when disabled or nvcc is absent.
option(MOE_ENABLE_CUDA_TRANSFER
       "Build the CUDA transfer bandwidth calibration executable when CUDA is available" ON)
set(MOE_TRANSFER_CUDA_BUILT OFF)

if(MOE_ENABLE_CUDA_TRANSFER)
  set(_user_set_cuda_arch FALSE)
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(_user_set_cuda_arch TRUE)
  endif()

  if(NOT CMAKE_CUDA_COMPILER_LOADED)
    include(CheckLanguage)
    check_language(CUDA)
  endif()

  if(CMAKE_CUDA_COMPILER_LOADED OR CMAKE_CUDA_COMPILER)
    if(NOT CMAKE_CUDA_COMPILER_LOADED)
      if(NOT _user_set_cuda_arch)
        # Safe default for CUDA 12.x check/enable; extended with 120 on CUDA >= 12.8 below.
        set(CMAKE_CUDA_ARCHITECTURES 75 86 89)
      endif()
      enable_language(CUDA)
    endif()

    add_executable(machine_transfer bench.cu)
    target_link_libraries(machine_transfer PRIVATE moe_transfer_core)
    set_target_properties(machine_transfer PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      CUDA_EXTENSIONS OFF
    )

    if(NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY OR "${CMAKE_CUDA_RUNTIME_LIBRARY}" STREQUAL "")
      # Static cudart avoids cudart64_12.dll PATH issues while still probing nvcuda.dll at runtime.
      set_target_properties(machine_transfer PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    endif()

    if(NOT _user_set_cuda_arch)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        set_target_properties(machine_transfer PROPERTIES CUDA_ARCHITECTURES "75;86;89;120")
      else()
        set_target_properties(machine_transfer PROPERTIES CUDA_ARCHITECTURES "75;86;89")
      endif()
    endif()

    if(MSVC)
      target_compile_options(machine_transfer PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3,/utf-8>
      )
    endif()

    set(MOE_TRANSFER_CUDA_BUILT ON)
  else()
    message(STATUS
      "MoE-Turbo transfer: CUDA compiler not found; skipping machine_transfer executable")
  endif()
endif()
