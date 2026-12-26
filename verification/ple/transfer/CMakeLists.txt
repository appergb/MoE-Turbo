cmake_minimum_required(VERSION 3.24)
project(MoePleTransfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)
find_package(Threads REQUIRED)

# Locked PolyStrata engine source tree (contains include/ and src/). Never modified.
set(POLY_ENGINE "" CACHE PATH "Locked PolyStrata engine source tree (contains include/ and src/)")
if(NOT POLY_ENGINE)
  get_filename_component(_moe_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
  if(EXISTS "${_moe_root}/.work/polystrata/engine/src/ngram/ple_reader.cpp")
    set(POLY_ENGINE "${_moe_root}/.work/polystrata/engine")
  endif()
endif()
if(POLY_ENGINE)
  get_filename_component(POLY_ENGINE "${POLY_ENGINE}" ABSOLUTE)
  if(NOT EXISTS "${POLY_ENGINE}/src/ngram/ple_reader.cpp" AND
     EXISTS "${POLY_ENGINE}/engine/src/ngram/ple_reader.cpp")
    set(POLY_ENGINE "${POLY_ENGINE}/engine")
  endif()
endif()

foreach(_need IN ITEMS
    "${POLY_ENGINE}/include/strata/ngram/ple_reader.hpp"
    "${POLY_ENGINE}/include/strata/platform/direct_file.hpp"
    "${POLY_ENGINE}/include/strata/platform/aux_cpus.hpp"
    "${POLY_ENGINE}/include/strata/core/progress.hpp"
    "${POLY_ENGINE}/src/ngram/ple_reader.cpp"
    "${POLY_ENGINE}/src/platform/direct_file.cpp")
  if(NOT EXISTS "${_need}")
    message(FATAL_ERROR
      "POLY_ENGINE must point to the locked PolyStrata engine source tree "
      "(missing ${_need}). Pass -DPOLY_ENGINE=<repo>/.work/polystrata/engine.")
  endif()
endforeach()
message(STATUS "Using locked PolyStrata engine source: ${POLY_ENGINE}")

# The native arm compiles the locked upstream PleReader and DirectFile sources unchanged.
add_library(ple_upstream_reader STATIC
  "${POLY_ENGINE}/src/ngram/ple_reader.cpp"
  "${POLY_ENGINE}/src/platform/direct_file.cpp")
target_include_directories(ple_upstream_reader PUBLIC "${POLY_ENGINE}/include")
target_compile_features(ple_upstream_reader PUBLIC cxx_std_20)
target_link_libraries(ple_upstream_reader PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(ple_upstream_reader PRIVATE /utf-8 /permissive- /EHsc)
endif()

set(PLE_TRANSFER_CORE_SOURCES
  plan.cpp
  cli.cpp
  benchmark.cpp
  native_reader.cpp)
if(WIN32)
  list(APPEND PLE_TRANSFER_CORE_SOURCES direct_iocp_windows.cpp)
else()
  list(APPEND PLE_TRANSFER_CORE_SOURCES direct_pread_posix.cpp)
endif()

add_library(ple_transfer_core STATIC ${PLE_TRANSFER_CORE_SOURCES})
target_include_directories(ple_transfer_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(ple_transfer_core PUBLIC cxx_std_20)
target_link_libraries(ple_transfer_core PUBLIC ple_upstream_reader Threads::Threads)
if(MSVC)
  target_compile_options(ple_transfer_core PRIVATE /utf-8 /permissive- /W4 /EHsc)
  target_compile_definitions(ple_transfer_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
else()
  target_compile_options(ple_transfer_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ple_transfer_bench main.cpp)
target_link_libraries(ple_transfer_bench PRIVATE ple_transfer_core)
if(WIN32)
  target_link_libraries(ple_transfer_bench PRIVATE shell32)
endif()
target_compile_features(ple_transfer_bench PRIVATE cxx_std_20)
if(MSVC)
  target_compile_options(ple_transfer_bench PRIVATE /utf-8 /permissive- /W4 /EHsc)
else()
  target_compile_options(ple_transfer_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
  add_executable(ple_parallel_tests tests/parallel.cpp)
  target_include_directories(ple_parallel_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
  target_link_libraries(ple_parallel_tests PRIVATE ple_upstream_reader)
  if(MSVC)
    target_compile_options(ple_parallel_tests PRIVATE /utf-8 /W4 /permissive- /EHsc)
  else()
    target_compile_options(ple_parallel_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME ple_parallel_tests COMMAND ple_parallel_tests)
  set_tests_properties(ple_parallel_tests PROPERTIES TIMEOUT 120)
  add_executable(ple_transfer_tests tests/ple_transfer_tests.cpp)
  target_link_libraries(ple_transfer_tests PRIVATE ple_transfer_core)
  target_compile_features(ple_transfer_tests PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(ple_transfer_tests PRIVATE /utf-8 /permissive- /W4 /EHsc)
  else()
    target_compile_options(ple_transfer_tests PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME ple_transfer_tests COMMAND ple_transfer_tests --tmp "${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
  set_tests_properties(ple_transfer_tests PROPERTIES TIMEOUT 300)
endif()
