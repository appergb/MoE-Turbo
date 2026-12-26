set(Q6K_SOURCE_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/../../../../inference/experts/compute/q6k")

foreach(name IN ITEMS q6k_parity q6k_e2e q6k_dispatch_test)
  add_executable(${name} "${CMAKE_CURRENT_LIST_DIR}/${name}.cpp")
  target_link_libraries(${name} PRIVATE verified_cpu_experts)
  target_include_directories(${name} PRIVATE "${POLY_ENGINE}/src/poly" "${Q6K_SOURCE_INCLUDE}")
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 LABELS "moe-turbo")
endforeach()

add_executable(q6k_bench "${CMAKE_CURRENT_LIST_DIR}/q6k_bench.cpp")
target_link_libraries(q6k_bench PRIVATE verified_cpu_experts)
target_include_directories(q6k_bench PRIVATE "${POLY_ENGINE}/src/poly" "${Q6K_SOURCE_INCLUDE}")
