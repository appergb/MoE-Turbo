add_executable(q5k_opt_windows_parity
  "q5k_opt_windows_parity.cpp")
target_link_libraries(q5k_opt_windows_parity PRIVATE verified_cpu_experts)

add_executable(q5k_opt_throughput_bench
  "q5k_opt_throughput_bench.cpp")
target_link_libraries(q5k_opt_throughput_bench PRIVATE verified_cpu_experts)

if(MSVC)
  target_compile_options(q5k_opt_windows_parity PRIVATE /W4 /utf-8 /permissive-)
  target_compile_options(q5k_opt_throughput_bench PRIVATE /W4 /utf-8 /permissive-)
else()
  target_compile_options(q5k_opt_windows_parity PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_compile_options(q5k_opt_throughput_bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

add_test(NAME q5k_opt_windows_parity COMMAND q5k_opt_windows_parity)
set_tests_properties(q5k_opt_windows_parity PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "MOE_TURBO_Q4K_VNNI=1")

add_test(NAME q5k_opt_windows_parity_avx2 COMMAND q5k_opt_windows_parity)
set_tests_properties(q5k_opt_windows_parity_avx2 PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "MOE_TURBO_Q4K_VNNI=0")

add_test(NAME q5k_opt_windows_parity_env_off COMMAND q5k_opt_windows_parity --env-only)
set_tests_properties(q5k_opt_windows_parity_env_off PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "MOE_TURBO_COLD_Q5K_OPT=off;MOE_TURBO_COLD_Q5K_OPT_TRACE=0")

add_test(NAME q5k_opt_windows_parity_env_observe COMMAND q5k_opt_windows_parity --env-only)
set_tests_properties(q5k_opt_windows_parity_env_observe PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "MOE_TURBO_COLD_Q5K_OPT=observe;MOE_TURBO_COLD_Q5K_OPT_TRACE=0")

add_test(NAME q5k_opt_windows_parity_env_on_nolog COMMAND q5k_opt_windows_parity --env-only)
set_tests_properties(q5k_opt_windows_parity_env_on_nolog PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "MOE_TURBO_COLD_Q5K_OPT=on;MOE_TURBO_COLD_Q5K_OPT_TRACE=0")

add_test(NAME q5k_opt_windows_parity_env_on_trace COMMAND q5k_opt_windows_parity --env-only)
set_tests_properties(q5k_opt_windows_parity_env_on_trace PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "MOE_TURBO_COLD_Q5K_OPT=on;MOE_TURBO_COLD_Q5K_OPT_TRACE=1")

add_test(NAME q5k_opt_throughput_bench COMMAND q5k_opt_throughput_bench)
set_tests_properties(q5k_opt_throughput_bench PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900 LABELS benchmark)
get_property(q5_checks DIRECTORY PROPERTY TESTS)
set_property(TEST ${q5_checks} APPEND PROPERTY LABELS moe-turbo)
