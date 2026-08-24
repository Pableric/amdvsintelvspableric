cmake_minimum_required(VERSION 3.18)
project(clean_european_pricer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(clean_european_avx512 STATIC src/clean_european_avx512.cpp)
target_compile_options(clean_european_avx512 PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_include_directories(clean_european_avx512 PUBLIC "${CMAKE_CURRENT_LIST_DIR}/src")

enable_testing()
add_executable(test_clean_european src/test_clean_european.cpp)
target_compile_options(test_clean_european PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(test_clean_european PRIVATE clean_european_avx512 m)
add_test(NAME clean_european_correctness COMMAND test_clean_european)
set_tests_properties(clean_european_correctness PROPERTIES SKIP_RETURN_CODE 77)

set(PABLERIC_EUROPEAN_SDK_ROOT "" CACHE PATH
    "Path to the public european-option-pricer-sdk checkout")
if(PABLERIC_EUROPEAN_SDK_ROOT)
  set(PABLERIC_EUROPEAN_HEADER
      "${PABLERIC_EUROPEAN_SDK_ROOT}/include/european_pricer.h")
  set(PABLERIC_EUROPEAN_LIBRARY
      "${PABLERIC_EUROPEAN_SDK_ROOT}/lib/libeuropean_pricer.so")
  if(NOT EXISTS "${PABLERIC_EUROPEAN_HEADER}" OR
     NOT EXISTS "${PABLERIC_EUROPEAN_LIBRARY}")
    message(FATAL_ERROR "Pableric public SDK header or library is missing")
  endif()

  add_executable(bench_clean_vs_sdk src/bench_clean_vs_sdk.cpp)
  target_compile_options(bench_clean_vs_sdk PRIVATE
                         -O3 -Wall -Wextra -Wpedantic)
  target_include_directories(bench_clean_vs_sdk PRIVATE
                             "${PABLERIC_EUROPEAN_SDK_ROOT}/include")
  target_link_libraries(bench_clean_vs_sdk PRIVATE
                        clean_european_avx512
                        "${PABLERIC_EUROPEAN_LIBRARY}" m)
  set_target_properties(bench_clean_vs_sdk PROPERTIES
                        BUILD_RPATH "${PABLERIC_EUROPEAN_SDK_ROOT}/lib")
endif()
