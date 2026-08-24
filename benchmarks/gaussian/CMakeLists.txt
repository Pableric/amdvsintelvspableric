cmake_minimum_required(VERSION 3.18)
project(gaussian_transform_three_way_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(SDK_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../third_party/pableric-gaussian"
  CACHE PATH "Path to the private Pableric Gaussian SDK package")
set(SDK_INCLUDE_DIR "${SDK_ROOT}/include")
set(SDK_LIBRARY "${SDK_ROOT}/lib/libsobol_gaussian.so")

if(NOT EXISTS "${SDK_INCLUDE_DIR}/sobol.h" OR NOT EXISTS "${SDK_LIBRARY}")
  message(FATAL_ERROR "Missing Gaussian SDK header or shared library under SDK_ROOT=${SDK_ROOT}")
endif()

set(MKL_ROOT "" CACHE PATH "Intel oneMKL root")
if(NOT MKL_ROOT AND DEFINED ENV{MKLROOT})
  file(TO_CMAKE_PATH "$ENV{MKLROOT}" MKL_ROOT)
elseif(NOT MKL_ROOT AND DEFINED ENV{ONEAPI_ROOT} AND EXISTS "$ENV{ONEAPI_ROOT}/mkl/latest")
  file(TO_CMAKE_PATH "$ENV{ONEAPI_ROOT}/mkl/latest" MKL_ROOT)
endif()
if(NOT MKL_ROOT)
  message(FATAL_ERROR "Set MKLROOT or pass -DMKL_ROOT=/path/to/oneapi/mkl/latest")
endif()
find_file(MKL_RT_LIBRARY
  NAMES libmkl_rt.so
  PATHS "${MKL_ROOT}/lib" "${MKL_ROOT}/lib/intel64"
  NO_DEFAULT_PATH)
if(NOT MKL_RT_LIBRARY)
  message(FATAL_ERROR "libmkl_rt.so was not found under MKL_ROOT=${MKL_ROOT}")
endif()

set(OPENRNG_ROOT "" CACHE PATH "AMD OpenRNG install root")
if(NOT OPENRNG_ROOT AND DEFINED ENV{OPENRNG_ROOT})
  file(TO_CMAKE_PATH "$ENV{OPENRNG_ROOT}" OPENRNG_ROOT)
endif()
if(NOT OPENRNG_ROOT)
  message(FATAL_ERROR "Set OPENRNG_ROOT or pass -DOPENRNG_ROOT=/path/to/openrng/install")
endif()
find_file(OPENRNG_LIBRARY
  NAMES libopenrng.so libopenrng.so.5 libopenrng.so.5.3.2
  PATHS "${OPENRNG_ROOT}/lib" "${OPENRNG_ROOT}/lib64"
  NO_DEFAULT_PATH)
if(NOT OPENRNG_LIBRARY)
  message(FATAL_ERROR "libopenrng.so was not found under OPENRNG_ROOT=${OPENRNG_ROOT}")
endif()

set(AOCL_ROOT "" CACHE PATH "AOCL install root containing libalm")
if(NOT AOCL_ROOT AND DEFINED ENV{AOCL_ROOT})
  file(TO_CMAKE_PATH "$ENV{AOCL_ROOT}" AOCL_ROOT)
endif()
if(AOCL_ROOT)
  find_file(AOCL_LIBM_LIBRARY
    NAMES libalm.so
    PATHS "${AOCL_ROOT}/lib" "${AOCL_ROOT}/lib64" "${AOCL_ROOT}/lib_LP64"
    NO_DEFAULT_PATH)
endif()
if(NOT AOCL_LIBM_LIBRARY)
  message(FATAL_ERROR
    "AMD OpenRNG's optimized build requires libalm.so. Set AOCL_ROOT to the matching AOCL install.")
endif()
get_filename_component(AOCL_LIBM_DIR "${AOCL_LIBM_LIBRARY}" DIRECTORY)

find_program(READELF_EXECUTABLE readelf)
function(read_build_id library output_variable)
  set(build_id "unknown")
  if(READELF_EXECUTABLE)
    execute_process(
      COMMAND "${READELF_EXECUTABLE}" -n "${library}"
      OUTPUT_VARIABLE notes
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "Build ID: ([0-9a-fA-F]+)" _match "${notes}")
    if(CMAKE_MATCH_1)
      set(build_id "${CMAKE_MATCH_1}")
    endif()
  endif()
  set(${output_variable} "${build_id}" PARENT_SCOPE)
endfunction()

read_build_id("${SDK_LIBRARY}" SDK_BUILD_ID)
read_build_id("${OPENRNG_LIBRARY}" OPENRNG_BUILD_ID)

string(TOUPPER "${CMAKE_BUILD_TYPE}" BUILD_TYPE_UPPER)
set(CONFIG_CXX_FLAGS "${CMAKE_CXX_FLAGS_${BUILD_TYPE_UPPER}}")
string(STRIP "${CMAKE_CXX_FLAGS} ${CONFIG_CXX_FLAGS} -O3 -Wall -Wextra -Wpedantic"
  REPORTED_CXX_FLAGS)

add_executable(bench_gaussian_all
  src/bench_gaussian_all.cpp
  src/clean_gaussian_avx512.cpp)
target_include_directories(bench_gaussian_all PRIVATE "${SDK_INCLUDE_DIR}")
target_link_libraries(bench_gaussian_all PRIVATE "${SDK_LIBRARY}" dl pthread m)
target_compile_options(bench_gaussian_all PRIVATE -O3 -Wall -Wextra -Wpedantic)
set_target_properties(bench_gaussian_all PROPERTIES
  BUILD_RPATH "${SDK_ROOT}/lib;${AOCL_LIBM_DIR};${MKL_ROOT}/lib;${MKL_ROOT}/lib/intel64"
  INSTALL_RPATH "${SDK_ROOT}/lib;${AOCL_LIBM_DIR};${MKL_ROOT}/lib;${MKL_ROOT}/lib/intel64")

add_executable(bench_gaussian_controlled
  src/bench_gaussian_controlled.cpp
  src/clean_gaussian_avx512.cpp)
target_include_directories(bench_gaussian_controlled PRIVATE "${SDK_INCLUDE_DIR}")
target_link_libraries(bench_gaussian_controlled PRIVATE "${SDK_LIBRARY}" pthread m)
target_compile_options(bench_gaussian_controlled PRIVATE -O3 -Wall -Wextra -Wpedantic)
set_target_properties(bench_gaussian_controlled PROPERTIES
  BUILD_RPATH "${SDK_ROOT}/lib"
  INSTALL_RPATH "${SDK_ROOT}/lib")

target_compile_definitions(bench_gaussian_all PRIVATE
  SDK_LIBRARY_PATH="${SDK_LIBRARY}"
  SDK_BUILD_ID="${SDK_BUILD_ID}"
  MKL_ROOT_PATH="${MKL_ROOT}"
  MKL_LIBRARY_PATH="${MKL_RT_LIBRARY}"
  OPENRNG_ROOT_PATH="${OPENRNG_ROOT}"
  OPENRNG_LIBRARY_PATH="${OPENRNG_LIBRARY}"
  OPENRNG_BUILD_ID="${OPENRNG_BUILD_ID}"
  AOCL_LIBM_LIBRARY_PATH="${AOCL_LIBM_LIBRARY}"
  BENCH_CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  BENCH_CXX_FLAGS="${REPORTED_CXX_FLAGS}"
  BENCH_LINK_LIBS="libsobol_gaussian.so,dynamic-libmkl_rt.so,dynamic-libopenrng.so")

enable_testing()
add_executable(test_clean_gaussian
  src/test_clean_gaussian.cpp
  src/clean_gaussian_avx512.cpp)
target_compile_options(test_clean_gaussian PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(test_clean_gaussian PRIVATE pthread m)
add_test(NAME clean_gaussian_correctness COMMAND test_clean_gaussian)
set_tests_properties(clean_gaussian_correctness PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_sdk_contract src/test_sdk_contract.cpp)
target_include_directories(test_sdk_contract PRIVATE "${SDK_INCLUDE_DIR}")
target_compile_options(test_sdk_contract PRIVATE -O3 -Wall -Wextra -Wpedantic)
target_link_libraries(test_sdk_contract PRIVATE "${SDK_LIBRARY}" m)
set_target_properties(test_sdk_contract PROPERTIES BUILD_RPATH "${SDK_ROOT}/lib")
add_test(NAME sdk_contract COMMAND test_sdk_contract)
set_tests_properties(sdk_contract PROPERTIES SKIP_RETURN_CODE 77)

find_path(MPFR_INCLUDE_DIR mpfr.h)
find_library(MPFR_LIBRARY NAMES mpfr)
find_library(GMP_LIBRARY NAMES gmp)
if(MPFR_INCLUDE_DIR AND MPFR_LIBRARY AND GMP_LIBRARY)
  add_executable(test_clean_gaussian_mpfr
    src/test_clean_gaussian_mpfr.cpp
    src/clean_gaussian_avx512.cpp)
  target_include_directories(test_clean_gaussian_mpfr PRIVATE "${MPFR_INCLUDE_DIR}")
  target_compile_options(test_clean_gaussian_mpfr PRIVATE -O3 -Wall -Wextra -Wpedantic)
  target_link_libraries(test_clean_gaussian_mpfr PRIVATE
    "${MPFR_LIBRARY}" "${GMP_LIBRARY}" pthread m)
  add_test(NAME clean_gaussian_mpfr COMMAND test_clean_gaussian_mpfr)
  set_tests_properties(clean_gaussian_mpfr PROPERTIES SKIP_RETURN_CODE 77)
else()
  message(STATUS "MPFR/GMP development files not found; MPFR oracle test disabled")
endif()
add_test(NAME black_box_boundary
  COMMAND "${CMAKE_CURRENT_LIST_DIR}/scripts/check_black_box_boundary.sh" "${CMAKE_CURRENT_LIST_DIR}")
add_test(NAME smoke_mkl
  COMMAND bench_gaussian_all --blocks 1 --iterations 2 --warmup 1 --mode mkl --no-ram)
add_test(NAME smoke_openrng
  COMMAND bench_gaussian_all --blocks 1 --iterations 2 --warmup 1 --mode openrng --no-ram)
set_tests_properties(smoke_openrng PROPERTIES
  ENVIRONMENT "LD_LIBRARY_PATH=${AOCL_LIBM_DIR}")
