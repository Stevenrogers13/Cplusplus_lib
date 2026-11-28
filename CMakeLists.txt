cmake_minimum_required(VERSION 3.16)
project(transeq VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Core library (the solvers themselves are header-only templates; this adds names/helpers).
add_library(transeq STATIC src/transeq.cpp)
target_include_directories(transeq PUBLIC include)

# Shared library with a plain C interface, used by the Python tools via ctypes.
add_library(transeq_c SHARED src/transeq_c.cpp src/transeq.cpp)
target_include_directories(transeq_c PUBLIC include)
set_target_properties(transeq_c PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(basic_usage examples/basic_usage.cpp)
target_link_libraries(basic_usage PRIVATE transeq)

add_executable(transeq_benchmark benchmark/benchmark.cpp)
target_link_libraries(transeq_benchmark PRIVATE transeq)

add_executable(test_transeq tests/test_transeq.cpp)
target_link_libraries(test_transeq PRIVATE transeq)

enable_testing()
add_test(NAME transeq_tests COMMAND test_transeq)

if(NOT MSVC)
  foreach(t transeq transeq_c basic_usage transeq_benchmark test_transeq)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
  endforeach()
endif()
