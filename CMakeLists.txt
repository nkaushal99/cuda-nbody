cmake_minimum_required(VERSION 3.24)

project(cuda_nbody LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(nbody
    src/main.cpp
    src/cpu_reference.cpp
    src/benchmark.cpp
    src/gpu_naive.cu
    src/gpu_layouts.cu
    src/validation.cpp
    src/visualization.cpp
)

target_include_directories(nbody PRIVATE include)

target_compile_options(nbody PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4>
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cpu_smoke COMMAND nbody 32 4)
    set_tests_properties(cpu_smoke PROPERTIES PASS_REGULAR_EXPRESSION "validation=PASS")

    add_test(NAME rejects_zero_particles COMMAND nbody 0 1)
    set_tests_properties(rejects_zero_particles PROPERTIES WILL_FAIL TRUE)
endif()
