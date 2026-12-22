cmake_minimum_required(VERSION 3.18)
project(llama_micro_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_CUDA "Build with CUDA GPU Argmax + Buffer Reuse benchmark" OFF)

if(USE_CUDA)
    enable_language(CUDA)
    add_executable(llama_micro_bench
        src/llama_micro_bench.cpp
        src/cpu_backend.cpp
        src/gpu_argmax_reuse.cu
    )
    target_compile_definitions(llama_micro_bench PRIVATE USE_CUDA)
    target_include_directories(llama_micro_bench PRIVATE include)
else()
    add_executable(llama_micro_bench
        src/llama_micro_bench.cpp
        src/cpu_backend.cpp
    )
    target_include_directories(llama_micro_bench PRIVATE include)
endif()
