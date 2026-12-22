cmake_minimum_required(VERSION 3.18)
project(llama_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENGINE_USE_CUDA "Enable NVIDIA CUDA GPU backend" OFF)
option(ENGINE_USE_MACA "Enable MetaX MXMACA GPU backend" OFF)

add_library(llama_engine_core STATIC
    src/cpu_backend.cpp
    src/transformer_engine.cpp
)
target_include_directories(llama_engine_core PUBLIC include)

set(ENGINE_SOURCES src/main.cpp)
if(ENGINE_USE_CUDA OR ENGINE_USE_MACA)
    enable_language(CUDA)
    list(APPEND ENGINE_SOURCES src/gpu_backend.cu)
endif()

add_executable(llama_engine ${ENGINE_SOURCES})
target_link_libraries(llama_engine PRIVATE llama_engine_core)
if(ENGINE_USE_CUDA)
    target_compile_definitions(llama_engine PRIVATE ENGINE_USE_CUDA)
endif()
if(ENGINE_USE_MACA)
    target_compile_definitions(llama_engine PRIVATE ENGINE_USE_MACA)
endif()

add_executable(test_engine_cpu tests/test_engine_cpu.cpp)
target_link_libraries(test_engine_cpu PRIVATE llama_engine_core)
