#pragma once

// Portable CUDA / MetaX MXMACA compatibility shim.

#if defined(ENGINE_USE_CUDA) || defined(ENGINE_USE_MACA)
#include <cuda_runtime.h>

#include "status.hpp"
#include <string>

#define ENGINE_GPU_RETURN_IF_ERR(expr)                                                  \
    do {                                                                                \
        cudaError_t _e = (expr);                                                        \
        if (_e != cudaSuccess) {                                                        \
            return engine::Status::Error(                                               \
                (_e == cudaErrorMemoryAllocation) ? engine::ErrorCode::OOM_DEVICE       \
                                                  : engine::ErrorCode::BACKEND_RUNTIME, \
                std::string(#expr) + ": " + cudaGetErrorString(_e));                    \
        }                                                                               \
    } while (0)
#endif
