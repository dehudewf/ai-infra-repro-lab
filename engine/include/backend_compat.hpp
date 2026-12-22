#pragma once

// Portable CUDA / MetaX MXMACA compatibility shim.
// On MetaX C500 with MXMACA SDK headers, define ENGINE_USE_MACA when compiling with mxcc/htcc
// if vendor-native mcBLAS symbols are preferred over CUDA-compat aliases.

#if defined(ENGINE_USE_CUDA) || defined(ENGINE_USE_MACA)
#include <cuda_runtime.h>
#if defined(ENGINE_USE_MACA) && __has_include(<mcblas/mcblas.h>)
#include <mcblas/mcblas.h>
using EngineBlasHandle = mcblasHandle_t;
#define ENGINE_BLAS_CREATE mcblasCreate
#define ENGINE_BLAS_DESTROY mcblasDestroy
#define ENGINE_BLAS_SUCCESS MCBLAS_STATUS_SUCCESS
#else
#include <cublas_v2.h>
using EngineBlasHandle = cublasHandle_t;
#define ENGINE_BLAS_CREATE cublasCreate
#define ENGINE_BLAS_DESTROY cublasDestroy
#define ENGINE_BLAS_SUCCESS CUBLAS_STATUS_SUCCESS
#endif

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
