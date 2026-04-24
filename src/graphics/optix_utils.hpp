// OptiX provides Exception.h in the SDK samples directory, but it uses GLAD
// instead of GLEW
// This is an implementation of some of Exception.h to work with this project

// graphics/optix_utils.hpp
#pragma once

#include <optix.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <iostream>
#include <stdexcept>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err = call;                                                   \
    if (err != cudaSuccess) {                                                 \
      std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__               \
                << "  " << cudaGetErrorString(err) << "\n";                   \
      throw std::runtime_error("CUDA error");                                 \
    }                                                                         \
  } while(0)
#define GL_CHECK( call )                                                      \
    do                                                                        \
    {                                                                         \
        call;                                                                 \
        ::sutil::glCheck( #call, __FILE__, __LINE__ );                        \
    } while( false )

#define OPTIX_CHECK(call)                                                     \
  do {                                                                        \
    OptixResult res = call;                                                   \
    if (res != OPTIX_SUCCESS) {                                               \
      std::cerr << "OptiX error " << __FILE__ << ":" << __LINE__              \
                << "  " << optixGetErrorString(res) << "\n";                  \
      throw std::runtime_error("OptiX error");                                \
    }                                                                         \
  } while(0)

// For calls that return a log buffer (module/pipeline create)
#define OPTIX_CHECK_LOG(call)                                                 \
  do {                                                                        \
    char log[2048]; size_t logSize = sizeof(log);                             \
    OptixResult res = call;                                                   \
    if (logSize > 1) std::cerr << "OptiX log: " << log << "\n";               \
    if (res != OPTIX_SUCCESS) {                                               \
      std::cerr << "OptiX error " << __FILE__ << ":" << __LINE__              \
                << "  " << optixGetErrorString(res) << "\n";                  \
      throw std::runtime_error("OptiX error");                                \
    }                                                                         \
  } while(0)                                                                  \

#define CUDA_CHECK_HERE() do {                                                \
    cudaError_t e = cudaGetLastError();                                       \
    if (e != cudaSuccess)                                                     \
        std::cerr << "CUDA error at " << __LINE__                             \
        << ": " << cudaGetErrorString(e) << "\n";                             \
} while(0)
