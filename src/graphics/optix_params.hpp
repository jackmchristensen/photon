// graphics/optix_params.hpp
#pragma once

#include <optix_types.h>
#include <cuda_runtime.h>
#include <optix_stubs.h>

struct __align__(16) Params {
  OptixTraversableHandle handle;
  float4* output;
  float4  cam_pos;
  float4  cam_dir;
  float4  cam_up;
  float4  cam_right;
  int     width;
  int     height;
  int     frame_count;
};

struct OptixState {
  OptixDeviceContext      context;
  CUstream                stream;
  OptixModule             module;
  OptixProgramGroup       raygenGroup;
  OptixProgramGroup       missGroup;
  OptixProgramGroup       hitGroup;
  OptixPipeline           pipeline;
  OptixTraversableHandle  asHandle;
  OptixShaderBindingTable sbt;
  CUdeviceptr             d_output;
  CUdeviceptr             d_as_output;
  CUdeviceptr             d_verts;
  CUdeviceptr             d_indices;
};
