// graphics/optix_params.hpp
#pragma once

#include <optix_types.h>
#include <cuda_runtime.h>
#include <optix_stubs.h>
#include <vector>

struct __align__(16) Params {
  OptixTraversableHandle handle;
  float4* output;
  float4  cam_pos;
  float4  cam_dir;
  float4  cam_up;
  float4  cam_right;
  float   fov;
  int     width;
  int     height;
  int     frame_count;
};

struct TracerState {
  OptixDeviceContext context = 0;

  OptixTraversableHandle         gas_handle               = 0;  // Traversable handle for triangle AS
  CUdeviceptr                    d_gas_output_buffer      = 0;  // Triangle AS memory
  CUdeviceptr                    d_vertices               = 0;

  OptixModule                    ptx_module               = 0;
  OptixPipelineCompileOptions    pipeline_compile_options = {};
  OptixPipeline                  pipeline                 = 0;

  OptixProgramGroup              raygen_prog_group        = 0;
  OptixProgramGroup              radiance_miss_group      = 0;
  OptixProgramGroup              radiance_hit_group       = 0;

  CUstream                       stream                   = 0;
  Params                         params;
  Params*                        d_params;

  OptixShaderBindingTable        sbt                      = {};
};

template <typename T>
struct Record
{
    __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

struct RaygenData {
};

struct MissData {
  float3 bg_color;
};

struct HitGroupData {
  float3  emission_color;
  float3  diffuse_color;
  float   ior;
  float   roughness;
  float   metallic;
  float   transmission;
  float4* vertices;
  uint3*  vertex_indices;
  float3* normals;
  uint3*  normal_indices;
};

typedef Record<RaygenData>   RaygenRecord;
typedef Record<MissData>     MissRecord;
typedef Record<HitGroupData> HitGroupRecord;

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
  std::vector<CUdeviceptr>  d_vertices;
  std::vector<CUdeviceptr>  d_vertex_indices;
  std::vector<CUdeviceptr>  d_normals;
  std::vector<CUdeviceptr>  d_normal_indices;
};
