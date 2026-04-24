#include "init_optix.hpp"

#include "optix_types.h"
#include "optix_utils.hpp"

#include <string>
#include <fstream>
#include <iostream>

std::string readFile(const char* path) {
  std::fstream in { path };
  return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

namespace ox {

OptixState init_optix(std::vector<float3> vertices, std::vector<uint3> indices, int width, int height) {
  OptixResult result = optixInit();
  if (result != OPTIX_SUCCESS) {
    std::cerr << "optixInit failed: " << result << std::endl;
    return {};
  }

  // Using cudaFree() seems like the easiest way to initialize CUDA but
  // needs to be run in a .cu file

  CUDA_CHECK( cudaFree(0) );
  CUcontext cuCtx;
  cuCtxGetCurrent(&cuCtx);

  CUstream stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  OptixDeviceContext context;
  OptixDeviceContextOptions options = {};
#ifndef NDEBUG
  options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
  options.logCallbackFunction = [](unsigned int level, const char* tag, const char* msg, void*) {
    std::cerr << "[OptiX][" << tag << "] " << msg << "\n";
  };
  options.logCallbackLevel = 3;
#endif
  OPTIX_CHECK( optixDeviceContextCreate(cuCtx, &options, &context) );

  // Pass .cu file where ray tracing functions are written to OptiX
  std::string ptx = readFile(SHADER_DIR "/my_programs.ptx");
  if (ptx.empty()) {
      std::cerr << "Failed to load PTX file!\n";
      return {};
  }

  OptixModuleCompileOptions moduleOptions = {};
  moduleOptions.optLevel    = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
  moduleOptions.debugLevel  = OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT;

  OptixPipelineCompileOptions pipelineOptions = {};
  pipelineOptions.usesMotionBlur        = false;
  pipelineOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
  pipelineOptions.numPayloadValues      = 3; // number of ints passed through optixTrace
  pipelineOptions.numAttributeValues    = 2; // barycentric coords from triangle hit
  pipelineOptions.pipelineLaunchParamsVariableName = "params"; // struct name in .cu file

  OptixModule module;
  // For some reason I don't need to declare log or logSize here and it still works.
  // Actually, I get a warning if I do try to declare them, for posterity's sake
  // here's the declations:
  // char log[2048]; size_t logSize = sizeof(log);
  OPTIX_CHECK_LOG( optixModuleCreate(context, &moduleOptions, &pipelineOptions,
      ptx.c_str(), ptx.size(), log, &logSize, &module) );

  OptixProgramGroup raygenGroup, missGroup, hitGroup;

  OptixProgramGroupOptions pgOptions = {};
  OptixProgramGroupDesc pgDesc = {};

  // Raygen
  pgDesc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  pgDesc.raygen.module            = module;
  pgDesc.raygen.entryFunctionName = "__raygen__rg";
  OPTIX_CHECK_LOG( optixProgramGroupCreate(context, &pgDesc, 1, &pgOptions, log, &logSize, &raygenGroup) );

  // Miss
  pgDesc.kind                   = OPTIX_PROGRAM_GROUP_KIND_MISS;
  pgDesc.miss.module            = module;
  pgDesc.miss.entryFunctionName = "__miss__m";
  OPTIX_CHECK_LOG( optixProgramGroupCreate(context, &pgDesc, 1, &pgOptions, log, &logSize, &missGroup) );

  // Hit
  pgDesc.kind                         = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  pgDesc.hitgroup.moduleCH            = module; // closest hit
  pgDesc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
  pgDesc.hitgroup.moduleAH            = nullptr; // any hit
  pgDesc.hitgroup.entryFunctionNameAH = nullptr;
  OPTIX_CHECK_LOG( optixProgramGroupCreate(context, &pgDesc, 1, &pgOptions, log, &logSize, &hitGroup) );

  OptixPipeline pipeline;
  OptixProgramGroup groups[] = { raygenGroup, missGroup, hitGroup };

  OptixPipelineLinkOptions linkOptions = {};
  linkOptions.maxTraceDepth = 1; // bounce count

  OPTIX_CHECK_LOG( optixPipelineCreate(context, &pipelineOptions, &linkOptions, groups, 3, log, &logSize, &pipeline) );

  OPTIX_CHECK( optixPipelineSetStackSize(pipeline, 2 * 1024, 2 * 1024, 2 * 1024, 1) );

  CUdeviceptr d_verts;
  CUdeviceptr d_indices;
  size_t vert_size = sizeof(float3) * vertices.size();
  size_t inds_size = sizeof(uint3)   * indices.size();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_verts), vert_size) );    CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_indices), inds_size) );  CUDA_CHECK_HERE();

  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_verts), vertices.data(), vert_size, cudaMemcpyHostToDevice) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_indices), indices.data(), inds_size, cudaMemcpyHostToDevice) ); CUDA_CHECK_HERE();

  std::vector<CUdeviceptr> vertexBuffers = { d_verts };

  OptixBuildInput buildInput = {};
  buildInput.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
  buildInput.triangleArray.vertexBuffers = vertexBuffers.data();
  buildInput.triangleArray.numVertices = vertices.size();
  buildInput.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
  buildInput.triangleArray.vertexStrideInBytes = sizeof(float3);
  buildInput.triangleArray.indexBuffer = d_indices;
  buildInput.triangleArray.numIndexTriplets = indices.size();
  buildInput.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
  buildInput.triangleArray.indexStrideInBytes = sizeof(uint3);

  uint32_t flags = OPTIX_GEOMETRY_FLAG_NONE;
  buildInput.triangleArray.flags = &flags;
  buildInput.triangleArray.numSbtRecords = 1;

  OptixAccelBuildOptions accelOptions = {};
  accelOptions.buildFlags = OPTIX_BUILD_FLAG_NONE;
  accelOptions.operation  = OPTIX_BUILD_OPERATION_BUILD;

  OptixAccelBufferSizes sizes;
  OPTIX_CHECK( optixAccelComputeMemoryUsage(context, &accelOptions, &buildInput, 1, &sizes) );

  CUdeviceptr d_temp, d_as_output, d_output;
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_temp),   sizes.tempSizeInBytes) );   CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_as_output), sizes.outputSizeInBytes) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_output), width * height * sizeof(float4)) ); CUDA_CHECK_HERE();

  OptixTraversableHandle asHandle;
  OPTIX_CHECK( optixAccelBuild(context, stream, &accelOptions, &buildInput, 1,
      d_temp, sizes.tempSizeInBytes,
      d_as_output, sizes.outputSizeInBytes,
      &asHandle, nullptr, 0) );

  CUDA_CHECK( cudaStreamSynchronize(stream) );
  CUDA_CHECK( cudaFree(reinterpret_cast<void*>(d_temp)) );

  // Set up shader binding table
  struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) RaygenRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
  };

  struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) MissRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    float3 background_color = { 0.5f, 0.7f, 1.0f };
  };

  struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) HitRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    float3 color        = { 1.0f, 0.0f, 1.0f };
    float roughness     = 0.5f;
    float metallic      = 0.0f;
    float transmission  = 0.0f;
    float emission      = 0.0f;
  };

  RaygenRecord raygenRecord;
  OPTIX_CHECK( optixSbtRecordPackHeader(raygenGroup, &raygenRecord) );

  MissRecord missRecord;
  OPTIX_CHECK( optixSbtRecordPackHeader(missGroup, &missRecord) );

  HitRecord hitRecord;
  OPTIX_CHECK( optixSbtRecordPackHeader(hitGroup, &hitRecord) );

  CUdeviceptr d_raygen, d_miss, d_hit;
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_raygen), sizeof(RaygenRecord)) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_miss), sizeof(MissRecord)) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_hit), sizeof(HitRecord)) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_raygen), &raygenRecord, sizeof(RaygenRecord), cudaMemcpyHostToDevice) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_miss), &missRecord, sizeof(MissRecord), cudaMemcpyHostToDevice) ); CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_hit), &hitRecord, sizeof(HitRecord), cudaMemcpyHostToDevice) ); CUDA_CHECK_HERE();

  OptixShaderBindingTable sbt = {};
  sbt.raygenRecord                = d_raygen;
  sbt.missRecordBase              = d_miss;
  sbt.missRecordStrideInBytes     = sizeof(MissRecord);
  sbt.missRecordCount             = 1;
  sbt.hitgroupRecordBase          = d_hit;
  sbt.hitgroupRecordStrideInBytes = sizeof(HitRecord);
  sbt.hitgroupRecordCount         = 1;

  CUDA_CHECK( cudaStreamSynchronize(stream) );
  CUDA_CHECK( cudaDeviceSynchronize() );

  return OptixState{
    context,
    stream,
    module,
    raygenGroup,
    missGroup,
    hitGroup,
    pipeline,
    asHandle,
    sbt,
    d_output,
    d_as_output,
    d_verts,
    d_indices
  };
}

} // namespace ox
