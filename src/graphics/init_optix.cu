#include "init_optix.hpp"

#include "optix_types.h"
#include "optix_utils.hpp"
#include "sutil/vec_math.h"

#include <string>
#include <fstream>
#include <iostream>

std::string readFile(const char* path) {
  std::fstream in { path };
  return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

namespace ox {

void create_context(TracerState& state) {
  // Initialize CUDA
  CUDA_CHECK( cudaFree( 0 ) );

  OptixDeviceContext context;
  CUcontext          cu_ctx = 0;  // zero means take the current context
  OPTIX_CHECK( optixInit() );
  OptixDeviceContextOptions options = {};
#ifndef NDEBUG
  options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
  options.logCallbackFunction = [](unsigned int level, const char* tag, const char* msg, void*) {
    std::cerr << "[OptiX][" << tag << "] " << msg << "\n";
  };
  options.logCallbackLevel = 3;
#endif
  OPTIX_CHECK( optixDeviceContextCreate( cu_ctx, &options, &context ) );

  state.context = context;
}

void create_sbt(OptixState& state) {
  CUdeviceptr d_raygen_record;
  const size_t raygen_record_size = sizeof( RaygenRecord );
  CUDA_CHECK( cudaMalloc( reinterpret_cast<void**>( &d_raygen_record ), raygen_record_size ) );

  RaygenRecord rg_sbt = {};
  OPTIX_CHECK( optixSbtRecordPackHeader( state.raygenGroup, &rg_sbt ) );

  CUDA_CHECK( cudaMemcpy(
              reinterpret_cast<void*>( d_raygen_record ),
              &rg_sbt,
              raygen_record_size,
              cudaMemcpyHostToDevice
              ) );

  CUdeviceptr  d_miss_records;
  const size_t miss_record_size = sizeof( MissRecord );
  CUDA_CHECK( cudaMalloc( reinterpret_cast<void**>( &d_miss_records ), miss_record_size ) );

  MissRecord ms_sbt[1];
  OPTIX_CHECK( optixSbtRecordPackHeader( state.missGroup,  &ms_sbt[0] ) );
  ms_sbt[0].data.bg_color = make_float4( 0.0f );

  CUDA_CHECK( cudaMemcpy(
              reinterpret_cast<void*>( d_miss_records ),
              ms_sbt,
              miss_record_size,
              cudaMemcpyHostToDevice
              ) );
 
  CUdeviceptr  d_hitgroup_records;
  const size_t hitgroup_record_size = sizeof( HitGroupRecord );
  CUDA_CHECK( cudaMalloc(
              reinterpret_cast<void**>( &d_hitgroup_records ),
              hitgroup_record_size
              ) );

  HitGroupRecord hitgroup_records;
  OPTIX_CHECK( optixSbtRecordPackHeader( state.hitGroup, &hitgroup_records ) );
  hitgroup_records.data.emission_color = make_float3(0.0f, 0.0f, 0.0f);
  hitgroup_records.data.diffuse_color  = make_float3(1.0f, 0.5f, 0.5f);
  hitgroup_records.data.vertices       = reinterpret_cast<float4*>( state.d_verts );
  hitgroup_records.data.indices        = reinterpret_cast<uint3*>( state.d_indices );

  CUDA_CHECK( cudaMemcpy(
              reinterpret_cast<void*>( d_hitgroup_records ),
              &hitgroup_records,
              hitgroup_record_size,
              cudaMemcpyHostToDevice
              ) );

  state.sbt.raygenRecord                = d_raygen_record;
  state.sbt.missRecordBase              = d_miss_records;
  state.sbt.missRecordStrideInBytes     = static_cast<uint32_t>( miss_record_size );
  state.sbt.missRecordCount             = 1;
  state.sbt.hitgroupRecordBase          = d_hitgroup_records;
  state.sbt.hitgroupRecordStrideInBytes = static_cast<uint32_t>( hitgroup_record_size );
  state.sbt.hitgroupRecordCount         = 1;
}

OptixState init_optix(std::vector<float4> vertices, std::vector<uint3> indices, int width, int height) {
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
  options.logCallbackLevel = 4;
#endif
  OPTIX_CHECK( optixDeviceContextCreate(cuCtx, &options, &context) );

  // Pass .cu file where ray tracing functions are written to OptiX
  std::string ptx = readFile(SHADER_DIR "/ray_trace.ptx");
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
  linkOptions.maxTraceDepth = 12; // bounce count

  OPTIX_CHECK_LOG( optixPipelineCreate(context, &pipelineOptions, &linkOptions, groups, 3, log, &logSize, &pipeline) );

  OPTIX_CHECK( optixPipelineSetStackSize(pipeline, 2 * 1024, 2 * 1024, 2 * 1024, 1) );

  CUdeviceptr d_verts;
  CUdeviceptr d_indices;
  size_t vert_size = sizeof(float4) * vertices.size();
  size_t inds_size = sizeof(uint3)  * indices.size();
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
  buildInput.triangleArray.vertexStrideInBytes = sizeof(float4);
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

  CUdeviceptr d_temp, d_as_output;
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_temp),   sizes.tempSizeInBytes) );   CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_as_output), sizes.outputSizeInBytes) ); CUDA_CHECK_HERE();

  OptixTraversableHandle asHandle;
  OPTIX_CHECK( optixAccelBuild(context, stream, &accelOptions, &buildInput, 1,
      d_temp, sizes.tempSizeInBytes,
      d_as_output, sizes.outputSizeInBytes,
      &asHandle, nullptr, 0) );

  CUDA_CHECK( cudaStreamSynchronize(stream) );
  CUDA_CHECK( cudaFree(reinterpret_cast<void*>(d_temp)) );

  OptixState state = {};
  state.raygenGroup = raygenGroup;
  state.missGroup   = missGroup;
  state.hitGroup    = hitGroup;
  state.d_verts     = d_verts;
  state.d_indices   = d_indices;
  create_sbt(state);

  CUDA_CHECK( cudaStreamSynchronize(stream) );
  CUDA_CHECK( cudaDeviceSynchronize() );
 
  CUdeviceptr d_output;
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_output), width * height * sizeof(float4)) ); CUDA_CHECK_HERE();

  return OptixState{
    context,
    stream,
    module,
    raygenGroup,
    missGroup,
    hitGroup,
    pipeline,
    asHandle,
    state.sbt,
    d_output,
    d_as_output,
    d_verts,
    d_indices,
  };
}

} // namespace ox
