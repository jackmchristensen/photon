#include "graphics/optix_params.hpp"
#include "init_optix.hpp"

#include "optix_types.h"
#include "optix_utils.hpp"

#include <string>
#include <fstream>
#include <iostream>
#include <numeric>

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

// Based off the optixPathTracer example in the examples directory
// in the Optix SDK
void create_sbt(OptixState& state, size_t mesh_count) {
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
  ms_sbt[0].data.bg_color = make_float3( 0.5f, 0.7f, 1.0f );

  CUDA_CHECK( cudaMemcpy(
              reinterpret_cast<void*>( d_miss_records ),
              ms_sbt,
              miss_record_size,
              cudaMemcpyHostToDevice
              ) );
 
  CUdeviceptr d_hitgroup_records;
  const size_t hitgroup_record_size = sizeof( HitGroupRecord );

  std::vector<HitGroupRecord> hitgroup_records(mesh_count);

  for (int i = 0; i < mesh_count; i++) {
    OPTIX_CHECK( optixSbtRecordPackHeader( state.hitGroup, &hitgroup_records[i] ) );
    hitgroup_records[i].data.emission_color  = make_float3(0.0f, 0.0f, 0.0f);
    hitgroup_records[i].data.diffuse_color   = make_float3(1.0f, 0.5f, 0.5f);
    hitgroup_records[i].data.vertices        = reinterpret_cast<float4*>( state.d_vertices[i] );
    hitgroup_records[i].data.vertex_indices  = reinterpret_cast<uint3*>( state.d_vertex_indices[i] );
    hitgroup_records[i].data.normals         = reinterpret_cast<float3*>( state.d_normals[i] );
    hitgroup_records[i].data.normal_indices  = reinterpret_cast<uint3*>( state.d_normal_indices[i] );
  }

  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_hitgroup_records),
        hitgroup_records.size() * sizeof(HitGroupRecord)) );
  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>( d_hitgroup_records ),
              hitgroup_records.data(),
              hitgroup_records.size() * sizeof(HitGroupRecord),
              cudaMemcpyHostToDevice
              ) );

  state.sbt.raygenRecord                = d_raygen_record;
  state.sbt.missRecordBase              = d_miss_records;
  state.sbt.missRecordStrideInBytes     = static_cast<uint32_t>( miss_record_size );
  state.sbt.missRecordCount             = 1;
  state.sbt.hitgroupRecordBase          = d_hitgroup_records;
  state.sbt.hitgroupRecordStrideInBytes = static_cast<uint32_t>( hitgroup_record_size );
  state.sbt.hitgroupRecordCount         = hitgroup_records.size();
}

OptixState init_optix(const std::vector<prim::Mesh>& meshes, int width, int height) {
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

  size_t mesh_count = meshes.size();

  std::vector<CUdeviceptr> d_vertices(mesh_count);
  std::vector<CUdeviceptr> d_vertex_indices(mesh_count);
  std::vector<CUdeviceptr> d_normals(mesh_count);
  std::vector<CUdeviceptr> d_normal_indices(mesh_count);

  std::vector<OptixBuildInput> buildInputs(mesh_count);
  std::vector<uint32_t> flags(mesh_count, OPTIX_GEOMETRY_FLAG_NONE);

  OptixAccelBuildOptions accelOptions = {};
  accelOptions.buildFlags = OPTIX_BUILD_FLAG_NONE;
  accelOptions.operation  = OPTIX_BUILD_OPERATION_BUILD;

  std::vector<uint32_t> sbt_offsets(mesh_count);
  std::iota(sbt_offsets.begin(), sbt_offsets.end(), 0);
 
  CUdeviceptr d_sbt_offsets;
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_sbt_offsets), mesh_count*sizeof(uint32_t)) );
  CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_sbt_offsets), sbt_offsets.data(),
        mesh_count * sizeof(uint32_t), cudaMemcpyHostToDevice) );

  for (int i = 0; i < mesh_count; i++) {
    size_t vertex_size          = meshes[i].vertices.size()       * sizeof(float4);
    size_t vertex_indices_size  = meshes[i].vertex_indices.size() * sizeof(uint3);
    size_t normals_size         = meshes[i].normals.size()        * sizeof(float3);
    size_t normal_indices_size  = meshes[i].normal_indices.size() * sizeof(uint3);

    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_vertices[i]), vertex_size) );    CUDA_CHECK_HERE();
    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_vertex_indices[i]), vertex_indices_size) );    CUDA_CHECK_HERE();
    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_normals[i]), normals_size) );    CUDA_CHECK_HERE();
    CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_normal_indices[i]), normal_indices_size) );    CUDA_CHECK_HERE();

    CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_vertices[i]),       meshes[i].vertices.data(),
          vertex_size, cudaMemcpyHostToDevice) );
    CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_vertex_indices[i]), meshes[i].vertex_indices.data(),
          vertex_indices_size, cudaMemcpyHostToDevice) );
    CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_normals[i]),        meshes[i].normals.data(),
          normals_size, cudaMemcpyHostToDevice) );
    CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_normal_indices[i]), meshes[i].normal_indices.data(),
          normal_indices_size, cudaMemcpyHostToDevice) );

    buildInputs[i].type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    buildInputs[i].triangleArray.vertexBuffers = &d_vertices[i];
    buildInputs[i].triangleArray.numVertices = meshes[i].vertices.size();
    buildInputs[i].triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    buildInputs[i].triangleArray.vertexStrideInBytes = sizeof(float4);
    buildInputs[i].triangleArray.indexBuffer = d_vertex_indices[i];
    buildInputs[i].triangleArray.numIndexTriplets = meshes[i].vertex_indices.size();
    buildInputs[i].triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    buildInputs[i].triangleArray.indexStrideInBytes = sizeof(uint3);
    buildInputs[i].triangleArray.flags = &flags[i];
    buildInputs[i].triangleArray.numSbtRecords = 1;
    buildInputs[i].triangleArray.sbtIndexOffsetBuffer = d_sbt_offsets + i*sizeof(uint32_t);
    buildInputs[i].triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint32_t);
    buildInputs[i].triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint32_t);
  }

  OptixAccelBufferSizes totalSizes;
  OPTIX_CHECK( optixAccelComputeMemoryUsage(context, &accelOptions, buildInputs.data(), buildInputs.size(), &totalSizes) );

  CUdeviceptr d_temp, d_as_output;
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_temp), totalSizes.tempSizeInBytes) );   CUDA_CHECK_HERE();
  CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&d_as_output), totalSizes.outputSizeInBytes) ); CUDA_CHECK_HERE();

  OptixTraversableHandle asHandle;
  OPTIX_CHECK( optixAccelBuild(context, stream,
      &accelOptions, buildInputs.data(),
      buildInputs.size(), d_temp,
      totalSizes.tempSizeInBytes, d_as_output,
      totalSizes.outputSizeInBytes, &asHandle,
      nullptr, 0) );

  CUDA_CHECK( cudaStreamSynchronize(stream) );
  CUDA_CHECK( cudaFree(reinterpret_cast<void*>(d_temp)) );

  OptixState state = {};
  state.raygenGroup       = raygenGroup;
  state.missGroup         = missGroup;
  state.hitGroup          = hitGroup;
  state.d_vertices        = d_vertices;
  state.d_vertex_indices  = d_vertex_indices;
  state.d_normals         = d_normals;
  state.d_normal_indices  = d_normal_indices;
  create_sbt(state, mesh_count);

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
    d_vertices,
    d_vertex_indices,
    d_normals,
    d_normal_indices,
  };
}

} // namespace ox
