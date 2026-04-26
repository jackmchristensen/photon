#include <optix.h>
#include <optix_device.h>
#include <curand_kernel.h>

#include "optix_types.h"
#include "sutil/vec_math.h"
#include "optix_params.hpp"

__constant__ Params params;

__host__ __device__ float schlick(float cosine, float ior) {
  float r0 = (1.0f - ior) / (1.0f + ior);
  r0 = r0*r0;
  return r0 + (1.0f-r0) * pow(1.0f-cosine, 5.0f);
}

extern "C" __global__ void __raygen__rg() {
  uint3 idx = optixGetLaunchIndex();

  float aspect = (float)params.width / (float)params.height;
  float u = ((idx.x + 0.5f) / params.width * 2.0f - 1.0f) * aspect;
  float v = (idx.y + 0.5f) / params.height * 2.0f - 1.0f;

  float3 origin = make_float3(params.cam_pos.x, params.cam_pos.y, params.cam_pos.z);
  float3 direction = normalize(
    make_float3(params.cam_dir.x, params.cam_dir.y, params.cam_dir.z)
    + u * make_float3(params.cam_right.x, params.cam_right.y, params.cam_right.z)
    - v * make_float3(params.cam_up.x,    params.cam_up.y,    params.cam_up.z)
  );

  unsigned int p_red    = __float_as_uint(1.0f);
  unsigned int p_green  = __float_as_uint(0.0f);
  unsigned int p_blue   = __float_as_uint(1.0f);

  optixTrace(params.handle,
            origin, direction,
            0.001f, 1e16f,
            0.0f,
            OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_NONE,
            0, 1, 0,
            p_red, p_green, p_blue);

  float r = __uint_as_float(p_red);
  float g = __uint_as_float(p_green);
  float b = __uint_as_float(p_blue);
  params.output[idx.y * params.width + idx.x] = make_float4(r, g, b, 1.0f);
}

extern "C" __global__ void __miss__m() {
  float3 direction = normalize(optixGetWorldRayDirection());
  float t = 0.5f * (direction.y + 1.0f);

  float3 sky_color = (1.0f-t)*make_float3(1.0f, 1.0f, 1.0f) + t*make_float3(0.5f, 0.7f, 1.0f);

  optixSetPayload_0(__float_as_uint(sky_color.x));
  optixSetPayload_1(__float_as_uint(sky_color.y));
  optixSetPayload_2(__float_as_uint(sky_color.z));
}

extern "C" __global__ void __closesthit__ch() {
  const HitGroupData* data = (const HitGroupData*)optixGetSbtDataPointer();

  float2 bary = optixGetTriangleBarycentrics();
  const int prim_idx = optixGetPrimitiveIndex();

  const float3 ray_dir         = optixGetWorldRayDirection();
  const uint3 idx = data->indices[prim_idx];

  const float3 v0   = make_float3( data->vertices[ idx.x ] );
  const float3 v1   = make_float3( data->vertices[ idx.y ] );
  const float3 v2   = make_float3( data->vertices[ idx.z ] );
  const float3 N_0  = normalize( cross( v1-v0, v2-v0 ) );

  unsigned int seed = prim_idx;
  curandState s;

  curand_init(seed, 0, 0, &s);
  float r = curand_uniform(&s);
  float g = curand_uniform(&s);
  float b = curand_uniform(&s);

  optixSetPayload_0(__float_as_uint(N_0.x));
  optixSetPayload_1(__float_as_uint(N_0.y));
  optixSetPayload_2(__float_as_uint(N_0.z));
}
