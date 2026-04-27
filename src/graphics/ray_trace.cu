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
  float u = ((idx.x + 0.5f) / params.width * 2.0f - 1.0f);
  float v = (idx.y + 0.5f) / params.height * 2.0f - 1.0f;

  const float PI = 3.141592653f;
  float half_height = tan(((params.fov*PI) / 180.0f) * 0.5f);
  float half_width  = half_height * aspect;

  float3 origin = make_float3(params.cam_pos.x, params.cam_pos.y, params.cam_pos.z);
  float3 direction = normalize(
    make_float3(params.cam_dir.x, params.cam_dir.y, params.cam_dir.z)
    + (u*half_width) * make_float3(params.cam_right.x, params.cam_right.y, params.cam_right.z)
    - (v*half_height) * make_float3(params.cam_up.x,    params.cam_up.y,    params.cam_up.z)
  );

  unsigned int p_red    = __float_as_uint(1.0f);
  unsigned int p_green  = __float_as_uint(0.0f);
  unsigned int p_blue   = __float_as_uint(1.0f);

  optixTrace(params.handle,
            origin, direction,
            0.001f, 1e16f,
            0.0f,
            OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES,
            0, 1, 0,
            p_red, p_green, p_blue);

  float r = __uint_as_float(p_red);
  float g = __uint_as_float(p_green);
  float b = __uint_as_float(p_blue);
  params.output[idx.y * params.width + idx.x] = make_float4(r, g, b, 1.0f);
}

extern "C" __global__ void __miss__m() {
  const MissData* data = (const MissData*)optixGetSbtDataPointer();

  float3 direction = normalize(optixGetWorldRayDirection());
  float t = 0.5f * (direction.y + 1.0f);

  float3 ground_color = make_float3(1.0f);
  float3 sky_color    = data->bg_color;

  float3 background_color = (1.0f-t)*ground_color + t*sky_color;

  optixSetPayload_0(__float_as_uint(background_color.x));
  optixSetPayload_1(__float_as_uint(background_color.y));
  optixSetPayload_2(__float_as_uint(background_color.z));
}

extern "C" __global__ void __closesthit__ch() {
  const HitGroupData* data = (const HitGroupData*)optixGetSbtDataPointer();

  float2 bary = optixGetTriangleBarycentrics();
  const int prim_idx = optixGetPrimitiveIndex();
  const uint3 n_idx = data->normal_indices[prim_idx];

  const float3 n0 = data->normals[n_idx.x];
  const float3 n1 = data->normals[n_idx.y];
  const float3 n2 = data->normals[n_idx.z];
  float3 N = normalize( (1.0f - bary.x - bary.y)*n0 + bary.x*n1 + bary.y*n2 );

  unsigned int seed = prim_idx;
  curandState s;

  curand_init(seed, 0, 0, &s);
  float r = curand_uniform(&s);
  float g = curand_uniform(&s);
  float b = curand_uniform(&s);

  optixSetPayload_0(__float_as_uint(N.x));
  optixSetPayload_1(__float_as_uint(N.y));
  optixSetPayload_2(__float_as_uint(N.z));
}
