#include <optix.h>
#include <optix_device.h>
#include <curand_kernel.h>

#include "sutil/vec_math.h"
#include "optix_params.hpp"

__constant__ Params params;

// __host__ __device__ float schlick() {
//   return 0.0f;
// }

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
  unsigned int p0, p1, p2;

  optixTrace(params.handle,
            origin, direction,
            0.001f, 1e16f,
            0.0f,
            OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_NONE,
            0, 1, 0,
            p0, p1, p2);

  float r = __uint_as_float(p0);
  float g = __uint_as_float(p1);
  float b = __uint_as_float(p2);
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
  float2 bary = optixGetTriangleBarycentrics();
  int primIdx = optixGetPrimitiveIndex();

  unsigned int seed = primIdx;
  curandState s;

  curand_init(seed, 0, 0, &s);
  float r = curand_uniform(&s);
  float g = curand_uniform(&s);
  float b = curand_uniform(&s);

  optixSetPayload_0(__float_as_uint(r));
  optixSetPayload_1(__float_as_uint(g));
  optixSetPayload_2(__float_as_uint(1.0f));
}
