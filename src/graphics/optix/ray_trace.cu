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

__host__ __device__ float3 ggx_sample(float3 N, float roughness, curandState s) {
  float a = roughness*roughness;
  float r1 = curand_uniform(&s);
  float r2 = curand_uniform(&s);
  float theta = atan(a * sqrt(r1) / sqrt(1.0f - r1));
  float phi = 2.0f * 3.141592653f * r2;

  float3 up = abs(N.z) < 0.999 ? make_float3(0.0f, 0.0f, 1.0f) : make_float3(1.0f, 0.0f, 0.0f);
  float3 T = normalize(cross(up, N));
  float3 B = cross(N, T);

  return normalize(T * sin(theta)*cos(phi) + B * sin(theta)*sin(phi) + N * cos(theta));
}

__host__ __device__ float3 on_hemisphere(float3 N, curandState s) {
  float3 v;
  float lensq;
  uint max_iter = 32;
  do {
    v = make_float3(curand_uniform(&s), curand_uniform(&s), curand_uniform(&s)) * 2.0f - 1.0f;
    lensq = dot(v, v);
  } while ((lensq < 0.0001 || lensq >= 1.0f) && --max_iter > 0);

  v = normalize(v);
  return dot(v, N) > 0.0f ? v : -v;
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

  unsigned int p_hit    = 0;

  unsigned int p_r      = __float_as_uint(1.0f);
  unsigned int p_g      = __float_as_uint(0.0f);
  unsigned int p_b      = __float_as_uint(1.0f);

  unsigned int p_nx     = __float_as_uint(0.0f);
  unsigned int p_ny     = __float_as_uint(0.0f);
  unsigned int p_nz     = __float_as_uint(0.0f);

  unsigned int p_posx   = __float_as_uint(0.0f);
  unsigned int p_posy   = __float_as_uint(0.0f);
  unsigned int p_posz   = __float_as_uint(0.0f);

  float3 color        = make_float3(0.0f);
  float3 attenuation  = make_float3(1.0f);

  for (int i = 0; i < 12; i++) {
    optixTrace(params.handle,
              origin, direction,
              0.001f, 1e16f,
              0.0f,
              OptixVisibilityMask(255),
              OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES,
              0, 1, 0,
              p_hit, p_r, p_g, p_b, p_nx, p_ny, p_nz, p_posx, p_posy, p_posz);

    if (!p_hit) {
      color += attenuation * make_float3(__uint_as_float(p_r), __uint_as_float(p_g), __uint_as_float(p_b));
      break;
    }

    float3 hit_color  = make_float3(
        __uint_as_float(p_r),
        __uint_as_float(p_g),
        __uint_as_float(p_b));
    float3 hit_normal = make_float3(
        __uint_as_float(p_nx),
        __uint_as_float(p_ny),
        __uint_as_float(p_nz));
    origin            = make_float3(
        __uint_as_float(p_posx),
        __uint_as_float(p_posy),
        __uint_as_float(p_posz)) + 1e-3f * hit_normal;
    direction         = make_float3(
        __uint_as_float(p_nx),
        __uint_as_float(p_ny),
        __uint_as_float(p_nz));

    float cos_theta = max(dot(hit_normal, direction), 0.0f);

    attenuation *= hit_color * cos_theta;
  }

  float weight = 1.0f / float(params.frame_count + 1u);
  color = (1.0f - weight)*make_float3(params.output[idx.y * params.width + idx.x]) + weight*color;

  float r = __uint_as_float(p_r);
  float g = __uint_as_float(p_g);
  float b = __uint_as_float(p_b);
  params.output[idx.y * params.width + idx.x] = make_float4(color, 1.0f);
}

extern "C" __global__ void __miss__m() {
  const MissData* data = (const MissData*)optixGetSbtDataPointer();

  const float3 direction = normalize(optixGetWorldRayDirection());
  const float t = 0.5f * (direction.y + 1.0f);

  const float3 ground_color = make_float3(1.0f);
  const float3 sky_color    = data->bg_color;

  // const float3 background_color = (1.0f-t)*ground_color + t*sky_color;
  const float3 background_color = make_float3(0.0f);

  optixSetPayload_0(0u); // Flag miss

  optixSetPayload_1(__float_as_uint(background_color.x));
  optixSetPayload_2(__float_as_uint(background_color.y));
  optixSetPayload_3(__float_as_uint(background_color.z));
}

extern "C" __global__ void __closesthit__ch() {
  const HitGroupData* data = (const HitGroupData*)optixGetSbtDataPointer();

  const float2 bary     = optixGetTriangleBarycentrics();
  const float3 ray_dir  = optixGetWorldRayDirection();
  const float3 ray_pos  = optixGetWorldRayOrigin();
  const int prim_idx    = optixGetPrimitiveIndex();
  const uint3 idx      = optixGetLaunchIndex();

  unsigned int seed = idx.x * 1973 + idx.y * 9277 + params.frame_count * 26699;
  curandState s;
  curand_init(seed, 0, 0, &s);

  const uint3 n_idx = data->normal_indices[prim_idx];
  const float3 n0 = data->normals[n_idx.x];
  const float3 n1 = data->normals[n_idx.y];
  const float3 n2 = data->normals[n_idx.z];
  const float3 N = normalize( (1.0f - bary.x - bary.y)*n0 + bary.x*n1 + bary.y*n2 );

  const float3 H = ggx_sample(N, data->roughness, s);
  const float3 bounce_ray = reflect(ray_dir, H);

  const float3 dif_bounce_ray = on_hemisphere(N, s);

  const float t = optixGetRayTmax();
  const float3 hit_pos = ray_pos + t * ray_dir;

  float3 color = data->diffuse_color;
  unsigned int is_hit = 1u;

  if (data->emission_color.x > 0.0f || data->emission_color.y > 0.0f || data->emission_color.z > 0.0f) {
    is_hit = 0u;
    color = data->emission_color;
  }

  optixSetPayload_0(is_hit); // Flag hit

  optixSetPayload_1(__float_as_uint(color.x));
  optixSetPayload_2(__float_as_uint(color.y));
  optixSetPayload_3(__float_as_uint(color.z));

  optixSetPayload_4(__float_as_uint(dif_bounce_ray.x));
  optixSetPayload_5(__float_as_uint(dif_bounce_ray.y));
  optixSetPayload_6(__float_as_uint(dif_bounce_ray.z));

  optixSetPayload_7(__float_as_uint(hit_pos.x));
  optixSetPayload_8(__float_as_uint(hit_pos.y));
  optixSetPayload_9(__float_as_uint(hit_pos.z));
}
