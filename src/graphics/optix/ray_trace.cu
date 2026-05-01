#include <optix.h>
#include <optix_device.h>
#include <curand_kernel.h>

#include "optix_types.h"
#include "sutil/vec_math.h"
#include "optix_params.hpp"

__constant__ Params params;
__constant__ float PI = 3.141592653589793f;
__constant__ float EPS = 0.00001f;

__device__ uint32_t pcg(uint32_t& state) {
  state = state * 747796405u + (2891336452u | 1u);
  uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

__device__ float rand(uint32_t& state) {
  return (float)pcg(state) / (float)0xFFFFFFFFu;
}

// Returns the fraction of light reflected at a surface.
// F0 is the reflectance at normal incidence. At grazing angles (cos_theta->0),
// reflectance approaces 1 regardless of F0.
__device__ float3 schlick_fresnel(const float3& f0, float cos_theta) {
  const float t = 1.0f - cos_theta;
  const float t5 = t*t*t*t*t;
  return f0 + (make_float3(1.0f) - f0) * t5;
}

// Builds tangent and bitangent from a normal
// Transforms locally sampled directions into world space
// Apparently, there's a better way to do this from Pixar, but this seems to be
// working alright.
// Pixar's revised Frisvad method (Duff et al. 2017)
__device__ void make_orthonormal_basis(const float3& N, float3& T, float3& B) {
  float3 helper = abs(N.y) < 0.999f ? make_float3(0.0f, 1.0f, 0.0f)
                                      : make_float3(1.0f, 0.0f, 0.0f);

  T = normalize(helper - dot(helper, N) * N);
  B = cross(N, T);
}

// Samples a microfacet normal or halfway vector, H, from the GGX normal distibution.
// Rather than picking a random vector on the hemisphere around the normal, this
// function picks a random microfacet that, depending on the roughness value, is
// closer or farther away from the normal.
// This halfway vector is then used for reflecting the incoming ray to simulate
// microfacets along the surface.
//
// Now using the visible normal distribution (vndf) instead of the ndf sampling
// version. VNDF only gets microfacets visible to the camera. The NDF version
// should work, but I was getting pretty bad distortion, and this seems to have
// fixed that.
// "Sampling the GGX Distribution of Visible Normals" (Heitz 2018)
// Added comments from the paper to explain what's happening since I don't
// understand any of the math. But hey, it works.
__device__ float3 ggx_sample_vndf(float3 N, float3 V, float roughness, uint32_t& s) {
    const float a = max(roughness * roughness, EPS);

    float3 T, B;
    make_orthonormal_basis(N, T, B);

    float3 Vl = make_float3(dot(V, T), dot(V, B), dot(V, N));

    // Transforming the view direction to the hemisphere configuration
    float3 Vh = normalize(make_float3(a * Vl.x, a * Vl.y, Vl.z));

    // Orthonormal basis (with special case if cross product is zero)
    float3 T1 = (Vh.z < 0.99999f)
        ? normalize(cross(make_float3(0, 0, 1), Vh))
        : make_float3(1, 0, 0);
    float3 T2 = cross(Vh, T1);

    // Parameterization of the projected area
    const float r1 = rand(s);
    const float r2 = rand(s);
    const float r  = sqrt(r1);
    const float phi = 2.0f * PI * r2;
    const float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    const float s_  = 0.5f * (1.0f + Vh.z);
    t2 = (1.0f - s_) * sqrt(1.0f - t1*t1) + s_ * t2;

    // Reprojection onto hemisphere
    float3 Nh = t1*T1 + t2*T2 + sqrt(max(0.0f, 1.0f - t1*t1 - t2*t2))*Vh;

    // Transforming the normal back to the ellipsoid configuration
    float3 Hl = normalize(make_float3(a * Nh.x, a * Nh.y, max(0.0f, Nh.z)));

    return normalize(T * Hl.x + B * Hl.y + N * Hl.z);
}

extern "C" __global__ void __raygen__rg() {
  uint3 idx = optixGetLaunchIndex();

  float aspect = (float)params.width / (float)params.height;
  float u = ((idx.x + 0.5f) / params.width * 2.0f - 1.0f);
  float v = (idx.y + 0.5f) / params.height * 2.0f - 1.0f;

  float half_height = tan(((params.fov*PI) / 180.0f) * 0.5f);
  float half_width  = half_height * aspect;

  float3 origin = make_float3(params.cam_pos.x, params.cam_pos.y, params.cam_pos.z);
  float3 direction = normalize(
    make_float3(params.cam_dir.x, params.cam_dir.y, params.cam_dir.z)
    + (u*half_width) * make_float3(params.cam_right.x, params.cam_right.y, params.cam_right.z)
    - (v*half_height) * make_float3(params.cam_up.x,    params.cam_up.y,    params.cam_up.z)
  );

  unsigned int p_hit            = 1;
  unsigned int p_hit_emitter    = 0;

  unsigned int p_r      = __float_as_uint(1.0f);
  unsigned int p_g      = __float_as_uint(0.0f);
  unsigned int p_b      = __float_as_uint(1.0f);

  unsigned int p_nx     = __float_as_uint(0.0f);
  unsigned int p_ny     = __float_as_uint(0.0f);
  unsigned int p_nz     = __float_as_uint(0.0f);

  unsigned int p_posx   = __float_as_uint(0.0f);
  unsigned int p_posy   = __float_as_uint(0.0f);
  unsigned int p_posz   = __float_as_uint(0.0f);

  unsigned int p_bx     = __float_as_uint(0.0f);
  unsigned int p_by     = __float_as_uint(0.0f);
  unsigned int p_bz     = __float_as_uint(0.0f);

  unsigned int p_ex     = __float_as_uint(0.0f);
  unsigned int p_ey     = __float_as_uint(0.0f);
  unsigned int p_ez     = __float_as_uint(0.0f);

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
              p_hit, p_hit_emitter,
              p_r, p_g, p_b,
              p_nx, p_ny, p_nz,
              p_posx, p_posy, p_posz,
              p_bx, p_by, p_bz,
              p_ex, p_ey, p_ez);

    float3 hit_color  = make_float3(
        __uint_as_float(p_r),
        __uint_as_float(p_g),
        __uint_as_float(p_b));
    float3 hit_normal = make_float3(
        __uint_as_float(p_nx),
        __uint_as_float(p_ny),
        __uint_as_float(p_nz));
    float3 emission_color  = make_float3(
        __uint_as_float(p_ex),
        __uint_as_float(p_ey),
        __uint_as_float(p_ez));

    if (p_hit == 0u) {
      color += attenuation * hit_color;
      break;
    }
    if (p_hit_emitter == 1u) {
      color += attenuation * emission_color;
      break;
    }

    attenuation *= hit_color;

    origin            = make_float3(
        __uint_as_float(p_posx),
        __uint_as_float(p_posy),
        __uint_as_float(p_posz)) + 1e-3f * hit_normal;
    direction         = make_float3(
        __uint_as_float(p_bx),
        __uint_as_float(p_by),
        __uint_as_float(p_bz));
  }

  float weight = 1.0f / float(params.frame_count + 1u);
  color = (1.0f - weight)*make_float3(params.output[idx.y * params.width + idx.x]) + weight*color;

  float r = __uint_as_float(p_nx);
  float g = __uint_as_float(p_ny);
  float b = __uint_as_float(p_nz);
  float3 N = make_float3(r, g, b);
  params.output[idx.y * params.width + idx.x] = make_float4(color, 1.0f);
}

// Returns backgorund or sky color
// Sky color is a gradient between two colors along the y-axis
extern "C" __global__ void __miss__m() {
  const MissData* data = (const MissData*)optixGetSbtDataPointer();

  // const float3 direction = normalize(optixGetWorldRayDirection());
  // const float t = 0.5f * (direction.y + 1.0f);
  //
  // const float3 ground_color = make_float3(1.0f);
  // const float3 sky_color    = data->bg_color;
  //
  // const float3 background_color = (1.0f-t)*ground_color + t*sky_color;
  const float3 background_color = make_float3(0.0f);

  optixSetPayload_0(0u); // Flag miss

  optixSetPayload_2(__float_as_uint(background_color.x));
  optixSetPayload_3(__float_as_uint(background_color.y));
  optixSetPayload_4(__float_as_uint(background_color.z));
}

// Uses Cook-Torrance BRDF
// Returns diffuse color, new ray position, new ray direction, and surface normal
//
// Resources on Cook-Torrance and importance sampling:
// https://boksajak.github.io/files/CrashCourseBRDF.pdf
// https://graphicscompendium.com/gamedev/15-pbr
// schuttejoe.github.io/post/ggximportancesamplingpart1/
extern "C" __global__ void __closesthit__ch() {
  const HitGroupData* data = (const HitGroupData*)optixGetSbtDataPointer();

  unsigned int is_hit = 1u;
  unsigned int is_hit_emitter = 0u;
  float3 f_emission = data->emission_color;

  const float2 bary     = optixGetTriangleBarycentrics();
  const float3 ray_dir  = optixGetWorldRayDirection();
  const float3 ray_pos  = optixGetWorldRayOrigin();
  const int prim_idx    = optixGetPrimitiveIndex();
  const uint3 idx       = optixGetLaunchIndex();

  const float t = optixGetRayTmax();
  const float3 hit_pos = ray_pos + t * ray_dir;

  unsigned int seed = idx.x + params.width * idx.y;
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  seed += params.frame_count + 2654435761u;

  // Read normal from object data.
  const uint3 n_idx = data->normal_indices[prim_idx];
  const float3 n0 = data->normals[n_idx.x];
  const float3 n1 = data->normals[n_idx.y];
  const float3 n2 = data->normals[n_idx.z];
  const float3 N = normalize( (1.0f - bary.x - bary.y)*n0 + bary.x*n1 + bary.y*n2 );

  const float3 V = -ray_dir;
  const float NdotV = dot(N, V);

  // Sample microfacet normal H (halfway vector) from the GGX distribution.
  const float3 H = normalize(ggx_sample_vndf(N, V, data->roughness, seed));

  float3 T, B;
  make_orthonormal_basis(N, T, B);

  // NOTE: F0 for metallic materials should just be the albedo/diffuse_color, but
  // for some reason I need to multiply it by 0.05 to get it to look right. I
  // assume I'm messing up energy conservation somewhere, but this works for now.
  const float3 F0_dialectric = make_float3(pow(data->ior - 1.0f, 2) / pow(data->ior + 1.0f, 2));
  const float3 F0 = lerp(F0_dialectric, data->diffuse_color*0.05f, data->metallic);
  const float3 F_approx = schlick_fresnel(F0, NdotV);

  // Lobe selection probability biased towards spuclar to reduce noise.
  // Dividing each lobe's weight by its selection probability keeps the estimate unbiased.
  float specular_weight = 0.5f * (F_approx.x + F_approx.y + F_approx.z) / 3.0f;
  specular_weight = clamp(specular_weight + 0.1f, 0.1f, 0.9f);
  const float specular_prob = (1.0f-data->metallic)*specular_weight + data->metallic;
  const float rand_lobe = rand(seed);

  float3 bounce_ray;
  float3 lobe_weight;

  if (rand_lobe < specular_prob) {
    // ------ Specular lobe ------

    // Reflect V around sampled microfacet normal rather than surface normal.
    bounce_ray = reflect(-V, H);

    if (dot(bounce_ray, N) <= 0.0f) {
      // Microfacet normal was oriented such that the reflection goes below the
      // surface. Terminate the path with zero contribution.
      is_hit = 0;
      is_hit_emitter = 0;

      optixSetPayload_0(is_hit);
      optixSetPayload_1(is_hit_emitter);

      optixSetPayload_2(__float_as_uint(0.0f));
      optixSetPayload_3(__float_as_uint(0.0f));
      optixSetPayload_4(__float_as_uint(0.0f));

      optixSetPayload_5(__float_as_uint(N.x));
      optixSetPayload_6(__float_as_uint(N.y));
      optixSetPayload_7(__float_as_uint(N.z));

      optixSetPayload_8(__float_as_uint(hit_pos.x));
      optixSetPayload_9(__float_as_uint(hit_pos.y));
      optixSetPayload_10(__float_as_uint(hit_pos.z));

      optixSetPayload_11(__float_as_uint(bounce_ray.x));
      optixSetPayload_12(__float_as_uint(bounce_ray.y));
      optixSetPayload_13(__float_as_uint(bounce_ray.z));

      optixSetPayload_14(__float_as_uint(f_emission.x));
      optixSetPayload_15(__float_as_uint(f_emission.y));
      optixSetPayload_16(__float_as_uint(f_emission.z));

      return;
    }

    const float NdotH = max(dot(N, H), 0.0f);
    const float VdotH = max(dot(V, H), 0.0f);
    const float NdotL = max(dot(N, bounce_ray), EPS);

    const float3 F = schlick_fresnel(F0, VdotH);

    // Smith GGX geometry term which accounts for microfacet self-shadowing.
    const float a = data->roughness * data->roughness;
    const auto G1 = [&](float NdotX) {
      float k = a / 2.0f;
      return NdotX / (NdotX * (1.0f - k) + k);
    };
    const float G = G1(NdotV) * G1(NdotL);

    // Due to being a ray traced renderer rather than a rasterized one, a value
    // of probability density function (pdf) is used. Becuase of that, the final
    // weight can be simplified.
    // Original: D*G*F / (4*NdotV*NdotL)
    // Ray traced: (D*G*F / (4*NdotV*NdotL)) * NdotL / pdf
    // where the reflection pdf = D*NdotH / (4*VdotH)
    lobe_weight = (F * G * VdotH) / (NdotH * NdotV);
    lobe_weight /= specular_weight;
  } else {
    // ------ Diffuse lobe ------

    // Below is a shortcut for cosine weighted sampling. I tried the proper way,
    // but no matter what, I had bad aratifacts or distortion. This seems
    // to work great!
    // This shortcut was mentioned at the bottom of this article:
    // https://pema.dev/obsidian/math/light-transport/cosine-weighted-sampling.html
    // It's also in the "Ray Tracing in One Weekend" book, but the above article
    // goes into cosine weighted sampling a bit more.
    float3 rand_vec = make_float3(rand(seed) * 2.0f - 1.0f,
        rand(seed) * 2.0f - 1.0f,
        rand(seed) * 2.0f - 1.0f);
    bounce_ray = normalize(N + rand_vec);

    const float NdotL = max(dot(N, bounce_ray), EPS);
    const float3 F = schlick_fresnel(F0, NdotL);

    // Lambertian BRDF = (albedo / PI) * (1-F) * NdotL / pdf
    // Where diffuse pdf of cosine sampling = NdotL / PI.
    // NOTE: For some reason, when including the pdf in the weight funciton below,
    // the render is really blown out. When ignoring the pdf, the render looks
    // correct. Therefore I'm just going to leave off the pdf value, but I'm
    // leaving this comment just in case in the future I need to put it back.
    // Also, including NdotL (cos(theta)) makes the render look a bit dark.
    // That may be correct, but I like the look of this function, so I'm going
    // to keep it like this.
    lobe_weight = (data->diffuse_color / PI) * (make_float3(1.0f) - F);
    lobe_weight /= (1.0f - specular_weight);
  }

  float3 f_diffuse = lobe_weight;

  if (data->emission_color.x > 0.0f || data->emission_color.y > 0.0f || data->emission_color.z > 0.0f) {
    is_hit_emitter = 1u;
  }

  optixSetPayload_0(is_hit); // Flag hit
  optixSetPayload_1(is_hit_emitter); // Flag hit

  optixSetPayload_2(__float_as_uint(f_diffuse.x));
  optixSetPayload_3(__float_as_uint(f_diffuse.y));
  optixSetPayload_4(__float_as_uint(f_diffuse.z));

  optixSetPayload_5(__float_as_uint(N.x));
  optixSetPayload_6(__float_as_uint(N.y));
  optixSetPayload_7(__float_as_uint(N.z));

  optixSetPayload_8(__float_as_uint(hit_pos.x));
  optixSetPayload_9(__float_as_uint(hit_pos.y));
  optixSetPayload_10(__float_as_uint(hit_pos.z));

  optixSetPayload_11(__float_as_uint(bounce_ray.x));
  optixSetPayload_12(__float_as_uint(bounce_ray.y));
  optixSetPayload_13(__float_as_uint(bounce_ray.z));

  optixSetPayload_14(__float_as_uint(f_emission.x));
  optixSetPayload_15(__float_as_uint(f_emission.y));
  optixSetPayload_16(__float_as_uint(f_emission.z));
}
