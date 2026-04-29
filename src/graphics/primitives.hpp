// app/primitives.hpp
#pragma once
#include <glm/glm.hpp>
#include <cuda_runtime.h>
#include <vector_functions.h>

#include "materials.hpp"
#include "sutil/vec_math.h"

namespace prim {

struct Sphere {
  glm::vec3 position  = { 0.f, 0.f, 0.f };
  float radius        = 0.5f;
  mat::principled material;
};

struct SphereBuffer {
  int count;
  int _pad[3];
  Sphere spheres[];
};

struct Material {
  float3  diffuse_color   = make_float3(0.8f);
  float3  emission_color  = make_float3(0.0f);
  float   ior             = 1.5f;
  float   roughness       = 0.5f;
  float   metallic        = 0.0f;
  float   transmission    = 0.0f;
};

struct Mesh {
  std::vector<float4> vertices;
  std::vector<float3> normals;
  std::vector<uint3> vertex_indices;
  std::vector<uint3> normal_indices;

  Material material;
};

struct Face {
  glm::ivec3 indices;
  int _pad;
};

} // namespace prim
