// app/primitives.hpp
#pragma once
#include <glm/glm.hpp>
#include <cuda_runtime.h>

#include "app/materials.hpp"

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
  float3  diffuse_color;
  float3  emission_color;
  float   roughness;
  float   metallic;
  float   transmission;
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
