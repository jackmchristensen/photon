// app/primitives.hpp
#pragma once
#include <glm/glm.hpp>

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

struct Mesh {
  std::vector<glm::ivec3> faces;
  int _pad;
};

struct Face {
  glm::ivec3 indices;
  int _pad;
};

} // namespace prim
