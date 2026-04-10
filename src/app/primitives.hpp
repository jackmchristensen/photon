// app/primitives.hpp
#pragma once
#include <glm/glm.hpp>

namespace prim {

struct Sphere {
  glm::vec3 position  = { 0.f, 0.f, 0.f };
  int _pad;
  glm::vec3 color     = { 0.88f, 0.88f, 0.88f };
  float radius        = 0.5f;
};

struct SphereBuffer {
  int count;
  int _pad[3];
  Sphere spheres[];
};

} // namespace prim
