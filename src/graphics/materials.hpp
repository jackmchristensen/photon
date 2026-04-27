// app/materials.hpp
#pragma once
#include <glm/glm.hpp>

namespace mat {

struct principled {
  glm::vec3 color     = { 0.88f, 0.88f, 0.88f };
  float roughness     = 0.5f;
  float metallic      = 0.0f;
  float transmission  = 0.0f;
  float emission      = 0.0f;
  int pad[1];
};

} // namespace mat
