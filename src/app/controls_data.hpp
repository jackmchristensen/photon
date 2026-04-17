// app/controls_data.hpp
#pragma once
#include <GL/glew.h>

namespace data {

struct Controls {
  GLuint frame_count = 0;
  int max_passes = 100;

  float roughness = 0.1f;
  float metallic = 0.f;
  float transmission = 0.f;
};

} // namespace data
