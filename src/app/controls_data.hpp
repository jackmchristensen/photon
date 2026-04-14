// app/controls_data.hpp
#pragma once
#include <GL/glew.h>

namespace data {

struct Controls {
  GLuint frame_count = 0;
  int max_passes = 100;
};

} // namespace data
