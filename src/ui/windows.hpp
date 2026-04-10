// ui/windows.hpp
#pragma once
#include "app/controls_data.hpp"
#include "app/frame_data.hpp"

namespace ui {

  void renderDiagnostics(const data::Frame& frame_data);
  void renderControls(data::Controls& control_data);

} // namespace ui
