// ui/imgui_utils.hpp
#pragma once
#include "SDL3/SDL_video.h"

#include "app/frame_data.hpp"
#include "app/controls_data.hpp"

#include "app/update_flags.hpp"
#include "viewport_window.hpp"

namespace ui {

  void initUI(SDL_Window* window, SDL_GLContext context);
  void renderViewport(ViewportWindow& viewport, UpdateFlags& flags);
  void renderUI(const data::Frame& frame_data, data::Controls& control_data);

} // namespace ui
