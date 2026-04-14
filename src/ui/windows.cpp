#include "imgui.h"

#include "windows.hpp"

namespace ui {

void renderDiagnostics(const data::Frame& frame_data) {
  ImGui::Begin("Diagnostics");

  ImGui::Text("Average FPS: %.1f", frame_data.avg_fps);
  ImGui::Text("Average Frame Time: %.3f", frame_data.avg_frame_time);

  ImGui::End();
}

void renderControls(data::Controls& control_data) {
  ImGui::Begin("Controls");
 
  ImGui::Text("Pass Count: %d", control_data.frame_count);
  ImGui::SliderInt("Max Passes", &control_data.max_passes, 1,1000);

  ImGui::End();
}

} // namespace ui
