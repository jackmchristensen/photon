#include "app/update_flags.hpp"
#include "app/app_context.hpp"
#include "app/camera.hpp"
#include "app/frame_data.hpp"
#include "app/controls_data.hpp"

#include "ui/imgui_utils.hpp"
#include "ui/viewport_window.hpp"

#include "graphics/gl_utils.hpp"
#include "graphics/render_targets.hpp"
#include "graphics/update_graphics.hpp"
#include "graphics/import_object.hpp"
#include "graphics/primitives.hpp"
#include "graphics/optix/init_optix.hpp"
#include "graphics/optix/optix_params.hpp"
#include "graphics/optix/optix_utils.hpp"

#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "imgui_impl_sdl3.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <glm/ext/quaternion_geometric.hpp>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix.h>

#include <iostream>
#include <string>

void fill_materials(std::vector<prim::Mesh>& meshes) {
  // Hero mesh
  meshes[0].material = prim::Material{
    .diffuse_color=make_float3(0.88f, 0.24f, 0.24f),
    .emission_color=make_float3(0.0f, 0.0f, 0.0f),
    .roughness=0.45f,
    .metallic=0.0f,
    .transmission=0.0f
  };


  // Cornel box
  // Camera left wall
  meshes[1].material = prim::Material{
    .diffuse_color=make_float3(1.0f, 0.0f, 0.0f),
    .emission_color=make_float3(0.0f, 0.0f, 0.0f),
    .roughness=0.8f,
    .metallic=0.0f,
    .transmission=0.0f
  };
  // Back wall
  meshes[2].material = prim::Material{
    .diffuse_color=make_float3(1.0f, 1.0f, 1.0f),
    .emission_color=make_float3(0.0f, 0.0f, 0.0f),
    .roughness=0.8f,
    .metallic=0.0f,
    .transmission=0.0f
  };
  // Camera right wall
  meshes[3].material = prim::Material{
    .diffuse_color=make_float3(0.0f, 1.0f, 0.0f),
    .emission_color=make_float3(0.0f, 0.0f, 0.0f),
    .roughness=0.8f,
    .metallic=0.0f,
    .transmission=0.0f
  };
  // Other walls
  for (int i = 4; i <= 6; i++) {
    meshes[i].material = prim::Material{
      .diffuse_color=make_float3(1.0f, 1.0f, 1.0f),
      .emission_color=make_float3(0.0f, 0.0f, 0.0f),
      .roughness=0.8f,
      .metallic=0.0f,
      .transmission=0.0f
    };
  }

  for (int i = 7; i <= 7; i++) {
    // Light
    meshes[i].material = prim::Material{
      .diffuse_color=make_float3(0.0f, 0.0f, 0.0f),
      .emission_color=make_float3(10.0f, 10.0f, 10.0f),
      .roughness=0.0f,
      .metallic=0.0f,
      .transmission=0.0f
    };
  }
}

int main(int argc, char* argv[]) {
  // if (argc > 2) {
  //   printf("Too many arguments!");
  //   return 1;
  // }
  std::vector<char*> paths;
  for (int i = 1; i < argc; i++) {
    paths.push_back(argv[i]);
  }
  // const char* path = paths[1];

  using namespace graphics;
  using namespace cam;

  // Although I'm resizing the output from OptiX to match the viewport dimensions
  // it seems like it still uses the initial size as a maximum so I'm just
  // setting it to be the size of my monitor so it doesn't segfault
  AppConfig config {
    .title      = "VoxRay",
    .width      = 2880,
    .height     = 1800,
    .gl_major   = 4,
    .gl_minor   = 3
  };

  AppContext app = makeApp(config);
  InputState input;

  ui::initUI(app.window.get(), app.gl_context.get());

  glewExperimental = GL_TRUE;
  if (glewInit() != GLEW_OK) {
    SDL_Log("Failed to initialize GLEW");
    return 1;
  }

  auto vendor   = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
  auto renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  std::cout << "GL_VENDOR="   << (vendor ? vendor : "?")      << std::endl;
  std::cout << "GL_RENDERER=" << (renderer ? renderer : "?")  << std::endl;

  std::string error;
  const char* compute_path = SHADER_DIR "/compute.glsl";
  Shader compute{}; Program compute_prog;
  if (!compileShader(GL_COMPUTE_SHADER, compute_path, compute, &error)) { SDL_Log("%s", error.c_str()); return 1; }
  if (!linkProgram(compute, compute_prog, &error))                                 { SDL_Log("%s", error.c_str()); return 1; }
  destroy(compute);

  const char* vertex_path   = SHADER_DIR "/vertex.glsl";
  const char* fragment_path = SHADER_DIR "/fragment.glsl";
  Shader vertex{}; Shader fragment{}; Program display_prog{};
  if (!compileShader(GL_VERTEX_SHADER, vertex_path, vertex, &error))        { SDL_Log("%s", error.c_str()); return 1; }
  if (!compileShader(GL_FRAGMENT_SHADER, fragment_path, fragment, &error))  { SDL_Log("%s", error.c_str()); return 1; }
  if (!linkProgram(vertex, fragment, display_prog, &error))                            { SDL_Log("%s", error.c_str()); return 1; }
  destroy(vertex); destroy(fragment);

  VertexArray vao{};
  if (!makeVao(vao)) return 1;

  Buffer cam_ubo{};
  if (!makeBuffer(GL_UNIFORM_BUFFER, sizeof(glm::mat4)*2 + sizeof(glm::vec4) + sizeof(GLuint)*5, nullptr, GL_DYNAMIC_DRAW, cam_ubo)) return 1;
  glBindBufferBase(GL_UNIFORM_BUFFER, 0, cam_ubo.id);

  data::Controls control_data;


  // --- Spheres ---
  std::vector<prim::Sphere> spheres;
  mat::principled main_mat = mat::principled{ glm::vec3(0.99f, 0.90f, 0.58f), control_data.roughness, control_data.metallic, control_data.transmission };
  spheres.push_back(prim::Sphere{ .position=glm::vec3(0.f, -100.5f, -0.f), .radius=100.0f, .material=mat::principled{ .color=glm::vec3(0.22f, 0.22f, 0.22f), .roughness=0.25f } });
  // spheres.push_back(prim::Sphere{ .position=glm::vec3(0.0f, 0.0f, 0.0f), .material=main_mat });
  // spheres.push_back(prim::Sphere{ .position=glm::vec3(0.f, 1.75f, 0.f), .radius=1.0f, .material=mat::principled{ .color=glm::vec3(1.f, 1.f, 1.f), .emission=1000.0f } });
  // for (int i = 0; i < 20; i++) {
  //   float x = SDL_randf() * 5.0f - 2.5f;
  //   float z = SDL_randf() * 5.0f - 2.5f;
  //   float radius = SDL_randf() * 0.45f + 0.05f;
  //   float metallic = SDL_randf() < 0.5f ? 0.0f : 1.0f;
  //   float transmission = (SDL_randf() > 0.5f && metallic < 1.0f) ? 1.0f : 0.0f;
  //   float y = sqrt((100*100) - x*x - z*z) - 100.0f - (0.5f - radius);
  //   mat::principled mat = mat::principled{ glm::vec3(SDL_randf(), SDL_randf(), SDL_randf()),
  //     SDL_randf(),
  //     metallic,
  //     transmission };
  //   spheres.push_back(prim::Sphere{ glm::vec3(x, y, z), radius, mat });
  // }
  // spheres.push_back(prim::Sphere{ .position=glm::vec3(0.f, -100.5f, -0.f), .radius=100.f });
  GLuint sphere_count = spheres.size();

  Buffer sphere_buffer;
  makeBuffer(GL_SHADER_STORAGE_BUFFER, sizeof(prim::Sphere) * spheres.size(), spheres.data(), GL_DYNAMIC_DRAW, sphere_buffer);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sphere_buffer.id);

  // --- Mesh ---
  std::vector<glm::vec4> verts;
  std::vector<prim::Face> faces;
  int vert_count = 0;
  int index_count = 0;
  bool get_verts = false;
  bool get_indices = false;
  std::vector<prim::Mesh> meshes;

  if (argc > 1) {
    for (int i = 1; i < argc; i++) {
      prim::Mesh mesh = {};
      app::import_obj(paths[i-1], mesh);
      meshes.push_back(mesh);
    }
    // std::ifstream file(path);
    // std::string str;
    // while (std::getline(file, str)) {
    //   std::vector line = split(str, " ");
    //   if (line[0] == "element") {
    //     if (line[1] == "vertex") vert_count = std::stoi(line[2]);
    //     if (line[1] == "face") index_count = std::stoi(line[2]);
    //   }
    //   if (get_verts && vert_count > 0) {
    //     verts.push_back(glm::vec4(std::stof(line[0]) * 30.0f + 0.75f,
    //                               std::stof(line[1]) * 30.0f - 3.0f,
    //                               std::stof(line[2]) * 30.0f,
    //                               1.0f));
    //     vert_count--;
    //   }
    //   if (get_indices && index_count > 0) {
    //     faces.push_back(prim::Face{ glm::vec3(std::stoi(line[1]),
    //                                   std::stoi(line[2]),
    //                                   std::stoi(line[3])) });
    //     index_count--;
    //   }
    //   if (get_verts && vert_count == 0) {
    //     get_verts = false;
    //     get_indices = true;
    //   }
    //   if (line[0] == "end_header") {
    //     get_verts = true;
    //   }
    // }
  }

  fill_materials(meshes);

  std::vector<float4> optix_verts;
  optix_verts.reserve(verts.size());
  for (auto& v : verts)
    optix_verts.push_back({ v.x, v.y, v.z, 0.0f });

  std::vector<uint3> optix_indices;
  optix_indices.reserve(faces.size());
  for (auto& f : faces)
    optix_indices.push_back({ (uint)f.indices.x, (uint)f.indices.y, (uint)f.indices.z });

  int tri_count = faces.size();
  // std::cout << faces.
  // for (auto tri : faces) {
  //   std::cout << "(" << tri.indices[0] << ", " << tri.indices[1] << ", " << tri.indices[2] << ")" << std::endl;
  // }
  // for (auto v : verts) {
  //   std::cout << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")" << std::endl;
  // }

  std::vector<GLuint> indices;
  indices.push_back(0);
  indices.push_back(1);
  indices.push_back(2);

  Buffer vert_buffer;
  makeBuffer(GL_SHADER_STORAGE_BUFFER, sizeof(glm::vec4) * verts.size(), verts.data(), GL_DYNAMIC_DRAW, vert_buffer);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, vert_buffer.id);
  Buffer indices_buffer;
  makeBuffer(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint) * indices.size(), indices.data(), GL_DYNAMIC_DRAW, indices_buffer);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, indices_buffer.id);
  Buffer faces_buffer;
  makeBuffer(GL_SHADER_STORAGE_BUFFER, sizeof(prim::Face) * faces.size(), faces.data(), GL_DYNAMIC_DRAW, faces_buffer);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, faces_buffer.id);


  // --- Timer ---
  data::FrameTimer timer = frame::makeFrameTimer();
  data::Frame frame_data{};
  frame::beginFrame(timer);


  // --- Viewport subwindow ---
  Framebuffer framebuffer{}; Texture color_attach{};
  ui::ViewportWindow viewport {
    .name    = "Viewport",
    .fbo     = framebuffer,
    .texture = color_attach
  };

  RenderTargets targets{};
  if (!makeRenderTargets(viewport.width, viewport.height, targets)) return 1;

  // UseProgram(display_prog);
  bindVao(vao);

  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  // useProgram(compute_prog);
  // bindForCompute(targets);

  // TODO: Move all (or as much as I can) OptiX stuff to graphics/ directory
  // No CUDA calls should be made directly in main.cpp
  OptixState state = ox::init_optix(meshes, config.width, config.height);
  CUdeviceptr d_params;
  CUDA_CHECK( cudaMalloc((void**)&d_params, sizeof(Params)) ); CUDA_CHECK_HERE();

  UpdateFlags flags = NONE;
  while ((flags & STOP) != STOP) {
    // Gather frame rate data
    // Can also be used to write to terminal once per second
    if (frame::endFrame(timer, frame_data)) {
      // printf("(%d, %d)\n", targets.width, targets.height);
      // if (counter > 0) {
      //   flags |= RESIZE;
      //   counter--;
      // }
    }

    pollInput(flags, input);

    // --- DearImGui stuff ---
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::DockSpaceOverViewport();
    ui::renderViewport(viewport, flags);
    ui::renderUI(frame_data, control_data);

    // Reset render passes when camera or viewport changes
    if (flags) {
      control_data.frame_count = 0;
    }

    if (control_data.frame_count < control_data.max_passes) {
      control_data.frame_count++;

      updateState(flags, app, input, viewport);
      updateGraphicsState(flags, targets, viewport);

      if (flags & VIEWPORT_RESIZE) {
        CUDA_CHECK( cudaFree((void*)state.d_output) );
        CUDA_CHECK( cudaMalloc(reinterpret_cast<void**>(&state.d_output),
                             viewport.width * viewport.height * sizeof(float4)) );
      }

      // if (flags & RELOAD_SHADER) {
      //   std::cout << "Reload shader" << std::endl;
      //   reloadShader(compute, compute_prog, nullptr);
      //   reloadShader(vertex, fragment, display_prog, nullptr);
      //   flags &= ~RELOAD_SHADER;
      // }

      // useProgram(compute_prog);
      // bindForCompute(targets);

      // GLuint gx = (viewport.width + 16 - 1) / 16;
      // GLuint gy = (viewport.height + 16 - 1) / 16;
      // glDispatchCompute(gx, gy, 1);

      // glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

      // useProgram(display_prog);
      // bindForDisplay(targets);

      // TODO: move out of main loop
      auto& c = activeCamera(app);
      glm::vec4 pos = glm::vec4(glm::vec3(c.position), 1.f);

      Params params;
      params.handle       = state.asHandle;
      params.output       = (float4*)state.d_output;
      params.cam_pos      = { c.position.x, c.position.y, c.position.z, 0.0f, };
      params.cam_dir      = { -c.view[0][2], -c.view[1][2], -c.view[2][2], 0.0f };
      params.cam_up       = {  c.view[0][1],  c.view[1][1],  c.view[2][1], 0.0f };
      params.cam_right    = {  c.view[0][0],  c.view[1][0],  c.view[2][0], 0.0f };
      params.width        = viewport.width;
      params.height       = viewport.height;
      params.frame_count  = control_data.frame_count;
      params.fov          = c.fov_deg;

      CUDA_CHECK( cudaMemcpy(reinterpret_cast<void*>(d_params), &params, sizeof(Params), cudaMemcpyHostToDevice) ); CUDA_CHECK_HERE();
      if (viewport.width > 0 && viewport.height > 0) {
        OPTIX_CHECK( optixLaunch(state.pipeline, state.stream, d_params, sizeof(Params), &state.sbt, viewport.width, viewport.height, 1) );
        CUDA_CHECK( cudaStreamSynchronize(state.stream) );
        // TODO: get rid of cudaMemcpy()
        // use CUDA-GL interop instead
        std::vector<float4> host_output(viewport.width * viewport.height);
        CUDA_CHECK( cudaMemcpy(host_output.data(), reinterpret_cast<void*>(state.d_output),
                           viewport.width * viewport.height * sizeof(float4),
                            cudaMemcpyDeviceToHost) );

        glTextureSubImage2D(targets.albedo.id, 0, 0, 0,
                          viewport.width, viewport.height,
                          GL_RGBA, GL_FLOAT, host_output.data());
      }
    }

    // GLuint offset = 0;
    // glBindBuffer(cam_ubo.target, cam_ubo.id);
    // glBufferSubData(cam_ubo.target, offset, sizeof(glm::mat4), &c.view[0][0]);              offset += sizeof(glm::mat4);
    // glBufferSubData(cam_ubo.target, offset, sizeof(glm::mat4), &c.proj[0][0]);              offset += sizeof(glm::mat4);
    // glBufferSubData(cam_ubo.target, offset, sizeof(glm::vec4), &pos.x);                     offset += sizeof(glm::vec4);
    // glBufferSubData(cam_ubo.target, offset, sizeof(GLuint),    &viewport.width);            offset += sizeof(GLuint);
    // glBufferSubData(cam_ubo.target, offset, sizeof(GLuint),    &viewport.height);           offset += sizeof(GLuint);
    // glBufferSubData(cam_ubo.target, offset, sizeof(GLuint),    &sphere_count);              offset += sizeof(GLuint);
    // glBufferSubData(cam_ubo.target, offset, sizeof(GLuint),    &tri_count);                 offset += sizeof(GLuint);
    // glBufferSubData(cam_ubo.target, offset, sizeof(GLuint),    &control_data.frame_count);  offset += sizeof(GLuint);

    useProgram(display_prog);
    bindForDisplay(targets);
    bindFramebuffer(viewport.fbo);
    glViewport(0, 0, viewport.width, viewport.height);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    unbindFramebuffer();
    //
    // GLint bound_tex = 0;
    // glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound_tex);
    //
    // GLint min_filter = 0;
    // glGetTextureParameteriv(viewport.texture.id, GL_TEXTURE_MIN_FILTER, &min_filter);

    ImGui::Render();
    // Multi viewports don't work on Wayland which I'm using while writing this.
    // Currently doesn't break anything and might work on other machines so I'm just leaving it for now.
    ImGui::UpdatePlatformWindows();
    ImGui::RenderPlatformWindowsDefault();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    // Currently just swaps window
    // Keeping this because I might add more functionality in the future
    draw(app);
  }

  destroy(vao);
  destroy(compute_prog);
  destroy(display_prog);
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplSDL3_Shutdown();
  ImGui::DestroyContext();
  SDL_GL_DestroyContext(app.gl_context.get());
  SDL_DestroyWindow(app.window.get());
  SDL_Quit();
  return 0;
}
