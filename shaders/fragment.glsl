#version 430 core

layout(std140, binding = 0) uniform camera_block {
  mat4 u_view;
  mat4 u_proj;
  vec4 u_camera_pos;
};

// Render passes
layout(binding = 0) uniform sampler2D u_albedo;
layout(binding = 1) uniform sampler2D u_depth;
layout(binding = 2) uniform sampler2D u_normal;

in vec2 v_uv;

out vec4 fragColor;

vec3 gamma_correction(vec3 color, float power) {
  return vec3(pow(color.r, 1.0/power),
              pow(color.g, 1.0/power),
              pow(color.b, 1.0/power));
}

void main() {
  vec4 tex_0 = texture(u_albedo, v_uv);
  vec4 tex_1 = texture(u_normal, v_uv);
  vec3 background = vec3(0.1, 0.1, 0.15);

  // fragColor = vec4(v_uv.r, v_uv.g, 0.0, 1.0);
  fragColor = vec4(gamma_correction(tex_0.rgb, 2.2), 1.0);
}
