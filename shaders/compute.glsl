#version 430 core
layout(local_size_x = 16, local_size_y = 16) in;

// Currently a catchall block for camera, window, and app data
// TODO: separate data into separate blocks for organization
layout(std140, binding = 0) uniform camera_block {
  mat4 u_view;
  mat4 u_proj;
  vec4 u_cam;
  int u_width;
  int u_height;
  int count;
};

struct Sphere {
  vec3 center;
  int _pad;
  vec3 color;
  float radius;
};

layout(std430, binding = 1) buffer sphere_block {
  Sphere spheres[];
};

struct Ray {
  vec3 dir;
  vec3 pos;
};

// Render passes
layout(rgba32f, binding = 0) uniform image2D u_albedo;
layout(rgba32f, binding = 1) uniform image2D u_depth;
layout(rgba32f, binding = 2) uniform image2D u_normal;

vec3 sky_color(Ray r) {
  vec3 direction = normalize(r.dir);
  float t = 0.5 * (direction.y + 1.0);
  return (1.0-t)*vec3(1.0) + t*vec3(0.5, 0.7, 1.0);
}

bool hit_sphere(vec3 center, float radius, Ray r) {
  vec3 oc = center - r.pos;
  float a = dot(r.dir, r.dir);
  float b = -2.0 * dot(r.dir, oc);
  float c = dot(oc, oc) - radius*radius;
  float discriminant = b*b - 4*a*c;
  if (discriminant < 0) return false;

  float t = (-b - sqrt(discriminant)) / (2.0 * a);
  if (t < 0.001) t = (-b + sqrt(discriminant)) / (2.0 * a);
  return t > 0.001;
}

void main() {
  // Get pixel and convert to device coordinates (NDC)
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  vec2 uv = vec2(pixel) / vec2(u_width, u_height);
  uv = uv * 2.0 - 1.0;
  // uv = -uv;

  Ray ray;
  ray.pos = u_cam.xyz;

  // Find ray direction
  mat4 inv_ViewProj = inverse(u_proj * u_view);
  vec4 target = inv_ViewProj * vec4(uv.x, uv.y, -1.0, 1.0);
  ray.dir = normalize(target.xyz / target.w - ray.pos);

  vec4 albedo = vec4(sky_color(ray), 1.0);

  for (int i = 0; i < count; i++) {
    if (hit_sphere(spheres[i].center, spheres[i].radius, ray))
      albedo = vec4(vec3(spheres[i].color), 1.0);
  }

  vec4 depth  = vec4(1.0);
  vec4 normal = vec4(1.0);

  imageStore(u_albedo, pixel, albedo);
  imageStore(u_depth, pixel, depth);
  imageStore(u_normal, pixel, normal);
}
