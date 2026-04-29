#include "import_object.hpp"

#include <fstream>
#include <string>
#include <vector>
#include <filesystem>

std::vector<std::string> split(std::string s, const std::string& delimiter) {
    std::vector<std::string> tokens;
    size_t pos = 0;
    std::string token;
    while ((pos = s.find(delimiter)) != std::string::npos) {
        token = s.substr(0, pos);
        tokens.push_back(token);
        s.erase(0, pos + delimiter.length());
    }
    tokens.push_back(s);

    return tokens;
}

namespace app {

void import_obj(const char *path, prim::Mesh& mesh) {
  std::filesystem::path file_path = path;
  if (file_path.extension() != ".obj") return;

  std::ifstream file(path);
  std::string str;
  while (std::getline(file, str)) {
    std::vector line = split(str, " ");
    if (line[0].length() > 2) continue;

    if (line[0] == "v") {
      mesh.vertices.push_back(make_float4(std::stof(line[1]),
                                            std::stof(line[2]),
                                            std::stof(line[3]),
                                            0.0f));
    } else if (line[0] == "vn") {
      mesh.normals.push_back(make_float3(std::stof(line[1]),
                                            std::stof(line[2]),
                                            std::stof(line[3])));
    } else if (line[0] == "f") {
      auto f0 = split(line[1], "/");
      auto f1 = split(line[2], "/");
      auto f2 = split(line[3], "/");

      // Mesh made up of tris
      if (line.size() < 5) {
        mesh.vertex_indices.push_back(make_uint3(std::stoi(f0[0])-1,
                                                  std::stoi(f1[0])-1,
                                                  std::stoi(f2[0])-1));

        mesh.normal_indices.push_back(make_uint3(std::stoi(f0[2])-1,
                                                  std::stoi(f1[2])-1,
                                                  std::stoi(f2[2])-1));
      }

      // Mesh made up of quads
      else if (line.size() == 5) {
        auto f3 = split(line[4], "/");

        mesh.vertex_indices.push_back(make_uint3(std::stoi(f0[0])-1,
                                                  std::stoi(f1[0])-1,
                                                  std::stoi(f2[0])-1));

        mesh.vertex_indices.push_back(make_uint3(std::stoi(f0[0])-1,
                                                  std::stoi(f2[0])-1,
                                                  std::stoi(f3[0])-1));

        mesh.normal_indices.push_back(make_uint3(std::stoi(f0[2])-1,
                                                  std::stoi(f1[2])-1,
                                                  std::stoi(f2[2])-1));

        mesh.normal_indices.push_back(make_uint3(std::stoi(f0[2])-1,
                                                  std::stoi(f2[2])-1,
                                                  std::stoi(f3[2])-1));
      }
    }
  }
  std::string material_path = file_path.stem().concat(".mtl");
  material_path = file_path.parent_path().concat("/" + material_path);

  std::filesystem::path material_file_path = material_path;
  if (material_file_path.extension() != ".mtl") return;

  std::ifstream mat_file(material_path.c_str());
  while (std::getline(mat_file, str)) {
    std::vector line = split(str, " ");

    if (line[0] == "Ns") {
      float shininess = std::stof(line[1]);
      mesh.material.roughness = 1.0f - sqrt(std::stof(line[1]) / 1000.0f);
    }
    if (line[0] == "Kd") {
      mesh.material.diffuse_color = make_float3(std::stof(line[1]),
                                                std::stof(line[2]),
                                                std::stof(line[3]));
    }
    if (line[0] == "Ke") {
      mesh.material.emission_color = make_float3(std::stof(line[1]),
                                                std::stof(line[2]),
                                                std::stof(line[3]));

    }
    if (line[0] == "Ni") {
      mesh.material.ior = std::stof(line[1]);
    }
  }
}

} // namespace app
