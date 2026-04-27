#include "import_object.hpp"

#include <fstream>
#include <string>
#include <vector>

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
}

} // namespace app
