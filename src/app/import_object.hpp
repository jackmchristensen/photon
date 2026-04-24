// app/import_object.hpp
#pragma once

#include <tuple>

namespace app {

std::tuple<float4, int3> read_ply(const char* path);

} // namespace app
