// graphics/init_optix.hpp
#pragma once

#include <optix_stubs.h>
#include <cuda_runtime.h>

#include <vector>

#include "optix_params.hpp"
#include "graphics/primitives.hpp"

namespace ox {

OptixState init_optix(const std::vector<prim::Mesh>& meshes, int width, int height);

} // namespace ox
