// graphics/init_optix.hpp
#pragma once

#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <vector>

#include "optix_params.hpp"

namespace ox {

OptixState init_optix(std::vector<float3> vertices, std::vector<uint3> indices, int width, int height);

} // namespace ox
