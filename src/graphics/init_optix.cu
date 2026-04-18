#include "init_optix.hpp"

namespace ox {

void init_optix() {
  cudaFree(0);
  CUcontext cuCtx;
  cuCtxGetCurrent(&cuCtx);

  OptixDeviceContext context;
  OptixDeviceContextOptions options = {};
  optixDeviceContextCreate(0, &options, &context);
}

} // namespace ox
