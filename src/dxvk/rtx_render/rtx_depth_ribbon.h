#pragma once

#include "rtx_resources.h"

namespace dxvk {

  class RtxContext;
  struct DxvkContextState;

  void drawDepthRibbon(RtxContext& ctx, DxvkContextState& contextState, Resources::RaytracingOutput& output);
  void releaseDepthRibbon(RtxContext& ctx);

}
