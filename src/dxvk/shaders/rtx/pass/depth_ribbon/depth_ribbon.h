#pragma once

#include "rtx/utility/shader_types.h"
#include "rtx/pass/common_binding_indices.h"

#define DEPTH_RIBBON_LINEAR_VIEW_Z COMMON_NUM_BINDINGS
#define DEPTH_RIBBON_CLOUD_RENDER (COMMON_NUM_BINDINGS + 1)
#define DEPTH_RIBBON_CLOUD_DEPTH (COMMON_NUM_BINDINGS + 2)

struct DepthRibbonArgs {
  float2 inverseOutputExtent;
  float2 depthPixelJitter;
  float missedViewZ;
  float invWorldUnitsPerKm;
  uint cloudsValid;
  uint pad;
};
