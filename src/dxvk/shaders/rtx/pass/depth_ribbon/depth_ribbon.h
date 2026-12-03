#pragma once

#include "rtx/utility/shader_types.h"
#include "rtx/pass/common_binding_indices.h"

#define DEPTH_RIBBON_LINEAR_VIEW_Z COMMON_NUM_BINDINGS

struct DepthRibbonArgs {
  float2 inverseOutputExtent;
  float2 depthPixelJitter;
  float missedViewZ;
};
