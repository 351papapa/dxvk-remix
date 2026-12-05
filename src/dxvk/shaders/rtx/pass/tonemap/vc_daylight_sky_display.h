#pragma once

#include "rtx/pass/tonemap/tonemapping.h"

#define TONEMAPPING_APPLY_PRIMARY_DEPTH_INPUT 4
#define TONEMAPPING_APPLY_SHARED_FLAGS_INPUT 5
#define TONEMAPPING_APPLY_ALPHA_GBUFFER_INPUT 6
#define TONEMAPPING_APPLY_SECONDARY_HIT_INPUT 7

struct VcDisplayToneMappingArgs {
  ToneMappingApplyToneMappingArgs tone;
  float daylightWeight;
  float missLinearViewZ;
  float shoulderKnee;
  float shoulderCeiling;
  uint checkAlphaSurface;
  float pixelJitterX;
  float pixelJitterY;
};

#ifdef __cplusplus
static_assert(offsetof(VcDisplayToneMappingArgs, pixelJitterX) == 116);
static_assert(offsetof(VcDisplayToneMappingArgs, pixelJitterY) == 120);
static_assert(sizeof(VcDisplayToneMappingArgs) <= 128, "Vulkan minimum push-constant limit");
#endif
