// SPDX-License-Identifier: MIT
#pragma once

#include "rtx/utility/shader_types.h"

#define LOCAL_WATER_PROBE_BINDING 239

struct LocalWaterProbeResult {
  uint frameIndex;
  uint waterSurfaceIndex;
  uint floorSurfaceIndex;
  uint valid;
  float waterHeight;
  float floorHeight;
  float minGroundX;
  float minGroundY;
  float maxGroundX;
  float maxGroundY;
  float depth;
  float refractiveIndex;
  float extinctionR;
  float extinctionG;
  float extinctionB;
  float measurementDistance;
};

#ifdef __cplusplus
static_assert(sizeof(LocalWaterProbeResult) == 64);
#endif
