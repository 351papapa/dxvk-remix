// SPDX-License-Identifier: MIT
#pragma once

#include "rtx/utility/shader_types.h"

#define WATER_UNDERWATER_FILTER_INPUT          0
#define WATER_UNDERWATER_FILTER_HISTORY_READ   1
#define WATER_UNDERWATER_FILTER_HISTORY_WRITE  2
#define WATER_UNDERWATER_FILTER_OUTPUT         3

#define WATER_UNDERWATER_FILTER_TILE_SIZE      8

#define WATER_UNDERWATER_FILTER_FLAG_GAMMA_SPACE   (1u << 0)
#define WATER_UNDERWATER_FILTER_FLAG_HISTORY_VALID (1u << 1)
#define WATER_UNDERWATER_FILTER_FLAG_WRITE_HISTORY (1u << 2)

struct WaterUnderwaterFilterArgs {
  uint  width;
  uint  height;
  float invWidth;
  float invHeight;

  float tintR;
  float tintG;
  float tintB;
  float feedbackWeight;

  float ripple;
  float rippleSpeed;
  float timeSeconds;
  uint  flags;
};

#ifdef __cplusplus
static_assert(sizeof(WaterUnderwaterFilterArgs) == 48, "WaterUnderwaterFilterArgs layout drift.");
#endif
