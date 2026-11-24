#pragma once

#include "rtx/pass/bloom/bloom.h"

struct UnderwaterSunBloomArgs {
  float2 inputSizeInverse;
  uint2 downsampledOutputSize;
  float2 downsampledOutputSizeInverse;
  float threshold;
  float sunU;
  float sunV;
  float radius;
  float aspect;
  float gain;
  float sunRed;
  float sunGreen;
  float sunBlue;
  float flareGain;
};
