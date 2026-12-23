#pragma once

#include "rtx_option.h"

namespace dxvk {
  struct SkyRainbowOptions {
    RTX_OPTION("rtx.skyRainbow", bool, enable, true,
      "Render a physically inspired double rainbow in the sky and reflections when the game reports post-rain rainbow intensity (__sky.rainbowIntensity).");
    RTX_OPTION("rtx.skyRainbow", float, intensity, 1.0f,
      "Brightness multiplier for the sky rainbow (1.0 = natural tropical post-rain rainbow).");
    RTX_OPTION("rtx.skyRainbow", float, secondaryIntensity, 0.28f,
      "Relative strength of the outer secondary rainbow (0.0 = single rainbow, 0.28 = natural faint double bow).");
    RTX_OPTION("rtx.skyRainbow", float, forceIntensity, 0.0f,
      "Override/preview rainbow intensity (0.0 = follow game weather __sky.rainbowIntensity, >0 = force visible).");
  };
}
