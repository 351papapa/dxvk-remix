#pragma once

#include "rtx_option.h"

namespace dxvk {

  struct NumosNightAppearance {
    RTX_OPTION_ARGS("rtx.numos", Vector3, nightSkyColor, Vector3(0.06f, 0.12f, 0.32f),
      "Linear RGB colour of the added night sky background.",
      args.minValue = Vector3(0.0f), args.maxValue = Vector3(1.0f));
    RTX_OPTION_ARGS("rtx.numos", float, nightSkyBrightness, 0.0f,
      "Strength of the coloured night sky background. Fades in as the Sun descends below the horizon.",
      args.minValue = 0.0f, args.maxValue = 0.05f);
  };

}
