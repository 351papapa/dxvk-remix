#pragma once

#include <cstdint>

#include "rtx_option.h"

namespace dxvk {
  struct NumosRasterizedSky {
    RTX_OPTION("rtx.numos", bool, cloudsInRasterizedSky, false,
               "Render Numos clouds and aerial perspective over the original rasterized game sky using the active weather settings.");

    static constexpr uint32_t kFullSky = 1;
    static constexpr uint32_t kCloudsOnly = 2;
  };
}
