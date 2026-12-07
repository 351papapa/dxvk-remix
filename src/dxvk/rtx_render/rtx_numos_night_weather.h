#pragma once

#include <algorithm>
#include <optional>

#include "rtx_numos_night.h"
#include "../util/util_vector.h"

namespace dxvk {

  struct NumosNightSkyState {
    Vector3 nightSkyColor { 0.06f, 0.12f, 0.32f };
    float nightSkyBrightness = 0.0f;

    static NumosNightSkyState fromOptions() {
      NumosNightSkyState state;
      state.nightSkyColor = dxvk::clamp(NumosNightAppearance::nightSkyColor(), Vector3(0.0f), Vector3(1.0f));
      state.nightSkyBrightness = std::clamp(NumosNightAppearance::nightSkyBrightness(), 0.0f, 0.05f);
      return state;
    }
  };

  struct NumosNightSkyPreset {
    std::optional<Vector3> nightSkyColor;
    std::optional<float> nightSkyBrightness;

    void apply(NumosNightSkyState& state) const {
      if (nightSkyColor) {
        state.nightSkyColor = dxvk::clamp(*nightSkyColor, Vector3(0.0f), Vector3(1.0f));
      }
      if (nightSkyBrightness) {
        state.nightSkyBrightness = std::clamp(*nightSkyBrightness, 0.0f, 0.05f);
      }
    }

    void store(const NumosNightSkyState& state, const NumosNightSkyState* before = nullptr) {
      if (nightSkyColor || before == nullptr || state.nightSkyColor != before->nightSkyColor) {
        nightSkyColor = state.nightSkyColor;
      }
      if (nightSkyBrightness || before == nullptr || state.nightSkyBrightness != before->nightSkyBrightness) {
        nightSkyBrightness = state.nightSkyBrightness;
      }
    }

    static NumosNightSkyState blend(const NumosNightSkyState& a, const NumosNightSkyState& b, float t) {
      if (t <= 0.0f) {
        return a;
      }
      if (t >= 1.0f) {
        return b;
      }
      NumosNightSkyState result;
      result.nightSkyColor = a.nightSkyColor + (b.nightSkyColor - a.nightSkyColor) * t;
      result.nightSkyBrightness = a.nightSkyBrightness + (b.nightSkyBrightness - a.nightSkyBrightness) * t;
      return result;
    }
  };

}
