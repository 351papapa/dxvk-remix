#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <string_view>

namespace dxvk::vc_skybox_sunset {
  inline constexpr char kGameValue[] = "__vc.skyboxSunset.v1";

  struct Band {
    std::array<float, 3> sunDirection{};
    float sunny = 0.0f;
    float extraSunny = 0.0f;
    float diskCos = 1.0f;
    float diskEdgeCos = 1.0f;
    bool dawn = false;
  };

  inline float smoothRamp(float start, float stop, float value) {
    const float t = std::clamp((value - start) / (stop - start), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  }

  inline Band decode(std::string_view wire) {
    // Minute of day, outgoing/incoming VC weather, weather mix per 1000,
    // signed sun direction per 10000, and disk radius in radians per 10000.
    std::array<int, 8> fields{};
    for (int& field : fields) {
      if (wire.empty() || wire.size() > 72)
        return {};
      const char* end = wire.data() + wire.size();
      const auto result = std::from_chars(wire.data(), end, field);
      if (result.ec != std::errc{} || (result.ptr != end && *result.ptr != ' '))
        return {};
      wire.remove_prefix(size_t(result.ptr - wire.data()) + (result.ptr != end));
    }

    const auto [minute, outgoing, incoming, mix, x, y, z, disk] = fields;
    const bool dawn = minute > 260 && minute < 460;
    const bool dusk = minute > 1020 && minute < 1225;
    if (!wire.empty() || (!dawn && !dusk) || mix < 0 || mix > 1000 ||
        outgoing < 0 || outgoing > 6 || incoming < 0 || incoming > 6 ||
        x < -10000 || x > 10000 || y < -10000 || y > 10000 || z < -10000 || z > 10000 ||
        disk < 0 || disk > 15708)
      return {};

    const float length = std::sqrt(float(x * x + y * y + z * z));
    if (length < 9000.0f || length > 11000.0f)
      return {};

    const float intensity = dawn
      ? smoothRamp(260.0f, 345.0f, float(minute)) * (1.0f - smoothRamp(380.0f, 460.0f, float(minute)))
      : smoothRamp(1020.0f, 1120.0f, float(minute)) * (1.0f - smoothRamp(1175.0f, 1225.0f, float(minute)));
    const float weatherMix = float(mix) * 0.001f;
    const auto weight = [&](int weather) {
      return intensity * ((outgoing == weather ? 1.0f - weatherMix : 0.0f)
        + (incoming == weather ? weatherMix : 0.0f));
    };

    Band result;
    result.dawn = dawn;
    result.sunDirection = { x / length, y / length, z / length };
    result.sunny = weight(0);
    result.extraSunny = weight(4);
    if (disk > 0) {
      const float radius = float(disk) * 0.0001f;
      // The disc is rasterized in the same sky matte. Preserve its interior and soften the seam.
      result.diskCos = std::cos(radius + 0.0015f);
      result.diskEdgeCos = std::cos(radius + 0.014f);
    }
    return result;
  }
}
