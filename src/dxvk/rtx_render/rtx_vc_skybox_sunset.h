#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <string_view>

namespace dxvk::vc_skybox_sunset {
  inline constexpr char kGameValue[] = "__vc.skyboxSunset.v1";
  inline constexpr int kDawnStart = 5 * 60;
  inline constexpr int kDawnEnd = 6 * 60;
  inline constexpr int kDuskStart = 18 * 60;
  inline constexpr int kDuskEnd = 19 * 60;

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
    const bool dawn = minute > kDawnStart && minute < kDawnEnd;
    const bool dusk = minute > kDuskStart && minute < kDuskEnd;
    if (!wire.empty() || (!dawn && !dusk) || mix < 0 || mix > 1000 ||
        outgoing < 0 || outgoing > 6 || incoming < 0 || incoming > 6 ||
        x < -10000 || x > 10000 || y < -10000 || y > 10000 || z < -10000 || z > 10000 ||
        disk < 0 || disk > 15708)
      return {};

    const float length = std::sqrt(float(x * x + y * y + z * z));
    if (length < 9000.0f || length > 11000.0f)
      return {};

    const float clockMinute = static_cast<float>(minute);
    const float rise = dawn ? static_cast<float>(kDawnStart) : static_cast<float>(kDuskStart);
    const float end = dawn ? static_cast<float>(kDawnEnd) : static_cast<float>(kDuskEnd);
    const float intensity = smoothRamp(rise, rise + (dawn ? 20.0f : 19.0f), clockMinute) *
      (1.0f - smoothRamp(end - (dawn ? 12.0f : 10.0f), end, clockMinute));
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
