#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dxvk {

  // Packs an RGBA8 sRGB image into NUMOS's NMON binary moon map format (2:1 equirectangular,
  // linear albedo normalized to mean = 1 / kMoonAlbedoRange, flat 0 km height in alpha).
  // Supports both 2:1 equirectangular maps and square/circular moon disc sprites via
  // orthographic inverse projection onto the near hemisphere (mirrored cleanly on the back
  // hemisphere so mipmap generation never bleeds dark limb borders).
  inline bool buildCustomMoonNmonFromRgba8(
    const uint8_t* rgba,
    uint32_t width,
    uint32_t height,
    std::vector<uint8_t>& outNmon) {
    outNmon.clear();
    if (rgba == nullptr || width < 2u || height < 2u) {
      return false;
    }

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kMoonAlbedoRange = 3.5;

    auto srgbToLinear = [](uint8_t byte) -> double {
      const double c = double(byte) * (1.0 / 255.0);
      return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    };

    auto sampleLinearBilinear = [&](double fx, double fy) -> std::array<double, 3> {
      const double cx = std::clamp(fx, 0.0, double(width - 1u));
      const double cy = std::clamp(fy, 0.0, double(height - 1u));
      const uint32_t x0 = uint32_t(std::floor(cx));
      const uint32_t y0 = uint32_t(std::floor(cy));
      const uint32_t x1 = std::min(x0 + 1u, width - 1u);
      const uint32_t y1 = std::min(y0 + 1u, height - 1u);
      const double tx = cx - double(x0);
      const double ty = cy - double(y0);

      auto loadPx = [&](uint32_t x, uint32_t y) -> std::array<double, 3> {
        const uint8_t* p = rgba + (size_t(y) * width + x) * 4u;
        return { srgbToLinear(p[0]), srgbToLinear(p[1]), srgbToLinear(p[2]) };
      };
      const auto c00 = loadPx(x0, y0);
      const auto c10 = loadPx(x1, y0);
      const auto c01 = loadPx(x0, y1);
      const auto c11 = loadPx(x1, y1);
      std::array<double, 3> out {};
      for (int c = 0; c < 3; ++c) {
        const double top = c00[c] * (1.0 - tx) + c10[c] * tx;
        const double bot = c01[c] * (1.0 - tx) + c11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
      }
      return out;
    };

    const bool isEquirectangular = std::abs(int(width) - 2 * int(height)) <= 2;

    uint32_t outW = 0;
    uint32_t outH = 0;
    std::vector<double> linearRgb;

    if (isEquirectangular) {
      // Preserve source resolution up to 1024x512 (matching NUMOS's built-in moon atlas cap).
      outW = std::min(width, 1024u);
      outH = std::max(outW / 2u, 1u);
      linearRgb.resize(size_t(outW) * outH * 3u);
      for (uint32_t y = 0; y < outH; ++y) {
        const double sy = (double(y) + 0.5) * double(height) / double(outH) - 0.5;
        for (uint32_t x = 0; x < outW; ++x) {
          const double sx = (double(x) + 0.5) * double(width) / double(outW) - 0.5;
          const auto rgb = sampleLinearBilinear(sx, sy);
          double* dst = &linearRgb[(size_t(y) * outW + x) * 3u];
          dst[0] = rgb[0];
          dst[1] = rgb[1];
          dst[2] = rgb[2];
        }
      }
    } else {
      // Square / circular moon disc sprite -> equirectangular map.
      uint32_t pow2H = 256u;
      const uint32_t srcMax = std::max(width, height);
      while (pow2H < srcMax && pow2H < 512u) {
        pow2H *= 2u;
      }
      outH = pow2H;
      outW = outH * 2u;
      linearRgb.resize(size_t(outW) * outH * 3u);

      // Detect the bright non-transparent disc bounding box so circular sprites with black
      // corners or margins fill the moon sphere cleanly without dark limb halos.
      double maxVal = 0.0;
      for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
          const uint8_t* p = rgba + (size_t(y) * width + x) * 4u;
          const double a = double(p[3]) * (1.0 / 255.0);
          const double l = (0.2126 * double(p[0]) + 0.7152 * double(p[1]) + 0.0722 * double(p[2])) * (1.0 / 255.0);
          maxVal = std::max(maxVal, l * a);
        }
      }
      const double threshold = std::max(0.08 * maxVal, 0.02);
      uint32_t minX = width, maxX = 0, minY = height, maxY = 0;
      for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
          const uint8_t* p = rgba + (size_t(y) * width + x) * 4u;
          const double a = double(p[3]) * (1.0 / 255.0);
          const double l = (0.2126 * double(p[0]) + 0.7152 * double(p[1]) + 0.0722 * double(p[2])) * (1.0 / 255.0);
          if (l * a >= threshold) {
            minX = std::min(minX, x);
            maxX = std::max(maxX, x);
            minY = std::min(minY, y);
            maxY = std::max(maxY, y);
          }
        }
      }

      double cx = 0.5 * double(width);
      double cy = 0.5 * double(height);
      double rSample = 0.48 * double(std::min(width, height));
      if (maxX > minX && maxY > minY) {
        cx = 0.5 * double(minX + maxX + 1u);
        cy = 0.5 * double(minY + maxY + 1u);
        const double rBox = 0.5 * double(std::min(maxX - minX + 1u, maxY - minY + 1u));
        // Inset slightly inside the detected disc so antialiased outer edge pixels never bleed in.
        rSample = rBox * 0.96;
      }

      for (uint32_t y = 0; y < outH; ++y) {
        const double v = (double(y) + 0.5) / double(outH);
        const double lat = (0.5 - v) * kPi;
        const double cosLat = std::cos(lat);
        const double sinLat = std::sin(lat);
        for (uint32_t x = 0; x < outW; ++x) {
          const double u = (double(x) + 0.5) / double(outW);
          const double lon = (u - 0.5) * 2.0 * kPi;
          const double absLon = std::abs(lon);
          const double lonFront = absLon <= 0.5 * kPi ? lon : std::copysign(kPi - absLon, lon);
          const double dx = cosLat * std::sin(lonFront);
          const double dy = sinLat;
          const double sx = cx + dx * rSample - 0.5;
          const double sy = cy - dy * rSample - 0.5;
          const auto rgb = sampleLinearBilinear(sx, sy);
          double* dst = &linearRgb[(size_t(y) * outW + x) * 3u];
          dst[0] = rgb[0];
          dst[1] = rgb[1];
          dst[2] = rgb[2];
        }
      }
    }

    // Normalize linear RGB so near-side projected luminance averages 1.0 before dividing by kMoonAlbedoRange.
    double lumSum = 0.0;
    double weightSum = 0.0;
    for (uint32_t y = 0; y < outH; ++y) {
      const double lat = (0.5 - (double(y) + 0.5) / double(outH)) * kPi;
      const double cosLat = std::cos(lat);
      for (uint32_t x = 0; x < outW; ++x) {
        const double lon = ((double(x) + 0.5) / double(outW) - 0.5) * 2.0 * kPi;
        if (std::abs(lon) >= 0.5 * kPi) {
          continue;
        }
        const double w = cosLat * cosLat * std::cos(lon);
        const double* p = &linearRgb[(size_t(y) * outW + x) * 3u];
        const double lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        lumSum += lum * w;
        weightSum += w;
      }
    }
    const double meanLum = weightSum > 0.0 ? std::max(lumSum / weightSum, 1e-6) : 1.0;
    const double scale = 1.0 / (meanLum * kMoonAlbedoRange);

    const size_t pixelCount = size_t(outW) * outH;
    outNmon.resize(16u + pixelCount * 4u);
    outNmon[0] = 'N';
    outNmon[1] = 'M';
    outNmon[2] = 'O';
    outNmon[3] = 'N';
    const uint32_t headerWords[3] = { 1u, outW, outH };
    std::memcpy(outNmon.data() + 4u, headerWords, sizeof(headerWords));

    uint8_t* dst = outNmon.data() + 16u;
    for (size_t i = 0; i < pixelCount; ++i) {
      const double* p = &linearRgb[i * 3u];
      for (int c = 0; c < 3; ++c) {
        const double q = std::clamp(p[c] * scale, 0.0, 1.0) * 255.0 + 0.5;
        dst[i * 4u + c] = uint8_t(std::clamp(q, 0.0, 255.0));
      }
      dst[i * 4u + 3u] = 128u;  // flat 0 km relief
    }
    return true;
  }

}  // namespace dxvk
