/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once
#include "../utility/shader_types.h"

struct WetnessArgs {

  float puddleCellSize = 2.8f;       // meters
  float puddleCoverage = 0.7f;
  float puddleMicroAmplitude = 0.03f; // meters
  float puddleAlbedoDarken = 0.25f;
  float puddleWaveStrength = 0.08f;
  float puddleWaveScale = 1.0f;

  float rippleGridScale = 8.5f;      // cells per world unit
  float rippleSpawnPeriod = 1.5f;    // seconds between drops per cell
  float rippleRadius = 1.0f;         // ring expansion speed multiplier

  uint padVehicle0 = 0;
  uint padVehicle1 = 0;
  uint padVehicle2 = 0;

  float dropDensity = 1.3f;
  float dropSize = 3.0f;
  float dropStrength = 5.0f;
  float dropRoughness = 2.7f;

  float streakGridScale = 12.0f;     // cells per object unit
  float streakCycle = 1.8f;          // seconds per slide run
  float streakLength = 0.4f;         // object units travelled per run
  float streakSize = 1.0f;           // head radius multiplier

  float waterWaveStrength = 0.5f;    // normal-wobble amplitude on water surfaces
  float waterWaveScale = 1.0f;       // wave size multiplier (larger = bigger, sparser chop)

  uint noRainNodeCount = 0;
  uint padNoRain0 = 0;
  uint padNoRain1 = 0;
  uint padNoRain2 = 0;
  uint respectNoRainZones = 0;
  uint padNoRain3 = 0;

  uint enabled = 0;

  float contactWetness = 1.0f;

  float weatherWetness = 1.0f;
  uint weatherWetnessActive = 0;

  float shoreOriginX = 0.0f;
  float shoreOriginY = 0.0f;
  float shoreInvSpacing = 0.0f;
  float shoreStrength = 0.0f;

  float puddleDepressionWeight = 0.3f;
  float puddleSlopeLimit = 0.053f;
  float puddleSlopeFeather = 2.4f;
  float puddleEdgeWidth = 0.025f;
  float puddleShoreWidth = 0.02f;
  float puddleShoreDarkening = 0.8f;
  float puddleRoughness = 0.035f;
  float puddleOcclusion = 0.5f;
  float puddleDetailDistance = 400.0f;
  float rainIntensity = 1.0f;
  float rainOcclusionMinHeight = 2.5f;
  float rainOcclusionFeather = 1.5f;
  uint rainMapEnabled = 0;
  uint rainMapResolution = 512;
  float rainMapOriginX = 0.0f;
  float rainMapOriginY = 0.0f;
  float rainMapExtent = 128.0f;
  float rainMapTexel = 0.25f;
  float rainMapTraceTop = 0.0f;
  float rainMapTraceBottom = 0.0f;
  float worldGroundMinRoughness = 0.0f;
  float noRainZoneFeatherMeters = 0.0f;
  float noRainZoneCornerRadiusMeters = 0.0f;
  uint pad2 = 0;
};

#define PETROL_PUDDLE_MAX_COUNT 8

struct PetrolPuddleEntry {
  vec4 posAndRadius; // xyz = world floor position, w = current active radius (world units)
  vec4 params;       // x = opacity [0..1], y = seed, z = burnChar [0..1], w = fadeErode [0..1]
};

struct PetrolPuddleArgs {
  PetrolPuddleEntry entries[PETROL_PUDDLE_MAX_COUNT];
  uint count;
  uint pad0;
  uint pad1;
  uint pad2;
};

#ifndef __cplusplus
float resolveWeatherWetness(uint tag, WetnessArgs wetness) {
  const float weatherAmount = (tag >> 24) == 2u ? wetness.weatherWetness : wetness.rainIntensity;
  return lerp(float(tag & 0xFFu) * (1.0f / 255.0f), saturate(weatherAmount),
              saturate(float(wetness.weatherWetnessActive) * (1.0f / 65535.0f)));
}
#endif

#ifdef __cplusplus
static_assert((sizeof(WetnessArgs) & 15) == 0);
static_assert(sizeof(WetnessArgs) == 240); // Shared C++/Slang frame-constant layout.
static_assert((sizeof(PetrolPuddleArgs) & 15) == 0);
static_assert(sizeof(PetrolPuddleArgs) == 272); // Shared C++/Slang frame-constant layout.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>
#include "rtx_option.h"

namespace dxvk {

struct WetnessOptions {
  friend class ImGUI;

  RTX_OPTION("rtx.wetness", bool, enabled, false, "Enable wet surface sheen, puddles, rain ripples, vehicle droplets and streaks.");
  RTX_OPTION("rtx.wetness", bool, respectNoRainZones, false, "Keep wetness out of native no-rain cullzones.");
  RTX_OPTION_ARGS("rtx.wetness", float, noRainZoneFeatherMeters, 0.0f, "Horizontal meters over which wet ground and puddles return beyond no-rain zones. 0 keeps a hard edge.",
                  args.minValue = 0.0f, args.maxValue = 100.0f);
  RTX_OPTION_ARGS("rtx.wetness", float, noRainZoneCornerRadiusMeters, 0.0f, "Meters to expand the dry ground footprint of each no-rain zone, rounding its outer corners. 0 keeps the original dry footprint.",
                  args.minValue = 0.0f, args.maxValue = 100.0f);
  RTX_OPTION("rtx.wetness", float, puddleCellSize, 2.8f, "Ground unevenness cell size in meters. Larger cells form broader puddles.");
  RTX_OPTION("rtx.wetness", float, puddleCoverage, 0.7f, "Water level at full wetness, from 0 to 1. Higher values flood more of the ground unevenness.");
  RTX_OPTION("rtx.wetness", float, puddleMicroAmplitude, 0.03f, "Height amplitude of small ground unevenness in meters.");
  RTX_OPTION("rtx.wetness", float, puddleAlbedoDarken, 0.25f, "Albedo multiplier reached under water at 2 cm depth.");
  RTX_OPTION("rtx.wetness", float, puddleWaveStrength, 0.08f, "Standing-water wind ripple normal strength. 0 disables wind ripples.");
  RTX_OPTION("rtx.wetness", float, puddleWaveScale, 1.0f, "Wind ripple wavelength multiplier. 1 starts at a 12 cm wavelength.");
  RTX_OPTION("rtx.wetness", float, puddleDepressionWeight, 0.3f, "Weight of measured ground depressions in the puddle water level.");
  RTX_OPTION("rtx.wetness", float, puddleSlopeLimit, 0.053f, "Ground grade at which puddles start to drain. 0.053 is a 5.3 percent grade.");
  RTX_OPTION("rtx.wetness", float, puddleSlopeFeather, 2.4f, "Slope fade width as a multiple of the slope limit.");
  RTX_OPTION("rtx.wetness", float, puddleEdgeWidth, 0.025f, "Water depth in meters over which a puddle edge becomes fully covered.");
  RTX_OPTION("rtx.wetness", float, puddleShoreWidth, 0.02f, "Height in meters of the damp band above the puddle water line.");
  RTX_OPTION("rtx.wetness", float, puddleShoreDarkening, 0.8f, "Albedo multiplier of the damp puddle shore.");
  RTX_OPTION("rtx.wetness", float, worldGroundMinRoughness, 0.0f, "Minimum base roughness for rain-wet static world ground, capped at the dry material roughness. Standing water uses its own roughness. 0 disables the floor.");
  RTX_OPTION("rtx.wetness", float, puddleRoughness, 0.035f, "Roughness of standing water, from 0 to 1.");
  RTX_OPTION("rtx.wetness", float, puddleOcclusion, 0.5f, "How strongly static overhead cover suppresses puddles, from 0 to 1.");
  RTX_OPTION("rtx.wetness", float, puddleDetailDistance, 400.0f, "Maximum puddle shading distance in meters.");
  RTX_OPTION("rtx.wetness", bool, rainMapEnabled, false, "Measure static ground height, depressions, slope and rain cover around the camera when the surface can be wet. Puddles fade out at the map boundary.");
  RTX_OPTION("rtx.wetness", uint32_t, rainMapResolution, 512, "Rain map texels per side, from 64 to 2048. Increasing resolution increases ray queries and memory use.");
  RTX_OPTION("rtx.wetness", float, rainMapExtent, 128.0f, "Side length of the rain map in meters. Larger extents cover more ground at lower spatial precision.");
  RTX_OPTION("rtx.wetness", float, rainMapTraceAbove, 100.0f, "Rain map trace height above the camera, in meters.");
  RTX_OPTION("rtx.wetness", float, rainMapTraceBelow, 60.0f, "Rain map trace depth below the camera, in meters.");
  RTX_OPTION("rtx.wetness", float, rainOcclusionMinHeight, 2.5f, "Minimum cover height above ground in meters. Lower obstacles do not act as roofs.");
  RTX_OPTION("rtx.wetness", float, rainOcclusionFeather, 1.5f, "Rain cover blur radius in meters, capped at 12 map texels.");
  RTX_OPTION("rtx.wetness", bool, surfaceRetentionEnabled, false, "Keep authored surface wetness after rain stops, then dry it gradually. Rain impacts continue to follow the current rainfall.");
  RTX_OPTION("rtx.wetness", float, surfaceHoldSeconds, 90.0f, "Seconds surface wetness is held after rain stops.");
  RTX_OPTION("rtx.wetness", float, surfaceDrySeconds, 120.0f, "Seconds to dry retained surface wetness after the hold period.");

  RTX_OPTION("rtx.wetness", float, rippleGridScale, 8.5f, "Road ripple cells per world unit. Higher = more, smaller rings.");
  RTX_OPTION("rtx.wetness", float, rippleSpawnPeriod, 1.5f, "Seconds between raindrops per road cell. Higher = sparser.");
  RTX_OPTION("rtx.wetness", float, rippleRadius, 1.0f, "Road ripple ring expansion speed multiplier.");

  RTX_OPTION("rtx.wetness", float, dropDensity, 1.3f, "Vehicle droplet density multiplier.");
  RTX_OPTION("rtx.wetness", float, dropSize, 3.0f, "Vehicle droplet size multiplier.");
  RTX_OPTION("rtx.wetness", float, dropStrength, 5.0f, "Vehicle droplet visibility strength.");
  RTX_OPTION("rtx.wetness", float, dropRoughness, 2.7f, "Vehicle droplet roughness contribution.");

  RTX_OPTION("rtx.wetness", float, streakGridScale, 12.0f, "Streak grid cells per object unit.");
  RTX_OPTION("rtx.wetness", float, streakCycle, 1.8f, "Seconds per streak slide run.");
  RTX_OPTION("rtx.wetness", float, streakLength, 0.4f, "Object units a streak travels per run.");
  RTX_OPTION("rtx.wetness", float, streakSize, 1.0f, "Streak head size multiplier.");

  RTX_OPTION("rtx.wetness", float, waterWaveStrength, 0.5f, "Water (AnimatedWater) micro-wave normal wobble amplitude. 0 = off.");
  RTX_OPTION("rtx.wetness", float, waterWaveScale, 1.0f, "Water (AnimatedWater) micro-wave size multiplier. Larger = bigger, sparser chop.");
  RTX_OPTION_FLAG("rtx.wetness", std::string, petrolPuddles, std::string(""), RtxOptionFlags::NoSave,
                  "Active Molotov spilled-petrol ground puddles (pipe-separated x,y,z,radius,seed,ageSec,lifeSec,opacity).");

public:
  static void fillPetrolPuddleParams(PetrolPuddleArgs& args, uint64_t nowMs) {
    args = {};

    struct ParsedPuddle {
      float x = 0.0f;
      float y = 0.0f;
      float z = 0.0f;
      float radius = 6.0f;
      float seed = 0.0f;
      float initialAgeSec = 0.0f;
      float lifeSec = 24.0f;
      float opacity = 0.92f;
      uint64_t recvMs = 0;
    };

    static std::mutex s_mutex;
    static std::string s_lastRaw;
    static std::vector<ParsedPuddle> s_parsed;

    const std::string& raw = petrolPuddles();
    std::lock_guard<std::mutex> lock(s_mutex);

    if (raw != s_lastRaw) {
      s_lastRaw = raw;
      s_parsed.clear();

      if (!raw.empty()) {
        size_t pos = 0;
        while (pos < raw.size() && s_parsed.size() < PETROL_PUDDLE_MAX_COUNT) {
          size_t sep = raw.find_first_of("|;", pos);
          if (sep == std::string::npos) {
            sep = raw.size();
          }
          if (sep > pos) {
            const std::string token = raw.substr(pos, sep - pos);
            float vals[8] = {};
            int count = 0;
            const char* p = token.c_str();
            while (count < 8 && *p) {
              char* end = nullptr;
              vals[count] = std::strtof(p, &end);
              if (end == p) {
                break;
              }
              ++count;
              p = end;
              while (*p == ',' || *p == ' ' || *p == '\t') {
                ++p;
              }
            }
            if (count >= 4 && std::isfinite(vals[0]) && std::isfinite(vals[1]) &&
                std::isfinite(vals[2]) && std::isfinite(vals[3])) {
              ParsedPuddle pp;
              pp.x = vals[0];
              pp.y = vals[1];
              pp.z = vals[2];
              pp.radius = std::clamp(vals[3], 0.5f, 20.0f);
              pp.seed = (count >= 5 && std::isfinite(vals[4])) ? vals[4] : float(s_parsed.size() * 13 + 1);
              pp.initialAgeSec = (count >= 6 && std::isfinite(vals[5])) ? std::max(0.0f, vals[5]) : 0.0f;
              pp.lifeSec = (count >= 7 && std::isfinite(vals[6])) ? std::clamp(vals[6], 1.0f, 120.0f) : 24.0f;
              pp.opacity = (count >= 8 && std::isfinite(vals[7])) ? std::clamp(vals[7], 0.0f, 1.0f) : 0.92f;
              pp.recvMs = nowMs;
              s_parsed.push_back(pp);
            }
          }
          pos = (sep < raw.size()) ? (sep + 1) : raw.size();
        }
      }
    }

    uint32_t outCount = 0;
    for (const auto& pp : s_parsed) {
      if (outCount >= PETROL_PUDDLE_MAX_COUNT) {
        break;
      }
      const float elapsedSec = (nowMs >= pp.recvMs) ? float(nowMs - pp.recvMs) * 0.001f : 0.0f;
      const float ageSec = pp.initialAgeSec + elapsedSec;
      if (ageSec >= pp.lifeSec) {
        continue;
      }

      // Phase 1 (0..0.85s): spilled liquid petrol rapidly splashes & spreads outward across the burn zone
      const float spreadDur = std::min(0.85f, pp.lifeSec * 0.08f);
      float spread = 1.0f;
      if (ageSec < spreadDur) {
        const float u = std::clamp(ageSec / std::max(0.05f, spreadDur), 0.0f, 1.0f);
        const float inv = 1.0f - u;
        spread = 0.14f + 0.86f * (1.0f - inv * inv * std::sqrt(inv));
      }

      // Phase 2 (charStart..charEnd): as Molotov flames consume the fuel (~2.8s..7.6s), wet iridescent
      // petrol organically chars into a rough matte-black scorch mark right as the fire dies out.
      const float charStart = std::min(2.8f, pp.lifeSec * 0.14f);
      const float charEnd   = std::min(7.6f, pp.lifeSec * 0.36f);
      float burnChar = 0.0f;
      if (ageSec > charStart) {
        const float cu = std::clamp((ageSec - charStart) / std::max(0.25f, charEnd - charStart), 0.0f, 1.0f);
        burnChar = cu * cu * (3.0f - 2.0f * cu);
      }

      // Phase 3 (fadeStart..lifeSec): after lingering as charred black soot, slowly erode & fade away.
      float opacity = pp.opacity;
      float fadeErode = 0.0f;
      if (ageSec < 0.22f) {
        opacity *= (0.18f + 0.82f * (ageSec / 0.22f));
      } else {
        const float fadeStart = std::min(pp.lifeSec * 0.80f, std::max(charEnd + 2.5f, pp.lifeSec * 0.58f));
        if (ageSec > fadeStart) {
          const float u = std::clamp((ageSec - fadeStart) / std::max(0.25f, pp.lifeSec - fadeStart), 0.0f, 1.0f);
          opacity *= std::pow(1.0f - u, 1.15f);
          fadeErode = u;
        }
      }

      if (opacity <= 0.004f) {
        continue;
      }

      auto& dst = args.entries[outCount++];
      dst.posAndRadius = vec4(pp.x, pp.y, pp.z, pp.radius * spread);
      dst.params = vec4(opacity, pp.seed, burnChar, fadeErode);
    }

    args.count = outCount;
  }

  static void fillShaderParams(WetnessArgs& args) {
    args.enabled = enabled();
    args.respectNoRainZones = respectNoRainZones();
    args.noRainZoneFeatherMeters = noRainZoneFeatherMeters();
    args.noRainZoneCornerRadiusMeters = noRainZoneCornerRadiusMeters();
    args.puddleCellSize = puddleCellSize();
    args.puddleCoverage = puddleCoverage();
    args.puddleMicroAmplitude = puddleMicroAmplitude();
    args.puddleAlbedoDarken = puddleAlbedoDarken();
    args.puddleWaveStrength = puddleWaveStrength();
    args.puddleWaveScale = puddleWaveScale();
    args.puddleDepressionWeight = puddleDepressionWeight();
    args.puddleSlopeLimit = puddleSlopeLimit();
    args.puddleSlopeFeather = puddleSlopeFeather();
    args.puddleEdgeWidth = puddleEdgeWidth();
    args.puddleShoreWidth = puddleShoreWidth();
    args.puddleShoreDarkening = puddleShoreDarkening();
    args.worldGroundMinRoughness = worldGroundMinRoughness();
    args.puddleRoughness = puddleRoughness();
    args.puddleOcclusion = puddleOcclusion();
    args.puddleDetailDistance = puddleDetailDistance();

    args.rippleGridScale = rippleGridScale();
    args.rippleSpawnPeriod = rippleSpawnPeriod();
    args.rippleRadius = rippleRadius();

    args.dropDensity = dropDensity();
    args.dropSize = dropSize();
    args.dropStrength = dropStrength();
    args.dropRoughness = dropRoughness();

    args.streakGridScale = streakGridScale();
    args.streakCycle = streakCycle();
    args.streakLength = streakLength();
    args.streakSize = streakSize();
    args.waterWaveStrength = waterWaveStrength();
    args.waterWaveScale = waterWaveScale();
    args.weatherWetness = 1.0f;
    args.weatherWetnessActive = 0u;
    args.shoreOriginX = 0.0f;
    args.shoreOriginY = 0.0f;
    args.shoreInvSpacing = 0.0f;
    args.shoreStrength = 0.0f;
  }

  static void sanitizePuddleParams(WetnessArgs& args) {
    const auto finite = [](float value, float fallback, float low, float high) {
      return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
    };
    args.noRainZoneFeatherMeters = finite(args.noRainZoneFeatherMeters, 0.0f, 0.0f, 100.0f);
    args.noRainZoneCornerRadiusMeters = finite(args.noRainZoneCornerRadiusMeters, 0.0f, 0.0f, 100.0f);
    args.puddleCellSize = finite(args.puddleCellSize, 2.8f, 0.01f, 1000.0f);
    args.puddleCoverage = finite(args.puddleCoverage, 0.7f, 0.0f, 1.0f);
    args.puddleMicroAmplitude = finite(args.puddleMicroAmplitude, 0.03f, 0.0001f, 1.0f);
    args.puddleDepressionWeight = finite(args.puddleDepressionWeight, 0.3f, 0.0f, 10.0f);
    args.puddleSlopeLimit = finite(args.puddleSlopeLimit, 0.053f, 0.0001f, 1.0f);
    args.puddleSlopeFeather = finite(args.puddleSlopeFeather, 2.4f, 0.001f, 10.0f);
    args.puddleEdgeWidth = finite(args.puddleEdgeWidth, 0.025f, 0.0001f, 1.0f);
    args.puddleShoreWidth = finite(args.puddleShoreWidth, 0.02f, 0.0001f, 1.0f);
    args.puddleShoreDarkening = finite(args.puddleShoreDarkening, 0.8f, 0.0f, 1.0f);
    args.puddleAlbedoDarken = finite(args.puddleAlbedoDarken, 0.25f, 0.0f, 1.0f);
    args.worldGroundMinRoughness = finite(args.worldGroundMinRoughness, 0.0f, 0.0f, 1.0f);
    args.puddleRoughness = finite(args.puddleRoughness, 0.035f, 0.0f, 1.0f);
    args.puddleOcclusion = finite(args.puddleOcclusion, 0.5f, 0.0f, 1.0f);
    args.puddleDetailDistance = finite(args.puddleDetailDistance, 400.0f, 0.0f, 10000.0f);
    args.puddleWaveStrength = finite(args.puddleWaveStrength, 0.08f, 0.0f, 2.0f);
    args.puddleWaveScale = finite(args.puddleWaveScale, 1.0f, 0.01f, 100.0f);
  }

};

} // namespace dxvk
#endif
