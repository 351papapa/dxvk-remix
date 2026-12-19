// SPDX-License-Identifier: MIT
//!variant water_underwater_filter.comp
//!end-variants

#include "rtx/pass/water_underwater_filter.h"

layout(binding = WATER_UNDERWATER_FILTER_INPUT)
Sampler2D InColorSampler;

layout(binding = WATER_UNDERWATER_FILTER_HISTORY_READ)
Texture2D<float4> HistoryRead;

layout(binding = WATER_UNDERWATER_FILTER_HISTORY_WRITE)
RWTexture2D<float4> HistoryWrite;

layout(binding = WATER_UNDERWATER_FILTER_OUTPUT)
RWTexture2D<float4> OutColorTexture;

layout(push_constant)
ConstantBuffer<WaterUnderwaterFilterArgs> cb;

float3 linearToSrgb(float3 c) {
  const float3 nonNegative = max(c, 0.0f);
  const float3 low = 12.92f * nonNegative;
  const float3 high = 1.055f * pow(nonNegative, 1.0f / 2.4f) - 0.055f;
  return lerp(high, low, 1.0f - step(0.0031308f, nonNegative));
}

float3 srgbToLinear(float3 c) {
  const float3 nonNegative = max(c, 0.0f);
  const float3 low = nonNegative / 12.92f;
  const float3 high = pow((nonNegative + 0.055f) / 1.055f, 2.4f);
  return lerp(high, low, 1.0f - step(0.04045f, nonNegative));
}

float2 waterSampleUv(float2 uv, float2 invSize, float time, float ripple, float speed) {
  const float phase = uv.y * 18.8495559f + time * 1.5f * speed;
  uv.x += sin(phase) * (ripple / 640.0f);
  return clamp(uv, 0.5f * invSize, 1.0f - 0.5f * invSize);
}

[shader("compute")]
[numthreads(WATER_UNDERWATER_FILTER_TILE_SIZE, WATER_UNDERWATER_FILTER_TILE_SIZE, 1)]
void main(uint2 pixel : SV_DispatchThreadID) {
  if (pixel.x >= cb.width || pixel.y >= cb.height) {
    return;
  }

  const float2 invSize = float2(cb.invWidth, cb.invHeight);
  const float2 uv = (float2(pixel) + 0.5f) * invSize;
  const float2 sampleUv = cb.ripple > 0.0f
    ? waterSampleUv(uv, invSize, cb.timeSeconds, cb.ripple, cb.rippleSpeed)
    : uv;

  const float4 inputColor = InColorSampler.SampleLevel(sampleUv, 0.0f);
  const bool gammaSpace = (cb.flags & WATER_UNDERWATER_FILTER_FLAG_GAMMA_SPACE) != 0u;
  const bool historyValid = (cb.flags & WATER_UNDERWATER_FILTER_FLAG_HISTORY_VALID) != 0u;
  const bool writeHistory = (cb.flags & WATER_UNDERWATER_FILTER_FLAG_WRITE_HISTORY) != 0u;

  float3 water = inputColor.rgb * saturate(float3(cb.tintR, cb.tintG, cb.tintB));
  if (gammaSpace) {
    water = linearToSrgb(water);
  }

  if (cb.feedbackWeight > 0.0f && historyValid) {
    water = lerp(water, HistoryRead.Load(int3(int2(pixel), 0)).rgb, cb.feedbackWeight);
  }

  if (writeHistory) {
    HistoryWrite[pixel] = float4(water, inputColor.a);
  }

  const float3 outputRgb = gammaSpace ? srgbToLinear(water) : water;
  OutColorTexture[pixel] = float4(outputRgb, inputColor.a);
}
