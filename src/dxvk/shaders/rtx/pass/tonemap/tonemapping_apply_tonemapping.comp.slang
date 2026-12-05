/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/tonemap/tonemapping.slangh"
#include "rtx/pass/tonemap/tonemapping_noise.slangh"
#include "rtx/pass/tonemap/vc_daylight_sky_display.h"
#include "rtx/utility/math.slangh"
#include "rtx/utility/color.slangh"

[[vk::binding(TONEMAPPING_APPLY_BLUE_NOISE_TEXTURE_INPUT)]]
Texture2DArray BlueNoise;

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_COLOR_INPUT)]]
RWTexture2D<float4> InColorBuffer;

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_EXPOSURE_INPUT)]]
RWTexture1D<float> InExposure;

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_COLOR_OUTPUT)]]
RWTexture2D<float4> OutColorBuffer;

[[vk::binding(TONEMAPPING_APPLY_PRIMARY_DEPTH_INPUT)]]
Texture2D<float> PrimaryLinearViewZ;
layout(r16ui, binding = TONEMAPPING_APPLY_SHARED_FLAGS_INPUT)
Texture2D<uint16_t> SharedFlags;
[[vk::binding(TONEMAPPING_APPLY_ALPHA_GBUFFER_INPUT)]]
Texture2D<uint4> AlphaBlendGBuffer;
[[vk::binding(TONEMAPPING_APPLY_SECONDARY_HIT_INPUT)]]
Texture2D<float> SecondaryHitDistance;

layout(push_constant)
ConstantBuffer<VcDisplayToneMappingArgs> display;
#define cb display.tone

bool doubleSkyMiss(int2 p) {
  if (PrimaryLinearViewZ[p] != display.missLinearViewZ)
    return false;
  const uint f = uint(SharedFlags[p]);
  return (f & 0x186u) == 0x182u && SecondaryHitDistance[p] <= 0.0f &&
    (display.checkAlphaSurface == 0u || (AlphaBlendGBuffer[p].y & 0xffffu) == 0u);
}

float farSkyEdgeCoverage(int2 p, float2 renderPos, uint2 renderSize, uint2 outputSize) {
  // The upscaled color can still contain some sky just inside a real far-ocean hit.
  // Measure its distance to a verified double-miss footprint in output pixels.
  const float2 scale = float2(outputSize) / float2(renderSize);
  const int2 directions[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
  float distance = 2.0f;
  [unroll] for (int i = 0; i < 4; ++i) {
    [unroll] for (int step = 1; step <= 2; ++step) {
      const int2 q = clamp(p + step * directions[i], int2(0), int2(renderSize) - 1);
      const float2 offset = max(abs(renderPos - (float2(q) + 0.5f)) - 0.5f, 0.0f) * scale;
      const float d = max(offset.x, offset.y);
      if (d < distance && doubleSkyMiss(q))
        distance = d;
    }
  }
  return 1.0f - smoothstep(0.75f, 2.0f, distance);
}

float3 applyDaylightSkyShoulder(float3 color, uint2 pixel, uint2 outputSize)
{
  float brightest = max(color.r, max(color.g, color.b));
  if (display.daylightWeight <= 0.0f || brightest <= display.shoulderKnee)
    return color;

  uint2 renderSize;
  PrimaryLinearViewZ.GetDimensions(renderSize.x, renderSize.y);
  float2 uv = (float2(pixel) + 0.5f) / float2(outputSize);
  // The GBuffer was traced on this frame's jittered sample grid. Match the
  // upscaler's OutputToInput convention (in texel edge coordinates here).
  const float2 renderPos = uv * float2(renderSize) + float2(display.pixelJitterX, display.pixelJitterY);
  uint2 gbufferPixel = uint2(clamp(floor(renderPos), 0.0f, float2(renderSize - 1u)));
  const float depth = PrimaryLinearViewZ[gbufferPixel];
  const uint flags = uint(SharedFlags[gbufferPixel]);
  if ((flags & (1u << 2)) != 0u)
    return color;
  // The distant VC ocean can replace its two paths with sky. Respect scene geometry on
  // its secondary branch: a positive secondary distance belongs to a real hit.
  const uint psr = (flags >> 7) & 3u;
  if (psr != 0u && (psr != 3u || (flags & (1u << 1)) == 0u || SecondaryHitDistance[gbufferPixel] > 0.0f))
    return color;
  // AlphaBlendSurface::pack stores its positive hit distance in the low half of Y.
  if (display.checkAlphaSurface != 0u && (AlphaBlendGBuffer[gbufferPixel].y & 0xffffu) != 0u)
    return color;

  float weight = display.daylightWeight;
  if (depth != display.missLinearViewZ) {
    // Measured far shore samples have primary depth 980-1065 VC units, two PSR
    // paths, and a true secondary sky miss. Near materials and unblended water
    // keep their original display values, as do pixels below the display peak.
    if (psr != 3u || depth <= 750.0f || brightest <= 1.0f)
      return color;
    weight *= smoothstep(750.0f, 900.0f, depth) *
      saturate((brightest - 1.0f) / (1.0f - display.shoulderKnee)) *
      farSkyEdgeCoverage(int2(gbufferPixel), renderPos, renderSize, outputSize);
  }

  const float headroom = display.shoulderCeiling - display.shoulderKnee;
  const float excess = brightest - display.shoulderKnee;
  const float compressed = display.shoulderKnee + headroom * (excess / (headroom + excess));
  return color * lerp(1.0f, compressed / brightest, weight);
}

float3 applyToneMapping(float3 color, uint2 pixelPosition, uint2 outputSize)
{
  color *= getExposure(InExposure, cb.enableAutoExposure, cb.exposureFactor);

  if (cb.toneMappingEnabled != 0)
  {
    color = tonemap(color, cb.tonemapPeak, cb.tonemapPrimaries, cb.grade);
  }
  else
  {
    color = applyDaylightSkyShoulder(color, pixelPosition, outputSize);
  }

  if (cb.performSRGBConversion > 0)
  {
    color = linearToGamma(color);
  }

  // Dither only when this pass encodes to gamma. Linear-space dither would be
  // amplified in the near-black toe by the later sRGB encode in srgb_dither.
  return ditherTo8Bit(
    color,
    pixelPosition,
    cb.frameIndex,
    cb.performSRGBConversion > 0 && cb.ditherMode != ditherModeNone,
    cb.ditherMode == ditherModeSpatialTemporal
  );
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 threadId : SV_DispatchThreadID)
{
  uint width;
  uint height;
  OutColorBuffer.GetDimensions(width, height);
  if (threadId.x >= width || threadId.y >= height)
  {
    return;
  }

  float3 inputColor = imageLoad(InColorBuffer, threadId).xyz;

  float3 outputColor = applyToneMapping(inputColor, threadId, uint2(width, height));

  // Clamp outputColor to avoid problems with NIS. HDR output keeps everything up to the peak
  // (relative to paper white) for the encode at present.
  outputColor = cb.hdrOutput != 0
    ? clamp(outputColor, 0.0f, max(cb.tonemapPeak, 1.0f))
    : saturate(outputColor);

  OutColorBuffer[threadId] = vec4(outputColor, 1.0f);
}
