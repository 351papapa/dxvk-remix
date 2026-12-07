#include "depth_ribbon.h"

layout(binding = DEPTH_RIBBON_LINEAR_VIEW_Z)
Texture2D<float> PrimaryViewZ;

layout(binding = DEPTH_RIBBON_CLOUD_RENDER)
Texture2D<float4> CloudRender;

layout(binding = DEPTH_RIBBON_CLOUD_DEPTH)
Texture2D<float4> CloudDepth;

layout(push_constant)
ConstantBuffer<DepthRibbonArgs> cb;

// Matches NUMOS numosCloudDepthVisibility (numos_host.slangh): share of the marched cloud
// sitting between the camera and a surface at surfaceKm. entryKm < 0 means no cloud on this ray.
float depthRibbonCloudVisibility(float entryKm, float meanKm, float surfaceKm, float cloudAlpha) {
  if (entryKm < 0.0f) {
    return 0.0f;
  }

  const float depthKm = surfaceKm - entryKm;
  if (depthKm <= 0.0f) {
    return 0.0f;
  }

  const float effectiveMeanKm = (meanKm > 0.0f) ? meanKm : entryKm;
  const float muKm = max(effectiveMeanKm - entryKm, 1e-4f);

  if (cloudAlpha < 1e-4f) {
    return saturate(depthKm / (2.0f * muKm));
  }

  const float tau = -log(max(1.0f - cloudAlpha, 1e-6f));
  const float g = (tau < 0.3f)
    ? 2.0f * (1.0f + tau * (1.0f / 6.0f))
    : tau * cloudAlpha / max(cloudAlpha - tau * (1.0f - cloudAlpha), 1e-6f);
  const float spanKm = muKm * g;

  if (depthKm >= spanKm) {
    return 1.0f;
  }

  const float frontAlpha = 1.0f - exp(-tau * depthKm / spanKm);
  return saturate(frontAlpha / cloudAlpha);
}

[shader("fragment")]
float4 main(float4 screenPosition : SV_Position, float3 viewPos : TEXCOORD0, float opacity : TEXCOORD1) : SV_Target {
  uint width;
  uint height;
  PrimaryViewZ.GetDimensions(width, height);

  // Final output is unjittered. The primary hit was sampled on the jittered render grid.
  const int2 depthLast = int2(width, height) - 1;
  const float2 screenUV = screenPosition.xy * cb.inverseOutputExtent;
  const float2 depthPosition = screenUV * float2(width, height);
  const int2 depthPixel = clamp(int2(depthPosition + cb.depthPixelJitter), int2(0, 0), depthLast);
  const float sceneViewZ = PrimaryViewZ.Load(int3(depthPixel, 0));
  if (sceneViewZ != cb.missedViewZ && isfinite(sceneViewZ) && abs(viewPos.z) > abs(sceneViewZ)) {
    discard;
  }

  if (cb.cloudsValid != 0u && cb.invWorldUnitsPerKm > 0.0f) {
    uint cloudWidth;
    uint cloudHeight;
    CloudRender.GetDimensions(cloudWidth, cloudHeight);
    if (cloudWidth > 0u && cloudHeight > 0u) {
      const float surfaceKm = length(viewPos) * cb.invWorldUnitsPerKm;
      // CloudRender and CloudDepth are marched on unjittered rays at internal render resolution.
      // Compute occlusion per texel before bilinear blending so sentinel entryKm (-1) is never interpolated.
      const int2 cloudLast = int2(cloudWidth, cloudHeight) - 1;
      const float2 cloudPos = screenUV * float2(cloudWidth, cloudHeight) - 0.5f;
      const float2 cloudFloor = floor(cloudPos);
      const float2 f = saturate(cloudPos - cloudFloor);
      const int2 base = int2(cloudFloor);

      float cloudOcclusion = 0.0f;
      [unroll]
      for (int dy = 0; dy < 2; ++dy) {
        const float wy = (dy == 0) ? (1.0f - f.y) : f.y;
        [unroll]
        for (int dx = 0; dx < 2; ++dx) {
          const float wx = (dx == 0) ? (1.0f - f.x) : f.x;
          const int2 coord = clamp(base + int2(dx, dy), int2(0, 0), cloudLast);
          const float tapTransmittance = CloudRender.Load(int3(coord, 0)).a;
          const float tapAlpha = saturate(1.0f - tapTransmittance);
          if (tapAlpha > 0.0f) {
            const float2 tapDepth = CloudDepth.Load(int3(coord, 0)).xy;
            const float tapVis = depthRibbonCloudVisibility(tapDepth.x, tapDepth.y, surfaceKm, tapAlpha);
            cloudOcclusion += (wx * wy) * saturate(tapAlpha * tapVis);
          }
        }
      }

      opacity *= saturate(1.0f - cloudOcclusion);
      if (opacity <= 1e-4f) {
        discard;
      }
    }
  }

  return float4(1.0f, 1.0f, 1.0f, opacity);
}
