#include "depth_ribbon.h"

layout(binding = DEPTH_RIBBON_LINEAR_VIEW_Z)
Texture2D<float> PrimaryViewZ;

layout(push_constant)
ConstantBuffer<DepthRibbonArgs> cb;

[shader("fragment")]
float4 main(float4 screenPosition : SV_Position, float viewZ : TEXCOORD0, float opacity : TEXCOORD1) : SV_Target {
  uint width;
  uint height;
  PrimaryViewZ.GetDimensions(width, height);

  // Final output is unjittered. The primary hit was sampled on the jittered render grid.
  const int2 depthLast = int2(width, height) - 1;
  const float2 depthPosition = screenPosition.xy * cb.inverseOutputExtent * float2(width, height);
  const int2 depthPixel = clamp(int2(depthPosition + cb.depthPixelJitter), int2(0, 0), depthLast);
  const float sceneViewZ = PrimaryViewZ.Load(int3(depthPixel, 0));
  if (sceneViewZ != cb.missedViewZ && isfinite(sceneViewZ) && abs(viewZ) > abs(sceneViewZ)) {
    discard;
  }

  return float4(1.0f, 1.0f, 1.0f, opacity);
}
