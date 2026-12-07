#include "rtx/pass/common_binding_indices.h"
#include "rtx/pass/raytrace_args.h"

layout(binding = BINDING_CONSTANTS)
ConstantBuffer<RaytraceArgs> cb;

struct VertexOutput {
  float4 screenPosition : SV_Position;
  float3 viewPos : TEXCOORD0;
  float opacity : TEXCOORD1;
};

[shader("vertex")]
VertexOutput main(float4 positionOpacity : POSITION) {
  const float4 viewPosition = mul(cb.camera.worldToView, float4(positionOpacity.xyz, 1.0f));
  float4 clipPosition = mul(cb.camera.viewToProjection, viewPosition);
  clipPosition.y = -clipPosition.y;
  // The fragment compares true view depth, including beyond the legacy far plane.
  clipPosition.z = 0.5f * clipPosition.w;

  VertexOutput output;
  output.screenPosition = clipPosition;
  output.viewPos = viewPosition.xyz;
  output.opacity = positionOpacity.w;
  return output;
}
