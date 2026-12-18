//!variant local_corona_prepare.comp
//!end-variants
#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/local_coronas.h"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/algorithm/visibility.slangh"

layout(push_constant) ConstantBuffer<LocalCoronaArgs> args;
layout(binding = CORONA_INPUT) StructuredBuffer<LocalCoronaInput> sources;
layout(binding = CORONA_SPRITES) RWStructuredBuffer<LocalCoronaSprite> sprites;

// Street and vehicle lamp sources may lie inside their replacement bulb or
// recessed just behind a downward-facing emissive lens inside an opaque hood.
// Stop regular visibility just in front of the nearest visible emitting face
// within the fixture radius; rays from behind a hood or building still hit the
// non-emitting occluder first and remain blocked.
bool nearestFixtureFace(Ray ray, float tMin, float tMax, uint8_t mask,
                        out RayHitInfo hit) {
  RayDesc segment = rayToRayDesc(ray);
  segment.TMin = tMin;
  segment.TMax = tMax;
  RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
  query.TraceRayInline(topLevelAS, RAY_FLAG_NONE, mask, segment);
  while (query.Proceed()) {}
  if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
    hit = (RayHitInfo)0;
    return false;
  }
  RAY_HIT_INFO_CREATE_RAY_QUERY_COMMITTED(face, query)
  hit = face;
  return true;
}

float fixtureVisibilityEnd(Ray ray, float distance, uint8_t mask, float maxRadiusMeters) {
  const float radius = min(maxRadiusMeters * cb.metersToWorldUnitScale, distance * 0.25f);
  if (radius <= distance - ray.tMax) {
    return ray.tMax;
  }
  RayHitInfo nearFace;
  if (!nearestFixtureFace(ray, distance - radius, ray.tMax, mask, nearFace) ||
      !nearFace.frontHit ||
      calculateMaterialType(nearFace) != surfaceMaterialTypeOpaque) {
    return ray.tMax;
  }
  const RayInteraction intersection = rayInteractionCreate(ray, nearFace);
  const OpaqueSurfaceMaterial material = opaqueSurfaceMaterialCreate(surfaceMaterials[intersection.surfaceIndex]);
  if (!(material.emissiveIntensity > 0)) {
    return ray.tMax;
  }
  const Surface surface = surfaces[intersection.surfaceIndex];
  SurfaceInteraction interaction = surfaceInteractionCreate<SurfaceGenerateTangents>(surface, intersection, ray, false);
  if (isSurfaceClipped(surface, interaction)) {
    return ray.tMax;
  }
  const OpaqueSurfaceMaterialInteraction shaded = opaqueSurfaceMaterialInteractionCreate(
    material, surface, interaction, intersection, intersection.primitiveIndex);
  if (!(shaded.opacity >= cb.resolveOpaquenessThreshold) || !any(shaded.emissiveRadiance > 0)) {
    return ray.tMax;
  }
  // Identical ray origin and direction for both queries. Exclude only the hit
  // itself, with a single representable float of clearance.
  return asfloat(asuint(nearFace.hitDistance) - 1u);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
  if (i >= args.count) {
    return;
  }
  sprites[i] = (LocalCoronaSprite)0;
  const LocalCoronaInput source = sources[i];
  const float3 eye = cameraGetWorldPosition(cb.camera);
  const float3 toLight = source.positionSize.xyz - eye;
  const float distance = length(toLight);
  const float4 view = mul(cb.camera.worldToView, float4(source.positionSize.xyz, 1));
  const float4 clip = mul(cb.camera.viewToProjection, view);
  if (!all(isfinite(clip)) || !isfinite(distance) || distance <= 0.0001f || clip.w <= 0.0001f ||
      ((cb.camera.flags & rightHandedFlag) ? -view.z : view.z) <= 0 || source.colorOpacity.w <= 0) {
    return;
  }
  const float2 screen = float2(args.width, args.height);
  const float2 uv = cameraNDCToScreenUV(cb.camera, clip.xy / clip.w);
  const float3 direction = toLight / distance;
  const float bias = min(args.endpointBias, distance * 0.25f);
  Ray ray;
  ray.origin = eye;
  ray.direction = direction;
  ray.tMax = distance - max(bias, distance * 1e-5f);
  ray.coneRadius = 0;
  ray.spreadAngle = 0;
  const uint8_t mask = uint8_t(OBJECT_MASK_OPAQUE | OBJECT_MASK_ALPHA_BLEND | OBJECT_MASK_TRANSLUCENT);
  // Street fixtures, headlights and vehicle signal bulbs can each sit behind an emissive lens.
  // Replacement streetlamp globes (e.g. Streetlamp1) reach ~0.37 m off-center, so allow 0.50 m
  // for street fixtures while keeping vehicle lamps tighter at 0.30 m.
  if (source.kind == 1u || source.kind == 2u || source.kind == 3u) {
    ray.tMax = fixtureVisibilityEnd(ray, distance, mask, source.kind == 1u ? 0.50f : 0.30f);
  }
  const VisibilityResult visibility = traceVisibilityRay<visibilityModeDisableCulling
    | visibilityModeEnableTranslucentMaterials>(ray, mask, invalidRayPortalIndex, PORTAL_SPACE_NONE);
  const float3 tint = saturate(visibility.attenuation) * source.colorOpacity.xyz * source.colorOpacity.w;
  if (!all(isfinite(tint)) || !any(tint > 0)) {
    return;
  }
  // The host preserves its existing world-space board half size. Project it
  // with this frame's actual camera, including the user's free camera/FOV.
  const float halfWidth = 0.5f * screen.y * abs(cb.camera.viewToProjection[1][1])
    * source.positionSize.w * args.sizeScale / abs(clip.w);
  if (!isfinite(halfWidth) || halfWidth <= 0) return;
  if (any(uv * screen + halfWidth < 0) || any(uv * screen - halfWidth > screen)) return;
  LocalCoronaSprite sprite;
  sprite.centerHalfSize = float4(uv * screen, halfWidth, halfWidth);
  sprite.tint = float4(tint * args.brightness, source.falloff);
  sprites[i] = sprite;
}
