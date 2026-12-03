// SPDX-License-Identifier: MIT
//!variant local_water_probe.comp
//!end-variants

#include "rtx/pass/common_bindings.slangh"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/concept/ray/ray.slangh"
#include "rtx/concept/surface/surface.slangh"
#include "rtx/utility/debug_view_helpers.slangh"
#include "rtx/concept/surface_material/surface_material.slangh"
#include "rtx/pass/rain_map/rain_map_water.slangh"
#include "rtx/pass/local_water/local_water_probe_args.h"

layout(binding = LOCAL_WATER_PROBE_BINDING)
RWStructuredBuffer<LocalWaterProbeResult> localWaterProbeOutput;

static const float kMaxBasinDepthMeters = 8.0f;
static const float kMinWaterDepthMeters = 0.02f;
static const float kMinimumFloorClearanceMeters = 0.01f;
static const float kMinimumFootprintSpanMeters = 0.08f;
static const float kFootprintLevelToleranceMeters = 0.06f;
static const float kFootprintStepsMeters[8] = { 0.08f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 12.0f };

float3 waterProbeGroundOffset(float2 offset) {
  return cb.isZUp ? float3(offset, 0.0f) : float3(offset.x, 0.0f, offset.y);
}

// Failure codes are stored as negative measurementDistance only when valid is 0.
enum class WaterProbeReject {
  Accepted = 0,
  InvalidScene = 1,
  NoUpperBoundary = 2,
  TooShallow = 3,
  UpperBlocker = 4,
  NoFloorRange = 5,
  NoFloor = 6,
  LowerWater = 7,
  TooCloseToFloor = 8,
  NarrowFootprint = 9,
  UnboundedCorners = 10
};

bool waterProbeSimpleAlphaSource(uint source, Surface surface) {
  return source == uint(RtTextureArgSource::None) || source == uint(RtTextureArgSource::Texture) ||
    (source == uint(RtTextureArgSource::VertexColor0) && surface.color0BufferIndex == BINDING_INDEX_INVALID);
}

bool waterProbeSimpleAlpha(Surface surface) {
  switch (uint(surface.textureAlphaOperation)) {
  case uint(DxvkRtTextureOperation::Disable):
    return true;
  case uint(DxvkRtTextureOperation::SelectArg1):
    return waterProbeSimpleAlphaSource(surface.textureAlphaArg1Source, surface);
  case uint(DxvkRtTextureOperation::SelectArg2):
    return waterProbeSimpleAlphaSource(surface.textureAlphaArg2Source, surface);
  case uint(DxvkRtTextureOperation::Modulate):
    return waterProbeSimpleAlphaSource(surface.textureAlphaArg1Source, surface) &&
      waterProbeSimpleAlphaSource(surface.textureAlphaArg2Source, surface);
  default:
    return false;
  }
}

bool waterProbeSolid(Surface surface, Ray ray, RayHitInfo hit) {
  if (rainMapStaticGround(surface)) {
    return true;
  }
  const uint wetClass = surface.wetnessTag >> 24;
  if (!surface.isStatic || surface.isParticle || surface.isAnimatedWater || surface.isDecal ||
      surface.isPlayerModel || wetClass == 1u || wetClass == 3u ||
      surface.isBlendingDisabled || surface.invertedBlend || surface.isEmissiveBlend ||
      surface.blendType != uint(BlendType::kAlpha) || surface.alphaTestType != uint(AlphaTestType::kAlways) ||
      !waterProbeSimpleAlpha(surface)) {
    return false;
  }
  const uint surfaceIndex = calculateSurfaceIndex(hit);
  const MemoryPolymorphicSurfaceMaterial packed = surfaceMaterials[nonuniformEXT(surfaceIndex)];
  if (!packed.isOpaque()) {
    return false;
  }
  const OpaqueSurfaceMaterial material = opaqueSurfaceMaterialCreate(packed, true);
  if (float(material.albedoOpacityConstant.a) != 1.0f) {
    return false;
  }
  // The regular blend's alpha must be exactly 1 at this triangle. The existing opacity
  // evaluator covers both constant-only materials and albedo textures with embedded alpha.
  const RayInteraction rayInteraction = rayInteractionCreate(ray, hit);
  const SurfaceInteraction interaction = surfaceInteractionCreate<SurfaceIgnoreTangents>(surface, rayInteraction, ray, false);
  return !isSurfaceClipped(surface, interaction) &&
    opaqueSurfaceMaterialInteractionCalcOpacity(material, surface, interaction) == 1.0f;
}

struct WaterProbeBoundary {
  uint surfaceIndex;
  uint rejectedIndex;
  float distance;
  float rejectedDistance;

  uint observedIndex() { return surfaceIndex != SURFACE_INDEX_INVALID ? surfaceIndex : rejectedIndex; }
  float observedDistance() { return surfaceIndex != SURFACE_INDEX_INVALID ? distance : rejectedDistance; }
};

void waterProbeTraceScene(RaytracingAccelerationStructure scene, uint mask, RayDesc ray,
                          inout WaterProbeBoundary boundary) {
  ray.TMax = boundary.distance;
  const uint flags = RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
  const Ray materialRay = { ray.Origin, 0.0f, 0.0f, ray.Direction, ray.TMax };
  RayQuery<0> query;
  query.TraceRayInline(scene, flags, mask, ray);
  while (query.Proceed()) {
    if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
      continue;
    }
    RayHitInfo hit;
    RAY_HIT_INFO_CREATE_RAY_QUERY_CANDIDATE(hit, query)
    const uint index = calculateSurfaceIndex(hit);
    if (index >= cb.surfaceCount) {
      continue;
    }
    const Surface surface = surfaces[nonuniformEXT(index)];
    if (rainMapWaterBoundary(surface) || waterProbeSolid(surface, materialRay, hit)) {
      query.CommitNonOpaqueTriangleHit();
    } else if (hit.hitDistance < boundary.rejectedDistance) {
      boundary.rejectedIndex = index;
      boundary.rejectedDistance = hit.hitDistance;
    }
  }
  if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    boundary.surfaceIndex = (query.CommittedInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CommittedGeometryIndex();
    boundary.distance = query.CommittedRayT();
  }
}

WaterProbeBoundary waterProbeTraceBoundary(RayDesc ray) {
  WaterProbeBoundary boundary = { SURFACE_INDEX_INVALID, SURFACE_INDEX_INVALID, ray.TMax, ray.TMax };
  waterProbeTraceScene(topLevelAS, OBJECT_MASK_OPAQUE | OBJECT_MASK_TRANSLUCENT | OBJECT_MASK_ALPHA_BLEND, ray, boundary);
  if (cb.enableSeparateUnorderedApproximations && boundary.distance > ray.TMin) {
    waterProbeTraceScene(unorderedTLAS, OBJECT_MASK_UNORDERED_ALL_GEOMETRY, ray, boundary);
  }
  return boundary;
}

WaterProbeReject waterProbeColumn(float3 position, float3 up, float units,
                                 out uint waterIndex, out uint floorIndex, out float depth, out float floorDistance) {
  floorIndex = SURFACE_INDEX_INVALID;
  floorDistance = 0.0f;
  RayDesc ray;
  ray.Origin = position;
  ray.Direction = up;
  ray.TMin = 0.001f * units;
  ray.TMax = kMaxBasinDepthMeters * units;
  const WaterProbeBoundary upper = waterProbeTraceBoundary(ray);
  waterIndex = upper.observedIndex();
  depth = upper.observedDistance();
  if (upper.surfaceIndex == SURFACE_INDEX_INVALID) {
    return WaterProbeReject::NoUpperBoundary;
  }
  if (depth < kMinWaterDepthMeters * units) {
    return WaterProbeReject::TooShallow;
  }
  const Surface water = surfaces[nonuniformEXT(waterIndex)];
  if (!rainMapWaterBoundary(water) || water.isOceanWater || water.isPlayerModel) {
    return WaterProbeReject::UpperBlocker;
  }

  // A floor bounds the lower side of a pool and prevents unbounded underwater air below it.
  ray.Direction = -up;
  ray.TMax -= depth;
  if (ray.TMax <= ray.TMin) {
    return WaterProbeReject::NoFloorRange;
  }
  const WaterProbeBoundary lower = waterProbeTraceBoundary(ray);
  floorIndex = lower.observedIndex();
  floorDistance = lower.observedDistance();
  if (lower.surfaceIndex == SURFACE_INDEX_INVALID) {
    return WaterProbeReject::NoFloor;
  }
  if (floorDistance < kMinimumFloorClearanceMeters * units) {
    return WaterProbeReject::TooCloseToFloor;
  }
  return rainMapWaterBoundary(surfaces[nonuniformEXT(floorIndex)]) ? WaterProbeReject::LowerWater : WaterProbeReject::Accepted;
}

bool waterProbeFootprint(float3 eye, float3 up, float units, float2 offset, uint waterIndex,
                          float centerDepth, out float floorDistance) {
  uint sampleWaterIndex;
  uint sampleFloorIndex;
  float sampleDepth;
  if (waterProbeColumn(eye + waterProbeGroundOffset(offset), up, units, sampleWaterIndex, sampleFloorIndex,
                      sampleDepth, floorDistance) != WaterProbeReject::Accepted) {
    return false;
  }
  return sampleWaterIndex == waterIndex && abs(sampleDepth - centerDepth) <= kFootprintLevelToleranceMeters * units;
}

float waterProbeExtent(float3 eye, float3 up, float units, float2 direction, uint waterIndex, float depth) {
  float extent = 0.0f;
  for (uint step = 0u; step < 8u; ++step) {
    float floorDistance;
    const float distance = kFootprintStepsMeters[step] * units;
    if (!waterProbeFootprint(eye, up, units, direction * distance, waterIndex, depth, floorDistance)) {
      float outside = distance;
      for (uint iteration = 0u; iteration < 3u; ++iteration) {
        const float middle = (extent + outside) * 0.5f;
        if (waterProbeFootprint(eye, up, units, direction * middle, waterIndex, depth, floorDistance)) {
          extent = middle;
        } else {
          outside = middle;
        }
      }
      return extent;
    }
    extent = distance;
  }
  return extent;
}

// A dry corner contracts the rectangle, even when the four axis samples hit water.
// The extent is a conservative local sample around the true center hit.
bool waterProbeCorners(float3 eye, float3 up, float units, float2 low, float2 high,
                       uint waterIndex, float depth, inout float floorDistance) {
  float nearestFloor = floorDistance;
  for (uint corner = 0u; corner < 4u; ++corner) {
    const float2 offset = float2((corner & 1u) ? high.x : low.x, (corner & 2u) ? high.y : low.y);
    float distance;
    if (!waterProbeFootprint(eye, up, units, offset, waterIndex, depth, distance)) {
      return false;
    }
    nearestFloor = min(nearestFloor, distance);
  }
  floorDistance = nearestFloor;
  return true;
}

LocalWaterProbeResult probeLocalWater() {
  LocalWaterProbeResult result = {};
  result.frameIndex = cb.frameIdx;
  result.waterSurfaceIndex = SURFACE_INDEX_INVALID;
  result.floorSurfaceIndex = SURFACE_INDEX_INVALID;
  const float3 eye = cameraGetWorldPosition(cb.camera);
  const float units = cb.metersToWorldUnitScale;
  if (cb.surfaceCount == 0 || !all(isfinite(eye)) || !isfinite(units) || units <= 0.0f) {
    result.measurementDistance = -float(WaterProbeReject::InvalidScene);
    return result;
  }

  const float3 up = cb.isZUp ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f);
  uint waterIndex;
  uint floorIndex;
  float depth;
  float floorDistance;
  const WaterProbeReject reject = waterProbeColumn(eye, up, units, waterIndex, floorIndex, depth, floorDistance);
  const float height = dot(eye, up);
  result.waterSurfaceIndex = waterIndex;
  result.floorSurfaceIndex = floorIndex;
  result.waterHeight = waterIndex == SURFACE_INDEX_INVALID ? 0.0f : height + depth;
  result.floorHeight = floorIndex == SURFACE_INDEX_INVALID ? 0.0f : height - floorDistance;
  if (reject != WaterProbeReject::Accepted) {
    result.measurementDistance = -float(reject);
    return result;
  }

  const MemoryPolymorphicSurfaceMaterial packedMaterial = surfaceMaterials[nonuniformEXT(waterIndex)];
  float measurementDistance = 0.0f;
  float refractiveIndex = 1.333f;
  float3 extinction = float3(0.0f);
  if ((packedMaterial.data[0].x & surfaceMaterialTypeMask) == surfaceMaterialTypeTranslucent) {
    const TranslucentSurfaceMaterial material = reinterpret<TranslucentSurfaceMaterial>(packedMaterial);
    const float distance = float(material.thicknessOrMeasurementDistance);
    const float3 transmittance = float3(material.transmittanceColor);
    const float ior = float(material.refractiveIndex);
    if (isfinite(distance) && distance > 0.0f && all(isfinite(transmittance)) &&
        isfinite(ior) && ior >= 1.0f && ior <= 3.0f) {
      // Translucent water stores linear RGB at the packed measurement distance.
      measurementDistance = distance;
      refractiveIndex = ior;
      extinction = -log(clamp(transmittance, 0.00006103515625f, 1.0f)) / distance;
    }
  }

  float2 low = -float2(waterProbeExtent(eye, up, units, float2(-1.0f, 0.0f), waterIndex, depth),
                      waterProbeExtent(eye, up, units, float2(0.0f, -1.0f), waterIndex, depth));
  float2 high = float2(waterProbeExtent(eye, up, units, float2(1.0f, 0.0f), waterIndex, depth),
                       waterProbeExtent(eye, up, units, float2(0.0f, 1.0f), waterIndex, depth));
  for (uint attempt = 0u; attempt < 5u; ++attempt) {
    if (any(high - low < kMinimumFootprintSpanMeters * units)) {
      result.measurementDistance = -float(WaterProbeReject::NarrowFootprint);
      return result;
    }
    if (waterProbeCorners(eye, up, units, low, high, waterIndex, depth, floorDistance)) {
      const float2 ground = cb.isZUp ? eye.xy : eye.xz;
      result.valid = 1u;
      result.floorHeight = height - floorDistance;
      result.minGroundX = ground.x + low.x;
      result.minGroundY = ground.y + low.y;
      result.maxGroundX = ground.x + high.x;
      result.maxGroundY = ground.y + high.y;
      result.depth = depth;
      result.refractiveIndex = refractiveIndex;
      result.extinctionR = extinction.x;
      result.extinctionG = extinction.y;
      result.extinctionB = extinction.z;
      result.measurementDistance = measurementDistance;
      return result;
    }
    low *= 0.5f;
    high *= 0.5f;
  }
  result.measurementDistance = -float(WaterProbeReject::UnboundedCorners);
  return result;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
  localWaterProbeOutput[0] = probeLocalWater();
}
