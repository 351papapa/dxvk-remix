//!variant sun_flare_state.comp
//!end-variants

#define ENABLE_SURFACE_WETNESS
#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/sun_flare.h"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/algorithm/visibility.slangh"
#include "rtx/algorithm/sky_provider.slangh"
#include "rtx/algorithm/water_volume_refraction.slangh"

layout(push_constant) ConstantBuffer<SunFlareStateArgs> args;
layout(binding = SUN_FLARE_STATE) RWTexture2D<float4> FlareState;

void traceSunFlareWaterScene(RaytracingAccelerationStructure scene, uint mask, RayDesc probe, inout RayHitInfo hit) {
  if (hit.hasHit) {
    probe.TMax = hit.hitDistance;
  }
  const uint flags = RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
  RayQuery<flags> query;
  query.TraceRayInline(scene, flags, mask, probe);
  while (query.Proceed()) {
    if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
      const uint surface = (query.CandidateInstanceID() & CUSTOM_INDEX_SURFACE_MASK)
        + query.CandidateGeometryIndex();
      if (surface < cb.surfaceCount && surfaces[nonuniformEXT(surface)].isAnimatedWater) {
        query.CommitNonOpaqueTriangleHit();
      }
    }
  }
  if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    RAY_HIT_INFO_CREATE_RAY_QUERY_COMMITTED(nearest, query)
    hit = nearest;
  }
}

RayHitInfo traceSunFlareWater(float3 origin, float3 direction) {
  RayDesc ray = { origin, 0.001f, direction, max(args.waterProbeDistance, 0.01f) };
  RayHitInfo hit = {};
  traceSunFlareWaterScene(topLevelAS, OBJECT_MASK_OPAQUE | OBJECT_MASK_TRANSLUCENT | OBJECT_MASK_ALPHA_BLEND, ray, hit);
  if (cb.enableSeparateUnorderedApproximations) {
    traceSunFlareWaterScene(unorderedTLAS, OBJECT_MASK_UNORDERED_ALL_GEOMETRY, ray, hit);
  }
  return hit;
}

bool sunFlareWaterNormal(float3 eye, float3 direction, float3 up, RayHitInfo hit,
                        out float3 point, out float3 normal, out float ior) {
  const uint index = calculateSurfaceIndex(hit);
  const Surface surface = surfaces[nonuniformEXT(index)];
  const MemoryPolymorphicSurfaceMaterial packed = surfaceMaterials[nonuniformEXT(index)];
  point = eye + direction * hit.hitDistance;
  normal = up;
  ior = 1.0f;
  if ((packed.data[0].x & surfaceMaterialTypeMask) != surfaceMaterialTypeTranslucent) {
    return false;
  }
  const TranslucentSurfaceMaterial material = reinterpret<TranslucentSurfaceMaterial>(packed);
  ior = float(material.refractiveIndex);
  if (!isfinite(ior) || ior < 1.0f || ior > 3.0f) {
    return false;
  }
  // Use the same animated material normal and pixel cone as the camera's transmission ray.
  const Ray cameraRay = { eye, 0.0f, cb.screenSpacePixelSpreadHalfAngle, direction, hit.hitDistance };
  const RayInteraction rayHit = rayInteractionCreate(cameraRay, hit);
  SurfaceInteraction intersection = surfaceInteractionCreate<SurfaceGenerateTangents>(surface, rayHit, cameraRay);
  if (isSurfaceClipped(surface, intersection)) {
    return false;
  }
  const TranslucentSurfaceMaterialInteraction water = translucentSurfaceMaterialInteractionCreate(material, surface, intersection, rayHit);
  if (translucentSurfaceMaterialInteractionIsThinWalled(water)) {
    return false;
  }
  const float3 shadingNormal = normalize(float3(water.shadingNormal));
  normal = dot(shadingNormal, up) < 0.0f ? -shadingNormal : shadingNormal;
  point = intersection.position;
  return all(isfinite(normal)) && all(isfinite(point));
}

// Intersect successive refracted directions with the real moving surface and retain the best exit ray.
float refractedSunFlare(float3 eye, float3 sun, float3 up, float initialIor, float angularRadius,
                        out float3 apparentDirection, out float3 waterExit, out float waterDistance) {
  float3 direction = -refract(-sun, up, rcp(initialIor));
  apparentDirection = direction;
  waterExit = eye;
  waterDistance = 0.0f;
  float bestError = 1.0f;
  for (uint step = 0u; step < 5u; ++step) {
    const RayHitInfo surface = traceSunFlareWater(eye, direction);
    float3 point, normal;
    float ior;
    if (!surface.hasHit || !sunFlareWaterNormal(eye, direction, up, surface, point, normal, ior)) {
      break;
    }
    const float3 transmitted = refract(direction, -normal, ior);
    if (dot(transmitted, sun) > 0.0f) {
      const float error = length(cross(transmitted, sun));
      if (error < bestError) {
        bestError = error;
        apparentDirection = direction;
        waterExit = point;
        waterDistance = surface.hitDistance;
      }
      if (error < max(angularRadius * 0.3f, 0.0003f)) {
        break;
      }
    }
    if (dot(sun, normal) <= 0.0f) {
      break;
    }
    const float3 target = -refract(-sun, normal, rcp(ior));
    direction = normalize(lerp(direction, target, step == 0u ? 1.0f : 0.65f));
  }
  return 1.0f - smoothstep(max(angularRadius * 2.0f, 0.012f), max(angularRadius * 5.0f, 0.045f), bestError);
}

float3 flareRayVisibility(float3 eye, float3 direction, float distance) {
  Ray ray = { eye + direction * 0.005f, 0.0f, 0.0f, direction, distance };
  const uint8_t mask = uint8_t(OBJECT_MASK_OPAQUE | OBJECT_MASK_ALPHA_BLEND | OBJECT_MASK_TRANSLUCENT);
  const VisibilityResult result = traceVisibilityRay<visibilityModeDisableCulling
    | visibilityModeEnableTranslucentMaterials>(ray, mask, invalidRayPortalIndex, PORTAL_SPACE_NONE);
  return saturate(result.attenuation);
}

float3 sunVisibility(float3 eye, float3 sun, float angularRadius) {
  const uint count = clamp(args.visibilitySamples, 1u, 16u);
  const float3 reference = abs(sun.y) < 0.95f ? float3(0, 1, 0) : float3(1, 0, 0);
  const float3 tangent = normalize(cross(reference, sun));
  const float3 bitangent = cross(sun, tangent);
  float3 attenuation = float3(0.0f);
  for (uint i = 0; i < count; ++i) {
    const float radius = count > 1u ? sqrt((float(i) + 0.5f) / float(count)) : 0.0f;
    const float angle = float(i) * 2.39996323f;
    const float3 direction = normalize(sun + tan(angularRadius) * radius
      * (cos(angle) * tangent + sin(angle) * bitangent));
    attenuation += flareRayVisibility(eye, direction, max(args.maxRayDistance, 1.0f));
  }
  return attenuation / float(count);
}

float sunCloudTransmittance(float3 eye, float3 sun, float3 sunYUp) {
  if (!args.cloudOcclusion || skyArgs.cloudEnabled <= 0.0f) {
    return 1.0f;
  }
  if (skyArgs.cloudSecondaryLutEnable) {
    return saturate(sampleCloudDomeLut(AtmosphereCloudSecondaryLut, AtmosphereSkyViewSampler,
      cloudDomeDirToUv(sunYUp), 0.0f).w);
  }
  return saturate(skyProviderCloudShadow(eye, sun));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 threadId : SV_DispatchThreadID) {
  if (any(threadId != uint3(0, 0, 0))) {
    return;
  }
  const float4 previous = args.resetHistory ? float4(0.5f, 0.5f, 0.0f, 0.0f)
    : FlareState[uint2(0, 0)];
  const float previousRecovery = args.resetHistory ? 0.0f
    : max(FlareState[uint2(1, 0)].w - 1.0f, 0.0f);
  const float3 eye = cameraGetWorldPosition(cb.camera);
  const float3 up = cb.isZUp ? float3(0, 0, 1) : float3(0, 1, 0);
  float waterDepth = 0.0f;
  if (args.cameraMediumState == 2u || cb.cameraWaterVolumeActive) {
    waterDepth = cb.cameraWaterSurfaceValid
      ? max(cb.cameraWaterSurfaceHeight - dot(eye, up), 0.001f) : 0.001f;
  } else if (args.cameraMediumState == 0u && args.suppressUnderwater) {
    const RayHitInfo waterAbove = traceSunFlareWater(eye, up);
    waterDepth = waterAbove.hasHit ? waterAbove.hitDistance : 0.0f;
  }
  const bool submerged = waterDepth > 0.0f;
  const bool hide = submerged && args.suppressUnderwater;
  const float3 atmosphericSun = skyArgs.sunDirection;
  float3 sun = skyProviderSunDirection();
  const float sunLength = length(sun);
  if (!skyProviderTracksCloudDepth() || !isfinite(sunLength) || sunLength < 0.5f) {
    FlareState[uint2(0, 0)] = float4(previous.xy, 0.0f, waterDepth);
    FlareState[uint2(1, 0)] = float4(0.0f);
    return;
  }
  sun /= sunLength;
  const float angularRadius = clamp(skyArgs.sunAngularRadius, 0.0001f, 0.1f);
  const float horizonGate = smoothstep(0.0f, 0.02f, dot(sun, up));
  float3 source = sun;
  float3 waterExit = eye;
  float waterDistance = 0.0f;
  float refractionGate = 1.0f;
  if (submerged && !hide && horizonGate > 0.0f) {
    float ior, reflectivity;
    if (!waterVolumeCameraMaterial(ior, reflectivity)) {
      ior = 1.333f;
    }
    refractionGate = refractedSunFlare(eye, sun, up, ior, angularRadius, source, waterExit, waterDistance);
  }
  const float3 viewDirection = mul(mat3(cb.camera.worldToView), source);
  const float forward = (cb.camera.flags & rightHandedFlag) != 0u ? -viewDirection.z : viewDirection.z;
  const float4 clip = mul(cb.camera.viewToProjection, float4(viewDirection, 0.0f));
  if (forward <= 0.001f || abs(clip.w) <= 0.0001f || !all(isfinite(clip))) {
    FlareState[uint2(0, 0)] = float4(previous.xy, 0.0f, waterDepth);
    FlareState[uint2(1, 0)] = float4(0.0f);
    return;
  }
  const float2 sunUV = cameraNDCToScreenUV(cb.camera, clip.xy / clip.w);
  const float outside = max(max(-sunUV.x, sunUV.x - 1.0f), max(-sunUV.y, sunUV.y - 1.0f));
  const float edgeGate = 1.0f - smoothstep(0.0f, max(args.edgeFade, 0.0001f), max(outside, 0.0f));
  float3 attenuation = float3(0.0f);
  float cloud = 0.0f;
  if (!hide && edgeGate * horizonGate * refractionGate > 0.0f) {
    attenuation = sunVisibility(waterExit, sun, angularRadius);
    if (submerged && waterDistance > 0.015f) {
      attenuation *= flareRayVisibility(eye, source, waterDistance - 0.015f);
    }
    cloud = sunCloudTransmittance(waterExit, sun, normalize(atmosphericSun));
  }
  const float geometryVisibility = max(attenuation.x, max(attenuation.y, attenuation.z));
  const float target = saturate(geometryVisibility * cloud * edgeGate * horizonGate * refractionGate);
  const float deltaTime = clamp(args.deltaTime, 0.0f, 0.25f);
  const float recovery = args.suppressUnderwater && previous.w > 0.0f && !submerged ? max(args.waterTransition, 0.0f)
    : max(previousRecovery - deltaTime, 0.0f);
  float seconds = target > previous.z ? args.fadeInSeconds : args.fadeOutSeconds;
  if (recovery > 0.0f && target > previous.z) {
    seconds = max(seconds, args.waterTransition);
  }
  const float blend = 1.0f - exp(-deltaTime / max(seconds, 0.0001f));
  float visibility = lerp(saturate(previous.z), target, blend);
  if (hide || refractionGate <= 0.0f || horizonGate <= 0.0f || !isfinite(visibility)) {
    visibility = 0.0f;
  }
  const float3 illumination = max(skyArgs.sunIlluminance, float3(0.0f));
  const float peak = max(illumination.x, max(illumination.y, illumination.z));
  const float3 atmosphere = getAtmosphericTransmittanceForDir(normalize(atmosphericSun), skyArgs);
  const float3 sunColor = peak > 0.0f ? saturate(illumination / peak * atmosphere) : float3(0.0f);
  FlareState[uint2(0, 0)] = float4(sunUV, visibility, waterDepth);
  FlareState[uint2(1, 0)] = float4(sunColor, peak > 0.0f ? 1.0f + recovery : 0.0f);
}
