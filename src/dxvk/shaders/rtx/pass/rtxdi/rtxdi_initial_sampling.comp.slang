//!feature wetness ENABLE_SURFACE_WETNESS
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

//!variant rtxdi_initial_sampling.comp
//!>       RTXDI_NO_PORTALS=0

//!variant rtxdi_initial_sampling_no_portals.comp
//!>       RTXDI_NO_PORTALS=1

//!variant rtxdi_initial_sampling_local_spheres.comp
//!>       RTXDI_NO_PORTALS=0 ENABLE_LOCAL_SPHERES=1

//!variant rtxdi_initial_sampling_no_portals_local_spheres.comp
//!>       RTXDI_NO_PORTALS=1 ENABLE_LOCAL_SPHERES=1

// The kernels the default settings bind get a `layers` twin: the variant itself compiles out the BSDF layer code
// (OPAQUE_MATERIAL_BSDF_LAYERS=0) and is bound until a material with layers exists (RtFrameFeatures::bsdfLayers). The other
// kernels carry the layer code always.
//!twin layers OPAQUE_MATERIAL_BSDF_LAYERS=0 *
//!end-variants

#ifndef ENABLE_LOCAL_SPHERES
#define ENABLE_LOCAL_SPHERES 0
#endif

#define USE_32BIT_RAY_DIRECTION 1
#define RAB_HAS_CURRENT_GBUFFER 1
#define RAB_HAS_RTXDI_RESERVOIRS 1
#define RTXDI_DEFER_INITIAL_VISIBILITY 1

#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/rtxdi/rtxdi_reuse_bindings.slangh"

#include "rtx/utility/common.slangh"
#include "rtx/utility/noise.slangh"
#include "rtx/utility/math.slangh"
#include "rtx/utility/texture.slangh"
#include "rtx/utility/sampling.slangh"
#include "rtx/utility/packing.slangh"
#include "rtx/concept/ray/ray.slangh"
#include "rtx/concept/surface/surface.slangh"
#include "rtx/concept/surface_material/surface_material.slangh"
#include "rtx/concept/light/light.slangh"
#include "rtx/algorithm/resolve.slangh"
#include "rtx/algorithm/rtxdi/rtxdi.slangh"
#include "rtx/pass/rtxdi/rtxdi_best_light.slangh"
#include "rtx/pass/sparse_rendering/compact_active_pixels.slangh"

#if ENABLE_LOCAL_SPHERES
layout(binding = RTXDI_REUSE_BINDING_LOCAL_LIGHTS_INPUT)
StructuredBuffer<uint2> LocalSphereCandidates;

// Cache the per-frame nearest sphere candidate list once per 16x8 workgroup instead of re-reading per pixel.
groupshared uint sLocalSphereCount;
groupshared uint sLocalSphereEntry[64];
groupshared float4 sLocalSpherePosRad[64];
groupshared MemoryPolymorphicLight sLocalSphereLight[64];

// Streams the nearest sphere candidates while preserving the temporal RNG sequence.
void RAB_SampleLocalLights(inout RTXDI_Reservoir state, inout RAB_RandomSamplerState rng, RAB_Surface surface, uint total)
{
  if (total == 0u)
  {
    return;
  }

  const bool allowTransmission = cb.sssArgs.enableThinOpaque && isThinOpaqueSubsurfaceMaterial(surface.opaqueSurfaceMaterialInteraction);
  const vec3 surfacePos = surface.minimalSurfaceInteraction.position;
  const vec3 geomNormal = surface.minimalSurfaceInteraction.geometryNormal;

  RTXDI_Reservoir localState = RTXDI_EmptyReservoir();
  bool overlapsGlobalSample = false;
  for (uint i = 0; i < total; ++i)
  {
    const uint32_t entry = sLocalSphereEntry[i];
    const uint16_t lightIndex = uint16_t(entry >> 3u);
    const uint lightType = entry & 0x7u;

    if (lightIndex == RTXDI_INVALID_LIGHT_INDEX)
    {
      // Keep the RNG stream aligned with rtxdi_temporal_reuse.comp.slang.
      RAB_SkipRandoms(rng, 3u);
      continue;
    }

    overlapsGlobalSample = overlapsGlobalSample ||
      (state.lightIdx == lightIndex && state.portalIdx == RTXDI_INVALID_PORTAL_INDEX);

    if (!allowTransmission && lightType == uint(lightTypeSphere))
    {
      const float4 sr = sLocalSpherePosRad[i];
      if (dot(sr.xyz - surfacePos, geomNormal) <= -sr.w - 1e-5f * max(1.0f, sr.w))
      {
        localState.M += uint16_t(1);
        RAB_SkipRandoms(rng, 3u);
        continue;
      }
    }

    // Note: always consume the 3 randoms (uv.xy, risRnd) so the RNG stream stays aligned
    // with the skip in rtxdi_temporal_reuse.comp.slang regardless of candidate validity.
    float2 lightUV = float2(RAB_GetNextRandom(rng), RAB_GetNextRandom(rng));
    const float risRnd = RAB_GetNextRandom(rng);

    DecodedPolymorphicLight decoded = decodePolymorphicLight(sLocalSphereLight[i]);
    decoded.polymorphicType = uint8_t(lightType);
    RAB_LightSample candidateSample = decodedPolymorphicLightSampleArea(decoded, lightUV, surface.minimalSurfaceInteraction);
#if VOLUME_WATER_SURFACE_LIGHTING
    candidateSample.volumeVisibilityRay = float4(0.0f);
#endif
    const float targetPdf = RAB_GetLightSampleTargetPdfForSurface(candidateSample, surface);

    RTXDI_StreamSample(localState, lightIndex, RTXDI_INVALID_PORTAL_INDEX, lightUV, risRnd, targetPdf, 1.0f);
  }

  // Note: always consume the combine random even when no candidate survived, for RNG alignment.
  const float random = RAB_GetNextRandom(rng);
  if (localState.M == 0u)
  {
    return;
  }

  // One sample per light estimates the sum over distinct direct-light strata.
  RTXDI_FinalizeResampling(localState, 1.0, 1.0);
  localState.M = 1;

  // Both estimators cover these direct lights. Their partition weights sum to one.
  // Portal images are covered only by the global estimator and keep full weight.
  if (overlapsGlobalSample) { state.weightSum *= 0.5f; }
  localState.weightSum *= 0.5f;

  RTXDI_CombineReservoirs(state, localState, random, localState.targetPdf);
}

#endif

// The pass can be launched over the active-pixel list, which counts groups of the consumer group size.
#if COMPACT_ACTIVE_PIXELS_CONSUMER_GROUP_SIZE_X != 16 || COMPACT_ACTIVE_PIXELS_CONSUMER_GROUP_SIZE_Y != 8
#error "The RTXDI passes run 16x8 groups, which must match COMPACT_ACTIVE_PIXELS_CONSUMER_GROUP_SIZE_X / _Y."
#endif

[shader("compute")]
[numthreads(16, 8, 1)]
void main(int2 threadIndex : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
#if ENABLE_LOCAL_SPHERES
  if (groupIndex == 0u)
  {
    sLocalSphereCount = cb.lightCount != 0u ? min(LocalSphereCandidates[0].x, 64u) : 0u;
  }
  GroupMemoryBarrierWithGroupSync();
  const uint localSphereCount = sLocalSphereCount;
  if (groupIndex < localSphereCount)
  {
    const uint32_t entry = LocalSphereCandidates[groupIndex + 1u].y;
    sLocalSphereEntry[groupIndex] = entry;
    const uint16_t lightIndex = uint16_t(entry >> 3u);
    if (lightIndex != RTXDI_INVALID_LIGHT_INDEX)
    {
      const MemoryPolymorphicLight ml = lights[lightIndex];
      sLocalSphereLight[groupIndex] = ml;
      sLocalSpherePosRad[groupIndex] = float4(
        uintBitsToFloat(ml.data0.x),
        uintBitsToFloat(ml.data0.y),
        uintBitsToFloat(ml.data0.z),
        uint16BitsToF32(unpack16(ml.data0.w).x));
    }
    else
    {
      sLocalSpherePosRad[groupIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
  GroupMemoryBarrierWithGroupSync();
#endif

  uvec2 remapped;
  const bool isActive = loadLaunchPixelCoordinate(uint2(threadIndex), ActiveLocalPixelCoords, ActivePixelList,
    cb.camera.resolution, cb.sparseRenderingArgs, COMPACT_ACTIVE_PIXELS_LAUNCH_RTXDI_INITIAL, remapped);
  int2 pixelCoordinate = int2(remapped);

  // Inactive pixels are handled by the temporal reuse pass (cheap reprojection or skip).
  if (!isActive)
  {
    return;
  }

  RAB_Surface surface = RAB_GetGBufferSurface(pixelCoordinate, false);
  if (!RAB_IsSurfaceValid(surface))
  {
    return;
  }

  RAB_RandomSamplerState rng = RAB_InitRandomSampler(pixelCoordinate, cb.frameIdx, 2);

  vec2 screenSpaceMotion = PrimaryScreenSpaceMotionVector[pixelCoordinate];
  ivec2 prevPixelCenter = pixelCoordinate + ivec2(screenSpaceMotion.xy);

  uint16_t previousBestLightIndex;
  uint8_t previousBestLightPortalIdx;
  loadPreviousBestLight(rng, prevPixelCenter, previousBestLightIndex, previousBestLightPortalIdx);

  RTXDI_Reservoir state = RTXDI_EmptyReservoir();
  if (cb.lightCount != 0)
  {
    RTXDI_SampleRandomLights(state, rng, surface, previousBestLightIndex, previousBestLightPortalIdx,
      cb.enableRtxdiInitialVisibility && !RTXDI_DEFER_INITIAL_VISIBILITY);

    RTXDI_Reservoir bestLightReservoir = RTXDI_SampleSingleLight(rng, surface, previousBestLightIndex, previousBestLightPortalIdx,
      cb.enableRtxdiInitialVisibility && !RTXDI_DEFER_INITIAL_VISIBILITY);
    float random = RAB_GetNextRandom(rng);
    RTXDI_CombineReservoirs(state, bestLightReservoir, random, bestLightReservoir.targetPdf);
#if ENABLE_LOCAL_SPHERES
    RAB_SampleLocalLights(state, rng, surface, localSphereCount);
#endif

#if RTXDI_DEFER_INITIAL_VISIBILITY
    if (cb.enableRtxdiInitialVisibility)
    {
      RTXDI_UpdateSelectedReservoirVisibility(state, surface);
    }
#endif

    // Random light sampling and best light sampling are separate techniques, so the reservoir is not normalized over
    // their combination.
    state.M = 1;
  }

  RAB_StoreReservoir(state, pixelCoordinate, RTXDI_GetTemporalOutputPage());
}
