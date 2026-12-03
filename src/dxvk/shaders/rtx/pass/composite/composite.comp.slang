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

// The sky provider variant composites NUMOS's clouds, aerial perspective and sky disks,
// and writes the cloud motion vectors and the upscaler's bias mask.
// The base variant leaves that code out, because it raises the register count of the whole pass.

//!variant composite.comp
//!>       COMPOSITE_SKY_PROVIDER=0

//!variant composite_sky_provider.comp
//!>       COMPOSITE_SKY_PROVIDER=1

//!variant composite_sky_provider_night_appearance.comp
//!>       COMPOSITE_SKY_PROVIDER=1 COMPOSITE_NIGHT_APPEARANCE=1

//!end-variants

#include "rtx/pass/composite/composite_bindings.slangh"

#include "rtx/pass/composite/composite_args.h"
#include "rtx/pass/composite/composite.slangh"

#include "rtx/utility/common.slangh"
#include "rtx/utility/packing.slangh"
#include "rtx/utility/noise.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/utility/froxel.slangh"
#include "rtx/utility/brdf.slangh"
#include "rtx/utility/demodulate_helpers.slangh"
#include "rtx/utility/debug_view_helpers.slangh"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/concept/surface/alpha_blend_surface.slangh"
#include "rtx/utility/geometry_flags.slangh"

#include "rtx/algorithm/volume_composite_helpers.slangh"
#include "rtx/algorithm/accumulate.slangh"
#include "rtx/pass/sparse_rendering/sparse_rendering.slangh"
#include "rtx/pass/sparse_rendering/compact_active_pixels.slangh"
// The host include overlay reads both grouped HAZE bitsets and legacy light indices.
#if COMPOSITE_SKY_PROVIDER
#include "rtx/pass/composite/composite_haze_cache.slangh"
#include "rtx/algorithm/numos_rasterized_cloud.slangh"
#define apLocalLightAirlight compositeLocalLightAirlight
#endif
#include "numos/host/numos_host.slangh"
#if COMPOSITE_SKY_PROVIDER
#undef apLocalLightAirlight
#endif
#ifdef COMPOSITE_NIGHT_APPEARANCE
#include "rtx/pass/composite/numos_night_appearance.slangh"
#endif
// Fail compilation if the generated overlay is missing or lost include precedence.
static const uint kNumosHazeLayoutMarker = kApHazeBitsetMarker;

static const bool kSkyProvider = COMPOSITE_SKY_PROVIDER != 0;
static const uint kNumosFullAtmosphere = 1u;
static const uint kNumosCloudsOverRasterizedSky = 2u;

float3 sampleDomeLightTexture(Sampler2D<float3> DomeLight, float3 worldDirection, float4x4 worldToDomeLightTransform)
{
  float3 domeSampleDirection = mul(worldToDomeLightTransform, float4(worldDirection, 0.0f)).xyz;
  float2 sampleUV = cartesianDirectionToLatLongSphere(domeSampleDirection);
  return DomeLight.SampleLevel(sampleUV, 0).xyz;
}

void preCompositeDebugView(uint2 pixelCoordinate)
{
  // Debug views that need to run before the active early-out so they cover every pixel.
  switch(cb.debugViewIdx)
  {
  case DEBUG_VIEW_SPARSE_RENDERING_PIXEL_SAMPLING_RATE:
    storeInDebugView(pixelCoordinate, SparseRenderingPixelSamplingRate[pixelCoordinate]);
    break;
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_DIFFUSE_RADIANCE:
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_DIFFUSE_HIT_T:
    if (cb.enableSeparatedDenoisers)
    {
      storeInDebugView(pixelCoordinate, PrimaryIndirectDiffuseRadianceHitDistance[pixelCoordinate]);
    }
    break;
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_SPECULAR_RADIANCE:
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_SPECULAR_HIT_T:
    if (cb.enableSeparatedDenoisers)
    {
      storeInDebugView(pixelCoordinate, PrimaryIndirectSpecularRadianceHitDistance[pixelCoordinate]);
    }
    break;

  case DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_PIXELS_OUTPUT_SCALE:
  {
    const float rate = SparseRenderingPixelSamplingRate[pixelCoordinate];
    storeInDebugView(pixelCoordinate, rate > 0.f ? 1.0 / rate : 0.f);
    break;
  }

  case DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_PIXELS_MASK:
  {
    if (isActivePixelFromMask(SparseRenderingActivePixelMask, pixelCoordinate))
    {
      storeInDebugView(pixelCoordinate, 1.0);
    }
    break;
  }

  case DEBUG_VIEW_NAN:
  {
    bool isValid = true;
    // DEBUG_VIEW_SPARSE_RENDERING_PIXEL_SAMPLING_RATE / _ACTIVE_PIXELS_OUTPUT_SCALE
    isValid &= isValidValue(SparseRenderingPixelSamplingRate[pixelCoordinate]);
    // DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_PIXELS_MASK
    isValid &= isValidValue(float(isActivePixelFromMask(SparseRenderingActivePixelMask, pixelCoordinate)));

    accumulateInDebugViewAnd(pixelCoordinate, isValid);
    break;
  }
  }
}

void updateAlphaBlendDebugView(
  uint2 pixelCoordinate,
  AlphaBlendSurface surface)
{
  // Output Debug Information
  switch(cb.debugViewIdx)
  {
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_COLOR:
    storeInDebugView(pixelCoordinate, surface.isValid() ? surface.color.rgb : f16vec3(1,0,1));
    break;
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_NORMAL:
    storeInDebugView(pixelCoordinate, surface.isValid() ? surface.normal : f16vec3(0));
    break;
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_GEOMETRY_HASH:
    storeInDebugView(pixelCoordinate, r5g6b5ToColor(surface.geometryHash));
    break;    
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_BACKGROUND_TRANSPARENCY:
    storeInDebugView(pixelCoordinate, surface.backgroundTransparency);
    break;
  }
}

void postCompositeDebugView(
  uint2 pixelCoordinate,
  GeometryFlags geometryFlags,
  bool pixelIsActive)
{
  // Output Debug Information
  switch(cb.debugViewIdx)
  {
  case DEBUG_VIEW_GEOMETRY_FLAGS_FIRST_SAMPLED_LOBE_IS_SPECULAR:
    storeInDebugView(pixelCoordinate, geometryFlags.firstSampledLobeIsSpecular);
    break;
  case DEBUG_VIEW_RAY_RECONSTRUCTION_HIT_DISTANCE:
    if (cb.writeRayReconstructionHitDistance)
    {
      storeInDebugView(pixelCoordinate, RayReconstructionHitDistanceOutput[pixelCoordinate] / 1000.0);
    }
    break;
  case DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_THREADS:
    if (pixelIsActive)
    {
      storeInDebugView(pixelCoordinate, 1.0);
    }
    break;

  case DEBUG_VIEW_NAN:
  {
    bool isValid = true;
    // DEBUG_VIEW_GEOMETRY_FLAGS_FIRST_SAMPLED_LOBE_IS_SPECULAR
    isValid &= isValidValue(float(geometryFlags.firstSampledLobeIsSpecular));
    // DEBUG_VIEW_RAY_RECONSTRUCTION_HIT_DISTANCE
    if (cb.writeRayReconstructionHitDistance)
    {
      isValid &= isValidValue(RayReconstructionHitDistanceOutput[pixelCoordinate]);
    }

    accumulateInDebugViewAnd(pixelCoordinate, isValid);
    break;
  }
  }
}

// Loads the secondary (PSR) radiance contribution. RR consumes the raw combined signal directly;
// other upscalers retain the NRD unpack and remodulation path.
vec3 loadSecondaryRadiance(
  uint2 pixelCoordinate,
  GeometryFlags geometryFlags,
  vec3 secondaryAlbedo,
  vec3 secondarySpecularAlbedo,
  vec3 secondaryAttenuation)
{
  if (!geometryFlags.secondarySurfaceMask)
  {
    return vec3(0);
  }

  vec3 secondaryCombinedDiffuseRadiance = SecondaryCombinedDiffuseRadianceHitDistance[pixelCoordinate].xyz;
  vec3 secondaryCombinedSpecularRadiance = SecondaryCombinedSpecularRadianceHitDistance[pixelCoordinate].xyz;

  if (!cb.compositeSecondaryCombinedDiffuse)
  {
    secondaryCombinedDiffuseRadiance = vec3(0);
  }
  if (!cb.compositeSecondaryCombinedSpecular)
  {
    secondaryCombinedSpecularRadiance = vec3(0);
  }

  if (cb.useRayReconstruction)
  {
    return (secondaryCombinedDiffuseRadiance + secondaryCombinedSpecularRadiance) * secondaryAttenuation;
  }

  unpackDenoiserRadiance(secondaryCombinedDiffuseRadiance, cb.secondaryCombinedDenoiser);
  unpackDenoiserRadiance(secondaryCombinedSpecularRadiance, cb.secondaryCombinedDenoiser);

  return (secondaryCombinedDiffuseRadiance * secondaryAlbedo +
          secondaryCombinedSpecularRadiance * secondarySpecularAlbedo) * secondaryAttenuation;
}

// Loads, combines, and remodulates the primary direct + indirect radiance contribution.
// Caller must gate this on pixelIsActive — the radiance inputs are only valid on active pixels.
vec3 loadPrimaryRadiance(
  uint2 pixelCoordinate,
  vec3 primaryAlbedo,
  vec3 primarySpecularAlbedo,
  vec3 primaryAttenuation,
  float perceptualRoughness,
  bool primaryMiss)
{
  // In combined-denoiser mode the indirect radiance is combined in the direct buffer.
  vec3 primaryDirectDiffuseRadiance = PrimaryDirectDiffuseRadianceHitDistance[pixelCoordinate].xyz;
  vec3 primaryDirectSpecularRadiance = PrimaryDirectSpecularRadianceHitDistance[pixelCoordinate].xyz;

  unpackDenoiserRadiance(primaryDirectDiffuseRadiance, cb.primaryDirectDenoiser);
  unpackDenoiserRadiance(primaryDirectSpecularRadiance, cb.primaryDirectDenoiser);

  vec3 primaryIndirectDiffuseRadiance = vec3(0);
  vec3 primaryIndirectSpecularRadiance = vec3(0);

  if (cb.enableSeparatedDenoisers)
  {
    if (cb.usePostFilter)
    {
      primaryIndirectDiffuseRadiance = applyPostFilter(PrimaryIndirectDiffuseRadianceHitDistance, pixelCoordinate, cb.primaryIndirectDenoiser);
      primaryIndirectSpecularRadiance = applyPostFilter(PrimaryIndirectSpecularRadianceHitDistance, pixelCoordinate, cb.primaryIndirectDenoiser);
    }
    else
    {
      primaryIndirectDiffuseRadiance = PrimaryIndirectDiffuseRadianceHitDistance[pixelCoordinate].xyz;
      primaryIndirectSpecularRadiance = PrimaryIndirectSpecularRadianceHitDistance[pixelCoordinate].xyz;

      unpackDenoiserRadiance(primaryIndirectDiffuseRadiance, cb.primaryIndirectDenoiser);
      unpackDenoiserRadiance(primaryIndirectSpecularRadiance, cb.primaryIndirectDenoiser);
    }
  }

  if (!cb.compositePrimaryDirectDiffuse)
  {
    primaryDirectDiffuseRadiance = vec3(0);
  }
  if (!cb.compositePrimaryDirectSpecular)
  {
    primaryDirectSpecularRadiance = vec3(0);
  }
  if (!cb.compositePrimaryIndirectDiffuse)
  {
    primaryIndirectDiffuseRadiance = vec3(0);
  }
  if (!cb.compositePrimaryIndirectSpecular)
  {
    primaryIndirectSpecularRadiance = vec3(0);
  }

  vec2 bsdfFactor = cb.enableRtxdi ? BSDFFactor[pixelCoordinate].xy : vec2(1);
  vec2 bsdfFactor2 = cb.enableReSTIRGI ? BSDFFactor2[pixelCoordinate].xy : vec2(1);

  if (cb.enhanceAlbedo && cb.enableReSTIRGI)
  {
    // Note: this is not a reachable path when Sparse Rendering is enabled (bsdfFactor2.x == 1.0f),
    // since only NRC path is supported. Otherwise, this would have to be done for inactive pixels as well.
    PrimaryAlbedo[pixelCoordinate].xyz = saturate(primaryAlbedo * sqrt(bsdfFactor2.x));
  }

  vec3 primaryCombinedDiffuseRadiance;
  vec3 primaryCombinedSpecularRadiance;

  if (cb.enableSeparatedDenoisers)
  {
    primaryCombinedDiffuseRadiance = primaryDirectDiffuseRadiance * bsdfFactor.x + primaryIndirectDiffuseRadiance * bsdfFactor2.x;
    primaryCombinedSpecularRadiance = primaryDirectSpecularRadiance * bsdfFactor.y + primaryIndirectSpecularRadiance * bsdfFactor2.y;
  }
  else
  {
    bsdfFactor.x = clamp(bsdfFactor.x, 0.7f, 1.3f);
    bsdfFactor = 0.5f * (bsdfFactor + bsdfFactor2);
    primaryCombinedDiffuseRadiance = primaryDirectDiffuseRadiance * bsdfFactor.x;
    primaryCombinedSpecularRadiance = primaryDirectSpecularRadiance * bsdfFactor.y;
  }

  float roughnessFactor = 1.0f;
  if (cb.demodulateRoughness)
  {
    roughnessFactor = getRoughnessDemodulationFactor(perceptualRoughness, cb.roughnessDemodulationOffset);
  }

  vec3 remodulatedTotalPrimaryRadiance =
    (primaryCombinedDiffuseRadiance * primaryAlbedo +
     primaryCombinedSpecularRadiance * primarySpecularAlbedo / roughnessFactor) * primaryAttenuation;

  if (cb.enableReSTIRGI)
  {
    float specularWeight = pow(perceptualRoughness, cb.pixelHighlightReuseStrength);
    LastFinalOutput[pixelCoordinate] = primaryMiss
      ? vec4(0)
      : vec4(primaryIndirectDiffuseRadiance, calcBt709Luminance(primaryIndirectSpecularRadiance) / roughnessFactor * specularWeight);
  }

  return primaryMiss ? cb.clearColorFinalColor : remodulatedTotalPrimaryRadiance;
}

void loadInputRadiance(
  uint2 pixelCoordinate,
  GeometryFlags geometryFlags,
  bool pixelIsActive,
  vec3 primaryAlbedo,
  vec3 primarySpecularAlbedo,
  vec3 primaryAttenuation,
  vec3 secondaryAlbedo,
  vec3 secondarySpecularAlbedo,
  vec3 secondaryAttenuation,
  float perceptualRoughness,
  bool primaryMiss,
  out vec3 sharedRadiance,
  out vec3 remodulatedTotalPrimaryRadiance,
  out vec3 remodulatedTotalSecondaryRadiance)
{
  sharedRadiance = vec3(SharedRadianceRG[pixelCoordinate].xy, SharedRadianceB[pixelCoordinate]);

  // Secondary always runs on PSR pixels (independent of active-pixel mask) so RR particle
  // layer matches SR-off behavior.
  remodulatedTotalSecondaryRadiance = loadSecondaryRadiance(
    pixelCoordinate, geometryFlags,
    secondaryAlbedo, secondarySpecularAlbedo, secondaryAttenuation);

  remodulatedTotalPrimaryRadiance = vec3(0);
  if (pixelIsActive)
  {
    remodulatedTotalPrimaryRadiance = loadPrimaryRadiance(
      pixelCoordinate,
      primaryAlbedo, primarySpecularAlbedo, primaryAttenuation,
      perceptualRoughness, primaryMiss);
  }
}

// This bounds only the first straight camera-water segment. PSR reflection/refraction
// continues on a bent path that the composite's virtual hit distance cannot describe.
// Invalid/missing planes retain the native volume behavior; no scene-specific fallback.
struct WaterViewSegment
{
  bool primaryMiss;
  float hitDistance;
  bool empty;
};

WaterViewSegment waterViewSegmentLength(
  bool primaryMiss, float hitDistance, vec3 origin, vec3 viewDir)
{
  WaterViewSegment segment;
  segment.primaryMiss = primaryMiss;
  segment.hitDistance = hitDistance;
  segment.empty = false;

  if (!cb.cameraWaterSurfaceActive ||
      !isfinite(cb.cameraWaterSurfaceHeight) || !all(isfinite(origin)) || !all(isfinite(viewDir)) ||
      (!primaryMiss && (!isfinite(hitDistance) || hitDistance < 0.0f)))
  {
    return segment;
  }

  // A camera on/above the plane has no initial underwater segment when looking out.
  // An above-plane camera looking down may enter water later, but that is not the
  // camera's initial medium segment and must not fill the intervening air with water.
  const float depth = cb.cameraWaterSurfaceHeight - origin.z;
  if (!isfinite(depth))
  {
    return segment;
  }
  if (depth < 0.0f || (depth == 0.0f && viewDir.z >= 0.0f))
  {
    segment.primaryMiss = false;
    segment.hitDistance = 0.0f;
    segment.empty = true;
    return segment;
  }

  // Downward and parallel rays do not leave the water half-space. Preserve their
  // native finite-hit or miss behavior, including the native far attenuation tail.
  if (viewDir.z <= 0.0f)
  {
    return segment;
  }

  const float exitDistance = depth / viewDir.z;
  if (isfinite(exitDistance) && (primaryMiss || exitDistance < hitDistance))
  {
    // The SDK ignores hitDistance on a miss and appends infinite attenuation.
    // A finite water exit therefore must also turn the volume query into a hit.
    segment.primaryMiss = false;
    segment.hitDistance = exitDistance;
    segment.empty = exitDistance == 0.0f;
  }
  return segment;
}

vec3 integrateVolumetricTransmittance(
  inout RNG randomState,
  const VolumeArgs volumeArgs,
  const float timeMS,
  const bool primaryMiss,
  const vec3 startPosition,
  const float hitDistance,
  const vec3 viewDir)
{
  if (!volumeArgs.enable)
  {
    return vec3(1.0f);
  }

  const VolumeDefinitionCamera camera = volumeArgs.cameras[froxelVolumeMain];
  float maxPathDistance = primaryMiss
    ? volumeArgs.froxelMaxDistance
    : hitDistance - (volumeArgs.froxelMaxDistance / volumeArgs.froxelDepthSlices) * volumeArgs.depthOffset;
  maxPathDistance = clamp(maxPathDistance, 0.0f, volumeArgs.froxelMaxDistance);

  const vec3 targetPosition = startPosition + viewDir * maxPathDistance;
  const vec3 startPositionTranslated = worldToTranslatedWorld(camera, startPosition);
  const vec3 targetPositionTranslated = worldToTranslatedWorld(camera, targetPosition);
  const vec3 targetVector = targetPositionTranslated - startPositionTranslated;
  const uint numSteps = volumeArgs.froxelDepthSlices / 4;

  vec3 previousTranslatedWorldPosition = startPositionTranslated;
  vec3 accumulatedTransmittance = vec3(1.0f);

  for (uint z = 0; z < numSteps; z++)
  {
    const float t = (float(z + 1) + getNextSampleBlueNoise(randomState)) / float(numSteps + 1);
    const float nonlinearT = pow(t, volumeArgs.froxelDepthSliceDistributionExponent);
    const vec3 currentTranslatedWorldPosition = startPositionTranslated + targetVector * nonlinearT;
    const float stepSize = length(currentTranslatedWorldPosition - previousTranslatedWorldPosition);
    const float density = sampleDensityField(
      volumeArgs,
      camera,
      previousTranslatedWorldPosition,
      currentTranslatedWorldPosition,
      stepSize,
      timeMS);

    accumulatedTransmittance *= calcVolumetricAttenuation(
      volumeArgs,
      camera,
      false,
      stepSize,
      previousTranslatedWorldPosition,
      viewDir,
      density);
    previousTranslatedWorldPosition = currentTranslatedWorldPosition;
  }

  if (primaryMiss)
  {
    accumulatedTransmittance *= calcVolumetricAttenuation(
      volumeArgs, camera, true, 0.0f, previousTranslatedWorldPosition, viewDir);
  }
  else if (hitDistance > volumeArgs.froxelMaxDistance)
  {
    accumulatedTransmittance *= calcVolumetricAttenuation(
      volumeArgs,
      camera,
      false,
      hitDistance - volumeArgs.froxelMaxDistance,
      previousTranslatedWorldPosition,
      viewDir);
  }

  return accumulatedTransmittance;
}

#if COMPOSITE_SKY_PROVIDER
struct VolumeCloudLayer
{
  float distance;
  float opacity;
};

VolumeCloudLayer volumeCloudLayer(vec3 cloud, bool depthTest, float surfaceKm)
{
  VolumeCloudLayer layer;
  layer.distance = 0.0f;
  layer.opacity = 0.0f;
  if (cloud.z <= 0.0f || cloud.x < 0.0f || cloud.y < cloud.x || !all(isfinite(cloud)))
  {
    return layer;
  }

  // Treat the cloud as a layer at its opacity-weighted depth. For a surface inside
  // the cloud, use the centroid of the visible part's exponential extinction profile.
  const float visibility = depthTest ? numosCloudDepthVisibility(cloud.x, cloud.y, surfaceKm, cloud.z) : 1.0f;
  layer.opacity = cloud.z * visibility;
  float depthKm = cloud.y;
  if (visibility > 0.0f && visibility < 1.0f)
  {
    const float opacity = layer.opacity;
    const float tau = -log(max(1.0f - opacity, 1e-6f));
    const float mean = opacity < 0.02f ? 0.5f - opacity / 12.0f : 1.0f / tau - (1.0f - opacity) / opacity;
    depthKm = min(depthKm, lerp(cloud.x, surfaceKm, mean));
  }
  layer.distance = numosKmToWorld(depthKm, skyArgs);
  return layer;
}

// The cloud's premultiplied composite multiplies the volume's full integral by
// cloud transmittance. Restore only the share lost from the camera-to-cloud segment.
vec3 cloudVolumeCorrection(
  RNG randomState,
  RNG froxelRandomState,
  uint2 pixelCoordinate,
  vec2 volumeUV,
  vec3 cameraPosition,
  vec3 viewDirection,
  WaterViewSegment segment,
  VolumeCloudLayer cloud,
  vec3 totalScatter)
{
  if (cloud.opacity <= 0.0f || cloud.distance <= 0.0f)
  {
    return vec3(0.0f);
  }

  // Match the native march's end, including its surface depth bias. Outside the
  // froxel grid the SDK only accumulates extinction, so far clouds need no extra march.
  const float gridEnd = cb.volumeArgs.froxelMaxDistance;
  const float depthBias = gridEnd / cb.volumeArgs.froxelDepthSlices * cb.volumeArgs.depthOffset;
  const float segmentEnd = segment.primaryMiss ? gridEnd : min(segment.hitDistance - depthBias, gridEnd);
  if (cloud.distance >= segmentEnd)
  {
    return totalScatter * cloud.opacity;
  }

  // Reuse both sequences so the full and truncated integrals have correlated jitter.
  // This is a medium depth, so do not offset it as if it were an opaque hit.
  const RNG savedFroxelRandomState = volumeSamplingRng;
  volumeSamplingRng = froxelRandomState;
  VolumeArgs volumeArgs = cb.volumeArgs;
  volumeArgs.depthOffset = 0.0f;
  vec3 frontScatter = vec3(0.0f);
  vec3 transmittance = vec3(1.0f);
  integrateVolumetricNEE(
    randomState, VolumeFilteredRadianceAge, VolumeFilteredRadianceY, VolumeFilteredRadianceCoCg,
    volumeArgs, cb.timeSinceStartMS, pixelCoordinate, volumeUV, false, cameraPosition, cloud.distance, viewDirection,
    frontScatter, transmittance);
  volumeSamplingRng = savedFroxelRandomState;

  // The independently spaced integrals need not be monotonic for every frame.
  // Bound the retained share so no channel gains more than the original scatter.
  return min(max(frontScatter, vec3(0.0f)), max(totalScatter, vec3(0.0f))) * cloud.opacity;
}
#endif

void applyVolumetricLighting(
  uint2 pixelCoordinate,
  inout RNG randomState,
  CameraDirections primaryRayDirections,
  bool pixelIsActive,
  bool primaryMiss,
  float viewDistance,
  float volumetricRadianceScale,
  vec3 remodulatedTotalSecondaryRadiance,
  vec3 sharedRadiance,
#if COMPOSITE_SKY_PROVIDER
  bool performedPSR,
  float psrSurfaceKm,
  out vec3 volumeCloudRestore,
  out vec3 alphaVolumeCloudRestore,
  out vec3 nativeVolumeScatter,
  out vec3 nativeAlphaVolumeScatter,
#endif
  out vec3 volumeAttenuation,
  out vec3 controlMaskVolumeAttenuation,
  out vec3 alphaBlendOutput,
  out float backgroundAlpha,
  out vec3 radianceOutput,
  // The alpha-blend surface's hit distance in world units, and whether one was found at this pixel.
  // applyCloudComposite fogs the surface by its own distance (see cloudDepthVisibility),
  // so foliage is not drawn crisp through a cloud that fogs the ground beneath it.
  out bool alphaBlendSurfaceValid,
  out float alphaBlendHitDistance,
  out vec3 alphaVolumeAttenuation)
{
  alphaBlendSurfaceValid = false;
  alphaBlendHitDistance = 0.0f;
  alphaVolumeAttenuation = vec3(1.0f);

  // Override the default volume sampling RNG seed offset
  setVolumeSamplingRngSeed(1);

  // Calculate volumetric radiance and attenuation if volumetric lighting is enabled

  vec3 volumetricPreintegratedRadiance = vec3(0);
  volumeAttenuation = vec3(1);
  controlMaskVolumeAttenuation = vec3(1);
  alphaBlendOutput = vec3(0);
  backgroundAlpha = 1.0f;

  // Note: This is only evaluated when volumetrics are enabled, no external check is needed.
  // Todo: Using Primary linear view Z for now, not the best option as this does not work with PSR (among other effects like
  // Portals and particles), but fine for initial testing.
  // Skipped at union-inactive pixels: the integration is expensive and its result only contributes
  // through paths gated on remodulated radiance, which is zero at those pixels anyway.
  // When sparse volumetrics is disabled for this pixel's primary classification, volumetrics run at
  // every pixel (full rate) and are not scaled below.
  const bool fullRateVolumetrics = primaryMiss
    ? !bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryMiss)
    : !bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryHit);
  const vec3 cameraPosition = cameraGetWorldPosition(cb.camera);
  vec2 volumeUV = cameraPixelCoordinateToScreenUV(cb.camera, pixelCoordinate);
  volumeUV.x /= cb.volumeArgs.numFroxelVolumes;
  const WaterViewSegment viewSegment = waterViewSegmentLength(
    primaryMiss, viewDistance, cameraPosition, primaryRayDirections.worldDirection);
#if COMPOSITE_SKY_PROVIDER
  volumeCloudRestore = vec3(0.0f);
  alphaVolumeCloudRestore = vec3(0.0f);
  nativeAlphaVolumeScatter = vec3(0.0f);
  vec3 cloud = vec3(-1.0f, 0.0f, 0.0f);
  if (cb.volumeArgs.enable && cb.skyProviderActive != 0 && cb.skyCloudsValid != 0 &&
      skyArgs.cloudRenderRTEnable != 0u && (!performedPSR || psrSurfaceKm > 0.0f))
  {
    const float opacity = saturate(1.0f - SkyCloudRender.Load(int3(pixelCoordinate, 0)).a);
    cloud = vec3(SkyCloudDepth.Load(int3(pixelCoordinate, 0)).xy, opacity);
  }
#endif
  if (pixelIsActive || fullRateVolumetrics)
  {
    if (!viewSegment.empty)
    {
#if COMPOSITE_SKY_PROVIDER
      const RNG viewRandomState = randomState;
      const RNG viewFroxelRandomState = volumeSamplingRng;
#endif
      integrateVolumetricNEE(
        randomState, VolumeFilteredRadianceAge, VolumeFilteredRadianceY, VolumeFilteredRadianceCoCg,
        cb.volumeArgs, cb.timeSinceStartMS, pixelCoordinate, volumeUV, viewSegment.primaryMiss, cameraPosition, viewSegment.hitDistance, primaryRayDirections.worldDirection,
        volumetricPreintegratedRadiance, volumeAttenuation);
#if COMPOSITE_SKY_PROVIDER
      const VolumeCloudLayer layer = volumeCloudLayer(cloud, performedPSR, psrSurfaceKm);
      volumeCloudRestore = cloudVolumeCorrection(viewRandomState, viewFroxelRandomState,
        pixelCoordinate, volumeUV, cameraPosition, primaryRayDirections.worldDirection, viewSegment, layer,
        volumetricPreintegratedRadiance) * volumetricRadianceScale;
#endif
    }
    controlMaskVolumeAttenuation = volumeAttenuation;
  }
  else
  {
    // The control mask remains dense when volumetric radiance integration uses sparse pixels.
    // Dense sky composition also needs the transmittance at inactive misses, since it attenuates the sky.
    const bool denseSky = primaryMiss && !cb.sparseRenderingArgs.enableSparsePrimaryRayMissComposition;
    if (cb.enableDlssNrVolumetricControlMask || denseSky)
    {
      RNG transmittanceRandomState = randomState;
      const vec3 transmittance = viewSegment.empty ? vec3(1.0f) : integrateVolumetricTransmittance(
        transmittanceRandomState,
        cb.volumeArgs,
        cb.timeSinceStartMS,
        viewSegment.primaryMiss,
        cameraPosition,
        viewSegment.hitDistance,
        primaryRayDirections.worldDirection);
      controlMaskVolumeAttenuation = transmittance;
      if (denseSky)
      {
        volumeAttenuation = transmittance;
      }
    }
  }

  // Stochastic alpha blend

  if (cb.enableStochasticAlphaBlend)
  {    
    AlphaBlendSurface surface = AlphaBlendSurface.createFromPacked(AlphaBlendGBuffer[pixelCoordinate], cb.alphaBlendSurfacePackMult);

    // composite_alpha_blend only writes the radiance where the surface is valid.
    vec4 centerLight = vec4(0.0f);
    if (surface.isValid())
    {
      centerLight = AlphaBlendRadiance[pixelCoordinate];
    }

    bool discardPixel = cb.stochasticAlphaBlendDiscardBlackPixel && all(centerLight.xyz == 0);

    if (!discardPixel && surface.isValid())
    {
      vec3 particleNormal = surface.normal;
      backgroundAlpha = surface.backgroundTransparency;
      alphaBlendSurfaceValid = true;
      alphaBlendHitDistance = surface.hitT;

      vec4 totalLight = vec4(centerLight.xyz, 1);

      if (cb.stochasticAlphaBlendEnableFilter)
      {
        float minHitT = surface.hitT;
        float maxHitT = surface.hitT;
        float4 multilayerLight = totalLight;
        for (int i = 0; i < 25; ++i)
        {
          int2 offset = int2(i % 5, i / 5) - 2;
          if (all(offset == 0))
          {
            continue;
          }
          int2 neighborPixel = clamp(int2(pixelCoordinate) + offset * 2, int2(0), cb.camera.resolution - 1);

          AlphaBlendSurface neighborSurface = AlphaBlendSurface.createFromPacked(AlphaBlendGBuffer[neighborPixel], cb.alphaBlendSurfacePackMult);
          if (neighborSurface.isValid())
          {
            const CameraDirections neighborRayDirections = cameraPixelCoordinateToDirection(cb.camera, neighborPixel.xy);
            vec3 neighborPosition = cameraPosition + neighborSurface.hitT * neighborRayDirections.worldDirection;

            const float transparencyBandwidth = 0.05;
            const float distanceWeight = 0.5;
            float weight = exp(
              -abs(neighborSurface.backgroundTransparency - surface.backgroundTransparency) / transparencyBandwidth +
              // Note: Convert offset to float to avoid need for integer dot product Vulkan feature to be enabled.
              -distanceWeight * dot(float2(offset), float2(offset))
            );

            minHitT = min(minHitT, neighborSurface.hitT);
            maxHitT = max(maxHitT, neighborSurface.hitT);

            vec4 neighborLight = AlphaBlendRadiance[neighborPixel];
            multilayerLight += vec4(neighborLight.xyz * weight, weight);
          }
        }
        multilayerLight.rgb /= multilayerLight.w;

        float depthRange = maxHitT - minHitT;
        float depthBandwidth = 0.05;
        totalLight.xyz = lerp(totalLight.xyz, multilayerLight.xyz, saturate(depthRange / surface.hitT / depthBandwidth));
      }
      alphaBlendOutput = totalLight.xyz;

      if (cb.volumeArgs.enable)
      {
        vec3 alphaVolumetricPreintegratedRadiance = vec3(0.0f, 0.0f, 0.0f);
#if COMPOSITE_SKY_PROVIDER
        float alphaCloudOpacity = 0.0f;
#endif
        const WaterViewSegment alphaSegment = waterViewSegmentLength(
          false, surface.hitT, cameraPosition, primaryRayDirections.worldDirection);
        if (!alphaSegment.empty)
        {
#if COMPOSITE_SKY_PROVIDER
          const RNG alphaRandomState = randomState;
          const RNG alphaFroxelRandomState = volumeSamplingRng;
#endif
          integrateVolumetricNEE(
            randomState, VolumeFilteredRadianceAge, VolumeFilteredRadianceY, VolumeFilteredRadianceCoCg,
            cb.volumeArgs, cb.timeSinceStartMS, pixelCoordinate, volumeUV, alphaSegment.primaryMiss, cameraPosition, alphaSegment.hitDistance, primaryRayDirections.worldDirection,
            alphaVolumetricPreintegratedRadiance, alphaVolumeAttenuation);
#if COMPOSITE_SKY_PROVIDER
          if (!performedPSR)
          {
            const VolumeCloudLayer layer = volumeCloudLayer(cloud, true, numosWorldToKm(surface.hitT, skyArgs));
            alphaCloudOpacity = layer.opacity;
            alphaVolumeCloudRestore = cloudVolumeCorrection(alphaRandomState, alphaFroxelRandomState,
              pixelCoordinate, volumeUV, cameraPosition, primaryRayDirections.worldDirection, alphaSegment, layer,
              alphaVolumetricPreintegratedRadiance) * (1.0f - backgroundAlpha);
          }
#endif
        }

        alphaBlendOutput *= alphaVolumeAttenuation * (1 - backgroundAlpha);
        const vec3 coveredVolumeScatter = alphaVolumetricPreintegratedRadiance * (1.0f - backgroundAlpha);
        alphaBlendOutput += coveredVolumeScatter;
#if COMPOSITE_SKY_PROVIDER
        nativeAlphaVolumeScatter = coveredVolumeScatter * (1.0f - alphaCloudOpacity) + alphaVolumeCloudRestore;
#endif
      }
      else
      {
        const vec4 fogColor = calculateFog(surface.hitT);
        alphaBlendOutput = alphaBlendOutput * (1.0f - fogColor.a) + fogColor.rgb * fogColor.a;
        alphaBlendOutput *= (1 - backgroundAlpha);
      }

      // No sparse compensation scaling: alphaBlendOutput is already a dense per-pixel signal.
      // composite_alpha_blend writes AlphaBlendRadiance at every pixel, sampling the denoised
      // (dense) primary radiance buffers, so there are no sparse holes to compensate for.
      // Applying radianceScale here would over-count active pixels and amplify surfaces seen
      // through alpha-blended particles.

      if (surface.hasEmissive)
      {
        alphaBlendOutput += sharedRadiance;
      }
    }

    updateAlphaBlendDebugView(pixelCoordinate, surface);
  }

  radianceOutput = volumetricPreintegratedRadiance * volumetricRadianceScale;
#if COMPOSITE_SKY_PROVIDER
  nativeVolumeScatter = radianceOutput;
#endif
  radianceOutput += remodulatedTotalSecondaryRadiance * volumeAttenuation;
}

void applySkyContribution(
  uint2 pixelCoordinate,
  CameraDirections primaryRayDirections,
  bool primaryMiss,
  float radianceScale,
  vec3 volumeAttenuation,
  inout vec3 radianceOutput)
{
  if (!primaryMiss)
  {
    return;
  }

  if (!cb.domeLightArgs.active)
  {
    // The primary-miss handler in geometry_resolver.slangh already put the sky radiance
    // into SharedRadiance, so adding SkyMatte here would count the sky twice.
    return;
  }

  vec3 skyContribution = cb.domeLightArgs.radiance * sampleDomeLightTexture(SkyLight, primaryRayDirections.worldDirection, cb.domeLightArgs.worldToLightTransform) * volumeAttenuation;

  if (cb.sparseRenderingArgs.mode != SparseRenderingMode::Off &&
      cb.sparseRenderingArgs.enableSparsePrimaryRayMissComposition)
  {
    skyContribution *= radianceScale;
  }

  radianceOutput += skyContribution;
}

#if COMPOSITE_SKY_PROVIDER
float rasterizedTwilightDiskMask(float sunCos)
{
  const float disk = cb.sunHazeDirectionAndDisk.w;
  if (disk >= 1.0f) {
    return 0.0f;
  }
  const float edge = cb.sunHazeWeatherAndPhase.z;
  const float duskFeather = (1.0f - cb.sunHazeWeatherAndPhase.w) *
    (1.0f - smoothstep(0.018f, 0.096f, cb.sunHazeDirectionAndDisk.z));
  // Protect the bright center while letting the sunset grade reach the translucent rim.
  return smoothstep(lerp(edge, disk, 0.58f * duskFeather),
    lerp(disk, 1.0f, 0.70f * duskFeather), sunCos);
}

float rasterizedTwilightWeight(vec3 direction)
{
  const float twilight = cb.sunHazeWeatherAndPhase.x + cb.sunHazeWeatherAndPhase.y;
  const float sunCos = dot(direction, cb.sunHazeDirectionAndDisk.xyz);
  // Spread warmth along the horizon and taper it more quickly above and below the sun.
  const float aroundSun = smoothstep(0.7880108f, 0.9876883f, sunCos); // 38 to 9 degrees.
  const float vertical = 1.0f - smoothstep(0.21f, 0.43f, abs(direction.z - cb.sunHazeDirectionAndDisk.z));
  return twilight * aroundSun * vertical * (1.0f - rasterizedTwilightDiskMask(sunCos));
}

vec3 rasterizedSunnyDuskUpper(float height, float offSun)
{
  const vec3 teal = lerp(vec3(0.12f, 0.24f, 0.266f), vec3(0.145f, 0.218f, 0.233f), offSun);
  const vec3 gray = lerp(vec3(0.125f, 0.177f, 0.195f), vec3(0.119f, 0.173f, 0.194f), offSun);
  return lerp(teal, gray, smoothstep(0.18f, 0.58f, height));
}

vec3 rasterizedDuskBackdropDelta(vec3 backdrop, vec3 direction)
{
  const vec4 phase = cb.sunHazeWeatherAndPhase;
  const float weatherWeight = 0.88f * phase.x + 0.94f * phase.y;
  if (weatherWeight <= 0.0f || phase.w > 0.5f) {
    return vec3(0.0f);
  }

  const vec3 sun = cb.sunHazeDirectionAndDisk.xyz;
  const float height = direction.z;
  // Leave the lower sky to the post-cloud, sun-centered glow.
  const float weight = weatherWeight * smoothstep(0.065f, 0.210f, height) *
    (1.0f - rasterizedTwilightDiskMask(dot(direction, sun)));
  if (weight <= 0.0f) {
    return vec3(0.0f);
  }

  const float azimuthLength = sqrt(max(dot(direction.xy, direction.xy) * dot(sun.xy, sun.xy), 1e-8f));
  const float azimuthCos = clamp(dot(direction.xy, sun.xy) / azimuthLength, -1.0f, 1.0f);
  const float sunward = smoothstep(0.62f, 0.995f, azimuthCos);
  const float sunny = phase.x / (phase.x + phase.y);
  const float amber = sunward * (1.0f - smoothstep(0.018f, 0.115f, height));
  const vec3 horizon = lerp(vec3(0.94f, 0.28f, 0.27f), vec3(1.0f, 0.49f, 0.22f), amber);
  vec3 palette = lerp(horizon, vec3(0.76f, 0.13f, 0.43f), smoothstep(0.0f, 0.125f, height));
  palette = lerp(palette, vec3(0.31f, 0.055f, 0.76f), smoothstep(0.085f, 0.248f, height));
  palette = lerp(palette, vec3(0.19f, 0.038f, 0.68f), smoothstep(0.25f, 0.52f, height));

  palette = lerp(palette, rasterizedSunnyDuskUpper(height, 0.5f * (1.0f - azimuthCos)), sunny);

  const float altitude = smoothstep(0.065f, 0.42f, height);
  const float luminance = calcBt709Luminance(backdrop) * lerp(0.96f, 0.57f, altitude) *
    lerp(1.0f, 0.75f, sunny * altitude);
  const vec3 graded = palette * (luminance / calcBt709Luminance(palette));
  return (graded - backdrop) * weight;
}

vec3 rasterizedDuskColorDelta(vec3 skyRadiance, vec3 direction)
{
  const vec4 phase = cb.sunHazeWeatherAndPhase;
  const float height = direction.z;
  const float zenith = smoothstep(0.31f, 0.98f, height);
  const float strength = lerp(0.95f * phase.x + 0.97f * phase.y, phase.x + phase.y, zenith);
  if (strength <= 0.0f || phase.w > 0.5f) {
    return vec3(0.0f);
  }

  const vec3 sun = cb.sunHazeDirectionAndDisk.xyz;
  const float azimuthLength = sqrt(max(dot(direction.xy, direction.xy) * dot(sun.xy, sun.xy), 1e-8f));
  const float azimuthCos = clamp(dot(direction.xy, sun.xy) / azimuthLength, -1.0f, 1.0f);
  const float azimuthHalfSine = sqrt(0.5f * (1.0f - azimuthCos));
  const float offSun = smoothstep(0.045f, 0.98f, azimuthHalfSine);
  const float coolSky = lerp(offSun, 1.0f, smoothstep(0.23f, 0.55f, height));
  const float sunny = phase.x / (phase.x + phase.y);

  const float weight = strength * (1.0f - rasterizedTwilightDiskMask(dot(direction, sun)));
  const float luminance = calcBt709Luminance(skyRadiance);
  const float upperWeight = smoothstep(lerp(0.14f, 0.086f, offSun), lerp(0.34f, 0.25f, offSun), height);
  const vec3 blue = lerp(vec3(0.047f, 0.025f, 0.78f), vec3(0.009f, 0.020f, 0.64f), smoothstep(0.24f, 0.53f, height));
  const vec3 extraSky = lerp(vec3(0.23f, 0.036f, 0.74f), blue, coolSky);
  const vec3 upperPalette = lerp(extraSky, rasterizedSunnyDuskUpper(height, offSun), sunny);
  const float extraLuminance = lerp(0.85f, 0.48f, smoothstep(0.17f, 0.43f, height)) * lerp(1.0f, 0.52f, coolSky);
  const float sunnyLuminance = lerp(0.55f, 0.24f, smoothstep(0.12f, 0.62f, height)) * lerp(1.0f, 0.84f, offSun);
  const float upperLuminance = lerp(extraLuminance, sunnyLuminance, sunny);
  const float zenithLuminance = lerp(1.0f, 0.012f, zenith);
  const vec3 upper = upperPalette * (luminance * upperLuminance * zenithLuminance / calcBt709Luminance(upperPalette));
  vec3 delta = (upper - skyRadiance) * upperWeight;

  const float lowerWeight = (1.0f - upperWeight) * (1.0f - smoothstep(0.155f, 0.260f, height));
  if (lowerWeight > 0.0f) {
    const float sunHeight = sun.z;
    const float redAtHorizon = smoothstep(-0.054f, -0.018f, sunHeight) *
      (1.0f - smoothstep(0.016f, 0.120f, sunHeight));
    const float crestTaper = lerp(2.5f, 6.5f, smoothstep(0.55f, 0.95f, redAtHorizon));
    const float crest = exp(-crestTaper * (1.0f - azimuthCos));
    // These overlapping glows rise and broaden toward the sun. None has a flat color band.
    const float extent = lerp(0.48f, 1.0f, crest);
    const float redCenter = lerp(0.010f, 0.020f, crest) +
      lerp(0.016f, 0.052f, crest) * smoothstep(0.020f, 0.100f, sunHeight);
    const float centeredHeight = (height - redCenter) / extent;
    const float redDistance = centeredHeight / 0.060f;
    const float goldDistance = (centeredHeight - 0.053f) / 0.036f;
    const float paleDistance = (centeredHeight - 0.108f) / 0.058f;
    const float brightCrest = crest * crest;
    const float emberWeight = 1.65f * redAtHorizon * crest * exp(-0.5f * redDistance * redDistance);
    const float goldWeight = 0.63f * brightCrest * exp(-0.5f * goldDistance * goldDistance);
    const float paleWeight = 0.86f * brightCrest * exp(-0.5f * paleDistance * paleDistance);
    const vec3 lowAir = lerp(vec3(1.0f, 0.58f, 0.59f), vec3(0.60f, 0.39f, 0.79f), offSun);
    const vec3 extraAir = lerp(lowAir, vec3(0.65f, 0.30f, 0.77f), smoothstep(-0.018f, 0.225f, height));
    const vec3 sunnyFacing = lerp(vec3(0.91f, 0.78f, 0.47f), vec3(0.32f, 0.44f, 0.43f), smoothstep(0.04f, 0.19f, height));
    const float blushHeight = (height - 0.088f) / 0.059f;
    const vec3 sunnyOpposite = lerp(vec3(0.26f, 0.38f, 0.39f), vec3(0.55f, 0.43f, 0.38f), exp(-0.5f * blushHeight * blushHeight));
    const vec3 airColor = lerp(extraAir, lerp(sunnyFacing, sunnyOpposite, offSun), sunny);
    const vec3 afterglow = airColor * 0.58f + vec3(1.0f, 0.18f, 0.12f) * emberWeight +
      vec3(1.0f, 0.58f, 0.22f) * goldWeight + vec3(1.0f, 0.87f, 0.78f) * paleWeight;

    // The bright edge sits just above the horizon and shades continuously down into the dim air.
    const float glowBaseHeight = lerp(0.023f, 0.040f, crest);
    const float shadowWeight = (1.0f - smoothstep(-0.034f, glowBaseHeight, height)) *
      lerp(0.92f, 0.36f, smoothstep(0.012f, 0.100f, sunHeight));
    const vec3 extraShadow = lerp(vec3(0.36f, 0.12f, 0.29f), vec3(0.14f, 0.15f, 0.48f), offSun);
    const vec3 sunnyShadow = lerp(vec3(0.34f, 0.19f, 0.17f), vec3(0.17f, 0.26f, 0.27f), offSun);
    const vec3 lowerPalette = lerp(afterglow, lerp(extraShadow, sunnyShadow, sunny), shadowWeight);
    const float lowerLuminance = (0.94f - 0.14f * emberWeight) * lerp(1.0f, 0.18f, shadowWeight) *
      lerp(1.0f, lerp(0.87f, 0.70f, offSun), sunny);
    const vec3 lower = lowerPalette * (luminance * lowerLuminance / calcBt709Luminance(lowerPalette));
    delta += (lower - skyRadiance) * lowerWeight;
  }
  return delta * weight;
}

float rasterizedDuskAureoleWeight(vec3 direction)
{
  const vec4 phase = cb.sunHazeWeatherAndPhase;
  const vec3 sun = cb.sunHazeDirectionAndDisk.xyz;
  const float lowSun = 1.0f - smoothstep(0.023f, 0.105f, sun.z);
  return (1.0f - phase.w) * (phase.x + phase.y) * lowSun *
    smoothstep(0.941f, 0.997f, dot(direction, sun));
}

vec3 warmSunScatterDelta(vec3 scatter, float weight, float aureole)
{
  const vec3 hue = cb.sunHazeWeatherAndPhase.w > 0.5f
    ? vec3(1.0f, 0.34f, 0.065f) : vec3(1.0f, 0.095f, 0.048f);
  const float luma = calcBt709Luminance(scatter);
  const vec3 warmScatter = hue * (luma / calcBt709Luminance(hue));
  const vec3 warmGold = vec3(1.0f, 0.57f, 0.29f);
  const vec3 softened = warmGold * (0.57f * luma / calcBt709Luminance(warmGold));
  return lerp(lerp(scatter, warmScatter, weight), softened, aureole) - scatter;
}
#endif

// Aerial perspective takes cloudOverPixel to account for the air already included in the clouds.
// Numos works in its pre-exposed scale (cb.skyRadianceScale).

// The air between the camera and a surface at viewDistance (world units), or the sky on a primary
// miss. radianceThroughput weights the in-scatter.
// It is skipped while the camera is under water (cb.skyCameraInMedium), where the path tracer's medium
// owns every ray (NUMOS docs/aerial-perspective-v2.md, 4.4).
void applyAerialPerspective(
  uint2 pixelCoordinate,
  bool primaryMiss,
  float viewDistance,
  vec3 volumeAttenuation,
  vec3 radianceThroughput,
  vec4 cloudOverPixel,
  inout vec3 radianceOutput,
  float beamSurfaceDistance = -1.0f)
{
#if COMPOSITE_SKY_PROVIDER
  if (cb.skyProviderActive == 0 || cb.skyCameraInMedium != 0 ||
      cb.skyHostSkyOverride != 0 || skyArgs.apFroxelSizeX == 0u)
  {
    return;
  }
  // Haze starts at the native handoff in ray-distance world units. A homogeneous
  // native far tail attenuates the background but lies behind this in-scatter.
  vec3 hazeVolumeAttenuation = volumeAttenuation;
  if (cb.volumeArgs.enable && !cb.volumeArgs.enableNoiseFieldDensity && skyArgs.apStartDistance > 0.0f &&
      (primaryMiss || viewDistance > skyArgs.apStartDistance))
  {
    const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
    const vec3 direction = cameraScreenUVToDirection(cb.camera, screenUV, false).worldDirection;
    hazeVolumeAttenuation = calcVolumetricAttenuation(cb.volumeArgs, none, false,
      skyArgs.apStartDistance, cameraGetWorldPosition(cb.camera), direction);
  }
  const float scale = cb.skyRadianceScale;
  radianceOutput *= scale;
  // The rasterized sky is the distant background. Only the Numos sky already contains the
  // atmospheric column that the miss path replaces.
  const bool rasterizedSkyMiss = primaryMiss && cb.skyProviderActive == kNumosCloudsOverRasterizedSky;
  const bool replaceSkyAirColumn = primaryMiss && !rasterizedSkyMiss;
  const float airDistance = rasterizedSkyMiss ? kApNoSurface : viewDistance;
  vec3 airInScatter;
  vec3 airTransmittance;
  apCompositeAir(cb.camera, skyArgs,
    SkyApNearScatter, SkyApFarScatter, SkyApFarTransmittance, SkyApFroxelAux, SkyApLights, SkyApLightClusters,
    SkyApSampler, pixelCoordinate, replaceSkyAirColumn, airDistance, hazeVolumeAttenuation,
    radianceThroughput, cloudOverPixel, radianceOutput, airInScatter, airTransmittance);

  const float twilight = cb.sunHazeWeatherAndPhase.x + cb.sunHazeWeatherAndPhase.y;
  if (rasterizedSkyMiss && twilight > 0.0f && skyArgs.apDebugView == kApDebugViewOff) {
    const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
    const CameraDirections ray = cameraScreenUVToDirection(cb.camera, screenUV, false);
    const float grade = cb.sunHazeWeatherAndPhase.w > 0.5f ? 0.94f : 0.70f;
    const float strength = grade * rasterizedTwilightWeight(ray.worldDirection);
    const float aureole = rasterizedDuskAureoleWeight(ray.worldDirection);
    if (strength > 0.0f || aureole > 0.0f) {
      const float rangeWorld = skyArgs.apFroxelRange / max(abs(ray.viewDirection.z), 1e-6f);
      // Subtract the local lamp and beam glow that the near-field integration already added.
      const bool localAirCached = skyArgs.apLocalLightCount > 0u && rangeWorld > skyArgs.apStartDistance &&
        hasPreviousAirlight && previousAirlightEnd == asuint(rangeWorld);
      const vec3 localAir = localAirCached
        ? previousAirlight * hazeVolumeAttenuation * radianceThroughput : vec3(0.0f);
      const vec3 haze = max(airInScatter - localAir, vec3(0.0f));
      radianceOutput += warmSunScatterDelta(haze, strength, aureole);
    }
  }
  if (skyArgs.apDebugView != kApDebugViewOff && skyArgs.apDebugView != kApDebugViewNoSunOrSky) {
    radianceOutput = apDebugViewColor(cb.camera, skyArgs, SkyApFroxelAux, SkyApSampler, pixelCoordinate,
      replaceSkyAirColumn, airDistance, airInScatter, airTransmittance) * skyArgs.apDebugRadianceScale;
  }
  if (cb.volumeArgs.enable && skyArgs.apStartDistance > 0.0f &&
      skyArgs.padApDebug0 > 0.0f &&
      (skyArgs.apDebugView == kApDebugViewOff || skyArgs.apDebugView == kApDebugViewNoSunOrSky))
  {
    const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
    const CameraDirections ray = cameraScreenUVToDirection(cb.camera, screenUV, false);
    const float forwardPerDistance = max(abs(ray.viewDirection.z), 1e-6f);
    const float endWorld = min(skyArgs.apStartDistance, skyArgs.apFroxelRange / forwardPerDistance);
    const float surface = beamSurfaceDistance > 0.0f ? min(beamSurfaceDistance, viewDistance) : viewDistance;
    const float beamEnd = primaryMiss ? endWorld : min(endWorld, surface);
    radianceOutput += compositeBeforeHandoffBeams(SkyApLights, SkyApLightClusters, SkyApFroxelAux, SkyApSampler,
      skyArgs, cb.volumeArgs, screenUV, ray.worldDirection, forwardPerDistance, beamEnd) * radianceThroughput;
  }
  radianceOutput /= scale;
#endif
}

// The sun and moon disks on a camera ray that left the scene (the geometry resolver traced it without
// them, sky_provider.slangh): through the air (numosSkyDisks), through whatever the ray passed on its
// way out (radianceThroughput: alpha-blended cards, decals, the attenuation it stored), in Remix's
// radiance units (NUMOS's carry its pre-exposure, cb.skyRadianceScale), and added before the cloud
// composite so the screen clouds cover them by their own transmittance.
void applySkyDisks(bool primaryMiss, bool performedPSR, vec3 directionWorld, vec3 radianceThroughput,
                   inout vec3 radianceOutput)
{
#if COMPOSITE_SKY_PROVIDER
  if (cb.skyProviderActive != kNumosFullAtmosphere || cb.skyHostSkyOverride != 0 || !primaryMiss || performedPSR)
  {
    return;
  }
  // Scale the visible disk before NUMOS clamps it. Its coverage and scene lighting use the original args.
  AtmosphereArgs diskArgs = skyArgs;
  if (cb.moonDiskBrightness != 1.0f) {
    [unroll] for (uint i = 0u; i < MAX_MOONS; ++i) {
      diskArgs.moons[i].illuminance *= cb.moonDiskBrightness;
    }
  }
  radianceOutput += numosSkyDisks(directionWorld, diskArgs, diskArgs.isZUp != 0u) * radianceThroughput / cb.skyRadianceScale;
#endif
}

#if COMPOSITE_SKY_PROVIDER
float rasterizedCloudRadianceGain(uint2 pixelCoordinate)
{
  if (!cb.skyCloudsValid || !skyArgs.cloudRenderRTEnable || cb.domeLightArgs.active)
  {
    return 1.0f;
  }

  const vec4 cloud = SkyCloudRender.Load(int3(pixelCoordinate, 0));
  const float opacity = saturate(1.0f - cloud.a);
  if (opacity <= 1e-4f)
  {
    return 1.0f;
  }

  // Use the same matte and exposure as the camera's rasterized sky miss. The matte has no
  // scene geometry or glass in it, so the gain follows the sky continuously behind both.
  const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
  const CameraDirections ray = cameraScreenUVToDirection(cb.camera, screenUV, false);
  const vec3 directionYUp = normalize(worldToAtmosphereYUp(ray.worldDirection, skyArgs.isZUp != 0u, skyArgs.flipUpAxis != 0u));
  const vec3 numosSky = sampleSkyViewLutForRay(directionYUp, AtmosphereSkyViewLut, AtmosphereSkyViewSampler);
  const vec3 rasterSky = SkyLight.SampleLevel(screenUV, 0) * (cb.skyBrightness * cb.skyRadianceScale);
  return numosRasterizedCloudGain(cloud.rgb, opacity, rasterSky, numosSky);
}
#endif

// This frame's clouds over the sky and the surfaces in front of or inside them: the opaque result,
// the separate foreground layer (depth foregroundDepthKm) and alpha-blended surfaces.
// cloudOverPixel (NUMOS's scale): what was laid over the opaque result, for applyAerialPerspective.
// The sun's and moons' aureoles (the light the clouds' droplets diffract off the disks' paths) are
// part of the cloud render's radiance (NUMOS docs/night-sky.md, "Disk aureole").
void applyCloudComposite(
  uint2 pixelCoordinate,
  bool primaryMiss,
  float viewDistance,
  float backgroundAlpha,
  vec3 radianceThroughput,
  inout vec3 radianceOutput,
  inout vec3 alphaBlendOutput,
  bool alphaBlendSurfaceValid,
  float alphaBlendHitDistance,
  inout vec3 foregroundRadiance,
  float foregroundDepthKm,
  // A PSR surface that path tracing already traversed. Screen clouds are added only
  // when their depth places them in front of this surface.
  float psrSurfaceDistance,
  // Reflected rays already received their cloud contribution during path tracing.
  bool performedPSR,
  float cloudRadianceGain,
  out vec4 cloudOverPixel)
{
  cloudOverPixel = vec4(0.0f);
#if COMPOSITE_SKY_PROVIDER
  if (cb.skyProviderActive == 0 || cb.skyCloudsValid == 0 || skyArgs.cloudRenderRTEnable == 0u)
  {
    return;
  }
  // The conversion cancels on background radiance. Dividing it by the gain
  // scales the in-scatter NUMOS adds to each layer, while keeping transmittance unchanged.
  const float scale = cb.skyRadianceScale / cloudRadianceGain;
  radianceOutput *= scale;
  alphaBlendOutput *= scale;
  foregroundRadiance *= scale;
  numosApplyCloudComposite(cb.camera, skyArgs, SkyCloudRender, SkyCloudDepth, SkyApFarScatter, SkyApFarTransmittance,
    SkyApSampler, pixelCoordinate, primaryMiss, viewDistance, backgroundAlpha, radianceThroughput,
    radianceOutput, alphaBlendOutput, alphaBlendSurfaceValid, alphaBlendHitDistance,
    foregroundRadiance, foregroundDepthKm, performedPSR, cloudOverPixel);
  if (performedPSR && psrSurfaceDistance > 0.0f) {
    const vec2 depthKm = SkyCloudDepth.Load(int3(pixelCoordinate, 0)).xy;
    const float entryKm = depthKm.x;
    const float meanKm = depthKm.y;
    const vec4 cloudSample = SkyCloudRender.Load(int3(pixelCoordinate, 0));
    const vec4 cloud = vec4(cloudSample.rgb, 1.0f - cloudSample.a);
    const float visibility = numosCloudDepthVisibility(
      entryKm, meanKm, numosWorldToKm(psrSurfaceDistance, skyArgs), cloud.a);
    if (visibility > 0.0f) {
      // The cloud is in front of the PSR surface, so the surface's transmittance
      // must not tint it.
      radianceOutput = radianceOutput * (1.0f - cloud.a * visibility) +
        cloud.rgb * visibility;
      cloudOverPixel = vec4(
        cloud.rgb * visibility, cloud.a * visibility);
    }
  }
  radianceOutput /= scale;
  alphaBlendOutput /= scale;
  foregroundRadiance /= scale;
  cloudOverPixel.rgb *= cloudRadianceGain;
#endif
}

// Half the width of the opacity band over which a cloud's motion vector takes over from the surface's.
static const float kCloudMotionVectorBandHalfWidth = 0.15f;

// Gives a pixel the primary depth and screen-space motion vector of the cloud laid over it (cloudCoverage, its
// opacity), for the upscalers and frame generation. They take one layer per pixel, so the layer that dominates wins.
// The motion vector blends from the surface's to the cloud's across a band around cb.cloudMotionVectorCoverage,
// so a cloud edge does not flicker between the two layers. The depth switches in the middle of the band,
// because a blended depth would describe a surface that is not there.
// The cloud sits at the cloud render's transmittance-weighted mean distance and is reprojected as a static
// world-space point, which leaves out its drift with the wind.
// Returns the motion vector's cloud weight.
float applyCloudMotionVectors(uint2 pixelCoordinate, float cloudCoverage)
{
#if COMPOSITE_SKY_PROVIDER
  if (cb.cloudMotionVectors == 0 || cloudCoverage <= 0.0f)
  {
    return 0.0f;
  }

  // Entry and mean distance in km. The entry is negative where the ray met no cloud.
  const vec2 depthKm = SkyCloudDepth.Load(int3(pixelCoordinate, 0)).xy;
  if (depthKm.x < 0.0f || depthKm.y <= 0.0f)
  {
    return 0.0f;
  }

  const float threshold = cb.cloudMotionVectorCoverage;
  const float weight = smoothstep(threshold - kCloudMotionVectorBandHalfWidth, threshold + kCloudMotionVectorBandHalfWidth,
                                  cloudCoverage);
  if (weight <= 0.0f)
  {
    return 0.0f;
  }

  // The same projection the geometry resolver gives a primary hit: the unjittered camera ray, the jittered
  // projection for depth and the unjittered previous projection for motion.
  const float distanceWorld = numosKmToWorld(depthKm.y, skyArgs);
  const vec3 direction = cameraPixelCoordinateToDirection(cb.camera, pixelCoordinate, false).worldDirection;
  const vec3 cloudPosition = cameraGetWorldPosition(cb.camera) + direction * distanceWorld;

  const vec4 clip = mul(cb.camera.worldToProjectionJittered, vec4(cloudPosition, 1.0f));
  float cloudDepth = clip.z / clip.w;
  // A cloud past the far plane takes the depth of the sky behind it. A miss depth below 0.5 is a reversed depth range.
  const float missDepth = cb.cloudMotionVectorMissDepth;
  cloudDepth = missDepth >= 0.5f ? min(cloudDepth, missDepth) : max(cloudDepth, missDepth);

  const vec2 ndc = cameraPixelCoordinateToNDC(cb.camera, pixelCoordinate);
  const vec2 cloudMotion = cameraCalcMotionVectorPixel(cb.camera, ndc, cameraWorldPosToPrevNDC(cb.camera, cloudPosition));

  const bool cloudDominates = weight >= 0.5f;
  PrimaryScreenSpaceMotionVector[pixelCoordinate] = lerp(PrimaryScreenSpaceMotionVector[pixelCoordinate], cloudMotion, weight);
  if (cloudDominates)
  {
    PrimaryDepth[pixelCoordinate] = cloudDepth;
  }

  if (cb.useRayReconstruction)
  {
    PrimaryScreenSpaceMotionVectorDLSSRR[pixelCoordinate] =
      lerp(PrimaryScreenSpaceMotionVectorDLSSRR[pixelCoordinate], cloudMotion, weight);
    if (cloudDominates)
    {
      PrimaryDepthDLSSRR[pixelCoordinate] = cloudDepth;
    }
  }

  return weight;
#else
  return 0.0f;
#endif
}

// NV-DXVK start: Apply the full fog extent over the sky.
float applyFog(
  float viewDistance,
  bool primaryMiss,
  float radianceScale,
  inout vec3 radianceOutput)
{
  if (cb.volumeArgs.enable)
  {
    return 1.0f; // Volumetric fog is applied in volume integration
  }

  // Games can fog level geometry separately from their authored sky.
  if (primaryMiss && !cb.fogApplyToSky)
  {
    return 1.0f;
  }

  // Todo: Using view distance is a bit of a hack here, the primary emissive contribution will not be fully weighted correctly
  // as emissive hits will be over-attenuated.
  // Ray-miss depth is a denoiser sentinel, not a physical fog distance.
  const float fogDistance = primaryMiss ? cb.maxFogDistance : viewDistance;
  vec4 fogColor = calculateFog(fogDistance);

  if (cb.sparseRenderingArgs.mode != SparseRenderingMode::Off)
  {
    fogColor.xyz *= radianceScale;
  }

  // Blend fog over output
  radianceOutput = lerp(radianceOutput, fogColor.rgb, fogColor.a);

  return 1.0f - fogColor.a;
}
// NV-DXVK end

vec4 compositeResult(
  uint2 pixelCoordinate,
  bool pixelIsActive,
  GeometryFlags geometryFlags,
  float primaryLinearViewZ,
  bool primaryMiss,
  out float controlMaskTransmittance,
  out vec3 skyLayerOutput,
  out float cloudCoverage)
{
  // skyLayerOutput: the part of the returned radiance the sky provider's layer (its clouds and the
  // aerial perspective's in-scatter) contributes, for the upscaler's bias mask (cb.skyWriteBiasMask).
  // Every sky provider step is affine in its radiance input, out = T * in + S, so applying the same
  // step to the layer part alone carries that part through it: T * layer + S. It starts at zero; each
  // step adds its S (and attenuates what earlier steps added), and the host's own radiance never
  // enters it.
  const bool trackSkyLayer = kSkyProvider && cb.skyWriteBiasMask != 0;
  const bool cloudsOverRasterizedSky = kSkyProvider && cb.skyProviderActive == kNumosCloudsOverRasterizedSky;
  skyLayerOutput = vec3(0.0f);
  RNG randomState = createRNG(pixelCoordinate, cb.frameIdx, 0);

  // Load GBuffer Information.
  // PrimaryAttenuation and secondary GBuffer data are needed at every PSR pixel so the secondary
  // composition path in loadInputRadiance produces correct results regardless of sparse active
  // state. Primary GBuffer reads stay gated since
  // loadPrimaryRadiance is skipped on sparse-inactive pixels.
  const vec3 primaryAttenuation = r11g11b10ToColor(PrimaryAttenuation[pixelCoordinate]);
  vec3 primaryAlbedo = vec3(0);
  vec3 primarySpecularAlbedo = vec3(0);
  float perceptualRoughness = 0.0f;
  vec3 secondaryAttenuation = vec3(0);
  vec3 secondaryAlbedo = vec3(0);
  vec3 secondarySpecularAlbedo = vec3(0);
  if (geometryFlags.secondarySurfaceMask)
  {
    secondaryAttenuation = r11g11b10ToColor(imageLoad(SecondaryAttenuation, pixelCoordinate));
    secondaryAlbedo = SecondaryAlbedo[pixelCoordinate].xyz;
    secondarySpecularAlbedo = SecondarySpecularAlbedo[pixelCoordinate].xyz;
  }
  if (pixelIsActive)
  {
    primaryAlbedo = PrimaryAlbedo[pixelCoordinate].xyz;
    primarySpecularAlbedo = PrimarySpecularAlbedo[pixelCoordinate].xyz;
    perceptualRoughness = PrimaryVirtualWorldNormalPerceptualRoughness[pixelCoordinate].w;
  }

  // Reconstruct the primary ray direction and view hit distance for the current pixel

  const CameraDirections primaryRayDirections = cameraPixelCoordinateToDirection(cb.camera, pixelCoordinate);
  const vec3 viewPosition = cameraReconstructViewPosition(cb.camera, primaryRayDirections.viewDirection, primaryLinearViewZ);
  // Note: Should be equal to the virtual hit distance just without needing to read it (since we need the linear view Z in world space for
  // other calculations here anyways and can just use it to reconstruct this).
  const float viewDistance = length(viewPosition);

  vec3 sharedRadiance;
  vec3 remodulatedTotalPrimaryRadiance;
  vec3 remodulatedTotalSecondaryRadiance;

  vec3 volumeAttenuation;
  vec3 controlMaskVolumeAttenuation;
  vec3 alphaBlendOutput;
  float backgroundAlpha;
  vec3 radianceOutput;
  vec3 sharedFinalOutput;
  bool alphaBlendSurfaceValid;
  float alphaBlendHitDistance;
  vec3 alphaVolumeAttenuation;

  // Determine radiance scales for sparse rendering. Scaling only applies at active pixels;
  // at inactive pixels the contributions that would be scaled (alpha blend, fog, sky) come from
  // dense buffers and should not be amplified.
  //   Note: if we reach this point for a primary ray miss when sparse primary ray misses are disabled
  //   then do not scale up the result (i.e. keep radianceScale = 1).
  const bool sparseScalingActive = pixelIsActive &&
                                   cb.sparseRenderingArgs.mode != SparseRenderingMode::Off &&
                                   (!primaryMiss || cb.sparseRenderingArgs.enableSparsePrimaryRayMissComposition);

  float radianceScale = 1.f;
  // Volumetric in-scatter is integrated at any active pixel (independent of primaryMiss / sky
  // sparse-composition), so its compensation scale must be computed independently of sparseScalingActive.
  // When sparse volumetrics is disabled for this pixel's primary classification, volumetrics run at every pixel and need no compensation.
  float volumetricRadianceScale = 1.f;
  if (sparseScalingActive)
  {
    // Sky, fog, and volumetrics compensate for inactive samples at the current sampling rate.
    radianceScale = calculateRadianceScaleFromSamplingRate(SparseRenderingPixelSamplingRate[pixelCoordinate]);
  }
  const bool sparseVolumetricsForThisPixel = primaryMiss
    ? bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryMiss)
    : bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryHit);
  if (pixelIsActive &&
      cb.sparseRenderingArgs.mode != SparseRenderingMode::Off &&
      sparseVolumetricsForThisPixel)
  {
    volumetricRadianceScale = calculateRadianceScaleFromSamplingRate(SparseRenderingPixelSamplingRate[pixelCoordinate]);
  }

  // Load Input Radiance
  loadInputRadiance(
    pixelCoordinate, geometryFlags, pixelIsActive,
    primaryAlbedo, primarySpecularAlbedo, primaryAttenuation,
    secondaryAlbedo, secondarySpecularAlbedo, secondaryAttenuation,
    perceptualRoughness, primaryMiss,
    sharedRadiance,
    remodulatedTotalPrimaryRadiance, remodulatedTotalSecondaryRadiance);

  // Shared radiance also contains transparent foreground emission, which must not
  // receive the background's atmospheric extinction. On a PSR ray this buffer
  // instead holds the distance to the reflector or refractor.
#if COMPOSITE_SKY_PROVIDER
  const vec4 foreground = AtmosphereForeground[pixelCoordinate];
  vec3 volumeCloudRestore;
  vec3 alphaVolumeCloudRestore;
  vec3 nativeVolumeScatter;
  vec3 nativeAlphaVolumeScatter;
#else
  const vec4 foreground = vec4(0.0f);
#endif
  const bool performedPSR = geometryFlags.performedAnyPSR();
  const bool hasPsrSurfaceDepth = kSkyProvider && performedPSR && foreground.w > 0.0f && cb.skyProviderActive != 0;
  const bool psrAerialSurface = hasPsrSurfaceDepth;
  const float psrSurfaceDistance = hasPsrSurfaceDepth ? numosKmToWorld(foreground.w, skyArgs) : 0.0f;

  // Calculate volumetric lighting
  applyVolumetricLighting(
    pixelCoordinate, randomState, primaryRayDirections, pixelIsActive, primaryMiss, viewDistance,
    volumetricRadianceScale, remodulatedTotalSecondaryRadiance, sharedRadiance,
#if COMPOSITE_SKY_PROVIDER
    performedPSR, hasPsrSurfaceDepth ? foreground.w : 0.0f, volumeCloudRestore, alphaVolumeCloudRestore,
    nativeVolumeScatter, nativeAlphaVolumeScatter,
#endif
    volumeAttenuation, controlMaskVolumeAttenuation,
    alphaBlendOutput, backgroundAlpha, radianceOutput,
    alphaBlendSurfaceValid, alphaBlendHitDistance, alphaVolumeAttenuation);

  // Calculate final combined radiance output
  // Note: The primary hit accumulated radiance value is not affected by the throughput (rather takes attenuation into account
  // while accumulating already), so it can be added in here without issue.
  radianceOutput += remodulatedTotalPrimaryRadiance * volumeAttenuation;

  const bool separateForeground = foreground.w > 0.0f && !performedPSR;
  vec3 foregroundRadiance = separateForeground ? min(max(foreground.rgb, vec3(0.0f)), max(sharedRadiance, vec3(0.0f))) : vec3(0.0f);
  const vec3 backdrop = sharedRadiance - foregroundRadiance;
  radianceOutput += backdrop;
#if COMPOSITE_SKY_PROVIDER
  const bool gradeRasterizedSky = cloudsOverRasterizedSky && primaryMiss && !performedPSR &&
    geometryFlags.portalSpace == PORTAL_SPACE_NONE && !cb.domeLightArgs.active &&
    !cb.skyCameraInMedium && !cb.skyHostSkyOverride && skyArgs.apDebugView == kApDebugViewOff;
  if (gradeRasterizedSky) {
    // The camera sees the game's matte here, with foreground emission separated above and clouds still to be composited.
    radianceOutput += rasterizedDuskBackdropDelta(backdrop, primaryRayDirections.worldDirection);
  }
#endif
  if (cb.debugViewIdx == DEBUG_VIEW_BEFORE_SKY_COMPOSITE) {
    storeInDebugView(pixelCoordinate, (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput);
  }
  if (cb.debugViewIdx == DEBUG_VIEW_SKY_SURFACE_CLASSIFICATION) {
    storeInDebugView(pixelCoordinate, performedPSR ? vec3(1.0f)
      : vec3(primaryMiss ? 1.0f : 0.0f, 1.0f - backgroundAlpha, separateForeground ? 1.0f : 0.0f));
  }
  const bool diagnoseAir = cb.debugViewIdx == DEBUG_VIEW_AERIAL_COMPOSITE_CHANGE;
  const vec3 foregroundBeforeAir = diagnoseAir ? foregroundRadiance : vec3(0.0f);
  if (separateForeground) {
    const float foregroundDistance = numosKmToWorld(foreground.w, skyArgs);
    const vec3 foregroundVolumeAttenuation = calcVolumetricAttenuation(cb.volumeArgs, none, false,
      foregroundDistance, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection);
    applyAerialPerspective(pixelCoordinate, false, foregroundDistance, foregroundVolumeAttenuation,
      saturate(vec3(1.0f) - primaryAttenuation), vec4(0.0f), foregroundRadiance);
  }
  const vec3 foregroundAirChange = diagnoseAir ? (foregroundRadiance - foregroundBeforeAir) * backgroundAlpha : vec3(0.0f);
  vec3 foregroundLayer = vec3(0.0f);
  if (trackSkyLayer && separateForeground) {
    const float foregroundDistance = numosKmToWorld(foreground.w, skyArgs);
    const vec3 foregroundVolumeAttenuation = calcVolumetricAttenuation(cb.volumeArgs, none, false,
      foregroundDistance, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection);
    applyAerialPerspective(pixelCoordinate, false, foregroundDistance, foregroundVolumeAttenuation,
      saturate(vec3(1.0f) - primaryAttenuation), vec4(0.0f), foregroundLayer);
  }

  // The sun and moon disks, behind the clouds.
  const bool diagnoseDisks = cb.debugViewIdx == DEBUG_VIEW_SKY_DISK_COMPOSITE_CHANGE;
  const vec3 beforeDisks = diagnoseDisks ? radianceOutput : vec3(0.0f);
  applySkyDisks(primaryMiss, performedPSR, primaryRayDirections.worldDirection, primaryAttenuation,
                radianceOutput);
  if (diagnoseDisks) {
    storeInDebugView(pixelCoordinate, (radianceOutput - beforeDisks) * backgroundAlpha);
  }

#ifdef COMPOSITE_NIGHT_APPEARANCE
  if (cb.skyProviderActive == kNumosFullAtmosphere && !cb.skyHostSkyOverride && !cb.skyCameraInMedium && primaryMiss && !performedPSR) {
    const vec3 adjustment = numosNightAppearanceAdjustment(primaryRayDirections.worldDirection, primaryAttenuation);
    if (any(adjustment != vec3(0.0f))) {
      radianceOutput = max(radianceOutput + adjustment, vec3(0.0f));
    }
  }
#endif

  if (cloudsOverRasterizedSky) {
    // The dome sky is added separately from the ray miss and needs the same cloud transmittance.
    applySkyContribution(pixelCoordinate, primaryRayDirections, primaryMiss, radianceScale, volumeAttenuation, radianceOutput);
  }

  // Clouds (NUMOS), before the aerial perspective: radianceOutput is the denoised surface radiance,
  // or on a sky pixel the cloudless sky the geometry resolver wrote (plus volumetrics). PSR pixels
  // receive path-traced clouds, plus screen clouds whose depth is in front of the PSR surface.
  const bool diagnoseCloud = cb.debugViewIdx == DEBUG_VIEW_CLOUD_COMPOSITE_CHANGE;
  const vec3 beforeCloud = diagnoseCloud ? (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput : vec3(0.0f);
  float cloudRadianceGain = 1.0f;
#if COMPOSITE_SKY_PROVIDER
  if (cloudsOverRasterizedSky)
  {
    cloudRadianceGain = rasterizedCloudRadianceGain(pixelCoordinate);
  }
#endif
  vec4 cloudOverPixel;
  applyCloudComposite(
    pixelCoordinate, primaryMiss, viewDistance, backgroundAlpha, primaryAttenuation,
    radianceOutput, alphaBlendOutput, alphaBlendSurfaceValid, alphaBlendHitDistance,
    foregroundRadiance, separateForeground ? foreground.w : 0.0f,
    psrSurfaceDistance,
    performedPSR, cloudRadianceGain, cloudOverPixel);
  vec3 cloudTwilightDelta = vec3(0.0f);
#if COMPOSITE_SKY_PROVIDER
  if (cloudsOverRasterizedSky && primaryMiss && !performedPSR && cloudOverPixel.a > 0.0f &&
      !cb.skyCameraInMedium && !cb.skyHostSkyOverride && skyArgs.apDebugView == kApDebugViewOff &&
      cb.sunHazeWeatherAndPhase.x + cb.sunHazeWeatherAndPhase.y > 0.0f) {
    // The visible cloud radiance contains the solar aureole and the air in front of the cloud.
    const float cloudGrade = cb.sunHazeWeatherAndPhase.w > 0.5f ? 0.40f : 0.44f;
    const float weight = cloudGrade * rasterizedTwilightWeight(primaryRayDirections.worldDirection);
    const float aureole = 0.68f * rasterizedDuskAureoleWeight(primaryRayDirections.worldDirection);
    const vec3 delta = warmSunScatterDelta(cloudOverPixel.rgb, weight, aureole);
    cloudOverPixel.rgb += delta;
    cloudTwilightDelta = delta / cb.skyRadianceScale;
    radianceOutput += cloudTwilightDelta;
  }
  radianceOutput += volumeCloudRestore;
  alphaBlendOutput += alphaVolumeCloudRestore;
#endif
  // The cloud's opacity after depth testing over the opaque result.
  cloudCoverage = cloudOverPixel.a;
  if (diagnoseCloud) {
    storeInDebugView(pixelCoordinate, (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput - beforeCloud);
  }
  const vec3 beforeAir = diagnoseAir ? (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput : vec3(0.0f);
#if COMPOSITE_SKY_PROVIDER
  // Native scatter sits in front of the NUMOS handoff. Keep the share that
  // survived cloud transmittance outside the aerial perspective composite.
  const bool separateNativeScatter = cb.volumeArgs.enable && cb.skyProviderActive != 0 &&
    cb.skyCameraInMedium == 0 && cb.skyHostSkyOverride == 0 && skyArgs.apFroxelSizeX != 0u &&
    (skyArgs.apDebugView == kApDebugViewOff || skyArgs.apDebugView == kApDebugViewNoSunOrSky);
  if (separateNativeScatter)
  {
    nativeVolumeScatter = nativeVolumeScatter * (1.0f - cloudCoverage) + volumeCloudRestore;
    radianceOutput -= nativeVolumeScatter;
    alphaBlendOutput -= nativeAlphaVolumeScatter;
  }
#endif
  vec3 radianceLayer = vec3(0.0f);
  vec3 alphaBlendLayer = vec3(0.0f);
  if (trackSkyLayer) {
    vec4 layerCloudOverPixel;
    applyCloudComposite(
      pixelCoordinate, primaryMiss, viewDistance, backgroundAlpha, primaryAttenuation,
      radianceLayer, alphaBlendLayer, alphaBlendSurfaceValid, alphaBlendHitDistance,
      foregroundLayer, separateForeground ? foreground.w : 0.0f,
      psrSurfaceDistance,
      performedPSR, cloudRadianceGain, layerCloudOverPixel);
    radianceLayer += cloudTwilightDelta;
  }

  // A PSR pixel (water, glass, mirrors) sums up to two replaced paths and shared radiance,
  // and each needs its own aerial perspective:
  //   * a path that hit something gets it at its own virtual distance, weighted by its own attenuation;
  //   * everything else gets it at the PSR surface's distance, where the air in front of the pixel ends.
  // The PSR surface distance comes from AtmosphereForeground.w, which the geometry resolver writes.
  if (psrAerialSurface) {
    const vec3 psrSurfaceVolumeAttenuation = calcVolumetricAttenuation(cb.volumeArgs, none, false,
      psrSurfaceDistance, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection);

    const bool primaryHit = primaryLinearViewZ != cb.primaryDirectMissLinearViewZ;
    const float secondaryHitDistance = geometryFlags.secondarySurfaceMask ? SecondaryHitDistance[pixelCoordinate] : -1.0f;
    const bool secondaryHit = secondaryHitDistance > 0.0f;

    vec3 primaryPart = primaryHit ? remodulatedTotalPrimaryRadiance * volumeAttenuation : vec3(0.0f);
    vec3 secondaryPart = secondaryHit ? remodulatedTotalSecondaryRadiance * volumeAttenuation : vec3(0.0f);
    vec3 restPart = radianceOutput - primaryPart - secondaryPart;

    const vec3 primaryWeight = primaryHit ? saturate(primaryAttenuation) : vec3(0.0f);
    const vec3 secondaryWeight = secondaryHit ? saturate(secondaryAttenuation) : vec3(0.0f);

    // Apply each segment to the two outputs consecutively so the layer reuses its local-light integral.
    // The pre-existing layer rides in restPart; the replacement paths start with an empty layer.
    vec3 primaryLayer = vec3(0.0f);
    vec3 secondaryLayer = vec3(0.0f);
    if (primaryHit) {
      applyAerialPerspective(pixelCoordinate, false, viewDistance, volumeAttenuation,
        primaryWeight, vec4(0.0f), primaryPart, psrSurfaceDistance);
      if (trackSkyLayer) {
        applyAerialPerspective(pixelCoordinate, false, viewDistance, volumeAttenuation,
          primaryWeight, vec4(0.0f), primaryLayer, psrSurfaceDistance);
      }
    }
    if (secondaryHit) {
      applyAerialPerspective(pixelCoordinate, false, secondaryHitDistance, volumeAttenuation,
        secondaryWeight, vec4(0.0f), secondaryPart, psrSurfaceDistance);
      if (trackSkyLayer) {
        applyAerialPerspective(pixelCoordinate, false, secondaryHitDistance, volumeAttenuation,
          secondaryWeight, vec4(0.0f), secondaryLayer, psrSurfaceDistance);
      }
    }
    applyAerialPerspective(pixelCoordinate, false, psrSurfaceDistance, psrSurfaceVolumeAttenuation,
      saturate(vec3(1.0f) - primaryWeight - secondaryWeight), vec4(0.0f), restPart);
    if (trackSkyLayer) {
      applyAerialPerspective(pixelCoordinate, false, psrSurfaceDistance, psrSurfaceVolumeAttenuation,
        saturate(vec3(1.0f) - primaryWeight - secondaryWeight), vec4(0.0f), radianceLayer);
      radianceLayer += primaryLayer + secondaryLayer;
    }
    radianceOutput = primaryPart + secondaryPart + restPart;
  } else {
    // Applied before the sky so it only affects geometry; the sky already carries its full column.
    // Background radiance already carries foreground transparency from the geometry resolver.
    // The sky already carries its full column; on a miss NUMOS replaces its first range with the
    // shadowed near field.
    applyAerialPerspective(pixelCoordinate, primaryMiss, viewDistance, volumeAttenuation,
      primaryAttenuation, cloudOverPixel, radianceOutput);
    if (trackSkyLayer) {
      // On a miss the layer so far is exactly the cloud laid over the sky (cloudOverPixel); with that
      // as its input NUMOS's miss branch keeps no sky, so the result is the clouds and the air alone.
      applyAerialPerspective(pixelCoordinate, primaryMiss, viewDistance, volumeAttenuation,
        primaryAttenuation, cloudOverPixel, radianceLayer);
    }
  }
  if (alphaBlendSurfaceValid) {
    applyAerialPerspective(pixelCoordinate, false, alphaBlendHitDistance, alphaVolumeAttenuation,
      vec3(1.0f - backgroundAlpha), vec4(0.0f), alphaBlendOutput);
    if (trackSkyLayer) {
      applyAerialPerspective(pixelCoordinate, false, alphaBlendHitDistance, alphaVolumeAttenuation,
        vec3(1.0f - backgroundAlpha), vec4(0.0f), alphaBlendLayer);
    }
  }

#if COMPOSITE_SKY_PROVIDER
  if (gradeRasterizedSky) {
    // Grade the composed sky before restoring foreground emission and native volume scatter.
    radianceOutput += rasterizedDuskColorDelta(radianceOutput, primaryRayDirections.worldDirection);
    if (trackSkyLayer) {
      radianceLayer += rasterizedDuskColorDelta(radianceLayer, primaryRayDirections.worldDirection);
    }
  }
  if (separateNativeScatter)
  {
    // At dusk the warm native airlight would otherwise fill the dark zenith after grading.
    const float overhead = gradeRasterizedSky && cb.sunHazeWeatherAndPhase.w < 0.5f
      ? (cb.sunHazeWeatherAndPhase.x + cb.sunHazeWeatherAndPhase.y) *
        smoothstep(0.50f, 0.98f, primaryRayDirections.worldDirection.z) : 0.0f;
    radianceOutput += nativeVolumeScatter * (1.0f - 0.985f * overhead);
    alphaBlendOutput += nativeAlphaVolumeScatter;
  }
#endif
  radianceOutput += foregroundRadiance;
  radianceLayer += foregroundLayer;
  if (diagnoseAir) {
    storeInDebugView(pixelCoordinate, radianceOutput * backgroundAlpha + alphaBlendOutput - beforeAir + foregroundAirChange);
  }

  if (!cloudsOverRasterizedSky) {
    applySkyContribution(pixelCoordinate, primaryRayDirections, primaryMiss, radianceScale, volumeAttenuation, radianceOutput);
  }

  // Apply fog
  // NV-DXVK start: Classify sky independently of the reconstructed miss depth.
  const float fogTransmittance = applyFog(viewDistance, primaryMiss, radianceScale, radianceOutput);
  // NV-DXVK end
  // The fog blends over the layer as over the rest, and adds none of its own.
  radianceLayer *= fogTransmittance;
  skyLayerOutput = radianceLayer * backgroundAlpha + alphaBlendLayer;
  controlMaskTransmittance = calcBt709Luminance(saturate(controlMaskVolumeAttenuation));
  controlMaskTransmittance *= fogTransmittance * backgroundAlpha;

  // Combine the alpha-blended foreground with the background before upscaling.
  return vec4(radianceOutput * backgroundAlpha + alphaBlendOutput, 1.f);
}

[shader("compute")]
[numthreads(COMPOSITE_THREAD_GROUP_WIDTH, COMPOSITE_THREAD_GROUP_HEIGHT, 1)]
void main(uint2 threadIndex : SV_DispatchThreadID, uint2 localIndex : SV_GroupThreadID)
{
  if (any(threadIndex >= cb.camera.resolution))
  {
    return;
  }

  preCompositeDebugView(threadIndex);

  uvec2 pixelCoordinate;
  const bool pixelIsActive = loadPixelCoordinate(
    threadIndex, ActiveLocalPixelCoords,
    cb.camera.resolution, cb.sparseRenderingArgs, pixelCoordinate);

  // Load GBuffer Information.
  // Always loaded (even at inactive pixels) because compositeResult uses primaryLinearViewZ
  // to compute viewDistance for fog and the alpha-blend volumetric path, and consults geometryFlags
  // for secondarySurfaceMask / firstSampledLobeIsSpecular.
  const GeometryFlags geometryFlags = geometryFlagsReadFromGBuffer(pixelCoordinate, SharedFlags);
  const float primaryLinearViewZ = PrimaryLinearViewZ[pixelCoordinate];
  // Note: Relying on the same sentinel value outputted to the linear view Z which NRD relies on, so this is safe (and lets us not have to read
  // in the cone radius texture which typically contains the flag we use to determine this).
  const bool primaryMiss = primaryLinearViewZ == cb.primaryDirectMissLinearViewZ
                           && !geometryFlags.performedAnyPSR();  // must not be PSR

  // Written from composite (rather than the prepare RR pass) so the value is gated by sparse activity
  if (cb.writeRayReconstructionHitDistance)
  {
    float hitDistance = 0;
    if (pixelIsActive && !primaryMiss &&
        (cb.enableReSTIRGI || geometryFlags.firstSampledLobeIsSpecular))
    {
      hitDistance = PrimaryIndirectSpecularRadianceHitDistance[pixelCoordinate].a;
    }
    RayReconstructionHitDistanceOutput[pixelCoordinate] = hitDistance;
  }

  float controlMaskTransmittance;
  vec3 skyLayer;
  float cloudCoverage;
  vec4 finalOutput = compositeResult(
    pixelCoordinate, pixelIsActive, geometryFlags, primaryLinearViewZ, primaryMiss,
    controlMaskTransmittance, skyLayer, cloudCoverage);

  const float cloudMotionWeight = applyCloudMotionVectors(pixelCoordinate, cloudCoverage);
  if (cb.debugViewIdx == DEBUG_VIEW_CLOUD_MOTION_VECTOR_MASK)
  {
    // Red: the cloud's weight in the motion vector. Green: the cloud's opacity. Blue: the depth is the cloud's.
    storeInDebugView(pixelCoordinate, vec3(cloudMotionWeight, cloudCoverage, cloudMotionWeight >= 0.5f ? 1.0f : 0.0f));
  }

  if (kSkyProvider && cb.skyWriteBiasMask != 0)
  {
    // The share of this pixel's radiance the sky provider's layer contributes. Its clouds and air come
    // temporally filtered by NUMOS already, and move with the wind and the view direction rather than
    // with the surface motion vectors the upscaler reprojects by, so the upscaler takes this frame's
    // colour in proportion.
    const float total = calcBt709Luminance(max(finalOutput.rgb, vec3(0.0f)));
    const float layerShare = total > 0.0f ? saturate(calcBt709Luminance(max(skyLayer, vec3(0.0f))) / total) : 0.0f;
    const float unorderedEmissive = cb.skyBiasMaskKeepUnorderedEmissive != 0 ? BiasCurrentColorMask[pixelCoordinate] : 0.0f;
    BiasCurrentColorMask[pixelCoordinate] = max(unorderedEmissive, layerShare);
  }

  if (cb.enableDlssNrVolumetricControlMask)
  {
    // Fog and alpha-blended volumetrics carry no stable surface detail for DLSS-NR to enhance.
    // Transmittance preserves the surface controls in clear regions and suppresses them as fog becomes opaque.
    const vec4 surfaceControlMask = DlssNrControlMask[pixelCoordinate];
    DlssNrControlMask[pixelCoordinate] = vec4(surfaceControlMask.rgb * controlMaskTransmittance, 1.f);
  }

  // The output is fp16 and pre-exposed (rtx_pre_exposure.h): a source far above the exposure (an uncalibrated
  // lamp or emissive at a night exposure) can exceed its range. Clamp rather than store an Inf, and drop a NaN,
  // so neither the upscaler's history nor the auto-exposure meter is poisoned by one pixel.
  finalOutput.rgb = all(isfinite(finalOutput.rgb)) ? min(finalOutput.rgb, vec3(float16Max)) : vec3(0.0f);
  FinalOutput[pixelCoordinate] = accumulate(pixelCoordinate, finalOutput, cb.accumulationArgs, true, AccumulatedFinalOutput);

  // Note: we only debug output for active pixels
  postCompositeDebugView(pixelCoordinate, geometryFlags, pixelIsActive);
}
