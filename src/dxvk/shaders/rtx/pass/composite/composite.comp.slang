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
#include "rtx/algorithm/vc_skybox_sunset.slangh"
#define apLocalLightAirlight compositeLocalLightAirlight
#endif
#include "numos/host/numos_host.slangh"
#if COMPOSITE_SKY_PROVIDER
#undef apLocalLightAirlight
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

// Aerial perspective takes cloudOverPixel to account for the air already included in the clouds.
// Numos works in its pre-exposed scale (cb.skyRadianceScale).

// The inputs of the primary layer's haze composite, kept for the far-field check views (applyHazeCheckViews).
struct HazeCheckInputs
{
  bool valid;
  bool primaryMiss;
  float viewDistance;
  vec3 volumeAttenuation;
  vec3 radianceThroughput;
  vec4 cloudOverPixel;
  vec3 skyInput;
};

static HazeCheckInputs gHazeCheck = {};

#if COMPOSITE_SKY_PROVIDER
// The haze debug views (DEBUG_VIEW_HAZE_*), written to the debug view so exposure and the tonemapper do not
// touch them. Every view has a mid-grey patch (0.18) in its top left corner, as a check that the display
// shows the written values unchanged. In NUMOS's pre-exposed scale, as the composite works.
void storeHazeDebugView(uint2 pixelCoordinate, vec3 inScatter, vec3 transmittance, vec3 v3NearInScatter)
{
  const uint view = cb.debugViewIdx;
  if (view < DEBUG_VIEW_HAZE_IN_SCATTER || view > DEBUG_VIEW_HAZE_ONLY)
  {
    return;
  }
  const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, pixelCoordinate);
  if (screenUV.x < 0.04f && screenUV.y < 0.07f)
  {
    storeInDebugView(pixelCoordinate, vec3(0.18f));
    return;
  }
  const vec3 lumaWeights = vec3(0.2126f, 0.7152f, 0.0722f);
  vec3 color = vec3(0.0f);
  if (view == DEBUG_VIEW_HAZE_IN_SCATTER)
  {
    vec3 legend;
    color = apDebugLegend(kApDebugViewInScatter, screenUV, legend)
      ? legend : apDebugFalseColor(dot(inScatter, lumaWeights) * skyArgs.apDebugNitsPerUnit);
  }
  else if (view == DEBUG_VIEW_HAZE_TRANSMITTANCE)
  {
    vec3 legend;
    color = apDebugLegend(kApDebugViewTransmittance, screenUV, legend) ? legend : saturate(transmittance);
  }
  else if (view == DEBUG_VIEW_HAZE_REFERENCE_ERROR)
  {
    // (real time - reference) / reference of the near field's luminance: grey within 5 %, then red where the
    // real time is brighter and blue where it is darker, full at 25 %. Black without reference samples.
    const vec4 reference = SkyHazeReference.Load(int3(pixelCoordinate, 0));
    if (skyArgs.apHazeMode == kHazeModeReference && reference.a > 0.0f)
    {
      const float referenceLuminance = dot(reference.rgb / reference.a, lumaWeights);
      const float error = (dot(v3NearInScatter, lumaWeights) - referenceLuminance) / max(referenceLuminance, 1e-6f);
      const float strength = saturate((abs(error) - 0.05f) / 0.2f);
      color = abs(error) <= 0.05f ? vec3(0.5f)
            : lerp(vec3(0.5f), error > 0.0f ? vec3(1.0f, 0.0f, 0.0f) : vec3(0.0f, 0.2f, 1.0f), 0.3f + 0.7f * strength);
    }
  }
  else
  {
    // The in-scatter alone, per channel, log encoded from 1e-4 (0) to 1e4 (1) cd/m^2: an exact record of the
    // haze for frame-to-frame comparisons.
    const vec3 nits = max(inScatter * skyArgs.apDebugNitsPerUnit, vec3(1e-4f));
    color = saturate((log10(nits) + 4.0f) / 8.0f);
  }
  storeInDebugView(pixelCoordinate, color);
}
#endif

// The air between the camera and a surface at viewDistance (world units), or the sky on a primary
// miss. radianceThroughput weights the in-scatter.
// It is skipped while the camera is under water (cb.skyCameraInMedium), where the path tracer's medium
// owns every ray (NUMOS docs/aerial-perspective-v2.md, 4.4).
//
// Under rtx.atmosphere.hazeMode v3 and reference, NUMOS's haze composite (numosApplyHaze) takes its place.
// Evaluates aerial perspective once for a pixel ray/distance and applies it to radianceOutput and,
// when applyLayer is set, to radianceLayer. Sharing one evaluation avoids duplicating both the GPU
// work and inlined SPIR-V across paired output/layer passes.
vec3 applyAerialPerspectivePair(
  uint2 pixelCoordinate,
  bool primaryMiss,
  float viewDistance,
  vec3 volumeAttenuation,
  vec3 radianceThroughput,
  vec4 cloudOverPixel,
  bool isPrimaryLayer,
  inout vec3 radianceOutput,
  bool applyLayer,
  inout vec3 radianceLayer,
  float beamSurfaceDistance,
  bool evalHazeCheckOnly,
  out NumosAirComposite outHazeCheckComposite)
{
  outHazeCheckComposite = {};
#if COMPOSITE_SKY_PROVIDER
  if (!evalHazeCheckOnly &&
      (cb.skyProviderActive == 0 || cb.skyCameraInMedium != 0 ||
       cb.skyHostSkyOverride != 0 || skyArgs.apFroxelSizeX == 0u))
  {
    return vec3(1.0f);
  }
  const float scale = cb.skyRadianceScale;
  if (evalHazeCheckOnly || skyArgs.apHazeMode != kHazeModeLegacy)
  {
    vec3 skyInput = vec3(0.0f);
    vec3 glow = vec3(0.0f);
    if (!evalHazeCheckOnly)
    {
      radianceOutput *= scale;
      if (applyLayer)
      {
        radianceLayer *= scale;
      }
      skyInput = radianceOutput;
      const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
      const CameraDirections ray = cameraScreenUVToDirection(cb.camera, screenUV, false);
      const float forwardPerDistance = max(abs(ray.viewDirection.z), 1e-6f);
      const float rangeDistance = skyArgs.apFroxelRange / forwardPerDistance;
      const vec3 dirWorld = normalize(ray.worldDirection);
      const vec3 dirYUp = normalize(worldToAtmosphereYUp(dirWorld, skyArgs.isZUp != 0u, skyArgs.flipUpAxis != 0u));
      glow = hazeGlow(SkyApLights, SkyApLightClusters, SkyHazeShapingAtlas, SkyHazeShapingSampler,
                      SkyApNearScatter, SkyApSampler, skyArgs, screenUV, dirWorld, dirYUp,
                      forwardPerDistance, primaryMiss ? rangeDistance : min(viewDistance, rangeDistance));
    }
    vec3 v3NearInScatter;
    const NumosAirComposite c = numosEvaluateHaze(cb.camera, skyArgs, SkyApNearScatter, SkyHazeReference,
                                                  isPrimaryLayer && !evalHazeCheckOnly, SkyApFarScatter,
                                                  SkyApFarTransmittance, SkyApSampler, pixelCoordinate,
                                                  primaryMiss, viewDistance, glow,
                                                  evalHazeCheckOnly ? 0.0f : saturate(cloudOverPixel.a),
                                                  v3NearInScatter);
    if (evalHazeCheckOnly)
    {
      outHazeCheckComposite = c;
      return vec3(1.0f);
    }
    vec3 inScatter;
    vec3 transmittance;
    numosApplyAir(c, volumeAttenuation, radianceThroughput, cloudOverPixel, radianceOutput, inScatter,
                  transmittance);
    if (isPrimaryLayer)
    {
      storeHazeDebugView(pixelCoordinate, inScatter, transmittance, v3NearInScatter);
      gHazeCheck.valid = true;
      gHazeCheck.primaryMiss = primaryMiss;
      gHazeCheck.viewDistance = viewDistance;
      gHazeCheck.volumeAttenuation = volumeAttenuation;
      gHazeCheck.radianceThroughput = radianceThroughput;
      gHazeCheck.cloudOverPixel = cloudOverPixel;
      gHazeCheck.skyInput = skyInput;
    }
    if (applyLayer)
    {
      NumosAirComposite layerC = c;
      layerC.nearS = v3NearInScatter;
      vec3 layerInScatter;
      vec3 layerTransmittance;
      numosApplyAir(layerC, volumeAttenuation, radianceThroughput, cloudOverPixel, radianceLayer,
                    layerInScatter, layerTransmittance);
      radianceLayer /= scale;
    }
    radianceOutput /= scale;
    return transmittance;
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
  radianceOutput *= scale;
  if (applyLayer)
  {
    radianceLayer *= scale;
  }
  // The rasterized sky is the distant background. Only the Numos sky already contains the
  // atmospheric column that the miss path replaces.
  const bool rasterizedSkyMiss = primaryMiss && cb.skyProviderActive == kNumosCloudsOverRasterizedSky;
  const bool replaceSkyAirColumn = primaryMiss && !rasterizedSkyMiss;
  const float airDistance = rasterizedSkyMiss ? kApNoSurface : viewDistance;
  vec3 airInScatter;
  vec3 airTransmittance;
  const NumosAirComposite airComposite = numosEvaluateAir(cb.camera, skyArgs,
    SkyApNearScatter, SkyApTileDepth, SkyApFarScatter, SkyApFarTransmittance, SkyApFroxelAux,
    SkyApLights, SkyApLightClusters, SkyApSampler, pixelCoordinate, replaceSkyAirColumn, airDistance);
  numosApplyAir(airComposite, hazeVolumeAttenuation, radianceThroughput, cloudOverPixel,
    radianceOutput, airInScatter, airTransmittance);
  if (applyLayer)
  {
    vec3 layerInScatter;
    vec3 layerTransmittance;
    numosApplyAir(airComposite, hazeVolumeAttenuation, radianceThroughput, cloudOverPixel,
      radianceLayer, layerInScatter, layerTransmittance);
  }

  const float twilight = cb.sunHazeWeatherAndPhase.x + cb.sunHazeWeatherAndPhase.y;
  if (rasterizedSkyMiss && twilight > 0.0f && skyArgs.apDebugView == kApDebugViewOff) {
    const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
    const CameraDirections ray = cameraScreenUVToDirection(cb.camera, screenUV, false);
    const float grade = cb.sunHazeWeatherAndPhase.w > 0.5f ? 0.94f : 0.70f;
    const float strength = grade * rasterizedTwilightWeight(ray.worldDirection, cb.sunHazeDirectionAndDisk, cb.sunHazeWeatherAndPhase);
    const float aureole = rasterizedDuskAureoleWeight(ray.worldDirection, cb.sunHazeDirectionAndDisk, cb.sunHazeWeatherAndPhase);
    if (strength > 0.0f || aureole > 0.0f) {
      const float rangeWorld = skyArgs.apFroxelRange / max(abs(ray.viewDirection.z), 1e-6f);
      // Subtract the local lamp and beam glow that the near-field integration already added.
      const bool localAirCached = skyArgs.apLocalLightCount > 0u && rangeWorld > skyArgs.apStartDistance &&
        hasPreviousAirlight && previousAirlightEnd == asuint(rangeWorld);
      const vec3 localAir = localAirCached
        ? previousAirlight * hazeVolumeAttenuation * radianceThroughput : vec3(0.0f);
      const vec3 haze = max(airInScatter - localAir, vec3(0.0f));
      const vec3 delta = warmSunScatterDelta(haze, strength, aureole, cb.sunHazeWeatherAndPhase);
      radianceOutput += delta;
      if (applyLayer) {
        radianceLayer += delta;
      }
    }
  }
  if (skyArgs.apDebugView != kApDebugViewOff && skyArgs.apDebugView != kApDebugViewNoSunOrSky) {
    const vec3 debugColor = apDebugViewColor(cb.camera, skyArgs, SkyApFroxelAux, SkyApSampler, pixelCoordinate,
      replaceSkyAirColumn, airDistance, airInScatter, airTransmittance) * skyArgs.apDebugRadianceScale;
    radianceOutput = debugColor;
    if (applyLayer) {
      radianceLayer = debugColor;
    }
  }
  if (cb.volumeArgs.enable && skyArgs.apStartDistance > 0.0f &&
      skyArgs.padCirrus2 > 0.0f &&
      (skyArgs.apDebugView == kApDebugViewOff || skyArgs.apDebugView == kApDebugViewNoSunOrSky))
  {
    const vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
    const CameraDirections ray = cameraScreenUVToDirection(cb.camera, screenUV, false);
    const float forwardPerDistance = max(abs(ray.viewDirection.z), 1e-6f);
    const float endWorld = min(skyArgs.apStartDistance, skyArgs.apFroxelRange / forwardPerDistance);
    const float surface = beamSurfaceDistance > 0.0f ? min(beamSurfaceDistance, viewDistance) : viewDistance;
    const float beamEnd = primaryMiss ? endWorld : min(endWorld, surface);
    const vec3 beamAirlight = compositeBeforeHandoffBeams(SkyApLights, SkyApLightClusters, SkyApFroxelAux, SkyApSampler,
      skyArgs, cb.volumeArgs, screenUV, ray.worldDirection, forwardPerDistance, beamEnd) * radianceThroughput;
    radianceOutput += beamAirlight;
    if (applyLayer) {
      radianceLayer += beamAirlight;
    }
  }
  radianceOutput /= scale;
  if (applyLayer) {
    radianceLayer /= scale;
  }
  return airComposite.fogT;
#else
  return vec3(1.0f);
#endif
}

// Writes the haze check debug views (DEBUG_VIEW_HAZE_GATE to DEBUG_VIEW_HAZE_FULL_IDENTITY) using the
// NumosAirComposite results gathered through the shared numosEvaluateHaze site in compositeResult.
void finishHazeCheckViews(
  uint2 pixelCoordinate,
  NumosAirComposite skyComposite,
  NumosAirComposite surfaceComposite,
  float profileWorstSigned,
  float profileLumMid)
{
#if COMPOSITE_SKY_PROVIDER
  const HazeCheckInputs h = gHazeCheck;
  if (!h.valid || cb.debugViewIdx < DEBUG_VIEW_HAZE_GATE || cb.debugViewIdx > DEBUG_VIEW_HAZE_FULL_IDENTITY)
  {
    return;
  }
  const vec3 lumaWeights = vec3(0.2126f, 0.7152f, 0.0722f);
  if (cb.debugViewIdx == DEBUG_VIEW_HAZE_GATE)
  {
    if (!h.primaryMiss)
    {
      storeInDebugView(pixelCoordinate, vec3(0.0f));
      return;
    }
    // Sky pixels only: grey where the identity holds to 1e-3, red rising to full at 1e-1. Surfaces black.
    const vec3 weight = h.volumeAttenuation * h.radianceThroughput;
    const float cloudOpacity = saturate(h.cloudOverPixel.a);
    const vec3 cloudBeyond = max(h.cloudOverPixel.rgb - cloudOpacity * skyComposite.farSRange * h.radianceThroughput, vec3(0.0f))
                           * skyComposite.invFarTRange;
    float error = 0.0f;
    [loop]
    for (uint i = 0u; i < 2u; ++i)
    {
      const vec3 input = i == 0u ? h.skyInput : h.cloudOverPixel.rgb;
      vec3 skyOut = input;
      vec3 inScatter;
      vec3 transmittance;
      numosApplyAir(skyComposite, h.volumeAttenuation, h.radianceThroughput, h.cloudOverPixel, skyOut, inScatter, transmittance);
      const vec3 skyBeyond = max(input - h.cloudOverPixel.rgb - (1.0f - cloudOpacity) * skyComposite.farSRange * h.radianceThroughput,
                                 vec3(0.0f)) * skyComposite.invFarTRange;
      vec3 surfaceOut = skyComposite.fogS * (1.0f - cloudOpacity) * weight + skyComposite.fogT * skyBeyond + cloudBeyond;
      numosApplyAir(surfaceComposite, h.volumeAttenuation, h.radianceThroughput, vec4(0.0f), surfaceOut, inScatter, transmittance);
      const float reference = max(max(skyOut.r, max(skyOut.g, skyOut.b)), 1e-6f);
      const vec3 d = abs(surfaceOut - skyOut);
      error = max(error, max(d.r, max(d.g, d.b)) / reference);
    }
    storeInDebugView(pixelCoordinate, error <= 1e-3f ? vec3(0.5f)
      : vec3(0.5f + 0.5f * saturate(log10(error / 1e-3f) / 2.0f), 0.0f, 0.0f));
    return;
  }

  // Far-field checks: grey 0.5 + 5 x the signed relative difference; mid-grey (0.18) patch top left.
  const vec2 checkUV = cameraPixelCoordinateToScreenUV(cb.camera, pixelCoordinate);
  float difference = 0.0f;
  bool show = true;
  if (cb.debugViewIdx == DEBUG_VIEW_HAZE_ENVELOPE)
  {
    difference = numosHazeEnvelopeError(cb.camera, skyArgs, SkyApNearScatter, SkyApFarScatter, SkyApFarTransmittance,
      SkyApSampler, pixelCoordinate, h.primaryMiss, h.viewDistance);
  }
  else if (cb.debugViewIdx == DEBUG_VIEW_HAZE_PROFILE)
  {
    difference = profileWorstSigned / max(profileLumMid, 1e-6f);
  }
  else
  {
    show = h.primaryMiss;
    if (show)
    {
      vec3 inScatter;
      vec3 transmittance;
      vec3 skyOut = h.skyInput;
      numosApplyAir(skyComposite, h.volumeAttenuation, h.radianceThroughput, h.cloudOverPixel, skyOut, inScatter, transmittance);
      vec3 surfaceOut = h.cloudOverPixel.rgb;
      numosApplyAir(surfaceComposite, h.volumeAttenuation, h.radianceThroughput, h.cloudOverPixel, surfaceOut, inScatter, transmittance);
      const float reference = dot(skyOut, lumaWeights);
      difference = (dot(surfaceOut, lumaWeights) - reference) / max(reference, 1e-6f);
    }
  }
  const vec3 color = checkUV.x < 0.04f && checkUV.y < 0.07f ? vec3(0.18f)
                   : show ? vec3(saturate(0.5f + 5.0f * difference)) : vec3(0.0f);
  storeInDebugView(pixelCoordinate, color);
#endif
}

// The v3 haze along a PSR reflection's reflected segment, in Remix's radiance units: the segment's
// transmittance, and its in-scatter weighted by the reflected path's throughput.
struct PsrReflectedHaze
{
  vec3 inScatter;
  vec3 transmittance;
};

PsrReflectedHaze psrReflectedHazeNone()
{
  PsrReflectedHaze r;
  r.inScatter = vec3(0.0f);
  r.transmittance = vec3(1.0f);
  return r;
}

PsrReflectedHaze psrReflectedHaze(vec3 surfacePosition, vec3 reflectedDirection, float segmentLength, vec3 weight)
{
  PsrReflectedHaze r = psrReflectedHazeNone();
#if COMPOSITE_SKY_PROVIDER
  r.inScatter = numosHazeSegment(skyArgs, surfacePosition, reflectedDirection, max(segmentLength, 0.0f), 2u,
                                 /*includeAir=*/ true, r.transmittance)
              * weight / cb.skyRadianceScale;
#endif
  return r;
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
  if (!cb.skyCameraInMedium && any(cb.nightSkyBackground > vec3(0.0f)))
  {
    const float nightFade = smoothstep(0.0871557f, 0.207912f, -skyArgs.sunDirection.y);
    if (nightFade > 0.0f)
    {
      const vec3 viewDirYUp = normalize(worldToAtmosphereYUp(directionWorld, skyArgs.isZUp != 0u, skyArgs.flipUpAxis != 0u));
      vec3 viewTransmittance;
      if (skyAboveHorizon(viewDirYUp, skyArgs, viewTransmittance))
      {
        float aboveMoon;
        const vec3 disks = evalSkyDisksYUp(viewDirYUp, skyArgs, viewTransmittance, aboveMoon);
        radianceOutput += (disks / cb.skyRadianceScale + cb.nightSkyBackground * (nightFade * aboveMoon) * viewTransmittance) * radianceThroughput;
      }
      return;
    }
  }
  radianceOutput += numosSkyDisks(directionWorld, skyArgs, skyArgs.isZUp != 0u) * radianceThroughput / cb.skyRadianceScale;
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
    const float meanKm = depthKm.y > 0.0f ? depthKm.y : entryKm;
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
    radianceOutput += rasterizedDuskBackdropDelta(backdrop, primaryRayDirections.worldDirection, cb.sunHazeDirectionAndDisk, cb.sunHazeWeatherAndPhase);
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
  const bool diagnoseDisks = cb.debugViewIdx == DEBUG_VIEW_SKY_DISK_COMPOSITE_CHANGE;
  const bool diagnoseCloud = cb.debugViewIdx == DEBUG_VIEW_CLOUD_COMPOSITE_CHANGE;
  const vec3 foregroundBeforeAir = diagnoseAir ? foregroundRadiance : vec3(0.0f);
  vec3 foregroundLayer = vec3(0.0f);
  vec3 foregroundAirChange = vec3(0.0f);
  vec4 cloudOverPixel = vec4(0.0f);
  vec3 radianceLayer = vec3(0.0f);
  vec3 alphaBlendLayer = vec3(0.0f);
  vec3 beforeAir = vec3(0.0f);
  vec3 skyDiskFogTransmittance = vec3(1.0f);
  cloudCoverage = 0.0f;
#if COMPOSITE_SKY_PROVIDER
  bool separateNativeScatter = false;
#endif

  if (kSkyProvider) {
    vec3 psrSurfaceVolumeAttenuation = vec3(1.0f);
    bool primaryHit = false;
    float secondaryHitDistance = -1.0f;
    bool secondaryHit = false;
    bool primaryReflected = false;
    bool secondaryReflected = false;
    vec3 primaryPart = vec3(0.0f);
    vec3 secondaryPart = vec3(0.0f);
    vec3 restPart = vec3(0.0f);
    vec3 primaryWeight = vec3(0.0f);
    vec3 secondaryWeight = vec3(0.0f);
    vec3 primaryLayer = vec3(0.0f);
    vec3 secondaryLayer = vec3(0.0f);

    bool needForeground = separateForeground;
    bool didCloudsAndPsrPrep = false;
    uint aerialMask = 0u;
    bool didHazeCheckSetup = false;
    uint hazeCheckPass = 0u;
    uint hazeCheckCount = 0u;
    float hazeRangeDistance = 0.0f;
    NumosAirComposite hazeCheckSky = {};
    NumosAirComposite hazeCheckSurface = {};
    vec3 hazeProfileSurface = vec3(0.0f);
    float hazeLumPrev2 = 0.0f;
    float hazeLumPrev1 = 0.0f;
    float hazeLumMid = 0.0f;
    float hazeWorstAbs = 0.0f;
    float hazeWorstSigned = 0.0f;

    // Unified single-site dispatcher for all aerial perspective / haze evaluations:
    //   slot 4: pre-cloud separateForeground
    //   (clouds + PSR prep run once between slot 4 and slots 0..3)
    //   slots 0..3: post-cloud PSR primary, PSR secondary, primary/rest, alphaBlend
    //   slot 5: optional haze check debug view passes (934..937)
    // Keeping exactly one lexical applyAerialPerspectivePair / numosEvaluateHaze call site prevents
    // spirv-opt --inline-entry-points-exhaustive from duplicating the full haze shader graph.
    [loop]
    while (true) {
      uint slot = 0u;
      bool jobPrimaryMiss = false;
      float jobDistance = 0.0f;
      vec3 jobVolumeAttenuation = vec3(1.0f);
      vec3 jobThroughput = vec3(0.0f);
      vec4 jobCloudOverPixel = vec4(0.0f);
      bool jobIsPrimaryLayer = false;
      float jobBeamSurfaceDistance = -1.0f;
      vec3 jobRadiance = vec3(0.0f);
      vec3 jobLayer = vec3(0.0f);

      if (needForeground) {
        needForeground = false;
        slot = 4u;
        jobDistance = numosKmToWorld(foreground.w, skyArgs);
        jobVolumeAttenuation = calcVolumetricAttenuation(cb.volumeArgs, none, false,
          jobDistance, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection);
        jobThroughput = saturate(vec3(1.0f) - primaryAttenuation);
        jobRadiance = foregroundRadiance;
        jobLayer = foregroundLayer;
      } else {
        if (!didCloudsAndPsrPrep) {
          didCloudsAndPsrPrep = true;
          foregroundAirChange = diagnoseAir ? (foregroundRadiance - foregroundBeforeAir) * backgroundAlpha : vec3(0.0f);

          // The sun and moon disks, behind the clouds.
          const vec3 beforeDisks = diagnoseDisks ? radianceOutput : vec3(0.0f);
          applySkyDisks(primaryMiss, performedPSR, primaryRayDirections.worldDirection, primaryAttenuation,
                        radianceOutput);
          if (diagnoseDisks) {
            storeInDebugView(pixelCoordinate, (radianceOutput - beforeDisks) * backgroundAlpha);
          }

          if (cloudsOverRasterizedSky) {
            // The dome sky is added separately from the ray miss and needs the same cloud transmittance.
            applySkyContribution(pixelCoordinate, primaryRayDirections, primaryMiss, radianceScale, volumeAttenuation, radianceOutput);
          }

          // Clouds (NUMOS), before the aerial perspective: radianceOutput is the denoised surface radiance,
          // or on a sky pixel the cloudless sky the geometry resolver wrote (plus volumetrics). PSR pixels
          // receive path-traced clouds, plus screen clouds whose depth is in front of the PSR surface.
          const vec3 beforeCloud = diagnoseCloud ? (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput : vec3(0.0f);
          float cloudRadianceGain = 1.0f;
#if COMPOSITE_SKY_PROVIDER
          if (cloudsOverRasterizedSky)
          {
            cloudRadianceGain = rasterizedCloudRadianceGain(pixelCoordinate);
          }
#endif
          const uint cloudPassCount = trackSkyLayer ? 2u : 1u;
          [loop]
          for (uint cloudPass = 0u; cloudPass < cloudPassCount; ++cloudPass) {
            vec3 passRadiance = cloudPass == 0u ? radianceOutput : radianceLayer;
            vec3 passAlphaBlend = cloudPass == 0u ? alphaBlendOutput : alphaBlendLayer;
            vec3 passForeground = cloudPass == 0u ? foregroundRadiance : foregroundLayer;
            vec4 passCloudOverPixel;
            applyCloudComposite(
              pixelCoordinate, primaryMiss, viewDistance, backgroundAlpha, primaryAttenuation,
              passRadiance, passAlphaBlend, alphaBlendSurfaceValid, alphaBlendHitDistance,
              passForeground, separateForeground ? foreground.w : 0.0f,
              psrSurfaceDistance,
              performedPSR, cloudRadianceGain, passCloudOverPixel);
            if (cloudPass == 0u) {
              radianceOutput = passRadiance;
              alphaBlendOutput = passAlphaBlend;
              foregroundRadiance = passForeground;
              cloudOverPixel = passCloudOverPixel;
            } else {
              radianceLayer = passRadiance;
              alphaBlendLayer = passAlphaBlend;
              foregroundLayer = passForeground;
            }
          }
          vec3 cloudTwilightDelta = vec3(0.0f);
#if COMPOSITE_SKY_PROVIDER
          if (cloudsOverRasterizedSky && primaryMiss && !performedPSR && cloudOverPixel.a > 0.0f &&
              !cb.skyCameraInMedium && !cb.skyHostSkyOverride && skyArgs.apDebugView == kApDebugViewOff &&
              cb.sunHazeWeatherAndPhase.x + cb.sunHazeWeatherAndPhase.y > 0.0f) {
            // The visible cloud radiance contains the solar aureole and the air in front of the cloud.
            const vec3 delta = rasterizedTwilightCloudDelta(cloudOverPixel.rgb,
              primaryRayDirections.worldDirection, cb.sunHazeDirectionAndDisk, cb.sunHazeWeatherAndPhase);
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
          beforeAir = diagnoseAir ? (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput : vec3(0.0f);
#if COMPOSITE_SKY_PROVIDER
          // Native scatter sits in front of the NUMOS handoff. Keep the share that
          // survived cloud transmittance outside the aerial perspective composite.
          separateNativeScatter = cb.volumeArgs.enable && cb.skyProviderActive != 0 &&
            cb.skyCameraInMedium == 0 && cb.skyHostSkyOverride == 0 && skyArgs.apFroxelSizeX != 0u &&
            (skyArgs.apDebugView == kApDebugViewOff || skyArgs.apDebugView == kApDebugViewNoSunOrSky);
          if (separateNativeScatter)
          {
            nativeVolumeScatter = nativeVolumeScatter * (1.0f - cloudCoverage) + volumeCloudRestore;
            radianceOutput -= nativeVolumeScatter;
            alphaBlendOutput -= nativeAlphaVolumeScatter;
          }
#endif
          if (trackSkyLayer) {
            radianceLayer += cloudTwilightDelta;
          }

          // A PSR pixel (water, glass, mirrors) sums up to two replaced paths and shared radiance,
          // and each needs its own aerial perspective.
          aerialMask = (1u << 2u);
          if (psrAerialSurface) {
            psrSurfaceVolumeAttenuation = calcVolumetricAttenuation(cb.volumeArgs, none, false,
              psrSurfaceDistance, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection);

            primaryHit = primaryLinearViewZ != cb.primaryDirectMissLinearViewZ;
            secondaryHitDistance = geometryFlags.secondarySurfaceMask ? SecondaryHitDistance[pixelCoordinate] : -1.0f;
            secondaryHit = secondaryHitDistance > 0.0f;

            primaryPart = primaryHit ? remodulatedTotalPrimaryRadiance * volumeAttenuation : vec3(0.0f);
            secondaryPart = secondaryHit ? remodulatedTotalSecondaryRadiance * volumeAttenuation : vec3(0.0f);
            restPart = radianceOutput - primaryPart - secondaryPart;

            primaryWeight = primaryHit ? saturate(primaryAttenuation) : vec3(0.0f);
            secondaryWeight = secondaryHit ? saturate(secondaryAttenuation) : vec3(0.0f);

            // With both reflection and transmission the transmission is the primary path and the reflection the secondary.
            const bool v3Reflection = skyArgs.apHazeMode != kHazeModeLegacy && cb.skyCameraInMedium == 0 &&
                                      geometryFlags.performPSRR && dot(foreground.rgb, foreground.rgb) > 0.25f;
            primaryReflected = v3Reflection && primaryHit && !geometryFlags.performPSTR;
            secondaryReflected = v3Reflection && secondaryHit && geometryFlags.performPSTR;
            PsrReflectedHaze primarySegment = psrReflectedHazeNone();
            PsrReflectedHaze secondarySegment = psrReflectedHazeNone();
            if (primaryReflected || secondaryReflected) {
              const vec3 reflectedDirection = normalize(foreground.rgb);
              const vec3 surfacePosition = cameraGetWorldPosition(cb.camera) + primaryRayDirections.worldDirection * psrSurfaceDistance;
              const float reflectedLength = (primaryReflected ? viewDistance : secondaryHitDistance) - psrSurfaceDistance;
              const vec3 reflectedWeight = primaryReflected ? primaryWeight : secondaryWeight;
              const PsrReflectedHaze reflectedSegment = psrReflectedHaze(surfacePosition, reflectedDirection, reflectedLength, reflectedWeight);
              if (primaryReflected) {
                primarySegment = reflectedSegment;
              } else {
                secondarySegment = reflectedSegment;
              }
            }

            // The pre-existing layer rides in restPart; the replacement paths start with their reflected haze (or empty).
            primaryLayer = primarySegment.inScatter;
            secondaryLayer = secondarySegment.inScatter;
            if (primaryReflected) {
              primaryPart = primaryPart * primarySegment.transmittance + primarySegment.inScatter;
            }
            if (secondaryReflected) {
              secondaryPart = secondaryPart * secondarySegment.transmittance + secondarySegment.inScatter;
            }
            if (primaryReflected || primaryHit) {
              aerialMask |= (1u << 0u);
            }
            if (secondaryReflected || secondaryHit) {
              aerialMask |= (1u << 1u);
            }
          }
          if (alphaBlendSurfaceValid) {
            aerialMask |= (1u << 3u);
          }
        }

        if (aerialMask != 0u) {
          slot = firstbitlow(aerialMask);
          aerialMask &= aerialMask - 1u;

          if (slot == 0u) {
            jobDistance = primaryReflected ? psrSurfaceDistance : viewDistance;
            jobVolumeAttenuation = primaryReflected ? psrSurfaceVolumeAttenuation : volumeAttenuation;
            jobThroughput = primaryWeight;
            jobBeamSurfaceDistance = primaryReflected ? -1.0f : psrSurfaceDistance;
            jobRadiance = primaryPart;
            jobLayer = primaryLayer;
          } else if (slot == 1u) {
            jobDistance = secondaryReflected ? psrSurfaceDistance : secondaryHitDistance;
            jobVolumeAttenuation = secondaryReflected ? psrSurfaceVolumeAttenuation : volumeAttenuation;
            jobThroughput = secondaryWeight;
            jobBeamSurfaceDistance = secondaryReflected ? -1.0f : psrSurfaceDistance;
            jobRadiance = secondaryPart;
            jobLayer = secondaryLayer;
          } else if (slot == 2u) {
            // The haze debug views describe the pixel's own primary surface (or PSR surface) / sky.
            jobIsPrimaryLayer = true;
            if (psrAerialSurface) {
              jobDistance = psrSurfaceDistance;
              jobVolumeAttenuation = psrSurfaceVolumeAttenuation;
              jobThroughput = saturate(vec3(1.0f) - primaryWeight - secondaryWeight);
              jobRadiance = restPart;
            } else {
              // On a miss NUMOS replaces the sky's first range with the shadowed near field; the sky layer
              // carries only the cloud over the sky so the miss branch keeps the clouds and air alone.
              jobPrimaryMiss = primaryMiss;
              jobDistance = viewDistance;
              jobVolumeAttenuation = volumeAttenuation;
              jobThroughput = primaryAttenuation;
              jobCloudOverPixel = cloudOverPixel;
              jobRadiance = radianceOutput;
            }
            jobLayer = radianceLayer;
          } else {
            jobDistance = alphaBlendHitDistance;
            jobVolumeAttenuation = alphaVolumeAttenuation;
            jobThroughput = vec3(1.0f - backgroundAlpha);
            jobRadiance = alphaBlendOutput;
            jobLayer = alphaBlendLayer;
          }
        } else {
          if (!didHazeCheckSetup) {
            didHazeCheckSetup = true;
            if (psrAerialSurface) {
              if (trackSkyLayer) {
                radianceLayer += primaryLayer + secondaryLayer;
              }
              radianceOutput = primaryPart + secondaryPart + restPart;
            }
            if (gHazeCheck.valid && cb.debugViewIdx >= DEBUG_VIEW_HAZE_GATE && cb.debugViewIdx <= DEBUG_VIEW_HAZE_FULL_IDENTITY) {
              if (cb.debugViewIdx == DEBUG_VIEW_HAZE_PROFILE) {
                hazeCheckCount = 8u;
              } else if ((cb.debugViewIdx == DEBUG_VIEW_HAZE_GATE || cb.debugViewIdx == DEBUG_VIEW_HAZE_FULL_IDENTITY) &&
                         gHazeCheck.primaryMiss) {
                hazeCheckCount = 2u;
              }
              if (hazeCheckCount > 0u) {
                const vec2 checkScreenUV = cameraPixelCoordinateToScreenUV(cb.camera, ivec2(pixelCoordinate));
                const CameraDirections checkRay = cameraScreenUVToDirection(cb.camera, checkScreenUV, false);
                hazeRangeDistance = skyArgs.apFroxelRange / max(abs(checkRay.viewDirection.z), 1e-6f);
              }
            }
          }
          if (hazeCheckPass >= hazeCheckCount) {
            break;
          }
          slot = 5u;
          if (cb.debugViewIdx == DEBUG_VIEW_HAZE_PROFILE) {
            jobDistance = hazeCheckPass == 0u
              ? hazeRangeDistance * (1.0f - 1e-5f)
              : hazeRangeDistance * (1.0f + 0.01f * float(int(hazeCheckPass) - 4));
          } else if (hazeCheckPass == 0u) {
            jobPrimaryMiss = true;
            jobDistance = 0.0f;
          } else if (cb.debugViewIdx == DEBUG_VIEW_HAZE_GATE) {
            jobDistance = numosHazeSkyNearDistance(hazeCheckSky.dirYUp, hazeRangeDistance, skyArgs) * (1.0f - 1e-5f);
          } else {
            jobDistance = 1e12f;
          }
        }
      }

      NumosAirComposite hazeCheckComposite;
      const vec3 jobFogTransmittance = applyAerialPerspectivePair(
        pixelCoordinate, jobPrimaryMiss, jobDistance, jobVolumeAttenuation,
        jobThroughput, jobCloudOverPixel, jobIsPrimaryLayer,
        jobRadiance, trackSkyLayer, jobLayer, jobBeamSurfaceDistance,
        slot == 5u, hazeCheckComposite);

      if (slot == 0u) {
        primaryPart = jobRadiance;
        primaryLayer = jobLayer;
      } else if (slot == 1u) {
        secondaryPart = jobRadiance;
        secondaryLayer = jobLayer;
      } else if (slot == 2u) {
        if (psrAerialSurface) {
          restPart = jobRadiance;
        } else {
          skyDiskFogTransmittance = jobFogTransmittance;
          radianceOutput = jobRadiance;
        }
        radianceLayer = jobLayer;
      } else if (slot == 3u) {
        alphaBlendOutput = jobRadiance;
        alphaBlendLayer = jobLayer;
      } else if (slot == 4u) {
        foregroundRadiance = jobRadiance;
        foregroundLayer = jobLayer;
      } else {
        if (cb.debugViewIdx == DEBUG_VIEW_HAZE_PROFILE) {
          const vec3 lumaWeights = vec3(0.2126f, 0.7152f, 0.0722f);
          if (hazeCheckPass == 0u) {
            hazeProfileSurface = vec3(dot(hazeCheckComposite.nearS, lumaWeights));
          } else {
            vec3 radiance = hazeProfileSurface;
            vec3 inScatter;
            vec3 transmittance;
            numosApplyAir(hazeCheckComposite, vec3(1.0f), vec3(1.0f), vec4(0.0f), radiance, inScatter, transmittance);
            const float lum = dot(radiance, lumaWeights);
            const uint k = hazeCheckPass - 1u;
            if (k == 3u) {
              hazeLumMid = lum;
            }
            if (k >= 2u) {
              const float d2 = lum - 2.0f * hazeLumPrev1 + hazeLumPrev2;
              if (abs(d2) > hazeWorstAbs) {
                hazeWorstAbs = abs(d2);
                hazeWorstSigned = d2;
              }
            }
            hazeLumPrev2 = hazeLumPrev1;
            hazeLumPrev1 = lum;
          }
        } else if (hazeCheckPass == 0u) {
          hazeCheckSky = hazeCheckComposite;
        } else {
          hazeCheckSurface = hazeCheckComposite;
        }
        ++hazeCheckPass;
      }
    }
    finishHazeCheckViews(pixelCoordinate, hazeCheckSky, hazeCheckSurface, hazeWorstSigned, hazeLumMid);
  } else {
    if (diagnoseDisks) {
      storeInDebugView(pixelCoordinate, vec3(0.0f));
    }
    if (diagnoseCloud) {
      storeInDebugView(pixelCoordinate, vec3(0.0f));
    }
    beforeAir = diagnoseAir ? (radianceOutput + foregroundRadiance) * backgroundAlpha + alphaBlendOutput : vec3(0.0f);
  }

#if COMPOSITE_SKY_PROVIDER
  if (gradeRasterizedSky) {
    // Grade the composed sky before restoring foreground emission and native volume scatter.
    radianceOutput += rasterizedDuskColorDelta(radianceOutput, primaryRayDirections.worldDirection, cb.sunHazeDirectionAndDisk, cb.sunHazeWeatherAndPhase);
    if (trackSkyLayer) {
      radianceLayer += rasterizedDuskColorDelta(radianceLayer, primaryRayDirections.worldDirection, cb.sunHazeDirectionAndDisk, cb.sunHazeWeatherAndPhase);
    }
  }
  if (cloudsOverRasterizedSky && primaryMiss && !performedPSR &&
      !cb.domeLightArgs.active && !cb.skyCameraInMedium && !cb.skyHostSkyOverride &&
      skyArgs.apDebugView == kApDebugViewOff) {
    // In Skybox + NUMOS clouds mode, add NUMOS's HDR sun and moon disks after dusk sky grading so
    // the twilight grade never tints or darkens the solar disk and aerial perspective does not
    // double-attenuate the atmospheric column transmittance already included in numosSkyDisks.
    const vec3 beforeRasterDisks = diagnoseDisks ? radianceOutput : vec3(0.0f);
    radianceOutput += numosSkyDisks(primaryRayDirections.worldDirection, skyArgs, skyArgs.isZUp != 0u) *
      (primaryAttenuation * (1.0f - saturate(cloudCoverage)) * skyDiskFogTransmittance / cb.skyRadianceScale);
    if (diagnoseDisks) {
      storeInDebugView(pixelCoordinate, (radianceOutput - beforeRasterDisks) * backgroundAlpha);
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
