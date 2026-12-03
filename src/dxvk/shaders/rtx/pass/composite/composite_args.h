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
#pragma once

#include "rtx/utility/shader_types.h"
#include "rtx/pass/volume_args.h"
#include "rtx/pass/raytrace_args.h"
#include "rtx/algorithm/accumulate.h"

#define DENOISER_MODE_OFF 0
#define DENOISER_MODE_RELAX 1
#define DENOISER_MODE_REBLUR 2

struct CompositeArgs {
  Camera camera;
  DomeLightArgs domeLightArgs;
  RayPortalHitInfo rayPortalHitInfos[maxRayPortalCount * 2];
  VolumeArgs volumeArgs;
  AccumulationArgs accumulationArgs;
  SparseRenderingArgs sparseRenderingArgs;

  // -- Struct objects should go above this line to preserve alignment --

  // Fog
  vec3 fogColor;
  uint fogMode;

  float fogScale;
  float fogEnd;
  float fogDensity;
  float maxFogDistance;

  vec4 debugKnob;

  uint usePostFilter;
  uint demodulateRoughness;
  float roughnessDemodulationOffset;

  // One of DENOISER_MODE constants, affects signal conversion
  uint primaryDirectDenoiser;
  uint primaryIndirectDenoiser;
  uint secondaryCombinedDenoiser;  
  uint enableRtxdi;

  float primaryDirectMissLinearViewZ;
  uint enableReSTIRGI;
  float pixelHighlightReuseStrength;
  uint debugViewIdx;

  uint8_t compositePrimaryDirectDiffuse;
  uint8_t compositePrimaryDirectSpecular;
  uint8_t compositePrimaryIndirectDiffuse;
  uint8_t compositePrimaryIndirectSpecular;
  uint8_t compositeSecondaryCombinedDiffuse;
  uint8_t compositeSecondaryCombinedSpecular;
  // The number of active Ray Portals (Used for Ray Portal sampling). Always <= RAY_PORTAL_MAX_COUNT
  uint8_t numActiveRayPortals;
  // NV-DXVK start: Independent sky fog compatibility control; reuses padding.
  uint8_t fogApplyToSky;
  // NV-DXVK end

  uint enableSeparatedDenoisers;
  uint frameIdx;

  vec3 clearColorFinalColor;
  uint useRayReconstruction;

  uint enableStochasticAlphaBlend;
  uint stochasticAlphaBlendEnableFilter;
  uint stochasticAlphaBlendUseNeighborSearch;
  uint stochasticAlphaBlendSearchTheSameObject;

  uint stochasticAlphaBlendSearchIteration;
  float stochasticAlphaBlendInitialSearchRadius;
  float stochasticAlphaBlendRadiusExpandFactor;
  uint stochasticAlphaBlendShareNeighbors;

  float stochasticAlphaBlendNormalSimilarity;
  float stochasticAlphaBlendDepthDifference;
  float stochasticAlphaBlendPlanarDifference;
  uint stochasticAlphaBlendUseRadianceVolume;

  float stochasticAlphaBlendRadianceVolumeMultiplier;
  uint stochasticAlphaBlendDiscardBlackPixel;
  uint enhanceAlbedo;
  float skyBrightness;

  float alphaBlendSurfacePackMult; // for packing/unpacking hitT into Float16 in AlphaBlendSurface
  float postFilterThreshold;
  uint writeRayReconstructionHitDistance;
  uint timeSinceStartMS;
  uint enableDlssNrVolumetricControlMask;

  // The sky provider replaces the rasterized skybox while rtx.skyMode is 1,
  // and the composite lays its clouds and aerial perspective over the image.
  uint skyProviderActive;
  // World units per km of the foreground split (AtmosphereForeground.w). The shader uses
  // numosKmToWorld(skyArgs) instead, and the host keeps this for layout and diagnostics.
  float skyWorldUnitsPerKm;
  // The sky provider's pre-exposure (FrameOutputs::radianceScale), in which its composite works.
  float skyRadianceScale;
  // A dome light replaces the sky, so there is no aerial perspective.
  uint skyHostSkyOverride;
  // Set when the cloud render ran this frame. An unwritten cloud texture would read as an opaque black cloud.
  uint skyCloudsValid;
  // Writes BiasCurrentColorMask with the share of each pixel's radiance from the sky provider's temporally
  // filtered layer, so the upscaler does not reproject it with surface motion. 0 when no upscaler reads it.
  uint skyWriteBiasMask;
  // Keeps the geometry resolver's unordered-emissive bits in the mask. When off, the mask holds the sky layer only.
  uint skyBiasMaskKeepUnorderedEmissive;
  // The camera starts inside a medium, such as water (RaytraceArgs::startInMediumMaterialIndex).
  // The aerial perspective assumes air, so the composite skips it.
  uint skyCameraInMedium;

  // Replaces the primary depth and screen-space motion vectors with the cloud's where the sky provider's
  // clouds hide the surface (rtx.numos.cloudMotionVectors). See applyCloudMotionVectors in composite.comp.slang.
  uint cloudMotionVectors;
  // The cloud opacity from which the cloud's motion and depth take over (rtx.numos.cloudMotionVectorCoverage).
  float cloudMotionVectorCoverage;
  // The depth a primary miss writes (RaytraceArgs::clearColorDepth). Cloud depth never lies beyond it.
  float cloudMotionVectorMissDepth;
  // Particle volume gain shares the cloud-motion row; the SAB search controls follow in their own row.
  float stochasticAlphaBlendRadianceVolumeFroxelGain;

  uint stochasticAlphaBlendAverageSearchMatches;
  // Reuses two SAB padding words: enabled water medium + valid Z-up surface plane.
  uint cameraWaterSurfaceActive;
  float cameraWaterSurfaceHeight;
  // Converts denoised radiance back to this frame's pre-exposure.
  float denoiserToFrame;

  vec3 nightSkyBackground;
  float nightStarBrightness;
  float nightStarMinFlux;
  float nightMilkyWayBrightness;
  uint legacyMilkyWay;
  float legacyMilkyWayBrightness;

  vec3 legacyMilkyWayOuterColor;
  float legacyMilkyWayDustAmount;

  vec3 legacyMilkyWayCoreColor;
  float moonDiskBrightness;

  // Direction and disk cosine, then Sunny and ExtraSunny weights, disk feather cosine and dawn flag.
  vec4 sunHazeDirectionAndDisk;
  vec4 sunHazeWeatherAndPhase;
};

#ifdef __cplusplus
static_assert(offsetof(CompositeArgs, cameraWaterSurfaceActive) == offsetof(CompositeArgs, stochasticAlphaBlendAverageSearchMatches) + 4);
static_assert(offsetof(CompositeArgs, cameraWaterSurfaceHeight) == offsetof(CompositeArgs, stochasticAlphaBlendAverageSearchMatches) + 8);
static_assert(offsetof(CompositeArgs, denoiserToFrame) == offsetof(CompositeArgs, stochasticAlphaBlendAverageSearchMatches) + 12);
static_assert(offsetof(CompositeArgs, nightSkyBackground) == offsetof(CompositeArgs, stochasticAlphaBlendAverageSearchMatches) + 16);
static_assert(offsetof(CompositeArgs, legacyMilkyWayOuterColor) == offsetof(CompositeArgs, nightSkyBackground) + 32);
static_assert(offsetof(CompositeArgs, legacyMilkyWayCoreColor) == offsetof(CompositeArgs, nightSkyBackground) + 48);
static_assert(offsetof(CompositeArgs, moonDiskBrightness) == offsetof(CompositeArgs, nightSkyBackground) + 60);
static_assert(offsetof(CompositeArgs, sunHazeDirectionAndDisk) == offsetof(CompositeArgs, nightSkyBackground) + 64);
static_assert(offsetof(CompositeArgs, sunHazeWeatherAndPhase) == offsetof(CompositeArgs, sunHazeDirectionAndDisk) + 16);
static_assert(sizeof(CompositeArgs) == offsetof(CompositeArgs, sunHazeWeatherAndPhase) + 16);
#endif
