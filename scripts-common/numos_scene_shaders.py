# NUMOS-derived shader portions: Copyright 2026 Kim2091 (Sparkles)
# SPDX-License-Identifier: Apache-2.0
# Remix Plus modifications add scene visibility and finite source-path transport.

"""Build host cloud shaders with scene visibility without changing the NUMOS submodule.

The generated overlay retains NUMOS's notices. Exact anchors make a NUMOS source
change fail the build for review instead of silently dropping the shadow hooks.
"""
import ast
import pathlib
import struct
import subprocess
import importlib.util
import sys


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'NUMOS scene hook needs review: {old[:100]!r}')
    return source.replace(old, new, 1)


def fnv1a(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return value


# Keep this binding in sync with kCloudSceneTlasSlot in rtx_numos_gpu.cpp.
CLOUD_SCENE_TLAS_BINDING = 32

SCENE_VISIBILITY = r'''
// Remix Plus modification: scene shadows on direct cloud light and diffraction.
#include "numos/util/instance_definitions.h"
layout(binding = CLOUD_SCENE_TLAS_BINDING)
RaytracingAccelerationStructure cloudSceneTlas;

static float g_cloudSceneForwardNumeratorLog = -1e30f;
static float g_cloudSceneForwardDenominatorLog = -1e30f;
static float g_cloudSceneStepFraction = 0.5f;
static float g_cloudSceneTailTau = 0.0f;
static vec3 g_cloudSceneLastDirect = vec3(0.0f);
static vec3 g_cloudSceneLastAmbient = vec3(0.0f);

float cloudSceneSunVisibility(vec3 sampleKm, vec3 sunDirYUp, AtmosphereArgs args) {
  RayDesc ray;
  ray.Origin = args.cameraPosition + numosKmYUpToWorld(sampleKm - args.cameraWorldPosYUpKm, args);
  ray.Direction = normalize(atmosphereYUpToWorld(sunDirYUp, args.isZUp != 0u, args.flipUpAxis != 0u));
  ray.TMin = max(args.worldUnitsPerKm * 1e-7f, 1e-5f);
  ray.TMax = max(args.worldUnitsPerKm * 1000.0f, ray.TMin);
  static const uint kFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
    | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
  RayQuery<kFlags> query;
  query.TraceRayInline(cloudSceneTlas, kFlags, OBJECT_MASK_OPAQUE, ray);
  query.Proceed();
  return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0.0f : 1.0f;
}

// Independent log sums keep the ratio valid even when absolute transmission
// is below float32 range but a high forward fraction still carries visible light.
float cloudSceneLogAdd(float a, float b) {
  const float hi = max(a, b);
  return hi + log(1.0f + exp(min(a, b) - hi));
}

void cloudSceneAccumulateForward(float deltaTau, float tauView, float tauSun,
                                 float visibility, AtmosphereArgs args) {
  if (args.cloudForwardPeakWeight <= 0.0f || deltaTau <= 0.0f) {
    return;
  }
  const float logWeight = log(deltaTau) + args.cloudForwardPeakWeight * tauView;
  g_cloudSceneForwardDenominatorLog = cloudSceneLogAdd(g_cloudSceneForwardDenominatorLog, logWeight);
  if (visibility > 0.0f) {
    const float logSource = logWeight - max(tauView + tauSun, 0.0f) + log(visibility);
    g_cloudSceneForwardNumeratorLog = cloudSceneLogAdd(g_cloudSceneForwardNumeratorLog, logSource);
  }
}

float cloudSceneAureoleScale(float visibleTau) {
  if (g_cloudSceneForwardDenominatorLog <= -1e29f || g_cloudSceneForwardNumeratorLog <= -1e29f) {
    return 0.0f;
  }
  // The complete homogeneous column has tauView + tauSun = visibleTau, giving 1.
  // A finite camera segment retains the attenuation between its end and the sun.
  return exp(min(visibleTau + g_cloudSceneForwardNumeratorLog - g_cloudSceneForwardDenominatorLog, 0.0f));
}
'''.replace('CLOUD_SCENE_TLAS_BINDING', str(CLOUD_SCENE_TLAS_BINDING))


SUN_OPTICAL_DEPTH = r'''
// Fresh incident depth for a forward sample skipped by the ordinary lighting LOD.
// This mirrors the direct light's sun path, without its sky/horizon light paths.
float cloudSceneSunOpticalDepth(vec3 samplePos, float typeLocal, float coverageLocal,
                                float tSampleKm, CloudShadeContext ctx, CloudSlab slab,
                                AtmosphereArgs args) {
  float dSun;
  float softUnused;
#ifdef CLOUD_SHADOW_MAP_AVAILABLE
  if (args.cloudShadowLive != 0u && slab.primary) {
    const CloudSunRay ray = cloudSunRay(samplePos, ctx, slab.altitudeKm, slab.thicknessKm, args);
#if CLOUD_SUN_BEER_MAP
    if (tSampleKm >= kCloudBeerMapNearKm) {
      dSun = cloudBeerMapRead(AtmosphereCloudBeerMap, cloudShadowLookup(samplePos, 0u, args), ray.w).x;
    } else
#endif
    {
      dSun = sampleCloudOpticalDepthLive(samplePos, ctx.sunDirYUp, 0, kCloudSunDetailKm,
                                         kCloudSunDetailTaps, kCloudSunDetailKm, 0, 0.0f,
                                         typeLocal, coverageLocal, ctx, slab, args, softUnused);
      dSun += cloudShadowMapOpticalDepth(samplePos, ray, kCloudSunDetailKm, args).x;
    }
  } else
#endif
  {
    const bool deck = !slab.primary;
    dSun = sampleCloudOpticalDepthLive(samplePos, ctx.sunDirYUp, deck ? 2 : 8, kCloudLightMarchMaxKm,
                                       deck ? 2 : kCloudSunDetailTaps, kCloudSunDetailKm,
                                       deck ? 2 : kCloudSunFarTaps, kCloudSunFarKm,
                                       typeLocal, coverageLocal, ctx, slab, args, softUnused) * slab.densityScale;
  }
  if (!slab.primary) {
    dSun += cloudPrimarySunOpticalDepth(samplePos, ctx, args).x;
  } else if (args.cloudLayer2Enable != 0u) {
    dSun += cloudSlabOpticalDepthFrom(samplePos, ctx.sunDirYUp, 4, 2,
                                      ctx, cloudSecondSlab(args), args).x;
  }
  return max(dSun * args.cloudDensity, 0.0f);
}
'''



def safe_spirv_opt_flags():
    # Read the established host recipe without executing its command-line parser.
    recipe = pathlib.Path(__file__).with_name('compile_shaders.py')
    module = ast.parse(recipe.read_text(encoding='utf-8'))
    matches = [node for node in module.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == 'spirvOptPasses'
                       for target in node.targets)]
    if len(matches) != 1:
        raise ValueError('Host SPIR-V optimization recipe changed; review the cloud shader build')
    passes = ast.literal_eval(matches[0].value)
    if 'combine-access-chains' in passes:
        raise ValueError('Cloud shader recipe must retain the host NonUniform access-chain workaround')
    return [f'--{item}' for item in passes] + [
        '--strip-debug', '--strip-nonsemantic', '--preserve-bindings', '--preserve-spec-constants',
        '--target-env=vulkan1.2', '--scalar-block-layout']


def specialization_constants(path):
    data = path.read_bytes()
    words = struct.unpack('<%dI' % (len(data) // 4), data)
    decorated, definitions, types = {}, {}, {}
    index = 5
    while index < len(words):
        count, opcode = words[index] >> 16, words[index] & 0xffff
        operands = words[index + 1:index + count]
        if opcode == 71 and operands[1] == 1:  # OpDecorate, SpecId
            decorated[operands[0]] = operands[2]
        elif opcode in (20, 21, 22):  # scalar bool, int, float
            types[operands[0]] = (opcode, *operands[1:])
        elif opcode in (48, 49, 50, 51, 52):
            definitions[operands[1]] = (opcode, operands[0], operands[2:])
        index += count
    result = []
    for ident, spec_id in sorted(decorated.items(), key=lambda item: item[1]):
        opcode, type_id, operands = definitions[ident]
        if opcode not in (48, 49, 50) or type_id not in types:
            raise ValueError('Cloud composite/expression specialization constant requires review')
        result.append((spec_id, types[type_id], opcode, operands))
    return result


def optimize_scene_shader(target, reflection, spirvopt, spirvval):
    before_local, before_push, before_bindings = reflection.reflect(target)
    before_specs = specialization_constants(target)
    optimized = target.with_suffix('.optimized.spv')
    subprocess.run([str(spirvopt), *safe_spirv_opt_flags(), str(target), '-o', str(optimized)], check=True)
    subprocess.run([str(spirvval), '--target-env', 'vulkan1.2', '--scalar-block-layout', str(optimized)], check=True)
    after_local, after_push, after_bindings = reflection.reflect(optimized)
    # OpName is debug information; every numerical descriptor property remains ABI.
    before_abi = (before_local, before_push, [item[:-1] for item in before_bindings])
    after_abi = (after_local, after_push, [item[:-1] for item in after_bindings])
    if before_abi != after_abi or before_specs != specialization_constants(optimized):
        raise ValueError(f'Cloud shader optimization changed ABI or specialization constants: {target}')
    optimized.replace(target)


CLOUD_HORIZON_LAYOUT_VERSION = 3

CLOUD_DIRECT_AIR_TRANSMITTANCE = r'''
// Remix Plus modification: when Distance Haze is active and hazeWorldScale < worldScale,
// map the cloud's camera-to-sample distance into the same haze-km frame used by scene
// geometry (numosWorldToAirKm) so clouds behind distant buildings never receive less
// aerial perspective than the buildings in front of them.
float cloudHazeDistanceScale(AtmosphereArgs args) {
  if (args.apFroxelSizeX != 0u && args.apWorldUnitsPerKm > 0.0f &&
      args.apWorldUnitsPerKm < args.worldUnitsPerKm) {
    return args.worldUnitsPerKm / args.apWorldUnitsPerKm;
  }
  return 1.0f;
}

// Remix Plus modification: direct 8-point Gauss-Legendre atmospheric transmittance along [0, tKm]
// in the physical sky frame (getPlanetCenter, independent of cloudVerticalOffsetWorldUnits) and
// clamped to the top of the atmosphere, used whenever the fp16 Transmittance LUT ratio approaches
// subnormals/underflow (e.g. thick storm/haze scattering, grazing horizon rays, or haze-scaled
// descending paths), preventing hard channel stair-steps and sudden cloud texture wipeout.
vec3 cloudDirectAirTransmittance(float tKm, CloudShadeContext ctx, AtmosphereArgs args) {
  if (!(tKm > 0.0f)) {
    return vec3(1.0f);
  }
  const vec3 planetCenter = getPlanetCenter(args);
  float tSeg = tKm;
  float tAtm0, tAtm1;
  if (intersectSphere(vec3(0.0f), ctx.viewDirYUp, planetCenter, args.atmosphereRadius, tAtm0, tAtm1)) {
    tSeg = min(tSeg, max(tAtm1, 0.0f));
  }
  if (!(tSeg > 0.0f)) {
    return vec3(1.0f);
  }
  static const float kGl8X[8] = {
    0.0198550718f, 0.1016667613f, 0.2372337950f, 0.4082826788f,
    0.5917173212f, 0.7627662050f, 0.8983332387f, 0.9801449282f
  };
  static const float kGl8W[8] = {
    0.0506142681f, 0.1111905172f, 0.1568533229f, 0.1813418917f,
    0.1813418917f, 0.1568533229f, 0.1111905172f, 0.0506142681f
  };
  vec3 tau = vec3(0.0f);
  [unroll]
  for (int i = 0; i < 8; ++i) {
    const vec3 p = ctx.viewDirYUp * (tSeg * kGl8X[i]) - planetCenter;
    const float h = clamp(length(p) - args.planetRadius, 0.0f, args.atmosphereThickness);
    tau += sampleAtmosphereMedium(h, args).extinction * (tSeg * kGl8W[i]);
  }
  return exp(-max(tau, vec3(0.0f)));
}
'''


def apply_cloud_horizon_fixes(source):
    # 1) Keep cloud aerial perspective & air-shadow weighting in the physical sky frame
    #    (getPlanetCenter / cameraAltitudeKm, matching SkyViewLut and apFar) and align with
    #    hazeWorldScale when hazeWorldScale < worldScale, while avoiding fp16 LUT underflow
    #    and heavy-haze 6-sample shadow aliasing across cloud depth gaps.
    source = replace_once(
        source,
        'vec3 cloudAirLightKeep(float tKm, CloudShadeContext ctx, AtmosphereArgs args) {',
        CLOUD_DIRECT_AIR_TRANSMITTANCE + '\nvec3 cloudAirLightKeep(float tKm, CloudShadeContext ctx, AtmosphereArgs args) {'
    )
    source = replace_once(
        source,
        '  const vec3 planetCenterEye = getCloudPlanetCenter(args);\n'
        '  const float jitter = g_cloudLightJitterSeed >= 0.0f ? g_cloudLightJitterSeed : 0.5f;\n'
        '  const float dt = tKm / float(kCloudAirShadowSamples);\n'
        '  vec3 viewT = vec3(1.0f);\n'
        '  vec3 lightAll = vec3(0.0f);\n'
        '  vec3 lightKept = vec3(0.0f);\n'
        '  // Under a closed deck the air\'s multiply scattered light also comes through the deck.\n'
        '  const float multiKeep = cloudDeckLightKeep(args).x;\n'
        '  for (int i = 0; i < kCloudAirShadowSamples; ++i) {\n'
        '    const vec3 posEye = ctx.viewDirYUp * (dt * (float(i) + jitter));\n'
        '    const vec3 rel = posEye - planetCenterEye;\n'
        '    const float r = length(rel);\n'
        '    const float alt = clamp(r - args.planetRadius, 0.0f, args.atmosphereThickness);\n'
        '    const float muSun = dot(rel / r, ctx.sunDirYUp);\n'
        '    const AtmosphereMedium medium = sampleAtmosphereMedium(alt, args);\n'
        '    const vec3 single = evalSunShadowing(posEye, ctx.sunDirYUp, AtmosphereTransmittanceLut,\n'
        '                                         AtmosphereSkyViewSampler, args)\n'
        '                      * (medium.rayleighScattering * phaseR + medium.mieScattering * phaseM);\n'
        '    const vec3 multi = getAnalyticalMultiscattering(alt, muSun, args);\n'
        '    const vec3 stepT = exp(-medium.extinction * dt);',
        '  const vec3 planetCenterEye = getPlanetCenter(args);\n'
        '  const float jitter = g_cloudLightJitterSeed >= 0.0f ? g_cloudLightJitterSeed : 0.5f;\n'
        '  const float airScale = cloudHazeDistanceScale(args);\n'
        '  float tAirSpan = tKm * airScale;\n'
        '  float tAtm0, tAtm1;\n'
        '  if (intersectSphere(vec3(0.0f), ctx.viewDirYUp, planetCenterEye, args.atmosphereRadius, tAtm0, tAtm1)) {\n'
        '    tAirSpan = min(tAirSpan, max(tAtm1, 0.0f));\n'
        '  }\n'
        '  // Cap integration span to the optically active depth (tau <= 6) so heavy aerosol/haze\n'
        '  // does not collapse all 6 samples into one point and jump across cloud depth gaps.\n'
        '  const vec3 extEye = sampleAtmosphereMedium(max(args.cameraAltitudeKm, 0.0f), args).extinction;\n'
        '  const float maxExtEye = max(max(extEye.x, extEye.y), extEye.z);\n'
        '  if (maxExtEye > 1e-4f) {\n'
        '    tAirSpan = min(tAirSpan, 6.0f / maxExtEye);\n'
        '  }\n'
        '  const float invN = 1.0f / float(kCloudAirShadowSamples);\n'
        '  vec3 viewT = vec3(1.0f);\n'
        '  vec3 lightAll = vec3(0.0f);\n'
        '  vec3 lightKept = vec3(0.0f);\n'
        '  // Under a closed deck the air\'s multiply scattered light also comes through the deck.\n'
        '  const float multiKeep = cloudDeckLightKeep(args).x;\n'
        '  for (int i = 0; i < kCloudAirShadowSamples; ++i) {\n'
        '    const float u0 = float(i) * invN;\n'
        '    const float u1 = float(i + 1) * invN;\n'
        '    const float s0 = u0 * u0;\n'
        '    const float s1 = u1 * u1;\n'
        '    const float dtAir = tAirSpan * (s1 - s0);\n'
        '    const float tAirSample = tAirSpan * (s0 + (s1 - s0) * jitter);\n'
        '    const vec3 posAirEye = ctx.viewDirYUp * tAirSample;\n'
        '    const vec3 posEye = posAirEye / airScale;\n'
        '    const vec3 rel = posAirEye - planetCenterEye;\n'
        '    const float r = length(rel);\n'
        '    const float alt = clamp(r - args.planetRadius, 0.0f, args.atmosphereThickness);\n'
        '    const float muSun = dot(rel / r, ctx.sunDirYUp);\n'
        '    const AtmosphereMedium medium = sampleAtmosphereMedium(alt, args);\n'
        '    const vec3 single = evalSunShadowing(posAirEye, ctx.sunDirYUp, AtmosphereTransmittanceLut,\n'
        '                                         AtmosphereSkyViewSampler, args)\n'
        '                      * (medium.rayleighScattering * phaseR + medium.mieScattering * phaseM);\n'
        '    const vec3 multi = getAnalyticalMultiscattering(alt, muSun, args);\n'
        '    const vec3 stepT = exp(-medium.extinction * dtAir);'
    )
    source = replace_once(
        source,
        '  const vec3 rel = ctx.viewDirYUp * tKm - getCloudPlanetCenter(args);',
        '  const float tAirKm = tKm * cloudHazeDistanceScale(args);\n'
        '  const vec3 rel = ctx.viewDirYUp * tAirKm - getPlanetCenter(args);'
    )
    source = replace_once(
        source,
        '    const float rEye = args.planetRadius + args.cameraWorldPosYUpKm.y;',
        '    const float rEye = args.planetRadius + max(args.cameraAltitudeKm, 0.0f);'
    )
    source = replace_once(
        source,
        '  if (ctx.viewDirYUp.y < 0.0f && mu <= 0.0f) {\n'
        '    airT = sampleTransmittanceLut(AtmosphereTransmittanceLut, AtmosphereSkyViewSampler, alt, -mu, args)\n'
        '         / max(ctx.airTransmittanceEye, vec3(1e-6f));\n'
        '  } else {\n'
        '    airT = ctx.airTransmittanceAll\n'
        '         / max(sampleTransmittanceLut(AtmosphereTransmittanceLut, AtmosphereSkyViewSampler, alt, mu, args),\n'
        '               vec3(1e-6f));\n'
        '  }\n'
        '  airT = saturate(airT);',
        '  if (r < args.planetRadius) {\n'
        '    airT = cloudDirectAirTransmittance(tAirKm, ctx, args);\n'
        '  } else if (!ctx.airHitsGround && alt >= args.atmosphereThickness &&\n'
        '             (ctx.viewDirYUp.y >= 0.0f || mu > 0.0f)) {\n'
        '    airT = ctx.airTransmittanceAll;\n'
        '  } else {\n'
        '    vec3 tNum;\n'
        '    vec3 tDen;\n'
        '    if (ctx.viewDirYUp.y < 0.0f && mu <= 0.0f) {\n'
        '      tNum = sampleTransmittanceLut(AtmosphereTransmittanceLut, AtmosphereSkyViewSampler, alt, -mu, args);\n'
        '      tDen = ctx.airTransmittanceEye;\n'
        '    } else {\n'
        '      tNum = ctx.airTransmittanceAll;\n'
        '      tDen = sampleTransmittanceLut(AtmosphereTransmittanceLut, AtmosphereSkyViewSampler, alt, mu, args);\n'
        '    }\n'
        '    const vec3 lutAirT = saturate(tNum / max(tDen, vec3(1e-6f)));\n'
        '    const vec3 minT = min(tNum, tDen);\n'
        '    if (any(minT < vec3(2e-3f))) {\n'
        '      const vec3 directAirT = cloudDirectAirTransmittance(tAirKm, ctx, args);\n'
        '      const vec3 lutWeight = smoothstep(vec3(2e-4f), vec3(2e-3f), minT);\n'
        '      airT = lerp(directAirT, lutAirT, lutWeight);\n'
        '    } else {\n'
        '      airT = lutAirT;\n'
        '    }\n'
        '  }'
    )
    # 2) Keep meanCloudDepthKm weighted by view-ray cloud optical contribution (independent of airT)
    #    so distant horizon clouds under heavy scattering do not collapse meanCloudDepthKm to 0 and
    #    skip composite height fog or corrupt cloud depth occlusion / temporal reprojection.
    source = replace_once(
        source,
        '  float sampleWeight       = viewTransmittance * dot(airT, vec3(1.0f / 3.0f)) * (1.0f - stepTransmittance);',
        '  const float depthWeight  = viewTransmittance * (1.0f - stepTransmittance);\n'
        '  float sampleWeight       = depthWeight * dot(airT, vec3(1.0f / 3.0f));'
    )
    source = replace_once(
        source,
        '  sumWeightedDistKm += tSampleKm * sampleWeight;\n'
        '  sumWeight         += sampleWeight;\n'
        '  if (!slab.primary) {\n'
        '    g_cloudLayer2Weight += sampleWeight;\n'
        '  }',
        '  sumWeightedDistKm += tSampleKm * depthWeight;\n'
        '  sumWeight         += depthWeight;\n'
        '  if (!slab.primary) {\n'
        '    g_cloudLayer2Weight += depthWeight;\n'
        '  }'
    )
    return source


def apply_cloud_cirrus_fixes(source):
    # Align cirrus aerial perspective with hazeWorldScale when hazeWorldScale < worldScale.
    source = replace_once(
        source,
        '  const vec3 toHit = hit + toEye;\n'
        '  const float hitLength = length(toHit);\n'
        '  const float hitMu = dot(viewDirYUp, toHit) / hitLength;\n'
        '  const vec3 eyeUpward = sampleTransmittanceLut(transmittanceLut, lutSampler, max(eyeLength - args.planetRadius, 0.0f), eyeMu, args);\n'
        '  const vec3 hitUpward = sampleTransmittanceLut(transmittanceLut, lutSampler, max(hitLength - args.planetRadius, 0.0f), hitMu, args);',
        '  const float cirrusAirScale = (args.apFroxelSizeX != 0u && args.apWorldUnitsPerKm > 0.0f &&\n'
        '                                args.apWorldUnitsPerKm < args.worldUnitsPerKm)\n'
        '    ? (args.worldUnitsPerKm / args.apWorldUnitsPerKm) : 1.0f;\n'
        '  const vec3 toHit = hit * cirrusAirScale + toEye;\n'
        '  const float hitLength = length(toHit);\n'
        '  const float hitMu = dot(viewDirYUp, toHit) / hitLength;\n'
        '  const vec3 eyeUpward = sampleTransmittanceLut(transmittanceLut, lutSampler, max(eyeLength - args.planetRadius, 0.0f), eyeMu, args);\n'
        '  const float hitAlt = max(hitLength - args.planetRadius, 0.0f);\n'
        '  const vec3 hitUpward = hitAlt >= args.atmosphereThickness\n'
        '    ? vec3(1.0f)\n'
        '    : sampleTransmittanceLut(transmittanceLut, lutSampler, hitAlt, hitMu, args);'
    )
    return source


def build_cloud_horizon_shaders(numos, slangc, out, reflection, flags, spirvopt=None, spirvval=None):
    overlay = out / 'cloud_horizon_source'
    lib = overlay / 'numos' / 'lib'
    lib.mkdir(parents=True, exist_ok=True)
    raw = (numos / 'shaders/numos/lib/cloud_march_common.slangh').read_text(encoding='utf-8')
    (lib / 'cloud_march_common.slangh').write_text(apply_cloud_horizon_fixes(raw), encoding='utf-8')
    raw_cirrus = (numos / 'shaders/numos/lib/cloud_cirrus.slangh').read_text(encoding='utf-8')
    (lib / 'cloud_cirrus.slangh').write_text(apply_cloud_cirrus_fixes(raw_cirrus), encoding='utf-8')

    cloud_render_entry = overlay / 'cloud_render.comp.slang'
    cloud_render_entry.write_bytes((numos / 'shaders/numos/passes/cloud_render.comp.slang').read_bytes())
    cloud_dome_entry = overlay / 'cloud_secondary_lut.comp.slang'
    cloud_dome_entry.write_bytes((numos / 'shaders/numos/passes/cloud_secondary_lut.comp.slang').read_bytes())
    cloud_cirrus_entry = overlay / 'cloud_cirrus_composite.comp.slang'
    cloud_cirrus_entry.write_bytes((numos / 'shaders/numos/passes/cloud_cirrus_composite.comp.slang').read_bytes())

    variants = [
        ('cloud_render', cloud_render_entry, []),
        ('cloud_render_fast', cloud_render_entry, ['-DCLOUD_SUN_BEER_MAP=1']),
        ('cloud_render_march', cloud_render_entry, ['-DCLOUD_SCREEN_MARCH_ONLY=1']),
        ('cloud_render_march_fast', cloud_render_entry, ['-DCLOUD_SCREEN_MARCH_ONLY=1', '-DCLOUD_SUN_BEER_MAP=1']),
        ('cloud_render_march_full', cloud_render_entry, ['-DCLOUD_SCREEN_MARCH_ONLY=1', '-DCLOUD_FRESH_FULL_PRECISION=1']),
        ('cloud_render_march_full_fast', cloud_render_entry, ['-DCLOUD_SCREEN_MARCH_ONLY=1', '-DCLOUD_FRESH_FULL_PRECISION=1', '-DCLOUD_SUN_BEER_MAP=1']),
        ('cloud_render_fallback', cloud_render_entry, ['-DCLOUD_SCREEN_FALLBACK=1']),
        ('cloud_render_fallback_fast', cloud_render_entry, ['-DCLOUD_SCREEN_FALLBACK=1', '-DCLOUD_SUN_BEER_MAP=1']),
        ('cloud_secondary_lut', cloud_dome_entry, []),
        ('cloud_cirrus_composite', cloud_cirrus_entry, []),
    ]
    abi = lambda value: (value[0], value[1], [binding[:-1] for binding in value[2]])
    for name, entry, defines in variants:
        original = out / (name + '.comp.spv')
        target = out / (name + '.comp.cloud.spv')
        metadata = target.with_suffix('.meta')
        if metadata.exists():
            metadata.unlink()
        subprocess.run([str(slangc), str(entry), '-I', str(overlay), '-I', str(numos / 'shaders'),
                        *flags, *defines, '-o', str(target)], check=True)
        payload = target.read_bytes()
        if len(payload) % 4 or struct.unpack_from('<I', payload)[0] != 0x07230203:
            raise ValueError(f'Invalid cloud horizon SPIR-V: {target}')
        if abi(reflection.reflect(original)) != abi(reflection.reflect(target)) or \
           specialization_constants(original) != specialization_constants(target):
            raise ValueError(f'NUMOS cloud horizon shader ABI changed: {target}')
        if spirvopt:
            optimize_scene_shader(target, reflection, spirvopt, spirvval)
            payload = target.read_bytes()
        metadata.write_text(
            f'{fnv1a(original.read_bytes()):016x} {fnv1a(payload):016x} {CLOUD_HORIZON_LAYOUT_VERSION}\n',
            encoding='ascii')
        print(f'Built cloud horizon fix: {target.name}', flush=True)


def build_scene_shaders(numos, slangc, out, spirvopt=None, spirvval=None):
    if bool(spirvopt) != bool(spirvval):
        raise ValueError('Cloud shader optimization requires both spirv-opt and spirv-val')
    numos, slangc, out = map(pathlib.Path, (numos, slangc, out))
    overlay = out / 'scene_source'
    lib = overlay / 'numos' / 'lib'
    lib.mkdir(parents=True, exist_ok=True)
    source = (numos / 'shaders/numos/lib/cloud_march_common.slangh').read_text(encoding='utf-8')
    source = apply_cloud_horizon_fixes(source)
    source = replace_once(source, '// SPDX-License-Identifier: Apache-2.0\n',
        '// SPDX-License-Identifier: Apache-2.0\n' + SCENE_VISIBILITY + '\n')
    source = replace_once(source, '// density only, no light, with the march\'s own density field (cloudMarchDensity, the same span and',
        '// density and incident light, with the march\'s own density field (cloudMarchDensity, the same span and')
    source = replace_once(source, '// Optical depth (args.cloudDensity applied) of one crossing from tFromKm on, density only:',
        '// Optical depth and incident forward transport over one crossing from tFromKm on:')
    source = replace_once(source, 'bool integrateCloudSample(float tSampleKm,',
        SUN_OPTICAL_DEPTH + '\nbool integrateCloudSample(float tSampleKm,')
    source = replace_once(source, '  vec3 surfaceLight;\n  if (refineLighting',
        '  const float sceneVisibility = cloudSceneSunVisibility(samplePos, ctx.sunDirYUp, args);\n'
        '  float forwardSunTau = 0.0f;\n'
        '  vec3 surfaceLight;\n  if (refineLighting')
    source = replace_once(source,
        '    surfaceLight = lighting.direct + lighting.ambient;\n    g_cloudLastLight = surfaceLight;',
        '    g_cloudSceneLastDirect = lighting.direct;\n'
        '    g_cloudSceneLastAmbient = lighting.ambient;\n'
        '    forwardSunTau = max(dSun * args.cloudDensity, 0.0f);\n'
        '    surfaceLight = lighting.direct * sceneVisibility + lighting.ambient;\n'
        '    g_cloudLastLight = surfaceLight;')
    source = replace_once(source, '    surfaceLight = g_cloudLastLight;',
        '    surfaceLight = g_cloudSceneLastDirect * sceneVisibility + g_cloudSceneLastAmbient;\n'
        '    if (args.cloudForwardPeakWeight > 0.0f && sceneVisibility > 0.0f) {\n'
        '      forwardSunTau = cloudSceneSunOpticalDepth(samplePos, typeLocal, coverageLocal,\n'
        '                                                 tSampleKm, ctx, slab, args);\n'
        '    }')
    source = replace_once(source, '  // Composite: cloudColor multiplies all surface-scatter terms.',
        '  const float forwardDeltaTau = effectiveDensity * segLenKm;\n'
        '  const float forwardViewTau = -log(max(viewTransmittance, 1e-30f))\n'
        '    + g_cloudSceneStepFraction * forwardDeltaTau;\n'
        '  cloudSceneAccumulateForward(forwardDeltaTau, forwardViewTau, forwardSunTau, sceneVisibility, args);\n\n'
        '  // Composite: cloudColor multiplies all surface-scatter terms.')
    # NUMOS shares one sample integration for the lattice, adaptive, and tail steps.
    # Preserve the sample's position within each segment for forward transport.
    source = replace_once(source, '      segKm = stepLen;\n',
        '      segKm = stepLen;\n'
        '      g_cloudSceneStepFraction = pixelJitter;\n')
    source = replace_once(source, '        segKm = stepKm;\n',
        '        segKm = stepKm;\n'
        '        g_cloudSceneStepFraction = hash;\n')
    source = replace_once(source, '      segKm = tailStepKm;\n',
        '      segKm = tailStepKm;\n'
        '      g_cloudSceneStepFraction = 0.5f;\n')
    source = replace_once(source, '  g_cloudLayer2Weight = 0.0f;\n  g_cloudExitTKm = -1.0f;',
        '  g_cloudLayer2Weight = 0.0f;\n  g_cloudExitTKm = -1.0f;\n'
        '  g_cloudSceneForwardNumeratorLog = -1e30f;\n'
        '  g_cloudSceneForwardDenominatorLog = -1e30f;')
    source = replace_once(source, 'static const uint kCloudAureoleRestTaps = 8u;',
        'static const uint kCloudAureoleRestTaps = 16u;')
    source = replace_once(source, '    const float lenKm = min(segKm, tExit - t);',
        '    const float lenKm = k + 1u == kCloudAureoleRestTaps ? tExit - t : min(segKm, tExit - t);')
    source = replace_once(source,
        '    tau += cloudMarchDensity(tSample, lenKm, rayFrac, viewDirYUp, slab,\n'
        '                             typeNoiseEntry, typeNoiseExit, coverageNoiseEntry, coverageNoiseExit,\n'
        '                             ctx, args, samplePos, hf, typeLocal, coverageLocal, sdfUnused)\n'
        '         * args.cloudDensity * lenKm;',
        '    const float deltaTau = cloudMarchDensity(tSample, lenKm, rayFrac, viewDirYUp, slab,\n'
        '                                              typeNoiseEntry, typeNoiseExit, coverageNoiseEntry, coverageNoiseExit,\n'
        '                                              ctx, args, samplePos, hf, typeLocal, coverageLocal, sdfUnused)\n'
        '                         * args.cloudDensity * lenKm;\n'
        '    if (deltaTau > 0.0f) {\n'
        '      const float visibility = cloudSceneSunVisibility(samplePos, ctx.sunDirYUp, args);\n'
        '      const float sunTau = visibility > 0.0f\n'
        '        ? cloudSceneSunOpticalDepth(samplePos, typeLocal, coverageLocal, tSample, ctx, slab, args) : 0.0f;\n'
        '      cloudSceneAccumulateForward(deltaTau, g_cloudSceneTailTau + tau + jitter * deltaTau, sunTau, visibility, args);\n'
        '    }\n'
        '    tau += deltaTau;')
    source = replace_once(source,
        '  if (g_cloudExitTKm >= 0.0f && dot(aureole, lumWeights) > 0.02f * dot(cloudRadiance, lumWeights)) {',
        '  // Forward transport needs the remainder even after the ordinary march became opaque.\n'
        '  if (g_cloudExitTKm >= 0.0f) {')
    source = replace_once(source,
        '    for (uint c = g_cloudExitCrossing; c < crossingCount && tau < 24.0f; ++c) {',
        '    for (uint c = g_cloudExitCrossing; c < crossingCount; ++c) {')
    source = replace_once(source,
        '      tau += cloudCrossingRestOpticalDepth(viewDirYUp, slabs[layer], int(crossing[c] & 1u), tMinClamp, tMaxClamp,',
        '      g_cloudSceneTailTau = tau;\n'
        '      tau += cloudCrossingRestOpticalDepth(viewDirYUp, slabs[layer], int(crossing[c] & 1u), tMinClamp, tMaxClamp,')
    source = replace_once(source, '  return min(aureole, vec3(6.0e4f));',
        '  return min(aureole, vec3(6.0e4f)) * cloudSceneAureoleScale(tau);')
    (lib / 'cloud_march_common.slangh').write_text(source, encoding='utf-8')
    entry = overlay / 'cloud_render.comp.slang'
    entry.write_bytes((numos / 'shaders/numos/passes/cloud_render.comp.slang').read_bytes())
    flags = ['-entry', 'main', '-target', 'spirv', '-zero-initialize', '-emit-spirv-directly',
             '-D__SLANG__', '-matrix-layout-column-major', '-Wno-30081', '-fvk-use-scalar-layout']
    spec = importlib.util.spec_from_file_location('numos_pass_reflection', numos / 'tools/gen_pass_table.py')
    reflection = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reflection)
    for name, defines in [('cloud_render', []), ('cloud_render_fast', ['-DCLOUD_SUN_BEER_MAP=1'])]:
        original = out / (name + '.comp.spv')
        target = out / (name + '.comp.scene.spv')
        subprocess.run([str(slangc), str(entry), '-I', str(overlay), '-I', str(numos / 'shaders'),
                        *flags, *defines, '-o', str(target)], check=True)
        payload = target.read_bytes()
        if len(payload) % 4 or struct.unpack_from('<I', payload)[0] != 0x07230203:
            raise ValueError(f'Invalid scene SPIR-V: {target}')
        local, push, bindings = reflection.reflect(original)
        scene_local, scene_push, scene_bindings = reflection.reflect(target)
        if any(binding[:2] == (CLOUD_SCENE_TLAS_BINDING, 0) for binding in bindings):
            raise ValueError(f'NUMOS already uses the cloud scene TLAS binding: {original}')
        expected = bindings + [(CLOUD_SCENE_TLAS_BINDING, 0, 'AccelerationStructure', 'None', 0, 'cloudSceneTlas')]
        if (local, push, sorted(expected)) != (scene_local, scene_push, scene_bindings):
            raise ValueError(f'NUMOS scene shader ABI changed: {target}')
        if spirvopt:
            optimize_scene_shader(target, reflection, spirvopt, spirvval)
            payload = target.read_bytes()
        # Original ABI hash, then final payload hash; checked by the runtime before use.
        target.with_suffix('.meta').write_text(
            f'{fnv1a(original.read_bytes()):016x} {fnv1a(payload):016x}\n', encoding='ascii')
        print(f'Built scene visibility: {target.name}')
    build_cloud_horizon_shaders(numos, slangc, out, reflection, flags, spirvopt, spirvval)


if __name__ == '__main__':
    build_scene_shaders(*sys.argv[1:])
