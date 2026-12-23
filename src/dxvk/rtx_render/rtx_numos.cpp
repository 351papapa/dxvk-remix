#include "rtx_fork_light_bvh.h"
#include "rtx_host_calibration.h"
#include "rtx_pre_exposure.h"
#include "rtx_numos.h"
#include "rtx_numos_game_fog.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string_view>

#include <Windows.h>

#include "numos/renderer.h"
#include "numos/weather.h"

#include "rtx_context.h"
#include "rtx_external_effect_image.h"
#include "rtx_numos_gpu.h"
#include "rtx_numos_haze_lights.h"
#include "rtx_numos_moon_texture.h"
#include "rtx_numos_rasterized_sky.h"
#include "rtx_numos_settings.h"
#include "rtx_numos_weather.h"
#include "rtx_options.h"
#include "rtx_global_volumetrics.h"
#include "rtx_debug_view.h"
#include "rtx_light_manager.h"
#include "rtx_fork_camera_origin.h"
#include "rtx_fork_game_state.h"
#include "rtx/pass/common_binding_indices.h"
#include "rtx/pass/instance_definitions.h"
#include "rtx/pass/composite/composite_binding_indices.h"
#include "rtx/pass/raytrace_args.h"
#include "rtx/pass/numos/haze_shaping_bake_indices.h"
#include "rtx_shader_manager.h"
#include "dxvk_scoped_annotation.h"

#include <rtx_shaders/haze_shaping_bake.h>
#include "../../util/util_env.h"
#include "../../util/util_global_time.h"
#include "../../util/log/log.h"
#include "../../util/util_once.h"

namespace dxvk {

  namespace {
    numos::Vector3 toNumos(const Vector3& v) { return numos::Vector3(v.x, v.y, v.z); }
    Vector3 toRemix(const numos::Vector3& v) { return Vector3(v.x, v.y, v.z); }

    float readGameMoon0DiskScale() {
      std::string value;
      if (!fork_game_state::GameStateStore::get().tryGet("__numos.gameMoon0.diskScale", value))
        return 1.0f;

      float scale = 1.0f;
      const auto end = value.data() + value.size();
      const auto parsed = std::from_chars(value.data(), end, scale);
      return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(scale) && scale > 0.0f
        ? scale : 1.0f;
    }

    bool wantsNumos() {
      const auto mode = RtxOptions::skyMode();
      return mode == SkyMode::Numos ||
        (mode == SkyMode::SkyboxRasterization && NumosRasterizedSky::cloudsInRasterizedSky());
    }

    void applyVcSunDustTint(numos::Settings& settings) {
      std::string value;
      if (!fork_game_state::GameStateStore::get().tryGet("__vc.sunCoronaColor.v1", value) ||
          value.empty() || value.size() > 11)
        return;

      std::string_view wire(value);
      std::array<int, 3> color {};
      for (int& channel : color) {
        if (wire.empty())
          return;
        const char* end = wire.data() + wire.size();
        const auto result = std::from_chars(wire.data(), end, channel);
        if (result.ec != std::errc{} || channel < 0 || channel > 255 ||
            (result.ptr != end && *result.ptr != ' '))
          return;
        wire.remove_prefix(size_t(result.ptr - wire.data()) + (result.ptr != end));
      }
      const auto [red, green, blue] = color;
      const int peak = std::max({red, green, blue});
      if (!wire.empty() || peak == 0)
        return;

      // Dust Tint scales Mie scattering and absorption. Preserve the authored
      // weather preset and keep each channel's coefficient at least half intact.
      constexpr float tintStrength = 0.5f / 255.0f;
      const auto scale = [&](int channel) { return 1.0f - float(peak - channel) * tintStrength; };
      settings.aerosolTint = settings.aerosolTint * numos::Vector3(scale(red), scale(green), scale(blue));
      ONCE(Logger::info(str::format("[NUMOS] Dust Tint is using VC SunCorona RGB ", red, "/", green, "/", blue)));
      if (red == 255 && green == 0 && blue == 0)
        ONCE(Logger::info("[NUMOS] Sunset SunCorona 255/0/0 applied to Dust Tint"));
    }

    // External view indices of NumosGpu.
    constexpr uint32_t kLinearViewZView = 0;
    constexpr uint32_t kBlueNoiseView = 1;
    constexpr uint32_t kShapingAtlasView = 2;

    // Bakes the gobos of the haze's shaped lights into the light shaping atlas (haze_shaping_bake.comp.slang).
    class HazeShapingBakeShader : public ManagedShader {
      SHADER_SOURCE(HazeShapingBakeShader, VK_SHADER_STAGE_COMPUTE_BIT, haze_shaping_bake)

      BINDLESS_ENABLED()

      PUSH_CONSTANTS(HazeShapingBakeArgs)

      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS
        STRUCTURED_BUFFER(HAZE_SHAPING_BAKE_BINDING_JOBS)
        RW_TEXTURE2DARRAY(HAZE_SHAPING_BAKE_BINDING_ATLAS_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(HazeShapingBakeShader);

    constexpr float kMinDistantHalfAngle = 0.0005f;
    constexpr uint64_t kVcSunLightHash = 0xFFFF000000000001ull;
    constexpr uint64_t kVcLighthouseLight = 0x56434c4947485448ull;
    constexpr float kVcLighthouseReachMeters = 450.0f;
    constexpr float kVcLighthouseScatteringPerKm = 1.0f;
    constexpr uint64_t kVcClubSpotlightPrefix = 0x5643434c42000000ull;
    struct ExternalLightRange {
      uint16_t model;
      uint8_t firstEffect, lastEffect;
      float reachMeters;
      float scatteringPerKm;
    };

    // RemixCoreVC assigns these handle ranges to lens-matched fixtures.
    // Malibu's brighter room needs stronger scattering and a gentler distance taper.
    constexpr ExternalLightRange kVcClubSpotlightRanges[] = {
      {4726, 0, 42, 26.0f, 56.0f},
      {4711, 0, 14, 20.0f, 32.0f},
      {4711, 18, 26, 20.0f, 32.0f},
    };

    struct ClubSpotlight {
      const RtLight* light;
      const ExternalLightRange* range;
    };

    static_assert(sizeof(Camera) == sizeof(numos::Camera), "Remix's Camera and NUMOS's copy of it differ");
    static_assert(sizeof(numos::Camera::viewToWorld) == 16 * sizeof(float), "NUMOS mat4 is not 16 floats");

    std::vector<uint8_t> readFile(const std::string& path) {
      std::ifstream f(path, std::ios::binary);
      if (!f) {
        return {};
      }
      return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    std::filesystem::path resolveGameRelativePath(const std::string& path) {
      if (path.empty()) {
        return {};
      }
      const std::filesystem::path asset = std::filesystem::u8path(path);
      if (asset.is_absolute()) {
        return asset.lexically_normal();
      }
      wchar_t executable[32768] = {};
      GetModuleFileNameW(nullptr, executable, 32768);
      auto folder = std::filesystem::path(executable).parent_path();
      if (_wcsicmp(folder.filename().c_str(), L".trex") == 0) {
        folder = folder.parent_path();
      }
      return (folder / asset).lexically_normal();
    }

    VkFormat stripSrgbForRawDecode(VkFormat format) {
      switch (format) {
      case VK_FORMAT_R8_SRGB: return VK_FORMAT_R8_UNORM;
      case VK_FORMAT_R8G8_SRGB: return VK_FORMAT_R8G8_UNORM;
      case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
      case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
      case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
      case VK_FORMAT_BC1_RGB_SRGB_BLOCK: return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
      case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
      case VK_FORMAT_BC2_SRGB_BLOCK: return VK_FORMAT_BC2_UNORM_BLOCK;
      case VK_FORMAT_BC3_SRGB_BLOCK: return VK_FORMAT_BC3_UNORM_BLOCK;
      case VK_FORMAT_BC7_SRGB_BLOCK: return VK_FORMAT_BC7_UNORM_BLOCK;
      default: return format;
      }
    }

    enum class CustomMoonLoadStatus {
      None,
      ReadyCpu,
      PendingGpu,
    };

    struct PendingMoonDecode {
      std::string resolvedPath;
      uint32_t width = 0;
      uint32_t height = 0;
      Rc<DxvkBuffer> staging;
      Rc<sync::Fence> fence;
      std::vector<uint8_t> stars;
      std::vector<uint8_t> milkyWay;
      std::vector<uint8_t> starlightLow;
    };

    CustomMoonLoadStatus startCustomMoonLoad(
      RtxContext& ctx,
      const std::string& path,
      std::vector<uint8_t>& outNmon,
      std::optional<PendingMoonDecode>& outPending) {
      outNmon.clear();
      outPending.reset();
      if (path.empty()) {
        return CustomMoonLoadStatus::None;
      }
      const std::filesystem::path resolved = resolveGameRelativePath(path);
      RtxExternalEffectImage decoded;
      std::string error;
      if (!loadRtxExternalEffectImage(resolved, /*srgb=*/false, decoded, error)) {
        Logger::warn(str::format("[NUMOS] Failed to load custom moon texture \"", resolved.u8string(), "\": ", error));
        return CustomMoonLoadStatus::None;
      }
      if (decoded.format == VK_FORMAT_B8G8R8A8_UNORM || decoded.format == VK_FORMAT_B8G8R8A8_SRGB) {
        for (size_t i = 0; i + 3u < decoded.data.size(); i += 4u) {
          std::swap(decoded.data[i], decoded.data[i + 2u]);
        }
        if (!buildCustomMoonNmonFromRgba8(decoded.data.data(), decoded.extent.width, decoded.extent.height, outNmon)) {
          Logger::warn(str::format("[NUMOS] Custom moon texture \"", resolved.u8string(), "\" could not be packed to NMON."));
          return CustomMoonLoadStatus::None;
        }
        Logger::info(str::format("[NUMOS] Loaded custom moon texture \"", resolved.u8string(),
                                 "\" (", decoded.extent.width, "x", decoded.extent.height, ")."));
        return CustomMoonLoadStatus::ReadyCpu;
      }
      if (decoded.format == VK_FORMAT_R8G8B8A8_UNORM || decoded.format == VK_FORMAT_R8G8B8A8_SRGB) {
        if (!buildCustomMoonNmonFromRgba8(decoded.data.data(), decoded.extent.width, decoded.extent.height, outNmon)) {
          Logger::warn(str::format("[NUMOS] Custom moon texture \"", resolved.u8string(), "\" could not be packed to NMON."));
          return CustomMoonLoadStatus::None;
        }
        Logger::info(str::format("[NUMOS] Loaded custom moon texture \"", resolved.u8string(),
                                 "\" (", decoded.extent.width, "x", decoded.extent.height, ")."));
        return CustomMoonLoadStatus::ReadyCpu;
      }

      // Compressed or alternate DDS formats (BC1/BC2/BC3/BC7, etc.): decode asynchronously on the GPU
      // through meta-blit into an RGBA8 byte-order staging buffer so any DDS format works seamlessly.
      const VkFormat srcFormat = stripSrgbForRawDecode(decoded.format);
      auto device = ctx.getDevice();
      const VkFormatProperties formatProps = device->adapter()->formatProperties(srcFormat);
      if ((formatProps.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0u) {
        Logger::warn(str::format("[NUMOS] Custom moon texture \"", resolved.u8string(),
                                 "\" has an unsupported GPU format (", int(decoded.format), ")."));
        return CustomMoonLoadStatus::None;
      }

      DxvkImageCreateInfo srcInfo = {};
      srcInfo.type = VK_IMAGE_TYPE_2D;
      srcInfo.format = srcFormat;
      srcInfo.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      srcInfo.extent = { decoded.extent.width, decoded.extent.height, 1u };
      srcInfo.numLayers = 1u;
      srcInfo.mipLevels = 1u;
      srcInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      srcInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
      srcInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
      srcInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
      srcInfo.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      Rc<DxvkImage> srcImage = device->createImage(
        srcInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXMaterialTexture,
        "NUMOS Custom Moon Source");

      DxvkImageCreateInfo dstInfo = {};
      dstInfo.type = VK_IMAGE_TYPE_2D;
      dstInfo.format = VK_FORMAT_B8G8R8A8_UNORM;
      dstInfo.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      dstInfo.extent = { decoded.extent.width, decoded.extent.height, 1u };
      dstInfo.numLayers = 1u;
      dstInfo.mipLevels = 1u;
      dstInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      dstInfo.stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      dstInfo.access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
      dstInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
      dstInfo.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      Rc<DxvkImage> dstImage = device->createImage(
        dstInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXRenderTarget,
        "NUMOS Custom Moon Decode");

      DxvkBufferCreateInfo bufInfo = {};
      bufInfo.size = VkDeviceSize(decoded.extent.width) * decoded.extent.height * 4u;
      bufInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bufInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
      bufInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT;
      Rc<DxvkBuffer> staging = device->createBuffer(
        bufInfo, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        DxvkMemoryStats::Category::RTXBuffer, "NUMOS Custom Moon Staging");

      const VkImageSubresourceLayers sublayers = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
      ctx.updateImage(srcImage, sublayers, VkOffset3D { 0, 0, 0 }, srcInfo.extent,
                      decoded.data.data(), decoded.rowPitch, decoded.layerPitch);

      // Blitting into B8G8R8A8_UNORM with a {B, G, R, A} source swizzle guarantees DXVK uses its
      // fragment-shader meta-blit (which supports BC1/BC2/BC3/BC7) and stores exact RGBA8 byte order.
      const VkComponentMapping identityMap = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY };
      const VkComponentMapping swapRbMap = {
        VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_G,
        VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A };
      VkImageBlit region = {};
      region.srcSubresource = sublayers;
      region.srcOffsets[0] = { 0, 0, 0 };
      region.srcOffsets[1] = { int32_t(decoded.extent.width), int32_t(decoded.extent.height), 1 };
      region.dstSubresource = sublayers;
      region.dstOffsets[0] = { 0, 0, 0 };
      region.dstOffsets[1] = { int32_t(decoded.extent.width), int32_t(decoded.extent.height), 1 };

      ctx.blitImage(dstImage, identityMap, srcImage, swapRbMap, region, VK_FILTER_NEAREST);
      ctx.copyImageToBuffer(staging, 0u, 0u, 0u, dstImage, sublayers, VkOffset3D { 0, 0, 0 }, dstInfo.extent);
      ctx.emitMemoryBarrier(0u, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);

      Rc<sync::Fence> fence = new sync::Fence(0u);
      ctx.signal(fence, 1u);

      PendingMoonDecode pending;
      pending.resolvedPath = resolved.u8string();
      pending.width = decoded.extent.width;
      pending.height = decoded.extent.height;
      pending.staging = std::move(staging);
      pending.fence = std::move(fence);
      outPending = std::move(pending);
      return CustomMoonLoadStatus::PendingGpu;
    }

    void applyHostSkyboxSunColor(RtxContext& ctx, numos::Settings& settings) {
      const auto& lightManager = ctx.getSceneManager().getLightManager();
      const RtLight* sunLight = lightManager.findExternalLight(reinterpret_cast<remixapi_LightHandle>(kVcSunLightHash));
      if (sunLight != nullptr && sunLight->getType() != RtLightType::Distant) {
        sunLight = nullptr;
      }
      if (sunLight == nullptr) {
        constexpr float kDegToRad = 0.01745329251994329577f;
        const float elev = settings.sunElevation * kDegToRad;
        const float azim = settings.sunRotation * kDegToRad;
        const Vector3 sunDirYUp(std::cos(elev) * std::sin(azim), std::sin(elev), std::cos(elev) * std::cos(azim));
        const float up = settings.flipUpAxis ? -sunDirYUp.y : sunDirYUp.y;
        const Vector3 sunDirWorld = RtxOptions::zUp()
          ? Vector3(sunDirYUp.x, sunDirYUp.z, up)
          : Vector3(sunDirYUp.x, up, sunDirYUp.z);
        float bestLuma = 0.0f;
        for (const RtLight* light : lightManager.getLinearizedLights()) {
          if (light == nullptr || light->isSkyProviderLight || light->getType() != RtLightType::Distant) {
            continue;
          }
          const RtDistantLight& distant = light->getDistantLight();
          const Vector3 toLight = -distant.getDirection();
          if (dot(toLight, sunDirWorld) < 0.85f) {
            continue;
          }
          const Vector3 rad = distant.getRadiance();
          const float luma = 0.2126f * rad.x + 0.7152f * rad.y + 0.0722f * rad.z;
          if (std::isfinite(luma) && luma > bestLuma) {
            bestLuma = luma;
            sunLight = light;
          }
        }
      }
      if (sunLight == nullptr) {
        return;
      }
      const Vector3 rad = sunLight->getDistantLight().getRadiance();
      const float luma = 0.2126f * std::max(rad.x, 0.0f) + 0.7152f * std::max(rad.y, 0.0f) + 0.0722f * std::max(rad.z, 0.0f);
      if (!std::isfinite(luma) || luma <= 1e-7f) {
        return;
      }
      const numos::Vector3 tint(
        std::max(rad.x, 0.0f) / luma,
        std::max(rad.y, 0.0f) / luma,
        std::max(rad.z, 0.0f) / luma);
      settings.sunIlluminance = settings.sunIlluminance * tint;
      ONCE(Logger::info("[NUMOS] Skybox mode sun color linked to game distant sun light."));
    }

    // The cloud render variant NUMOS dispatches with these settings, as Renderer::Impl::dispatchCloudRender picks it.
    numos::PassId cloudRenderPass(const numos::Settings& settings) {
      if (settings.cloudProfilingMode == 9) {
        return numos::PassId::cloud_render_reference;
      }
      return settings.cloudPerformancePreset == 1 ? numos::PassId::cloud_render_fast : numos::PassId::cloud_render;
    }

    // Passes NUMOS renders without while their pipelines compile: RtxNumos::holdBackUncompiledPasses switches off
    // the settings that dispatch them.
    bool isOptionalPass(numos::PassId pass) {
      switch (pass) {
      case numos::PassId::cloud_render:
      case numos::PassId::cloud_render_fast:
      case numos::PassId::cloud_render_reference:
      case numos::PassId::cloud_denoise:
      case numos::PassId::cloud_sample_statistics:
      case numos::PassId::cloud_secondary_lut:
        return true;
      default:
        return false;
      }
    }
  }

  struct RtxNumos::Impl {
    NumosGpu gpu;
    numos::Renderer renderer;
    std::vector<numos::LocalLight> localLights;
    numos_game_fog::Smoother gameFog;
    // The haze's light shaping atlas: this frame's bake jobs, the atlas (all mips) and its top mip for the bake.
    std::vector<HazeShapingBakeJob> shapingJobs;
    Resources::Resource shapingAtlas;
    Rc<DxvkImageView> shapingAtlasTop;
    Rc<DxvkBuffer> shapingJobBuffer;
    RtLight* lights[numos::kMaxMoons + 2] = {};

    // Per pass, whether RtxNumos::pipelineReady found its pipeline compiled. A compiled pipeline stays compiled.
    std::vector<bool> passPipelineReady = std::vector<bool>(numos::passCount(), false);
    bool corePipelinesReady = false;
    bool coreWaitLogged = false;
    bool cloudRenderHeldBack = false;
    bool secondaryLutHeldBack = false;
    bool lighthouseBeamAvailable = false;
    bool cloudsOnly = false;
    float gameMoon0DiskScale = 1.0f;
    std::optional<PendingMoonDecode> pendingMoonDecode;

    enum class MoonAimKind { None, GameSky, Numos };
    struct MoonAimTarget {
      MoonAimKind kind = MoonAimKind::None;
      Vector3 direction = {};
    };
    mutable std::mutex moonAimTargetMutex;
    MoonAimTarget moonAimTarget;

    explicit Impl(DxvkDevice* device) : gpu(device, env::getDllDirectory() + "/numos/spirv") { }

    void uploadAtmosphereArgs(RtxContext& ctx, const Rc<DxvkBuffer>& buffer) const {
      const auto& args = renderer.outputs().args;
      const auto& settings = renderer.settings();
      if (gameMoon0DiskScale != 1.0f && settings.moons[0].enabled) {
        // NUMOS packs the real moon first, followed by enabled game moons.
        const auto slot = settings.realMoonEnabled ? 1u : 0u;
        const auto& moon = args.moons[slot];
        const float radius = moon.angularRadius * gameMoon0DiskScale;
        constexpr float kMaxMoonHalfAngle = 1.57079632679f;
        if (moon.enabled && radius > 0.0f && radius < kMaxMoonHalfAngle) {
          auto drawArgs = args;
          auto& drawMoon = drawArgs.moons[slot];
          drawMoon.angularRadius = radius;
          // The disk shader normalizes radiance by its solid angle. Restore authored radiance.
          const float ratio = std::sin(radius * 0.5f) / std::sin(moon.angularRadius * 0.5f);
          drawMoon.discGain *= ratio * ratio;
          ctx.writeToBuffer(buffer, 0, sizeof(drawArgs), &drawArgs);
          return;
        }
      }
      ctx.writeToBuffer(buffer, 0, sizeof(args), &args);
    }

    void setLighthouseBeamAvailable(bool available) {
      if (available == lighthouseBeamAvailable) {
        return;
      }
      lighthouseBeamAvailable = available;
      fork_game_state::GameStateStore::get().set("__vc.lighthouse.localBeamVersion", available ? "1" : "0");
    }
  };

  RtxNumos::RtxNumos(DxvkDevice* device)
    : CommonDeviceObject(device)
    , m_impl(std::make_unique<Impl>(device)) {
    NumosSettings::installLog();

    DxvkBufferCreateInfo info;
    info.size = align(sizeof(numos::AtmosphereArgs) + 256, 256);  // never written whole: see NumosGpu
    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                  VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    m_argsBuffer = device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer,
                                        "NUMOS AtmosphereArgs");
  }

  RtxNumos::~RtxNumos() {
    m_impl->setLighthouseBeamAvailable(false);
    m_impl->renderer.releaseGpuResources(m_impl->gpu);
  }

  const numos::FrameOutputs* RtxNumos::outputs() const {
    return m_rendering ? &m_impl->renderer.outputs() : nullptr;
  }

  bool RtxNumos::writesUpscalerBiasMask() const {
    return outputs() != nullptr &&
           (RtxOptions::isDLSSOrRayReconstructionEnabled() || RtxOptions::isFSREnabled());
  }

  bool RtxNumos::writesCloudMotionVectors() const {
    return outputs() != nullptr && cloudMotionVectors();
  }

  NumosGpu& RtxNumos::gpu() {
    return m_impl->gpu;
  }

  numos::Renderer& RtxNumos::renderer() {
    return m_impl->renderer;
  }

  bool RtxNumos::active() const {
    return wantsNumos() && m_impl->gpu.shadersValid();
  }

  bool RtxNumos::hazeReplacesVolumetrics() {
    return RtxOptions::skyMode() == SkyMode::Numos && NumosSettings::resolved().hazeMode != 0;
  }

  void RtxNumos::prewarmShaders() {
    if (wantsNumos()) {
      m_impl->gpu.prewarmShaders(cloudRenderPass(NumosSettings::resolved()));
    }
  }

  bool RtxNumos::pipelineReady(RtxContext& ctx, numos::PassId pass) {
    const uint32_t index = uint32_t(pass);
    if (!m_impl->passPipelineReady[index]) {
      const Rc<DxvkShader> shader = m_impl->gpu.shaderFor(index);
      // Without the state cache workers nothing compiles ahead of use, so the dispatch compiles the pipeline itself.
      m_impl->passPipelineReady[index] = shader != nullptr &&
        (!ctx.getCommonObjects()->pipelineManager().hasStateCache() || ctx.isComputeShaderPipelineReady(shader));
    }
    return m_impl->passPipelineReady[index];
  }

  bool RtxNumos::corePipelinesReady(RtxContext& ctx) {
    if (m_impl->corePipelinesReady) {
      return true;
    }
    // Every core pass is asked, so that each one's shader is created and queued for compilation.
    bool ready = true;
    for (uint32_t pass = 0; pass < numos::passCount(); ++pass) {
      if (!isOptionalPass(numos::PassId(pass))) {
        ready = pipelineReady(ctx, numos::PassId(pass)) && ready;
      }
    }
    if (!ready) {
      if (!m_impl->coreWaitLogged) {
        m_impl->coreWaitLogged = true;
        Logger::info("[NUMOS] Its shaders are compiling in the background. Until they are ready, there is no NUMOS sky, sun or moon.");
      }
      return false;
    }
    m_impl->corePipelinesReady = true;
    if (m_impl->coreWaitLogged) {
      Logger::info("[NUMOS] Its shaders are compiled, and it draws the sky from this frame on.");
    }
    return true;
  }

  void RtxNumos::holdBackUncompiledPasses(RtxContext& ctx, numos::Settings& settings) {
    // NUMOS treats a held-back pass as switched off. Without the on-screen cloud pass the directly visible sky has
    // no clouds, and its temporal history restarts when it first runs. Without the dome, reflections and indirect
    // light see a cloudless sky, and the dome is rebuilt whole when it first runs.
    if (settings.debugDispatchCloudRender) {
      const numos::PassId cloudPass = cloudRenderPass(settings);
      const bool renderReady = pipelineReady(ctx, cloudPass);
      const bool denoiseReady = pipelineReady(ctx, numos::PassId::cloud_denoise);
      const bool statisticsReady = pipelineReady(ctx, numos::PassId::cloud_sample_statistics);
      const bool heldBack = !(renderReady && denoiseReady && statisticsReady);
      if (heldBack) {
        settings.cloudRenderRTEnable = false;
        settings.debugDispatchCloudRender = false;
      }
      if (heldBack != m_impl->cloudRenderHeldBack) {
        m_impl->cloudRenderHeldBack = heldBack;
        Logger::info(heldBack
          ? str::format("[NUMOS] The on-screen cloud pass (", numos::passInfo(cloudPass).name,
                        ") is compiling in the background. Until it is ready, the sky shows no clouds.")
          : std::string("[NUMOS] The on-screen cloud pass is compiled, and the sky shows its clouds."));
      }
    }
    if (settings.cloudSecondaryLutEnable) {
      const bool heldBack = !pipelineReady(ctx, numos::PassId::cloud_secondary_lut);
      if (heldBack) {
        settings.cloudSecondaryLutEnable = false;
      }
      if (heldBack != m_impl->secondaryLutHeldBack) {
        m_impl->secondaryLutHeldBack = heldBack;
        Logger::info(heldBack
          ? "[NUMOS] The cloud dome pass (cloud_secondary_lut) is compiling in the background. Until it is ready, reflections show no clouds."
          : "[NUMOS] The cloud dome pass is compiled, and reflections show clouds.");
      }
    }
  }

  void RtxNumos::loadNightSky(RtxContext& ctx) {
    const std::string customPath = moonTexturePath();
    if (m_nightSkyLoaded && m_loadedMoonTexturePath == customPath) {
      if (m_impl->pendingMoonDecode.has_value() && m_impl->pendingMoonDecode->fence->value() >= 1u) {
        auto pending = std::move(*m_impl->pendingMoonDecode);
        m_impl->pendingMoonDecode.reset();
        std::vector<uint8_t> customMoon;
        const auto* rgba = static_cast<const uint8_t*>(pending.staging->mapPtr(0u));
        if (rgba != nullptr && buildCustomMoonNmonFromRgba8(rgba, pending.width, pending.height, customMoon)) {
          numos::NightSkyAssets assets;
          assets.stars = pending.stars.data();               assets.starsSize = pending.stars.size();
          assets.milkyWay = pending.milkyWay.data();         assets.milkyWaySize = pending.milkyWay.size();
          assets.starlightLow = pending.starlightLow.data(); assets.starlightLowSize = pending.starlightLow.size();
          assets.moon = customMoon.data();                   assets.moonSize = customMoon.size();
          assets.gameMoons[0] = customMoon.data();           assets.gameMoonSizes[0] = customMoon.size();
          m_impl->renderer.setNightSkyAssets(assets);
          Logger::info(str::format("[NUMOS] Loaded custom moon texture \"", pending.resolvedPath,
                                   "\" (", pending.width, "x", pending.height, ", GPU-decoded DDS)."));
        } else {
          Logger::warn(str::format("[NUMOS] Custom moon texture \"", pending.resolvedPath,
                                   "\" GPU readback failed; keeping built-in moon."));
        }
      }
      return;
    }
    m_impl->pendingMoonDecode.reset();
    m_nightSkyLoaded = true;
    m_loadedMoonTexturePath = customPath;
    const std::string dir = env::getDllDirectory() + "/numos/nightsky/";
    std::vector<uint8_t> stars = readFile(dir + "stars.bin");
    std::vector<uint8_t> milkyWay = readFile(dir + "milkyway.bin");
    std::vector<uint8_t> starlightLow = readFile(dir + "starlight_low.bin");
    std::vector<uint8_t> customMoon;
    std::optional<PendingMoonDecode> pending;
    const CustomMoonLoadStatus status = startCustomMoonLoad(ctx, customPath, customMoon, pending);
    const bool hasCustomMoon = status == CustomMoonLoadStatus::ReadyCpu;
    const std::vector<uint8_t> moon = hasCustomMoon ? std::vector<uint8_t>{} : readFile(dir + "moon.bin");
    if (stars.empty() || milkyWay.empty() || starlightLow.empty() || (!hasCustomMoon && moon.empty())) {
      Logger::warn(str::format("[NUMOS] Night sky data missing or incomplete in ", dir,
                               ": no stars, or a plain moon (deploy the whole build output)."));
    }
    // NUMOS copies the data and streams it to the GPU over the next frames.
    numos::NightSkyAssets assets;
    assets.stars = stars.data();               assets.starsSize = stars.size();
    assets.milkyWay = milkyWay.data();         assets.milkyWaySize = milkyWay.size();
    assets.starlightLow = starlightLow.data(); assets.starlightLowSize = starlightLow.size();
    if (hasCustomMoon) {
      assets.moon = customMoon.data();           assets.moonSize = customMoon.size();
      assets.gameMoons[0] = customMoon.data();   assets.gameMoonSizes[0] = customMoon.size();
    } else {
      assets.moon = moon.data();                 assets.moonSize = moon.size();
    }
    m_impl->renderer.setNightSkyAssets(assets);
    if (status == CustomMoonLoadStatus::PendingGpu && pending.has_value()) {
      pending->stars = std::move(stars);
      pending->milkyWay = std::move(milkyWay);
      pending->starlightLow = std::move(starlightLow);
      m_impl->pendingMoonDecode = std::move(pending);
    }
  }

  void RtxNumos::readGameFog(RtxContext& ctx, bool cut, numos::FrameInputs& in) {
    numos_game_fog::Smoother& smoother = m_impl->gameFog;
    if (!gameFogInHaze()) {
      smoother = numos_game_fog::Smoother();
      return;
    }
    // SceneManager's fog is the first fog of the frame that no medium replaces, the one Remix's own volumetrics
    // and composite use. A fog dense enough to be underwater keeps its fixed-function look and is left out.
    const FogState& fog = ctx.getSceneManager().getFogState();
    float visibility = 0.0f;
    float color[3] = { 1.0f, 1.0f, 1.0f };
    if (fog.mode != frontend::FogMode::None
        && shouldConvertToPhysicalFog(fog, RtxGlobalVolumetrics::waterFogDensityThreshold())) {
      visibility = numos_game_fog::visibilityWorldUnits(static_cast<uint32_t>(fog.mode), fog.scale, fog.end, fog.density);
      for (int i = 0; i < 3; ++i) {
        color[i] = numos_game_fog::srgbToLinear(fog.color[i]);
      }
    }
    constexpr float kHalfLifeSeconds = 0.25f;
    smoother.update(visibility, color, GlobalTime::get().deltaTime(), kHalfLifeSeconds, cut);
    in.hostFogVisibilityWorldUnits = smoother.visibility();
    in.hostFogColor = numos::Vector3(smoother.color[0], smoother.color[1], smoother.color[2]);
  }

  void RtxNumos::gatherLocalLights(RtxContext& ctx) {
    const float unitsPerMeter = NumosHazeLights::resolveUnitsPerMeter(
      m_impl->renderer.settings().unitsPerMeter, RtxOptions::getMeterToWorldUnitScale());
    const float cameraRange = NumosHazeLights::worldDistance(NumosHazeLights::hazeLightDistanceMeters(), unitsPerMeter);
    const float cameraFade = NumosHazeLights::worldDistance(NumosHazeLights::hazeLightFadeMeters(), unitsPerMeter);
    const Vector3 cameraPositionWorld = ctx.getSceneManager().getCamera().getPosition(/*freecam=*/true);
    const numos::Vector3 cameraPosition = toNumos(cameraPositionWorld);
    const auto& lightManager = ctx.getSceneManager().getLightManager();
    const auto* lighthouse = m_impl->lighthouseBeamAvailable
      ? lightManager.findExternalLight(reinterpret_cast<remixapi_LightHandle>(kVcLighthouseLight)) : nullptr;
    std::array<ClubSpotlight, 80> clubSpotlights;
    auto clubSpotlightsEnd = clubSpotlights.begin();
    const auto lightOrder = std::less<const RtLight*>{};
    if (m_impl->lighthouseBeamAvailable) {
      for (const auto& range : kVcClubSpotlightRanges) {
        for (uint32_t effect = range.firstEffect; effect <= range.lastEffect; ++effect) {
          const uint64_t handle = kVcClubSpotlightPrefix | (uint64_t(range.model) << 8) | effect;
          const auto* spotlight = lightManager.findExternalLight(reinterpret_cast<remixapi_LightHandle>(handle));
          if (spotlight != nullptr && spotlight->getType() == RtLightType::Sphere &&
              spotlight->getSphereLight().getVolumetricRadianceScale() > 0.0f) {
            *clubSpotlightsEnd++ = {spotlight, &range};
          }
        }
      }
      std::sort(clubSpotlights.begin(), clubSpotlightsEnd, [&](const ClubSpotlight& lhs, const ClubSpotlight& rhs) {
        return lightOrder(lhs.light, rhs.light);
      });
    }
    m_impl->localLights.clear();
    m_impl->shapingJobs.clear();
    // Gobo lights that may get a layer of the haze's light shaping atlas: (importance, local light, light buffer index).
    struct ShapingCandidate {
      float importance;
      size_t localLight;
      uint32_t lightIndex;
    };
    std::vector<ShapingCandidate> shapingCandidates;
    // The light buffer holds the lights in this order (LightManager::getLinearizedLights).
    const std::vector<RtLight*>& sceneLights = lightManager.getLinearizedLights();
    for (uint32_t lightIndex = 0; lightIndex < sceneLights.size(); ++lightIndex) {
      const RtLight* light = sceneLights[lightIndex];
      if (light == nullptr || std::find(std::begin(m_impl->lights), std::end(m_impl->lights), light) != std::end(m_impl->lights)) {
        continue;  // NUMOS's own lights (the lightning sphere) are not local lights of the scene
      }
      numos::LocalLight l;
      const RtLightShaping* shaping = nullptr;
      switch (light->getType()) {
      case RtLightType::Sphere: {
        const RtSphereLight& s = light->getSphereLight();
        l.type = numos::LocalLight::Type::Sphere;
        l.position = toNumos(s.getPosition());
        l.radiance = toNumos(s.getRadiance() * s.getVolumetricRadianceScale());
        l.radius = s.getRadius();
        shaping = &s.getShaping();
        break;
      }
      case RtLightType::Rect: {
        const RtRectLight& r = light->getRectLight();
        l.type = numos::LocalLight::Type::Rect;
        l.position = toNumos(r.getPosition());
        l.radiance = toNumos(r.getRadiance() * r.getVolumetricRadianceScale());
        const Vector2 d = r.getDimensions();
        l.dimensions = numos::Vector2(d.x, d.y);
        shaping = &r.getShaping();
        break;
      }
      case RtLightType::Disk: {
        const RtDiskLight& d = light->getDiskLight();
        l.type = numos::LocalLight::Type::Disk;
        l.position = toNumos(d.getPosition());
        l.radiance = toNumos(d.getRadiance() * d.getVolumetricRadianceScale());
        const Vector2 h = d.getHalfDimensions();
        l.dimensions = numos::Vector2(h.x, h.y);
        shaping = &d.getShaping();
        break;
      }
      case RtLightType::Cylinder: {
        const RtCylinderLight& c = light->getCylinderLight();
        l.type = numos::LocalLight::Type::Cylinder;
        l.position = toNumos(c.getPosition());
        l.radiance = toNumos(c.getRadiance() * c.getVolumetricRadianceScale());
        l.radius = c.getRadius();
        l.axisLength = c.getAxisLength();
        break;
      }
      default:
        // Distant lights light the air through NUMOS's own sun and sky terms.
        continue;
      }
      const bool isLighthouseBeam = light == lighthouse && shaping != nullptr && shaping->getEnabled();
      const auto clubSpotlight = shaping != nullptr && shaping->getEnabled()
        ? std::lower_bound(clubSpotlights.begin(), clubSpotlightsEnd, light, [&](const ClubSpotlight& entry, const RtLight* target) {
            return lightOrder(entry.light, target);
          })
        : clubSpotlightsEnd;
      if (isLighthouseBeam) {
        l.beamReach = NumosHazeLights::worldDistance(kVcLighthouseReachMeters, unitsPerMeter);
        l.beamScatteringFloor = kVcLighthouseScatteringPerKm;
        ONCE(Logger::info("[NUMOS] Vice City lighthouse spotlight entered finite beam rendering"));
      } else if (clubSpotlight != clubSpotlightsEnd && clubSpotlight->light == light) {
        l.beamReach = NumosHazeLights::worldDistance(clubSpotlight->range->reachMeters, unitsPerMeter);
        // A negative floor requests additive scattering within the native volumetrics range.
        l.beamScatteringFloor = -clubSpotlight->range->scatteringPerKm;
        ONCE(Logger::info("[NUMOS] Vice City club spotlights entered finite beam rendering"));
      } else if (cameraRange > 0.0f) {
        const numos::Vector3 relative = l.position - cameraPosition;
        const float distance = std::hypot(relative.x, relative.y, relative.z);
        const float weight = NumosHazeLights::cameraWeight(distance, cameraRange, cameraFade);
        if (weight == 0.0f) {
          continue;
        }
        if (weight < 1.0f) {
          // NUMOS derives its cutoff reach from this faded radiance before ranking the light.
          l.radiance = l.radiance * weight;
        }
      }
      // The host calibration (rtx_host_calibration.h), as the light buffer carries it: NUMOS's lamp glow and
      // the scene's light agree.
      l.radiance = l.radiance * HostCalibration::lightScale();
      if (shaping != nullptr && shaping->getEnabled()) {
        l.shaped = true;
        l.shapingDirection = toNumos(shaping->getDirection());
        l.cosConeAngle = shaping->getCosConeAngle();
        l.coneSoftness = shaping->getConeSoftness();
        l.focusExponent = shaping->getFocusExponent();
      }
      if (l.shaped && light->getType() == RtLightType::Sphere && light->isGoboRendered()) {
        // Ranked by the light's intensity at the camera: a bright gobo light nearby shows its shafts the most.
        const Vector3 toCamera = cameraPositionWorld - toRemix(l.position);
        const float radianceLuminance = 0.2126f * l.radiance.x + 0.7152f * l.radiance.y + 0.0722f * l.radiance.z;
        const float importance = radianceLuminance * l.radius * l.radius / std::max(dot(toCamera, toCamera), 1e-4f);
        shapingCandidates.push_back({ importance, m_impl->localLights.size(), lightIndex });
      }
      m_impl->localLights.push_back(l);
    }

    // The haze's light shaping atlas (only while the v3 haze replaces the volumetrics): the most important gobo
    // lights get a layer each, the rest light the haze without their gobo.
    if (!hazeReplacesVolumetrics() || shapingCandidates.empty()) {
      return;
    }
    std::sort(shapingCandidates.begin(), shapingCandidates.end(),
              [](const ShapingCandidate& a, const ShapingCandidate& b) { return a.importance > b.importance; });
    const size_t layerCount = std::min<size_t>(shapingCandidates.size(), HAZE_SHAPING_ATLAS_LAYERS);
    for (size_t layer = 0; layer < layerCount; ++layer) {
      numos::LocalLight& l = m_impl->localLights[shapingCandidates[layer].localLight];
      const Vector3 axis = normalize(toRemix(l.shapingDirection));
      // Any direction perpendicular to the axis: the bake and NUMOS's lookup share it.
      const Vector3 helper = std::abs(axis.y) < 0.9f ? Vector3(0.0f, 1.0f, 0.0f) : Vector3(1.0f, 0.0f, 0.0f);
      const Vector3 tangent = normalize(cross(axis, helper));
      // The layer's edge is the cone, with the clamp NUMOS applies (hazeLightShaping in lib/haze_v3_lights.slangh).
      const float c = std::clamp(l.cosConeAngle, 1e-3f, 0.9999f);
      HazeShapingBakeJob job = {};
      job.tangent = tangent;
      job.tanHalfAngle = std::sqrt(1.0f - c * c) / c;
      job.lightIndex = shapingCandidates[layer].lightIndex;
      l.shapingLayer = static_cast<int32_t>(layer);
      l.shapingTangent = toNumos(tangent);
      m_impl->shapingJobs.push_back(job);
    }
  }

  void RtxNumos::bakeShapingAtlas(RtxContext& ctx, const Resources::RaytracingOutput& rtOutput) {
    const uint32_t jobCount = static_cast<uint32_t>(m_impl->shapingJobs.size());
    if (jobCount == 0 || m_impl->shapingAtlasTop == nullptr) {
      return;
    }
    ScopedGpuProfileZone(&ctx, "Haze Shaping Bake");
    if (m_impl->shapingJobBuffer == nullptr) {
      DxvkBufferCreateInfo info;
      info.size = sizeof(HazeShapingBakeJob) * HAZE_SHAPING_ATLAS_LAYERS;
      info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
      m_impl->shapingJobBuffer = ctx.getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                               DxvkMemoryStats::Category::RTXBuffer, "NUMOS haze shaping jobs");
    }
    ctx.writeToBuffer(m_impl->shapingJobBuffer, 0, sizeof(HazeShapingBakeJob) * jobCount, m_impl->shapingJobs.data());

    ctx.bindCommonRayTracingResources(rtOutput);
    ctx.bindResourceBuffer(HAZE_SHAPING_BAKE_BINDING_JOBS,
                           DxvkBufferSlice(m_impl->shapingJobBuffer, 0, m_impl->shapingJobBuffer->info().size));
    ctx.bindResourceView(HAZE_SHAPING_BAKE_BINDING_ATLAS_OUTPUT, m_impl->shapingAtlasTop, nullptr);
    HazeShapingBakeArgs args = {};
    args.size = HAZE_SHAPING_ATLAS_SIZE;
    args.jobCount = jobCount;
    ctx.pushConstants(0, sizeof(args), &args);
    ctx.bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HazeShapingBakeShader::getShader());
    ctx.dispatch(HAZE_SHAPING_ATLAS_SIZE / 8, HAZE_SHAPING_ATLAS_SIZE / 8, jobCount);
    // The haze reads the atlas at the mip of its footprint.
    ctx.generateMipmaps(m_impl->shapingAtlas.view, VK_FILTER_LINEAR);
  }

  void RtxNumos::beginFrame(RtxContext& ctx, RaytraceArgs& constants) {
    constants.skyRadianceUnscale = 1.0f;
    constants.skyArgsProbe = 0u;
    if (!m_argsCleared) {
      ctx.clearBuffer(m_argsBuffer, 0, m_argsBuffer->info().size, 0);
      m_argsCleared = true;
    }

    const bool shadersLoaded = active();
    if (!shadersLoaded || !corePipelinesReady(ctx)) {
      m_impl->setLighthouseBeamAvailable(false);
      if (RtxOptions::skyMode() == SkyMode::Numos) {
        // NUMOS was chosen but cannot run (its shaders did not load or are still compiling): the shaders
        // must not treat the sky as NUMOS's either, or every miss would read args nobody wrote.
        constants.skyMode = 0u;
        if (!shadersLoaded) {
          ONCE(Logger::err("[NUMOS] rtx.skyMode is NUMOS but its shaders did not load; the sky falls back to the skybox."));
        }
      }
      if (m_rendering) {
        dropLights();
        m_rendering = false;
        LightBvh::setSkyProviderRendering(false);
      }
      m_impl->gpu.endFrame();
      return;
    }

    m_postDepthDone = false;
    const bool cloudsOnly = RtxOptions::skyMode() == SkyMode::SkyboxRasterization;
    loadNightSky(ctx);
    // The user's settings with the weather presets blended over them (rtx_numos_weather.h). The weather
    // reaches NUMOS inside the settings, so FrameInputs::weather stays null.
    const auto& weather = ctx.getCommonObjects()->metaNumosWeather();
    numos::Settings settings = weather.current();
    applyVcSunDustTint(settings);
    if (cloudsOnly) {
      applyHostSkyboxSunColor(ctx, settings);
    }
    holdBackUncompiledPasses(ctx, settings);
    numos::FrameInputs in;
    readGameLightning(settings, in);
    m_impl->renderer.setSettings(settings);
    m_impl->gameMoon0DiskScale = readGameMoon0DiskScale();
    m_impl->renderer.setWeatherBlending(weather.isBlending());

    Rc<DxvkContext> dxvkCtx = &ctx;
    const uint32_t deviceFrame = ctx.getDevice()->getCurrentFrameId();
    m_impl->gpu.beginFrame(dxvkCtx, deviceFrame);

    SceneManager& scene = ctx.getSceneManager();
    const CameraManager& cameraManager = scene.getCameraManager();
    const RtCamera& camera = scene.getCamera();
    Resources& resources = ctx.getResourceManager();

    in.frameIndex = m_frameIndex;
    in.deltaSeconds = GlobalTime::get().deltaTime();
    in.cameraCut = !m_rendering || cloudsOnly != m_impl->cloudsOnly ||
      cameraManager.getLastCameraCutFrameId() + 1u >= deviceFrame;
    if (in.cameraCut) {
      m_lastCameraCutFrame = m_frameIndex;
    }
    in.lastCameraCutFrame = m_lastCameraCutFrame;
    in.worldChanged = worldChangeCount() != m_lastWorldChangeCount;
    m_lastWorldChangeCount = worldChangeCount();
    // The game's interior flag (docs/RemixSkyAPI.md, "Interiors"): a game plugin may hold the last exterior weather
    // indoors, so this is what tells NUMOS the sky is gone.
    // __sky.interior picks the indoor medium only. __sky.sealed says the plugin verified that no window or door
    // lets daylight in, which takes the sun and the sky out of the haze.
    {
      std::string value;
      in.interior = fork_game_state::GameStateStore::get().tryGet("__sky.interior", value) && value == "1";
      value.clear();
      in.sealed = in.interior && fork_game_state::GameStateStore::get().tryGet("__sky.sealed", value) && value == "1";
    }
    readGameFog(ctx, in.cameraCut || in.worldChanged, in);

    Camera shaderCamera = camera.getShaderConstants(/*freecam=*/true);
    {
      // NUMOS's temporal filters keep an accumulated, jitter-free history and find it through
      // prevWorldToProjectionJittered, which numos::makeCamera builds from the previous view and
      // projection with THIS frame's jitter: a fresh sample's world point then lands on the pixel the
      // history keeps for it (the TAA reprojection of the pixel centre). Remix's Camera puts the
      // previous frame's jitter there (right for its own reprojection of single jittered samples);
      // given to NUMOS it shifts the history by the jitter difference every frame, a bilinear
      // resample that wobbles fine cloud detail and blurs it. Remix jitters a projection by adding
      // the clip-space offset to two of its entries (RtCamera::applyJitterTo), so the difference of
      // this frame's matrices is exactly this frame's jitter.
      const Matrix4d jitter = camera.getViewToProjectionJittered() - camera.getViewToProjection();
      const Matrix4d prevViewToProjectionJittered = camera.getPreviousViewToProjection() + jitter;
      const Matrix4d& prevWorldToView = camera.getPreviousWorldToView(/*freecam=*/true);
      shaderCamera.prevWorldToProjectionJittered = prevViewToProjectionJittered * prevWorldToView;
      shaderCamera.prevProjectionToViewJittered = inverse(prevViewToProjectionJittered);
      shaderCamera.projectionToPrevProjectionJittered = prevViewToProjectionJittered * prevWorldToView
        * camera.getViewToWorld(/*freecam=*/true) * camera.getProjectionToViewJittered();
    }
    std::memcpy(&in.camera, &shaderCamera, sizeof(Camera));
    std::memcpy(in.viewToWorld, &in.camera.viewToWorld, sizeof(in.viewToWorld));
    std::memcpy(in.projectionToView, &in.camera.projectionToView, sizeof(in.projectionToView));
    in.cameraPosition = toNumos(camera.getPosition(/*freecam=*/true));
    in.cameraPositionGame = toNumos(camera.getPosition(/*freecam=*/false));
    in.cameraForward = toNumos(normalize(camera.getDirection(/*freecam=*/true)));

    in.zUp = RtxOptions::zUp();
    in.hostUnitsPerMeter = RtxOptions::getMeterToWorldUnitScale();
    const float hazeUnitsPerMeter = NumosHazeLights::resolveUnitsPerMeter(
      m_impl->renderer.settings().unitsPerMeter, in.hostUnitsPerMeter);
    m_impl->gpu.setHazeSpotlightReach(NumosHazeLights::worldDistance(
      NumosHazeLights::hazeSpotlightReachMeters(), hazeUnitsPerMeter));
    in.hasWorldOrigin = WorldOrigin::enable() && cameraManager.hasWorldOrigin();
    in.worldOrigin = in.hasWorldOrigin ? toNumos(cameraManager.getWorldOrigin()) : numos::Vector3();

    const VkExtent3D renderExtent = resources.getDownscaleDimensions();
    in.renderWidth = renderExtent.width;
    in.renderHeight = renderExtent.height;
    // The upscaler's output: with the render size it sets NUMOS's automatic cloud march rate.
    const VkExtent3D outputExtent = resources.getTargetDimensions();
    in.outputWidth = outputExtent.width;
    in.outputHeight = outputExtent.height;

    in.opaqueTlas = m_impl->gpu.setExternalAccel(resources.getTLAS(Tlas::Opaque).accelStructure);
    // Water is a translucent instance in the opaque TLAS, so the ground probes stand on its surface, not the bed.
    in.groundSurfaceMask = OBJECT_MASK_TRANSLUCENT;
    in.blueNoise = m_impl->gpu.setExternalView(kBlueNoiseView, resources.getBlueNoiseTexture(dxvkCtx));

    // NUMOS suppresses aerial perspective with a dome-light override. The rasterized
    // game sky can still use NUMOS haze with its own background and lighting.
    in.hostSkyOverride = scene.getLightManager().getDomeLightArgs().active;
    m_impl->setLighthouseBeamAvailable(!in.hostSkyOverride && settings.aerialPerspective &&
      settings.aerialPerspectiveLocalLights && settings.aerialPerspectiveLocalLightMaxCount > 0 &&
      settings.aerialPerspectiveLocalLightIntensity > 0.0f);
    gatherLocalLights(ctx);
    in.localLights = m_impl->localLights.data();
    in.localLightCount = uint32_t(m_impl->localLights.size());
    if (!m_impl->shapingJobs.empty()) {
      if (m_impl->shapingAtlas.image == nullptr) {
        constexpr uint32_t kMips = 8;  // 128 down to 1
        static_assert((1u << (kMips - 1)) == HAZE_SHAPING_ATLAS_SIZE, "the atlas's mip chain does not end at 1x1");
        m_impl->shapingAtlas = Resources::createImageResource(dxvkCtx, "NUMOS haze shaping atlas",
          VkExtent3D { HAZE_SHAPING_ATLAS_SIZE, HAZE_SHAPING_ATLAS_SIZE, 1 }, VK_FORMAT_R16G16B16A16_SFLOAT,
          HAZE_SHAPING_ATLAS_LAYERS, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, VK_IMAGE_USAGE_STORAGE_BIT,
          VkClearColorValue { { 1.0f, 1.0f, 1.0f, 1.0f } }, kMips);
        DxvkImageViewCreateInfo top;
        top.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        top.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        top.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        top.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        top.minLevel = 0;
        top.numLevels = 1;
        top.minLayer = 0;
        top.numLayers = HAZE_SHAPING_ATLAS_LAYERS;
        m_impl->shapingAtlasTop = ctx.getDevice()->createImageView(m_impl->shapingAtlas.image, top);
      }
      in.lightShapingAtlas = m_impl->gpu.setExternalView(kShapingAtlasView, m_impl->shapingAtlas.view);
      in.lightShapingLayers = uint32_t(m_impl->shapingJobs.size());
      in.lightShapingSize = HAZE_SHAPING_ATLAS_SIZE;
    }
    m_hostSkyOverride = in.hostSkyOverride;
    in.volumetricsHandoffWorldUnits = RtxGlobalVolumetrics::enabledThisFrame()
      ? weather.volumetricState(RtxGlobalVolumetrics::baseWeatherState()).froxelMaxDistanceMeters * RtxOptions::getMeterToWorldUnitScale() : 0.0f;
    in.hostLocalLightInjection = false;
    in.debugViewActive = ctx.getCommonObjects()->metaDebugView().getDebugViewIndex() != DEBUG_VIEW_DISABLED;
    in.weather = nullptr;

    m_impl->renderer.beginFrame(m_impl->gpu, in);
    ++m_frameIndex;

    const numos::FrameOutputs& out = m_impl->renderer.outputs();
    // A partial write (the buffer has a tail pad): DXVK updates it in place in the command stream,
    // ordered before this frame's readers, instead of renaming it under bindings already taken.
    m_impl->uploadAtmosphereArgs(ctx, m_argsBuffer);
    if (cloudsOnly) {
      // In Skybox + NUMOS clouds mode, keep the host's sun/moon lights and only expose NUMOS's lightning sphere light.
      numos::FrameOutputs cloudsOnlyLights = out;
      for (uint32_t i = 0; i < std::size(cloudsOnlyLights.lights); ++i) {
        if (i != numos::FrameOutputs::kLightningLight) {
          cloudsOnlyLights.lights[i].active = false;
        }
      }
      syncLights(ctx, cloudsOnlyLights);
    } else {
      syncLights(ctx, out);
    }

    // NUMOS's radiance carries its own pre-exposure R; the renderer's is P (rtx_pre_exposure.h).
    const float radianceScale = out.radianceScale > 0.0f ? out.radianceScale : 1.0f;
    constants.skyRadianceUnscale = PreExposure::get() / radianceScale;
    constants.skyMode = cloudsOnly ? NumosRasterizedSky::kCloudsOnly : NumosRasterizedSky::kFullSky;
    constants.skyArgsProbe = argsProbe() ? (out.args.cloudRenderFrameIdx | 0x80000000u) : 0u;
    m_impl->cloudsOnly = cloudsOnly;
    m_rendering = true;
    LightBvh::setSkyProviderRendering(!cloudsOnly);
  }

  void RtxNumos::dropLights() {
    for (RtLight*& light : m_impl->lights) {
      if (light != nullptr) {
        light->markForGarbageCollection();
        light = nullptr;
      }
    }
  }

  // The game-reported lightning convention is described in docs/RemixSkyAPI.md, "Lightning from the game".
  void RtxNumos::readGameLightning(numos::Settings& settings, numos::FrameInputs& in) {
    auto& gameState = fork_game_state::GameStateStore::get();
    std::string fromGame;
    if (gameState.tryGet("__sky.lightningFromGame", fromGame) && fromGame == "1") {
      settings.lightningStrikesPerMinute = 0.0f;
    }

    std::string strike;
    if (!gameState.tryGet("__sky.lightningStrike", strike) || strike == m_lastGameStrike) {
      return;
    }
    m_lastGameStrike = strike;

    std::istringstream fields(strike);
    uint64_t count = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    in.lightningStrike = true;
    if (fields >> count >> x >> y >> z) {
      in.lightningStrikeAtPosition = true;
      in.lightningStrikePosition = numos::Vector3(x, y, z);
    }
    static uint32_t s_logged = 0;
    if (s_logged < 8) {
      ++s_logged;
      Logger::info(str::format("[NUMOS] Game lightning strike \"", strike, "\" (lightning ",
                               settings.lightningEnable ? "on" : "off", ")."));
    }
  }

  void RtxNumos::syncLights(RtxContext& ctx, const numos::FrameOutputs& outputs) {
    LightManager& lightManager = ctx.getSceneManager().getLightManager();
    const float invScale = 1.0f / (outputs.radianceScale > 0.0f ? outputs.radianceScale : 1.0f);

    // A capped trace of the flashes, to check them against the game's strikes.
    {
      static bool s_flashOn = false;
      static uint32_t s_flashLogs = 0;
      const numos::EmittedLight& flash = outputs.lights[numos::FrameOutputs::kLightningLight];
      if (flash.active && !s_flashOn && s_flashLogs < 16) {
        ++s_flashLogs;
        Logger::info(str::format("[NUMOS] Lightning flash at (", flash.position.x, ", ", flash.position.y, ", ",
                                 flash.position.z, ")."));
      }
      s_flashOn = flash.active;
    }

    for (uint32_t i = 0; i < std::size(m_impl->lights); ++i) {
      const numos::EmittedLight& emitted = outputs.lights[i];
      RtLight*& slot = m_impl->lights[i];
      const Vector3 radiance(std::max(emitted.radiance.x * invScale, 0.0f), std::max(emitted.radiance.y * invScale, 0.0f),
                             std::max(emitted.radiance.z * invScale, 0.0f));

      std::optional<RtLight> light;
      if (emitted.active) {
        if (emitted.type == numos::EmittedLight::Type::Distant) {
          if (auto distant = RtDistantLight::tryCreate(toRemix(emitted.direction),
                                                       std::max(emitted.halfAngle, kMinDistantHalfAngle), radiance)) {
            light.emplace(*distant);
          }
        } else {
          if (auto sphere = RtSphereLight::tryCreate(toRemix(emitted.position), radiance, emitted.radius, RtLightShaping())) {
            light.emplace(*sphere);
          }
        }
      }

      if (!light) {
        if (slot != nullptr) {
          slot->markForGarbageCollection();
          slot = nullptr;
        }
        continue;
      }

      light->isDynamic = true;
      light->isSkyProviderLight = true;  // physical: not scaled by the host calibration
      light->atmosphereCloudShadowed = emitted.cloudShadowed;
      if (slot == nullptr) {
        slot = lightManager.createExternallyTrackedLight(*light);
      } else {
        lightManager.updateExternallyTrackedLight(slot, *light);
      }
    }
  }

  void RtxNumos::dispatchPostDepth(RtxContext& ctx, const Resources::RaytracingOutput& rtOutput) {
    if (!m_rendering) {
      return;
    }
    const numos::GpuHandle linearViewZ = m_impl->gpu.setExternalView(kLinearViewZView, rtOutput.m_primaryLinearViewZ.view);
    m_impl->gpu.setCloudProbeScene(&ctx.getSceneManager());
    // The gobos of this frame's shaped lights, before the haze reads them.
    bakeShapingAtlas(ctx, rtOutput);
    m_impl->renderer.dispatchPostDepth(m_impl->gpu, linearViewZ, m_missLinearViewZ);
    m_postDepthDone = true;
    // NUMOS republishes its args after the cloud pass (whether it ran, its history state): the
    // composite reads those. Same partial, in-place write as in beginFrame.
    m_impl->uploadAtmosphereArgs(ctx, m_argsBuffer);
    m_impl->gpu.endFrame();
  }

  void RtxNumos::bindCommonResources(RtxContext& ctx) {
    const numos::FrameOutputs* o = outputs();
    Resources& resources = ctx.getResourceManager();
    const Rc<DxvkSampler> fallbackSampler =
      resources.getSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    auto view = [&](numos::GpuHandle h) { return o ? m_impl->gpu.view(h) : Rc<DxvkImageView>(); };
    auto sampler = [&](numos::GpuHandle h) {
      Rc<DxvkSampler> s = o ? m_impl->gpu.sampler(h) : Rc<DxvkSampler>();
      return s != nullptr ? s : fallbackSampler;
    };
    auto buffer = [&](numos::GpuHandle h) {
      Rc<DxvkBuffer> b = o ? m_impl->gpu.buffer(h) : Rc<DxvkBuffer>();
      return b != nullptr ? DxvkBufferSlice(b) : DxvkBufferSlice();
    };

    ctx.bindResourceBuffer(BINDING_SKY_ARGS, DxvkBufferSlice(m_argsBuffer, 0, sizeof(numos::AtmosphereArgs)));
    ctx.bindResourceView(BINDING_ATMOSPHERE_TRANSMITTANCE_LUT, view(o ? o->transmittanceLut : 0), nullptr);
    ctx.bindResourceView(BINDING_ATMOSPHERE_MULTISCATTERING_LUT, view(o ? o->multiscatteringLut : 0), nullptr);
    ctx.bindResourceView(BINDING_ATMOSPHERE_SKY_VIEW_LUT, view(o ? o->skyViewLut : 0), nullptr);
    ctx.bindResourceSampler(BINDING_ATMOSPHERE_SKY_VIEW_SAMPLER, sampler(o ? o->skyViewSampler : 0));
    ctx.bindResourceView(BINDING_ATMOSPHERE_CLOUD_SKY_TRANSMITTANCE_LUT, view(o ? o->cloudSkyTransmittanceLut : 0), nullptr);
    ctx.bindResourceView(BINDING_ATMOSPHERE_CLOUD_SHADOW_MAP, view(o ? o->cloudShadowMap : 0), nullptr);
    ctx.bindResourceSampler(BINDING_ATMOSPHERE_CLOUD_NOISE_SAMPLER, sampler(o ? o->cloudNoiseSampler : 0));
    ctx.bindResourceView(BINDING_ATMOSPHERE_CLOUD_SECONDARY_LUT, view(o ? o->cloudSecondaryLut : 0), nullptr);
    ctx.bindResourceBuffer(BINDING_NIGHT_SKY_STAR_CELLS, buffer(o ? o->nightSkyStarCells : 0));
    ctx.bindResourceBuffer(BINDING_NIGHT_SKY_STARS, buffer(o ? o->nightSkyStars : 0));
    ctx.bindResourceBuffer(BINDING_NIGHT_SKY_MILKY_WAY, buffer(o ? o->nightSkyMilkyWay : 0));
    ctx.bindResourceView(BINDING_NIGHT_SKY_STARLIGHT_LOW, view(o ? o->nightSkyStarlightLow : 0), nullptr);
    ctx.bindResourceView(BINDING_NIGHT_SKY_MOON, view(o ? o->nightSkyMoon : 0), nullptr);
  }

  void RtxNumos::updateGameMoonAimTarget(bool gameSkyRasterized, bool numosSkyDisks, bool domeOverride) {
    Impl::MoonAimTarget target;
    const auto* frame = outputs();
    const auto& settings = m_impl->renderer.settings();
    if (!domeOverride && !numosSkyDisks && gameSkyRasterized) {
      target.kind = Impl::MoonAimKind::GameSky;
    } else if (!domeOverride && numosSkyDisks && frame && settings.moons[0].enabled) {
      const auto& args = frame->args;
      const auto slot = settings.realMoonEnabled ? 1u : 0u;
      const auto& moon = args.moons[slot];
      const float eyeRadius = args.planetRadius + std::max(args.cameraAltitudeKm, 0.0f);
      const float radiusRatio = args.planetRadius / eyeRadius;
      const float horizonMu = -std::sqrt(std::max(1.0f - radiusRatio * radiusRatio, 0.0f));
      if (moon.enabled && moon.direction.y > horizonMu) {
        // The inverse mapping used by atmosphereYUpToWorld.
        const float up = args.flipUpAxis ? -moon.direction.y : moon.direction.y;
        target.kind = Impl::MoonAimKind::Numos;
        target.direction = args.isZUp
          ? Vector3(moon.direction.x, moon.direction.z, up)
          : Vector3(moon.direction.x, up, moon.direction.z);
      }
    }
    std::lock_guard<std::mutex> lock{ m_impl->moonAimTargetMutex };
    m_impl->moonAimTarget = target;
  }

  std::string RtxNumos::gameMoonAimTarget() const {
    Impl::MoonAimTarget target;
    {
      std::lock_guard<std::mutex> lock{ m_impl->moonAimTargetMutex };
      target = m_impl->moonAimTarget;
    }
    if (target.kind == Impl::MoonAimKind::GameSky)
      return "game-sky";
    if (target.kind == Impl::MoonAimKind::None)
      return "none";

    std::string result = "numos";
    for (const float component : { target.direction.x, target.direction.y, target.direction.z }) {
      char buffer[32];
      const auto encoded = std::to_chars(buffer, buffer + sizeof(buffer), component);
      if (encoded.ec != std::errc{})
        return "none";
      result += ' ';
      result.append(buffer, encoded.ptr);
    }
    return result;
  }

  void RtxNumos::bindCompositeResources(RtxContext& ctx, uint32_t& skyProviderActive, float& skyWorldUnitsPerKm,
                                        float& skyRadianceScale, uint32_t& skyHostSkyOverride,
                                        uint32_t& skyCloudsValid) {
    const numos::FrameOutputs* o = outputs();
    skyProviderActive = 0u;
    if (o) {
      skyProviderActive = m_impl->cloudsOnly ? NumosRasterizedSky::kCloudsOnly : NumosRasterizedSky::kFullSky;
    }
    skyWorldUnitsPerKm = o ? o->args.worldUnitsPerKm : 1000.0f * RtxOptions::getMeterToWorldUnitScale();
    // The composite takes the pre-exposed (x P) image into NUMOS's scale (x R) and back.
    skyRadianceScale = (o && o->radianceScale > 0.0f ? o->radianceScale : 1.0f) * PreExposure::inverse();
    skyHostSkyOverride = m_hostSkyOverride ? 1u : 0u;

    Resources& resources = ctx.getResourceManager();
    const Rc<DxvkSampler> fallbackSampler =
      resources.getSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    NumosGpu& gpu = m_impl->gpu;
    auto view = [&](numos::GpuHandle h) { return o ? gpu.view(h) : Rc<DxvkImageView>(); };
    auto sampler = [&](numos::GpuHandle h) {
      Rc<DxvkSampler> s = o ? gpu.sampler(h) : Rc<DxvkSampler>();
      return s != nullptr ? s : fallbackSampler;
    };
    auto buffer = [&](numos::GpuHandle h) {
      Rc<DxvkBuffer> b = o ? gpu.buffer(h) : Rc<DxvkBuffer>();
      return b != nullptr ? DxvkBufferSlice(b) : DxvkBufferSlice();
    };

    ctx.bindResourceBuffer(COMPOSITE_SKY_ARGS, DxvkBufferSlice(m_argsBuffer, 0, sizeof(numos::AtmosphereArgs)));
    const Rc<DxvkImageView> cloudRender = view(o ? o->cloudRender : 0);
    const Rc<DxvkImageView> cloudDepth = view(o ? o->cloudDepth : 0);
    skyCloudsValid = (m_postDepthDone && o && o->args.cloudRenderRTEnable != 0u && cloudRender != nullptr &&
                      cloudDepth != nullptr) ? 1u : 0u;
    ctx.bindResourceView(COMPOSITE_SKY_CLOUD_RENDER_INPUT, cloudRender, nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_CLOUD_DEPTH_INPUT, cloudDepth, nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_AP_NEAR_SCATTER_INPUT, view(o ? o->apNearScatter : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_AP_FAR_SCATTER_INPUT, view(o ? o->apFarScatter : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_AP_FAR_TRANSMITTANCE_INPUT, view(o ? o->apFarTransmittance : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_AP_FROXEL_AUX_INPUT, view(o ? o->apFroxelAux : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_AP_TILE_DEPTH_INPUT, view(o ? o->apTileDepth : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_HAZE_REFERENCE_INPUT, view(o ? o->hazeReference : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_HAZE_SHAPING_ATLAS_INPUT, view(o ? o->hazeShapingAtlas : 0), nullptr);
    ctx.bindResourceSampler(COMPOSITE_SKY_HAZE_SHAPING_SAMPLER, sampler(o ? o->hazeShapingSampler : 0));
    ctx.bindResourceView(COMPOSITE_SKY_HAZE_FAR_SUN_INPUT, view(o ? o->hazeFarSun : 0), nullptr);
    ctx.bindResourceBuffer(COMPOSITE_SKY_AP_LIGHTS_INPUT, buffer(o ? o->apLights : 0));
    ctx.bindResourceBuffer(COMPOSITE_SKY_AP_LIGHT_CLUSTERS_INPUT, buffer(o ? o->apLightClusters : 0));
    ctx.bindResourceSampler(COMPOSITE_SKY_AP_SAMPLER, sampler(o ? o->linearClampSampler : 0));
    ctx.bindResourceView(COMPOSITE_SKY_TRANSMITTANCE_LUT_INPUT, view(o ? o->transmittanceLut : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_MULTISCATTERING_LUT_INPUT, view(o ? o->multiscatteringLut : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_SKY_VIEW_LUT_INPUT, view(o ? o->skyViewLut : 0), nullptr);
    ctx.bindResourceSampler(COMPOSITE_SKY_SKY_VIEW_SAMPLER, sampler(o ? o->skyViewSampler : 0));
    ctx.bindResourceView(COMPOSITE_SKY_CLOUD_SKY_TRANSMITTANCE_LUT_INPUT, view(o ? o->cloudSkyTransmittanceLut : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_CLOUD_SHADOW_MAP_INPUT, view(o ? o->cloudShadowMap : 0), nullptr);
    ctx.bindResourceSampler(COMPOSITE_SKY_CLOUD_NOISE_SAMPLER, sampler(o ? o->cloudNoiseSampler : 0));
    ctx.bindResourceView(COMPOSITE_SKY_CLOUD_SECONDARY_LUT_INPUT, view(o ? o->cloudSecondaryLut : 0), nullptr);
    ctx.bindResourceBuffer(COMPOSITE_SKY_NIGHT_SKY_STAR_CELLS_INPUT, buffer(o ? o->nightSkyStarCells : 0));
    ctx.bindResourceBuffer(COMPOSITE_SKY_NIGHT_SKY_STARS_INPUT, buffer(o ? o->nightSkyStars : 0));
    ctx.bindResourceBuffer(COMPOSITE_SKY_NIGHT_SKY_MILKY_WAY_INPUT, buffer(o ? o->nightSkyMilkyWay : 0));
    ctx.bindResourceView(COMPOSITE_SKY_NIGHT_SKY_STARLIGHT_LOW_INPUT, view(o ? o->nightSkyStarlightLow : 0), nullptr);
    ctx.bindResourceView(COMPOSITE_SKY_NIGHT_SKY_MOON_INPUT, view(o ? o->nightSkyMoon : 0), nullptr);
  }

  bool RtxNumos::bindDepthRibbonCloudViews(RtxContext& ctx, uint32_t cloudRenderSlot, uint32_t cloudDepthSlot,
                                           float& invWorldUnitsPerKm) const {
    const numos::FrameOutputs* o = outputs();
    NumosGpu& gpu = m_impl->gpu;
    const Rc<DxvkImageView> cloudRender = o ? gpu.view(o->cloudRender) : Rc<DxvkImageView>();
    const Rc<DxvkImageView> cloudDepth = o ? gpu.view(o->cloudDepth) : Rc<DxvkImageView>();
    const bool valid = !m_hostSkyOverride && m_postDepthDone && o != nullptr &&
                       o->args.cloudRenderRTEnable != 0u && o->args.worldUnitsPerKm > 0.0f &&
                       cloudRender != nullptr && cloudDepth != nullptr;
    ctx.bindResourceView(cloudRenderSlot, valid ? cloudRender : Rc<DxvkImageView>(), nullptr);
    ctx.bindResourceView(cloudDepthSlot, valid ? cloudDepth : Rc<DxvkImageView>(), nullptr);
    invWorldUnitsPerKm = valid ? (1.0f / o->args.worldUnitsPerKm) : 0.0f;
    return valid;
  }

}
