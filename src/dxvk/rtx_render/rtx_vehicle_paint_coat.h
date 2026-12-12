#pragma once

#include <algorithm>
#include <cstdint>

#include "rtx_option.h"
#include "rtx_materials.h"
#include "../../util/log/log.h"

namespace dxvk {

  // Reserved high bits inside D3DRS_WET_TAG (renderstate 210) identifying vehicle primary and
  // secondary car-paint materials detected by the game plugin (CVehicleModelInfo editable lists).
  // Kept outside bits 0..11 (GPU wetness strength/road flags), bit 20 (global wet strength flag),
  // and bits 24..31 (wetness surfaceClass 1..3), so rain/wetness behavior is untouched and older
  // runtimes safely ignore these bits.
  constexpr uint32_t kWetTagVehiclePaintPrimaryBit   = 0x00010000u;
  constexpr uint32_t kWetTagVehiclePaintSecondaryBit = 0x00020000u;
  constexpr uint32_t kWetTagVehiclePaintMask         = kWetTagVehiclePaintPrimaryBit | kWetTagVehiclePaintSecondaryBit;

  struct VehiclePaintCoatOptions {
    friend class ImGUI;

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", bool, enabled, true,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Automatically apply physical clear coat (and OpenPBR coat when enabled) to opaque vehicle "
      "draw calls tagged as primary or secondary car paint via renderstate 210 bits 16..17.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", bool, applyToSecondary, true,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Also apply automatic clear coat to secondary vehicle paint materials (renderstate 210 bit 17).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", bool, overrideAuthoredCoat, false,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "When false (default), preserve clear_coat_weight already authored in USD for a vehicle paint material.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, weight, 1.0f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Clear coat coverage weight (0 to 1) for tagged vehicle paint.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, roughness, 0.025f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Perceptual roughness of the automotive clear coat layer (typical urethane lacquer: 0.015 to 0.05).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", bool, useOpenPbr, true,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Opt tagged vehicle paint into OpenPBR coat (bsdf_model = 1, coat IOR, coat darkening, and "
      "roughness ramp for textured atlases). Active when rtx.opaqueMaterial.energyConservingBsdf.mode is OptIn or All.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, ior, 1.55f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Index of refraction for the OpenPBR automotive clear coat layer (typical urethane clear coat: 1.50 to 1.60).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, darkening, 0.45f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "OpenPBR coat darkening (0 to 1). Deepens saturated base paint color under the clear lacquer.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, baseRoughnessMin, 0.22f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Minimum constant base-paint roughness for coated vehicle paint materials without a roughness map. "
      "Lifts mirror-roughness (0.0) pre-clearcoat workarounds so a glossy clear coat sits visibly over "
      "a satin/metallic base coat. Set to 0 to disable.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, legacyBaseRoughness, 0.28f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Base-paint perceptual roughness for unreplaced legacy vehicle paint (untextured car bodies / unauthored "
      "add-on vehicles) instead of inheriting the world legacy roughness constant.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, legacyBaseMetallic, 0.25f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Base-paint metallic factor for unreplaced legacy vehicle paint (0 = solid lacquer, 0.2..0.4 = metallic flake).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, roughnessRampMin, 0.55f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Lower bound of the OpenPBR coat roughness ramp applied to vehicle paint materials that have a "
      "roughness texture (full clear coat at or below this base roughness).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, roughnessRampMax, 0.85f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Upper bound of the OpenPBR coat roughness ramp applied to vehicle paint materials that have a "
      "roughness texture (matte rubber trim/plastic/rust at or above this base roughness receives no coat).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, pearlescentWeight, 0.0f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Optional grazing-angle pearlescent flip weight (0 = off).");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", Vector3, pearlescentColor, Vector3(0.85f, 0.92f, 1.0f),
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Optional gamma-encoded pearlescent grazing tint color.");

    RTX_OPTION_FLAG("rtx.opaqueMaterial.vehiclePaintCoat", float, pearlescentExponent, 3.0f,
      RtxOptionFlags::InvalidatesDrawcallTranslation,
      "Falloff exponent (0.1 to 32) for optional pearlescent grazing tint.");
  };

  inline bool shouldApplyVehiclePaintCoat(const uint32_t wetnessTag,
                                          const bool isWorldSpaceUI,
                                          const RtSurface::AlphaState& alphaState,
                                          const MaterialData& materialData) {
    if (!VehiclePaintCoatOptions::enabled()) {
      return false;
    }
    if (VehiclePaintCoatOptions::weight() <= 0.f) {
      return false;
    }
    const bool isPrimary = (wetnessTag & kWetTagVehiclePaintPrimaryBit) != 0u;
    const bool isSecondary = (wetnessTag & kWetTagVehiclePaintSecondaryBit) != 0u;
    if (!isPrimary && !(isSecondary && VehiclePaintCoatOptions::applyToSecondary())) {
      return false;
    }
    if (materialData.getType() != MaterialDataType::Opaque) {
      return false;
    }
    if (isWorldSpaceUI ||
        alphaState.isDecal ||
        alphaState.isParticle ||
        alphaState.emissiveBlend ||
        !alphaState.isBlendingDisabled) {
      return false;
    }

    const OpaqueMaterialData& opaque = materialData.getOpaqueMaterialData();
    if (opaque.getEnableEmission() && opaque.getEmissiveIntensity() > 0.f) {
      return false;
    }
    if (!VehiclePaintCoatOptions::overrideAuthoredCoat() && opaque.getLayers().hasClearCoat()) {
      return false;
    }
    return true;
  }

  inline void applyVehiclePaintCoat(MaterialData& materialData, const uint32_t wetnessTag) {
    OpaqueMaterialData& opaque = materialData.getOpaqueMaterialData();

    OpaqueMaterialLayers layers = opaque.getLayers();
    layers.clearCoatWeight = std::clamp(VehiclePaintCoatOptions::weight(), 0.f, 1.f);
    layers.clearCoatRoughness = std::clamp(VehiclePaintCoatOptions::roughness(), 0.f, 1.f);
    if (!layers.hasPearlescent() && VehiclePaintCoatOptions::pearlescentWeight() > 0.f) {
      layers.pearlescentWeight = std::clamp(VehiclePaintCoatOptions::pearlescentWeight(), 0.f, 1.f);
      layers.pearlescentColor = VehiclePaintCoatOptions::pearlescentColor();
      layers.pearlescentExponent = std::clamp(VehiclePaintCoatOptions::pearlescentExponent(), 0.1f, 32.f);
    }
    layers.sanitize();
    opaque.setLayers(layers);

    const bool hasRoughnessTex = opaque.getRoughnessTexture().isValid();
    const bool hasMetallicTex = opaque.getMetallicTexture().isValid();
    if (materialData.usesLegacyDefaults()) {
      if (!hasRoughnessTex) {
        opaque.setRoughnessConstant(std::clamp(VehiclePaintCoatOptions::legacyBaseRoughness(), 0.f, 1.f));
      }
      if (!hasMetallicTex) {
        opaque.setMetallicConstant(std::clamp(VehiclePaintCoatOptions::legacyBaseMetallic(), 0.f, 1.f));
      }
    } else if (!hasRoughnessTex) {
      const float minBaseRoughness = std::clamp(VehiclePaintCoatOptions::baseRoughnessMin(), 0.f, 1.f);
      if (minBaseRoughness > 0.f && opaque.getRoughnessConstant() < minBaseRoughness) {
        opaque.setRoughnessConstant(minBaseRoughness);
      }
    }

    if (VehiclePaintCoatOptions::useOpenPbr()) {
      opaque.setBsdfModel(1);
      opaque.setCoatIor(std::clamp(VehiclePaintCoatOptions::ior(), 1.f, 3.f));
      opaque.setCoatDarkening(std::clamp(VehiclePaintCoatOptions::darkening(), 0.f, 1.f));

      if (hasRoughnessTex && opaque.getCoatRoughnessRampMin() >= opaque.getCoatRoughnessRampMax()) {
        const float rampMin = std::clamp(VehiclePaintCoatOptions::roughnessRampMin(), 0.f, 1.f);
        const float rampMax = std::clamp(VehiclePaintCoatOptions::roughnessRampMax(), 0.f, 1.f);
        if (rampMin < rampMax) {
          opaque.setCoatRoughnessRampMin(rampMin);
          opaque.setCoatRoughnessRampMax(rampMax);
        }
      }
    }

    ONCE(Logger::info(str::format(
      "[VehiclePaintCoat] Applied runtime clear coat (tag=0x", std::hex, wetnessTag, std::dec,
      ", legacy=", materialData.usesLegacyDefaults() ? 1 : 0,
      ", roughTex=", hasRoughnessTex ? 1 : 0,
      ", weight=", layers.clearCoatWeight,
      ", coatRough=", layers.clearCoatRoughness,
      ", baseRough=", opaque.getRoughnessConstant(),
      ", openPbr=", VehiclePaintCoatOptions::useOpenPbr() ? 1 : 0, ")")));
  }

} // namespace dxvk
