// The fork_hooks functions of LightManager's external-light and persistent-light paths (see rtx_fork_hooks.h).
// They access LightManager's private members, so LightManager names them friends (rtx_light_manager.h).

#include "rtx_fork_hooks.h"

#include <cstring>

#include "rtx_light_manager.h"   // LightManager (full definition for friend access)
#include "rtx_lights.h"          // RtLight, kInvalidExternallyTrackedLightId
#include "rtx_options.h"         // RtxOptions::getNumFramesToPutLightsToSleep
#include "rtx_types.h"           // ReplacementInstance, PrimInstance

namespace dxvk {

  // Compares every member that copyFrom takes from the new light, except those that updateLightStaticSleep keeps or
  // restamps (the buffer index, stable identity, frame and static count) and the per-frame state that is resolved again
  // before the lights are written (the gobo texture state and the frustum flag).
  bool RtLight::isUnchangedBy(const RtLight& newLight) const {
    if (m_type != newLight.m_type || isDynamic != newLight.isDynamic || isSkyProviderLight != newLight.isSkyProviderLight ||
        ignoreViewModel != newLight.ignoreViewModel || atmosphereCloudShadowed != newLight.atmosphereCloudShadowed ||
        m_cachedInitialHash != newLight.m_cachedInitialHash || m_isMarkedForGarbageCollection != newLight.m_isMarkedForGarbageCollection ||
        m_anticullingType != newLight.m_anticullingType) {
      return false;
    }

    // Note: A gobo is immutable, so the same gobo object means the same gobo.
    if (m_gobo != newLight.m_gobo || std::memcmp(&m_goboUp, &newLight.m_goboUp, sizeof(m_goboUp)) != 0) {
      return false;
    }

    const auto same = [](const auto& a, const auto& b) {
      return std::memcmp(&a, &b, sizeof(a)) == 0;
    };

    switch (m_anticullingType) {
    case RtLightAntiCullingType::GameLight:
      if (!same(m_originalPosition, newLight.m_originalPosition) || !same(m_originalLightRadius, newLight.m_originalLightRadius)) {
        return false;
      }
      break;
    case RtLightAntiCullingType::MeshReplacement:
      if (!same(m_originalMeshTransform, newLight.m_originalMeshTransform) || !same(m_originalMeshBoundingBox, newLight.m_originalMeshBoundingBox)) {
        return false;
      }
      break;
    case RtLightAntiCullingType::Ignore:
      break;
    }

    // Note: The typed lights are compared member by member, as their padding is not initialized.
    // A distant light's orientation and half angle sine and cosine follow from its direction and half angle.
    const auto sameShaping = [&same](const RtLightShaping& a, const RtLightShaping& b) {
      return a.getEnabled() == b.getEnabled() && same(a.getDirection(), b.getDirection()) && same(a.getCosConeAngle(), b.getCosConeAngle()) &&
        same(a.getConeSoftness(), b.getConeSoftness()) && same(a.getFocusExponent(), b.getFocusExponent());
    };

    switch (m_type) {
    case RtLightType::Sphere:
    {
      const RtSphereLight& a = m_sphereLight;
      const RtSphereLight& b = newLight.m_sphereLight;
      return a.getHash() == b.getHash() && same(a.getPosition(), b.getPosition()) && same(a.getRadiance(), b.getRadiance()) &&
        same(a.getRadius(), b.getRadius()) && sameShaping(a.getShaping(), b.getShaping()) &&
        same(a.getVolumetricRadianceScale(), b.getVolumetricRadianceScale());
    }
    case RtLightType::Rect:
    {
      const RtRectLight& a = m_rectLight;
      const RtRectLight& b = newLight.m_rectLight;
      return a.getHash() == b.getHash() && same(a.getPosition(), b.getPosition()) && same(a.getDimensions(), b.getDimensions()) &&
        same(a.getXAxis(), b.getXAxis()) && same(a.getYAxis(), b.getYAxis()) && same(a.getDirection(), b.getDirection()) &&
        same(a.getRadiance(), b.getRadiance()) && sameShaping(a.getShaping(), b.getShaping()) &&
        same(a.getVolumetricRadianceScale(), b.getVolumetricRadianceScale());
    }
    case RtLightType::Disk:
    {
      const RtDiskLight& a = m_diskLight;
      const RtDiskLight& b = newLight.m_diskLight;
      return a.getHash() == b.getHash() && same(a.getPosition(), b.getPosition()) && same(a.getHalfDimensions(), b.getHalfDimensions()) &&
        same(a.getXAxis(), b.getXAxis()) && same(a.getYAxis(), b.getYAxis()) && same(a.getDirection(), b.getDirection()) &&
        same(a.getRadiance(), b.getRadiance()) && sameShaping(a.getShaping(), b.getShaping()) &&
        same(a.getVolumetricRadianceScale(), b.getVolumetricRadianceScale());
    }
    case RtLightType::Cylinder:
    {
      const RtCylinderLight& a = m_cylinderLight;
      const RtCylinderLight& b = newLight.m_cylinderLight;
      return a.getHash() == b.getHash() && same(a.getPosition(), b.getPosition()) && same(a.getRadius(), b.getRadius()) &&
        same(a.getAxis(), b.getAxis()) && same(a.getAxisLength(), b.getAxisLength()) && same(a.getRadiance(), b.getRadiance()) &&
        same(a.getVolumetricRadianceScale(), b.getVolumetricRadianceScale());
    }
    case RtLightType::Distant:
    {
      const RtDistantLight& a = m_distantLight;
      const RtDistantLight& b = newLight.m_distantLight;
      return a.getHash() == b.getHash() && same(a.getDirection(), b.getDirection()) && same(a.getHalfAngle(), b.getHalfAngle()) &&
        same(a.getRadiance(), b.getRadiance()) && same(a.getVolumetricRadianceScale(), b.getVolumetricRadianceScale());
    }
    }

    return false;
  }

namespace fork_hooks {

  // Applies external-light commands before linearization, preserving each handle's lifetime.
  void flushPendingLightMutations(LightManager& mgr) {
    auto eraseAnalytic = [&mgr](remixapi_LightHandle handle) {
      auto found = mgr.m_externalLights.find(handle);
      if (found != mgr.m_externalLights.end()) {
        found->second.getPrimInstanceOwner().setReplacementInstance(
          nullptr, ReplacementInstance::kInvalidReplacementIndex,
          &found->second, PrimInstance::Type::Light);
        mgr.m_externalLights.erase(found);
      }
      mgr.m_externalActiveLightList.erase(handle);
      mgr.m_externalLightReplacements.erase(handle);
      mgr.m_externalLightAppliedGobo.erase(handle);
    };
    auto eraseDome = [&mgr](remixapi_LightHandle handle) {
      mgr.m_externalDomeLights.erase(handle);
      if (mgr.m_externalActiveDomeLight == handle) {
        mgr.m_externalActiveDomeLight = nullptr;
      }
    };
    auto activate = [&mgr](remixapi_LightHandle handle) {
      if (mgr.m_externalLights.find(handle) != mgr.m_externalLights.end()) {
        mgr.m_externalActiveLightList.insert(handle);
      } else if (mgr.m_externalDomeLights.find(handle) != mgr.m_externalDomeLights.end()
                 && mgr.m_externalActiveDomeLight == nullptr) {
        mgr.m_externalActiveDomeLight = handle;
      }
    };
    using Type = LightManager::ExternalLightMutationType;
    for (const auto& mutation : mgr.m_pendingExternalLightMutations) {
      const auto handle = mutation.handle;
      switch (mutation.type) {
      case Type::AddAnalytic: {
        eraseDome(handle);
        auto& incoming = mgr.m_pendingExternalAnalyticLights[mutation.payload];
        mgr.m_externalLightAppliedGobo.erase(handle);
        mgr.applyExternalLightGobo(handle, incoming);
        auto found = mgr.m_externalLights.find(handle);
        if (found != mgr.m_externalLights.end()) {
          auto& light = found->second;
          const uint16_t bufferIndex = light.getBufferIdx();
          const uint32_t stableIdentity = light.getStableIdentity();
          light = incoming;
          light.setBufferIdx(bufferIndex);
          light.setStableIdentity(stableIdentity);
          light.setFrameLastTouched(mgr.device()->getCurrentFrameId());
          mgr.markExternalLightChanged(handle, &light);
        } else {
          setExternalLightEmplace(mgr, handle, incoming);
          mgr.markExternalLightChanged(handle);
        }
        break;
      }
      case Type::AddDome:
        eraseAnalytic(handle);
        mgr.m_externalLightReplacements.erase(handle);
        mgr.m_externalDomeLights.insert_or_assign(handle, mgr.m_pendingExternalDomeLights[mutation.payload]);
        break;
      case Type::Remove:
        eraseAnalytic(handle);
        eraseDome(handle);
        mgr.forgetExternalLight(handle);
        mgr.m_persistentExternalLights.erase(handle);
        break;
      case Type::Activate:
        activate(handle);
        break;
      case Type::RegisterPersistent:
        if (handle) {
          mgr.m_persistentExternalLights.insert(handle);
        }
        break;
      case Type::UnregisterPersistent:
        mgr.m_persistentExternalLights.erase(handle);
        break;
      case Type::AutoInstance:
        for (auto persistent : mgr.m_persistentExternalLights) {
          activate(persistent);
        }
        break;
      }
    }
    mgr.m_pendingExternalLightMutations.clear();
    mgr.m_pendingExternalAnalyticLights.clear();
    mgr.m_pendingExternalDomeLights.clear();
    for (auto handle : mgr.m_persistentExternalLights) {
      activate(handle);
    }
  }

  // Static-sleep update shared by updateExternallyTrackedLight (indexed path) and addExternalLight (hash-map path).
  // isStaticCount counts the updates in a row that change nothing. A light that has been unchanged for
  // numFramesToPutLightsToSleep updates stops copying them, and any change wakes it and is applied.
  // Dynamic lights, and every light while suppressLightKeeping() is set, always update.
  // An update keeps the buffer index and stable identity, so the light keeps its temporal data, and keeps
  // externallyTrackedLightId unless externalId is kInvalidExternallyTrackedLightId. frameLastTouched is always stamped.
  void updateLightStaticSleep(
      RtLight* light,
      const RtLight& newLight,
      DxvkDevice* device,
      uint64_t externalId) {

    const uint16_t bufferIdx = light->getBufferIdx();
    // Upstream's light-identity table (sparse rendering) keys reservoirs on a
    // per-light stable identity that must survive a definition update.
    const uint32_t stableIdentity = light->getStableIdentity();

    if (!newLight.isDynamic && !LightManager::suppressLightKeeping()) {
      const bool isUnchanged = light->isUnchangedBy(newLight);
      const uint32_t isStaticCount = isUnchanged ? light->isStaticCount : 0;

      // A light that has not changed for N updates sleeps, and a sleeping light only advances its counter.
      if (isStaticCount < RtxOptions::getNumFramesToPutLightsToSleep()) {
        *light = newLight;
        light->setBufferIdx(bufferIdx);
        light->setStableIdentity(stableIdentity);
        if (externalId != kInvalidExternallyTrackedLightId) {
          light->setExternallyTrackedLightId(externalId);
        }
      }

      light->isStaticCount = isStaticCount + 1;
    } else {
      // Dynamic lights always update
      *light = newLight;
      light->setBufferIdx(bufferIdx);
      light->setStableIdentity(stableIdentity);
      if (externalId != kInvalidExternallyTrackedLightId) {
        light->setExternallyTrackedLightId(externalId);
      }
    }

    light->setFrameLastTouched(device->getCurrentFrameId());
  }

  // Applies a new analytical definition during the ordered mutation flush and stamps
  // frameLastTouched.
  void setExternalLightEmplace(
      LightManager& mgr,
      remixapi_LightHandle handle,
      const RtLight& rtlight) {

    auto [it, inserted] = mgr.m_externalLights.emplace(handle, rtlight);
    if (inserted) {
      it->second.setFrameLastTouched(mgr.device()->getCurrentFrameId());
    }
  }

  // Defers erasure to the ordered mutation point without invalidating live iterators.
  void disableExternalLightQueue(LightManager& mgr, remixapi_LightHandle handle) {
    mgr.m_pendingExternalLightMutations.push_back({ LightManager::ExternalLightMutationType::Remove, handle });
  }

  // Called from LightManager::registerPersistentExternalLight.
  void registerPersistentLight(LightManager& mgr, remixapi_LightHandle handle) {
    mgr.m_pendingExternalLightMutations.push_back({ LightManager::ExternalLightMutationType::RegisterPersistent, handle });
  }

  // Called from LightManager::unregisterPersistentExternalLight.
  void unregisterPersistentLight(LightManager& mgr, remixapi_LightHandle handle) {
    mgr.m_pendingExternalLightMutations.push_back({ LightManager::ExternalLightMutationType::UnregisterPersistent, handle });
  }

  // Activates the persistent set after all commands preceding this request.
  void queueAutoInstancePersistent(LightManager& mgr) {
    mgr.m_pendingExternalLightMutations.push_back({ LightManager::ExternalLightMutationType::AutoInstance, nullptr });
  }

} // namespace fork_hooks
} // namespace dxvk
