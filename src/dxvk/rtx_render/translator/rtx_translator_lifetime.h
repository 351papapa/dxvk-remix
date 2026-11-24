/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

// How long an object the game stopped drawing stays alive. Shared by the draw-call tracker (replacement instances),
// the scene's transient lane (DrawInstance), the game lights and the frontends (src/frontends/translator/lifetime.h),
// so all of them age objects out the same way.

#include <algorithm>
#include <cmath>

#include "../rtx_options.h"
#include "../rtx_scene_types.h"

namespace dxvk {
  class RtCamera;

  namespace translator {

    // Frustum check for an AABB in the space defined by objectToWorld.
    bool aabbIntersectsFrustum(RtCamera& camera, const AxisAlignedBoundingBox& aabb, const Matrix4& objectToWorld);

    // What the policy needs to know about an object that was not drawn this frame.
    struct UnseenObject {
      uint32_t frameLastSeen = 0;
      uint32_t frameCreated = 0;
      uint32_t categories = 0;          // raw InstanceCategories
      bool skinned = false;
      bool wasMovingWhenLastSeen = false;
      const AxisAlignedBoundingBox* geometryBounds = nullptr;  // object space, or null / invalid
      const AxisAlignedBoundingBox* lightBounds = nullptr;     // object space, or null / invalid
      const Matrix4* objectToWorld = nullptr;
      float maxSeenDistanceSqr = -1.0f;
    };

    // Per-collection inputs, read once.
    struct LifetimeFrame {
      // Tests an object-space box against the camera frustum. frustumSource is passed as its first argument.
      using FrustumTest = bool (*)(void* frustumSource, const AxisAlignedBoundingBox& bounds, const Matrix4& objectToWorld);
      FrustumTest intersectsFrustum = nullptr;
      void* frustumSource = nullptr;
      uint32_t currentFrame = 0;
      uint32_t framesToKeepObjects = 0;
      uint32_t framesToKeepLights = 0;
      bool objectAntiCulling = false;
      bool lightAntiCulling = false;
      bool forceCollect = false;        // too many objects kept: anti-culling off for this collection
      bool antiCullingSupported = false;
      Vector3 cameraPosition = Vector3(0.0f);
      float adaptiveRetentionScaleSqr = 0.0f;
      float adaptiveRetentionNearSqr = 0.0f;
      // The last camera cut that kept the scene (SceneManager::m_lastKeptCutFrame; ~0u = none). Set by the caller.
      uint32_t keptCutFrame = ~0u;

      // Last drawn before a camera cut that kept the scene: the view it belonged to is gone (a level change, a cutscene
      // camera), so nothing may keep it alive, as the clear the cut used to make would not have.
      bool seenBeforeKeptCut(uint32_t frameLastSeen) const {
        return keptCutFrame != ~0u && frameLastSeen < keptCutFrame;
      }

      bool inFrustum(const AxisAlignedBoundingBox& bounds, const Matrix4& objectToWorld) const {
        return intersectsFrustum(frustumSource, bounds, objectToWorld);
      }

      void observeDrawDistance(const AxisAlignedBoundingBox& bounds, const Matrix4& objectToWorld,
                               float& maxSeenDistanceSqr) const {
        if (bounds.isValid()) {
          const float distanceSqr = lengthSqr(bounds.getTransformedCentroid(objectToWorld) - cameraPosition);
          if (std::isfinite(distanceSqr)) {
            maxSeenDistanceSqr = std::max(maxSeenDistanceSqr, distanceSqr);
          }
        }
      }

      bool withinRetentionDistance(const UnseenObject& object) const {
        if (!adaptiveRetentionScaleSqr || object.maxSeenDistanceSqr < 0.0f) {
          return true;
        }
        const auto& bounds = *object.geometryBounds;
        const auto& transform = *object.objectToWorld;
        const Vector3 delta = abs(bounds.getTransformedCentroid(transform) - cameraPosition);
        const float limitSqr = std::max(adaptiveRetentionNearSqr, object.maxSeenDistanceSqr * adaptiveRetentionScaleSqr);
        if (lengthSqr(delta) <= limitSqr) {
          return true;
        }

        // An enclosing world-aligned box ensures that large meshes can survive close to an edge.
        const Vector3 half = (bounds.maxPos - bounds.minPos) * 0.5f;
        const Vector3 extent = abs(transform[0].xyz()) * half.x
          + abs(transform[1].xyz()) * half.y + abs(transform[2].xyz()) * half.z;
        const float nearestSqr = lengthSqr(max(delta - extent, Vector3(0.0f)));
        return !std::isfinite(nearestSqr) || nearestSqr <= limitSqr;
      }

      // The backend's form, with its camera.
      static LifetimeFrame read(RtCamera& camera, bool antiCullingSupported, bool forceCollect);

      // The option-driven inputs. The caller sets the frustum test, the camera state and the frame.
      static LifetimeFrame fromOptions(bool forceCollect) {
        LifetimeFrame frame;
        frame.framesToKeepObjects = RtxOptions::numFramesToKeepInstances();
        frame.framesToKeepLights = RtxOptions::AntiCulling::Light::numFramesToExtendLightLifetime();
        frame.objectAntiCulling = RtxOptions::AntiCulling::isObjectAntiCullingEnabled();
        const float configuredScale = RtxOptions::AntiCulling::Object::adaptiveRetentionScale();
        if (frame.objectAntiCulling && configuredScale > 0.0f) {
          const float scale = std::clamp(configuredScale, 1.25f, 8.0f);
          const float nearDistance = 300.0f * RtxOptions::getMeterToWorldUnitScale();
          frame.adaptiveRetentionScaleSqr = scale * scale;
          frame.adaptiveRetentionNearSqr = nearDistance * nearDistance;
        }
        frame.lightAntiCulling = RtxOptions::AntiCulling::isLightAntiCullingEnabled();
        frame.forceCollect = forceCollect;
        return frame;
      }
    };

    class LifetimePolicy {
    public:
      static bool adaptiveMeshCategory(uint32_t categoryFlags) {
        const CategoryFlags categories(categoryFlags);
        return !categories.test(InstanceCategories::IgnoreAntiCulling)
          && !categories.test(InstanceCategories::Sky)
          && !categories.test(InstanceCategories::WorldMatte)
          && !categories.test(InstanceCategories::Terrain);
      }

      static bool isStale(const UnseenObject& object, const LifetimeFrame& frame) {
        return object.frameLastSeen + frame.framesToKeepObjects <= frame.currentFrame;
      }

      // For a stale object: true = keep it (anti-culling), false = collect it.
      static bool keepUnseen(const UnseenObject& object, const LifetimeFrame& frame) {
        const bool hasLights = object.lightBounds != nullptr && object.lightBounds->isValid();
        const bool hasMeshes = object.geometryBounds != nullptr && object.geometryBounds->isValid();

        // Only anti-cull objects that have been matched at least once after creation.
        const bool isStable = object.frameLastSeen > object.frameCreated;
        if (!isStable || frame.seenBeforeKeptCut(object.frameLastSeen)) {
          return false;
        }

        // Skinned and player model objects are always collected when stale (anti-culling them freezes poses), as are
        // objects tagged IgnoreAntiCulling and objects that were moving when last seen (they would freeze mid-motion).
        const CategoryFlags categories(object.categories);
        const bool exempt =
          object.skinned ||
          categories.test(InstanceCategories::ThirdPersonPlayerModel) ||
          categories.test(InstanceCategories::IgnoreAntiCulling) ||
          object.wasMovingWhenLastSeen;
        if (exempt || frame.forceCollect || !frame.antiCullingSupported) {
          return false;
        }

        // Object anti-culling: keep objects outside the camera frustum (the game's own culling may differ from ours);
        // an object clearly in view that the game stopped drawing had a reason (destruction, LOD swap).
        if (frame.objectAntiCulling && hasMeshes && (hasLights || frame.withinRetentionDistance(object)) &&
            !frame.inFrustum(*object.geometryBounds, *object.objectToWorld)) {
          return true;
        }

        // Light anti-culling for mesh replacement lights: outside the frustum, within the extended lifetime.
        if (frame.lightAntiCulling && hasLights &&
            object.frameLastSeen + frame.framesToKeepLights > frame.currentFrame) {
          return !frame.inFrustum(*object.lightBounds, *object.objectToWorld);
        }
        return false;
      }
    };

  } // namespace translator
} // namespace dxvk
