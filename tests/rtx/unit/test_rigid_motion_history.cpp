/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "../../../src/dxvk/rtx_render/rtx_options.h"
#include "../../../src/frontends/translator/instance_matcher.h"

struct remixapi_Interface;

namespace dxvk {
  Logger Logger::s_instance("test_rigid_motion_history.log");

  class RemixApiDevice;

  namespace remix_api {
    // The runtime option registry links the backend API object into this executable.
    // Its D3D9 frontend calls are outside the matcher test, so fail if reached.
    bool getD3D9SubmissionFrame(RemixApiDevice&, uint32_t&) {
      std::fputs("Unexpected D3D9 frame API call in the rigid-motion test.\n", stderr);
      std::abort();
    }

    void fillDeviceEntries(remixapi_Interface&) {
      std::fputs("Unexpected D3D9 initialization API call in the rigid-motion test.\n", stderr);
      std::abort();
    }
  }
}

namespace {
  using dxvk::RtxOptions;
  using dxvk::Vector3;
  using dxvk::translator::InstanceMatcher;
  using Query = InstanceMatcher::Query;

  constexpr float kExtent = 0.112f;
  constexpr float kToleranceSqr = 1.5f * 1.5f;

  void require(bool condition, const char* message) {
    if (!condition) {
      std::fprintf(stderr, "%s\n", message);
      std::exit(EXIT_FAILURE);
    }
  }

  struct Match {
    XXH64_hash_t key;
    Query query;
  };

  Match draw(InstanceMatcher& matcher, uint32_t frame, float position, float toleranceSqr = kToleranceSqr,
             XXH64_hash_t material = 10, XXH64_hash_t content = 20, XXH64_hash_t signature = 30) {
    Query query;
    query.content = content;
    query.material = material;
    query.maxDistanceSqr = kExtent * kExtent;
    query.staleDistanceSqr = query.maxDistanceSqr;
    query.rigidMotionToleranceSqr = toleranceSqr;
    query.shapeFirst = true;
    const XXH64_hash_t key = matcher.match(40, Vector3(position, 0.f, 0.f), signature, query, frame);
    return { key, query };
  }

  void testConsecutiveMotion() {
    InstanceMatcher matcher;
    const Match initial = draw(matcher, 1, 0.f);
    matcher.endFrame();
    const Match moved = draw(matcher, 2, 1.25f);
    require(moved.query.reused && moved.key == initial.key && moved.query.tier == Query::Tier::ContentNear &&
            moved.query.previousPosition == Vector3(0.f),
            "An unchanged rigid draw must keep its slot and prior position when moving beyond its extent.");
    matcher.endFrame();
    const Match accelerated = draw(matcher, 3, 3.25f);
    require(accelerated.query.reused && accelerated.key == initial.key &&
            accelerated.query.previousPosition == Vector3(1.25f, 0.f, 0.f),
            "Consecutive movement beyond the tolerance must continue when its previous displacement predicts it.");
    const Match repeated = draw(matcher, 3, 3.25f);
    require(!repeated.query.reused && repeated.key != initial.key,
            "A second draw in the same frame must not take a slot that was already claimed.");
  }

  void testFarMotionRejections() {
    const auto reject = [](uint32_t frame, float position, float toleranceSqr, XXH64_hash_t material,
                           XXH64_hash_t content, XXH64_hash_t signature, const char* reason) {
      InstanceMatcher matcher;
      const Match initial = draw(matcher, 1, 0.f);
      matcher.endFrame();
      const Match other = draw(matcher, frame, position, toleranceSqr, material, content, signature);
      require(!other.query.reused && other.key != initial.key, reason);
    };
    reject(3, 0.5f, kToleranceSqr, 10, 20, 30, "A stale slot cannot inherit distant rigid motion.");
    reject(2, 0.5f, 0.f, 10, 20, 30, "An ineligible draw must retain the ordinary extent limit.");
    reject(2, 0.5f, kToleranceSqr, 0, 20, 30, "An unknown material cannot establish rigid continuity.");
    reject(2, 0.5f, kToleranceSqr, 11, 20, 30, "A changed material cannot establish rigid continuity.");
    reject(2, 0.5f, kToleranceSqr, 10, 21, 30, "Changed content cannot establish rigid continuity.");
    reject(2, 0.5f, kToleranceSqr, 10, 20, 31, "A changed signature cannot establish rigid continuity.");
    reject(2, 1.75f, kToleranceSqr, 10, 20, 30, "An unpredicted jump beyond the continuity tolerance must start a new slot.");

    const float beyondWorldLimit = std::sqrt(RtxOptions::getUniqueObjectDistanceSqr()) + 2.f;
    reject(2, beyondWorldLimit, beyondWorldLimit * beyondWorldLimit, 10, 20, 30,
           "The configured object distance still caps a rigid continuation.");
  }

  void testMultipleInstances() {
    InstanceMatcher matcher;
    const Match first = draw(matcher, 1, 0.f);
    const Match second = draw(matcher, 1, 1.6f);
    matcher.endFrame();
    const Match ambiguous = draw(matcher, 2, 0.8f);
    require(!ambiguous.query.reused && ambiguous.key != first.key && ambiguous.key != second.key,
            "Two plausible distant recent slots must not pass history to an ambiguous draw.");
    const Match nearby = draw(matcher, 2, 0.05f);
    require(nearby.query.reused && nearby.key == first.key,
            "An ordinary match within the extent must take priority over distant candidates.");

    InstanceMatcher crowded;
    const Match initial = draw(crowded, 1, 0.f);
    for (uint32_t i = 1; i <= 256; ++i) {
      draw(crowded, 1, 3.f * i);
    }
    crowded.endFrame();
    const Match limited = draw(crowded, 2, 0.5f);
    require(!limited.query.reused && limited.key != initial.key,
            "The same-content search must remain bounded when many copies share a draw key.");
  }

  void testContinuousRigidMotion() {
    require(RtxOptions::isContinuousRigidMotion(Vector3(0.073f, 0.f, 0.f), Vector3(0.f), kToleranceSqr, 400.f),
            "Small translation can continue across disjoint bounds.");
    require(RtxOptions::isContinuousRigidMotion(Vector3(3.f, 0.f, 0.f), Vector3(2.f, 0.f, 0.f), kToleranceSqr, 400.f),
            "Predictable displacement can exceed the base tolerance.");
    require(!RtxOptions::isContinuousRigidMotion(Vector3(-3.f, 0.f, 0.f), Vector3(3.f, 0.f, 0.f), kToleranceSqr, 400.f),
            "A large reversal cannot inherit a prior displacement.");
    require(!RtxOptions::isContinuousRigidMotion(Vector3(21.f, 0.f, 0.f), Vector3(21.f, 0.f, 0.f), kToleranceSqr, 400.f),
            "The hard distance cap must apply even to exact predictions.");
    require(!RtxOptions::isContinuousRigidMotion(Vector3(std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f),
                                                  Vector3(0.f), kToleranceSqr, 400.f),
            "A nonfinite displacement must not preserve history.");
  }
}

int main() {
  dxvk::RtxOptionImpl::setInitialized(true);
  testConsecutiveMotion();
  testFarMotionRejections();
  testMultipleInstances();
  testContinuousRigidMotion();
}
