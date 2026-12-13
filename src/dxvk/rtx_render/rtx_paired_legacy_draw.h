#pragma once

#include "rtx_frontend_interface.h"

#include <string_view>
#include <utility>
#include <vector>

namespace dxvk::paired_legacy_draw {

  inline constexpr std::string_view beginKey = "__remix.pairedLegacyDraw.begin";
  inline constexpr std::string_view endKey = "__remix.pairedLegacyDraw.end";
  inline constexpr std::string_view versionKey = "__remix.pairedLegacyDraw.version";
  inline constexpr std::string_view multiDrawVersionKey = "__remix.pairedLegacyDraw.multiDrawVersion";
  inline constexpr size_t maxQueuedInstances = 128;

  enum class Stage { Inactive, AwaitingInstance, AwaitingDraw, NativePrepared, Exhausted };

  struct Pending {
    const DxvkDevice* device = nullptr;
    Stage stage = Stage::Inactive;
    std::vector<frontend::PreparedInstance> instances;
    size_t nextIndex = 0;
  };

  // The D3D9 bridge dispatches the config markers, API draws and native draws
  // on the same ordered device thread. Only the matched candidates move to the CS.
  inline thread_local Pending pending;

  inline bool inScope(const DxvkDevice* device) {
    return device != nullptr && pending.device == device;
  }

  inline void clear(const DxvkDevice* device) {
    if (inScope(device)) {
      pending = {};
    }
  }

  inline void abort(const DxvkDevice* device) {
    if (inScope(device)) {
      pending.instances.clear();
      pending.nextIndex = 0;
      pending.stage = Stage::Exhausted;
    }
  }

  inline bool begin(const DxvkDevice* device) {
    if (pending.stage != Stage::Inactive) {
      pending.instances.clear();
      pending.nextIndex = 0;
      pending.stage = Stage::Exhausted;
      return false;
    }
    pending.device = device;
    pending.instances.clear();
    pending.nextIndex = 0;
    pending.stage = Stage::AwaitingInstance;
    return true;
  }

  inline bool reserveInstance(const DxvkDevice* device) {
    const bool accepting = inScope(device) &&
      (pending.stage == Stage::AwaitingInstance ||
       (pending.stage == Stage::AwaitingDraw && pending.nextIndex == 0 &&
        pending.instances.size() < maxQueuedInstances));
    if (!accepting) {
      pending.instances.clear();
      pending.nextIndex = 0;
      pending.stage = Stage::Exhausted;
      return false;
    }
    // Keep Exhausted until enqueueInstance() succeeds so any early error
    // return aborts the whole paired scope cleanly.
    pending.stage = Stage::Exhausted;
    return true;
  }

  inline void enqueueInstance(const DxvkDevice* device, frontend::PreparedInstance&& instance) {
    if (!inScope(device)) {
      return;
    }
    pending.instances.push_back(std::move(instance));
    pending.stage = Stage::AwaitingDraw;
  }

  inline bool ready(const DxvkDevice* device) {
    return inScope(device) && pending.stage == Stage::AwaitingDraw &&
      pending.nextIndex < pending.instances.size();
  }

  inline void prepareNative(const DxvkDevice* device, bool eligible) {
    if (!ready(device)) {
      return;
    }
    if (eligible) {
      pending.stage = Stage::NativePrepared;
    } else {
      pending.instances.clear();
      pending.nextIndex = 0;
      pending.stage = Stage::Exhausted;
    }
  }

  inline frontend::PreparedInstance take(const DxvkDevice* device) {
    if (!inScope(device) || pending.stage != Stage::NativePrepared ||
        pending.nextIndex >= pending.instances.size()) {
      return {};
    }
    frontend::PreparedInstance out = std::move(pending.instances[pending.nextIndex++]);
    if (pending.nextIndex < pending.instances.size()) {
      pending.stage = Stage::AwaitingDraw;
    } else {
      pending.instances.clear();
      pending.nextIndex = 0;
      pending.stage = Stage::Exhausted;
    }
    return out;
  }

  struct Admission {
    const DxvkContext* context;
    bool admitted = false;
  };

  inline thread_local Admission* activeAdmission = nullptr;

  inline bool observing(const DxvkContext* context) {
    return activeAdmission != nullptr && activeAdmission->context == context;
  }

  inline void admitted(const DxvkContext* context) {
    if (observing(context)) {
      activeAdmission->admitted = true;
    }
  }

  bool submit(RtxContext& context, frontend::PreparedInstance&& instance);

} // namespace dxvk::paired_legacy_draw
