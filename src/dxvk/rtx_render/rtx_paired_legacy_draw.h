#pragma once

#include "rtx_frontend_interface.h"

#include <string_view>
#include <utility>

namespace dxvk::paired_legacy_draw {

  inline constexpr std::string_view beginKey = "__remix.pairedLegacyDraw.begin";
  inline constexpr std::string_view endKey = "__remix.pairedLegacyDraw.end";
  inline constexpr std::string_view versionKey = "__remix.pairedLegacyDraw.version";

  enum class Stage { Inactive, AwaitingInstance, AwaitingDraw, NativePrepared, Exhausted };

  struct Pending {
    const DxvkDevice* device = nullptr;
    Stage stage = Stage::Inactive;
    frontend::PreparedInstance instance;
  };

  // The D3D9 bridge dispatches the config markers, API draw and native draw
  // on the same ordered device thread. Only the candidate moves to the CS.
  inline thread_local Pending pending;

  inline bool inScope(const DxvkDevice* device) {
    return device != nullptr && pending.device == device;
  }

  inline void clear(const DxvkDevice* device) {
    if (inScope(device)) {
      pending = {};
    }
  }

  inline bool begin(const DxvkDevice* device) {
    if (pending.stage != Stage::Inactive) {
      pending.instance = {};
      pending.stage = Stage::Exhausted;
      return false;
    }
    pending.device = device;
    pending.stage = Stage::AwaitingInstance;
    return true;
  }

  inline bool reserveInstance(const DxvkDevice* device) {
    const bool accepting = inScope(device) && pending.stage == Stage::AwaitingInstance;
    pending.instance = {};
    pending.stage = Stage::Exhausted;
    return accepting;
  }

  inline bool ready(const DxvkDevice* device) {
    return inScope(device) && pending.stage == Stage::AwaitingDraw;
  }

  inline void prepareNative(const DxvkDevice* device, bool eligible) {
    if (!ready(device)) {
      return;
    }
    if (eligible) {
      pending.stage = Stage::NativePrepared;
    } else {
      pending.instance = {};
      pending.stage = Stage::Exhausted;
    }
  }

  inline frontend::PreparedInstance take(const DxvkDevice* device) {
    if (!inScope(device) || pending.stage != Stage::NativePrepared) {
      return {};
    }
    pending.stage = Stage::Exhausted;
    return std::move(pending.instance);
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
