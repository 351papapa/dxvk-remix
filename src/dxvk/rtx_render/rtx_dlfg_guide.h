#pragma once

#include <cstdint>
#include "../../util/rc/util_rc.h"

namespace dxvk {
  // Retained by the presenter until it submits or skips this frame's guide read.
  struct DlfgGuideRead : public RcObject {
    std::atomic<uint64_t> completionValue { 0 };
  };
}
