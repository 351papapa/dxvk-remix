#pragma once
#include <remix/remix_c.h>

#define REMIXAPI_SUBMIT_DOF_FOCUS_NAME "remixapi_SubmitDofFocus"
#define REMIXAPI_DOF_FOCUS_TARGET 0x1u
#define REMIXAPI_DOF_FOCUS_CUT 0x2u

// Submit the world-space focal point for the next presentation. A command with
// no TARGET flag falls back to screen-depth focus. CUT resets the focus history.
typedef remixapi_ErrorCode (REMIXAPI_PTR* PFN_remixapi_SubmitDofFocus)(
  float x, float y, float z, uint32_t flags);

#ifdef __cplusplus
#include <cmath>

namespace remixapi::dof_focus {
  inline constexpr char bridgeVersionKey[] = "__remix.dofFocus.bridgeVersion";
  inline constexpr char runtimeVersionKey[] = "__remix.dofFocus.runtimeVersion";

  struct Command {
    float x, y, z;
    uint32_t flags;
  };

  static_assert(sizeof(Command) == 16);

  inline bool valid(const Command& command) {
    return !(command.flags & ~(REMIXAPI_DOF_FOCUS_TARGET | REMIXAPI_DOF_FOCUS_CUT))
      && std::isfinite(command.x) && std::isfinite(command.y) && std::isfinite(command.z);
  }
}
#endif
