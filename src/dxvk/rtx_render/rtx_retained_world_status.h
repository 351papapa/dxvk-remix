#pragma once

#include <string>

namespace dxvk {
  class DxvkDevice;

  std::string openRetainedWorldStatusMapping(DxvkDevice* device);
  void publishRetainedWorldStatus(DxvkDevice* device, bool hardwareReady);
}
