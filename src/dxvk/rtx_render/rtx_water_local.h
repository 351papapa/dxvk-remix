// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

#include <rtx_shaders/local_water_probe.h>

#include "dxvk_scoped_annotation.h"
#include "rtx_context.h"
#include "rtx_options.h"
#include "rtx_scene_manager.h"
#include "rtx_shader_manager.h"
#include "rtx/pass/common_binding_indices.h"
#include "rtx/pass/local_water/local_water_probe_args.h"

namespace dxvk {

namespace {
  class LocalWaterProbeShader : public ManagedShader {
    SHADER_SOURCE(LocalWaterProbeShader, VK_SHADER_STAGE_COMPUTE_BIT, local_water_probe)
    BINDLESS_ENABLED()
    BEGIN_PARAMETER()
      COMMON_RAYTRACING_BINDINGS
      RW_STRUCTURED_BUFFER(LOCAL_WATER_PROBE_BINDING)
    END_PARAMETER()
  };
  PREWARM_SHADER_PIPELINE(LocalWaterProbeShader);
}

class LocalWaterCamera {
public:
  explicit LocalWaterCamera(DxvkDevice* device) : m_device(device) { }

  const LocalWaterProbeResult* selected() const {
    return m_selected && m_selectionFrame == m_device->getCurrentFrameId() ? &*m_result : nullptr;
  }

  float select(const RtCamera& camera, bool available, bool trace) {
    const uint32_t frame = m_device->getCurrentFrameId();
    const Vector3 position = camera.getPosition();
    const Slot* newestSlot = nullptr;
    for (auto& slot : m_slots) {
      if (!slot.pending) {
        continue;
      }
      DxvkQueryData data;
      const auto status = slot.ready->getData(data);
      if (status == DxvkGpuQueryStatus::Pending) {
        continue;
      }
      slot.pending = false;
      if (status != DxvkGpuQueryStatus::Available ||
          (m_latestSample.has_value() && frame - slot.frame >= frame - m_latestFrame)) {
        continue;
      }
      if (newestSlot == nullptr || frame - slot.frame < frame - newestSlot->frame) {
        newestSlot = &slot;
      }
    }
    if (newestSlot != nullptr) {
      const auto* result = static_cast<const LocalWaterProbeResult*>(newestSlot->readback->mapPtr(0));
      if (result && result->frameIndex == newestSlot->shaderFrame) {
        m_latestSample = *result;
        m_latestFrame = newestSlot->frame;
        if (result->valid) {
          m_result = *result;
          m_resultFrame = newestSlot->frame;
          m_probePosition = newestSlot->position;
          m_consecutiveRejects = 0;
        } else {
          ++m_consecutiveRejects;
        }
      }
    }

    const bool previouslySelected = m_selected;
    m_selected = available && includes(position, frame, previouslySelected);
    m_selectionFrame = frame;
    const bool poseChanged = lengthSqr(position - m_lastTracePosition) > 0.01f;
    if (trace && (frame % 60 == 0 || m_selected != previouslySelected || poseChanged)) {
      const auto* body = selected();
      const auto* sample = m_latestSample ? &*m_latestSample : nullptr;
      Logger::info(str::format("[Local water medium] active=", int(m_selected),
        " volume=", body ? std::to_string(body->waterSurfaceIndex) : "none",
        " camera=(", position.x, ",", position.y, ",", position.z, ")",
        " top=", body ? body->waterHeight : 0.0f, " floor=", body ? body->floorHeight : 0.0f,
        " extinction=(", body ? body->extinctionR : 0.0f, ",", body ? body->extinctionG : 0.0f,
        ",", body ? body->extinctionB : 0.0f, ")", " probeFrame=", body ? m_resultFrame : frame,
        " sampleAge=", sample ? int(frame - m_latestFrame) : -1,
        " rejection=", sample && !sample->valid ? int(-sample->measurementDistance) : 0,
        " sampleUpper=", sample ? sample->waterSurfaceIndex : uint32_t(-1),
        " sampleLower=", sample ? sample->floorSurfaceIndex : uint32_t(-1),
        " sampleHeights=(", sample ? sample->waterHeight : 0.0f, ",", sample ? sample->floorHeight : 0.0f, ")"));
      m_lastTracePosition = position;
    }
    return m_selected ? m_result->refractiveIndex : 0.0f;
  }

  void dispatch(RtxContext& ctx, const Resources::RaytracingOutput& output) {
    if (!output.m_raytraceArgs.surfaceCount || ctx.getSceneManager().getSurfaceBuffer() == nullptr) {
      return;
    }
    auto free = std::find_if(m_slots.begin(), m_slots.end(), [](const Slot& slot) { return !slot.pending; });
    if (free == m_slots.end()) {
      return;
    }
    if (m_gpu == nullptr) {
      DxvkBufferCreateInfo desc {};
      desc.size = sizeof(LocalWaterProbeResult);
      desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
      desc.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      desc.access = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
      m_gpu = m_device->createBuffer(desc, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer,
        "Local water camera probe");
    }
    if (free->readback == nullptr) {
      DxvkBufferCreateInfo desc {};
      desc.size = sizeof(LocalWaterProbeResult);
      desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      desc.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
      desc.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
      free->readback = m_device->createBuffer(desc, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        DxvkMemoryStats::Category::RTXBuffer, "Local water camera readback");
      free->ready = m_device->createGpuQuery(VK_QUERY_TYPE_TIMESTAMP, 0, 0);
    }
    ScopedGpuProfileZone(&ctx, "Local water camera probe");
    ctx.bindCommonRayTracingResources(output);
    ctx.bindResourceBuffer(LOCAL_WATER_PROBE_BINDING, DxvkBufferSlice(m_gpu));
    ctx.getCommandList()->trackResource<DxvkAccess::Write>(m_gpu);
    ctx.bindShader(VK_SHADER_STAGE_COMPUTE_BIT, LocalWaterProbeShader::getShader());
    ctx.dispatch(1, 1, 1);
    ctx.copyBuffer(free->readback, 0, m_gpu, 0, sizeof(LocalWaterProbeResult));
    ctx.emitMemoryBarrier(0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    ctx.writeTimestamp(free->ready);
    free->frame = m_device->getCurrentFrameId();
    free->shaderFrame = output.m_raytraceArgs.frameIdx;
    free->position = ctx.getSceneManager().getCamera().getPosition();
    free->pending = true;
  }

private:
  struct Slot {
    Rc<DxvkBuffer> readback;
    Rc<DxvkGpuQuery> ready;
    Vector3 position {};
    uint32_t frame = 0;
    uint32_t shaderFrame = 0;
    bool pending = false;
  };

  bool includes(const Vector3& p, uint32_t frame, bool previouslySelected) const {
    constexpr uint32_t maxProbeAgeInFrames = 8;
    if (!m_result || !m_result->valid || frame - m_resultFrame > maxProbeAgeInFrames) {
      return false;
    }
    if (previouslySelected ? (m_consecutiveRejects >= 2u) : (m_consecutiveRejects != 0u)) {
      return false;
    }
    const auto& body = *m_result;
    const float groundY = RtxOptions::zUp() ? p.y : p.z;
    const float height = RtxOptions::zUp() ? p.z : p.y;
    const float units = RtxOptions::getMeterToWorldUnitScale();
    if (!std::isfinite(units) || units <= 0.0f) {
      return false;
    }
    // Keep upper waterline exit exact (zero latency), while giving walking/swimming camera motion
    // enough horizontal margin and 1-frame transient rejection hysteresis so conservative probe
    // footprints never flap active 1->0->1 and reset DLSS-G / temporal history.
    const float maxDist = (previouslySelected ? 4.0f : 2.0f) * units;
    const float groundMargin = (previouslySelected ? 1.0f : 0.35f) * units;
    const float floorMargin = (previouslySelected ? 0.5f : 0.0f) * units;
    return lengthSqr(p - m_probePosition) <= maxDist * maxDist &&
      p.x >= body.minGroundX - groundMargin && p.x <= body.maxGroundX + groundMargin &&
      groundY >= body.minGroundY - groundMargin && groundY <= body.maxGroundY + groundMargin &&
      height > body.floorHeight - floorMargin && height < body.waterHeight;
  }

  DxvkDevice* m_device;
  Rc<DxvkBuffer> m_gpu;
  std::array<Slot, 6> m_slots;
  std::optional<LocalWaterProbeResult> m_latestSample;
  std::optional<LocalWaterProbeResult> m_result;
  uint32_t m_latestFrame = 0;
  uint32_t m_resultFrame = 0;
  uint32_t m_consecutiveRejects = 0;
  Vector3 m_probePosition {};
  Vector3 m_lastTracePosition {};
  uint32_t m_selectionFrame = 0;
  bool m_selected = false;
};

}
