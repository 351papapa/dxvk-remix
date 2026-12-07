#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "../dxvk_context_state.h"
#include "../dxvk_device.h"
#include "../dxvk_scoped_annotation.h"
#include "rtx_context.h"
#include "rtx_depth_ribbon.h"
#include "rtx_numos.h"
#include "rtx_scene_manager.h"
#include "rtx_shader_manager.h"
#include "rtx/pass/common_binding_indices.h"
#include "rtx/pass/depth_ribbon/depth_ribbon.h"

#include <rtx_shaders/depth_ribbon_fragment.h>
#include <rtx_shaders/depth_ribbon_vertex.h>

namespace dxvk {

  namespace {
    constexpr uint32_t kMaxVertices = 3294;
    constexpr uint32_t kMaxIndices = 17280;
    constexpr uint32_t kMaxPacketAgeMs = 250;

    class RtxDepthRibbon {
    public:
      ~RtxDepthRibbon();

      void draw(RtxContext& ctx, DxvkContextState& contextState, Resources::RaytracingOutput& output);

    private:
      struct Vertex {
        float x, y, z, opacity;
      };

      struct SharedPacket;

      bool read();

      const SharedPacket* m_pPacket = nullptr;
      uint32_t m_lastProbe = 0;
      bool m_probed = false;
      std::vector<Vertex> m_vertices;
      std::vector<uint32_t> m_indices;
      Rc<DxvkBuffer> m_vertexBuffer;
      Rc<DxvkBuffer> m_indexBuffer;
    };

    struct Registry {
      std::mutex mutex;
      std::unordered_map<RtxContext*, RtxDepthRibbon> ribbons;
    };

    Registry& registry() {
      // Contexts erase their entries. Keep the registry available during late DLL teardown.
      static auto* state = new Registry;
      return *state;
    }

    class DepthRibbonVertexShader : public ManagedShader {
      SHADER_SOURCE(DepthRibbonVertexShader, VK_SHADER_STAGE_VERTEX_BIT, depth_ribbon_vertex)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(BINDING_CONSTANTS)
      END_PARAMETER()

      INTERFACE_INPUT_SLOTS(1);
      INTERFACE_OUTPUT_SLOTS(2);
    };

    class DepthRibbonFragmentShader : public ManagedShader {
      SHADER_SOURCE(DepthRibbonFragmentShader, VK_SHADER_STAGE_FRAGMENT_BIT, depth_ribbon_fragment)

      PUSH_CONSTANTS(DepthRibbonArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(DEPTH_RIBBON_LINEAR_VIEW_Z)
        TEXTURE2D(DEPTH_RIBBON_CLOUD_RENDER)
        TEXTURE2D(DEPTH_RIBBON_CLOUD_DEPTH)
      END_PARAMETER()

      INTERFACE_INPUT_SLOTS(2);
      INTERFACE_OUTPUT_SLOTS(1);
    };

    Rc<DxvkBuffer> createBuffer(RtxContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                                VkAccessFlags access, const char* name) {
      DxvkBufferCreateInfo info = {};
      info.size = size;
      info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access = access | VK_ACCESS_TRANSFER_WRITE_BIT;
      return ctx.getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, name);
    }
  }

  struct RtxDepthRibbon::SharedPacket {
    volatile int32_t sequence;
    uint32_t tick;
    uint32_t vertexCount;
    uint32_t indexCount;
    Vertex vertices[kMaxVertices];
    uint32_t indices[kMaxIndices];
  };

  RtxDepthRibbon::~RtxDepthRibbon() {
    if (m_pPacket != nullptr) {
      UnmapViewOfFile(m_pPacket);
    }
  }

  bool RtxDepthRibbon::read() {
    static_assert(sizeof(Vertex) == 16);
    static_assert(offsetof(SharedPacket, vertices) == 16);
    static_assert(offsetof(SharedPacket, indices) == 52720);
    static_assert(sizeof(SharedPacket) == 121840);

    if (m_pPacket == nullptr) {
      const uint32_t now = GetTickCount();
      if (m_probed && now - m_lastProbe < kMaxPacketAgeMs) {
        return false;
      }
      m_lastProbe = now;
      m_probed = true;

      char name[64];
      std::snprintf(name, sizeof(name), "Local\\Remix.DepthRibbon.v1.%lu", GetCurrentProcessId());
      HANDLE mapping = OpenFileMappingA(FILE_MAP_READ, FALSE, name);
      if (mapping == nullptr) {
        return false;
      }
      m_pPacket = static_cast<const SharedPacket*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, sizeof(SharedPacket)));
      CloseHandle(mapping);
      if (m_pPacket == nullptr) {
        return false;
      }
    }

    const int32_t sequence = m_pPacket->sequence;
    if (sequence & 1) {
      return false;
    }
    MemoryBarrier();

    const uint32_t tick = m_pPacket->tick;
    const uint32_t vertexCount = m_pPacket->vertexCount;
    const uint32_t indexCount = m_pPacket->indexCount;
    if (GetTickCount() - tick > kMaxPacketAgeMs || vertexCount < 3 || vertexCount > kMaxVertices ||
        !indexCount || indexCount > kMaxIndices || indexCount % 3) {
      return false;
    }

    m_vertices.resize(vertexCount);
    m_indices.resize(indexCount);
    std::memcpy(m_vertices.data(), m_pPacket->vertices, vertexCount * sizeof(Vertex));
    std::memcpy(m_indices.data(), m_pPacket->indices, indexCount * sizeof(uint32_t));
    MemoryBarrier();
    if (m_pPacket->sequence != sequence || GetTickCount() - tick > kMaxPacketAgeMs) {
      return false;
    }

    const auto validVertex = [](const Vertex& v) {
      return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && v.opacity >= 0.0f && v.opacity <= 1.0f;
    };
    return std::all_of(m_vertices.begin(), m_vertices.end(), validVertex) &&
           std::all_of(m_indices.begin(), m_indices.end(), [=](uint32_t index) { return index < vertexCount; });
  }

  void RtxDepthRibbon::draw(RtxContext& ctx, DxvkContextState& contextState, Resources::RaytracingOutput& output) {
    if (output.m_primaryLinearViewZ.view == nullptr || !read()) {
      return;
    }

    ScopedGpuProfileZone(&ctx, "Depth Ribbon");
    if (m_vertexBuffer == nullptr) {
      m_vertexBuffer = createBuffer(ctx, kMaxVertices * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, "Depth Ribbon Vertices");
      m_indexBuffer = createBuffer(ctx, kMaxIndices * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_ACCESS_INDEX_READ_BIT, "Depth Ribbon Indices");
    }
    ctx.writeToBuffer(m_vertexBuffer, 0, m_vertices.size() * sizeof(Vertex), m_vertices.data());
    ctx.writeToBuffer(m_indexBuffer, 0, m_indices.size() * sizeof(uint32_t), m_indices.data());

    const DxvkContextState saved = contextState;
    const auto& color = output.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const auto extent = color.image->info().extent;
    DxvkRenderTargets targets = {};
    targets.color[0].view = color.view;
    targets.color[0].layout = VK_IMAGE_LAYOUT_GENERAL;
    ctx.bindRenderTargets(targets);

    const VkViewport viewport = { 0.0f, 0.0f, float(extent.width), float(extent.height), 0.0f, 1.0f };
    const VkRect2D scissor = { { 0, 0 }, { extent.width, extent.height } };
    ctx.setViewports(1, &viewport, &scissor);
    ctx.setInputAssemblyState({ VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE, 0 });
    ctx.setRasterizerState({ VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE,
      VK_TRUE, VK_FALSE, VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, VK_SAMPLE_COUNT_1_BIT });
    ctx.setMultisampleState({ 0xffffffffu, VK_FALSE });

    const VkStencilOpState stencil = { VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
      VK_COMPARE_OP_ALWAYS, 0xffffffffu, 0xffffffffu, 0 };
    ctx.setDepthStencilState({ VK_FALSE, VK_FALSE, VK_FALSE, VK_COMPARE_OP_ALWAYS, stencil, stencil });
    ctx.setLogicOpState({ VK_FALSE, VK_LOGIC_OP_NO_OP });
    ctx.setBlendMode(0, { VK_TRUE, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD,
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT });

    const DxvkVertexAttribute attribute = { 0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0 };
    const DxvkVertexBinding binding = { 0, 0, VK_VERTEX_INPUT_RATE_VERTEX };
    ctx.setInputLayout(1, &attribute, 1, &binding);
    ctx.bindVertexBuffer(0, DxvkBufferSlice(m_vertexBuffer), sizeof(Vertex));
    ctx.bindIndexBuffer(DxvkBufferSlice(m_indexBuffer), VK_INDEX_TYPE_UINT32);
    ctx.bindResourceBuffer(BINDING_CONSTANTS, DxvkBufferSlice(ctx.getResourceManager().getConstantsBuffer()));
    ctx.bindResourceView(DEPTH_RIBBON_LINEAR_VIEW_Z, output.m_primaryLinearViewZ.view, nullptr);
    float invWorldUnitsPerKm = 0.0f;
    const bool cloudsValid = ctx.getCommonObjects()->metaNumos().bindDepthRibbonCloudViews(
      ctx, DEPTH_RIBBON_CLOUD_RENDER, DEPTH_RIBBON_CLOUD_DEPTH, invWorldUnitsPerKm);

    ctx.bindShader(VK_SHADER_STAGE_VERTEX_BIT, DepthRibbonVertexShader::getShader());
    ctx.bindShader(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, nullptr);
    ctx.bindShader(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, nullptr);
    ctx.bindShader(VK_SHADER_STAGE_GEOMETRY_BIT, nullptr);
    ctx.bindShader(VK_SHADER_STAGE_FRAGMENT_BIT, DepthRibbonFragmentShader::getShader());

    float jitter[2];
    ctx.getSceneManager().getCamera().getJittering(jitter);
    const DepthRibbonArgs args = {
      { 1.0f / float(extent.width), 1.0f / float(extent.height) },
      { jitter[0], jitter[1] },
      output.m_raytraceArgs.primaryDirectMissLinearViewZ,
      invWorldUnitsPerKm,
      cloudsValid ? 1u : 0u,
      0u
    };
    ctx.setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx.pushConstants(0, sizeof(args), &args);
    ctx.drawIndexed(static_cast<uint32_t>(m_indices.size()), 1, 0, 0, 0);

    contextState = saved;
    ctx.invalidateGraphicsState();
  }

  void drawDepthRibbon(RtxContext& ctx, DxvkContextState& contextState, Resources::RaytracingOutput& output) {
    auto& state = registry();
    const std::lock_guard lock(state.mutex);
    state.ribbons.try_emplace(&ctx).first->second.draw(ctx, contextState, output);
  }

  void releaseDepthRibbon(RtxContext& ctx) {
    auto& state = registry();
    const std::lock_guard lock(state.mutex);
    state.ribbons.erase(&ctx);
  }

}
