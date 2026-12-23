/*
* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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
#include <atomic>
#include <cstdint>

#include "dxvk_device.h"
#include "rtx_context.h"
#include "rtx_dlfg.h"
#include "rtx_dlfg_fade_detect_spv.inl"
#include "rtx_dlfg_ui_composite_spv.inl"
#include "rtx_nsight_capture.h"

namespace {
  constexpr uint32_t kFullPreset = 1;
  constexpr uint32_t kLitePreset = 3;
  std::atomic<uint32_t> s_dlfgPreset = { kFullPreset };
  std::atomic<uint32_t> s_dlfgPresetRequest = { 0 };
  std::mutex s_dlfgGuideSubmitMutex;
  thread_local uint32_t s_currentDlfgFrameId = 0;

  // 6x frame generation: 1 rendered frame + up to 5 interpolated frames
  constexpr uint32_t kDLFGMaxInterpolatedFrames = 6;
  constexpr uint64_t kPacerDoNotWait = uint64_t(-1);

  // debugging flags
  constexpr bool kSkipPacerSemaphoreWait = false;  // do not wait on pacer semaphore; this disables frame pacing, but still runs the pacer code
};

namespace dxvk {
  namespace {
    struct DlfgPacingOptions {
      RTX_OPTION("rtx.dlfg", bool, allowWindowedPresentMetering, false,
        "Allow VK_NV_present_metering on non-exclusive (windowed/borderless) swapchains even under Lite Preset C. "
        "Full Preset A always uses hardware present metering when supported (avoiding single-queue CPU pacer stalls), "
        "while Lite Preset C falls back to the CPU frame pacer on windowed/borderless swapchains unless this is enabled.");
      RTX_OPTION("rtx.dlfg", bool, uiRecompositePass, true,
        "Feed the HUD-less Remix output directly to DLSS-G and composite exact 2D UI/HUD pixels on top after interpolation. "
        "Eliminates UI text smearing, icon doubling, and warping in both Preset A and Preset C. "
        "When false, passes HUD-less via NVIDIA's native DLSSG.HUDLess hint instead.");
      RTX_OPTION("rtx.dlfg", bool, fadeAwareUiComposite, true,
        "Detect full-screen alpha fades/tints (e.g. black/white screen fades at load and cutscene starts) in the post-DLFG "
        "UI compositor so full-screen fade quads do not cause the entire frame to be treated as static 2D UI. Keeps DLSS-G "
        "motion interpolation active and smoothly interpolates fade opacity across generated frames while preserving crisp HUD/subtitles.");
    };

    class DlfgUiCompositor {
    public:
      explicit DlfgUiCompositor(DxvkDevice* device)
        : m_device(device) {
        const auto& coreFeatures = m_device->features().core.features;
        if (!coreFeatures.shaderStorageImageReadWithoutFormat ||
            !coreFeatures.shaderStorageImageWriteWithoutFormat) {
          Logger::warn("[DLFG] Post-DLFG UI composite disabled: device lacks shaderStorageImageRead/WriteWithoutFormat");
          return;
        }

        const auto& vkd = m_device->vkd();
        VkDevice dev = m_device->handle();

        // Persistent 64-byte device-local SSBO holding current & previous frame fade parameters.
        {
          DxvkBufferCreateInfo bufInfo = {};
          bufInfo.size   = 64;
          bufInfo.usage  = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          bufInfo.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
          bufInfo.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
          m_fadeStateBuffer = m_device->createBuffer(
            bufInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            DxvkMemoryStats::Category::RTXBuffer, "DLFG fade state");
          if (m_fadeStateBuffer == nullptr) {
            destroy();
            return;
          }
        }

        VkSamplerCreateInfo samplerInfo = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        samplerInfo.magFilter = VK_FILTER_NEAREST;
        samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkd->vkCreateSampler(dev, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS) {
          destroy();
          return;
        }

        // --- Pass 1: Full-screen affine fade detector (1 workgroup = 256 samples) ---
        {
          VkDescriptorSetLayoutBinding detectBindings[3] = {};
          detectBindings[0].binding = 0;
          detectBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          detectBindings[0].descriptorCount = 1;
          detectBindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          detectBindings[0].pImmutableSamplers = &m_sampler;

          detectBindings[1].binding = 1;
          detectBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          detectBindings[1].descriptorCount = 1;
          detectBindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          detectBindings[1].pImmutableSamplers = &m_sampler;

          detectBindings[2].binding = 2;
          detectBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          detectBindings[2].descriptorCount = 1;
          detectBindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

          VkDescriptorSetLayoutCreateInfo dslInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
          dslInfo.bindingCount = 3;
          dslInfo.pBindings = detectBindings;
          if (vkd->vkCreateDescriptorSetLayout(dev, &dslInfo, nullptr, &m_detectDsLayout) != VK_SUCCESS) {
            destroy();
            return;
          }

          VkPushConstantRange pcRange = {};
          pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          pcRange.offset = 0;
          pcRange.size = sizeof(DetectPushConstants);

          VkPipelineLayoutCreateInfo plInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
          plInfo.setLayoutCount = 1;
          plInfo.pSetLayouts = &m_detectDsLayout;
          plInfo.pushConstantRangeCount = 1;
          plInfo.pPushConstantRanges = &pcRange;
          if (vkd->vkCreatePipelineLayout(dev, &plInfo, nullptr, &m_detectPipelineLayout) != VK_SUCCESS) {
            destroy();
            return;
          }

          VkShaderModuleCreateInfo smInfo = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
          smInfo.codeSize = sizeof(kDlfgFadeDetectSpv);
          smInfo.pCode = kDlfgFadeDetectSpv;
          VkShaderModule shaderModule = VK_NULL_HANDLE;
          if (vkd->vkCreateShaderModule(dev, &smInfo, nullptr, &shaderModule) != VK_SUCCESS) {
            destroy();
            return;
          }

          VkComputePipelineCreateInfo pipeInfo = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
          pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
          pipeInfo.stage.module = shaderModule;
          pipeInfo.stage.pName = "main";
          pipeInfo.layout = m_detectPipelineLayout;
          const VkResult pipeRes = vkd->vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &m_detectPipeline);
          vkd->vkDestroyShaderModule(dev, shaderModule, nullptr);
          if (pipeRes != VK_SUCCESS) {
            destroy();
            return;
          }
        }

        // --- Pass 2: Fade-aware UI composite ---
        {
          VkDescriptorSetLayoutBinding bindings[4] = {};
          bindings[0].binding = 0;
          bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          bindings[0].descriptorCount = 1;
          bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          bindings[0].pImmutableSamplers = &m_sampler;

          bindings[1].binding = 1;
          bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          bindings[1].descriptorCount = 1;
          bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          bindings[1].pImmutableSamplers = &m_sampler;

          bindings[2].binding = 2;
          bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          bindings[2].descriptorCount = 1;
          bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

          bindings[3].binding = 3;
          bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          bindings[3].descriptorCount = 1;
          bindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

          VkDescriptorSetLayoutCreateInfo dslInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
          dslInfo.bindingCount = 4;
          dslInfo.pBindings = bindings;
          if (vkd->vkCreateDescriptorSetLayout(dev, &dslInfo, nullptr, &m_dsLayout) != VK_SUCCESS) {
            destroy();
            return;
          }

          VkPushConstantRange pcRange = {};
          pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          pcRange.offset = 0;
          pcRange.size = sizeof(PushConstants);

          VkPipelineLayoutCreateInfo plInfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
          plInfo.setLayoutCount = 1;
          plInfo.pSetLayouts = &m_dsLayout;
          plInfo.pushConstantRangeCount = 1;
          plInfo.pPushConstantRanges = &pcRange;
          if (vkd->vkCreatePipelineLayout(dev, &plInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
            destroy();
            return;
          }

          VkShaderModuleCreateInfo smInfo = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
          smInfo.codeSize = sizeof(kDlfgUiCompositeSpv);
          smInfo.pCode = kDlfgUiCompositeSpv;
          VkShaderModule shaderModule = VK_NULL_HANDLE;
          if (vkd->vkCreateShaderModule(dev, &smInfo, nullptr, &shaderModule) != VK_SUCCESS) {
            destroy();
            return;
          }

          VkComputePipelineCreateInfo pipeInfo = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
          pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
          pipeInfo.stage.module = shaderModule;
          pipeInfo.stage.pName = "main";
          pipeInfo.layout = m_pipelineLayout;
          const VkResult pipeRes = vkd->vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &m_pipeline);
          vkd->vkDestroyShaderModule(dev, shaderModule, nullptr);
          if (pipeRes != VK_SUCCESS) {
            destroy();
            return;
          }
        }

        VkDescriptorPoolSize poolSizes[3] = {};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        poolSizes[0].descriptorCount = (kRingSize + kDetectRingSize) * 2;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        poolSizes[1].descriptorCount = kRingSize;
        poolSizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[2].descriptorCount = kRingSize + kDetectRingSize;

        VkDescriptorPoolCreateInfo poolInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        poolInfo.maxSets = kRingSize + kDetectRingSize;
        poolInfo.poolSizeCount = 3;
        poolInfo.pPoolSizes = poolSizes;
        if (vkd->vkCreateDescriptorPool(dev, &poolInfo, nullptr, &m_dsPool) != VK_SUCCESS) {
          destroy();
          return;
        }

        std::array<VkDescriptorSetLayout, kRingSize> layouts;
        layouts.fill(m_dsLayout);
        VkDescriptorSetAllocateInfo allocInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocInfo.descriptorPool = m_dsPool;
        allocInfo.descriptorSetCount = kRingSize;
        allocInfo.pSetLayouts = layouts.data();
        if (vkd->vkAllocateDescriptorSets(dev, &allocInfo, m_dsRing.data()) != VK_SUCCESS) {
          destroy();
          return;
        }

        std::array<VkDescriptorSetLayout, kDetectRingSize> detectLayouts;
        detectLayouts.fill(m_detectDsLayout);
        VkDescriptorSetAllocateInfo detectAllocInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        detectAllocInfo.descriptorPool = m_dsPool;
        detectAllocInfo.descriptorSetCount = kDetectRingSize;
        detectAllocInfo.pSetLayouts = detectLayouts.data();
        if (vkd->vkAllocateDescriptorSets(dev, &detectAllocInfo, m_detectDsRing.data()) != VK_SUCCESS) {
          destroy();
          return;
        }

        m_valid = true;
      }

      ~DlfgUiCompositor() {
        destroy();
      }

      bool valid() const { return m_valid; }
      DxvkDevice* device() const { return m_device; }

      void dispatch(VkCommandBuffer cmd,
                    VkImageView backbufferView,
                    VkImageView hudLessView,
                    VkImageView outputView,
                    uint32_t width,
                    uint32_t height,
                    uint32_t interpolatedFrameIndex,
                    uint32_t interpolatedFrameCount,
                    bool resetHistory,
                    uint32_t frameId) {
        if (!m_valid || width == 0 || height == 0) {
          return;
        }

        const auto& vkd = m_device->vkd();
        VkDevice dev = m_device->handle();

        const VkMemoryBarrier preBarrier {
          VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
        };
        vkd->vkCmdPipelineBarrier(cmd,
          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          0, 1, &preBarrier, 0, nullptr, 0, nullptr);

        const DxvkBufferSliceHandle fadeSlice = m_fadeStateBuffer->getSliceHandle();
        VkDescriptorBufferInfo fadeBufInfo = {};
        fadeBufInfo.buffer = fadeSlice.handle;
        fadeBufInfo.offset = fadeSlice.offset;
        fadeBufInfo.range  = fadeSlice.length;

        // Run the 1-workgroup full-screen fade detector once per rendered frame (on the first interpolated frame).
        if (interpolatedFrameIndex == 0u) {
          const bool hardResetFade = !m_fadeStateInitialized ||
                                     (frameId != 0u && m_lastFadeFrameId != 0u && frameId != m_lastFadeFrameId + 1u);
          const uint32_t fadeResetMode = hardResetFade ? 2u : (resetHistory ? 1u : 0u);

          VkDescriptorSet detectDs = m_detectDsRing[m_detectDsCursor];
          m_detectDsCursor = (m_detectDsCursor + 1u) % kDetectRingSize;

          VkDescriptorImageInfo detectImgs[2] = {};
          detectImgs[0].imageView = backbufferView;
          detectImgs[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          detectImgs[1].imageView = hudLessView;
          detectImgs[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

          VkWriteDescriptorSet detectWrites[3] = {};
          detectWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          detectWrites[0].dstSet = detectDs;
          detectWrites[0].dstBinding = 0;
          detectWrites[0].descriptorCount = 1;
          detectWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          detectWrites[0].pImageInfo = &detectImgs[0];

          detectWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          detectWrites[1].dstSet = detectDs;
          detectWrites[1].dstBinding = 1;
          detectWrites[1].descriptorCount = 1;
          detectWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          detectWrites[1].pImageInfo = &detectImgs[1];

          detectWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
          detectWrites[2].dstSet = detectDs;
          detectWrites[2].dstBinding = 2;
          detectWrites[2].descriptorCount = 1;
          detectWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          detectWrites[2].pBufferInfo = &fadeBufInfo;

          vkd->vkUpdateDescriptorSets(dev, 3, detectWrites, 0, nullptr);

          DetectPushConstants detectPc = {
            width,
            height,
            fadeResetMode,
            DlfgPacingOptions::fadeAwareUiComposite() ? 1u : 0u
          };
          vkd->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_detectPipeline);
          vkd->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_detectPipelineLayout, 0, 1, &detectDs, 0, nullptr);
          vkd->vkCmdPushConstants(cmd, m_detectPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(detectPc), &detectPc);
          vkd->vkCmdDispatch(cmd, 1u, 1u, 1u);

          const VkMemoryBarrier fadeBarrier {
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT
          };
          vkd->vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &fadeBarrier, 0, nullptr, 0, nullptr);

          m_fadeStateInitialized = true;
          m_lastFadeFrameId = frameId;
        }

        VkDescriptorSet ds = m_dsRing[m_dsCursor];
        m_dsCursor = (m_dsCursor + 1u) % kRingSize;

        VkDescriptorImageInfo imgInfos[3] = {};
        imgInfos[0].imageView = backbufferView;
        imgInfos[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imgInfos[1].imageView = hudLessView;
        imgInfos[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imgInfos[2].imageView = outputView;
        imgInfos[2].imageLayout = VK_IMAGE_LAYOUT_GENERAL;

        VkWriteDescriptorSet writes[4] = {};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = ds;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &imgInfos[0];

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = ds;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].pImageInfo = &imgInfos[1];

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = ds;
        writes[2].dstBinding = 2;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[2].pImageInfo = &imgInfos[2];

        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet = ds;
        writes[3].dstBinding = 3;
        writes[3].descriptorCount = 1;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[3].pBufferInfo = &fadeBufInfo;

        vkd->vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

        const float interpT = float(interpolatedFrameIndex + 1u) / float(interpolatedFrameCount + 1u);
        PushConstants pc = { width, height, 1.5f / 255.0f, 3.5f / 255.0f, interpT };
        vkd->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
        vkd->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &ds, 0, nullptr);
        vkd->vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkd->vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1u);
      }

    private:
      struct DetectPushConstants {
        uint32_t width;
        uint32_t height;
        uint32_t resetHistory;
        uint32_t enabled;
      };
      struct PushConstants {
        uint32_t width;
        uint32_t height;
        float threshLow;
        float threshHigh;
        float interpT;
      };
      static constexpr uint32_t kRingSize = 32;
      static constexpr uint32_t kDetectRingSize = 16;

      void destroy() {
        m_valid = false;
        m_fadeStateInitialized = false;
        m_lastFadeFrameId = 0;
        m_fadeStateBuffer = nullptr;
        if (m_device == nullptr) {
          return;
        }
        const auto& vkd = m_device->vkd();
        VkDevice dev = m_device->handle();
        if (m_dsPool != VK_NULL_HANDLE) {
          vkd->vkDestroyDescriptorPool(dev, m_dsPool, nullptr);
          m_dsPool = VK_NULL_HANDLE;
        }
        if (m_detectPipeline != VK_NULL_HANDLE) {
          vkd->vkDestroyPipeline(dev, m_detectPipeline, nullptr);
          m_detectPipeline = VK_NULL_HANDLE;
        }
        if (m_detectPipelineLayout != VK_NULL_HANDLE) {
          vkd->vkDestroyPipelineLayout(dev, m_detectPipelineLayout, nullptr);
          m_detectPipelineLayout = VK_NULL_HANDLE;
        }
        if (m_detectDsLayout != VK_NULL_HANDLE) {
          vkd->vkDestroyDescriptorSetLayout(dev, m_detectDsLayout, nullptr);
          m_detectDsLayout = VK_NULL_HANDLE;
        }
        if (m_pipeline != VK_NULL_HANDLE) {
          vkd->vkDestroyPipeline(dev, m_pipeline, nullptr);
          m_pipeline = VK_NULL_HANDLE;
        }
        if (m_pipelineLayout != VK_NULL_HANDLE) {
          vkd->vkDestroyPipelineLayout(dev, m_pipelineLayout, nullptr);
          m_pipelineLayout = VK_NULL_HANDLE;
        }
        if (m_dsLayout != VK_NULL_HANDLE) {
          vkd->vkDestroyDescriptorSetLayout(dev, m_dsLayout, nullptr);
          m_dsLayout = VK_NULL_HANDLE;
        }
        if (m_sampler != VK_NULL_HANDLE) {
          vkd->vkDestroySampler(dev, m_sampler, nullptr);
          m_sampler = VK_NULL_HANDLE;
        }
      }

      DxvkDevice* m_device = nullptr;
      Rc<DxvkBuffer> m_fadeStateBuffer = nullptr;
      VkSampler m_sampler = VK_NULL_HANDLE;
      VkDescriptorSetLayout m_detectDsLayout = VK_NULL_HANDLE;
      VkPipelineLayout m_detectPipelineLayout = VK_NULL_HANDLE;
      VkPipeline m_detectPipeline = VK_NULL_HANDLE;
      VkDescriptorSetLayout m_dsLayout = VK_NULL_HANDLE;
      VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
      VkPipeline m_pipeline = VK_NULL_HANDLE;
      VkDescriptorPool m_dsPool = VK_NULL_HANDLE;
      std::array<VkDescriptorSet, kRingSize> m_dsRing = {};
      std::array<VkDescriptorSet, kDetectRingSize> m_detectDsRing = {};
      uint32_t m_dsCursor = 0;
      uint32_t m_detectDsCursor = 0;
      uint32_t m_lastFadeFrameId = 0;
      bool m_fadeStateInitialized = false;
      bool m_valid = false;
    };

    std::mutex s_uiCompositorMutex;
    std::unique_ptr<DlfgUiCompositor> s_uiCompositor;

    // Match the swapchain backbuffer format directly so non-UI pixels match bit-for-bit.
    // Skip sRGB formats (which would double-encode display-encoded Remix output) and HDR10 PQ.
    bool supportsDlfgHudLessCopy(VkFormat format, VkColorSpaceKHR colorSpace) {
      if (colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
        return false;
      }
      switch (format) {
      case VK_FORMAT_R8G8B8A8_UNORM:
      case VK_FORMAT_B8G8R8A8_UNORM:
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      case VK_FORMAT_R16G16B16A16_SFLOAT:
        return true;
      default:
        return false;
      }
    }
  }

  void DxvkDLFG::onPresetChanged(DxvkDevice* device) {
    if (device != nullptr) {
      requestPreset(litePreset());
    }
  }

  const char* DxvkDLFG::getPresetName() {
    switch (s_dlfgPreset.load()) {
    case kFullPreset:
    default:
      return "A";
    case kLitePreset:
      return "C";
    }
  }

  void DxvkDLFG::requestPreset(bool useLite) {
    s_dlfgPresetRequest = useLite
      ? kLitePreset
      : kFullPreset;
  }

  bool DxvkDLFG::hasDLFGFailed() const {
    return m_hasDLFGFailed && !s_dlfgPresetRequest.load();
  }

  std::string DxvkDLFG::getFailureReason() const {
    std::lock_guard<std::mutex> lock(m_failureMutex);
    return m_failureReason;
  }

  void DxvkDLFG::setFailed(const std::string& reason) {
    Logger::err(str::format("DLFG: ", reason));
    {
      std::lock_guard<std::mutex> lock(m_failureMutex);
      m_failureReason = reason;
    }
    m_hasDLFGFailed = true;
  }

  template<uint numBarriers>
  class DxvkDLFGImageBarrierSet {
  public:
    void addBarrier(VkImage image,
                    VkImageAspectFlags aspect,
                    VkAccessFlags srcAccess,
                    VkAccessFlags dstAccess,
                    VkImageLayout sourceLayout,
                    VkImageLayout targetLayout,
                    uint32_t srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    uint32_t dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED) {
      assert(m_barrierCount < m_barriers.size());

      auto& b = m_barriers[m_barrierCount];

      VkImageSubresourceRange range;
      range.aspectMask = aspect;
      range.baseMipLevel = 0;
      range.levelCount = VK_REMAINING_MIP_LEVELS;
      range.baseArrayLayer = 0;
      range.layerCount = VK_REMAINING_ARRAY_LAYERS;

      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.pNext = nullptr;
      b.srcAccessMask = srcAccess;
      b.dstAccessMask = dstAccess;
      b.oldLayout = sourceLayout;
      b.newLayout = targetLayout;
      b.srcQueueFamilyIndex = srcQueueFamilyIndex;
      b.dstQueueFamilyIndex = dstQueueFamilyIndex;
      b.image = image;
      b.subresourceRange = range;
      b.subresourceRange.aspectMask = aspect;

      m_barrierCount++;
    };

    void record(DxvkDevice* device, DxvkDLFGCommandList& cmdList, VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
      VkCommandBuffer cmdBuf = cmdList.getCmdBuffer();
      device->vkd()->vkCmdPipelineBarrier(cmdBuf,
                                          srcStage,
                                          dstStage,
                                          0,
                                          0, nullptr,
                                          0, nullptr,
                                          m_barrierCount, m_barriers.data());
      m_barrierCount = 0;
    }

  private:
    std::array<VkImageMemoryBarrier, numBarriers> m_barriers;
    uint32_t m_barrierCount = 0;
  };

  static void labelSemaphore(Rc<DxvkDevice>& m_device, VkSemaphore semaphore, const char* name) {
    if (m_device->vkd()->vkSetDebugUtilsObjectNameEXT) {
      VkDebugUtilsObjectNameInfoEXT nameInfo;
      nameInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
      nameInfo.pNext = nullptr;
      nameInfo.objectType = VK_OBJECT_TYPE_SEMAPHORE;
      nameInfo.objectHandle = (uint64_t) semaphore;
      nameInfo.pObjectName = name;
      m_device->vkd()->vkSetDebugUtilsObjectNameEXT(m_device->handle(), &nameInfo);
    }
  }

  VkResult DxvkDLFGCommandList::submit() {
    ScopedCpuProfileZone();

    VkTimelineSemaphoreSubmitInfo timelineInfo;
    timelineInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timelineInfo.pNext = nullptr;
    timelineInfo.waitSemaphoreValueCount = m_numWaitSemaphores;
    timelineInfo.pWaitSemaphoreValues = m_waitSemaphoreValues.data();
    timelineInfo.signalSemaphoreValueCount = m_numSignalSemaphores;
    timelineInfo.pSignalSemaphoreValues = m_signalSemaphoreValues.data();

    VkPipelineStageFlags waitMask[kMaxSemaphores];
    for (uint32_t i = 0; i < kMaxSemaphores; i++) {
      waitMask[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }

    VkSubmitInfo submitInfo;
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.pNext = &timelineInfo;
    submitInfo.waitSemaphoreCount = m_numWaitSemaphores;
    submitInfo.pWaitSemaphores = m_waitSemaphores.data();
    submitInfo.pWaitDstStageMask = waitMask;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &m_cmdBuf;
    submitInfo.signalSemaphoreCount = m_numSignalSemaphores;
    submitInfo.pSignalSemaphores = m_signalSemaphores.data();

    const VkResult result = m_device->vkd()->vkQueueSubmit(queue().queueHandle, 1, &submitInfo, m_signalFence);
    // assert(m_device->vkd()->vkQueueWaitIdle(m_device->queues().__DLFG_QUEUE.queueHandle) == VK_SUCCESS);
    if (result != VK_SUCCESS) {
      Logger::err(str::format("DxvkDLFGCommandList::submit: vkQueueSubmit failed: ", result));
    }

    m_numWaitSemaphores = 0;
    m_numSignalSemaphores = 0;
    m_signalFence = nullptr;
    return result;
  }

  inline void DxvkDLFGCommandList::reset() {
    m_resources.reset();
    m_numWaitSemaphores = 0;
    m_numSignalSemaphores = 0;
    m_signalFence = nullptr;
    m_device->vkd()->vkResetCommandBuffer(m_cmdBuf, 0);
  }

  DxvkDLFGPresenter::DxvkDLFGPresenter(Rc<DxvkDevice> device,
                                       Rc<DxvkContext> ctx,
                                       HWND window,
                                       const Rc<vk::InstanceFn>& vki,
                                       const Rc<vk::DeviceFn>& vkd,
                                       vk::PresenterDevice presenterDevice,
                                       const vk::PresenterDesc& desc,
                                       vk::PresenterHandoff handoff)
    : vk::Presenter(window, vki, vkd, presenterDevice, desc, handoff)
    , m_device(device.ptr())
    , m_ctx(ctx)
    , m_backbufferIndex(0)
    , m_dlfgCommandLists(device.ptr(), 1 + kDLFGMaxInterpolatedFrames)
    , m_blitCommandLists(device.ptr(), 1 + kDLFGMaxInterpolatedFrames)
    , m_presentPacingCommandLists(device.ptr(), kDLFGMaxInterpolatedFrames)
    , m_dlfgFrameEndSemaphore(m_device->getCommon()->metaDLFG().getFrameEndSemaphore())
    , m_dlfgPacerSemaphore(RtxSemaphore::createTimeline(m_device, "DLFG pacer CPU semaphore"))
    , m_dlfgPacerSemaphoreValue(1)
    , m_dlfgPacerToPresentSemaphore(RtxSemaphore::createBinary(m_device, "DLFG pacer present semaphore")) {
    
    // vk::Presenter ctor calls into the base class implementation of recreateSwapchain and not our override,
    // so we need to create the backbuffers explicitly
    std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);
    assert(m_presentQueue.empty());
    createBackbuffers();

    m_presentThread.threadHandle = dxvk::thread([this]() { runPresentThread(); });
    m_pacerThread.threadHandle = dxvk::thread([this]() { runPacerThread(); });

  }

  DxvkDLFGPresenter::~DxvkDLFGPresenter() {
    if (m_presentThread.threadHandle.joinable()) {
      {
        std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);
        m_presentThread.stopped.store(true);
        m_presentThread.condWorkAvailable.notify_all();
      }

      m_presentThread.threadHandle.join();
    }

    if (m_pacerThread.threadHandle.joinable()) {
      {
        std::unique_lock<dxvk::mutex> lock(m_pacerThread.mutex);
        m_pacerThread.stopped.store(true);
        m_pacerThread.condWorkAvailable.notify_all();
      }

      m_pacerThread.threadHandle.join();
    }
  }

  // NV-DXVK start: presenter switches hand the window over
  vk::PresenterHandoff DxvkDLFGPresenter::releaseWindow() {
    std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);
    synchronize(lock);

    // The views of the swap chain images must go before the swap chain does.
    m_swapchainImages.clear();
    m_swapchainImageViews.clear();
    m_swapchainImageLayouts.clear();
    m_device->getCommon()->metaDLFG().setHudLessFormat(VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, { 0, 0 });

    return vk::Presenter::releaseWindow();
  }
  // NV-DXVK end

  vk::PresenterImage DxvkDLFGPresenter::getImage(uint32_t index) const {
    vk::PresenterImage ret;
    ret.image = m_backbufferImages[index]->handle();
    ret.view = m_backbufferViews[index]->handle();

    return ret;
  }

  VkResult DxvkDLFGPresenter::acquireNextImage(vk::PresenterSync& sync, uint32_t& index, bool) {
    ScopedCpuProfileZone();

    VkResult lastStatus = m_lastPresentStatus;
    if (lastStatus != VK_SUCCESS) {
      return lastStatus;
    }

    // There are no backbuffers to hand out while the presenter has no swapchain.
    if (!hasSwapChain()) {
      return VK_ERROR_OUT_OF_DATE_KHR;
    }

    m_backbufferIndex = (m_backbufferIndex + 1) % m_appRequestedImageCount;

    // stall until the image is available
    {
      std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);
      m_presentThread.condWorkConsumed.wait(lock, [this] {
        return m_lastPresentStatus != VK_SUCCESS || !m_backbufferInFlight[m_backbufferIndex];
      });
      const VkResult status = m_lastPresentStatus;
      if (status != VK_SUCCESS) {
        return status;
      }
    }

    index = m_backbufferIndex;
    sync.acquire = m_backbufferAcquireSemaphores[m_backbufferIndex]->handle();
    sync.present = m_backbufferPresentSemaphores[m_backbufferIndex]->handle();

    return VK_SUCCESS;
  }

  VkResult DxvkDLFGPresenter::presentImage(std::atomic<VkResult>* status,
                                           const DxvkPresentInfo& presentInfo,
                                           const DxvkFrameInterpolationInfo& frameInterpolationInfo,
                                           std::uint32_t acquiredImageIndex,
                                           bool isDlfgPresenting,
                                           VkSetPresentConfigNV* presentMetering)
{
    // isDlfgPresenting flag must be false here: this method can only be called from the CS thread, which does not know about DLFG
    assert(isDlfgPresenting == false);

    VkResult lastStatus = m_lastPresentStatus;
    if (lastStatus != VK_SUCCESS) {
      *status = lastStatus;
      return lastStatus;
    }

    *status = VK_EVENT_SET;

    {
      std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);

      assert(m_backbufferInFlight[acquiredImageIndex] == false);
      m_backbufferInFlight[acquiredImageIndex] = true;

      m_presentQueue.push({ status, acquiredImageIndex, presentInfo, frameInterpolationInfo });

      m_presentThread.condWorkAvailable.notify_all();
    }

    // stash the number of frames we will present, so the HUD can calculate FPS
    m_lastPresentFrameCount = frameInterpolationInfo.interpolatedFrameCount + 1;

    return VK_EVENT_SET;
  }

  VkResult DxvkDLFGPresenter::recreateSwapChain(const vk::PresenterDesc& desc) {
    std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);
    synchronize(lock);

    m_appRequestedImageCount = desc.imageCount;

    vk::PresenterDesc adjustedDesc = desc;
    // Allocate only as many swapchain images as the configured multiplier needs (interpolated + 1 rendered),
    // rather than always allocating the hardware maximum. Swapchain will be recreated if the user increases
    // the multiplier at runtime (see acquireNextImage).
    adjustedDesc.imageCount = m_ctx->dlfgInterpolatedFrameCount() + 1;
    
    VkResult res = vk::Presenter::recreateSwapChain(adjustedDesc);
    if (res != VK_SUCCESS) {
      return res;
    }
    
    // Reset present status since we recreated the swapchain. This ensures we try to acquire
    // during the next present instead of returning a stale error value.
    m_lastPresentStatus = VK_SUCCESS;

    return createBackbuffers();
  }

  vk::PresenterInfo DxvkDLFGPresenter::info() const {
    vk::PresenterInfo ret = vk::Presenter::info();
    // Like the base presenter, report no images while there is no swapchain.
    ret.imageCount = hasSwapChain() ? m_appRequestedImageCount : 0;
    return ret;
  }

  VkResult DxvkDLFGPresenter::createBackbuffers() {
    // note: assumes queue is idle and m_presentThread.mutex is locked
    assert(m_presentQueue.empty());

    // The base presenter creates no swapchain while the window client area is empty (e.g. minimized),
    // leaving a zero extent and VK_FORMAT_UNDEFINED. Hold no backbuffers until a swapchain exists.
    if (!hasSwapChain()) {
      m_backbufferImages.clear();
      m_backbufferViews.clear();
      m_backbufferAcquireSemaphores.clear();
      m_backbufferPresentSemaphores.clear();
      m_backbufferInFlight.clear();
      m_backbufferIndex = 0;

      m_swapchainImages.clear();
      m_swapchainImageViews.clear();
      m_swapchainImageLayouts.clear();
      m_device->getCommon()->metaDLFG().setHudLessFormat(VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, { 0, 0 });
      return VK_SUCCESS;
    }

    m_device->getCommon()->metaDLFG().setHudLessFormat(m_info.format.format, m_info.format.colorSpace, m_info.imageExtent);

    DxvkImageCreateInfo info;
    info.type             = VK_IMAGE_TYPE_2D;
    info.format           = m_info.format.format;
    info.flags            = 0;
    info.sampleCount      = VK_SAMPLE_COUNT_1_BIT;
    info.extent           = { m_info.imageExtent.width, m_info.imageExtent.height, 1 };
    info.numLayers        = 1;
    info.mipLevels        = 1;
    info.usage            = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.stages           = 0;
    info.access           = 0;
    info.tiling           = VK_IMAGE_TILING_OPTIMAL;
    info.layout           = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    info.shared           = VK_FALSE;
    info.shareWithDlfgQueue = true;

    DxvkImageViewCreateInfo viewInfo;
    viewInfo.type         = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format       = m_info.format.format;
    viewInfo.usage        = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    viewInfo.aspect       = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.minLevel     = 0;
    viewInfo.numLevels    = 1;
    viewInfo.minLayer     = 0;
    viewInfo.numLayers    = 1;

    m_backbufferImages.resize(m_appRequestedImageCount);
    m_backbufferViews.resize(m_appRequestedImageCount);
    m_backbufferAcquireSemaphores.resize(m_appRequestedImageCount);
    m_backbufferPresentSemaphores.resize(m_appRequestedImageCount);
    m_backbufferInFlight.resize(m_appRequestedImageCount);
    
    Rc<DxvkDLFGCommandList> dummyCmdList = new DxvkDLFGCommandList(m_device);
    dummyCmdList->beginRecording();
    
    for (std::uint32_t i = 0; i < m_appRequestedImageCount; i++) {
      m_backbufferImages[i] = m_device->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::RTXRenderTarget, "DLFG backbuffer");
      m_backbufferViews[i] = m_device->createImageView(m_backbufferImages[i], viewInfo);

      char buf[32];
      snprintf(buf, sizeof(buf), "backbuffer acquire %u", i);
      m_backbufferAcquireSemaphores[i] = RtxSemaphore::createBinary(m_device, buf);

      snprintf(buf, sizeof(buf), "backbuffer present %u", i);
      m_backbufferPresentSemaphores[i] = RtxSemaphore::createBinary(m_device, buf);

      m_backbufferInFlight[i] = false;

      // we just created the images, so acquire semaphores need to be signaled
      dummyCmdList->addSignalSemaphore(m_backbufferAcquireSemaphores[i]->handle());
    }

    dummyCmdList->endRecording();

    VkResult result = VK_SUCCESS;
#if !__DLFG_USE_GRAPHICS_QUEUE
    if (submitCommandList(dummyCmdList.ptr())) {
      result = m_device->vkd()->vkQueueWaitIdle(m_device->queues().__DLFG_QUEUE.queueHandle);
      if (result != VK_SUCCESS) {
        Logger::err(str::format("DxvkDLFGPresenter::createBackbuffers: vkQueueWaitIdle failed: ", result));
        handleQueueFailure(result);
      }
    } else {
      result = m_lastPresentStatus;
    }
#else
    // submitting to the graphics queue here means we're racing with the submit thread;
    // we'll wait on unsignaled semaphores for the first imageCount frames instead, which works fine in practice on Windows
#endif
    
    m_backbufferIndex = 0;

    // if we're here, the swapchain was just (re)created
    // create image/view wrappers and mark all swapchain images as undefined so we transition them properly
    m_swapchainImages.resize(m_info.imageCount);
    m_swapchainImageViews.resize(m_info.imageCount);
    m_swapchainImageLayouts.resize(m_info.imageCount);

    // these need to match the swapchain usage bits
    info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    viewInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    
    for (uint32_t i = 0; i < m_info.imageCount; i++) {
      vk::PresenterImage swapImage = vk::Presenter::getImage(i);

      m_swapchainImages[i] = new DxvkImage(m_device, info, swapImage.image);
      m_swapchainImageViews[i] = new DxvkImageView(m_device->vkd(), m_swapchainImages[i], viewInfo);
      m_swapchainImageLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    return result;
  }

  bool DxvkDLFGPresenter::submitCommandList(DxvkDLFGCommandList* commandList) {
    const VkResult result = commandList->submit();
    if (result != VK_SUCCESS) {
      handleQueueFailure(result);
      return false;
    }
    return true;
  }

  void DxvkDLFGPresenter::handleQueueFailure(VkResult result) {
    // Only the first failure since the last good present is reported, since queued frames fail the same way.
    if (m_lastPresentStatus == VK_SUCCESS) {
      m_device->getCommon()->metaDLFG().setFailed(str::format(
        "Frame generation could not submit its work to the GPU (error ", result, "), so it is turned off."));
    }
    m_lastPresentStatus = result;
  }

  void DxvkDLFGPresenter::synchronize() {
    std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);
    synchronize(lock);
  }

  void DxvkDLFGPresenter::synchronize(std::unique_lock<dxvk::mutex>& lock) {
    m_presentThread.condWorkConsumed.wait(lock, [this] { return m_presentQueue.empty(); });
    std::unique_lock<dxvk::mutex> pacerLock(m_pacerThread.mutex);
    m_pacerThread.condWorkConsumed.wait(pacerLock, [this] { return m_pacerQueue.empty(); });
  }

  bool DxvkDLFGPresenter::swapchainAcquire(SwapchainImage& swapchainImage) {
    m_lastPresentStatus = vk::Presenter::acquireNextImage(swapchainImage.sync, swapchainImage.index, true);
    if (m_lastPresentStatus != VK_SUCCESS) {
      // got an error, bail until it's handled
      // xxxnsubtil: may need to signal the frame end semaphore here
      return false;
    }

    assert(swapchainImage.index < m_blitCommandLists.size());
    swapchainImage.image = vk::Presenter::getImage(swapchainImage.index);
    return true;
  }

  bool DxvkDLFGPresenter::interpolateFrame(DxvkDLFGCommandList* commandList,
                                           SwapchainImage& swapchainImage,
                                           const PresentJob& present,
                                           uint32_t interpolatedFrameIndex,
                                           Rc<DxvkImageView> hudLessColor) {
    DxvkDLFG& dlfg = m_device->getCommon()->metaDLFG();
    DxvkDLFGImageBarrierSet<4> barriers;

    {
      ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG pre-eval barriers");

      barriers.addBarrier(m_swapchainImages[swapchainImage.index]->handle(),
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          VK_ACCESS_NONE,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          m_swapchainImageLayouts[swapchainImage.index],
                          VK_IMAGE_LAYOUT_GENERAL);

      barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    commandList->addWaitSemaphore(swapchainImage.sync.acquire);

    // run DLFG to populate the swapchain image
    s_currentDlfgFrameId = present.frameInterpolation.frameId;
    const bool interpolated = dlfg.dispatch(m_ctx,
                                            commandList,
                                            present.frameInterpolation.camera,
                                            m_swapchainImageViews[swapchainImage.index],
                                            m_backbufferViews[present.acquiredImageIndex],
                                            present.frameInterpolation.motionVectors,
                                            present.frameInterpolation.depth,
                                            interpolatedFrameIndex,
                                            present.frameInterpolation.interpolatedFrameCount,
                                            present.frameInterpolation.resetHistory,
                                            hudLessColor);

    // The acquired image is still presented if FG fails.
    // Copy the rendered frame to provide valid contents.
    if (!interpolated) {
      ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG fallback copy");
      commandList->trackResource<DxvkAccess::Read>(m_backbufferImages[present.acquiredImageIndex]);
      commandList->trackResource<DxvkAccess::Write>(m_swapchainImages[swapchainImage.index]);

      barriers.addBarrier(m_backbufferImages[present.acquiredImageIndex]->handle(),
                          VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      barriers.addBarrier(swapchainImage.image.image,
                          VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

      const VkImageCopy copy = {
        { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 },
        { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 },
        { m_info.imageExtent.width, m_info.imageExtent.height, 1 }
      };
      m_device->vkd()->vkCmdCopyImage(commandList->getCmdBuffer(),
                                      m_backbufferImages[present.acquiredImageIndex]->handle(),
                                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapchainImage.image.image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

      barriers.addBarrier(m_backbufferImages[present.acquiredImageIndex]->handle(),
                          VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
      barriers.addBarrier(swapchainImage.image.image,
                          VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
      barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      m_swapchainImageLayouts[swapchainImage.index] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      return true;
    }

    {
      ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG post-eval barriers");

      barriers.addBarrier(m_swapchainImages[swapchainImage.index]->handle(),
                          VK_IMAGE_ASPECT_COLOR_BIT,
                          VK_ACCESS_SHADER_WRITE_BIT,
                          VK_ACCESS_MEMORY_READ_BIT,
                          VK_IMAGE_LAYOUT_GENERAL,
                          VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

      barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    m_swapchainImageLayouts[swapchainImage.index] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    return true;
  }

  void DxvkDLFGPresenter::blitRenderedFrame(DxvkDLFGCommandList* commandList,
                                            SwapchainImage& renderedSwapchainImage,
                                            const PresentJob& present, bool frameInterpolated) {
  
    ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG real frame blit");
    DxvkDLFGImageBarrierSet<4> barriers;

    barriers.addBarrier(m_backbufferImages[present.acquiredImageIndex]->handle(),
              VK_IMAGE_ASPECT_COLOR_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
              VK_ACCESS_TRANSFER_READ_BIT,
              // Note: If a frame was interpolated the backbuffer will be in the shader read only optimal layout rather than the
              // present source optimal layout.
              frameInterpolated ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    barriers.addBarrier(renderedSwapchainImage.image.image,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_ACCESS_MEMORY_READ_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        m_swapchainImageLayouts[renderedSwapchainImage.index],
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

    VkImageCopy copy = {
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      { m_info.imageExtent.width, m_info.imageExtent.height, 1 }
    };

    m_device->vkd()->vkCmdCopyImage(commandList->getCmdBuffer(),
                                    m_backbufferImages[present.acquiredImageIndex]->handle(),
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    renderedSwapchainImage.image.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    1, &copy);

    barriers.addBarrier(m_backbufferImages[present.acquiredImageIndex]->handle(),
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT,
                        VK_ACCESS_SHADER_WRITE_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    barriers.addBarrier(renderedSwapchainImage.image.image,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_MEMORY_READ_BIT,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    m_swapchainImageLayouts[renderedSwapchainImage.index] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

    commandList->addWaitSemaphore(renderedSwapchainImage.sync.acquire);
  }

  bool DxvkDLFGPresenter::submitPresent(SwapchainImage& image, const PresentJob& present, uint64_t pacerSemaphoreWaitValue, bool presentSemaphoreSignaled, VkSetPresentConfigNV* presentMetering) {
    const auto& reflex = m_ctx->getCommonObjects()->metaReflex();

    const bool pacePresent = !kSkipPacerSemaphoreWait && pacerSemaphoreWaitValue != kPacerDoNotWait;
    assert(!pacePresent || !presentSemaphoreSignaled);

    // Every present waits on its image's present semaphore, so exactly one submission must signal it.
    // An empty command list signals it after all earlier work on the DLFG queue, and with CPU pacing it also waits
    // on the pacer semaphore, which the pacer thread signals from the CPU.
    if (!presentSemaphoreSignaled) {
      DxvkDLFGCommandList* commandList = m_presentPacingCommandLists.nextCmdList();
      commandList->endRecording();

      if (pacePresent) {
        assert(presentMetering == nullptr);
        commandList->addWaitSemaphore(m_dlfgPacerSemaphore->handle(), pacerSemaphoreWaitValue);
      }

      commandList->addSignalSemaphore(image.sync.present);
      if (!submitCommandList(commandList)) {
        return false;
      }
    }

    reflex.beginOutOfBandPresent(present.present.cachedReflexFrameId);
    m_lastPresentStatus = vk::Presenter::presentImage(present.status, present.present, present.frameInterpolation, image.index, true, presentMetering);
    reflex.endOutOfBandPresent(present.present.cachedReflexFrameId);

    if (m_lastPresentStatus == VK_SUCCESS) {
      NsightGraphicsCapture::signalFrameBoundary(m_device->queues().__DLFG_QUEUE.queueHandle);
      NsightGraphicsCapture::processPendingCaptureRequest();
    }

    return m_lastPresentStatus == VK_SUCCESS;
  }

  void DxvkDLFGPresenter::runPresentThread() {
    ScopedCpuProfileZone();
    env::setThreadName("dxvk-dlfg-present");

    std::unique_lock<dxvk::mutex> lock(m_presentThread.mutex);

    DxvkDLFG& dlfg = m_device->getCommon()->metaDLFG();
    Rc<DxvkDLFGTimestampQueryPool> queryPoolDLFG = dlfg.getDLFGQueryPool();
    
    while (!m_presentThread.stopped.load()) {
      {
        ScopedCpuProfileZoneN("DLFG queue: wait");
        m_presentThread.condWorkAvailable.wait(lock, [this] { return m_presentThread.stopped.load() || !m_presentQueue.empty(); });
      }

      if (m_presentThread.stopped.load()) {
        // idle the queue here to ensure we can destroy objects if needed
        const VkResult result = m_device->vkd()->vkQueueWaitIdle(m_device->queues().__DLFG_QUEUE.queueHandle);
        if (result != VK_SUCCESS) {
          Logger::err(str::format("DxvkDLFGPresenter::runPresentThread: vkQueueWaitIdle failed: ", result));
          handleQueueFailure(result);
        }
        return;
      }

      PresentJob present = std::move(m_presentQueue.front());

      DxvkDLFGScopeGuard signalWorkConsumed([&]() {
        // m_device->vkd()->vkQueueWaitIdle(m_device->queues().__DLFG_QUEUE.queueHandle);
        present.status->store(m_lastPresentStatus);

        assert(m_backbufferInFlight[present.acquiredImageIndex] == true);
        m_backbufferInFlight[present.acquiredImageIndex] = false;

        m_presentQueue.pop();
        m_presentThread.condWorkConsumed.notify_all();
      });

      // if we have an error condition that hasn't been cleared yet, drop frames until recreateSwapchain is called
      if (m_lastPresentStatus != VK_SUCCESS) {
        continue;
      }

      SwapchainImage renderedSwapchainImage;

      DxvkDLFGCommandList* commandList = m_dlfgCommandLists.nextCmdList();
      DxvkDLFGImageBarrierSet<5> barriers;

      VkSemaphore backbufferWaitSemaphore = m_backbufferPresentSemaphores[present.acquiredImageIndex]->handle();
      VkSemaphore backbufferSignalSemaphore = m_backbufferAcquireSemaphores[present.acquiredImageIndex]->handle();

      commandList->addWaitSemaphore(backbufferWaitSemaphore);

      if (present.frameInterpolation.valid()) {
        ScopedCpuProfileZoneN("DLFG queue: interpolate");

        // If the frame generation multiplier changed, the swapchain image count no longer matches.
        // Return VK_ERROR_OUT_OF_DATE_KHR to force recreation. Checking here on the present thread
        // (rather than on the CS thread) ensures no command list waits/signals or presents get
        // submitted against the old swapchain semaphores.
        const uint32_t neededSwapchainImages = present.frameInterpolation.interpolatedFrameCount + 1;
        if (neededSwapchainImages > m_info.imageCount) {
          m_lastPresentStatus = VK_ERROR_OUT_OF_DATE_KHR;
          commandList->reset();
          continue;
        }

        PacerJob pacer;

        SwapchainImage interpolatedSwapchainImages[kDLFGMaxInterpolatedFrames];
        
        const auto& reflex = m_ctx->getCommonObjects()->metaReflex();

        reflex.beginOutOfBandRendering(present.present.cachedReflexFrameId);

        // Resolve optional HUD-less copy matching the backbuffer extent & format.
        Rc<DxvkImageView> hudLessView = dlfg.getHudLessView(present.frameInterpolation.hudLessColor);
        if (hudLessView != nullptr) {
          const auto& bbInfo = m_backbufferImages[present.acquiredImageIndex]->info();
          const auto& hlInfo = hudLessView->imageInfo();
          if (hlInfo.extent != bbInfo.extent || hlInfo.format != bbInfo.format) {
            hudLessView = nullptr;
          }
        }

        // The proxy backbuffer and interpolation guides share ownership across the
        // graphics and DLSS-G queue families. These barriers change their layouts.

        {
          ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG pre-eval barriers");

          barriers.addBarrier(m_backbufferImages[present.acquiredImageIndex]->handle(),
                              VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_ACCESS_NONE,
                              VK_ACCESS_SHADER_READ_BIT,
                              VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

          barriers.addBarrier(present.frameInterpolation.motionVectors->image()->handle(),
                              VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_ACCESS_NONE,
                              VK_ACCESS_SHADER_READ_BIT,
                              present.frameInterpolation.motionVectorsLayout,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

          barriers.addBarrier(present.frameInterpolation.depth->image()->handle(),
                              VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_ACCESS_NONE,
                              VK_ACCESS_SHADER_READ_BIT,
                              present.frameInterpolation.depthLayout,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

          if (hudLessView != nullptr) {
            barriers.addBarrier(hudLessView->image()->handle(),
                                VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_ACCESS_NONE,
                                VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
          }

          barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        for (uint32_t fgInterpolateIndex = 0; fgInterpolateIndex < present.frameInterpolation.interpolatedFrameCount; fgInterpolateIndex++) {
          SwapchainImage& swapchainImage = interpolatedSwapchainImages[fgInterpolateIndex];
          if (!swapchainAcquire(swapchainImage)) {
            // The partially recorded interpolation batch cannot be presented.
            commandList->reset();
            break;
          }

          if (fgInterpolateIndex != 0) {
            // Each evaluation uses the same NGX feature state. Complete the previous evaluation's
            // writes before dispatching another intermediate frame.
            const VkMemoryBarrier historyBarrier {
              VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
              VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT
            };
            m_device->vkd()->vkCmdPipelineBarrier(commandList->getCmdBuffer(),
              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
              1, &historyBarrier, 0, nullptr, 0, nullptr);
          }
          interpolateFrame(commandList, swapchainImage, present, fgInterpolateIndex, hudLessView);
          if (fgInterpolateIndex == 0) {
            // first interpolated frame presents immediately, so we signal the present semaphore here
            commandList->addSignalSemaphore(swapchainImage.sync.present);
          }
        }

        // Skip post-interpolate barriers and commandlist submission if swapchain acquire failed above,
        // since the command list was reset and is no longer in a recording state. Bail until it's handled.
        if (m_lastPresentStatus == VK_SUCCESS) {
          {
            // Note: the profile zone must end before endRecording()/submit() below, since
            // its destructor records a vkCmdWriteTimestamp into the command buffer when
            // Tracy is connected.
            ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG post-interpolate barriers");

            barriers.addBarrier(present.frameInterpolation.motionVectors->image()->handle(),
                      VK_IMAGE_ASPECT_COLOR_BIT,
                      VK_ACCESS_SHADER_READ_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      present.frameInterpolation.motionVectorsLayout);

            barriers.addBarrier(present.frameInterpolation.depth->image()->handle(),
                                VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_ACCESS_SHADER_READ_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                present.frameInterpolation.depthLayout);

            barriers.record(m_device, *commandList, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
          }

          // Emit the timestamp query at the end of the interpolation batch so it matches when
          // interpolatedSwapchainImages[0].sync.present signals on queue submission completion.
          pacer.dlfgQueryIndex = queryPoolDLFG->writeTimestamp(commandList->getCmdBuffer(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

          // queue interpolated frame presents before doing the rendered frame, to avoid stalling on swapchain acquire at the bottom

          // pacer thread will do a CPU wait on this command list before signaling the semaphores below
          pacer.lastCmdListFence = commandList->getSignalFence();
          // Give timeline values the same order as their queue submissions.
          const std::lock_guard guideSubmitLock(s_dlfgGuideSubmitMutex);
          const auto& read = present.frameInterpolation.dlfgGuideRead;
          uint64_t completion = 0;
          if (read != nullptr) {
            auto& dlfg = m_device->getCommon()->metaDLFG();
            completion = ++dlfg.frameEndSemaphoreValue();
            commandList->trackResource<DxvkAccess::Read>(present.frameInterpolation.motionVectors->image());
            commandList->trackResource<DxvkAccess::Read>(present.frameInterpolation.depth->image());
            commandList->addSignalSemaphore(m_dlfgFrameEndSemaphore->handle(), completion);
          }
          commandList->endRecording();
          if (submitCommandList(commandList) && read != nullptr) {
            read->completionValue.store(completion, std::memory_order_release);
          }
        }
        commandList = nullptr;

        reflex.endOutOfBandRendering(present.present.cachedReflexFrameId);
        if (m_lastPresentStatus != VK_SUCCESS) {
          continue;
        }

        // The presents and the pacer job below wait on work that a failed acquire or submission never ran.
        if (m_lastPresentStatus != VK_SUCCESS) {
          continue;
        }

        // VK_NV_present_metering can burst/drop non-exclusive (windowed/borderless) multi-frame presents under
        // Lite Preset C even when presentConfigFeedback reports 0, so Lite Preset C falls back to the CPU frame
        // pacer unless we own FSE or allowWindowedPresentMetering is enabled. Full Preset A has ~6-8 ms of 4x
        // DLFG compute per batch, which hits a severe T >= (N+1) * t_DLFG queue-serialization floor under the
        // single-queue CPU pacer, so Preset A keeps hardware VK_NV_present_metering (still falling back to CPU
        // pacing automatically if presentConfigFeedback != 0).
        const bool isLitePreset = DxvkDLFG::litePreset();
        const bool allowHardwareMetering = m_info.appOwnedFSE || !isLitePreset || DlfgPacingOptions::allowWindowedPresentMetering();
        bool usePresentMetering = DxvkDLFG::enablePresentMetering() && allowHardwareMetering;
        {
          static int s_lastPacingMode = -1;
          const int pacingMode = (usePresentMetering ? 1 : 0) | ((m_info.appOwnedFSE ? 1 : 0) << 1) | ((isLitePreset ? 1 : 0) << 2) | (int(m_info.presentMode) << 3);
          if (pacingMode != s_lastPacingMode) {
            s_lastPacingMode = pacingMode;
            Logger::info(str::format("[DLFG] Frame pacing mode: ",
              usePresentMetering ? "hardware (VK_NV_present_metering)" : "CPU pacer",
              " (enablePresentMetering=", DxvkDLFG::enablePresentMetering() ? 1 : 0,
              " appOwnedFSE=", m_info.appOwnedFSE ? 1 : 0,
              " litePreset=", isLitePreset ? 1 : 0,
              " presentMode=", m_info.presentMode,
              " interpolatedFrames=", present.frameInterpolation.interpolatedFrameCount, ")"));
          }
        }
        uint64_t pacerSemaphoreValue = kPacerDoNotWait;
        VkSetPresentConfigNV presentMetering = {};

        if (usePresentMetering) {
          presentMetering.sType = VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV;
          presentMetering.pNext = nullptr;
          presentMetering.numFramesPerBatch = 1 + present.frameInterpolation.interpolatedFrameCount;
          presentMetering.presentConfigFeedback = 0;
          pacerSemaphoreValue = kPacerDoNotWait;
        }

        // present the first interpolated frame
        // if we're using CPU pacing, this frame is presented immediately;
        // if we're using hardware pacing, this present sends down the pacing info
        if (!submitPresent(interpolatedSwapchainImages[0], present, kPacerDoNotWait, true, usePresentMetering ? &presentMetering : nullptr)) {
          // got an error, bail until it's handled
          continue;
        }

        if (usePresentMetering) {
          static uint32_t s_lastMeteringFeedback = UINT32_MAX;
          if (presentMetering.presentConfigFeedback != s_lastMeteringFeedback) {
            s_lastMeteringFeedback = presentMetering.presentConfigFeedback;
            Logger::info(str::format("[DLFG] Present metering feedback=", presentMetering.presentConfigFeedback,
              " numFramesPerBatch=", presentMetering.numFramesPerBatch,
              " presentMode=", m_info.presentMode,
              " appOwnedFSE=", m_info.appOwnedFSE ? 1 : 0));
          }
          // if we tried present metering and it failed, fall back to CPU pacing
          if (presentMetering.presentConfigFeedback != 0) {
            usePresentMetering = false;
          }
        }

        if (!usePresentMetering) {
          // if we are using CPU pacing, kick off the pacer job for this frame
          // we have to do this before present, since VK overlays may assume
          // it's safe to idle the queue during present, which would otherwise cause
          // the GPU to get stuck waiting on the pacer job
          pacerSemaphoreValue = m_dlfgPacerSemaphoreValue;
          m_dlfgPacerSemaphoreValue += present.frameInterpolation.interpolatedFrameCount;

          assert(pacer.lastCmdListFence != nullptr);
          pacer.semaphoreSignalValue = pacerSemaphoreValue;
          pacer.interpolatedFrameCount = present.frameInterpolation.interpolatedFrameCount;
          {
            std::unique_lock<dxvk::mutex> lock(m_pacerThread.mutex);
            m_pacerQueue.push(pacer);
            m_pacerThread.condWorkAvailable.notify_all();
          }
        }

        // subsequent interpolated frames are paced
        // note that if we're using present metering, only the first frame gets the metering token
        // (and in that case, pacerSemaphoreValue is the do-not-wait token for the CPU pacer)
        for (uint32_t fgInterpolateIndex = 1; fgInterpolateIndex < present.frameInterpolation.interpolatedFrameCount; fgInterpolateIndex++) {
          if (!submitPresent(interpolatedSwapchainImages[fgInterpolateIndex], present, pacerSemaphoreValue, false, nullptr)) {
            // got an error, bail until it's handled
            continue;
          }

          if (!usePresentMetering) {
            pacerSemaphoreValue++;
          }
        }

        // do the rendered frame blit into the swapchain
        if (!swapchainAcquire(renderedSwapchainImage)) {
          // got an error, bail until it's handled
          continue;
        }

        commandList = m_dlfgCommandLists.nextCmdList();
        blitRenderedFrame(commandList, renderedSwapchainImage, present, true);

        commandList->addSignalSemaphore(backbufferSignalSemaphore);
        commandList->endRecording();
        if (!submitCommandList(commandList)) {
          continue;
        }
        commandList = nullptr;

        // rendered frame present
        if (!submitPresent(renderedSwapchainImage, present, pacerSemaphoreValue, false, nullptr)) {
          // got an error, bail until it's handled
          continue;
        }

        if (!usePresentMetering) {
          pacerSemaphoreValue++;
          assert(pacerSemaphoreValue == m_dlfgPacerSemaphoreValue);
        }
      } else {
        // FG was enabled but no interpolation info, present the backbuffer without FG

        if (!swapchainAcquire(renderedSwapchainImage)) {
          // got an error, bail until it's handled
          commandList->reset();
          continue;
        }

        blitRenderedFrame(commandList, renderedSwapchainImage, present, false);

        commandList->addSignalSemaphore(backbufferSignalSemaphore);
        commandList->endRecording();
        if (!submitCommandList(commandList)) {
          continue;
        }
        commandList = nullptr;

        // rendered frame present
        if (!submitPresent(renderedSwapchainImage, present, kPacerDoNotWait, false, nullptr)) {
          // got an error, bail until it's handled
          continue;
        }
      }
    }
  }

  void DxvkDLFGPresenter::runPacerThread() {
    ScopedCpuProfileZone();
    env::setThreadName("dxvk-dlfg-pacer");

    std::unique_lock<dxvk::mutex> lock(m_pacerThread.mutex);

    Rc<DxvkDLFGTimestampQueryPool> queryPoolDLFG = m_device->getCommon()->metaDLFG().getDLFGQueryPool();

    VkPhysicalDeviceLimits limits = m_device->adapter()->deviceProperties().limits;
    const double nsPerGpuIncrement = limits.timestampPeriod;

    const int64_t qpcIncrementsPerSecond = high_resolution_clock::getFrequency();
    const double qpcIncrementsPerNs = double(qpcIncrementsPerSecond) / 1000000000.0;
    const double nsPerQpcIncrement = 1000000000.0 / double(qpcIncrementsPerSecond);

    uint64_t referenceTimestampGpu = 0;
    uint64_t referenceTimestampQpc = 0;
    uint64_t referenceMaxDeviation = 0;

    auto signalPresentSemaphore = [&](uint64_t value) {
      VkSemaphoreSignalInfo info;
      info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
      info.pNext = nullptr;
      info.semaphore = m_dlfgPacerSemaphore->handle();
      info.value = value;
      VkResult res = m_device->vkd()->vkSignalSemaphore(m_device->handle(), &info);
      if (res != VK_SUCCESS) {
        Logger::err("DxvkDLFGPresenter::runPacerThread: vkSignalSemaphore failed");
      }
    };

    auto calibrateTimestamps = [&]() {
      VkCalibratedTimestampInfoEXT info[2] = {
        {
          VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT,
          nullptr,
          VK_TIME_DOMAIN_DEVICE_EXT,
        }, {
          VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT,
          nullptr,
          VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT,
        }
      };

      uint64_t timestamps[2];
      VkResult res;
      res = m_device->vkd()->vkGetCalibratedTimestampsEXT(m_device->handle(),
                                                          2,
                                                          info,
                                                          timestamps, &referenceMaxDeviation);
      if (res != VK_SUCCESS) {
        throw DxvkError("DxvkDLFGPresenter::runPacerThread(): vkGetCalibratedTimestampsEXT failed");
      }

      referenceTimestampGpu = timestamps[0];
      referenceTimestampQpc = timestamps[1];
    };

    auto qpcTicksToNs = [&](int64_t ticks) -> double {
      return ticks * nsPerQpcIncrement;
    };

    auto nsToQpcTicks = [&](double ns) -> uint64_t {
      return uint64_t(ns * qpcIncrementsPerNs);
    };

    auto gpuTicksToNs = [&](uint64_t ticks) -> double {
      return ticks * nsPerGpuIncrement;
    };

    auto nsToMs = [](double ns) -> double {
      return ns / 1000000.0;
    };

    auto msToNs = [](double ms) -> double {
      return ms * 1e6;
    };

    auto gpuTicksToQpc = [&](uint64_t gpuTicks) -> int64_t {
      double deltaToReferenceNs;
      int64_t deltaToReferenceQpcTicks;
      
      if (gpuTicks > referenceTimestampGpu) {
        deltaToReferenceNs = gpuTicksToNs(gpuTicks - referenceTimestampGpu);
        deltaToReferenceQpcTicks = nsToQpcTicks(deltaToReferenceNs);
        return referenceTimestampQpc + deltaToReferenceQpcTicks;
      } else {
        deltaToReferenceNs = gpuTicksToNs(referenceTimestampGpu - gpuTicks);
        deltaToReferenceQpcTicks = nsToQpcTicks(deltaToReferenceNs);
        return referenceTimestampQpc - deltaToReferenceQpcTicks;
      }
    };

    uint64_t lastFrameDlfgEndGpuTicks = 0;

    while (!m_pacerThread.stopped.load()) {
      {
        ScopedCpuProfileZoneN("DLFG pacer: wait");
        m_pacerThread.condWorkAvailable.wait(lock, [this] { return m_pacerThread.stopped.load() || !m_pacerQueue.empty(); });
      }

      if (m_pacerThread.stopped.load()) {
        break;
      }

      PacerJob pacer = std::move(m_pacerQueue.front());
      lock.unlock();

      uint64_t dlfgTimestamp = 0;
      bool pacerActive = true;

      // wait on the GPU and read back timestamp query
      {
        ScopedCpuProfileZoneN("DLFG pacer: query readback");

        // instead of using the WAIT bit for GetQueryPoolResults, wait on a fence that resolves after the query results
        // this ensures we can timeout if the queries don't resolve, instead of hanging forever
        VkResult res = m_device->vkd()->vkWaitForFences(m_device->handle(), 1, &pacer.lastCmdListFence, VK_TRUE, 1000000000);

        if (res != VK_SUCCESS) {
          Logger::warn("DLFG pacer: fence timed out");
          lastFrameDlfgEndGpuTicks = 0;
          pacerActive = false;
        } else {
          pacerActive = queryPoolDLFG->readTimestamp(&dlfgTimestamp, pacer.dlfgQueryIndex);

          if (lastFrameDlfgEndGpuTicks == 0) {
            lastFrameDlfgEndGpuTicks = dlfgTimestamp;
            // no data for previous frame available, do not pace this frame
            pacerActive = false;
          }
        }
      }

      if (pacerActive) {
        {
          ScopedCpuProfileZoneN("DLFG pacer: timestamp calibration");
          calibrateTimestamps();
        }

        const double frameToFrame = nsToMs(gpuTicksToNs(dlfgTimestamp - lastFrameDlfgEndGpuTicks));
        ProfilerPlotValue("DLFG pacer: frame-to-frame time (ms)", frameToFrame);

        // this determines the maximum amount of time we're willing to sleep, as a backstop in case something goes wrong
        // this is based on the minimum input frame rate required for FG; our max sleep time is 2x that value to provide
        // enough margin for variance in frame times
        constexpr double kMinOutputFPS = 20;
        constexpr double kMaxFrameTimeMs = 2000.0 / kMinOutputFPS;

        // skip the pacer logic if the timestamps don't make sense
        if (frameToFrame > 0.0 && frameToFrame < kMaxFrameTimeMs) {
          // time the present to land at the halfway point between the two DLFG interpolated frames
          const uint64_t frameTimeGpuTicks = dlfgTimestamp - lastFrameDlfgEndGpuTicks;
          uint64_t deltaGpuPresentTicks = frameTimeGpuTicks / (1 + pacer.interpolatedFrameCount);

          const double deltaPresentNs = gpuTicksToNs(deltaGpuPresentTicks);
          const double deltaPresentQpcNs = qpcTicksToNs(gpuTicksToQpc(dlfgTimestamp + deltaGpuPresentTicks * pacer.interpolatedFrameCount) - high_resolution_clock::getCounter());
          ProfilerPlotValue("DLFG pacer: measured GPU sleep time (ms)", nsToMs(deltaPresentNs));
          ProfilerPlotValue("DLFG pacer: remaining CPU sleep time (ms)", nsToMs(deltaPresentQpcNs));

          for (uint32_t frameIndex = 0; frameIndex < pacer.interpolatedFrameCount; frameIndex++) {

            // ignore sleeps longer than kMaxFrameTimeMs in case something goes wrong with the math above
            if (deltaPresentQpcNs < msToNs(kMaxFrameTimeMs)) {
              // convert the GPU timestamp to a CPU timestamp
              const int64_t targetQpcPresentTicks = gpuTicksToQpc(dlfgTimestamp + deltaGpuPresentTicks * (frameIndex+1));

              ScopedCpuProfileZoneN("DLFG pacer: sleep");
              while (high_resolution_clock::getCounter() < targetQpcPresentTicks) {
                _mm_pause();
              }

              // signal the present semaphore
              {
                ScopedCpuProfileZoneN("DLFG pacer: signal semaphore");
                signalPresentSemaphore(pacer.semaphoreSignalValue + frameIndex);
              }
            } else {
              pacerActive = false;
            }
          }

          lastFrameDlfgEndGpuTicks = dlfgTimestamp;
        } else {
          // timings don't make sense, reset history
          lastFrameDlfgEndGpuTicks = 0;
          pacerActive = false;
        }
      }

      ProfilerPlotValueI64("DLFG pacer: active", pacerActive ? 1 : 0);

      // if the pacer was inactive, signal all semaphores here to ensure forward progress
      if (!pacerActive) {
        for (uint32_t frameIndex = 0; frameIndex < pacer.interpolatedFrameCount; frameIndex++) {
          ScopedCpuProfileZoneN("DLFG pacer (inactive): signal semaphore");
          signalPresentSemaphore(pacer.semaphoreSignalValue + frameIndex);
        }
      }

      lock.lock();
      m_pacerQueue.pop();
      m_pacerThread.condWorkConsumed.notify_all();
    }

    // release all pending frames in the queue before leaving
    assert(lock.owns_lock());

    while (m_pacerQueue.size()) {
      PacerJob pacer = std::move(m_pacerQueue.front());

      for (uint32_t frameIndex = 0; frameIndex < pacer.interpolatedFrameCount; frameIndex++) {
        signalPresentSemaphore(pacer.semaphoreSignalValue + frameIndex);
      }

      m_pacerQueue.pop();
      m_pacerThread.condWorkConsumed.notify_all();
    }
  }

  DxvkDLFGCommandList::DxvkDLFGCommandList(DxvkDevice* device, bool graphicsQueue)
    : m_device(device)
    , m_graphicsQueue(graphicsQueue) {
    VkCommandPoolCreateInfo poolInfo;
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.pNext = nullptr;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queue().queueFamily;

    if (m_device->vkd()->vkCreateCommandPool(m_device->handle(), &poolInfo, nullptr, &m_cmdPool) != VK_SUCCESS) {
      throw DxvkError("DxvkDLFGCommandList: failed to create command pool");
    }

    VkCommandBufferAllocateInfo cmdInfo;
    cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdInfo.pNext = nullptr;
    cmdInfo.commandPool = m_cmdPool;
    cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdInfo.commandBufferCount = 1;
    
    if (m_device->vkd()->vkAllocateCommandBuffers(m_device->handle(), &cmdInfo, &m_cmdBuf) != VK_SUCCESS) {
      throw DxvkError("DxvkDLFGCommandList: failed to create command list");
    }
  }

  DxvkDLFGCommandList::~DxvkDLFGCommandList() {
    m_resources.reset();
    if (m_cmdPool) {
      m_device->vkd()->vkDestroyCommandPool(m_device->handle(), m_cmdPool, nullptr);
      m_cmdPool = nullptr;
      m_cmdBuf = nullptr;
    }
  }

  void DxvkDLFGCommandList::beginRecording() {
    assert(m_cmdPool);
    assert(m_cmdBuf);
    
    VkCommandBufferBeginInfo info;
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.pNext = nullptr;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    info.pInheritanceInfo = nullptr;

    if (m_device->vkd()->vkBeginCommandBuffer(m_cmdBuf, &info) != VK_SUCCESS) {
      Logger::err("DxvkDLFGCommandList::beginRecording: vkBeginCommandBuffer failed");
    }
  }

  void DxvkDLFGCommandList::endRecording() {
    TracyVkCollect(queue().tracyCtx, m_cmdBuf);

    if (m_device->vkd()->vkEndCommandBuffer(m_cmdBuf) != VK_SUCCESS) {
      Logger::err("DxvkDLFGCommandList::endRecording: vkEndCommandBuffer failed");
    }
  }

  const DxvkDeviceQueue& DxvkDLFGCommandList::queue() const {
    return m_graphicsQueue ? m_device->queues().graphics : m_device->queues().__DLFG_QUEUE;
  }

  void DxvkDLFGCommandList::addWaitSemaphore(VkSemaphore sem, uint64_t value) {
    assert(m_numWaitSemaphores < kMaxSemaphores);

    if (sem) {
      m_waitSemaphores[m_numWaitSemaphores] = sem;
      m_waitSemaphoreValues[m_numWaitSemaphores] = value;
      ++m_numWaitSemaphores;
    }
  }

  void DxvkDLFGCommandList::addSignalSemaphore(VkSemaphore sem, uint64_t value) {
    assert(m_numSignalSemaphores < kMaxSemaphores);

    if (sem) {
      m_signalSemaphores[m_numSignalSemaphores] = sem;
      m_signalSemaphoreValues[m_numSignalSemaphores] = value;
      ++m_numSignalSemaphores;
    }
  }

  void DxvkDLFGCommandList::setSignalFence(VkFence fence) {
    assert(!m_signalFence);
    assert(fence);
    m_signalFence = fence;
  }

  DxvkDLFGCommandListArray::DxvkDLFGCommandListArray(DxvkDevice* device, uint32_t numCmdLists, bool graphicsQueue)
    : m_device(device)
    , m_graphicsQueue(graphicsQueue) {
    m_commandLists.resize(dxvk::kMaxFramesInFlight * numCmdLists);
    m_fences.resize(dxvk::kMaxFramesInFlight * numCmdLists);
  }

  DxvkDLFGCommandList *DxvkDLFGCommandListArray::nextCmdList() {
    ScopedCpuProfileZone();

    // note: we can't create this in the ctor as our parent object is constructed before the VK device is created
    if (m_commandLists[m_currentCommandListIndex] == nullptr) {
      m_commandLists[m_currentCommandListIndex] = new DxvkDLFGCommandList(m_device, m_graphicsQueue);
      m_fences[m_currentCommandListIndex] = new RtxFence(m_device);
    }

    DxvkDLFGCommandList *ret = m_commandLists[m_currentCommandListIndex].ptr();
    VkFence fence = m_fences[m_currentCommandListIndex]->handle();
    assert(fence);
    VkResult res = m_device->vkd()->vkWaitForFences(m_device->handle(), 1, &fence, VK_TRUE, 1'000'000'000ull);
    if (res != VK_SUCCESS) {
      ONCE(Logger::err("DxvkDLFGCommandListArray::nextCmdList: vkWaitForFences failed"));
    }

    res = m_device->vkd()->vkResetFences(m_device->handle(), 1, &fence);
    assert(res == VK_SUCCESS);
    
    ret->reset();
    ret->setSignalFence(m_fences[m_currentCommandListIndex]->handle());
    ret->beginRecording();
    
    m_currentCommandListIndex = (m_currentCommandListIndex + 1) % m_commandLists.size();

    return ret;
  }

  DxvkDLFGTimestampQueryPool::DxvkDLFGTimestampQueryPool(DxvkDevice* device, const uint32_t numQueries)
    : m_device(device)
    , m_queryPoolSize(numQueries) {

    VkQueryPoolCreateInfo info;
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.pNext = nullptr;
    info.flags = 0;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = numQueries;
    info.pipelineStatistics = 0;

    VkResult res;
    res = m_device->vkd()->vkCreateQueryPool(m_device->handle(), &info, nullptr, &m_queryPool);
    if (res != VK_SUCCESS) {
      throw DxvkError("DxvkDLFGTimestampQueryPool: vkCreateQueryPool failed");
    }

    m_device->vkd()->vkResetQueryPool(m_device->handle(), m_queryPool, 0, numQueries);
  }

  DxvkDLFGTimestampQueryPool::~DxvkDLFGTimestampQueryPool() {
    if (m_queryPool) {
      m_device->vkd()->vkDestroyQueryPool(m_device->handle(), m_queryPool, nullptr);
      m_queryPool = nullptr;
    }
  }

  uint32_t DxvkDLFGTimestampQueryPool::writeTimestamp(VkCommandBuffer cmdList, VkPipelineStageFlagBits stage) {
    assert(m_queryPool);

    uint32_t idx = m_nextQueryIndex;
    m_device->vkd()->vkCmdResetQueryPool(cmdList, m_queryPool, idx, 1);
    m_device->vkd()->vkCmdWriteTimestamp(cmdList, stage, m_queryPool, idx);

    m_nextQueryIndex = (m_nextQueryIndex + 1) % m_queryPoolSize;
    return idx;
  }

  bool DxvkDLFGTimestampQueryPool::readTimestamp(uint64_t* queryResult, uint32_t queryIndex) {
    VkResult res;

    res = m_device->vkd()->vkGetQueryPoolResults(m_device->handle(),
                                                 m_queryPool,
                                                 queryIndex,
                                                 1,
                                                 sizeof(uint64_t),
                                                 queryResult,
                                                 sizeof(uint64_t),
                                                 VK_QUERY_RESULT_64_BIT);

    if (res != VK_SUCCESS) {
      return false;
    }

    return true;
  }

  DxvkDLFG::DxvkDLFG(DxvkDevice* device)
    : CommonDeviceObject(device)
    // xxxnsubtil: use swapchain frame count here
    , m_dlfgEvalCommandLists(device, 1)
    , m_dlfgFrameEndSemaphore(RtxSemaphore::createTimeline(device, "DLFG frame end"))
    , m_currentDisplaySize{0, 0} {

    s_dlfgPreset = litePreset() ? kLitePreset : kFullPreset;
    m_queryPoolDLFG = new DxvkDLFGTimestampQueryPool(m_device, kMaxFramesInFlight);

    if (!supportsPresentMetering()) {
      Logger::warn("NV_present_metering extension not supported");
      enablePresentMetering.setDeferred(false);
    }
  }

  void DxvkDLFG::onDestroy() {
    if (m_dlfgContext) {
      m_dlfgContext->releaseNGXFeature();
    }
    m_dlfgContext = nullptr;
    m_queryPoolDLFG = nullptr;
    {
      std::lock_guard<std::mutex> lock(s_uiCompositorMutex);
      if (s_uiCompositor && s_uiCompositor->device() == m_device) {
        s_uiCompositor.reset();
      }
    }
    {
      std::lock_guard<std::mutex> lock(m_hudLessMutex);
      m_hudLessFormat = VK_FORMAT_UNDEFINED;
      m_hudLessExtent = { 0, 0 };
      m_hudLessRing = {};
    }
    {
      std::lock_guard<std::mutex> lock(m_zeroGuidesMutex);
      m_zeroMvView = nullptr;
      m_zeroMvImage = nullptr;
      m_zeroDepthView = nullptr;
      m_zeroDepthImage = nullptr;
    }
  }

  bool DxvkDLFG::supportsDLFG() {
    return m_device->getCommon()->metaNGXContext().supportsDLFG();
  }

  const std::string& DxvkDLFG::getDLFGNotSupportedReason() {
    return m_device->getCommon()->metaNGXContext().getDLFGNotSupportedReason();
  }

  void DxvkDLFG::setDisplaySize(uint2 displaySize) {
    if (m_currentDisplaySize[0] != displaySize.x ||
        m_currentDisplaySize[1] != displaySize.y) {
      m_currentDisplaySize[0] = displaySize.x;
      m_currentDisplaySize[1] = displaySize.y;
      m_contextDirty = true;
    }
  }

  void DxvkDLFG::setHudLessFormat(VkFormat format, VkColorSpaceKHR colorSpace, VkExtent2D extent) {
    std::lock_guard<std::mutex> lock(m_hudLessMutex);
    m_hudLessFormat = supportsDlfgHudLessCopy(format, colorSpace) ? format : VK_FORMAT_UNDEFINED;
    m_hudLessColorSpace = colorSpace;
    m_hudLessExtent = extent;
  }

  Rc<DxvkImage> DxvkDLFG::copyHudLessColor(Rc<DxvkContext> ctx, const Rc<DxvkImage>& source) {
    std::lock_guard<std::mutex> lock(m_hudLessMutex);
    if (!useHudLessColor() || m_hudLessFormat == VK_FORMAT_UNDEFINED ||
        m_hudLessExtent.width == 0 || m_hudLessExtent.height == 0 || source == nullptr) {
      return nullptr;
    }

    HudLessSlot& slot = m_hudLessRing[m_hudLessIndex];
    m_hudLessIndex = (m_hudLessIndex + 1) % kHudLessRingSize;
    const VkExtent3D extent = { m_hudLessExtent.width, m_hudLessExtent.height, 1 };

    if (slot.image == nullptr || slot.image->info().extent != extent || slot.image->info().format != m_hudLessFormat) {
      DxvkImageCreateInfo desc;
      desc.type = VK_IMAGE_TYPE_2D;
      desc.format = m_hudLessFormat;
      desc.flags = 0;
      desc.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      desc.extent = extent;
      desc.numLayers = 1;
      desc.mipLevels = 1;
      desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      desc.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      desc.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      desc.tiling = VK_IMAGE_TILING_OPTIMAL;
      desc.layout = VK_IMAGE_LAYOUT_UNDEFINED;
      desc.shared = VK_FALSE;
      desc.shareWithDlfgQueue = true;

      slot.image = m_device->createImage(desc, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXRenderTarget, "dlfg hud-less color");
      ctx->changeImageLayout(slot.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

      DxvkImageViewCreateInfo viewInfo;
      viewInfo.type = VK_IMAGE_VIEW_TYPE_2D;
      viewInfo.format = m_hudLessFormat;
      viewInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      viewInfo.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      viewInfo.minLevel = 0;
      viewInfo.numLevels = 1;
      viewInfo.minLayer = 0;
      viewInfo.numLayers = 1;
      slot.view = m_device->createImageView(slot.image, viewInfo);
    }

    const VkExtent3D sourceExtent = source->info().extent;
    const bool sameSize = sourceExtent.width == extent.width && sourceExtent.height == extent.height;
    RtxContext::blitImageHelper(ctx, source, slot.image, sameSize ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    return slot.image;
  }

  Rc<DxvkImageView> DxvkDLFG::getHudLessView(const Rc<DxvkImage>& image) const {
    if (image == nullptr) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(m_hudLessMutex);
    for (const auto& slot : m_hudLessRing) {
      if (slot.image == image) {
        return slot.view;
      }
    }
    return nullptr;
  }

  bool DxvkDLFG::getOrCreateZeroMotionGuides(Rc<DxvkContext> ctx,
                                             VkExtent3D extent,
                                             Rc<DxvkImageView>& outMotionVectors,
                                             Rc<DxvkImageView>& outDepth) {
    if (ctx == nullptr || extent.width == 0 || extent.height == 0) {
      return false;
    }
    extent.depth = 1;

    std::lock_guard<std::mutex> lock(m_zeroGuidesMutex);
    const bool needsAlloc = (m_zeroMvImage == nullptr || m_zeroDepthImage == nullptr ||
                             m_zeroMvImage->info().extent != extent ||
                             m_zeroDepthImage->info().extent != extent);
    if (needsAlloc) {
      auto createGuide = [&](VkFormat format, const char* name,
                             Rc<DxvkImage>& dstImg, Rc<DxvkImageView>& dstView,
                             const VkClearColorValue& clearVal) -> bool {
        DxvkImageCreateInfo desc = {};
        desc.type               = VK_IMAGE_TYPE_2D;
        desc.format             = format;
        desc.flags              = 0;
        desc.sampleCount        = VK_SAMPLE_COUNT_1_BIT;
        desc.extent             = extent;
        desc.numLayers          = 1;
        desc.mipLevels          = 1;
        desc.usage              = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.stages             = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        desc.access             = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        desc.tiling             = VK_IMAGE_TILING_OPTIMAL;
        desc.layout             = VK_IMAGE_LAYOUT_UNDEFINED;
        desc.shared             = VK_FALSE;
        desc.shareWithDlfgQueue = true;

        dstImg = m_device->createImage(desc, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
          DxvkMemoryStats::Category::RTXRenderTarget, name);
        if (dstImg == nullptr) {
          dstView = nullptr;
          return false;
        }

        const VkImageSubresourceRange fullRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        ctx->clearColorImage(dstImg, clearVal, fullRange);
        ctx->changeImageLayout(dstImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        DxvkImageViewCreateInfo viewInfo = {};
        viewInfo.type      = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format    = format;
        viewInfo.usage     = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        viewInfo.aspect    = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.minLevel  = 0;
        viewInfo.numLevels = 1;
        viewInfo.minLayer  = 0;
        viewInfo.numLayers = 1;
        dstView = m_device->createImageView(dstImg, viewInfo);
        return dstView != nullptr;
      };

      const VkClearColorValue zeroMv    = { { 0.0f, 0.0f, 0.0f, 0.0f } };
      const VkClearColorValue flatDepth = { { 0.5f, 0.0f, 0.0f, 0.0f } };
      if (!createGuide(VK_FORMAT_R16G16_SFLOAT, "dlfg 2d zero motion", m_zeroMvImage, m_zeroMvView, zeroMv) ||
          !createGuide(VK_FORMAT_R32_SFLOAT,    "dlfg 2d flat depth",  m_zeroDepthImage, m_zeroDepthView, flatDepth)) {
        m_zeroMvView = nullptr;
        m_zeroMvImage = nullptr;
        m_zeroDepthView = nullptr;
        m_zeroDepthImage = nullptr;
        return false;
      }
    }

    outMotionVectors = m_zeroMvView;
    outDepth = m_zeroDepthView;
    return (outMotionVectors != nullptr && outDepth != nullptr);
  }

  // note: we expect that the input semaphore is already waited on by commandList
  bool DxvkDLFG::dispatch(Rc<DxvkContext> ctx,
                          DxvkDLFGCommandList* commandList,
                          const RtCamera& camera,
                          Rc<DxvkImageView> outputImage,                       // VK_IMAGE_LAYOUT_GENERAL
                          Rc<DxvkImageView> colorBuffer,                       // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                          Rc<DxvkImageView> primaryScreenSpaceMotionVector,    // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                          Rc<DxvkImageView> primaryDepth,                      // VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                          uint32_t interpolatedFrameIndex,                     // starts at 0
                          uint32_t interpolatedFrameCount,                     // total number of frames we will interpolate before the next rendered frame
                          bool resetHistory,
                          Rc<DxvkImageView> hudLessColor) {
    ScopedCpuProfileZone();

    commandList->trackResource<DxvkAccess::Read>(primaryScreenSpaceMotionVector);
    commandList->trackResource<DxvkAccess::Read>(primaryDepth);
    if (hudLessColor != nullptr) {
      commandList->trackResource<DxvkAccess::Read>(hudLessColor->image());
      commandList->trackResource<DxvkAccess::Read>(hudLessColor);
    }

    // All generated frames are recorded before the batch is submitted.
    // Recreating mid-batch could release resources used by unsubmitted commands.
    // vkQueueWaitIdle only waits for submitted work.
    if (interpolatedFrameIndex == 0) {
      const uint32_t requestedPreset = s_dlfgPresetRequest.exchange(0);
      if (requestedPreset && (requestedPreset != s_dlfgPreset.load() || m_hasDLFGFailed)) {
        if (m_device->vkd()->vkQueueWaitIdle(m_device->queues().__DLFG_QUEUE.queueHandle) != VK_SUCCESS) {
          setFailed("The frame generation queue could not be drained to switch the preset.");
          return false;
        }
        s_dlfgPreset = requestedPreset;
        m_dlfgContext.reset();
        m_hasDLFGFailed = false;
        Logger::info(str::format("DLFG runtime preset: recreating FG for ", getPresetName()));
      }
    }

    if (m_hasDLFGFailed) {
      return false;
    }

    if (!m_dlfgContext) {
      m_dlfgContext = m_device->getCommon()->metaNGXContext().createDLFGContext();
      m_contextDirty = true;
      if (!m_dlfgContext) {
        setFailed("The NGX frame generation context could not be created. The NGX log lines above have the cause.");
        return false;
      }
    }

    // check if the output extents have changed
    VkExtent3D outputExtent = outputImage->imageInfo().extent;
    if (outputExtent.width != m_currentDisplaySize[0] ||
        outputExtent.height != m_currentDisplaySize[1]) {
      // note: this is the size of the window client area, which isn't necessarily the same as the D3D9 swapchain size
      setDisplaySize(uint2(outputExtent.width, outputExtent.height));
      m_contextDirty = true;
    }

    if (m_contextDirty) {
      assert(m_dlfgContext != nullptr);

      if (m_device->vkd()->vkQueueWaitIdle(m_device->queues().__DLFG_QUEUE.queueHandle) != VK_SUCCESS) {
        setFailed("The frame generation queue could not be drained to resize the frame generation feature.");
        return false;
      }

      m_dlfgContext->releaseNGXFeature();
      if (!m_dlfgContext->initialize(ctx,
                                commandList->getCmdBuffer(),
                                m_currentDisplaySize,
                                outputImage->info().format,
                                s_dlfgPreset.load() == kLitePreset)) {
        setFailed(str::format("The NGX frame generation feature could not be initialized for ",
          m_currentDisplaySize[0], "x", m_currentDisplaySize[1], ", preset ", getPresetName(), "."));
        return false;
      }
      m_contextDirty = false;
      resetHistory = true;
    }

    NGXDLFGContext::EvaluateResult res;

    commandList->trackResource<DxvkAccess::Write>(outputImage);
    commandList->trackResource<DxvkAccess::Read>(colorBuffer);

    {
      ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG evaluate");

      assert(m_dlfgContext != nullptr);

      DlfgUiCompositor* uiCompositor = nullptr;
      if (hudLessColor != nullptr && DlfgPacingOptions::uiRecompositePass()) {
        std::lock_guard<std::mutex> lock(s_uiCompositorMutex);
        if (!s_uiCompositor || s_uiCompositor->device() != m_device) {
          s_uiCompositor = std::make_unique<DlfgUiCompositor>(m_device);
        }
        if (s_uiCompositor->valid()) {
          uiCompositor = s_uiCompositor.get();
        }
      }

      const bool usePostUiComposite = (uiCompositor != nullptr);
      {
        static int s_lastUiCompMode = -1;
        const int curMode = usePostUiComposite ? 2 : (hudLessColor != nullptr ? 1 : 0);
        if (curMode != s_lastUiCompMode) {
          s_lastUiCompMode = curMode;
          Logger::info(str::format("[DLFG] UI protection mode: ",
            curMode == 2 ? (DlfgPacingOptions::fadeAwareUiComposite()
              ? "HUD-less interpolation + fade-aware post-DLFG UI composite"
              : "HUD-less interpolation + exact post-DLFG UI composite") :
            curMode == 1 ? "native DLSSG.HUDLess hint" : "pure 2D / direct backbuffer interpolation",
            " (", outputExtent.width, "x", outputExtent.height, ")"));
        }
      }

      // In post-DLFG UI composite mode, feed the pure HUD-less scene as pBackbuffer so DLSS-G
      // never warps or smears any 2D UI pixels, then restore exact UI pixels onto outputImage.
      res = m_dlfgContext->evaluate(Rc<DxvkContext>(ctx.ptr()),
                                                    commandList->getCmdBuffer(),
                                                    outputImage,
                                                    usePostUiComposite ? hudLessColor : colorBuffer,
                                                    primaryScreenSpaceMotionVector,
                                                    primaryDepth,
                                                    camera,
                                                    Vector2(1.0f, 1.0f),
                                                    interpolatedFrameIndex,
                                                    interpolatedFrameCount,
                                                    resetHistory,
                                                    usePostUiComposite ? Rc<DxvkImageView>(nullptr) : hudLessColor);

      switch (res) {
      case NGXDLFGContext::EvaluateResult::Failure:
        setFailed("The NGX frame generation evaluation failed.");
        return false;

      case NGXDLFGContext::EvaluateResult::Success:
        if (usePostUiComposite) {
          ScopedGpuProfileZone_Present(m_device, commandList->getCmdBuffer(), "DLFG UI composite");
          uiCompositor->dispatch(commandList->getCmdBuffer(),
                                 colorBuffer->handle(),
                                 hudLessColor->handle(),
                                 outputImage->handle(),
                                 outputExtent.width,
                                 outputExtent.height,
                                 interpolatedFrameIndex,
                                 interpolatedFrameCount,
                                 resetHistory,
                                 s_currentDlfgFrameId);
        }
        break;
      }
    }
    return true;
  }

  bool DxvkDLFG::supportsPresentMetering() const {
    return m_device->extensions().nvPresentMetering;
  }

  uint32_t DxvkDLFG::getMaxSupportedInterpolatedFrameCount() {
    return std::min(maxInterpolatedFrames(), m_device->getCommon()->metaNGXContext().dlfgMaxInterpolatedFrames());
  }

  uint32_t DxvkDLFG::getInterpolatedFrameCount() {
    return std::min(maxInterpolatedFrames(), getMaxSupportedInterpolatedFrameCount());
  }
} // namespace dxvk
