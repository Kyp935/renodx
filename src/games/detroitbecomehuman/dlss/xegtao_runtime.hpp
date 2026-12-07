/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit XeGTAO Vulkan runtime: replaces the result of the game's HBAO with
 * XeGTAO. Two recording points, both inside the game's own command stream:
 *
 *  - Trace, right after the game's HBAO dispatch (0x2D2071B2): depth MIP
 *    prefilter + XeGTAO main pass into private images. The game's HBAO still
 *    runs, so its packed depth+AO and tile images stay valid for any reader.
 *  - Resolve, in place of the game's HBAO blur (0xE9DF0773): XeGTAO denoise
 *    written into the game's OutOcclusion, which its lighting applies to
 *    ambient light only.
 *
 * Each recording point uses a pipeline layout whose set 0 layout and push
 * constant ranges are that dispatch's own (so the game's bound set 0 stays
 * valid and its images are read/written through it) and whose set 1 holds the
 * private images and parameters. No game state needs restoring afterwards.
 */

#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>

#include "xegtao_state.hpp"

namespace renodx::games::detroitbecomehuman::dlss {

struct XegtaoRuntimeCreateInfo {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
};

// What the layer knows about the pipeline layout of a hooked dispatch.
struct XegtaoGameLayout {
  VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
  std::array<VkPushConstantRange, 4u> push_constant_ranges = {};
  std::uint32_t push_constant_range_count = 0u;
};

struct XegtaoTraceRecordInfo {
  std::uint32_t depth_width = 0u;
  std::uint32_t depth_height = 0u;
  std::uint32_t ao_width = 0u;
  std::uint32_t ao_height = 0u;
  xegtao::Constants constants = {};
  // AO Temporal Filter (Dec 2 2026 evening): this frame's view -> the previous AO frame's view (rows of a 3x4, the
  // game's view space), from the game's S_PASS camera; false = unknown (the history starts again this frame).
  bool camera_step_valid = false;
  std::array<float, 12u> camera_step = {};
};

class XegtaoRuntime final {
 public:
  XegtaoRuntime();
  ~XegtaoRuntime();

  XegtaoRuntime(const XegtaoRuntime&) = delete;
  XegtaoRuntime& operator=(const XegtaoRuntime&) = delete;
  XegtaoRuntime(XegtaoRuntime&&) = delete;
  XegtaoRuntime& operator=(XegtaoRuntime&&) = delete;

  // Loads procedures and checks format support. False = XeGTAO is unavailable.
  [[nodiscard]] bool Initialize(const XegtaoRuntimeCreateInfo& create_info);

  // All fallible work (pipelines, images, descriptors) is done before the
  // first command, so false means nothing was recorded.
  [[nodiscard]] bool RecordTrace(
      VkCommandBuffer command_buffer,
      const XegtaoGameLayout& game_layout,
      const XegtaoTraceRecordInfo& info);
  [[nodiscard]] bool RecordResolve(
      VkCommandBuffer command_buffer,
      const XegtaoGameLayout& game_layout,
      std::uint32_t ao_width,
      std::uint32_t ao_height);

  // Short description of the last failure (empty if none).
  [[nodiscard]] const char* LastError() const noexcept;

  void Shutdown() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace renodx::games::detroitbecomehuman::dlss
