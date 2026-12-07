/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit SSSR Vulkan runtime: private hi-Z depth pyramid + hierarchical
 * reflection trace, recorded in place of the game's SSR ray-march dispatch.
 *
 * All private pipelines use one pipeline layout whose set 0 layout and push
 * constant ranges are the game's own (so the game's bound set 0, including the
 * dynamic b52 offset, stays valid) and whose set 1 holds the pyramid and the
 * trace parameters. No game state needs restoring afterwards.
 *
 * Optional reflection denoiser (AMD FidelityFX Reflection Denoiser port): the
 * trace also writes a guide (normal, roughness, depth) and RecordDenoise, called
 * in place of the game's SSR temporal filter later in the same command buffer,
 * runs reproject / prefilter / temporal resolve into the game's filtered image.
 */

#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <memory>

#include "sssr_state.hpp"

namespace renodx::games::detroitbecomehuman::dlss {

struct SssrRuntimeCreateInfo {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
};

// What the layer knows about the pipeline layout the game dispatches SSR with.
struct SssrGameLayout {
  VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
  std::array<VkPushConstantRange, 4u> push_constant_ranges = {};
  std::uint32_t push_constant_range_count = 0u;
};

struct SssrRecordInfo {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t groups_x = 0u;
  std::uint32_t groups_y = 0u;
  // Size of the game's SSR normal target; 0 = skip the normal capture.
  std::uint32_t normal_width = 0u;
  std::uint32_t normal_height = 0u;
  // true = write the denoiser guide; RecordDenoise is expected later in this command buffer.
  bool denoise = false;
  sssr::Constants constants = {};
  // Research builds (DETROIT_RT_POC): 0 = DGI's SSSR passes; 1 = the RT reflection pass everywhere;
  // 2 = the RT pass right of the split, after SSSR's or the game's trace. The RT pass uses none of
  // SSSR's passes or settings (`constants` is ignored); it shares the denoiser.
  std::uint32_t rt_mode = 0u;
};

// The game's SSR temporal dispatch (its set 0 still bound: binding 0 = this
// frame's trace result, 16 = filtered output, 19 = 8x8 tile flags).
struct SssrDenoiseRecordInfo {
  std::uint32_t width = 0u;   // size of the filtered output == the traced size
  std::uint32_t height = 0u;
};

class SssrRuntime final {
 public:
  SssrRuntime();
  ~SssrRuntime();

  SssrRuntime(const SssrRuntime&) = delete;
  SssrRuntime& operator=(const SssrRuntime&) = delete;
  SssrRuntime(SssrRuntime&&) = delete;
  SssrRuntime& operator=(SssrRuntime&&) = delete;

  // Loads procedures and checks format support. False = SSSR is unavailable.
  [[nodiscard]] bool Initialize(const SssrRuntimeCreateInfo& create_info);

  // Records the passes. All fallible work (pipelines, images, descriptors) is
  // done before the first command, so false means nothing was recorded.
  [[nodiscard]] bool Record(
      VkCommandBuffer command_buffer,
      const SssrGameLayout& game_layout,
      const SssrRecordInfo& info);

  // Records the reflection denoiser in place of the game's SSR temporal filter.
  // Succeeds only if this command buffer recorded a trace with the guide (Record
  // with info.denoise) of the same size; false = nothing recorded, the caller
  // lets the game's filter run.
  [[nodiscard]] bool RecordDenoise(
      VkCommandBuffer command_buffer,
      const SssrGameLayout& game_layout,
      const SssrDenoiseRecordInfo& info);

  // Short description of the last failure (empty if none). Not thread-safe;
  // intended for one-shot logging by the caller.
  [[nodiscard]] const char* LastError() const noexcept;

  void Shutdown() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace renodx::games::detroitbecomehuman::dlss
