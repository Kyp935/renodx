/*
 * SPDX-License-Identifier: MIT
 *
 * AMD FSR Frame Generation for Detroit (phase 4: one generated frame between every two
 * rendered frames, on the HDR10 swapchain).
 *
 * With FrameGeneration on at startup the add-on puts itself below ReShade in the Vulkan
 * layer chain (it swaps the loader's "next layer" link that ReShade reads during
 * vkCreateDevice). ReShade, RenoDX and the add-ons keep seeing the game's swapchain and
 * one present per game frame; ReShade's swapchain calls arrive here and are handed to
 * AMD's frame generation swapchain (amd_fidelityfx_framegeneration_vk.dll), which owns
 * the real swapchain. That DLL calls Vulkan through vulkan-1.dll, which would enter the
 * layer chain at the top again; its Vulkan imports are pointed at the layer below
 * ReShade instead (in memory only; the signed file is not changed), so AMD's own images,
 * command buffers and presents never pass through ReShade.
 *
 * Each upscaled frame, the upscaler path records AMD's "prepare" step (depth and motion
 * vectors) into the game's command buffer (RecordFrame). At the game's present, the
 * newest prepared frame that the game has submitted is configured for that present, and
 * AMD's swapchain generates the in-between frame from it. Presents without a fresh
 * prepared frame (menus, loading screens) show the game's frame only.
 *
 * Nothing here runs with FrameGeneration off.
 */

#pragma once

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include "fg_streamline.hpp"  // CameraMatrices

#include <array>
#include <cstdint>
#include <string>

namespace renodx::games::detroitbecomehuman::dlss::fg_swapchain {

struct DeviceSetup {
  VkInstance instance = VK_NULL_HANDLE;
  // The layer's own physical device and instance functions (not the application's:
  // AMD's DLL gets the application-level handle for the same GPU, see the .cpp).
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue game_queue = VK_NULL_HANDLE;
  std::uint32_t game_family = 0u;
  VkQueue present_queue = VK_NULL_HANDLE;
  std::uint32_t present_family = 0u;
  VkQueue acquire_queue = VK_NULL_HANDLE;
  std::uint32_t acquire_family = 0u;
  // Enabled at device creation for diagnosing GPU crashes (VK_NV_device_diagnostic_checkpoints,
  // VK_EXT_device_fault), when the GPU supports them.
  bool gpu_checkpoints = false;
  bool device_fault = false;
  // The loader's callback for dispatchable handles made below its entry points (AMD's
  // command buffers); null if the loader did not provide one.
  PFN_vkSetDeviceLoaderData set_loader_data = nullptr;
  // Replays the game's compute descriptor bindings in `command_buffer` (as tracked by the
  // layer above ReShade on the recording thread) after our own compute work there.
  // False if they are not known for this command buffer.
  bool (*replay_compute_bindings)(PFN_vkCmdBindDescriptorSets, VkCommandBuffer) = nullptr;
  // NVIDIA DLSS frame generation (fg_streamline.hpp) instead of AMD's: the layer below
  // ReShade is the same, but no AMD swapchain is made, and Streamline's queues (borrowed
  // from the game's, so shared) take turns with the game's calls on them.
  bool streamline = false;
  std::array<VkQueue, 4> streamline_queues = {};
  // Called once, at the game's first swapchain creation, before anything else happens
  // there: hands the device to Streamline (fg_streamline::ConnectDevice).
  void (*streamline_connect)() = nullptr;
};

// How Detroit's final pass encodes the shared HDR image for the screen, from the core
// add-on's settings (see detroit_fg_hudless_patch.comp.vk.glsl).
struct HudLessEncoding {
  bool limiter = false;        // RenoDX's peak limiter is active
  float peak_display = 0.f;    // its peak in display light (1.0 = 300 nits)
  bool to_bt2020 = true;       // BT.709 to BT.2020 (false: PsychoV wrote BT.2020 already)
};

// A game image the prepare step reads (through the game's own view), in the layout it
// has at that point of the game's command buffer. Detroit stores these bottom-up; they
// are flipped into private top-down copies before AMD reads them.
struct FrameImage {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageSubresourceRange range = {};
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};

// One upscaled frame, recorded right after the upscaler on the same command buffer.
struct FrameInputs {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  FrameImage depth;
  FrameImage motion_vectors;
  std::uint32_t render_width = 0u;
  std::uint32_t render_height = 0u;
  // The upscaler's output: the size of the game's picture (0 = unknown). Smaller than the screen when the picture is
  // pillarboxed or letterboxed (Aspect Ratio = Vanilla 16:9 on a 21:9 screen: 2560x1440 in the middle of 3440x1440);
  // frame generation then works on that area only (Dec 6 2026).
  std::uint32_t output_width = 0u;
  std::uint32_t output_height = 0u;
  // AMD's conventions: the same values the FSR upscaler gets.
  float jitter_x = 0.f;
  float jitter_y = 0.f;
  float motion_vector_scale_x = 0.f;
  float motion_vector_scale_y = 0.f;
  float camera_near = 0.1f;
  float camera_far = 10000.f;
  float fov_vertical = 1.0471976f;  // radians
  bool reset = false;
  // For NVIDIA DLSS (fg_streamline.hpp): Detroit's projection when the camera capture is
  // fresh (0 = unknown; reverse-Z, view_z = near / (depth + depth_c)), and whether the
  // motion vectors include the jitter (the DLSS setting).
  float tan_half_fov_x = 0.f;
  float tan_half_fov_y = 0.f;
  float depth_c = 0.f;
  bool motion_vectors_jittered = false;
  // For NVIDIA DLSS: the game's camera matrices for this frame (not valid with AMD).
  fg_streamline::CameraMatrices camera;
};

#ifdef DETROIT_UPSCALER_FSR

// Before vkCreateDevice: swaps the loader's next-layer link so ReShade's device calls
// come here first. Returns false and changes nothing when the link is unusable or a
// device was already set up.
bool InstallBelowReShade(VkLayerDeviceCreateInfo* link);

// vkCreateDevice failed and is retried without frame generation; the caller restores
// the loader's link.
void CancelInstall();

// After vkCreateDevice succeeded with the link installed.
void OnDeviceCreated(const DeviceSetup& setup);

// Before the device is destroyed: tears down any frame generation swapchain left.
void OnDeviceDestroyed(VkDevice device);

// True while a frame generation swapchain with a working frame generation context
// exists. A cheap check; false for the whole session with FrameGeneration off.
bool FrameGenerationReady();

// Records AMD's prepare step for one upscaled frame into the game's command buffer.
// Binds AMD's compute pipeline and descriptor sets: the caller restores the game's.
void RecordFrame(const FrameInputs& inputs);

// The game submitted `command_buffer` (from ReShade's execute_command_list event).
void OnGameSubmit(VkCommandBuffer command_buffer);

// The core add-on is recording one of Detroit's HDR passes into `command_buffer`: the
// scene tone mapping (`scene_composite`; the UI comes next) or the final CAS pass. Used
// for the HUD-less copy AMD gets (subtitles and menus stay sharp). Call only while
// FrameGenerationReady().
void OnHdrPass(VkCommandBuffer command_buffer, bool scene_composite, const HudLessEncoding& encoding);

// One line for the overlay: rendered and shown frame rates while frame generation runs,
// or why it is waiting. Without a frame generation swapchain: why the last swapchain
// stayed normal (runtime not available, a setup problem), or empty.
std::string StatusText();

// True while frame generation (AMD FSR or NVIDIA DLSS) adds a frame to every game
// present. Never blocks; false for the whole session with FrameGeneration off. Used by
// the frame limit (frame_limiter.hpp).
bool GeneratingNow();

// Dec 10 2026 review: the peak brightness the tone mapper really uses (Auto = the display's detected peak, or the
// Manual value), from the overlay's peak-brightness resolution. AMD frame generation reads the HDR10 back buffer with
// it; before, it read only the Manual key (ToneMapPeakNits). 0 = not known yet (then the ini key is used).
void SetEffectivePeakNits(float nits);

// NVIDIA DLSS frame generation: what Streamline gets as vkGetDeviceProcAddr. The layer
// below ReShade (as AMD's calls), with Streamline's calls on shared queues taking the
// queue's lock, the loader's data written into its queues and command buffers, and the
// debug-utils functions hidden. Valid after OnDeviceCreated with `streamline` set.
PFN_vkGetDeviceProcAddr StreamlineDeviceProcAddr();

// The application-level VkPhysicalDevice of the device's GPU (what vulkan-1.dll's own
// functions need). VK_NULL_HANDLE before OnDeviceCreated.
VkPhysicalDevice ApplicationPhysicalDevice();

// Video memory in use and Windows' budget for the game, as one log phrase ("video memory 5.10 GB in use, ...").
// For NVIDIA DLSS frame generation's summaries (Dec 7 2026: the low-VRAM investigation).
std::string VideoMemoryText();

// About once a second from NVIDIA DLSS frame generation's present: logs new video memory peaks and going over or back
// under Windows' budget (the AMD path already does this).
void CheckVideoMemory();

// True when video memory use is at least 256 MB under Windows' budget, or unknown (Dec 8 2026). Frame generation that
// paused after errors (a video memory shortage) tries again only then.
bool VideoMemoryHasRoom();

// Test build only (0 in a release): ReShade.ini [RENODX_DETROIT_FG] TestMemoryShortage = seconds of frame generation
// before one faked video memory shortage (Dec 8 2026), to see generation pause and come back. Read once.
std::uint32_t TestMemoryShortageSeconds();

#else

inline bool InstallBelowReShade(VkLayerDeviceCreateInfo*) { return false; }
inline void CancelInstall() {}
inline void OnDeviceCreated(const DeviceSetup&) {}
inline void OnDeviceDestroyed(VkDevice) {}
inline bool FrameGenerationReady() { return false; }
inline void RecordFrame(const FrameInputs&) {}
inline void OnGameSubmit(VkCommandBuffer) {}
inline void OnHdrPass(VkCommandBuffer, bool, const HudLessEncoding&) {}
inline std::string StatusText() { return {}; }
inline bool GeneratingNow() { return false; }
inline void SetEffectivePeakNits(float) {}
inline PFN_vkGetDeviceProcAddr StreamlineDeviceProcAddr() { return nullptr; }
inline VkPhysicalDevice ApplicationPhysicalDevice() { return VK_NULL_HANDLE; }
inline std::string VideoMemoryText() { return {}; }
inline void CheckVideoMemory() {}
inline bool VideoMemoryHasRoom() { return true; }
inline std::uint32_t TestMemoryShortageSeconds() { return 0u; }

#endif

}  // namespace renodx::games::detroitbecomehuman::dlss::fg_swapchain
