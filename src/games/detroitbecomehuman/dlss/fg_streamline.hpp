/*
 * SPDX-License-Identifier: MIT
 *
 * NVIDIA DLSS Frame Generation for Detroit, through NVIDIA's Streamline SDK (2.14.16).
 * Chosen with [renodx-preset1] FrameGeneration=2 ("NVIDIA DLSS"), read once at startup;
 * 1 is AMD FSR (fg_swapchain.hpp), 0 is off.
 *
 * Before the game's Vulkan device is created, NVIDIA's Streamline runtime is loaded from
 * the game folder (sl.interposer.dll, after checking NVIDIA's signature) and started in
 * manual-hooking mode, and ReShade.log gets whether DLSS Frame Generation can run on this
 * PC and what it needs from the device.
 *
 * Step 2: those needs are met. The game's instance asks for Vulkan 1.3 and
 * two more instance extensions (vulkan_layer.cpp, HookCreateInstance); the device gets
 * Streamline's extensions and features, and Streamline's queues are borrowed from the
 * game's. The add-on goes below ReShade (fg_swapchain.hpp, in its NVIDIA mode), and the
 * device is handed to Streamline (slSetVulkanInfo), whose Vulkan calls are pointed at the
 * layer below ReShade: its vulkan-1.dll lookups go through a patched GetProcAddress import
 * (in memory only; the signed files are not changed). The device is handed over at the
 * game's first swapchain (inside vkCreateDevice the loader has not set it up yet).
 *
 * Step 3: after that, the game's window surfaces are made through Streamline (it records
 * their window), and the game's HDR10 swapchain is made, presented and destroyed through
 * Streamline's (fg_swapchain.cpp, CreateThroughStreamline).
 *
 * Step 4: every rendered frame gets Streamline's constants (with the game's camera
 * matrices), the flipped depth and motion vectors and the HUD-less copy as tags, plus
 * Reflex and PC Latency markers, and DLSS Frame Generation is switched on in gameplay and
 * off without new frames (menus, pause, loading) or when the window is in the background.
 *
 * NVIDIA's files are not shipped with the mod; the user copies them into the game folder
 * (bin\x64 of NVIDIA's Streamline SDK: sl.interposer.dll, sl.common.dll, sl.dlss_g.dll,
 * sl.reflex.dll, sl.pcl.dll, nvngx_dlssg.dll). They are never rebuilt or modified.
 *
 * Nothing here runs unless NVIDIA DLSS was chosen at startup.
 */

#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace renodx::games::detroitbecomehuman::dlss::fg_streamline {

// What the probe needs from vkCreateDevice. Layer-level handles, with ReShade's
// instance functions (what vulkan_layer.cpp calls below its own hooks).
struct ProbeContext {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  // The device request as it goes to ReShade (the game's, with NGX's extensions).
  const VkDeviceCreateInfo* create_info = nullptr;
  // The instance extensions the game's instance was created with (empty if unknown).
  const std::string* instance_extensions = nullptr;  // space-separated
  // The Vulkan version the instance was created for (raised to 1.3 with NVIDIA DLSS).
  std::uint32_t instance_api_version = 0u;
};

// What Streamline needs from the device (DLSS Frame Generation, Reflex and PC Latency
// together), when it can run here.
struct DeviceNeeds {
  bool attach = false;  // supported, and every need below is one the add-on can meet
  std::vector<std::string> device_extensions;
  // Vulkan 1.2 / 1.3 / optical flow features.
  bool timeline_semaphore = false;
  bool descriptor_indexing = false;
  bool buffer_device_address = false;
  bool synchronization2 = false;
  bool optical_flow = false;
  std::uint32_t graphics_queues = 0u;
  std::uint32_t compute_queues = 0u;
  std::uint32_t optical_flow_queues = 0u;
};

// The device as created, and where Streamline's queues are (borrowed from the game's).
struct AttachInfo {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice app_physical_device = VK_NULL_HANDLE;  // application-level handle
  VkDevice device = VK_NULL_HANDLE;
  // Streamline's vkGetDeviceProcAddr (fg_swapchain::StreamlineDeviceProcAddr).
  PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
  std::uint32_t graphics_family = 0u;
  std::uint32_t graphics_index = 0u;
  std::uint32_t graphics_flags = 0u;
  std::uint32_t compute_family = 0u;
  std::uint32_t compute_index = 0u;
  std::uint32_t compute_flags = 0u;
  std::uint32_t optical_flow_family = 0u;
  std::uint32_t optical_flow_index = 0u;
  std::uint32_t optical_flow_flags = 0u;
  bool native_optical_flow = false;
  // ReShade's own window surface functions (what vulkan_layer.cpp's surface hooks wrap):
  // what Streamline's surface functions call in turn.
  PFN_vkVoidFunction reshade_create_surface = nullptr;   // vkCreateWin32SurfaceKHR
  PFN_vkVoidFunction reshade_destroy_surface = nullptr;  // vkDestroySurfaceKHR
};

// vkCreateWin32SurfaceKHR / vkDestroySurfaceKHR (VkWin32SurfaceCreateInfoKHR as void*, so
// the Win32 Vulkan header is not needed).
using PfnCreateWin32Surface = VkResult(VKAPI_PTR*)(VkInstance, const void*, const VkAllocationCallbacks*, VkSurfaceKHR*);
using PfnDestroySurface = void(VKAPI_PTR*)(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks*);

// ---- Per frame (step 4) ------------------------------------------------------------------
// An image handed to Streamline (the add-on's top-down copies of Detroit's inputs).
struct TagImage {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;  // when Streamline reads it (at present)
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  VkFormat format = VK_FORMAT_UNDEFINED;
  std::uint32_t usage = 0u;  // VkImageUsageFlags
  std::uint32_t flags = 0u;  // VkImageCreateFlags
};

// The part of the back buffer the game's picture covers, in pixels, when it is smaller than the screen (Aspect
// Ratio = Vanilla 16:9 on a 21:9 screen: left 440, 2560x1440 of 3440x1440). Dec 6 2026.
struct PictureArea {
  std::uint32_t left = 0u;
  std::uint32_t top = 0u;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
};

// Detroit's own camera for one rendered frame (step 4d), as the game stores it in S_PASS:
// column-major for column vectors, view space looking down -z, the unjittered reverse-Z
// projection. vulkan_layer.cpp takes it from the S_PASS capture whose jitter matches the
// frame's TAA. valid = false when none matched: Streamline then gets identity camera motion.
struct CameraMatrices {
  bool valid = false;
  std::array<float, 16> projection = {};      // _mNoJitterProjection[0]
  std::array<float, 16> view = {};            // world to view
  std::array<float, 16> inv_view = {};        // view to world
  std::array<float, 16> prev_view_proj = {};  // the previous frame's, unjittered
  std::array<float, 16> prev_view = {};
  std::array<float, 16> prev_inv_view = {};
};

// One rendered frame's camera, in Streamline's conventions (for the top-down copies).
struct FrameCamera {
  float jitter_x = 0.f;  // render pixels
  float jitter_y = 0.f;
  float motion_vector_scale_x = 0.f;  // makes the motion vectors -1..1
  float motion_vector_scale_y = 0.f;
  float camera_near = 0.1f;
  float camera_far = 10000.f;
  float fov_vertical = 1.0471976f;  // radians
  float aspect = 1.f;               // width / height
  // Detroit's projection (reverse-Z: view_z = near / (depth + depth_c)); 0 = unknown.
  float tan_half_fov_x = 0.f;
  float tan_half_fov_y = 0.f;
  float depth_c = 0.f;
  bool reset = false;
  bool motion_vectors_jittered = false;
  CameraMatrices matrices;  // the game's matrices for this frame, if matched
};

enum class Marker : std::uint32_t {
  kSimulationStart,
  kSimulationEnd,
  kRenderSubmitStart,
  kRenderSubmitEnd,
  kPresentStart,
  kPresentEnd,
};

// Streamline's swapchain entries (its interposer's), once the device is connected.
struct SwapchainFunctions {
  PFN_vkCreateSwapchainKHR create = nullptr;
  PFN_vkDestroySwapchainKHR destroy = nullptr;
  PFN_vkGetSwapchainImagesKHR get_images = nullptr;
  PFN_vkAcquireNextImageKHR acquire = nullptr;
  PFN_vkQueuePresentKHR present = nullptr;
  PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
};

#ifdef DETROIT_UPSCALER_FSR

// Before vkCreateDevice, with NVIDIA DLSS chosen at startup (once per session): loads and
// starts Streamline, logs whether DLSS Frame Generation can run here, and fills `needs`.
// Returns needs->attach.
bool PrepareDevice(const ProbeContext& context, DeviceNeeds* needs);

// After vkCreateDevice succeeded with the needs met: keeps the device for Streamline.
void AttachDevice(const AttachInfo& info);

// At the game's first swapchain (fg_swapchain.cpp): hands the kept device to Streamline
// (slSetVulkanInfo). Not earlier: inside vkCreateDevice the Vulkan loader has not set the
// device up yet, and NVIDIA's NGX looks up its functions through the loader. Once only.
void ConnectDevice();

// The device could not be prepared for Streamline (or refused it); NVIDIA DLSS stays off.
void CancelDevice(const std::string& reason);

// The game's window surfaces (vulkan_layer.cpp's surface hooks, NVIDIA DLSS only). Once
// the device is connected, new surfaces are made through Streamline, which records their
// window (DLSS Frame Generation needs it); before that, and if anything is missing, they
// go to `reshade_function` (ReShade's own).
VkResult CreateWin32Surface(
    VkInstance instance,
    const void* create_info,
    const VkAllocationCallbacks* allocator,
    VkSurfaceKHR* surface,
    PfnCreateWin32Surface reshade_function);
void DestroySurface(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator, PfnDestroySurface reshade_function);

// True for a surface made through Streamline (it knows the window).
bool IsStreamlineSurface(VkSurfaceKHR surface);

// Streamline's swapchain entries; false before the device is connected.
bool GetSwapchainFunctions(SwapchainFunctions* out);

// A swapchain made through Streamline.
struct SwapchainInfo {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  VkFormat format = VK_FORMAT_UNDEFINED;
  std::uint32_t image_count = 0u;
};

// After each swapchain made through Streamline: Reflex low-latency mode on (DLSS Frame
// Generation needs Reflex; its mode belongs to the swapchain), and generation starts off.
void OnSwapchainCreated(const SwapchainInfo& info);

// Before a Streamline swapchain is created or destroyed: generation off first.
void BeforeSwapchainChange();

// Whether the frame being recorded now should start over (reset): the frame that will
// switch generation on does, so DLSS-G never interpolates from a frame before a pause.
bool WantsResetForNextFrame();

// Before a present through Streamline (the present thread): switches DLSS Frame
// Generation on or off for it. On after 3 presents in a row with a new frame (at a frame
// that started over); off at once for a present without a new frame (menus, loading), a
// minimized or background window, a present or Streamline error, or a bad DLSS-G status.
// `id` is the frame the present shows; `frame_reset` whether its constants started over.
void BeforePresent(
    std::uint64_t id, bool fresh, bool frame_reset, std::uint32_t render_width, std::uint32_t render_height);

// True while per-frame inputs can go to Streamline: connected, Reflex set, no failure.
bool InputsActive();

// The constants and the depth / motion vector tags of frame `id` (one rendered frame;
// ids only go up). Call once per id. The tags last until the present, so Streamline
// records nothing; `command_buffer` (the game's, where the copies were recorded) is only
// given if Streamline insists on one. False on a Streamline error.
bool SetFrameInputs(
    std::uint64_t id,
    const FrameCamera& camera,
    const TagImage& depth,
    const TagImage& motion,
    VkCommandBuffer command_buffer);

// The HUD-less image of frame `id` (the screen image without the UI, in the swapchain's
// format), tagged until its present; nullptr when that frame has none. DLSS-G then
// interpolates the picture without the UI and keeps the UI sharp. Call before its present.
// `area` (Dec 6 2026): the part of the back buffer the picture covers, or nullptr when it fills the screen. Without
// it DLSS-G spreads the depth and motion vectors over the whole back buffer, and a pillarboxed picture's generated
// frames come out shifted (Connor's outline beside him in motion). Kept for the gap frames that follow.
void SetHudLessTag(std::uint64_t id, const TagImage* hud_less, const PictureArea* area);

// A PC Latency marker for frame `id`.
void SetMarker(Marker marker, std::uint64_t id);

// After a present through Streamline (the present thread): its result, DLSS-G's state,
// then Reflex's sleep and the start of frame `next_id`.
void AfterPresent(std::uint64_t next_id, VkResult present_result);

// Before the device is destroyed: shuts Streamline down if it was started.
void OnDeviceDestroyed();

// One line for the overlay. Empty before PrepareDevice ran.
std::string StatusText();

// Multi frame generation (Dec 13 2026): frames on screen per rendered frame the player wants, 2 (one generated frame,
// the default and the old behaviour) .. 6 ([renodx-preset1] FrameGenerationMultiplier). Any thread; applied at the
// next present (live while DLSS-G runs). DLSS-G gets min(wanted - 1, DLSSGState::numFramesToGenerateMax) generated
// frames: 1 on an RTX 40 without MFG Unlocker, more on an RTX 50 or with MFG Unlocker (fg_streamline_parts/mfg.inl).
void SetWantedMultiplier(std::uint32_t multiplier);

// True while DLSS-G is switched on (it adds a frame to every game present). Any thread;
// used by the frame limit (frame_limiter.hpp).
bool GeneratingNow();
// Dec 12 2026 (band-aid item 9, notes\Workflow\Band-aids.md): the video memory DLSS-G will take back when it switches
// on again: its own estimate (slDLSSGGetState with eRequestVRAMEstimate, read at its first switch-on) while it is
// connected but not generating (paused after a failure, restarting); 0 while it runs (its memory is already counted
// as used), when it is not wanted, or before an estimate. The RT pools leave this much free (rt_poc UpdatePoolBudget),
// so DLSS-G is not refused for want of memory the RT scene grew into ("6.66 of 6.63 GB").
[[nodiscard]] std::uint64_t VramReserveBytes();

#else

inline bool PrepareDevice(const ProbeContext&, DeviceNeeds*) { return false; }
inline void AttachDevice(const AttachInfo&) {}
inline void ConnectDevice() {}
inline void CancelDevice(const std::string&) {}
inline VkResult CreateWin32Surface(
    VkInstance instance, const void* info, const VkAllocationCallbacks* allocator, VkSurfaceKHR* surface,
    PfnCreateWin32Surface reshade_function) {
  return reshade_function(instance, info, allocator, surface);
}
inline void DestroySurface(
    VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks* allocator, PfnDestroySurface reshade_function) {
  reshade_function(instance, surface, allocator);
}
inline bool IsStreamlineSurface(VkSurfaceKHR) { return false; }
inline bool GetSwapchainFunctions(SwapchainFunctions*) { return false; }
inline void OnSwapchainCreated(const SwapchainInfo&) {}
inline void BeforeSwapchainChange() {}
inline void SetHudLessTag(std::uint64_t, const TagImage*, const PictureArea*) {}
inline bool WantsResetForNextFrame() { return false; }
inline void BeforePresent(std::uint64_t, bool, bool, std::uint32_t, std::uint32_t) {}
inline bool InputsActive() { return false; }
inline bool SetFrameInputs(std::uint64_t, const FrameCamera&, const TagImage&, const TagImage&, VkCommandBuffer) {
  return false;
}
inline void SetMarker(Marker, std::uint64_t) {}
inline void AfterPresent(std::uint64_t, VkResult) {}
inline void OnDeviceDestroyed() {}
inline std::string StatusText() { return {}; }
inline void SetWantedMultiplier(std::uint32_t) {}
inline bool GeneratingNow() { return false; }

#endif

}  // namespace renodx::games::detroitbecomehuman::dlss::fg_streamline
