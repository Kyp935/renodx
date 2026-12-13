/*
 * SPDX-License-Identifier: MIT
 *
 * AMD FSR Frame Generation for Detroit. AMD's frame generation swapchain replaces the
 * game's HDR10 swapchain below ReShade (phase 3), and a frame generation context makes
 * one in-between frame for every rendered frame during gameplay (phase 4). See
 * fg_swapchain.hpp for the layout.
 *
 * Lines in ReShade.log start with "Detroit FG:".
 */

#define VK_NO_PROTOTYPES  // every Vulkan call here goes to the layer below ReShade

#include "fg_swapchain.hpp"
#include "adapter_shaders.hpp"
#include "fg_streamline.hpp"
#include "test_only/bug_watch.hpp"  // pipeline timing (Dec 7 2026, test builds)
#include "pipeline_disk_cache.hpp"  // Dec 8 2026: the flip and HUD pipelines join the mod's saved pipeline cache

#include <Windows.h>

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

// AMD FSR SDK 2.4.0 headers, kept together in ffx/fg/ (see the note in each).
#include "ffx/fg/ffx_api.h"
#include "ffx/fg/ffx_api_types.h"
#include "ffx/fg/ffx_api_vk.h"
#include "ffx/fg/ffx_framegeneration.h"
#include "ffx/fg/ffx_api_framegeneration_vk.h"

#include <include/reshade.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace renodx::games::detroitbecomehuman::dlss::fg_swapchain {
namespace {

constexpr const wchar_t* kLoaderName = L"amd_fidelityfx_loader_vk.dll";
constexpr const wchar_t* kFrameGenerationName = L"amd_fidelityfx_framegeneration_vk.dll";
constexpr ffxReturnCode_t kSehFault = 0xFFFFFFFFu;

#include "fg_swapchain_parts/core_runtime.inl"  // Logging, the layer below ReShade, shared queues, AMD's runtime and its Vulkan imports
#include "fg_swapchain_parts/diagnostics.inl"  // Video memory and GPU crash diagnostics, AMD command buffers
#include "fg_swapchain_parts/streamline_swapchains.inl"  // SDR swapchains and the game's swapchains through Streamline
#include "fg_swapchain_parts/fg_swapchains.inl"  // Frame generation swapchains and their life cycle
#include "fg_swapchain_parts/inputs.inl"  // Bottom-up inputs, flip images, DLSS frame generation inputs and frame ids
#include "fg_swapchain_parts/hud_less_copy.inl"  // The HUD-less copy
#include "fg_swapchain_parts/swapchain_entry_points.inl"  // Swapchain entry points below ReShade
#include "fg_swapchain_parts/other_uses.inl"  // Other uses of the handle, the lower entry table

}  // namespace

std::string VideoMemoryText() { return DescribeMemoryUse(QueryMemoryUse()); }

void CheckVideoMemory() { CheckMemoryUse(); }

bool VideoMemoryHasRoom() { return MemoryHasRoomThrottled(); }

std::uint32_t TestMemoryShortageSeconds() {
#ifdef DETROIT_TEST_TOOLS
  static const std::uint32_t seconds = [] {
    int value = 0;
    if (!reshade::get_config_value(nullptr, kConfigSection, "TestMemoryShortage", value) || value <= 0) return 0u;
    LogWarning(std::format("test: a video memory shortage will be faked after {} s of frame generation.", value));
    return static_cast<std::uint32_t>(value);
  }();
  return seconds;
#else
  return 0u;
#endif
}

bool InstallBelowReShade(VkLayerDeviceCreateInfo* link) {
  if (link == nullptr || link->u.pLayerInfo == nullptr
      || link->u.pLayerInfo->pfnNextGetDeviceProcAddr == nullptr
      || g_installed.load(std::memory_order_acquire)) {
    return false;
  }
  g_next_get_device_proc_addr = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  g_amd_get_device_proc_addr = g_next_get_device_proc_addr;
  g_skipped_lower_layers = false;
  int hide = 0;
  (void)reshade::get_config_value(nullptr, "RENODX_DETROIT_FG", "HideCaptureLayer", hide);
  if (hide != 0) {
    // Each link names the layer after it; the last one names the loader's terminator.
    const VkLayerDeviceLink* bottom = link->u.pLayerInfo;
    while (bottom->pNext != nullptr) bottom = bottom->pNext;
    if (bottom != link->u.pLayerInfo && bottom->pfnNextGetDeviceProcAddr != nullptr) {
      g_amd_get_device_proc_addr = bottom->pfnNextGetDeviceProcAddr;
      g_skipped_lower_layers = true;
    }
  }
  g_link_copy = *link->u.pLayerInfo;
  g_link_copy.pfnNextGetDeviceProcAddr = &LowerGetDeviceProcAddr;
  link->u.pLayerInfo = &g_link_copy;
  g_installed.store(true, std::memory_order_release);
  return true;
}

void CancelInstall() {
  g_installed.store(false, std::memory_order_release);
  g_next_get_device_proc_addr = nullptr;
  g_amd_get_device_proc_addr = nullptr;
  g_skipped_lower_layers = false;
  for (auto& next : g_next) next.store(nullptr, std::memory_order_release);
}

void OnDeviceCreated(const DeviceSetup& setup) {
  if (!g_installed.load(std::memory_order_acquire) || g_next_get_device_proc_addr == nullptr) return;
  g_setup = setup;
  g_next_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(
      g_amd_get_device_proc_addr(setup.device, "vkQueueSubmit"));
  g_next_cmd_pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(
      g_amd_get_device_proc_addr(setup.device, "vkCmdPipelineBarrier"));
  if (setup.gpu_checkpoints) {
    g_set_checkpoint = reinterpret_cast<PFN_vkCmdSetCheckpointNV>(
        g_amd_get_device_proc_addr(setup.device, "vkCmdSetCheckpointNV"));
    g_get_checkpoints = reinterpret_cast<PFN_vkGetQueueCheckpointDataNV>(
        g_amd_get_device_proc_addr(setup.device, "vkGetQueueCheckpointDataNV"));
    if (g_set_checkpoint == nullptr || g_get_checkpoints == nullptr) {
      g_set_checkpoint = nullptr;
      g_get_checkpoints = nullptr;
    }
  }
  if (setup.device_fault) {
    g_get_fault_info = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
        g_amd_get_device_proc_addr(setup.device, "vkGetDeviceFaultInfoEXT"));
  }
  // Off unless GpuBreadcrumbs=1 (Dec 2 2026 code review: a checkpoint and a shared lock at the
  // start and end of every command buffer cost CPU and GPU time; NVIDIA advises against shipping
  // them on). The dozen per-frame frame generation marks stay.
  int breadcrumbs = 0;
  (void)reshade::get_config_value(nullptr, "RENODX_DETROIT_FG", "GpuBreadcrumbs", breadcrumbs);
  g_breadcrumbs.store(g_set_checkpoint != nullptr && breadcrumbs != 0, std::memory_order_release);
  LogInfo(std::format(
      "GPU crash diagnostics: checkpoints {}, driver fault report {}, marks at the start and end of every "
      "command buffer {} (ReShade.ini [RENODX_DETROIT_FG] GpuBreadcrumbs).",
      g_set_checkpoint != nullptr ? "on" : "not available",
      g_get_fault_info != nullptr ? "on" : "not available",
      g_breadcrumbs.load(std::memory_order_relaxed) ? "on" : "off"));
  g_set_loader_data = setup.set_loader_data;
  SetUpMemoryDiagnostics(setup);
  // What sits directly below ReShade (another layer, or the driver).
  LogInfo(std::format(
      "below ReShade: next layer {}, its present {}, its swapchain creation {}; loader data "
      "callback {}.",
      DescribeFunction(reinterpret_cast<PFN_vkVoidFunction>(g_next_get_device_proc_addr)),
      DescribeFunction(g_next_get_device_proc_addr(setup.device, "vkQueuePresentKHR")),
      DescribeFunction(g_next_get_device_proc_addr(setup.device, "vkCreateSwapchainKHR")),
      setup.set_loader_data != nullptr ? "available" : "missing"));
  LogInfo(g_skipped_lower_layers
              ? std::format(
                    "AMD's calls skip the layers below ReShade (ReShade.ini [RENODX_DETROIT_FG] "
                    "HideCaptureLayer=1): they go to {}, present {}, swapchain creation {}.",
                    DescribeFunction(reinterpret_cast<PFN_vkVoidFunction>(g_amd_get_device_proc_addr)),
                    DescribeFunction(g_amd_get_device_proc_addr(setup.device, "vkQueuePresentKHR")),
                    DescribeFunction(g_amd_get_device_proc_addr(setup.device, "vkCreateSwapchainKHR")))
              : std::string("AMD's calls go through the layer below ReShade."));
  if (NextFunction<PFN_vkQueuePresentKHR>(Next::kQueuePresent) == nullptr
      || NextFunction<PFN_vkCreateSwapchainKHR>(Next::kCreateSwapchain) == nullptr) {
    LogWarning("ReShade did not take the swapchain functions from the layer below it; frame "
               "generation is off.");
    return;
  }
  g_device_ready.store(true, std::memory_order_release);
  if (setup.streamline) {
    std::string queues;
    for (const VkQueue queue : setup.streamline_queues) {
      if (queue == VK_NULL_HANDLE) continue;
      if (!queues.empty()) queues += ", ";
      queues += DescribeQueue(queue);
    }
    LogInfo(std::format(
        "running below ReShade for NVIDIA DLSS (Streamline); its queues, shared with the game "
        "and locked per call: {}. The game's HDR10 swapchain goes through Streamline's.",
        queues.empty() ? std::string("none") : queues));
    return;
  }
  LogInfo(std::format(
      "running below ReShade; queues: game f{}, present f{}, image acquire f{}; the AMD runtime "
      "loads with the first swapchain.",
      setup.game_family,
      setup.present_family,
      setup.acquire_family));
}

void OnDeviceDestroyed(VkDevice device) {
  if (!g_device_ready.load(std::memory_order_acquire) || device != g_setup.device) return;
  auto& runtime = GetRuntime();
  const std::lock_guard lock(runtime.mutex);
  std::vector<Proxy> remaining;
  {
    const std::lock_guard proxy_lock(g_proxy_mutex);
    remaining.swap(g_proxies);
    g_retired.clear();
    g_private_data.clear();
    UpdateCountsLocked();
  }
  for (auto& proxy : remaining) {
    DestroyProxyLocked(&runtime, &proxy, nullptr);
    LogWarning("a frame generation swapchain was still alive when the device was destroyed; destroyed it.");
  }
  // The kept frame generation context and the flip resources go last, with the GPU idle. Dec 9 2026 (release skim):
  // the per-queue wait (each queue under its lock, Streamline's own wait first), not the driver's whole-device wait,
  // which needs every queue to itself and once stranded Detroit's shutdown in the NVIDIA driver after Alt+F4
  // (vulkan_layer.cpp HookDestroyDevice). DestroyFlipLocked below no longer waits again.
  (void)LowerDeviceWaitIdle(device);
  DestroyGenerationContext(&runtime);
  {
    const std::lock_guard generation_lock(g_generation_mutex);
    DestroyFlipLocked();
  }
  DestroyHudLess();
  g_device_ready.store(false, std::memory_order_release);
}

bool FrameGenerationReady() {
  return g_generation_ready.load(std::memory_order_acquire) || StreamlineInputsReady();
}

// The game's camera for AMD's prepare step (from step 4d's per-frame snapshots, vulkan_layer.cpp):
// position and axes in world space (metres), which AMD calls a required input "for best quality"
// from FSR 3.1.4 on, and the vertical field of view of the frame's own projection. A frame
// without a matching snapshot gets the last camera AMD got. Under g_generation_mutex.
namespace {
struct AmdCamera {
  bool have = false;
  std::array<float, 3> position = {};
  std::array<float, 3> up = {};
  std::array<float, 3> right = {};
  std::array<float, 3> forward = {};
  float fov_vertical = 0.f;  // radians; 0 = unknown
};
AmdCamera g_amd_camera;
bool g_amd_camera_logged = false;

// Axes from the inverse view (column-major): right = column 0, up = column 1, forward =
// -column 2 (view space looks down -z), position = column 3. False when unusable.
bool AmdCameraFromMatrices(const fg_streamline::CameraMatrices& matrices, AmdCamera* camera) {
  if (!matrices.valid) return false;
  const auto& inv_view = matrices.inv_view;
  const auto axis = [&inv_view](std::size_t column, double sign, std::array<float, 3>* out) {
    const double x = static_cast<double>(inv_view[column * 4u]) * sign;
    const double y = static_cast<double>(inv_view[column * 4u + 1u]) * sign;
    const double z = static_cast<double>(inv_view[column * 4u + 2u]) * sign;
    const double length = std::sqrt(x * x + y * y + z * z);
    if (!std::isfinite(length) || length < 1e-6) return false;
    *out = {static_cast<float>(x / length), static_cast<float>(y / length), static_cast<float>(z / length)};
    return true;
  };
  AmdCamera result;
  if (!axis(0u, 1.0, &result.right) || !axis(1u, 1.0, &result.up) || !axis(2u, -1.0, &result.forward)) return false;
  result.position = {inv_view[12], inv_view[13], inv_view[14]};
  for (const float value : result.position) {
    if (!std::isfinite(value)) return false;
  }
  const float p11 = matrices.projection[5];
  if (std::isfinite(p11) && p11 > 0.f) result.fov_vertical = 2.f * std::atan(1.f / p11);
  result.have = true;
  *camera = result;
  return true;
}
}  // namespace

void RecordFrame(const FrameInputs& inputs) {
  const bool streamline = !g_generation_ready.load(std::memory_order_acquire) && StreamlineInputsReady();
  if (!g_generation_ready.load(std::memory_order_acquire) && !streamline) return;
  if (inputs.command_buffer == VK_NULL_HANDLE || inputs.depth.image == VK_NULL_HANDLE
      || inputs.motion_vectors.image == VK_NULL_HANDLE || inputs.render_width == 0u
      || inputs.render_height == 0u) {
    return;
  }
  // The picture's size, for the area frame generation works on (PictureAreaFor; Dec 6 2026).
  g_picture_size.store((static_cast<std::uint64_t>(inputs.output_width) << 32u) | inputs.output_height,
                       std::memory_order_release);
  if (streamline) {
    RecordFrameForStreamline(inputs);
    return;
  }
  const std::lock_guard lock(g_generation_mutex);
  auto& generation = g_generation;
  if (generation.context == nullptr || generation.failed || g_next_cmd_pipeline_barrier == nullptr) return;
  auto& runtime = GetRuntime();

  // Time since the previous prepared frame; a long gap starts over.
  float frame_time_ms = 1000.f / 60.f;
  LARGE_INTEGER now = {};
  if (generation.frequency.QuadPart != 0 && QueryPerformanceCounter(&now) != FALSE) {
    if (generation.have_last_prepare) {
      frame_time_ms = static_cast<float>(
          static_cast<double>(now.QuadPart - generation.last_prepare.QuadPart) * 1000.0
          / static_cast<double>(generation.frequency.QuadPart));
    }
    generation.last_prepare = now;
    generation.have_last_prepare = true;
  }
  const bool long_gap = frame_time_ms > 200.f;
  frame_time_ms = std::clamp(frame_time_ms, 0.1f, 200.f);

  // Detroit's depth and motion vectors are bottom-up: AMD gets top-down copies, and with
  // the rows reversed the vertical motion and jitter change sign.
  const std::uint64_t id = generation.next_frame_id;
  Checkpoint(inputs.command_buffer, Mark::kFlipStart, id);
  if (!RecordFlipLocked(inputs, id)) return;
  generation.next_frame_id++;
  Checkpoint(inputs.command_buffer, Mark::kPrepareStart, id);
  const FrameImage depth = FlippedImage(g_flip.depth, VK_FORMAT_R32_SFLOAT);
  const FrameImage motion_vectors = FlippedImage(g_flip.motion, VK_FORMAT_R16G16B16A16_SFLOAT);
  std::array<LayoutChange, 2u> changes = {};
  std::size_t change_count = 0u;
  const auto depth_state = ResolveReadState(depth, &changes, &change_count);
  const auto motion_state = ResolveReadState(motion_vectors, &changes, &change_count);

  ffxDispatchDescFrameGenerationPrepareV2 prepare = {};
  prepare.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
  prepare.header.pNext = nullptr;
  prepare.frameID = id;
  prepare.flags = generation.debug_flags;
  prepare.commandList = inputs.command_buffer;
  prepare.renderSize = {inputs.render_width, inputs.render_height};
  prepare.jitterOffset = {inputs.jitter_x, -inputs.jitter_y};
  prepare.motionVectorScale = {inputs.motion_vector_scale_x, -inputs.motion_vector_scale_y};
  prepare.frameTimeDelta = frame_time_ms;
  prepare.reset = inputs.reset || long_gap;
  prepare.cameraNear = inputs.camera_near;
  prepare.cameraFar = inputs.camera_far;
  prepare.cameraFovAngleVertical = inputs.fov_vertical;
  prepare.viewSpaceToMetersFactor = 1.f;
  prepare.depth = MakeReadResource(depth, depth_state);
  prepare.motionVectors = MakeReadResource(motion_vectors, motion_state);
  // The game's camera (position and axes; AMD's docs: required from FSR 3.1.4 on for best
  // quality). Without a snapshot for this frame, the last one; none yet, zeros as before.
  AmdCamera frame_camera;
  const bool fresh_camera = AmdCameraFromMatrices(inputs.camera, &frame_camera);
  if (fresh_camera) g_amd_camera = frame_camera;
  if (g_amd_camera.have) {
    std::copy(g_amd_camera.position.begin(), g_amd_camera.position.end(), prepare.cameraPosition);
    std::copy(g_amd_camera.up.begin(), g_amd_camera.up.end(), prepare.cameraUp);
    std::copy(g_amd_camera.right.begin(), g_amd_camera.right.end(), prepare.cameraRight);
    std::copy(g_amd_camera.forward.begin(), g_amd_camera.forward.end(), prepare.cameraForward);
    if (fresh_camera && frame_camera.fov_vertical > 0.f) prepare.cameraFovAngleVertical = frame_camera.fov_vertical;
    if (!g_amd_camera_logged) {
      g_amd_camera_logged = true;
      LogInfo(std::format(
          "AMD gets the game's camera from frame {}: position ({:.3f}, {:.3f}, {:.3f}), forward ({:.3f}, {:.3f}, "
          "{:.3f}), up ({:.3f}, {:.3f}, {:.3f}), right ({:.3f}, {:.3f}, {:.3f}), vertical field of view {:.2f} "
          "degrees (the SSGI capture said {:.2f}).",
          id, prepare.cameraPosition[0], prepare.cameraPosition[1], prepare.cameraPosition[2],
          prepare.cameraForward[0], prepare.cameraForward[1], prepare.cameraForward[2], prepare.cameraUp[0],
          prepare.cameraUp[1], prepare.cameraUp[2], prepare.cameraRight[0], prepare.cameraRight[1],
          prepare.cameraRight[2], prepare.cameraFovAngleVertical * 57.29578f, inputs.fov_vertical * 57.29578f));
    }
  }

  RecordLayoutChanges(inputs.command_buffer, changes, change_count, false);
  DWORD fault = 0u;
  const auto result = GuardedDispatch(runtime.dispatch, &generation.context, &prepare.header, &fault);
  RecordLayoutChanges(inputs.command_buffer, changes, change_count, true);
  Checkpoint(inputs.command_buffer, Mark::kPrepareDone, id);
  g_last_prepared_frame.store(id, std::memory_order_relaxed);
  if (result != FFX_API_RETURN_OK) {
    ++generation.failures_in_row;
    if (result == kSehFault || generation.failures_in_row >= kFailuresBeforeStop) {
      MarkFailedLocked(&generation, result == kSehFault);
    }
    LogEvent(reshade::log::level::error,
             "the frame generation prepare step returned " + DescribeResult(result, fault)
                 + (generation.failed ? RetryText(generation) + "." : std::string(".")));
    return;
  }
  generation.failures_in_row = 0u;
  ++generation.summary.prepared;
  if (g_amd_camera.have) {
    ++generation.summary.camera;
    if (!fresh_camera) ++generation.summary.camera_stale;
  }
  ++generation.status.prepared;
  {
    const std::lock_guard pending_lock(g_pending_mutex);
    g_pending[g_pending_next] = {inputs.command_buffer, id, false};
    g_pending_next = (g_pending_next + 1u) % g_pending.size();
  }
  if (!generation.logged_first_prepare) {
    generation.logged_first_prepare = true;
    LogInfo(std::format(
        "first prepare step: frame {}, render {}x{}, jitter ({:.3f}, {:.3f}) and motion vector "
        "scale ({:.0f}, {:.0f}) as given to AMD (vertical turned around for the top-down copies), "
        "near {} far {} vertical field of view {:.1f} degrees, game depth {}x{} format {} layout {}, "
        "game motion vectors {}x{} format {} layout {}, {} layout change(s), thread {}.",
        id,
        inputs.render_width,
        inputs.render_height,
        prepare.jitterOffset.x,
        prepare.jitterOffset.y,
        prepare.motionVectorScale.x,
        prepare.motionVectorScale.y,
        inputs.camera_near,
        inputs.camera_far,
        inputs.fov_vertical * 57.29578f,
        inputs.depth.width,
        inputs.depth.height,
        static_cast<std::int32_t>(inputs.depth.format),
        static_cast<std::int32_t>(inputs.depth.layout),
        inputs.motion_vectors.width,
        inputs.motion_vectors.height,
        static_cast<std::int32_t>(inputs.motion_vectors.format),
        static_cast<std::int32_t>(inputs.motion_vectors.layout),
        change_count,
        GetCurrentThreadId()));
  }
}

void OnGameSubmit(VkCommandBuffer command_buffer) {
  if (command_buffer == VK_NULL_HANDLE) return;
  if (!g_generation_ready.load(std::memory_order_relaxed)) {
    if (!StreamlineInputsReady()) return;
    // NVIDIA DLSS: the game's first submit after a present ends the frame's simulation and
    // starts its render submission (PC Latency markers).
    if (g_sl_frame_started.load(std::memory_order_relaxed)
        && g_sl_frame_started.exchange(false, std::memory_order_acq_rel)) {
      const std::uint64_t id = g_sl_simulation_id.load(std::memory_order_acquire);
      fg_streamline::SetMarker(fg_streamline::Marker::kSimulationEnd, id);
      fg_streamline::SetMarker(fg_streamline::Marker::kRenderSubmitStart, id);
    }
  }
  const std::lock_guard lock(g_pending_mutex);
  PendingFrame* newest = nullptr;
  for (auto& frame : g_pending) {
    if (frame.id == 0u || frame.submitted || frame.command_buffer != command_buffer) continue;
    if (newest == nullptr || frame.id > newest->id) newest = &frame;
  }
  if (newest == nullptr) return;
  newest->submitted = true;
  if (!g_submit_seen.exchange(true, std::memory_order_acq_rel)) {
    LogInfo(std::format(
        "the first command buffer with a prepared frame was submitted (frame {}, thread {}).",
        newest->id,
        GetCurrentThreadId()));
  }
}

void OnHdrPass(VkCommandBuffer command_buffer, bool scene_composite, const HudLessEncoding& encoding) {
  if (!HudReady()) return;
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  hud.encoding = encoding;
  if (!scene_composite || command_buffer == VK_NULL_HANDLE) return;
  // The scene pass: the UI pass comes next (HudBeforeRenderPass).
  if (hud.armed) {
    ++hud.window.no_ui_pass;
  } else if (hud.snapshot_frame != 0u) {
    ++hud.window.no_final_pass;
  }
  hud.armed = true;
  hud.armed_command_buffer = command_buffer;
  hud.snapshot_frame = 0u;
  const std::uint64_t frame = g_last_prepared_frame.load(std::memory_order_acquire);
  if (hud.pass_logs < 3u && frame != 0u && frame % 256u == 0u) {
    if (hud.record_frame != frame) {
      hud.record_frame = frame;
      hud.frame_passes.clear();
    }
    if (hud.frame_passes.size() < 24u) hud.frame_passes.push_back("scene pass");
  }
}

std::string StatusText() {
  const std::lock_guard lock(g_status_mutex);
  return g_status_text.empty() ? g_idle_reason : g_status_text;
}

void SetEffectivePeakNits(float nits) {
  g_effective_peak_nits.store(std::isfinite(nits) ? nits : 0.f, std::memory_order_release);
}

bool GeneratingNow() {
  if (fg_streamline::GeneratingNow()) return true;
  if (!g_generation_ready.load(std::memory_order_acquire)) return false;
  // AMD: read the state under its lock without waiting for it; when the lock is busy, the
  // last answer stands.
  static std::atomic<bool> last_answer{false};
  const std::unique_lock lock(g_generation_mutex, std::try_to_lock);
  if (!lock.owns_lock()) return last_answer.load(std::memory_order_relaxed);
  const bool on = g_generation.swapchain != VK_NULL_HANDLE && g_generation.context != nullptr
                  && g_generation.enabled && !g_generation.failed;
  last_answer.store(on, std::memory_order_relaxed);
  return on;
}

PFN_vkGetDeviceProcAddr StreamlineDeviceProcAddr() {
  if (!g_device_ready.load(std::memory_order_acquire) || !g_setup.streamline) return nullptr;
  return &SlGetDeviceProcAddr;
}

VkPhysicalDevice ApplicationPhysicalDevice() {
  if (!g_device_ready.load(std::memory_order_acquire)) return VK_NULL_HANDLE;
  return ResolveApplicationPhysicalDevice();
}

}  // namespace renodx::games::detroitbecomehuman::dlss::fg_swapchain
