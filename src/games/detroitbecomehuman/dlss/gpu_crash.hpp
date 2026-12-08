/*
 * SPDX-License-Identifier: MIT
 *
 * GPU crash reporter (test build only; Dec 5 2026, the author: "Build crash reporter", after the Eden Club crash at
 * 12:52: no dump, the log ended with ReShade's "Failed to submit immediate command list!", ~2 s after the game swapped
 * scenes, i.e. a GPU fault or hang ended by Windows' 2-second GPU timeout).
 *
 * The AMD frame generation path already had NVIDIA's GPU checkpoints (VK_NV_device_diagnostic_checkpoints) and the
 * driver's fault report (VK_EXT_device_fault), but only with that path on. This turns both on for every test-build
 * run (each only when the GPU has it; vulkan_layer.cpp's vkCreateDevice), puts a checkpoint before and after each of
 * DGI's GPU passes (Scope below), and watches the game's submit, present and wait calls through the layer's
 * vkGetDeviceProcAddr (Wrap). At the first VK_ERROR_DEVICE_LOST it writes, per queue, the last DGI checkpoint the GPU
 * started and the last it finished ("Detroit GPU crash:" lines), plus the driver's fault report (fault type and
 * address, page fault or not). A pass whose "start" was reached but not its "end" is the one the GPU was in.
 *
 * Release builds: every function is an empty inline (nothing hooked, nothing enabled).
 */

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

#ifdef DETROIT_TEST_TOOLS
#include <include/reshade.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <vector>
#endif

namespace renodx::games::detroitbecomehuman::dlss::gpu_crash {

// DGI's passes (checkpoint ids). Keep kLabels in the same order.
enum class Pass : std::uint32_t {
  kAdapterPrepare,   // the TAA-point bundle: GI, contact, glass, DLSS / FSR inputs
  kSsgi,             // GI (SSGI / RT GI composite)
  kContact,          // contact / lamp / RT sun shadows, coloured bounce
  kAdapterPack,      // after the upscaler
  kRtBlasBuild,      // RT: mesh structure builds / refits
  kRtSceneUpdate,    // RT: instance list and scene structure
  kRtReflections,    // RT: the reflection trace (and RT GI / RTAO / sun shadows recorded with it)
  kRtMotionCopy,     // RT: motion copy
  kRtPrepare,        // RT: per-frame prepare at the SSR pass
  kGlassCopy,        // the glass layer / lit image copy
  kContactClear,     // contact pass steps (Dec 5 2026, after the Eden Club crash pointed into the contact pass)
  kContactRtSun,
  kContactBend,
  kContactHistory,
  kContactApply,
  kCount,
};

#ifdef DETROIT_TEST_TOOLS

namespace internal {
inline constexpr std::array<const char*, static_cast<std::size_t>(Pass::kCount)> kLabels = {
    "TAA-point bundle (GI, contact, glass, upscaler inputs)",
    "GI composite (SSGI / RT GI)",
    "contact pass (contact / lamp / RT sun shadows, coloured bounce)",
    "after-upscaler pack",
    "RT mesh structure builds / refits",
    "RT scene update (instances, scene structure)",
    "RT reflection trace pass",
    "RT motion copy",
    "RT prepare (SSR pass)",
    "glass copy",
    "contact step: mask clear",
    "contact step: RT sun shadow trace",
    "contact step: screen-space contact shadows",
    "contact step: flicker filter history",
    "contact step: apply (shadows, coloured bounce, glass)",
};
inline constexpr std::uintptr_t kTag = 0xD6100000u;  // marker = tag | id << 1 | (1 = end)

inline PFN_vkCmdSetCheckpointNV g_set_checkpoint = nullptr;
inline PFN_vkGetQueueCheckpointDataNV g_get_checkpoints = nullptr;
inline PFN_vkGetDeviceFaultInfoEXT g_get_fault = nullptr;
inline VkDevice g_device = VK_NULL_HANDLE;
inline std::atomic<bool> g_reported{false};
inline std::mutex g_queue_mutex;
inline std::vector<VkQueue> g_queues;  // every queue the game submitted to

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::error, ("Detroit GPU crash: " + text).c_str());
}

// DGI's GPU buffers with a device address (the RT buffers: mesh / scene structures, scratch, instances), live and
// recently freed, so a fault address can be named.
struct Range {
  std::uint64_t address = 0u;
  std::uint64_t size = 0u;
  std::string what;
  std::uint64_t freed_ms = 0u;  // 0 = live
};
inline std::mutex g_range_mutex;
inline std::vector<Range> g_live_ranges;
inline std::vector<Range> g_freed_ranges;  // the last 512 freed, oldest first
inline std::uint64_t NowMs() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

inline std::string DescribeAddress(std::uint64_t address, std::uint64_t precision) {
  const std::uint64_t span = precision > 1u ? precision : 1u;
  const std::uint64_t low = address & ~(span - 1u);
  const std::uint64_t high = low + span;
  const auto hits = [&](const Range& r) { return r.address < high && low < r.address + r.size; };
  const std::lock_guard lock(g_range_mutex);
  std::string text;
  for (const auto& r : g_live_ranges) {
    if (hits(r)) text += std::format(" [inside a LIVE DGI buffer: {} at 0x{:X}, {} bytes]", r.what, r.address, r.size);
  }
  const auto now = NowMs();
  for (auto it = g_freed_ranges.rbegin(); it != g_freed_ranges.rend(); ++it) {
    if (hits(*it)) {
      text += std::format(" [inside a FREED DGI buffer: {} at 0x{:X}, {} bytes, freed {} ms before the report]", it->what,
                          it->address, it->size, now - it->freed_ms);
    }
  }
  if (text.empty()) {
    text = std::format(" [not one of DGI's {} live / {} recently freed RT buffers: probably a game image or buffer]",
                       g_live_ranges.size(), g_freed_ranges.size());
  }
  return text;
}

// The game's images and buffers DGI's contact pass binds (Dec 5 2026, second Eden Club catch: the GPU faulted in the
// contact apply step on an address outside DGI's buffers): the last 4 handles per input, when each was written, and
// whether the game destroyed it since (ReShade's destroy_resource_view / destroy_resource events).
inline constexpr std::size_t kBoundSlots = 16u;
inline constexpr std::size_t kBoundDepth = 4u;
struct Bound {
  std::uint64_t handle = 0u;
  std::uint64_t image = 0u;  // a view's image (asked of ReShade at the first image destroy after the write)
  bool image_known = false;
  std::uint64_t written_ms = 0u;
  std::uint64_t destroyed_ms = 0u;
  const char* how = "";
};
inline std::mutex g_bound_mutex;
inline std::array<const char*, kBoundSlots> g_bound_names = {};
inline std::array<std::array<Bound, kBoundDepth>, kBoundSlots> g_bound = {};  // [slot][0] newest
inline std::atomic<bool> g_any_bound{false};

inline void OnDestroyView(reshade::api::device*, reshade::api::resource_view view) {
  if (!g_any_bound.load(std::memory_order_acquire) || view.handle == 0u) return;
  const std::lock_guard lock(g_bound_mutex);
  for (auto& slot : g_bound) {
    for (auto& b : slot) {
      if (b.handle == view.handle && b.destroyed_ms == 0u) {
        b.destroyed_ms = NowMs();
        b.how = "its view destroyed";
      }
    }
  }
}
inline void OnDestroyResource(reshade::api::device* device, reshade::api::resource resource) {
  if (!g_any_bound.load(std::memory_order_acquire) || resource.handle == 0u) return;
  const std::lock_guard lock(g_bound_mutex);
  for (std::size_t s = 0u; s < kBoundSlots; ++s) {
    const bool is_buffer = g_bound_names[s] != nullptr && std::strstr(g_bound_names[s], "buffer") != nullptr;
    for (auto& b : g_bound[s]) {
      if (b.handle == 0u || b.destroyed_ms != 0u) continue;
      if (is_buffer) {
        if (b.handle == resource.handle) {
          b.destroyed_ms = NowMs();
          b.how = "the buffer destroyed";
        }
        continue;
      }
      if (!b.image_known && device != nullptr) {
        b.image = device->get_resource_from_view(reshade::api::resource_view{b.handle}).handle;
        b.image_known = true;
      }
      if (b.image != 0u && b.image == resource.handle) {
        b.destroyed_ms = NowMs();
        b.how = "its image destroyed";
      }
    }
  }
}

inline void ReportBound() {
  if (!g_any_bound.load(std::memory_order_acquire)) return;
  const auto now = NowMs();
  std::string text;
  std::size_t destroyed = 0u;
  {
    const std::lock_guard lock(g_bound_mutex);
    for (std::size_t s = 0u; s < kBoundSlots; ++s) {
      if (g_bound_names[s] == nullptr || g_bound[s][0].handle == 0u) continue;
      text += std::format("; {}:", g_bound_names[s]);
      for (const auto& b : g_bound[s]) {
        if (b.handle == 0u) continue;
        text += std::format(" 0x{:X} (last written {} ms before", b.handle, now - b.written_ms);
        if (b.destroyed_ms != 0u) {
          ++destroyed;
          text += std::format(", DESTROYED {} ms before: {}", now - b.destroyed_ms, b.how);
        }
        text += ")";
      }
    }
  }
  Log(std::format("the game's inputs of the contact pass (newest first; {} destroyed by the game){}", destroyed, text));
}

struct Next {
  PFN_vkQueueSubmit submit = nullptr;
  PFN_vkQueueSubmit2 submit2 = nullptr;
  PFN_vkQueueSubmit2 submit2_khr = nullptr;
  PFN_vkQueuePresentKHR present = nullptr;
  PFN_vkWaitForFences wait_fences = nullptr;
  PFN_vkGetFenceStatus fence_status = nullptr;
  PFN_vkQueueWaitIdle queue_wait = nullptr;
  PFN_vkDeviceWaitIdle device_wait = nullptr;
};
inline Next g_next;


inline void NoteQueue(VkQueue queue) {
  if (queue == VK_NULL_HANDLE || g_get_checkpoints == nullptr) return;
  const std::lock_guard lock(g_queue_mutex);
  if (std::find(g_queues.begin(), g_queues.end(), queue) == g_queues.end() && g_queues.size() < 16u) {
    g_queues.push_back(queue);
  }
}

inline std::string DescribeMarker(const void* marker) {
  const auto value = reinterpret_cast<std::uintptr_t>(marker);
  if ((value & 0xFFF00000u) != kTag) return std::format("another layer's mark 0x{:X}", value);
  const std::uint32_t id = static_cast<std::uint32_t>((value & 0xFFFFFu) >> 1u);
  const bool end = (value & 1u) != 0u;
  if (id >= kLabels.size()) return std::format("unknown DGI mark 0x{:X}", value);
  return std::format("{} {}", end ? "END of" : "START of", kLabels[id]);
}

inline std::string DescribeStage(VkPipelineStageFlagBits stage) {
  switch (stage) {
    case VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: return "last mark the GPU started";
    case VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: return "last mark the GPU finished";
    default: return std::format("stage 0x{:X}", static_cast<std::uint32_t>(stage));
  }
}

inline void Report(const char* where) {
  if (g_reported.exchange(true, std::memory_order_acq_rel)) return;
  Log(std::format("device lost, first seen at {}. What the GPU was doing (DGI marks each of its passes' start and "
                  "end; a START without its END is the pass the GPU was in):",
                  where));
  if (g_get_checkpoints != nullptr) {
    std::vector<VkQueue> queues;
    {
      const std::lock_guard lock(g_queue_mutex);
      queues = g_queues;
    }
    for (std::size_t q = 0u; q < queues.size(); ++q) {
      std::uint32_t count = 0u;
      g_get_checkpoints(queues[q], &count, nullptr);
      std::vector<VkCheckpointDataNV> data(count);
      for (auto& entry : data) entry = {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV, nullptr};
      if (count > 0u) g_get_checkpoints(queues[q], &count, data.data());
      std::string text;
      for (std::uint32_t i = 0u; i < count; ++i) {
        if (!text.empty()) text += "; ";
        text += DescribeStage(data[i].stage) + ": " + DescribeMarker(data[i].pCheckpointMarker);
      }
      Log(std::format("queue {} (0x{:X}): {}", q, reinterpret_cast<std::uintptr_t>(queues[q]),
                      text.empty() ? "no DGI marks ran on it" : text));
    }
  } else {
    Log("GPU checkpoints are not available on this GPU or driver.");
  }
  ReportBound();
  if (g_get_fault != nullptr && g_device != VK_NULL_HANDLE) {
    VkDeviceFaultCountsEXT counts = {VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    VkResult result = g_get_fault(g_device, &counts, nullptr);
    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
    counts.vendorBinarySize = 0u;
    VkDeviceFaultInfoEXT info = {VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
    info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
    if (result == VK_SUCCESS || result == VK_INCOMPLETE) result = g_get_fault(g_device, &counts, &info);
    // Address types (VkDeviceFaultAddressTypeEXT): 1 read without permission (page fault on read), 2 write without
    // permission, 3 execute without permission, 4 instruction pointer unknown, 5 / 6 instruction pointer of the
    // invalid / faulting instruction. No address at all usually means a hang (the GPU timed out) rather than a fault.
    std::string text = std::format("result {}, \"{}\"", static_cast<std::int32_t>(result), info.description);
    for (std::uint32_t i = 0u; i < counts.addressInfoCount && i < addresses.size(); ++i) {
      text += std::format("; address type {} at 0x{:X} (precision 0x{:X})",
                          static_cast<std::int32_t>(addresses[i].addressType), addresses[i].reportedAddress,
                          addresses[i].addressPrecision);
      if (addresses[i].addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT
          || addresses[i].addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT) {
        text += DescribeAddress(addresses[i].reportedAddress, addresses[i].addressPrecision);
      }
    }
    for (std::uint32_t i = 0u; i < counts.vendorInfoCount && i < vendors.size(); ++i) {
      text += std::format("; vendor \"{}\" code 0x{:X} data 0x{:X}", vendors[i].description,
                          vendors[i].vendorFaultCode, vendors[i].vendorFaultData);
    }
    Log("driver fault report: " + text + ".");
  } else {
    Log("the driver's fault report is not available on this GPU or driver.");
  }
}

inline VkResult Check(VkResult result, const char* where) {
  if (result == VK_ERROR_DEVICE_LOST) Report(where);
  return result;
}

VKAPI_ATTR inline VkResult VKAPI_CALL HookQueueSubmit(VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits,
                                                      VkFence fence) {
  NoteQueue(queue);
  return Check(g_next.submit(queue, count, submits, fence), "the game's vkQueueSubmit");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookQueueSubmit2(VkQueue queue, std::uint32_t count,
                                                       const VkSubmitInfo2* submits, VkFence fence) {
  NoteQueue(queue);
  return Check(g_next.submit2(queue, count, submits, fence), "the game's vkQueueSubmit2");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookQueueSubmit2Khr(VkQueue queue, std::uint32_t count,
                                                          const VkSubmitInfo2* submits, VkFence fence) {
  NoteQueue(queue);
  return Check(g_next.submit2_khr(queue, count, submits, fence), "the game's vkQueueSubmit2KHR");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookQueuePresent(VkQueue queue, const VkPresentInfoKHR* info) {
  NoteQueue(queue);
  return Check(g_next.present(queue, info), "the game's vkQueuePresentKHR");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookWaitForFences(VkDevice device, std::uint32_t count, const VkFence* fences,
                                                        VkBool32 wait_all, std::uint64_t timeout) {
  return Check(g_next.wait_fences(device, count, fences, wait_all, timeout), "the game's vkWaitForFences");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookGetFenceStatus(VkDevice device, VkFence fence) {
  return Check(g_next.fence_status(device, fence), "the game's vkGetFenceStatus");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookQueueWaitIdle(VkQueue queue) {
  return Check(g_next.queue_wait(queue), "the game's vkQueueWaitIdle");
}
VKAPI_ATTR inline VkResult VKAPI_CALL HookDeviceWaitIdle(VkDevice device) {
  return Check(g_next.device_wait(device), "the game's vkDeviceWaitIdle");
}
}  // namespace internal

// vkCreateDevice (vulkan_layer.cpp), after the device is made: which of the two the device got.
inline void OnDeviceCreated(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc_addr, bool checkpoints,
                            bool device_fault) {
  using namespace internal;
  if (device == VK_NULL_HANDLE || get_device_proc_addr == nullptr) return;
  g_device = device;
  if (checkpoints) {
    g_set_checkpoint =
        reinterpret_cast<PFN_vkCmdSetCheckpointNV>(get_device_proc_addr(device, "vkCmdSetCheckpointNV"));
    g_get_checkpoints =
        reinterpret_cast<PFN_vkGetQueueCheckpointDataNV>(get_device_proc_addr(device, "vkGetQueueCheckpointDataNV"));
    if (g_set_checkpoint == nullptr || g_get_checkpoints == nullptr) {
      g_set_checkpoint = nullptr;
      g_get_checkpoints = nullptr;
    }
  }
  if (device_fault) {
    g_get_fault = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(get_device_proc_addr(device, "vkGetDeviceFaultInfoEXT"));
  }
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit GPU crash: reporter on (test build): GPU checkpoints {}, driver fault "
                                    "report {}; a lost device writes \"Detroit GPU crash:\" lines",
                                    g_set_checkpoint != nullptr ? "on" : "not available",
                                    g_get_fault != nullptr ? "on" : "not available")
                            .c_str());
}

// The layer's vkGetDeviceProcAddr: the reporter's hook for the calls that can return "device lost" (it then calls
// `chosen`), or nullptr.
inline PFN_vkVoidFunction Wrap(const char* name, PFN_vkVoidFunction chosen) {
  using namespace internal;
  if (name == nullptr || chosen == nullptr) return nullptr;
#define DETROIT_GPU_CRASH_WRAP(text, member, type, hook) \
  if (std::strcmp(name, text) == 0) {                     \
    g_next.member = reinterpret_cast<type>(chosen);       \
    return reinterpret_cast<PFN_vkVoidFunction>(&hook);   \
  }
  DETROIT_GPU_CRASH_WRAP("vkQueueSubmit", submit, PFN_vkQueueSubmit, HookQueueSubmit)
  DETROIT_GPU_CRASH_WRAP("vkQueueSubmit2", submit2, PFN_vkQueueSubmit2, HookQueueSubmit2)
  DETROIT_GPU_CRASH_WRAP("vkQueueSubmit2KHR", submit2_khr, PFN_vkQueueSubmit2, HookQueueSubmit2Khr)
  DETROIT_GPU_CRASH_WRAP("vkQueuePresentKHR", present, PFN_vkQueuePresentKHR, HookQueuePresent)
  DETROIT_GPU_CRASH_WRAP("vkWaitForFences", wait_fences, PFN_vkWaitForFences, HookWaitForFences)
  DETROIT_GPU_CRASH_WRAP("vkGetFenceStatus", fence_status, PFN_vkGetFenceStatus, HookGetFenceStatus)
  DETROIT_GPU_CRASH_WRAP("vkQueueWaitIdle", queue_wait, PFN_vkQueueWaitIdle, HookQueueWaitIdle)
  DETROIT_GPU_CRASH_WRAP("vkDeviceWaitIdle", device_wait, PFN_vkDeviceWaitIdle, HookDeviceWaitIdle)
#undef DETROIT_GPU_CRASH_WRAP
  return nullptr;
}

// rt_poc.cpp CreateGpuBuffer / DestroyBuffer: a DGI buffer with a device address came or went.
inline void NoteBuffer(std::uint64_t address, std::uint64_t size, const char* what) {
  using namespace internal;
  if (address == 0u) return;
  const std::lock_guard lock(g_range_mutex);
  g_live_ranges.push_back({address, size, what != nullptr ? what : "?", 0u});
}
inline void ForgetBuffer(std::uint64_t address) {
  using namespace internal;
  if (address == 0u) return;
  const std::lock_guard lock(g_range_mutex);
  const auto it = std::find_if(g_live_ranges.begin(), g_live_ranges.end(),
                               [address](const Range& r) { return r.address == address; });
  if (it == g_live_ranges.end()) return;
  Range freed = std::move(*it);
  *it = std::move(g_live_ranges.back());
  g_live_ranges.pop_back();
  freed.freed_ms = NowMs();
  if (g_freed_ranges.size() >= 512u) g_freed_ranges.erase(g_freed_ranges.begin());
  g_freed_ranges.push_back(std::move(freed));
}

// The contact pass wrote this game image view (or buffer: a name with "buffer") into its descriptor set.
inline void NoteBound(std::size_t slot, const char* name, std::uint64_t handle) {
  using namespace internal;
  if (slot >= kBoundSlots || handle == 0u) return;
  const auto now = NowMs();
  const std::lock_guard lock(g_bound_mutex);
  g_bound_names[slot] = name;
  auto& ring = g_bound[slot];
  if (ring[0].handle == handle && ring[0].destroyed_ms == 0u) {
    ring[0].written_ms = now;
  } else {
    for (std::size_t i = kBoundDepth - 1u; i > 0u; --i) ring[i] = ring[i - 1u];
    ring[0] = {};
    ring[0].handle = handle;
    ring[0].written_ms = now;
  }
  g_any_bound.store(true, std::memory_order_release);
}

// At start, before the game makes its device (vulkan_layer.cpp, with the shadow-map guard's events).
inline void RegisterEvents() {
  using namespace internal;
  static std::atomic<bool> registered{false};
  if (registered.exchange(true)) return;
  reshade::register_event<reshade::addon_event::destroy_resource_view>(&OnDestroyView);
  reshade::register_event<reshade::addon_event::destroy_resource>(&OnDestroyResource);
}

inline void Mark(VkCommandBuffer command_buffer, Pass pass, bool end) {
  using namespace internal;
  if (g_set_checkpoint == nullptr || command_buffer == VK_NULL_HANDLE) return;
  const std::uintptr_t value = kTag | (static_cast<std::uintptr_t>(pass) << 1u) | (end ? 1u : 0u);
  g_set_checkpoint(command_buffer, reinterpret_cast<const void*>(value));
}

#else

inline void OnDeviceCreated(VkDevice, PFN_vkGetDeviceProcAddr, bool, bool) {}
inline PFN_vkVoidFunction Wrap(const char*, PFN_vkVoidFunction) { return nullptr; }
inline void Mark(VkCommandBuffer, Pass, bool) {}
inline void NoteBuffer(std::uint64_t, std::uint64_t, const char*) {}
inline void NoteBound(std::size_t, const char*, std::uint64_t) {}
inline void RegisterEvents() {}
inline void ForgetBuffer(std::uint64_t) {}

#endif

// A pass's start mark now and its end mark when the scope closes (any return path).
struct Scope {
  VkCommandBuffer command_buffer;
  Pass pass;
  Scope(VkCommandBuffer cb, Pass p) : command_buffer(cb), pass(p) { Mark(cb, p, false); }
  ~Scope() { Mark(command_buffer, pass, true); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};

}  // namespace renodx::games::detroitbecomehuman::dlss::gpu_crash
