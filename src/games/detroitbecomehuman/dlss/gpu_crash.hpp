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
 * Debug labels and names (Dec 10 2026, the author: "name the passes"): each Mark also opens / closes a Vulkan debug label
 * "DGI <pass>" (VK_EXT_debug_utils, which the test build asks for at instance creation in vulkan_layer.cpp), and
 * NameObject names DGI's buffers. RenderDoc, Nsight and the sync checker (notes\Workflow\Sync checker.md: its
 * debug_region property) then show which DGI pass and buffer they mean instead of raw handles. Labels work without
 * the NVIDIA checkpoints (AMD too); both are skipped when the device has no such function.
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
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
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
  kRtGlass,          // RT glass pass (Dec 9 2026, after a crash at The Hostage's start)
  // Dec 13 2026 (second crash with the run 9 signature: no DGI mark open on the graphics queue, none at all on the
  // compute queues): DGI's AO passes, which run on the game's async compute queue.
  kAoTrace,          // XeGTAO / CORTAO / GT-VBAO main pass (after the game's HBAO dispatch)
  kRtAo,             // RT AO trace (+ its history)
  kAoResolve,        // AO denoise / resolve (in place of the game's blur)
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
    "RT glass pass",
    "AO main pass (XeGTAO / CORTAO / GT-VBAO; compute queue)",
    "RT AO trace (compute queue)",
    "AO resolve / denoise (compute queue)",
};
inline constexpr std::uintptr_t kTag = 0xD6100000u;  // marker = tag | id << 1 | (1 = end)

inline PFN_vkCmdSetCheckpointNV g_set_checkpoint = nullptr;
inline PFN_vkGetQueueCheckpointDataNV g_get_checkpoints = nullptr;
inline PFN_vkGetDeviceFaultInfoEXT g_get_fault = nullptr;
inline PFN_vkCmdBeginDebugUtilsLabelEXT g_begin_label = nullptr;  // debug labels (Dec 10 2026)
inline PFN_vkCmdEndDebugUtilsLabelEXT g_end_label = nullptr;
inline PFN_vkSetDebugUtilsObjectNameEXT g_set_name = nullptr;
inline VkDevice g_device = VK_NULL_HANDLE;

// "DGI <pass>" per pass, made once.
inline const std::string& LabelText(std::size_t id) {
  static const auto texts = [] {
    std::array<std::string, kLabels.size()> out;
    for (std::size_t i = 0u; i < kLabels.size(); ++i) out[i] = std::string("DGI ") + kLabels[i];
    return out;
  }();
  return texts[id];
}
inline std::atomic<bool> g_reported{false};
// Dec 13 2026 (richer marks, Gemini G7): the game's presents so far; each mark carries the count at recording in its
// upper 32 bits, so the report says which frame a pass was recorded in and how many presents ago.
inline std::atomic<std::uint64_t> g_presents{0u};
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
// Dec 13 2026: the game's buffers DGI's ray tracing reads through their device address (positions, UVs, normals,
// indices: rt_poc GameBufferWithAddress), live and recently destroyed by the game. A fault inside one of them means DGI
// read a game buffer (a freed one: a use after the game destroyed it).
inline std::unordered_map<std::uint64_t, Range> g_game_live;  // address -> range
inline std::vector<Range> g_game_freed;                       // the last 4,096 destroyed, oldest first
// Dec 13 2026 (Gemini's review: image memory was the crash report's blind spot): every GPU address range the driver
// maps or unmaps, images included, from VK_EXT_device_address_binding_report (its messages come through a debug
// messenger DGI makes on the game's instance). Covers dedicated allocations and the driver's own objects, without
// changing how the game allocates. Keyed by base address; the object's type and handle are in `what`.
inline std::unordered_map<std::uint64_t, Range> g_bind_live;
inline std::vector<Range> g_bind_freed;  // the last 16,384 unbound, oldest first
inline std::uint64_t g_bind_count = 0u;
inline std::uint64_t g_unbind_count = 0u;
inline bool g_binding_report = false;  // the device got the feature
inline bool g_vendor_binary = false;   // the device got deviceFaultVendorBinary
inline VkInstance g_instance = VK_NULL_HANDLE;
inline VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;
inline PFN_vkDestroyDebugUtilsMessengerEXT g_destroy_messenger = nullptr;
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
  for (const auto& [base, r] : g_game_live) {
    if (hits(r)) {
      text += std::format(" [inside a LIVE game buffer DGI reads by address: {} at 0x{:X}, {} bytes]", r.what, r.address,
                          r.size);
    }
  }
  for (auto it = g_game_freed.rbegin(); it != g_game_freed.rend(); ++it) {
    if (hits(*it)) {
      text += std::format(" [inside a game buffer DGI read by address that the GAME DESTROYED {} ms before the report: "
                          "{} at 0x{:X}, {} bytes]",
                          now - it->freed_ms, it->what, it->address, it->size);
    }
  }
  // The driver's binding report (all objects, images included). Several can match: a memory object and what is bound
  // in it, so up to 8 each.
  std::string bound;
  std::uint32_t live_hits = 0u;
  for (const auto& [base, r] : g_bind_live) {
    if (hits(r) && live_hits++ < 8u) bound += std::format(" [driver binding report: LIVE {} at 0x{:X}, {} bytes]", r.what, r.address, r.size);
  }
  std::uint32_t freed_hits = 0u;
  for (auto it = g_bind_freed.rbegin(); it != g_bind_freed.rend(); ++it) {
    if (hits(*it) && freed_hits++ < 8u) {
      bound += std::format(" [driver binding report: {} at 0x{:X}, {} bytes, UNMAPPED {} ms before the report]", it->what,
                           it->address, it->size, now - it->freed_ms);
    }
  }
  if (text.empty()) {
    text = std::format(" [not one of DGI's {} live / {} recently freed RT buffers, nor one of the {} live / {} recently "
                       "destroyed game buffers DGI reads by address]",
                       g_live_ranges.size(), g_freed_ranges.size(), g_game_live.size(), g_game_freed.size());
  }
  if (g_binding_report) {
    text += bound.empty()
                ? std::format(" [driver binding report: in none of {} live / {} recently unmapped ranges ({} maps, {} "
                              "unmaps seen): never mapped, or unmapped longer ago]",
                              g_bind_live.size(), g_bind_freed.size(), g_bind_count, g_unbind_count)
                : bound;
  } else {
    text += " [driver binding report not available]";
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
  const auto full = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(marker));
  const auto value = static_cast<std::uint32_t>(full & 0xFFFFFFFFu);
  if ((value & 0xFFF00000u) != kTag) return std::format("another layer's mark 0x{:X}", full);
  const std::uint32_t id = (value & 0xFFFFFu) >> 1u;
  const bool end = (value & 1u) != 0u;
  if (id >= kLabels.size()) return std::format("unknown DGI mark 0x{:X}", full);
  const auto recorded = static_cast<std::uint32_t>(full >> 32u);
  const auto now = static_cast<std::uint32_t>(g_presents.load(std::memory_order_relaxed));
  return std::format("{} {} (recorded at present {}, {} presents before the report)", end ? "END of" : "START of",
                     kLabels[id], recorded, now - recorded);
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
  Log(std::format("device lost, first seen at {} (present {}). What the GPU was doing (DGI marks each of its passes' "
                  "start and end; a START without its END is the pass the GPU was in):",
                  where, g_presents.load(std::memory_order_relaxed)));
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
    // Dec 13 2026: the driver's own crash data (NVIDIA: an Nsight Aftermath crash dump payload, which Nsight's crash
    // dump viewer reads), saved to a file when the device got deviceFaultVendorBinary. Before, it was thrown away.
    std::vector<std::uint8_t> vendor_binary(g_vendor_binary ? static_cast<std::size_t>(counts.vendorBinarySize) : 0u);
    counts.vendorBinarySize = vendor_binary.size();
    VkDeviceFaultInfoEXT info = {VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
    info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
    info.pVendorBinaryData = vendor_binary.empty() ? nullptr : vendor_binary.data();
    if (result == VK_SUCCESS || result == VK_INCOMPLETE) result = g_get_fault(g_device, &counts, &info);
    if (!g_vendor_binary) {
      Log("driver crash data (vendor binary): not available on this GPU or driver.");
    } else if (vendor_binary.empty() || counts.vendorBinarySize == 0u) {
      Log("driver crash data (vendor binary): the driver gave none.");
    } else {
      const auto now = std::chrono::system_clock::now();
      const auto stamp = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
      std::error_code error;
      const auto path = std::filesystem::current_path(error) / std::format("DGI-gpu-fault-{}.nv-gpudmp", stamp);
      std::ofstream file(path, std::ios::binary);
      file.write(reinterpret_cast<const char*>(vendor_binary.data()),
                 static_cast<std::streamsize>(std::min<std::uint64_t>(counts.vendorBinarySize, vendor_binary.size())));
      file.close();
      Log(std::format("driver crash data (vendor binary, {} bytes) {} {} (open it in Nsight Graphics' crash dump "
                      "viewer)",
                      counts.vendorBinarySize, file.good() ? "saved to" : "COULD NOT be saved to", path.string()));
    }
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
  g_presents.fetch_add(1u, std::memory_order_relaxed);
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
  // Debug labels and names: there only when the instance has VK_EXT_debug_utils (vulkan_layer.cpp asks for it in the
  // test build). Both begin and end, or neither, so labels always pair up.
  g_begin_label = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
      get_device_proc_addr(device, "vkCmdBeginDebugUtilsLabelEXT"));
  g_end_label =
      reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(get_device_proc_addr(device, "vkCmdEndDebugUtilsLabelEXT"));
  if (g_begin_label == nullptr || g_end_label == nullptr) {
    g_begin_label = nullptr;
    g_end_label = nullptr;
  }
  g_set_name =
      reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(get_device_proc_addr(device, "vkSetDebugUtilsObjectNameEXT"));
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit GPU crash: reporter on (test build): GPU checkpoints {}, driver fault "
                                    "report {}, pass labels {}, object names {}; a lost device writes "
                                    "\"Detroit GPU crash:\" lines",
                                    g_set_checkpoint != nullptr ? "on" : "not available",
                                    g_get_fault != nullptr ? "on" : "not available",
                                    g_begin_label != nullptr ? "on" : "not available",
                                    g_set_name != nullptr ? "on" : "not available")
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

namespace internal {
inline const char* ObjectTypeName(VkObjectType type) {
  switch (type) {
    case VK_OBJECT_TYPE_IMAGE: return "image";
    case VK_OBJECT_TYPE_BUFFER: return "buffer";
    case VK_OBJECT_TYPE_DEVICE_MEMORY: return "memory";
    case VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR: return "acceleration structure";
    case VK_OBJECT_TYPE_COMMAND_BUFFER: return "command buffer";
    case VK_OBJECT_TYPE_COMMAND_POOL: return "command pool";
    case VK_OBJECT_TYPE_DESCRIPTOR_POOL: return "descriptor pool";
    case VK_OBJECT_TYPE_QUERY_POOL: return "query pool";
    case VK_OBJECT_TYPE_PIPELINE: return "pipeline";
    case VK_OBJECT_TYPE_SHADER_MODULE: return "shader module";
    case VK_OBJECT_TYPE_SWAPCHAIN_KHR: return "swapchain";
    case VK_OBJECT_TYPE_DEVICE: return "device";
    case VK_OBJECT_TYPE_QUEUE: return "queue";
    default: return "object";
  }
}

// The debug messenger's callback: only address binding messages are asked for. Called on any thread, often (every
// bind and unbind), so it only updates the tables.
VKAPI_ATTR inline VkBool32 VKAPI_CALL OnDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                     VkDebugUtilsMessageTypeFlagsEXT types,
                                                     const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
  if (data == nullptr || (types & VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) == 0u) return VK_FALSE;
  const VkDeviceAddressBindingCallbackDataEXT* binding = nullptr;
  for (auto* next = static_cast<const VkBaseInStructure*>(data->pNext); next != nullptr; next = next->pNext) {
    if (next->sType == VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT) {
      binding = reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(next);
      break;
    }
  }
  if (binding == nullptr || binding->baseAddress == 0u) return VK_FALSE;
  const VkObjectType type = data->objectCount > 0u && data->pObjects != nullptr ? data->pObjects[0].objectType
                                                                                 : VK_OBJECT_TYPE_UNKNOWN;
  const std::uint64_t handle = data->objectCount > 0u && data->pObjects != nullptr ? data->pObjects[0].objectHandle : 0u;
  const bool internal_object = (binding->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) != 0u;
  const std::lock_guard lock(g_range_mutex);
  if (binding->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT) {
    ++g_bind_count;
    g_bind_live[binding->baseAddress] = {
        binding->baseAddress, binding->size,
        std::format("{}{} 0x{:X}", internal_object ? "driver-internal " : "", ObjectTypeName(type), handle), 0u};
  } else {
    ++g_unbind_count;
    Range freed;
    const auto it = g_bind_live.find(binding->baseAddress);
    if (it != g_bind_live.end()) {
      freed = std::move(it->second);
      g_bind_live.erase(it);
    } else {
      freed = {binding->baseAddress, binding->size,
               std::format("{}{} 0x{:X}", internal_object ? "driver-internal " : "", ObjectTypeName(type), handle), 0u};
    }
    freed.freed_ms = NowMs();
    if (g_bind_freed.size() >= 16384u) g_bind_freed.erase(g_bind_freed.begin(), g_bind_freed.begin() + 2048);
    g_bind_freed.push_back(std::move(freed));
  }
  return VK_FALSE;
}
}  // namespace internal

// vkCreateInstance (vulkan_layer.cpp, test build, when the instance has VK_EXT_debug_utils): the messenger that
// receives the driver's address binding reports. They only come once a device asks for the feature (SetExtras).
inline void OnInstanceCreated(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_addr) {
  using namespace internal;
  if (instance == VK_NULL_HANDLE || get_instance_proc_addr == nullptr || g_messenger != VK_NULL_HANDLE) return;
  const auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
      get_instance_proc_addr(instance, "vkCreateDebugUtilsMessengerEXT"));
  g_destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
      get_instance_proc_addr(instance, "vkDestroyDebugUtilsMessengerEXT"));
  if (create == nullptr || g_destroy_messenger == nullptr) return;
  VkDebugUtilsMessengerCreateInfoEXT info = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT
                         | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                         | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
  info.pfnUserCallback = &OnDebugMessage;
  VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
  if (create(instance, &info, nullptr, &messenger) == VK_SUCCESS) {
    g_messenger = messenger;
    g_instance = instance;
  }
}
// vkDestroyInstance (before the instance goes).
inline void OnInstanceDestroyed(VkInstance instance) {
  using namespace internal;
  if (instance == VK_NULL_HANDLE || instance != g_instance || g_messenger == VK_NULL_HANDLE) return;
  if (g_destroy_messenger != nullptr) g_destroy_messenger(instance, g_messenger, nullptr);
  g_messenger = VK_NULL_HANDLE;
  g_instance = VK_NULL_HANDLE;
}
// vkCreateDevice, after OnDeviceCreated: whether the device got the driver's crash data and the binding report.
inline void SetExtras(bool vendor_binary, bool binding_report) {
  using namespace internal;
  g_vendor_binary = vendor_binary;
  g_binding_report = binding_report && g_messenger != VK_NULL_HANDLE;
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit GPU crash: driver crash data file {}, address binding report {} (image "
                                    "and other object addresses for the fault match)",
                                    g_vendor_binary ? "on" : "not available",
                                    g_binding_report ? "on" : (binding_report ? "off (no debug messenger)" : "not available"))
                            .c_str());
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

// rt_poc GameBufferWithAddress / ForgetGameBuffer (Dec 13 2026): a game buffer DGI reads by address, and its destroy.
inline void NoteGameBuffer(std::uint64_t address, std::uint64_t size) {
  using namespace internal;
  if (address == 0u) return;
  const std::lock_guard lock(g_range_mutex);
  g_game_live[address] = {address, size, "game buffer", 0u};
}
inline void ForgetGameBuffer(std::uint64_t address) {
  using namespace internal;
  if (address == 0u) return;
  const std::lock_guard lock(g_range_mutex);
  const auto it = g_game_live.find(address);
  if (it == g_game_live.end()) return;
  Range freed = std::move(it->second);
  g_game_live.erase(it);
  freed.freed_ms = NowMs();
  if (g_game_freed.size() >= 4096u) g_game_freed.erase(g_game_freed.begin(), g_game_freed.begin() + 512);
  g_game_freed.push_back(std::move(freed));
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
  if (command_buffer == VK_NULL_HANDLE) return;
  const auto id = static_cast<std::size_t>(pass);
  // Label opens before the start checkpoint and closes after the end checkpoint.
  if (!end && g_begin_label != nullptr && id < kLabels.size()) {
    VkDebugUtilsLabelEXT label = {VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = LabelText(id).c_str();
    label.color[0] = 0.2f;  // teal in RenderDoc / Nsight, so DGI's passes stand out from the game's
    label.color[1] = 0.8f;
    label.color[2] = 0.7f;
    label.color[3] = 1.0f;
    g_begin_label(command_buffer, &label);
  }
  if (g_set_checkpoint != nullptr) {
    // Low 32 bits: tag, pass, start / end; high 32 bits (64-bit builds): the present count at recording.
    const std::uint64_t value = kTag | (static_cast<std::uint64_t>(pass) << 1u) | (end ? 1u : 0u)
                                | (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g_presents.load(std::memory_order_relaxed)))
                                   << 32u);
    g_set_checkpoint(command_buffer, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(value)));
  }
  if (end && g_end_label != nullptr && id < kLabels.size()) g_end_label(command_buffer);
}

// Names one of DGI's Vulkan objects ("DGI <name>") for RenderDoc, Nsight and the validation layer.
inline void NameObject(VkObjectType type, std::uint64_t handle, const char* name) {
  using namespace internal;
  if (g_set_name == nullptr || g_device == VK_NULL_HANDLE || handle == 0u || name == nullptr) return;
  const std::string text = std::string("DGI ") + name;
  VkDebugUtilsObjectNameInfoEXT info = {VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
  info.objectType = type;
  info.objectHandle = handle;
  info.pObjectName = text.c_str();
  g_set_name(g_device, &info);
}

#else

inline void OnDeviceCreated(VkDevice, PFN_vkGetDeviceProcAddr, bool, bool) {}
inline PFN_vkVoidFunction Wrap(const char*, PFN_vkVoidFunction) { return nullptr; }
inline void Mark(VkCommandBuffer, Pass, bool) {}
inline void NameObject(VkObjectType, std::uint64_t, const char*) {}
inline void NoteBuffer(std::uint64_t, std::uint64_t, const char*) {}
inline void NoteBound(std::size_t, const char*, std::uint64_t) {}
inline void RegisterEvents() {}
inline void ForgetBuffer(std::uint64_t) {}
inline void NoteGameBuffer(std::uint64_t, std::uint64_t) {}
inline void OnInstanceCreated(VkInstance, PFN_vkGetInstanceProcAddr) {}
inline void OnInstanceDestroyed(VkInstance) {}
inline void SetExtras(bool, bool) {}
inline void ForgetGameBuffer(std::uint64_t) {}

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
