/*
 * Copyright (C) 2026 the author
 * SPDX-License-Identifier: MIT
 */

// Saved pipeline cache for DGI's own compute pipelines (Dec 7 2026; the author: "precompile as much of the mod as
// possible").
// - One VkPipelineCache, shared by the pipelines the mod makes itself: RT (rt_poc), contact shadows / GI / skin
//   (adapter_runtime), SSSR (sssr_runtime) and AO (xegtao_runtime).
// - Kept between runs in <game folder>\dgi-pipeline-cache.bin, so the second run builds them from the saved
//   binaries instead of compiling them again (the driver's own disk cache can be wiped by a driver update; AMD and
//   NVIDIA both accept their own data back and ignore data from another GPU or driver).
// - Saved from the present thread 5 s after the last new pipeline, and once more when the device goes.
// - Setting `PipelineCacheFile` in [renodx-preset1]: 1 (default) on, 0 off (pipelines made with no cache, as before).
// - Frame generation's two pipelines (fg_swapchain, below ReShade) are left out on purpose.
// The functions come from the caller's own device getter (our Vulkan layer's chain). The first try (Dec 7 23:05) used
// vulkan-1.dll's vkGetDeviceProcAddr and got nothing ("Vulkan functions not found"), so the cache never ran.
// Log prefix: "Detroit pipeline cache:".

#pragma once

#include <Windows.h>

#include <vulkan/vulkan.h>

#include <include/reshade.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace renodx::games::detroitbecomehuman::dlss::pipeline_disk_cache {

inline constexpr char kMagic[8] = {'D', 'G', 'I', 'P', 'C', 'v', '1', '\0'};
inline constexpr std::uint64_t kSaveAfterIdleMs = 5000u;
inline constexpr std::size_t kMaxFileBytes = 512u * 1024u * 1024u;

struct State {
  std::mutex mutex;
  bool setting_read = false;
  bool enabled = true;
  VkDevice device = VK_NULL_HANDLE;
  VkPipelineCache cache = VK_NULL_HANDLE;
  PFN_vkGetPipelineCacheData get_data = nullptr;
  PFN_vkDestroyPipelineCache destroy = nullptr;
  std::atomic<bool> dirty{false};
  std::atomic<std::uint64_t> last_create_ms{0u};
  std::atomic<std::uint32_t> created{0u};
  std::size_t saved_bytes = 0u;
};

// Time spent making our pipelines this run, and the slowest one (microseconds; see NoteCreated).
inline std::atomic<std::uint64_t> g_create_total_us{0u};
inline std::atomic<std::uint64_t> g_create_slowest_us{0u};

// Time stamp for NoteCreated (Dec 8 2026: how long each of our pipelines takes to make, to see whether making them
// ahead of time at start would save a hitch; logged with the save line).
inline std::uint64_t NowUs() {
  LARGE_INTEGER frequency;
  LARGE_INTEGER counter;
  QueryPerformanceFrequency(&frequency);
  QueryPerformanceCounter(&counter);
  return static_cast<std::uint64_t>(counter.QuadPart) * 1000000ull / static_cast<std::uint64_t>(frequency.QuadPart);
}

// When this thread last asked for the cache: every caller calls Get() as an argument of its create call, so this is
// the create's start.
inline thread_local std::uint64_t t_create_started_us = 0u;

inline State& Shared() {
  static State state;
  return state;
}

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit pipeline cache: " + text).c_str());
}

inline std::wstring FilePath() {
  wchar_t path[MAX_PATH] = {};
  const DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
  std::wstring text(path, length);
  const auto slash = text.find_last_of(L"\\/");
  if (slash != std::wstring::npos) text.resize(slash + 1u);
  return text + L"dgi-pipeline-cache.bin";
}

// FNV-1a over the data, to catch a torn or damaged file before the driver sees it.
inline std::uint64_t Checksum(const std::uint8_t* data, std::size_t size) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0u; i < size; ++i) {
    h ^= data[i];
    h *= 1099511628211ull;
  }
  return h;
}

inline std::vector<std::uint8_t> ReadFileData() {
  std::vector<std::uint8_t> data;
  FILE* file = _wfopen(FilePath().c_str(), L"rb");
  if (file == nullptr) return data;
  char magic[8] = {};
  std::uint64_t size = 0u;
  std::uint64_t sum = 0u;
  if (std::fread(magic, 1u, 8u, file) == 8u && std::memcmp(magic, kMagic, 8u) == 0
      && std::fread(&size, sizeof(size), 1u, file) == 1u && std::fread(&sum, sizeof(sum), 1u, file) == 1u
      && size > 0u && size <= kMaxFileBytes) {
    data.resize(static_cast<std::size_t>(size));
    if (std::fread(data.data(), 1u, data.size(), file) != data.size() || Checksum(data.data(), data.size()) != sum) {
      data.clear();
    }
  }
  std::fclose(file);
  return data;
}

inline bool WriteFileData(const std::vector<std::uint8_t>& data) {
  const std::wstring path = FilePath();
  const std::wstring temp = path + L".tmp";
  FILE* file = _wfopen(temp.c_str(), L"wb");
  if (file == nullptr) return false;
  const std::uint64_t size = data.size();
  const std::uint64_t sum = Checksum(data.data(), data.size());
  const bool written = std::fwrite(kMagic, 1u, 8u, file) == 8u && std::fwrite(&size, sizeof(size), 1u, file) == 1u
                       && std::fwrite(&sum, sizeof(sum), 1u, file) == 1u
                       && std::fwrite(data.data(), 1u, data.size(), file) == data.size();
  const bool closed = std::fclose(file) == 0;
  if (!written || !closed) {
    DeleteFileW(temp.c_str());
    return false;
  }
  return MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != FALSE;
}

inline PFN_vkVoidFunction DeviceFunction(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc_addr,
                                         const char* name) {
  return get_device_proc_addr != nullptr ? get_device_proc_addr(device, name) : nullptr;
}

// Must be called with the mutex held and the device alive.
inline void SaveLocked(State& s, const char* why) {
  if (s.cache == VK_NULL_HANDLE || s.get_data == nullptr) return;
  s.dirty.store(false, std::memory_order_release);
  std::size_t size = 0u;
  if (s.get_data(s.device, s.cache, &size, nullptr) != VK_SUCCESS || size == 0u || size > kMaxFileBytes) return;
  std::vector<std::uint8_t> data(size);
  const VkResult result = s.get_data(s.device, s.cache, &size, data.data());
  if ((result != VK_SUCCESS && result != VK_INCOMPLETE) || size == 0u) return;
  data.resize(size);
  if (size == s.saved_bytes) {  // nothing new (every pipeline came from the saved file)
    Log(std::format("nothing new to save ({} pipelines made this run, {:.1f} ms in all, slowest {:.1f} ms; {})",
                    s.created.load(std::memory_order_relaxed),
                    static_cast<double>(g_create_total_us.load(std::memory_order_relaxed)) / 1000.0,
                    static_cast<double>(g_create_slowest_us.load(std::memory_order_relaxed)) / 1000.0, why));
    return;
  }
  if (WriteFileData(data)) {
    s.saved_bytes = size;
    Log(std::format("saved {} KB ({} pipelines made this run, {:.1f} ms in all, slowest {:.1f} ms; {})",
                    (size + 1023u) / 1024u, s.created.load(std::memory_order_relaxed),
                    static_cast<double>(g_create_total_us.load(std::memory_order_relaxed)) / 1000.0,
                    static_cast<double>(g_create_slowest_us.load(std::memory_order_relaxed)) / 1000.0, why));
  } else {
    Log("could not write dgi-pipeline-cache.bin");
  }
}

// The cache for this device (VK_NULL_HANDLE when off or unavailable: callers then pass no cache, as before).
inline VkPipelineCache Get(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc_addr) {
  auto& s = Shared();
  t_create_started_us = NowUs();
  const std::lock_guard lock(s.mutex);
  if (!s.setting_read) {
    s.setting_read = true;
    std::uint32_t value = 1u;
    if (reshade::get_config_value(nullptr, "renodx-preset1", "PipelineCacheFile", value)) s.enabled = value != 0u;
    if (!s.enabled) Log("off (PipelineCacheFile=0)");
  }
  if (!s.enabled || device == VK_NULL_HANDLE || get_device_proc_addr == nullptr) return VK_NULL_HANDLE;
  if (s.device == device) return s.cache;
  // A new device (the old one is gone; its cache went with it, see Forget).
  s.device = device;
  s.cache = VK_NULL_HANDLE;
  s.saved_bytes = 0u;
  const auto create = reinterpret_cast<PFN_vkCreatePipelineCache>(DeviceFunction(device, get_device_proc_addr, "vkCreatePipelineCache"));
  s.get_data = reinterpret_cast<PFN_vkGetPipelineCacheData>(DeviceFunction(device, get_device_proc_addr, "vkGetPipelineCacheData"));
  s.destroy = reinterpret_cast<PFN_vkDestroyPipelineCache>(DeviceFunction(device, get_device_proc_addr, "vkDestroyPipelineCache"));
  if (create == nullptr || s.get_data == nullptr || s.destroy == nullptr) {
    Log("Vulkan functions not found; pipelines made with no cache");
    return VK_NULL_HANDLE;
  }
  const std::vector<std::uint8_t> data = ReadFileData();
  VkPipelineCacheCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  info.initialDataSize = data.size();
  info.pInitialData = data.empty() ? nullptr : data.data();
  VkResult result = create(device, &info, nullptr, &s.cache);
  if (result != VK_SUCCESS && !data.empty()) {
    info.initialDataSize = 0u;
    info.pInitialData = nullptr;
    result = create(device, &info, nullptr, &s.cache);
  }
  if (result != VK_SUCCESS) {
    s.cache = VK_NULL_HANDLE;
    Log(std::format("vkCreatePipelineCache failed ({}); pipelines made with no cache", static_cast<int>(result)));
    return VK_NULL_HANDLE;
  }
  s.saved_bytes = data.size();
  Log(data.empty() ? std::string("new cache (no saved file yet)")
                   : std::format("loaded {} KB from dgi-pipeline-cache.bin", (data.size() + 1023u) / 1024u));
  return s.cache;
}

// After a pipeline was made with the cache.
// code / code_bytes: the pipeline's SPIR-V, named in the log when the create took over 20 ms (a compile, not a cache
// hit: Dec 8 2026, two such took 197 and 1339 ms mid-play), by size and checksum.
inline void NoteCreated(const void* code = nullptr, std::size_t code_bytes = 0u) {
  auto& s = Shared();
  const std::uint64_t started_us = t_create_started_us;
  t_create_started_us = 0u;
  if (started_us != 0u) {
    const std::uint64_t took = NowUs() - started_us;
    if (took > 20000u) {
      Log(std::format("slow create: {:.1f} ms, shader {} bytes, checksum {:016X} (compiled, not in the saved file)",
                      static_cast<double>(took) / 1000.0, code_bytes,
                      code != nullptr ? Checksum(static_cast<const std::uint8_t*>(code), code_bytes) : 0ull));
    }
    g_create_total_us.fetch_add(took, std::memory_order_relaxed);
    auto seen = g_create_slowest_us.load(std::memory_order_relaxed);
    while (took > seen && !g_create_slowest_us.compare_exchange_weak(seen, took, std::memory_order_relaxed)) {
    }
  }
  s.created.fetch_add(1u, std::memory_order_relaxed);
  s.last_create_ms.store(GetTickCount64(), std::memory_order_release);
  s.dirty.store(true, std::memory_order_release);
}

// From the present handler: saves once no new pipeline came for 5 s.
// Dec 10 2026 review: the save (reading the cache, writing the file with write-through) ran on the present thread and
// could cost that frame a hitch. It now runs on a short-lived worker thread (one at a time; the add-on module stays
// loaded for the process). Forget (device destroy) takes the same lock, so the two never overlap.
inline std::atomic<bool> g_save_running{false};
inline void SaveIfIdle() {
  auto& s = Shared();
  if (!s.dirty.load(std::memory_order_acquire)) return;
  if (GetTickCount64() - s.last_create_ms.load(std::memory_order_acquire) < kSaveAfterIdleMs) return;
  bool expected = false;
  if (!g_save_running.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
  try {
    std::thread([] {
      auto& shared = Shared();
      {
        const std::lock_guard lock(shared.mutex);
        SaveLocked(shared, "5 s after the last one");
      }
      g_save_running.store(false, std::memory_order_release);
    }).detach();
  } catch (...) {
    // No thread: save here, as before.
    {
      const std::lock_guard lock(s.mutex);
      SaveLocked(s, "5 s after the last one");
    }
    g_save_running.store(false, std::memory_order_release);
  }
}

// From destroy_device (the device is still alive there): save, then drop the cache.
inline void Forget(VkDevice device) {
  auto& s = Shared();
  const std::lock_guard lock(s.mutex);
  if (s.device != device || device == VK_NULL_HANDLE) return;
  if (s.dirty.load(std::memory_order_acquire)) SaveLocked(s, "device closing");
  if (s.cache != VK_NULL_HANDLE && s.destroy != nullptr) s.destroy(device, s.cache, nullptr);
  s.cache = VK_NULL_HANDLE;
  s.device = VK_NULL_HANDLE;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::pipeline_disk_cache
