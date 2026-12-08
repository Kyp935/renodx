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
#include "bug_watch.hpp"  // pipeline timing (Dec 7 2026, test builds)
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

// ---- Logging -------------------------------------------------------------------------

void Log(reshade::log::level level, std::string_view message) noexcept {
  try {
    const std::string text = std::string("Detroit FG: ") + std::string(message);
    reshade::log::message(level, text.c_str());
  } catch (...) {
    // Diagnostics must never change control flow.
  }
}
void LogInfo(std::string_view message) noexcept { Log(reshade::log::level::info, message); }
void LogWarning(std::string_view message) noexcept { Log(reshade::log::level::warning, message); }
void LogError(std::string_view message) noexcept { Log(reshade::log::level::error, message); }

// Logs `message` the first time only.
void LogOnce(std::atomic<bool>& flag, reshade::log::level level, std::string_view message) noexcept {
  if (!flag.exchange(true, std::memory_order_relaxed)) Log(level, message);
}

std::string Narrow(std::wstring_view text) {
  if (text.empty()) return {};
  const int size = WideCharToMultiByte(
      CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
  if (size <= 0) return {};
  std::string result(static_cast<std::size_t>(size), '\0');
  (void)WideCharToMultiByte(
      CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), size, nullptr, nullptr);
  return result;
}

std::string ModuleName(HMODULE module) {
  if (module == nullptr) return "(none)";
  std::vector<wchar_t> buffer(1024u);
  const DWORD length = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
  if (length == 0u) return "(unknown)";
  return Narrow(std::filesystem::path(std::wstring(buffer.data(), length)).filename().wstring());
}

// ---- The layer below ReShade -----------------------------------------------------------

// The loader's link that ReShade reads, with our GetDeviceProcAddr in place of the real
// next layer's. ReShade advances past it to the real link's successor.
VkLayerDeviceLink g_link_copy = {};
PFN_vkGetDeviceProcAddr g_next_get_device_proc_addr = nullptr;
// What AMD's Vulkan calls and the add-on's own recording go through: the layer below
// ReShade, or, with ReShade.ini [RENODX_DETROIT_FG] HideCaptureLayer=1, the bottom of the
// layer chain (the loader and the driver), skipping layers such as TikTok LIVE Studio's
// capture hook that would otherwise see AMD's swapchains, presents and frames.
PFN_vkGetDeviceProcAddr g_amd_get_device_proc_addr = nullptr;
bool g_skipped_lower_layers = false;
std::atomic<bool> g_installed{false};
std::atomic<bool> g_device_ready{false};
DeviceSetup g_setup = {};  // written once before g_device_ready is set
PFN_vkQueueSubmit g_next_queue_submit = nullptr;
// Below ReShade, for the layout changes around AMD's prepare step (written with g_setup).
PFN_vkCmdPipelineBarrier g_next_cmd_pipeline_barrier = nullptr;

// Next-layer functions behind our swapchain entry points, filled when ReShade asks.
enum class Next : std::size_t {
  kCreateSwapchain,
  kDestroySwapchain,
  kGetSwapchainImages,
  kAcquireNextImage,
  kAcquireNextImage2,
  kQueuePresent,
  kSetHdrMetadata,
  kGetSwapchainStatus,
  kReleaseSwapchainImages,
  kWaitForPresent,
  // Functions that take any object handle, or a swapchain, outside the swapchain
  // extension; answered here for AMD's swapchain (see "Other uses of the handle").
  kSetPrivateData,
  kSetPrivateDataExt,
  kGetPrivateData,
  kGetPrivateDataExt,
  kSetDebugUtilsObjectName,
  kSetDebugUtilsObjectTag,
  kDebugMarkerSetObjectName,
  kDebugMarkerSetObjectTag,
  kAcquireFullScreenExclusive,
  kReleaseFullScreenExclusive,
  // Video memory diagnostics: every allocation that passes through ReShade.
  kAllocateMemory,
  // GPU breadcrumbs: a mark at the start and end of every command buffer, and the queues.
  kBeginCommandBuffer,
  kEndCommandBuffer,
  kGetDeviceQueue,
  kGetDeviceQueue2,
  // Shared queues: the game's calls on AMD's present and image acquire queues.
  kQueueSubmit,
  kQueueSubmit2,
  kQueueSubmit2Khr,
  kQueueBindSparse,
  kQueueWaitIdle,
  kDeviceWaitIdle,
  // HUD-less copy: the game's views, framebuffers and render passes, and the render
  // passes and barriers recorded around Detroit's UI and final pass.
  kCreateImageView,
  kDestroyImageView,
  kCreateFramebuffer,
  kDestroyFramebuffer,
  kCreateRenderPass,
  kDestroyRenderPass,
  kCmdBeginRenderPass,
  kCmdEndRenderPass,
  kCmdPipelineBarrier,
  // Pipeline timing (Dec 7 2026, test builds only: bug_watch.hpp).
  kCreateGraphicsPipelines,
  kCreateComputePipelines,
  kCount,
};
std::array<std::atomic<PFN_vkVoidFunction>, static_cast<std::size_t>(Next::kCount)> g_next = {};

template <typename T>
T NextFunction(Next which) {
  return reinterpret_cast<T>(g_next[static_cast<std::size_t>(which)].load(std::memory_order_acquire));
}

// ---- Shared queues ---------------------------------------------------------------------------
// Vulkan allows one thread at a time on a queue. Detroit creates every queue that can
// present, so AMD's present queue is one of the game's own (borrowed in vulkan_layer.cpp),
// and a GPU crash report showed one of the game's command buffers running on it: the game
// and AMD's presenter thread used it at the same moment, which corrupts the driver's state
// (the GPU crashes after menus, loading screens and alt-tab with frame generation on).
// Every call on AMD's present queue and image acquire queue now takes that queue's lock,
// from the game (below ReShade) and from AMD's runtime, and whole-device waits wait for
// one queue at a time under its lock.
std::recursive_mutex g_present_queue_lock;
std::recursive_mutex g_acquire_queue_lock;
std::atomic<std::uint32_t> g_game_present_queue_uses{0u};   // whole session
std::atomic<std::uint32_t> g_game_present_queue_window{0u};  // since the last summary

// NVIDIA DLSS frame generation: Streamline's queues (graphics, two compute, optical
// flow), all borrowed from the game's, one lock each.
std::array<std::recursive_mutex, 4> g_streamline_queue_locks;
std::array<std::atomic<std::uint32_t>, 4> g_game_streamline_queue_uses = {};
std::atomic<bool> g_streamline_connect_called{false};
// The game's own queue too, with NVIDIA DLSS: Streamline presents the game's frames, and
// with frame generation from a thread of its own, on the queue the game presents with.
std::recursive_mutex g_streamline_game_queue_lock;

std::recursive_mutex* QueueLock(VkQueue queue) {
  if (queue == VK_NULL_HANDLE || !g_device_ready.load(std::memory_order_acquire)) return nullptr;
  if (queue == g_setup.present_queue) return &g_present_queue_lock;
  if (queue == g_setup.acquire_queue) return &g_acquire_queue_lock;
  if (g_setup.streamline) {
    for (std::size_t i = 0u; i < g_setup.streamline_queues.size(); ++i) {
      if (queue == g_setup.streamline_queues[i]) return &g_streamline_queue_locks[i];
    }
    if (queue == g_setup.game_queue) return &g_streamline_game_queue_lock;
  }
  return nullptr;
}

class QueueGuard {
 public:
  explicit QueueGuard(VkQueue queue) : lock_(QueueLock(queue)) {
    if (lock_ != nullptr) lock_->lock();
  }
  ~QueueGuard() {
    if (lock_ != nullptr) lock_->unlock();
  }
  QueueGuard(const QueueGuard&) = delete;
  QueueGuard& operator=(const QueueGuard&) = delete;
  bool locked() const { return lock_ != nullptr; }

 private:
  std::recursive_mutex* lock_;
};

// NVIDIA DLSS: waits for a guarded queue's work without holding its lock while the GPU
// works. With frame generation on, Streamline's present thread may still need that queue
// to finish the very work being waited for, so a lock held through vkQueueWaitIdle might
// never be released. Instead: an empty submit with a fence under the lock (it signals
// once all earlier work on the queue is done), then the fence wait outside the lock.
// Nothing when this does not apply (AMD, an unguarded queue, a missing function); the
// caller then waits as before.
std::optional<VkResult> WaitQueueWithFence(VkQueue queue) {
  if (!g_setup.streamline || QueueLock(queue) == nullptr) return std::nullopt;
  const VkDevice device = g_setup.device;
  const PFN_vkGetDeviceProcAddr get = g_next_get_device_proc_addr;
  if (device == VK_NULL_HANDLE || get == nullptr) return std::nullopt;
  const auto create_fence = reinterpret_cast<PFN_vkCreateFence>(get(device, "vkCreateFence"));
  const auto destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(get(device, "vkDestroyFence"));
  const auto wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(get(device, "vkWaitForFences"));
  const auto submit = reinterpret_cast<PFN_vkQueueSubmit>(get(device, "vkQueueSubmit"));
  if (create_fence == nullptr || destroy_fence == nullptr || wait_for_fences == nullptr || submit == nullptr) {
    return std::nullopt;
  }
  VkFenceCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  if (create_fence(device, &info, nullptr, &fence) != VK_SUCCESS || fence == VK_NULL_HANDLE) return std::nullopt;
  VkResult result = VK_SUCCESS;
  {
    const QueueGuard guard(queue);
    result = submit(queue, 0u, nullptr, fence);
  }
  if (result == VK_SUCCESS) result = wait_for_fences(device, 1u, &fence, VK_TRUE, UINT64_MAX);
  destroy_fence(device, fence, nullptr);
  return result;
}

// ---- AMD runtime ----------------------------------------------------------------------

struct Runtime {
  std::mutex mutex;  // loading, swapchain creation and destruction
  bool load_attempted = false;
  bool available = false;
  // The application-level handle of the game's GPU, for AMD's DLL (see below).
  VkPhysicalDevice app_physical_device = VK_NULL_HANDLE;
  bool disabled = false;  // a setup problem turned frame generation off for this session
  HMODULE loader = nullptr;
  HMODULE frame_generation = nullptr;
  PfnFfxCreateContext create = nullptr;
  PfnFfxDestroyContext destroy = nullptr;
  PfnFfxQuery query = nullptr;
  PfnFfxDispatch dispatch = nullptr;
  PfnFfxConfigure configure = nullptr;
};

Runtime& GetRuntime() {
  static Runtime runtime;
  return runtime;
}

// Where a crash inside the AMD runtime happened (the guards below catch it). Filled by
// the exception filter while the faulting stack is still intact; read on the same thread.
struct FaultInfo {
  DWORD code = 0u;
  std::uintptr_t address = 0u;   // the faulting instruction
  std::uintptr_t access = 0u;    // access violation: 0 read, 1 write, 8 execute
  std::uintptr_t target = 0u;    // access violation: the address accessed
  std::array<std::uintptr_t, 16u> registers = {};  // rax rbx rcx rdx rsi rdi rbp rsp r8-r15
  std::array<std::uintptr_t, 20u> stack = {};      // code addresses found on the stack
  std::size_t stack_count = 0u;
  bool valid = false;
};
thread_local FaultInfo g_last_fault;

bool IsCodeAddress(std::uintptr_t value) {
  if (value < 0x10000u) return false;
  MEMORY_BASIC_INFORMATION info = {};
  if (VirtualQuery(reinterpret_cast<const void*>(value), &info, sizeof(info)) != sizeof(info)) return false;
  constexpr DWORD kExecute =
      PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
  return info.State == MEM_COMMIT && info.Type == MEM_IMAGE && (info.Protect & kExecute) != 0u;
}

int CaptureFault(EXCEPTION_POINTERS* pointers) {
  auto& fault = g_last_fault;
  fault = {};
  if (pointers == nullptr || pointers->ExceptionRecord == nullptr) return EXCEPTION_EXECUTE_HANDLER;
  const auto* record = pointers->ExceptionRecord;
  fault.valid = true;
  fault.code = record->ExceptionCode;
  fault.address = reinterpret_cast<std::uintptr_t>(record->ExceptionAddress);
  if (record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record->NumberParameters >= 2u) {
    fault.access = record->ExceptionInformation[0];
    fault.target = record->ExceptionInformation[1];
  }
  if (const auto* context = pointers->ContextRecord; context != nullptr) {
    fault.registers = {context->Rax, context->Rbx, context->Rcx, context->Rdx,
                       context->Rsi, context->Rdi, context->Rbp, context->Rsp,
                       context->R8,  context->R9,  context->R10, context->R11,
                       context->R12, context->R13, context->R14, context->R15};
    const auto* tib = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
    const auto base = tib != nullptr ? reinterpret_cast<std::uintptr_t>(tib->StackBase) : 0u;
    std::uintptr_t slot = context->Rsp;
    for (std::size_t scanned = 0u; slot + sizeof(std::uintptr_t) <= base && scanned < 4096u
                                   && fault.stack_count < fault.stack.size();
         ++scanned, slot += sizeof(std::uintptr_t)) {
      const std::uintptr_t value = *reinterpret_cast<const std::uintptr_t*>(slot);
      if (IsCodeAddress(value)) fault.stack[fault.stack_count++] = value;
    }
  }
  return EXCEPTION_EXECUTE_HANDLER;
}

#ifdef _MSC_VER
ffxReturnCode_t GuardedCreate(
    PfnFfxCreateContext fn, ffxContext* context, ffxCreateContextDescHeader* desc, DWORD* fault) {
  __try {
    return fn(context, desc, nullptr);
  } __except (CaptureFault(GetExceptionInformation())) {
    *fault = GetExceptionCode();
    return kSehFault;
  }
}
ffxReturnCode_t GuardedQuery(
    PfnFfxQuery fn, ffxContext* context, ffxQueryDescHeader* desc, DWORD* fault) {
  __try {
    return fn(context, desc);
  } __except (CaptureFault(GetExceptionInformation())) {
    *fault = GetExceptionCode();
    return kSehFault;
  }
}
ffxReturnCode_t GuardedDispatch(
    PfnFfxDispatch fn, ffxContext* context, const ffxDispatchDescHeader* desc, DWORD* fault) {
  __try {
    return fn(context, desc);
  } __except (CaptureFault(GetExceptionInformation())) {
    *fault = GetExceptionCode();
    return kSehFault;
  }
}
ffxReturnCode_t GuardedDestroy(PfnFfxDestroyContext fn, ffxContext* context, DWORD* fault) {
  __try {
    return fn(context, nullptr);
  } __except (CaptureFault(GetExceptionInformation())) {
    *fault = GetExceptionCode();
    return kSehFault;
  }
}
ffxReturnCode_t GuardedConfigure(
    PfnFfxConfigure fn, ffxContext* context, const ffxConfigureDescHeader* desc, DWORD* fault) {
  __try {
    return fn(context, desc);
  } __except (CaptureFault(GetExceptionInformation())) {
    *fault = GetExceptionCode();
    return kSehFault;
  }
}
bool GuardedDestroySwapchain(
    PFN_vkDestroySwapchainFFXAPI fn,
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks* allocator,
    DWORD* fault) {
  __try {
    fn(device, swapchain, allocator, nullptr);
    return true;
  } __except (CaptureFault(GetExceptionInformation())) {
    *fault = GetExceptionCode();
    return false;
  }
}
#else
ffxReturnCode_t GuardedCreate(
    PfnFfxCreateContext fn, ffxContext* context, ffxCreateContextDescHeader* desc, DWORD*) {
  return fn(context, desc, nullptr);
}
ffxReturnCode_t GuardedQuery(PfnFfxQuery fn, ffxContext* context, ffxQueryDescHeader* desc, DWORD*) {
  return fn(context, desc);
}
ffxReturnCode_t GuardedDispatch(
    PfnFfxDispatch fn, ffxContext* context, const ffxDispatchDescHeader* desc, DWORD*) {
  return fn(context, desc);
}
ffxReturnCode_t GuardedDestroy(PfnFfxDestroyContext fn, ffxContext* context, DWORD*) {
  return fn(context, nullptr);
}
ffxReturnCode_t GuardedConfigure(
    PfnFfxConfigure fn, ffxContext* context, const ffxConfigureDescHeader* desc, DWORD*) {
  return fn(context, desc);
}
bool GuardedDestroySwapchain(
    PFN_vkDestroySwapchainFFXAPI fn,
    VkDevice device,
    VkSwapchainKHR swapchain,
    const VkAllocationCallbacks* allocator,
    DWORD*) {
  fn(device, swapchain, allocator, nullptr);
  return true;
}
#endif

// "module+offset" for a code address.
std::string DescribeAddress(std::uintptr_t address) {
  HMODULE module = nullptr;
  if (address == 0u
      || GetModuleHandleExW(
             GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
             reinterpret_cast<LPCWSTR>(address),
             &module)
             == FALSE
      || module == nullptr) {
    return std::format("0x{:X}", address);
  }
  return std::format("{}+0x{:X}", ModuleName(module), address - reinterpret_cast<std::uintptr_t>(module));
}

std::string DescribeFault() {
  const auto& fault = g_last_fault;
  if (!fault.valid) return {};
  static constexpr std::array<const char*, 16u> kNames = {
      "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
      "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"};
  std::string text = std::format(" at {}", DescribeAddress(fault.address));
  if (fault.code == EXCEPTION_ACCESS_VIOLATION) {
    text += std::format(
        " ({} of 0x{:X})",
        fault.access == 1u ? "write" : (fault.access == 8u ? "execute" : "read"),
        fault.target);
  }
  text += "; registers";
  for (std::size_t i = 0u; i < kNames.size(); ++i) text += std::format(" {}=0x{:X}", kNames[i], fault.registers[i]);
  text += "; stack";
  for (std::size_t i = 0u; i < fault.stack_count; ++i) text += " " + DescribeAddress(fault.stack[i]);
  return text;
}

std::string DescribeResult(ffxReturnCode_t code, DWORD fault) {
  if (code == kSehFault) {
    return std::format("crashed inside the AMD runtime, exception 0x{:08X}", fault) + DescribeFault();
  }
  return std::format("FFX code {}", code);
}

std::filesystem::path GetThisModuleDirectory() {
  HMODULE self = nullptr;
  if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&GetRuntime),
          &self)
      == FALSE) {
    return {};
  }
  std::vector<wchar_t> buffer(1024u);
  const DWORD length = GetModuleFileNameW(self, buffer.data(), static_cast<DWORD>(buffer.size()));
  if (length == 0u || length >= buffer.size() - 1u) return {};
  return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
}

std::filesystem::path GetExecutableDirectory() {
  std::vector<wchar_t> buffer(1024u);
  const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  if (length == 0u || length >= buffer.size() - 1u) return {};
  return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
}

// ---- AMD's Vulkan imports, routed below ReShade -----------------------------------------

// Vulkan 1.2 commands that AMD's DLL calls by their 1.2 names. Detroit creates a Vulkan
// 1.1 device, where only the KHR names are valid (VK_KHR_timeline_semaphore is enabled at
// device creation), yet a driver may still hand out a pointer for the 1.2 name. So the
// KHR name comes first, as ReShade does on a 1.1 device.
constexpr std::array<std::pair<std::string_view, const char*>, 3u> kKhrNames = {{
    {"vkWaitSemaphores", "vkWaitSemaphoresKHR"},
    {"vkGetSemaphoreCounterValue", "vkGetSemaphoreCounterValueKHR"},
    {"vkSignalSemaphore", "vkSignalSemaphoreKHR"},
}};

const char* KhrName(std::string_view name) {
  for (const auto& [core, khr] : kKhrNames) {
    if (core == name) return khr;
  }
  return nullptr;
}

PFN_vkVoidFunction NextDeviceFunction(VkDevice device, const char* name) {
  if (g_amd_get_device_proc_addr == nullptr || name == nullptr) return nullptr;
  if (const char* khr = KhrName(name); khr != nullptr) {
    if (const auto function = g_amd_get_device_proc_addr(device, khr); function != nullptr) {
      return function;
    }
  }
  return g_amd_get_device_proc_addr(device, name);
}

// ---- Phase 3 diagnostics: AMD's semaphore and submit calls ---------------------------------
// The first calls of each, and the first failures, go to the log. They are there to find
// why the first present through AMD's swapchain stopped the game (an access violation in
// nvoglv64.dll inside vkGetSemaphoreCounterValue), and go once the swapchain runs.

constexpr std::uint32_t kLoggedCalls = 8u;

struct CallCount {
  std::atomic<std::uint32_t> calls{0u};
  std::atomic<std::uint32_t> failures{0u};
  bool First() { return calls.fetch_add(1u, std::memory_order_relaxed) < kLoggedCalls; }
  bool Failure() { return failures.fetch_add(1u, std::memory_order_relaxed) < kLoggedCalls; }
  void Reset() {
    calls.store(0u, std::memory_order_relaxed);
    failures.store(0u, std::memory_order_relaxed);
  }
};

// The game's first presents and acquires on each new frame generation swapchain are
// logged (swapchain changes are where crashes happened); reset when a swapchain is made.
constexpr std::int32_t kLoggedSwapchainCalls = 3;
std::atomic<std::int32_t> g_present_log_budget{0};
std::atomic<std::int32_t> g_acquire_log_budget{0};

std::string DescribeHandles(const VkSemaphore* handles, std::uint32_t count) {
  std::string text;
  for (std::uint32_t i = 0u; i < count && i < 4u && handles != nullptr; ++i) {
    if (!text.empty()) text += ",";
    text += std::format("0x{:X}", reinterpret_cast<std::uintptr_t>(handles[i]));
  }
  return text.empty() ? std::string("none") : text;
}

// ---- Video memory diagnostics -------------------------------------------------------------
// Frame generation adds its own images on top of the game, the upscaler and the add-on's
// effects, and an 8 GB card at 3440x1440 has little room left. To tell a GPU crash that
// comes from running out of video memory from other causes, the video memory in use
// (VK_EXT_memory_budget, the same numbers Windows works with) goes to the log: around the
// frame generation swapchain and context, at each new peak, in the 10 s summaries, when an
// allocation fails and at a GPU crash. Failed allocations are logged for every caller
// below ReShade (the game, ReShade and the add-ons' effects, DLSS) and for AMD's runtime.

PFN_vkGetPhysicalDeviceMemoryProperties2 g_get_memory_properties2 = nullptr;
bool g_memory_budget = false;  // VK_EXT_memory_budget is supported
std::atomic<std::uint64_t> g_memory_peak{0u};
std::atomic<std::uint32_t> g_memory_lines{0u};
std::atomic<bool> g_memory_over_budget{false};
std::atomic<std::uint32_t> g_allocation_failures{0u};
PFN_vkAllocateMemory g_real_allocate_memory_amd = nullptr;
constexpr std::uint64_t kMemoryPeakStep = 256ull << 20u;  // a new peak is logged per 256 MB
constexpr std::uint32_t kMaxMemoryLines = 40u;
constexpr std::uint32_t kLoggedAllocationFailures = 16u;

// The card's own memory: the largest device-local heap (the other device-local heap some
// drivers show is a small window of the same memory that the CPU can write to).
struct MemoryUse {
  bool valid = false;
  std::uint32_t heap = 0u;
  std::uint64_t used = 0u;    // by this process
  std::uint64_t budget = 0u;  // what Windows lets this process keep in video memory
  std::uint64_t size = 0u;    // the heap's size
};

bool QueryMemory(VkPhysicalDeviceMemoryProperties* memory, VkPhysicalDeviceMemoryBudgetPropertiesEXT* budget) {
  if (g_get_memory_properties2 == nullptr || g_setup.physical_device == VK_NULL_HANDLE) return false;
  *budget = {};
  budget->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 properties = {};
  properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  properties.pNext = g_memory_budget ? budget : nullptr;
  g_get_memory_properties2(g_setup.physical_device, &properties);
  *memory = properties.memoryProperties;
  return true;
}

MemoryUse QueryMemoryUse() {
  MemoryUse use;
  VkPhysicalDeviceMemoryProperties memory = {};
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
  if (!QueryMemory(&memory, &budget)) return use;
  for (std::uint32_t i = 0u; i < memory.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; ++i) {
    const auto& heap = memory.memoryHeaps[i];
    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0u || heap.size <= use.size) continue;
    use.heap = i;
    use.size = heap.size;
    use.used = budget.heapUsage[i];
    use.budget = budget.heapBudget[i];
  }
  use.valid = g_memory_budget && use.size > 0u;
  return use;
}

double Gigabytes(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

std::string DescribeMemoryUse(const MemoryUse& use) {
  if (!use.valid) return "video memory use unknown";
  return std::format(
      "video memory {:.2f} GB in use, Windows' budget for the game {:.2f} GB (card {:.2f} GB){}",
      Gigabytes(use.used),
      Gigabytes(use.budget),
      Gigabytes(use.size),
      use.used > use.budget ? ", OVER BUDGET" : "");
}

// Room for frame generation to try again after it paused (Dec 8 2026): use at least 256 MB under Windows' budget, or
// unknown. (Dec 8 01:57 DLSS-G went off at 6.66 GB of a 6.63 GB budget; normal play runs ~0.45 GB under it.)
constexpr std::uint64_t kRetryMemoryRoom = 256ull << 20u;
bool MemoryHasRoom(const MemoryUse& use) { return !use.valid || use.used + kRetryMemoryRoom <= use.budget; }

// "X.XX GB" or "unknown", for before/after lines.
std::string DescribeUsed(const MemoryUse& use) {
  return use.valid ? std::format("{:.2f} GB", Gigabytes(use.used)) : std::string("unknown");
}

// About once a second while a frame generation swapchain exists: logs new peaks and going
// over or back under Windows' budget (Windows then moves memory to system RAM).
void CheckMemoryUse() {
  const MemoryUse use = QueryMemoryUse();
  if (!use.valid) return;
  const bool over = use.used > use.budget;
  const bool was_over = g_memory_over_budget.exchange(over, std::memory_order_relaxed);
  const bool peak = use.used >= g_memory_peak.load(std::memory_order_relaxed) + kMemoryPeakStep;
  if (peak) g_memory_peak.store(use.used, std::memory_order_relaxed);
  if (!peak && over == was_over) return;
  if (g_memory_lines.fetch_add(1u, std::memory_order_relaxed) >= kMaxMemoryLines) return;
  const std::string text = std::format(
      "{}: {}.",
      over != was_over ? (over ? "video memory went over budget" : "video memory back under budget")
                       : "new video memory peak",
      DescribeMemoryUse(use));
  if (over && !was_over) {
    LogWarning(text);
  } else {
    LogInfo(text);
  }
}

void ReportFailedAllocation(const char* who, const VkMemoryAllocateInfo* info, VkResult result) {
  const std::uint32_t failures = g_allocation_failures.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (failures > kLoggedAllocationFailures) return;
  std::string type = "?";
  if (info != nullptr) {
    VkPhysicalDeviceMemoryProperties memory = {};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
    type = std::to_string(info->memoryTypeIndex);
    if (QueryMemory(&memory, &budget) && info->memoryTypeIndex < memory.memoryTypeCount) {
      const auto& memory_type = memory.memoryTypes[info->memoryTypeIndex];
      type += std::format(
          " (heap {}{})",
          memory_type.heapIndex,
          (memory_type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u ? ", video memory"
                                                                                  : ", system memory");
    }
  }
  LogWarning(std::format(
      "a memory allocation by {} failed: {:.1f} MB, memory type {}, result {}; {}{}.",
      who,
      info != nullptr ? static_cast<double>(info->allocationSize) / (1024.0 * 1024.0) : 0.0,
      type,
      static_cast<std::int32_t>(result),
      DescribeMemoryUse(QueryMemoryUse()),
      failures == kLoggedAllocationFailures ? " (further failures are counted, not logged)" : ""));
}

// Breadcrumbs in the game's (and ReShade's, and the add-ons') command buffers.
VKAPI_ATTR VkResult VKAPI_CALL LowerBeginCommandBuffer(
    VkCommandBuffer command_buffer, const VkCommandBufferBeginInfo* info);
VKAPI_ATTR VkResult VKAPI_CALL LowerEndCommandBuffer(VkCommandBuffer command_buffer);
VKAPI_ATTR void VKAPI_CALL LowerGetDeviceQueue(
    VkDevice device, std::uint32_t family, std::uint32_t index, VkQueue* queue);
VKAPI_ATTR void VKAPI_CALL LowerGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue);

// ReShade's vkAllocateMemory: the game's, ReShade's and the add-ons' allocations.
VKAPI_ATTR VkResult VKAPI_CALL LowerAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
  const auto next = NextFunction<PFN_vkAllocateMemory>(Next::kAllocateMemory);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(device, info, allocator, memory);
  if (result != VK_SUCCESS) ReportFailedAllocation("the game, ReShade or an add-on", info, result);
  return result;
}

// AMD's runtime's vkAllocateMemory.
VKAPI_ATTR VkResult VKAPI_CALL AmdAllocateMemory(
    VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory) {
  if (g_real_allocate_memory_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = g_real_allocate_memory_amd(device, info, allocator, memory);
  if (result != VK_SUCCESS) ReportFailedAllocation("AMD's frame generation", info, result);
  return result;
}

// At device creation: finds the memory query and says whether the budget is available.
void SetUpMemoryDiagnostics(const DeviceSetup& setup) {
  if (setup.get_instance_proc_addr == nullptr || setup.physical_device == VK_NULL_HANDLE) return;
  g_get_memory_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
      setup.get_instance_proc_addr(setup.instance, "vkGetPhysicalDeviceMemoryProperties2"));
  if (g_get_memory_properties2 == nullptr) {
    g_get_memory_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        setup.get_instance_proc_addr(setup.instance, "vkGetPhysicalDeviceMemoryProperties2KHR"));
  }
  const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      setup.get_instance_proc_addr(setup.instance, "vkEnumerateDeviceExtensionProperties"));
  if (enumerate != nullptr) {
    std::uint32_t count = 0u;
    if (enumerate(setup.physical_device, nullptr, &count, nullptr) == VK_SUCCESS && count > 0u) {
      std::vector<VkExtensionProperties> extensions(count);
      if (enumerate(setup.physical_device, nullptr, &count, extensions.data()) == VK_SUCCESS) {
        for (std::uint32_t i = 0u; i < count; ++i) {
          if (std::strcmp(extensions[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
            g_memory_budget = true;
          }
        }
      }
    }
  }
  g_memory_peak.store(0u, std::memory_order_relaxed);
  g_memory_lines.store(0u, std::memory_order_relaxed);
  g_memory_over_budget.store(false, std::memory_order_relaxed);
  g_allocation_failures.store(0u, std::memory_order_relaxed);
  LogInfo(g_get_memory_properties2 != nullptr && g_memory_budget
              ? "video memory diagnostics on; at device creation: " + DescribeMemoryUse(QueryMemoryUse()) + "."
              : std::string("video memory diagnostics are not available (no VK_EXT_memory_budget)."));
}

// ---- GPU crash diagnostics ---------------------------------------------------------------
// With FrameGeneration on, the device is created with NVIDIA's GPU checkpoints and the
// device fault report when the GPU has them (vulkan_layer.cpp). Checkpoints mark each of
// our steps and AMD's generation step in the command buffers; the first "device lost"
// writes, per queue, the last marks the GPU passed, and the driver's fault report.

enum class Mark : std::uint64_t {
  kFlipStart = 1u,       // game queue: before the depth / motion vector flip
  kPrepareStart = 2u,    // game queue: flip done, before AMD's prepare step
  kPrepareDone = 3u,     // game queue: after AMD's prepare step
  kGenerationStart = 4u, // game queue (AMD's command buffer): before the in-between frame
  kGenerationDone = 5u,  // game queue (AMD's command buffer): after it
  // Breadcrumbs (ReShade.ini [RENODX_DETROIT_FG] GpuBreadcrumbs, off unless 1): the start
  // and end of every command buffer, numbered, on whatever queue it runs.
  kCommandBufferBegin = 6u,  // the game's, ReShade's or an add-on's
  kCommandBufferEnd = 7u,
  kAmdBegin = 8u,            // one of AMD's (generation, composition, present)
  kAmdEnd = 9u,
  kHudSnapshotStart = 10u,  // game queue: before copying the scene ahead of the UI
  kHudSnapshotDone = 11u,
  kHudBuildStart = 12u,     // game queue: before building the HUD-less copy for AMD
  kHudBuildDone = 13u,
};

PFN_vkCmdSetCheckpointNV g_set_checkpoint = nullptr;
PFN_vkGetQueueCheckpointDataNV g_get_checkpoints = nullptr;
PFN_vkGetDeviceFaultInfoEXT g_get_fault_info = nullptr;
std::atomic<bool> g_gpu_crash_reported{false};
std::atomic<std::uint64_t> g_last_prepared_frame{0u};
std::atomic<std::uint64_t> g_last_presented_frame{0u};
std::atomic<std::uint64_t> g_last_generated_frame{0u};

// The game's picture size (the upscaler's output, FrameInputs::output_width / output_height) of the newest recorded
// frame: width in the high 32 bits, height in the low (0 = not known yet). Dec 6 2026.
std::atomic<std::uint64_t> g_picture_size{0u};

// Where the game's picture sits in a `screen`-sized back buffer when it does not fill it (Aspect Ratio = Vanilla 16:9
// on a 21:9 screen: 2560x1440 at left 440 of 3440x1440). The picture's size scaled to fit the screen with its shape
// kept, centred, as the game shows it (black bars left and right, or above and below). False when it fills the screen
// (within 2 pixels) or its size is not known or not plausible: frame generation then works on the whole back buffer,
// as before Dec 6 2026 (the author, Vanilla 16:9 on 3440x1440 with DLSS-G: "it was offset to the left, i could see connors
// outline to the left of him in motion").
bool PictureAreaFor(VkExtent2D screen, fg_streamline::PictureArea* out) {
  const std::uint64_t packed = g_picture_size.load(std::memory_order_acquire);
  const auto width = static_cast<std::uint32_t>(packed >> 32u);
  const auto height = static_cast<std::uint32_t>(packed & 0xFFFFFFFFu);
  if (out == nullptr || width == 0u || height == 0u || screen.width == 0u || screen.height == 0u
      || screen.width > 0xFFFFu || screen.height > 0xFFFFu) {
    return false;
  }
  const double scale = std::min(static_cast<double>(screen.width) / static_cast<double>(width),
                                static_cast<double>(screen.height) / static_cast<double>(height));
  const auto fit_width =
      std::min(static_cast<std::uint32_t>(std::lround(static_cast<double>(width) * scale)), screen.width);
  const auto fit_height =
      std::min(static_cast<std::uint32_t>(std::lround(static_cast<double>(height) * scale)), screen.height);
  if (fit_width + 2u >= screen.width && fit_height + 2u >= screen.height) return false;  // fills the screen
  if (fit_width < screen.width / 4u || fit_height < screen.height / 4u) return false;    // not plausible
  out->width = fit_width;
  out->height = fit_height;
  out->left = (screen.width - fit_width) / 2u;
  out->top = (screen.height - fit_height) / 2u;
  return true;
}

void Checkpoint(VkCommandBuffer command_buffer, Mark mark, std::uint64_t frame) {
  if (g_set_checkpoint == nullptr || command_buffer == VK_NULL_HANDLE) return;
  const std::uint64_t value = (static_cast<std::uint64_t>(mark) << 56u) | (frame & 0x00FFFFFFFFFFFFFFull);
  g_set_checkpoint(command_buffer, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(value)));
}

// Breadcrumbs: mark << 56 | newest prepared frame (24 bits) << 32 | command buffer number.
std::atomic<bool> g_breadcrumbs{false};
std::atomic<std::uint32_t> g_command_buffer_serial{0u};
std::mutex g_serial_mutex;
std::unordered_map<VkCommandBuffer, std::uint32_t> g_command_buffer_serials;

void CommandBufferMark(VkCommandBuffer command_buffer, Mark mark, std::uint32_t serial) {
  if (g_set_checkpoint == nullptr || command_buffer == VK_NULL_HANDLE) return;
  const std::uint64_t frame = g_last_prepared_frame.load(std::memory_order_relaxed) & 0xFFFFFFull;
  const std::uint64_t value = (static_cast<std::uint64_t>(mark) << 56u) | (frame << 32u) | serial;
  g_set_checkpoint(command_buffer, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(value)));
}

std::uint32_t BeginSerial(VkCommandBuffer command_buffer) {
  const std::uint32_t serial = g_command_buffer_serial.fetch_add(1u, std::memory_order_relaxed) + 1u;
  const std::lock_guard lock(g_serial_mutex);
  g_command_buffer_serials[command_buffer] = serial;
  return serial;
}

std::uint32_t FindSerial(VkCommandBuffer command_buffer) {
  const std::lock_guard lock(g_serial_mutex);
  const auto found = g_command_buffer_serials.find(command_buffer);
  return found != g_command_buffer_serials.end() ? found->second : 0u;
}

std::string DescribeMark(const void* marker) {
  const auto value = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(marker));
  const std::uint64_t mark = value >> 56u;
  if (mark >= static_cast<std::uint64_t>(Mark::kCommandBufferBegin)
      && mark <= static_cast<std::uint64_t>(Mark::kAmdEnd)) {
    const bool amd = mark >= static_cast<std::uint64_t>(Mark::kAmdBegin);
    const bool begin = mark == static_cast<std::uint64_t>(Mark::kCommandBufferBegin)
                       || mark == static_cast<std::uint64_t>(Mark::kAmdBegin);
    return std::format(
        "{} command buffer #{} {} (recorded after frame {} was prepared)",
        amd ? "AMD's" : "game",
        value & 0xFFFFFFFFull,
        begin ? "begin" : "end",
        (value >> 32u) & 0xFFFFFFull);
  }
  static constexpr std::array<const char*, 14u> kNames = {
      "?", "flip start", "prepare start", "prepare done", "generation start", "generation done",
      "?", "?", "?", "?", "HUD-less scene copy start", "HUD-less scene copy done",
      "HUD-less copy start", "HUD-less copy done"};
  return std::format(
      "{} (frame {})", mark < kNames.size() ? kNames[mark] : "?", value & 0x00FFFFFFFFFFFFFFull);
}

// Every queue the game asked for (from below ReShade), for the crash report.
struct KnownQueue {
  VkQueue queue = VK_NULL_HANDLE;
  std::uint32_t family = 0u;
  std::uint32_t index = 0u;
};
std::mutex g_queue_mutex;
std::vector<KnownQueue> g_known_queues;

void RememberQueue(VkQueue queue, std::uint32_t family, std::uint32_t index) {
  if (queue == VK_NULL_HANDLE) return;
  const std::lock_guard lock(g_queue_mutex);
  for (const auto& known : g_known_queues) {
    if (known.queue == queue) return;
  }
  if (g_known_queues.size() < 64u) g_known_queues.push_back({queue, family, index});
}

// AMD's recent submits, acquires and presents (any thread), written out at a GPU crash.
enum class AmdCall : std::uint8_t { kSubmit = 1u, kAcquire = 2u, kPresent = 3u };
struct AmdEvent {
  LARGE_INTEGER time = {};
  DWORD thread = 0u;
  AmdCall call = AmdCall::kSubmit;
  VkQueue queue = VK_NULL_HANDLE;
  std::int32_t result = 0;
  std::uint32_t image = UINT32_MAX;
  std::uint32_t command_buffers = 0u;
  std::uint32_t first_serial = 0u;
  std::uint32_t waits = 0u;
  std::uint32_t signals = 0u;
};
constexpr std::size_t kAmdHistory = 32u;
std::mutex g_history_mutex;
std::array<AmdEvent, kAmdHistory> g_history = {};
std::size_t g_history_count = 0u;

void RememberAmdCall(const AmdEvent& event) {
  AmdEvent stamped = event;
  (void)QueryPerformanceCounter(&stamped.time);
  stamped.thread = GetCurrentThreadId();
  const std::lock_guard lock(g_history_mutex);
  g_history[g_history_count % kAmdHistory] = stamped;
  ++g_history_count;
}

std::string QueueName(VkQueue queue) {
  if (queue == VK_NULL_HANDLE) return "no queue";
  if (queue == g_setup.game_queue) return "game queue";
  if (queue == g_setup.present_queue) return "present queue";
  if (queue == g_setup.acquire_queue) return "image acquire queue";
  const std::lock_guard lock(g_queue_mutex);
  for (const auto& known : g_known_queues) {
    if (known.queue == queue) return std::format("game's queue f{}i{}", known.family, known.index);
  }
  return std::format("queue 0x{:X}", reinterpret_cast<std::uintptr_t>(queue));
}

std::string DescribeAmdHistory() {
  LARGE_INTEGER now = {};
  LARGE_INTEGER frequency = {};
  (void)QueryPerformanceCounter(&now);
  (void)QueryPerformanceFrequency(&frequency);
  std::array<AmdEvent, kAmdHistory> events = {};
  std::size_t count = 0u;
  {
    const std::lock_guard lock(g_history_mutex);
    count = std::min(g_history_count, kAmdHistory);
    for (std::size_t i = 0u; i < count; ++i) {
      events[i] = g_history[(g_history_count - count + i) % kAmdHistory];
    }
  }
  std::string text;
  for (std::size_t i = 0u; i < count; ++i) {
    const auto& event = events[i];
    const double ago_ms = frequency.QuadPart != 0
                              ? static_cast<double>(now.QuadPart - event.time.QuadPart) * 1000.0
                                    / static_cast<double>(frequency.QuadPart)
                              : 0.0;
    text += std::format("\n    -{:.1f} ms thread {}: ", ago_ms, event.thread);
    switch (event.call) {
      case AmdCall::kSubmit:
        text += std::format(
            "submit on the {}: {} command buffer(s){}, waits {}, signals {}, result {}",
            QueueName(event.queue),
            event.command_buffers,
            event.first_serial != 0u ? std::format(" (#{})", event.first_serial) : std::string(),
            event.waits,
            event.signals,
            event.result);
        break;
      case AmdCall::kAcquire:
        text += std::format("acquire of a screen image: image {}, result {}", event.image, event.result);
        break;
      case AmdCall::kPresent:
        text += std::format(
            "present on the {}: image {}, result {}", QueueName(event.queue), event.image, event.result);
        break;
    }
  }
  return text.empty() ? std::string(" none") : text;
}

std::string DescribeStage(VkPipelineStageFlagBits stage) {
  switch (stage) {
    case VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: return "started";
    case VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: return "finished";
    default: return std::format("stage 0x{:X}", static_cast<std::uint32_t>(stage));
  }
}

// The first "device lost" (any thread): writes what the GPU and the driver can tell.
void ReportGpuCrash(std::string_view where) {
  if (g_gpu_crash_reported.exchange(true, std::memory_order_acq_rel)) return;
  LogError(std::format(
      "GPU crash (device lost), first seen at {}. Last frame prepared {}, presented {}, generated {}.",
      where,
      g_last_prepared_frame.load(std::memory_order_relaxed),
      g_last_presented_frame.load(std::memory_order_relaxed),
      g_last_generated_frame.load(std::memory_order_relaxed)));
  LogError(std::format(
      "at the GPU crash: {}; {} failed memory allocation(s) this session.",
      DescribeMemoryUse(QueryMemoryUse()),
      g_allocation_failures.load(std::memory_order_relaxed)));
  if (g_get_checkpoints != nullptr) {
    std::vector<VkQueue> queues = {g_setup.game_queue, g_setup.present_queue, g_setup.acquire_queue};
    {
      const std::lock_guard lock(g_queue_mutex);
      for (const auto& known : g_known_queues) {
        if (std::find(queues.begin(), queues.end(), known.queue) == queues.end()) queues.push_back(known.queue);
      }
    }
    std::uint32_t quiet = 0u;
    for (std::size_t q = 0u; q < queues.size(); ++q) {
      const VkQueue queue = queues[q];
      if (queue == VK_NULL_HANDLE) continue;
      std::uint32_t count = 0u;
      g_get_checkpoints(queue, &count, nullptr);
      std::vector<VkCheckpointDataNV> data(count);
      for (auto& entry : data) entry = {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV, nullptr};
      if (count > 0u) g_get_checkpoints(queue, &count, data.data());
      std::string text;
      for (std::uint32_t i = 0u; i < count; ++i) {
        if (!text.empty()) text += "; ";
        text += DescribeStage(data[i].stage) + ": " + DescribeMark(data[i].pCheckpointMarker);
      }
      if (text.empty() && q >= 3u) {
        ++quiet;  // a game queue that never ran a marked command buffer
        continue;
      }
      LogError(std::format("GPU checkpoints on the {}: {}.", QueueName(queue), text.empty() ? "none" : text));
    }
    if (quiet > 0u) LogError(std::format("{} other game queue(s) have no checkpoints.", quiet));
  } else {
    LogError("GPU checkpoints are not available on this GPU or driver.");
  }
  if (g_get_fault_info != nullptr) {
    VkDeviceFaultCountsEXT counts = {};
    counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
    VkResult result = g_get_fault_info(g_setup.device, &counts, nullptr);
    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
    counts.vendorBinarySize = 0u;
    VkDeviceFaultInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
    info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
    info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
    info.pVendorBinaryData = nullptr;
    if (result == VK_SUCCESS || result == VK_INCOMPLETE) result = g_get_fault_info(g_setup.device, &counts, &info);
    std::string text = std::format("result {}, \"{}\"", static_cast<std::int32_t>(result), info.description);
    for (std::uint32_t i = 0u; i < counts.addressInfoCount && i < addresses.size(); ++i) {
      text += std::format(
          "; address type {} at 0x{:X} (precision 0x{:X})",
          static_cast<std::int32_t>(addresses[i].addressType),
          addresses[i].reportedAddress,
          addresses[i].addressPrecision);
    }
    for (std::uint32_t i = 0u; i < counts.vendorInfoCount && i < vendors.size(); ++i) {
      text += std::format(
          "; vendor \"{}\" code 0x{:X} data 0x{:X}", vendors[i].description, vendors[i].vendorFaultCode,
          vendors[i].vendorFaultData);
    }
    LogError("driver fault report: " + text + ".");
  } else {
    LogError("the driver's fault report is not available on this GPU or driver.");
  }
  LogError("AMD's last calls, oldest first:" + DescribeAmdHistory());
}

PFN_vkCreateSemaphore g_real_create_semaphore = nullptr;
PFN_vkGetSemaphoreCounterValue g_real_get_counter = nullptr;
PFN_vkWaitSemaphores g_real_wait_semaphores = nullptr;
PFN_vkQueueSubmit g_real_queue_submit = nullptr;
CallCount g_count_create_semaphore;
CallCount g_count_get_counter;
CallCount g_count_wait_semaphores;
CallCount g_count_queue_submit;

std::mutex g_semaphore_mutex;
std::vector<std::uint64_t> g_amd_semaphores;  // created through AMD's DLL (the first 256)

std::uint64_t HandleValue(VkSemaphore semaphore) { return reinterpret_cast<std::uint64_t>(semaphore); }

bool CreatedByAmd(VkSemaphore semaphore) {
  const std::lock_guard lock(g_semaphore_mutex);
  return std::find(g_amd_semaphores.begin(), g_amd_semaphores.end(), HandleValue(semaphore))
         != g_amd_semaphores.end();
}

// "module+offset" for a function pointer.
std::string DescribeFunction(PFN_vkVoidFunction function) {
  if (function == nullptr) return "null";
  const auto address = reinterpret_cast<std::uintptr_t>(function);
  HMODULE module = nullptr;
  if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(function),
          &module)
          == FALSE
      || module == nullptr) {
    return std::format("0x{:X}", address);
  }
  return std::format("{}+0x{:X}", ModuleName(module), address - reinterpret_cast<std::uintptr_t>(module));
}

std::string DescribeQueue(VkQueue queue) {
  if (queue == VK_NULL_HANDLE) return "no queue";
  if (queue == g_setup.game_queue) return "game queue";
  if (queue == g_setup.present_queue) return "present queue";
  if (queue == g_setup.acquire_queue) return "image acquire queue";
  {
    const std::lock_guard lock(g_queue_mutex);
    for (const auto& known : g_known_queues) {
      if (known.queue == queue) return std::format("queue f{}i{}", known.family, known.index);
    }
  }
  return std::format("queue 0x{:X}", reinterpret_cast<std::uintptr_t>(queue));
}

VKAPI_ATTR VkResult VKAPI_CALL DiagCreateSemaphore(
    VkDevice device,
    const VkSemaphoreCreateInfo* info,
    const VkAllocationCallbacks* allocator,
    VkSemaphore* semaphore) {
  const VkResult result = g_real_create_semaphore(device, info, allocator, semaphore);
  const VkSemaphore created = (result == VK_SUCCESS && semaphore != nullptr) ? *semaphore : VK_NULL_HANDLE;
  if (created != VK_NULL_HANDLE) {
    const std::lock_guard lock(g_semaphore_mutex);
    if (g_amd_semaphores.size() < 256u) g_amd_semaphores.push_back(HandleValue(created));
  }
  const bool failed = created == VK_NULL_HANDLE;
  if (g_count_create_semaphore.First() || (failed && g_count_create_semaphore.Failure())) {
    std::string type = "binary";
    for (auto* next = info != nullptr ? static_cast<const VkBaseInStructure*>(info->pNext) : nullptr;
         next != nullptr;
         next = next->pNext) {
      if (next->sType != VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) continue;
      const auto* type_info = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(next);
      if (type_info->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
        type = std::format("timeline, starting at {}", type_info->initialValue);
      }
    }
    Log(failed ? reshade::log::level::warning : reshade::log::level::info,
        std::format(
            "AMD call: vkCreateSemaphore ({}) returned {}, semaphore 0x{:X}.",
            type,
            static_cast<std::int32_t>(result),
            HandleValue(created)));
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL DiagGetSemaphoreCounterValue(
    VkDevice device, VkSemaphore semaphore, std::uint64_t* value) {
  if (semaphore == VK_NULL_HANDLE) {
    if (g_count_get_counter.Failure()) {
      LogError(
          "AMD call: vkGetSemaphoreCounterValue on a null semaphore; answered 'device lost' "
          "instead of passing it to the driver.");
    }
    return VK_ERROR_DEVICE_LOST;
  }
  const bool logged = g_count_get_counter.First();
  if (logged) {
    LogInfo(std::format(
        "AMD call: vkGetSemaphoreCounterValue(semaphore 0x{:X}, {}) ...",
        HandleValue(semaphore),
        CreatedByAmd(semaphore) ? "created by AMD" : "NOT created by AMD"));
  }
  const VkResult result = g_real_get_counter(device, semaphore, value);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's semaphore check");
  if (logged || (result != VK_SUCCESS && g_count_get_counter.Failure())) {
    Log(result == VK_SUCCESS ? reshade::log::level::info : reshade::log::level::warning,
        std::format(
            "AMD call: ... returned {}, value {}.",
            static_cast<std::int32_t>(result),
            value != nullptr ? *value : 0u));
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL DiagWaitSemaphores(
    VkDevice device, const VkSemaphoreWaitInfo* info, std::uint64_t timeout) {
  const bool logged = g_count_wait_semaphores.First();
  if (logged && info != nullptr) {
    LogInfo(std::format(
        "AMD call: vkWaitSemaphores({} semaphore(s), first 0x{:X} to {}, {}) ...",
        info->semaphoreCount,
        info->semaphoreCount > 0u && info->pSemaphores != nullptr ? HandleValue(info->pSemaphores[0]) : 0u,
        info->semaphoreCount > 0u && info->pValues != nullptr ? info->pValues[0] : 0u,
        info->semaphoreCount > 0u && info->pSemaphores != nullptr && CreatedByAmd(info->pSemaphores[0])
            ? "created by AMD"
            : "NOT created by AMD"));
  }
  const VkResult result = g_real_wait_semaphores(device, info, timeout);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's semaphore wait");
  if (logged || (result != VK_SUCCESS && result != VK_TIMEOUT && g_count_wait_semaphores.Failure())) {
    Log(result == VK_SUCCESS || result == VK_TIMEOUT ? reshade::log::level::info : reshade::log::level::warning,
        std::format("AMD call: ... returned {}.", static_cast<std::int32_t>(result)));
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL DiagQueueSubmit(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
  const auto describe = [&]() {
    std::string text;
    for (std::uint32_t i = 0u; i < count && i < 2u && submits != nullptr; ++i) {
      const auto& submit = submits[i];
      bool values = false;
      for (auto* next = static_cast<const VkBaseInStructure*>(submit.pNext); next != nullptr; next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) values = true;
      }
      text += std::format(
          "; waits {} ({}), command buffers {}, signals {} ({}){}",
          submit.waitSemaphoreCount,
          DescribeHandles(submit.pWaitSemaphores, submit.waitSemaphoreCount),
          submit.commandBufferCount,
          submit.signalSemaphoreCount,
          DescribeHandles(submit.pSignalSemaphores, submit.signalSemaphoreCount),
          values ? " with timeline values" : "");
    }
    return std::format(
        "vkQueueSubmit on the {} ({} submit(s){}, fence 0x{:X})",
        DescribeQueue(queue),
        count,
        text,
        reinterpret_cast<std::uintptr_t>(fence));
  };
  // Logged before the call too, so a crash inside the driver still leaves the call behind.
  const bool logged = g_count_queue_submit.First();
  if (logged) LogInfo("AMD call: " + describe() + " ...");
  VkResult result = VK_SUCCESS;
  {
    const QueueGuard guard(queue);
    result = g_real_queue_submit(queue, count, submits, fence);
  }
  {
    AmdEvent event;
    event.call = AmdCall::kSubmit;
    event.queue = queue;
    event.result = static_cast<std::int32_t>(result);
    for (std::uint32_t i = 0u; i < count && submits != nullptr; ++i) {
      event.command_buffers += submits[i].commandBufferCount;
      event.waits += submits[i].waitSemaphoreCount;
      event.signals += submits[i].signalSemaphoreCount;
      if (event.first_serial == 0u && submits[i].commandBufferCount > 0u && submits[i].pCommandBuffers != nullptr) {
        event.first_serial = FindSerial(submits[i].pCommandBuffers[0]);
      }
    }
    RememberAmdCall(event);
  }
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's submit on the " + DescribeQueue(queue));
  const bool failed = result != VK_SUCCESS;
  if (logged || (failed && g_count_queue_submit.Failure())) {
    Log(failed ? reshade::log::level::warning : reshade::log::level::info,
        std::format("AMD call: ... {} returned {}.", logged ? std::string() : describe(), static_cast<std::int32_t>(result)));
  }
  return result;
}

// Breadcrumbs in AMD's command buffers, and AMD's acquires and presents on the real
// swapchain in the history.
PFN_vkBeginCommandBuffer g_real_begin_amd = nullptr;
PFN_vkEndCommandBuffer g_real_end_amd = nullptr;
PFN_vkAcquireNextImageKHR g_real_acquire_amd = nullptr;
PFN_vkQueuePresentKHR g_real_present_amd = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL AmdBeginCommandBuffer(VkCommandBuffer command_buffer, const VkCommandBufferBeginInfo* info) {
  if (g_real_begin_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = g_real_begin_amd(command_buffer, info);
  if (result == VK_SUCCESS && g_breadcrumbs.load(std::memory_order_acquire)) {
    CommandBufferMark(command_buffer, Mark::kAmdBegin, BeginSerial(command_buffer));
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL AmdEndCommandBuffer(VkCommandBuffer command_buffer) {
  if (g_real_end_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (g_breadcrumbs.load(std::memory_order_acquire)) {
    CommandBufferMark(command_buffer, Mark::kAmdEnd, FindSerial(command_buffer));
  }
  return g_real_end_amd(command_buffer);
}

VKAPI_ATTR VkResult VKAPI_CALL AmdAcquireNextImageKHR(
    VkDevice device, VkSwapchainKHR swapchain, std::uint64_t timeout, VkSemaphore semaphore, VkFence fence,
    std::uint32_t* image_index) {
  if (g_real_acquire_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = g_real_acquire_amd(device, swapchain, timeout, semaphore, fence, image_index);
  AmdEvent event;
  event.call = AmdCall::kAcquire;
  event.result = static_cast<std::int32_t>(result);
  event.image = image_index != nullptr && (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR) ? *image_index : UINT32_MAX;
  RememberAmdCall(event);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's acquire of a screen image");
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL AmdQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* present_info) {
  if (g_real_present_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  VkResult result = VK_SUCCESS;
  {
    const QueueGuard guard(queue);
    result = g_real_present_amd(queue, present_info);
  }
  AmdEvent event;
  event.call = AmdCall::kPresent;
  event.queue = queue;
  event.result = static_cast<std::int32_t>(result);
  if (present_info != nullptr && present_info->swapchainCount > 0u && present_info->pImageIndices != nullptr) {
    event.image = present_info->pImageIndices[0];
  }
  RememberAmdCall(event);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's present on the " + DescribeQueue(queue));
  return result;
}

// AMD's command buffers are allocated below the loader's entry points, so the loader's
// data is written into each one here (as a layer must); layers below ReShade and the
// loader's own functions read it.
PFN_vkSetDeviceLoaderData g_set_loader_data = nullptr;
PFN_vkAllocateCommandBuffers g_real_allocate_command_buffers = nullptr;
std::atomic<bool> g_logged_loader_data{false};

VKAPI_ATTR VkResult VKAPI_CALL AmdAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* command_buffers) {
  const VkResult result = g_real_allocate_command_buffers(device, info, command_buffers);
  if (result == VK_SUCCESS && g_set_loader_data != nullptr && info != nullptr && command_buffers != nullptr) {
    for (std::uint32_t i = 0u; i < info->commandBufferCount; ++i) {
      if (command_buffers[i] != VK_NULL_HANDLE) (void)g_set_loader_data(device, command_buffers[i]);
    }
    LogOnce(g_logged_loader_data,
            reshade::log::level::info,
            "the Vulkan loader's data is written into AMD's command buffers.");
  }
  return result;
}

// AMD's swapchain calls vkDeviceWaitIdle whenever frame generation is switched on or off
// and before a swapchain goes, right after waiting for its own queues. vkDeviceWaitIdle
// needs every queue of the device left alone by all other threads, but Detroit keeps
// submitting to its compute and transfer queues from other threads at the same time,
// which Vulkan forbids and which can leave the driver's state corrupted (crashes and GPU
// faults seconds later). AMD only uses the game, present and image acquire queues, so
// those are what is waited for.
PFN_vkQueueWaitIdle g_real_queue_wait_idle = nullptr;
std::atomic<bool> g_logged_device_wait{false};

VKAPI_ATTR VkResult VKAPI_CALL AmdDeviceWaitIdle(VkDevice) {
  if (g_real_queue_wait_idle == nullptr) return VK_SUCCESS;
  VkResult combined = VK_SUCCESS;
  for (const VkQueue queue : {g_setup.game_queue, g_setup.present_queue, g_setup.acquire_queue}) {
    if (queue == VK_NULL_HANDLE) continue;
    VkResult result = VK_SUCCESS;
    {
      const QueueGuard guard(queue);
      result = g_real_queue_wait_idle(queue);
    }
    if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's device wait (" + DescribeQueue(queue) + ")");
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  LogOnce(g_logged_device_wait,
          reshade::log::level::info,
          "AMD's whole-device waits only wait for the game, present and image acquire queues (the "
          "game's other queues are in use by other threads).");
  return combined;
}

// AMD's own vkQueueWaitIdle (before switching frame generation on or off, and before a
// swapchain goes).
VKAPI_ATTR VkResult VKAPI_CALL AmdQueueWaitIdle(VkQueue queue) {
  if (g_real_queue_wait_idle == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  VkResult result = VK_SUCCESS;
  {
    const QueueGuard guard(queue);
    result = g_real_queue_wait_idle(queue);
  }
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("AMD's queue wait (" + DescribeQueue(queue) + ")");
  return result;
}

PFN_vkVoidFunction DeviceWaitIdleReplacement() {
  if (g_real_queue_wait_idle == nullptr) {
    g_real_queue_wait_idle =
        reinterpret_cast<PFN_vkQueueWaitIdle>(NextDeviceFunction(g_setup.device, "vkQueueWaitIdle"));
  }
  return reinterpret_cast<PFN_vkVoidFunction>(&AmdDeviceWaitIdle);
}

// ---- SDR (mutable-format) swapchains ----
// Detroit's SDR swapchain is B8G8R8A8_UNORM created with
// VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR and a list of view formats, so the game and
// ReShade may view its images in another format (sRGB). AMD makes its stand-in images (and
// the images it generates into) without that flag. While AMD's swapchain is created for such
// a swapchain (LowerCreateSwapchainKHR, same thread), AMD's images of the swapchain's size
// and format get the flag and the game's view formats here. AMD itself keeps using them in
// their own format.
struct MutableImageRequest {
  bool active = false;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent = {};
  std::vector<VkFormat> view_formats;  // from the game's swapchain; empty = any compatible format
  std::uint32_t patched = 0u;          // images created with the flag
  std::uint32_t without_list = 0u;     // of those, created without the format list (retry)
};
thread_local MutableImageRequest g_mutable_images;
PFN_vkCreateImage g_real_create_image_amd = nullptr;

bool HasStructure(const void* chain, VkStructureType type) {
  for (const auto* item = static_cast<const VkBaseInStructure*>(chain); item != nullptr; item = item->pNext) {
    if (item->sType == type) return true;
  }
  return false;
}

VKAPI_ATTR VkResult VKAPI_CALL AmdCreateImage(
    VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* image) {
  if (g_real_create_image_amd == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  auto& request = g_mutable_images;
  if (!request.active || info == nullptr || info->imageType != VK_IMAGE_TYPE_2D
      || info->format != request.format || info->extent.width != request.extent.width
      || info->extent.height != request.extent.height
      || (info->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0u) {
    return g_real_create_image_amd(device, info, allocator, image);
  }
  VkImageCreateInfo patched = *info;
  patched.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  VkImageFormatListCreateInfo list = {};
  if (!request.view_formats.empty() && !HasStructure(info->pNext, VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO)) {
    list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    list.pNext = info->pNext;
    list.viewFormatCount = static_cast<std::uint32_t>(request.view_formats.size());
    list.pViewFormats = request.view_formats.data();
    patched.pNext = &list;
  }
  VkResult result = g_real_create_image_amd(device, &patched, allocator, image);
  if (result != VK_SUCCESS && patched.pNext == &list) {
    // A driver may refuse a listed view format together with AMD's storage use: the flag
    // alone still allows every compatible format.
    patched.pNext = info->pNext;
    result = g_real_create_image_amd(device, &patched, allocator, image);
    if (result == VK_SUCCESS) ++request.without_list;
  }
  if (result == VK_SUCCESS) ++request.patched;
  return result;
}

// Puts the logging wrappers above between AMD's DLL and those calls.
PFN_vkVoidFunction WithDiagnostics(std::string_view name, PFN_vkVoidFunction real) {
  if (name == "vkCreateImage") {
    g_real_create_image_amd = reinterpret_cast<PFN_vkCreateImage>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdCreateImage);
  }
  if (name == "vkAllocateCommandBuffers") {
    g_real_allocate_command_buffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateCommandBuffers);
  }
  if (name == "vkDeviceWaitIdle") return DeviceWaitIdleReplacement();
  if (name == "vkQueueWaitIdle") {
    if (g_real_queue_wait_idle == nullptr) g_real_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdQueueWaitIdle);
  }
  if (name == "vkAllocateMemory") {
    g_real_allocate_memory_amd = reinterpret_cast<PFN_vkAllocateMemory>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateMemory);
  }
  if (name == "vkBeginCommandBuffer") {
    g_real_begin_amd = reinterpret_cast<PFN_vkBeginCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdBeginCommandBuffer);
  }
  if (name == "vkEndCommandBuffer") {
    g_real_end_amd = reinterpret_cast<PFN_vkEndCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdEndCommandBuffer);
  }
  if (name == "vkAcquireNextImageKHR") {
    g_real_acquire_amd = reinterpret_cast<PFN_vkAcquireNextImageKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAcquireNextImageKHR);
  }
  if (name == "vkQueuePresentKHR") {
    g_real_present_amd = reinterpret_cast<PFN_vkQueuePresentKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdQueuePresentKHR);
  }
  if (name == "vkCreateSemaphore") {
    g_real_create_semaphore = reinterpret_cast<PFN_vkCreateSemaphore>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagCreateSemaphore);
  }
  if (name == "vkGetSemaphoreCounterValue") {
    g_real_get_counter = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagGetSemaphoreCounterValue);
  }
  if (name == "vkWaitSemaphores") {
    g_real_wait_semaphores = reinterpret_cast<PFN_vkWaitSemaphores>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagWaitSemaphores);
  }
  if (name == "vkQueueSubmit") {
    g_real_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagQueueSubmit);
  }
  return real;
}

// Debug-utils labels on command buffers and queues are handled by a Vulkan loader
// function that reads the loader's own data from the command buffer or queue handle.
// The loader writes that data only when a command buffer is allocated through its
// entry point at the top of the layer chain. AMD's command buffers are allocated below
// it, so the handle still holds the loader's 0x01CDC0DE marker, and the first label on
// a generated frame crashed inside vulkan-1.dll. AMD's code skips labels when the
// functions are missing, so they are not handed out.
constexpr std::array<std::string_view, 6u> kHiddenFunctions = {
    "vkCmdBeginDebugUtilsLabelEXT",   "vkCmdEndDebugUtilsLabelEXT",
    "vkCmdInsertDebugUtilsLabelEXT",  "vkQueueBeginDebugUtilsLabelEXT",
    "vkQueueEndDebugUtilsLabelEXT",   "vkQueueInsertDebugUtilsLabelEXT",
};
std::atomic<bool> g_logged_hidden{false};

// AMD's swapchain passes HDR metadata on to the real swapchain (the display). Detroit
// never sends any, but AMD's frame generation needs a brightness range to read the PQ
// back buffer (it divides by the maximum luminance), so the add-on gives it one; while
// that call runs, the metadata stays with AMD and is not passed to the display.
PFN_vkSetHdrMetadataEXT g_real_set_hdr_metadata = nullptr;
thread_local bool g_hdr_metadata_for_amd_only = false;

VKAPI_ATTR void VKAPI_CALL AmdSetHdrMetadataEXT(
    VkDevice device, std::uint32_t count, const VkSwapchainKHR* swapchains, const VkHdrMetadataEXT* metadata) {
  if (g_hdr_metadata_for_amd_only) return;
  if (g_real_set_hdr_metadata != nullptr) g_real_set_hdr_metadata(device, count, swapchains, metadata);
}

// What AMD's DLL gets for vkGetDeviceProcAddr: the layer below ReShade.
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL RuntimeGetDeviceProcAddr(VkDevice device, const char* name) {
  if (name == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&RuntimeGetDeviceProcAddr);
  }
  if (std::strcmp(name, "vkSetHdrMetadataEXT") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_set_hdr_metadata = reinterpret_cast<PFN_vkSetHdrMetadataEXT>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdSetHdrMetadataEXT);
  }
  if (std::strcmp(name, "vkAllocateCommandBuffers") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_allocate_command_buffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateCommandBuffers);
  }
  if (std::strcmp(name, "vkCreateImage") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_create_image_amd = reinterpret_cast<PFN_vkCreateImage>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdCreateImage);
  }
  if (std::strcmp(name, "vkDeviceWaitIdle") == 0) return DeviceWaitIdleReplacement();
  if (std::strcmp(name, "vkQueueWaitIdle") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    if (g_real_queue_wait_idle == nullptr) g_real_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdQueueWaitIdle);
  }
  if (std::strcmp(name, "vkQueueSubmit") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    if (g_real_queue_submit == nullptr) g_real_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&DiagQueueSubmit);
  }
  if (std::strcmp(name, "vkAllocateMemory") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_allocate_memory_amd = reinterpret_cast<PFN_vkAllocateMemory>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdAllocateMemory);
  }
  if (std::strcmp(name, "vkBeginCommandBuffer") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_begin_amd = reinterpret_cast<PFN_vkBeginCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdBeginCommandBuffer);
  }
  if (std::strcmp(name, "vkEndCommandBuffer") == 0) {
    const auto real = NextDeviceFunction(device, name);
    if (real == nullptr) return nullptr;
    g_real_end_amd = reinterpret_cast<PFN_vkEndCommandBuffer>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&AmdEndCommandBuffer);
  }
  for (const auto hidden : kHiddenFunctions) {
    if (hidden != name) continue;
    LogOnce(g_logged_hidden,
            reshade::log::level::info,
            "debug labels are not passed to the AMD runtime (they need the Vulkan loader's data on "
            "AMD's own command buffers).");
    return nullptr;
  }
  return NextDeviceFunction(device, name);
}

// ---- The game's swapchains through Streamline (NVIDIA DLSS frame generation) ----------
// With NVIDIA DLSS, the game's HDR10 swapchain is made, used and destroyed through
// Streamline's interposer (fg_streamline::GetSwapchainFunctions); ReShade sees the handle
// and images Streamline returns. Whether that handle is the driver's own swapchain is
// checked (Streamline makes its real swapchain through SlGetDeviceProcAddr below): if it
// is not, the other uses of the handle are answered here, as for AMD's swapchains.
struct StreamlineSwapchain {
  VkSwapchainKHR handle = VK_NULL_HANDLE;  // what the game and ReShade got
  bool driver_handle = false;              // the driver's own swapchain handle
  VkFormat format = VK_FORMAT_UNDEFINED;   // for the HUD-less copy (step 4c)
  VkExtent2D extent = {};
};
std::mutex g_sl_swapchain_mutex;
std::vector<StreamlineSwapchain> g_sl_swapchains;
std::vector<VkSwapchainKHR> g_sl_driver_swapchains;  // the driver's, made for Streamline
std::atomic<std::uint32_t> g_sl_swapchain_count{0u};
std::atomic<std::uint32_t> g_sl_proxy_count{0u};  // ...of which not driver handles

bool FindStreamlineSwapchain(VkSwapchainKHR handle, StreamlineSwapchain* out) {
  if (handle == VK_NULL_HANDLE || g_sl_swapchain_count.load(std::memory_order_acquire) == 0u) return false;
  const std::lock_guard lock(g_sl_swapchain_mutex);
  for (const auto& entry : g_sl_swapchains) {
    if (entry.handle != handle) continue;
    if (out != nullptr) *out = entry;
    return true;
  }
  return false;
}

// A Streamline swapchain handle the driver does not know (answered here, like AMD's).
bool IsStreamlineProxyHandle(std::uint64_t handle) {
  if (handle == 0u || g_sl_proxy_count.load(std::memory_order_acquire) == 0u) return false;
  const std::lock_guard lock(g_sl_swapchain_mutex);
  for (const auto& entry : g_sl_swapchains) {
    if (!entry.driver_handle && reinterpret_cast<std::uint64_t>(entry.handle) == handle) return true;
  }
  return false;
}

void UpdateStreamlineCountsLocked() {
  std::uint32_t proxies = 0u;
  for (const auto& entry : g_sl_swapchains) {
    if (!entry.driver_handle) ++proxies;
  }
  g_sl_swapchain_count.store(static_cast<std::uint32_t>(g_sl_swapchains.size()), std::memory_order_release);
  g_sl_proxy_count.store(proxies, std::memory_order_release);
}

std::atomic<std::uint32_t> g_sl_swapchain_logs{0u};

void OnStreamlineSwapchainCreated(const fg_streamline::SwapchainInfo& info);  // "per-frame inputs" below

// DLSS Frame Generation on Vulkan cannot work with VSync: it shows two frames per present
// from its own thread, and a FIFO swapchain would hold each of them for a refresh. So the
// swapchain made through Streamline asks for IMMEDIATE instead of FIFO when the window
// supports it (with G-Sync / VRR the display still follows the frames, without tearing
// below its refresh rate). The game's choice otherwise.
VkPresentModeKHR StreamlinePresentMode(const VkSwapchainCreateInfoKHR& info) {
  if (info.presentMode != VK_PRESENT_MODE_FIFO_KHR && info.presentMode != VK_PRESENT_MODE_FIFO_RELAXED_KHR) {
    return info.presentMode;
  }
  if (g_setup.get_instance_proc_addr == nullptr || g_setup.instance == VK_NULL_HANDLE
      || g_setup.physical_device == VK_NULL_HANDLE) {
    return info.presentMode;
  }
  const auto get_modes = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
      g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceSurfacePresentModesKHR"));
  if (get_modes == nullptr) return info.presentMode;
  std::uint32_t count = 0u;
  if (get_modes(g_setup.physical_device, info.surface, &count, nullptr) != VK_SUCCESS || count == 0u) {
    return info.presentMode;
  }
  std::vector<VkPresentModeKHR> modes(count);
  if (get_modes(g_setup.physical_device, info.surface, &count, modes.data()) < VK_SUCCESS) return info.presentMode;
  modes.resize(count);
  return std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end()
             ? VK_PRESENT_MODE_IMMEDIATE_KHR
             : info.presentMode;
}

// The game's vkCreateSwapchainKHR with NVIDIA DLSS. Its HDR10 swapchain, on a window
// surface made through Streamline, goes to Streamline; the others (the SDR swapchains
// Detroit makes at startup, whose sRGB views need images Streamline may not make
// mutable-format) stay normal. A swapchain replacing one of Streamline's always goes to
// Streamline, which owns the old one.
VkResult CreateThroughStreamline(
    PFN_vkCreateSwapchainKHR next,
    VkDevice device,
    const VkSwapchainCreateInfoKHR* create_info,
    const VkAllocationCallbacks* allocator,
    VkSwapchainKHR* swapchain) {
  fg_streamline::SwapchainFunctions streamline;
  const bool connected = fg_streamline::GetSwapchainFunctions(&streamline);
  const bool replaces_streamline = FindStreamlineSwapchain(create_info->oldSwapchain, nullptr);
  const bool hdr10 = create_info->imageFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32
                     && create_info->imageColorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
  const bool mutable_format = (create_info->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0u;
  const bool known_surface = fg_streamline::IsStreamlineSurface(create_info->surface);
  const char* reason = !connected                ? "Streamline is not connected"
                       : !known_surface          ? "its window surface was made before Streamline was connected"
                       : !hdr10 || mutable_format ? "it is not the HDR10 swapchain (SDR stays normal for now)"
                                                  : nullptr;
  const bool logged = g_sl_swapchain_logs.fetch_add(1u, std::memory_order_relaxed) < 12u;
  if (reason != nullptr && !(connected && replaces_streamline)) {
    if (logged) {
      LogInfo(std::format(
          "swapchain {}x{} (format {}, color space {}) stays normal: {}.",
          create_info->imageExtent.width,
          create_info->imageExtent.height,
          static_cast<int>(create_info->imageFormat),
          static_cast<int>(create_info->imageColorSpace),
          reason));
    }
    return next(device, create_info, allocator, swapchain);
  }
  // Generation off before the swapchain changes; then without VSync (see above).
  fg_streamline::BeforeSwapchainChange();
  VkSwapchainCreateInfoKHR changed = *create_info;
  changed.presentMode = StreamlinePresentMode(*create_info);
  if (changed.presentMode != create_info->presentMode) {
    LogInfo(std::format(
        "the swapchain made through Streamline uses present mode {} (no VSync) instead of the game's {}, as DLSS "
        "Frame Generation needs.",
        static_cast<int>(changed.presentMode),
        static_cast<int>(create_info->presentMode)));
  }
  const VkResult result = streamline.create(device, &changed, allocator, swapchain);
  if (result != VK_SUCCESS || *swapchain == VK_NULL_HANDLE) {
    LogWarning(std::format(
        "Streamline could not make the {}x{} swapchain (result {}){}.",
        create_info->imageExtent.width,
        create_info->imageExtent.height,
        static_cast<int>(result),
        replaces_streamline ? "" : "; making a normal one instead"));
    if (replaces_streamline) return result;
    return next(device, create_info, allocator, swapchain);
  }
  bool driver_handle = false;
  std::size_t alive = 0u;
  {
    const std::lock_guard lock(g_sl_swapchain_mutex);
    driver_handle = std::find(g_sl_driver_swapchains.begin(), g_sl_driver_swapchains.end(), *swapchain)
                    != g_sl_driver_swapchains.end();
    g_sl_swapchains.push_back({*swapchain, driver_handle, create_info->imageFormat, create_info->imageExtent});
    UpdateStreamlineCountsLocked();
    alive = g_sl_swapchains.size();
  }
  LogInfo(std::format(
      "swapchain {}x{} (format {}, color space {}, {} images, present mode {}) made through Streamline: handle "
      "0x{:X} ({}); {} Streamline swapchain(s) alive.",
      create_info->imageExtent.width,
      create_info->imageExtent.height,
      static_cast<int>(create_info->imageFormat),
      static_cast<int>(create_info->imageColorSpace),
      create_info->minImageCount,
      static_cast<int>(create_info->presentMode),
      reinterpret_cast<std::uintptr_t>(*swapchain),
      driver_handle ? "the driver's own swapchain" : "Streamline's own handle; its other uses are answered here",
      alive));
  fg_streamline::SwapchainInfo info;
  info.width = create_info->imageExtent.width;
  info.height = create_info->imageExtent.height;
  info.format = create_info->imageFormat;
  info.image_count = create_info->minImageCount;
  if (streamline.get_images != nullptr) {
    std::uint32_t count = 0u;
    if (streamline.get_images(device, *swapchain, &count, nullptr) == VK_SUCCESS && count != 0u) {
      info.image_count = count;
    }
  }
  OnStreamlineSwapchainCreated(info);
  return result;
}

// ---- Streamline's Vulkan calls (NVIDIA DLSS frame generation) -------------------------
// Streamline gets its vkGetDeviceProcAddr from vulkan-1.dll; fg_streamline.cpp points that
// lookup here. So, as with AMD's calls, Streamline's own swapchain, presents and command
// buffers go to the layer below ReShade and never pass through ReShade or the entries
// above. Its queues are borrowed from the game's: every call on them takes the queue's
// lock (as the game's do, below ReShade). Queues and command buffers made down here get
// the loader's data, and the debug-utils functions are hidden (they need that data, and
// Streamline only uses them for names and markers).

PFN_vkAllocateCommandBuffers g_sl_allocate_command_buffers = nullptr;
PFN_vkGetDeviceQueue g_sl_get_device_queue = nullptr;
PFN_vkGetDeviceQueue2 g_sl_get_device_queue2 = nullptr;
PFN_vkQueueSubmit g_sl_queue_submit = nullptr;
PFN_vkQueueSubmit2 g_sl_queue_submit2 = nullptr;
PFN_vkQueueSubmit2 g_sl_queue_submit2_khr = nullptr;
PFN_vkQueueBindSparse g_sl_queue_bind_sparse = nullptr;
PFN_vkQueueWaitIdle g_sl_queue_wait_idle = nullptr;
PFN_vkQueuePresentKHR g_sl_queue_present = nullptr;
PFN_vkCreateSwapchainKHR g_sl_create_swapchain = nullptr;
PFN_vkDestroySwapchainKHR g_sl_destroy_swapchain = nullptr;
std::atomic<bool> g_logged_sl_loader_data{false};

// The driver swapchains Streamline makes (to tell whether the handle it returns is one).
VKAPI_ATTR VkResult VKAPI_CALL SlCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks* allocator,
    VkSwapchainKHR* swapchain) {
  const VkResult result = g_sl_create_swapchain(device, info, allocator, swapchain);
  if (result == VK_SUCCESS && swapchain != nullptr && *swapchain != VK_NULL_HANDLE) {
    const std::lock_guard lock(g_sl_swapchain_mutex);
    g_sl_driver_swapchains.push_back(*swapchain);
  }
  if (info != nullptr) {
    LogInfo(std::format(
        "Streamline made its driver swapchain 0x{:X}: {}x{}, format {}, color space {}, {} images, usage 0x{:X}, "
        "present mode {}, result {}.",
        swapchain != nullptr ? reinterpret_cast<std::uintptr_t>(*swapchain) : 0u,
        info->imageExtent.width,
        info->imageExtent.height,
        static_cast<int>(info->imageFormat),
        static_cast<int>(info->imageColorSpace),
        info->minImageCount,
        static_cast<std::uint32_t>(info->imageUsage),
        static_cast<int>(info->presentMode),
        static_cast<int>(result)));
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL SlDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
  {
    const std::lock_guard lock(g_sl_swapchain_mutex);
    std::erase(g_sl_driver_swapchains, swapchain);
  }
  g_sl_destroy_swapchain(device, swapchain, allocator);
}
std::atomic<bool> g_logged_sl_hidden{false};
std::atomic<bool> g_logged_sl_device_wait{false};

constexpr std::array<std::string_view, 8u> kStreamlineHiddenFunctions = {
    "vkCmdBeginDebugUtilsLabelEXT",   "vkCmdEndDebugUtilsLabelEXT",
    "vkCmdInsertDebugUtilsLabelEXT",  "vkQueueBeginDebugUtilsLabelEXT",
    "vkQueueEndDebugUtilsLabelEXT",   "vkQueueInsertDebugUtilsLabelEXT",
    "vkSetDebugUtilsObjectNameEXT",   "vkSetDebugUtilsObjectTagEXT",
};

VKAPI_ATTR VkResult VKAPI_CALL SlAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* command_buffers) {
  const VkResult result = g_sl_allocate_command_buffers(device, info, command_buffers);
  if (result == VK_SUCCESS && g_set_loader_data != nullptr && info != nullptr && command_buffers != nullptr) {
    for (std::uint32_t i = 0u; i < info->commandBufferCount; ++i) {
      if (command_buffers[i] != VK_NULL_HANDLE) (void)g_set_loader_data(device, command_buffers[i]);
    }
    LogOnce(g_logged_sl_loader_data,
            reshade::log::level::info,
            "the Vulkan loader's data is written into Streamline's queues and command buffers.");
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL SlGetDeviceQueue(
    VkDevice device, std::uint32_t family, std::uint32_t index, VkQueue* queue) {
  g_sl_get_device_queue(device, family, index, queue);
  if (queue != nullptr && *queue != VK_NULL_HANDLE && g_set_loader_data != nullptr) {
    (void)g_set_loader_data(device, *queue);
  }
}

VKAPI_ATTR void VKAPI_CALL SlGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue) {
  g_sl_get_device_queue2(device, info, queue);
  if (queue != nullptr && *queue != VK_NULL_HANDLE && g_set_loader_data != nullptr) {
    (void)g_set_loader_data(device, *queue);
  }
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueSubmit(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
  const QueueGuard guard(queue);
  const VkResult result = g_sl_queue_submit(queue, count, submits, fence);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's submit on the " + DescribeQueue(queue));
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueSubmit2(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
  const QueueGuard guard(queue);
  const VkResult result = g_sl_queue_submit2(queue, count, submits, fence);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's submit on the " + DescribeQueue(queue));
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueSubmit2Khr(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
  const QueueGuard guard(queue);
  const VkResult result = g_sl_queue_submit2_khr(queue, count, submits, fence);
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's submit on the " + DescribeQueue(queue));
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueBindSparse(
    VkQueue queue, std::uint32_t count, const VkBindSparseInfo* binds, VkFence fence) {
  const QueueGuard guard(queue);
  return g_sl_queue_bind_sparse(queue, count, binds, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueueWaitIdle(VkQueue queue) {
  VkResult result = VK_SUCCESS;
  if (const auto waited = WaitQueueWithFence(queue)) {
    result = *waited;
  } else {
    const QueueGuard guard(queue);
    result = g_sl_queue_wait_idle(queue);
  }
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's queue wait (" + DescribeQueue(queue) + ")");
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL SlQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* present_info) {
  VkResult result = VK_SUCCESS;
  {
    const QueueGuard guard(queue);
    result = g_sl_queue_present(queue, present_info);
  }
  if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's present on the " + DescribeQueue(queue));
  return result;
}

// Streamline's whole-device waits: as AMD's, only the queues it uses and the game's main
// queue, one at a time under their locks (the game keeps other queues busy from other
// threads, and a whole-device wait needs every queue to itself).
VKAPI_ATTR VkResult VKAPI_CALL SlDeviceWaitIdle(VkDevice) {
  if (g_sl_queue_wait_idle == nullptr) return VK_SUCCESS;
  VkResult combined = VK_SUCCESS;
  std::vector<VkQueue> queues = {g_setup.game_queue};
  for (const VkQueue queue : g_setup.streamline_queues) {
    if (queue != VK_NULL_HANDLE && std::find(queues.begin(), queues.end(), queue) == queues.end()) {
      queues.push_back(queue);
    }
  }
  for (const VkQueue queue : queues) {
    if (queue == VK_NULL_HANDLE) continue;
    VkResult result = VK_SUCCESS;
    if (const auto waited = WaitQueueWithFence(queue)) {
      result = *waited;
    } else {
      const QueueGuard guard(queue);
      result = g_sl_queue_wait_idle(queue);
    }
    if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("Streamline's device wait (" + DescribeQueue(queue) + ")");
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  LogOnce(g_logged_sl_device_wait,
          reshade::log::level::info,
          "Streamline's whole-device waits wait for its own queues and the game's main queue, one at a time.");
  return combined;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL SlGetDeviceProcAddr(VkDevice device, const char* name) {
  if (name == nullptr) return nullptr;
  const std::string_view wanted(name);
  if (wanted == "vkGetDeviceProcAddr") return reinterpret_cast<PFN_vkVoidFunction>(&SlGetDeviceProcAddr);
  for (const auto hidden : kStreamlineHiddenFunctions) {
    if (hidden != wanted) continue;
    LogOnce(g_logged_sl_hidden,
            reshade::log::level::info,
            "debug names and labels are not passed to Streamline (they need the Vulkan loader's data "
            "on its own command buffers).");
    return nullptr;
  }
  if (wanted == "vkDeviceWaitIdle") {
    if (g_sl_queue_wait_idle == nullptr) {
      g_sl_queue_wait_idle =
          reinterpret_cast<PFN_vkQueueWaitIdle>(NextDeviceFunction(device, "vkQueueWaitIdle"));
    }
    return reinterpret_cast<PFN_vkVoidFunction>(&SlDeviceWaitIdle);
  }
  const PFN_vkVoidFunction real = NextDeviceFunction(device, name);
  if (real == nullptr) return nullptr;
  if (wanted == "vkAllocateCommandBuffers") {
    g_sl_allocate_command_buffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlAllocateCommandBuffers);
  }
  if (wanted == "vkGetDeviceQueue") {
    g_sl_get_device_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlGetDeviceQueue);
  }
  if (wanted == "vkGetDeviceQueue2") {
    g_sl_get_device_queue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlGetDeviceQueue2);
  }
  if (wanted == "vkQueueSubmit") {
    g_sl_queue_submit = reinterpret_cast<PFN_vkQueueSubmit>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueSubmit);
  }
  if (wanted == "vkQueueSubmit2") {
    g_sl_queue_submit2 = reinterpret_cast<PFN_vkQueueSubmit2>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueSubmit2);
  }
  if (wanted == "vkQueueSubmit2KHR") {
    g_sl_queue_submit2_khr = reinterpret_cast<PFN_vkQueueSubmit2>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueSubmit2Khr);
  }
  if (wanted == "vkQueueBindSparse") {
    g_sl_queue_bind_sparse = reinterpret_cast<PFN_vkQueueBindSparse>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueBindSparse);
  }
  if (wanted == "vkQueueWaitIdle") {
    g_sl_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueueWaitIdle);
  }
  if (wanted == "vkQueuePresentKHR") {
    g_sl_queue_present = reinterpret_cast<PFN_vkQueuePresentKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlQueuePresentKHR);
  }
  if (wanted == "vkCreateSwapchainKHR") {
    g_sl_create_swapchain = reinterpret_cast<PFN_vkCreateSwapchainKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlCreateSwapchainKHR);
  }
  if (wanted == "vkDestroySwapchainKHR") {
    g_sl_destroy_swapchain = reinterpret_cast<PFN_vkDestroySwapchainKHR>(real);
    return reinterpret_cast<PFN_vkVoidFunction>(&SlDestroySwapchainKHR);
  }
  return real;
}

bool IsInstanceLevel(std::string_view name) {
  return name.starts_with("vkGetPhysicalDevice") || name.starts_with("vkEnumerate")
         || name == "vkCreateInstance" || name == "vkDestroyInstance"
         || name == "vkGetInstanceProcAddr" || name.starts_with("vkCreateWin32Surface")
         || name == "vkDestroySurfaceKHR";
}

// Points the device-level vulkan-1.dll imports of `module` at the layer below ReShade.
// Instance-level imports (physical-device queries) are left as they are.
bool RouteImportsBelowReShade(HMODULE module, VkDevice device, std::string* report) {
  auto* const base = reinterpret_cast<std::uint8_t*>(module);
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE
      || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
    return false;
  }
  const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
  if (directory.VirtualAddress == 0u) return false;

  std::uint32_t routed = 0u;
  std::uint32_t kept = 0u;
  std::string missing;
  bool found_vulkan = false;
  for (auto* descriptor = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress);
       descriptor->Name != 0u;
       ++descriptor) {
    const char* dll = reinterpret_cast<const char*>(base + descriptor->Name);
    if (_stricmp(dll, "vulkan-1.dll") != 0) continue;
    found_vulkan = true;
    if (descriptor->OriginalFirstThunk == 0u) return false;  // names not available
    auto* names = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->OriginalFirstThunk);
    auto* addresses = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + descriptor->FirstThunk);
    for (; names->u1.AddressOfData != 0u; ++names, ++addresses) {
      if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
      const auto* by_name =
          reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
      const char* name = reinterpret_cast<const char*>(by_name->Name);
      if (IsInstanceLevel(name)) {
        ++kept;
        continue;
      }
      PFN_vkVoidFunction replacement =
          std::strcmp(name, "vkGetDeviceProcAddr") == 0
              ? reinterpret_cast<PFN_vkVoidFunction>(&RuntimeGetDeviceProcAddr)
              : NextDeviceFunction(device, name);
      if (replacement == nullptr) {
        if (!missing.empty()) missing += ", ";
        missing += name;
        continue;
      }
      replacement = WithDiagnostics(name, replacement);
      DWORD old_protection = 0u;
      if (VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), PAGE_READWRITE,
                         &old_protection)
          == FALSE) {
        return false;
      }
      addresses->u1.Function = reinterpret_cast<ULONGLONG>(replacement);
      (void)VirtualProtect(&addresses->u1.Function, sizeof(addresses->u1.Function), old_protection,
                           &old_protection);
      ++routed;
    }
  }
  if (!found_vulkan) return false;
  *report = std::format(
      "{} device-level Vulkan import(s) routed below ReShade, {} physical-device import(s) left as "
      "they are{}",
      routed,
      kept,
      missing.empty() ? std::string() : std::format("; not available on this device: {}", missing));
  return true;
}

// Inside the layer chain, VkPhysicalDevice handles are the loader's unwrapped objects.
// AMD's DLL calls physical-device functions through vulkan-1.dll, and the loader aborts
// the game when it sees an unwrapped handle there, so AMD gets the application-level
// handle of the same GPU (the same approach as the FSR upscaler backend).
VkPhysicalDevice ResolveApplicationPhysicalDevice() {
  HMODULE loader = GetModuleHandleW(L"vulkan-1.dll");
  if (loader == nullptr || g_setup.instance == VK_NULL_HANDLE) return VK_NULL_HANDLE;
  const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      reinterpret_cast<void*>(GetProcAddress(loader, "vkEnumeratePhysicalDevices")));
  const auto app_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      reinterpret_cast<void*>(GetProcAddress(loader, "vkGetPhysicalDeviceProperties")));
  if (enumerate == nullptr || app_properties == nullptr) return VK_NULL_HANDLE;

  VkPhysicalDeviceProperties wanted = {};
  bool have_wanted = false;
  if (g_setup.get_instance_proc_addr != nullptr) {
    const auto layer_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceProperties"));
    if (layer_properties != nullptr) {
      layer_properties(g_setup.physical_device, &wanted);
      have_wanted = true;
    }
  }

  std::uint32_t count = 0u;
  if (enumerate(g_setup.instance, &count, nullptr) != VK_SUCCESS || count == 0u) return VK_NULL_HANDLE;
  std::vector<VkPhysicalDevice> devices(count, VK_NULL_HANDLE);
  if (enumerate(g_setup.instance, &count, devices.data()) < VK_SUCCESS) return VK_NULL_HANDLE;
  devices.resize(count);
  VkPhysicalDevice match = VK_NULL_HANDLE;
  for (const auto candidate : devices) {
    if (candidate == g_setup.physical_device) return candidate;
    VkPhysicalDeviceProperties properties = {};
    app_properties(candidate, &properties);
    if (have_wanted && properties.vendorID == wanted.vendorID
        && properties.deviceID == wanted.deviceID
        && std::memcmp(properties.pipelineCacheUUID, wanted.pipelineCacheUUID, VK_UUID_SIZE) == 0
        && match == VK_NULL_HANDLE) {
      match = candidate;
    }
  }
  if (match == VK_NULL_HANDLE && devices.size() == 1u) match = devices[0];
  return match;
}

// Loads the AMD runtime, at the first swapchain creation. Caller holds the runtime mutex.
bool LoadRuntimeLocked(Runtime* runtime) {
  runtime->app_physical_device = ResolveApplicationPhysicalDevice();
  if (runtime->app_physical_device == VK_NULL_HANDLE) {
    LogError("could not find the application-level handle of the GPU; frame generation is off.");
    return false;
  }

  std::vector<std::filesystem::path> directories;
  if (auto directory = GetThisModuleDirectory(); !directory.empty()) directories.push_back(directory);
  if (auto directory = GetExecutableDirectory(); !directory.empty()
      && std::find(directories.begin(), directories.end(), directory) == directories.end()) {
    directories.push_back(directory);
  }
  std::filesystem::path folder;
  for (const auto& directory : directories) {
    std::error_code error;
    if (std::filesystem::is_regular_file(directory / kFrameGenerationName, error)
        && std::filesystem::is_regular_file(directory / kLoaderName, error)) {
      folder = directory;
      break;
    }
  }
  if (folder.empty()) {
    LogError(
        "amd_fidelityfx_framegeneration_vk.dll or amd_fidelityfx_loader_vk.dll is missing next to "
        "DetroitBecomeHuman.exe; frame generation is off.");
    return false;
  }

  // The frame generation DLL first, so its imports are routed before AMD's loader uses it
  // (the loader then finds it already loaded).
  const auto frame_generation_path = folder / kFrameGenerationName;
  runtime->frame_generation =
      LoadLibraryExW(frame_generation_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (runtime->frame_generation == nullptr) {
    LogError(std::format(
        "could not load {} (Windows error {}); frame generation is off.",
        Narrow(frame_generation_path.wstring()),
        GetLastError()));
    return false;
  }
  std::string report;
  if (!RouteImportsBelowReShade(runtime->frame_generation, g_setup.device, &report)) {
    LogError(
        "could not route amd_fidelityfx_framegeneration_vk.dll's Vulkan imports below ReShade; "
        "frame generation is off.");
    return false;
  }
  LogInfo(report);
  {
    // Where the Vulkan 1.2 names and the KHR names lead in the driver (diagnostics).
    std::string text;
    for (const auto& [core, khr] : kKhrNames) {
      if (!text.empty()) text += "; ";
      text += std::format(
          "{} {}, {} {}",
          core,
          DescribeFunction(g_amd_get_device_proc_addr(g_setup.device, std::string(core).c_str())),
          khr,
          DescribeFunction(g_amd_get_device_proc_addr(g_setup.device, khr)));
    }
    LogInfo("timeline semaphore functions below ReShade: " + text);
  }

  const auto loader_path = folder / kLoaderName;
  runtime->loader = LoadLibraryExW(loader_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (runtime->loader == nullptr) {
    LogError(std::format(
        "could not load {} (Windows error {}); frame generation is off.",
        Narrow(loader_path.wstring()),
        GetLastError()));
    return false;
  }
  runtime->create =
      reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(runtime->loader, "ffxCreateContext"));
  runtime->destroy =
      reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(runtime->loader, "ffxDestroyContext"));
  runtime->query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(runtime->loader, "ffxQuery"));
  runtime->dispatch =
      reinterpret_cast<PfnFfxDispatch>(GetProcAddress(runtime->loader, "ffxDispatch"));
  runtime->configure =
      reinterpret_cast<PfnFfxConfigure>(GetProcAddress(runtime->loader, "ffxConfigure"));
  if (runtime->create == nullptr || runtime->destroy == nullptr || runtime->query == nullptr
      || runtime->dispatch == nullptr || runtime->configure == nullptr) {
    LogError("amd_fidelityfx_loader_vk.dll does not export the FidelityFX API; frame generation is off.");
    return false;
  }

  // Which frame generation swapchain versions the loader offers on this GPU.
  VkDeviceContext device_context = {
      g_setup.device, runtime->app_physical_device, &RuntimeGetDeviceProcAddr};
  std::uint64_t count = 0u;
  ffxQueryDescGetVersions versions = {};
  versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
  versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
  versions.device = &device_context;
  versions.outputCount = &count;
  DWORD fault = 0u;
  if (GuardedQuery(runtime->query, nullptr, &versions.header, &fault) == FFX_API_RETURN_OK
      && count > 0u && count < 16u) {
    std::vector<std::uint64_t> ids(count);
    std::vector<const char*> names(count, nullptr);
    versions.versionIds = ids.data();
    versions.versionNames = names.data();
    if (GuardedQuery(runtime->query, nullptr, &versions.header, &fault) == FFX_API_RETURN_OK) {
      std::string text;
      for (std::uint64_t i = 0u; i < count; ++i) {
        if (!text.empty()) text += ", ";
        text += names[i] != nullptr ? names[i] : "?";
      }
      LogInfo("frame generation swapchain versions offered: " + text);
    }
  }
  return true;
}

// ---- Frame generation swapchains --------------------------------------------------------

struct Proxy {
  VkSwapchainKHR handle = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  ffxContext context = nullptr;
  ffxQueryDescSwapchainReplacementFunctionsVK functions = {};
  bool first_present_logged = false;
  VkExtent2D extent = {};
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkColorSpaceKHR color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  // SDR (mutable-format) swapchains only: the usage the game's views of AMD's stand-in
  // images get (what the game asked the swapchain for). 0 = views are left as they are.
  VkImageUsageFlags view_usage = 0u;
};

std::mutex g_proxy_mutex;
std::vector<Proxy> g_proxies;
std::vector<VkSwapchainKHR> g_retired;  // destroyed early (replaced via oldSwapchain)
std::atomic<std::uint32_t> g_proxy_count{0u};
std::atomic<std::uint32_t> g_handle_count{0u};  // proxies and retired handles

// AMD's swapchain handle is a pointer to AMD's own object, not a driver object. Any
// driver function that gets it treats AMD's memory as a driver swapchain and may write
// into it. ReShade keeps its own data on every swapchain with Vulkan private data, which
// the driver stores inside its objects: that wrote into AMD's swapchain and broke it at
// the first present. So private data for AMD's swapchains is kept here.
struct PrivateData {
  std::uint64_t object = 0u;
  std::uint64_t slot = 0u;
  std::uint64_t value = 0u;
};
std::vector<PrivateData> g_private_data;  // guarded by g_proxy_mutex

std::uint64_t HandleValue(VkSwapchainKHR swapchain) { return reinterpret_cast<std::uint64_t>(swapchain); }

void UpdateCountsLocked() {
  g_proxy_count.store(static_cast<std::uint32_t>(g_proxies.size()), std::memory_order_release);
  g_handle_count.store(static_cast<std::uint32_t>(g_proxies.size() + g_retired.size()),
                       std::memory_order_release);
}

void ErasePrivateDataLocked(VkSwapchainKHR swapchain) {
  const std::uint64_t object = HandleValue(swapchain);
  std::erase_if(g_private_data, [object](const PrivateData& entry) { return entry.object == object; });
}

// True for a frame generation swapchain, live or retired. Caller holds g_proxy_mutex.
bool IsFrameGenerationHandleLocked(std::uint64_t handle) {
  if (handle == 0u) return false;
  for (const auto& proxy : g_proxies) {
    if (HandleValue(proxy.handle) == handle) return true;
  }
  for (const auto retired : g_retired) {
    if (HandleValue(retired) == handle) return true;
  }
  return false;
}

bool IsFrameGenerationHandle(std::uint64_t handle) {
  if (IsStreamlineProxyHandle(handle)) return true;
  if (handle == 0u || g_handle_count.load(std::memory_order_acquire) == 0u) return false;
  const std::lock_guard lock(g_proxy_mutex);
  return IsFrameGenerationHandleLocked(handle);
}

bool FindProxy(VkSwapchainKHR handle, Proxy* out) {
  if (handle == VK_NULL_HANDLE || g_proxy_count.load(std::memory_order_acquire) == 0u) return false;
  const std::lock_guard lock(g_proxy_mutex);
  for (const auto& proxy : g_proxies) {
    if (proxy.handle == handle) {
      if (out != nullptr) *out = proxy;
      return true;
    }
  }
  return false;
}

bool TakeProxy(VkSwapchainKHR handle, Proxy* out) {
  const std::lock_guard lock(g_proxy_mutex);
  for (auto it = g_proxies.begin(); it != g_proxies.end(); ++it) {
    if (it->handle != handle) continue;
    *out = *it;
    g_proxies.erase(it);
    UpdateCountsLocked();
    return true;
  }
  return false;
}

// Marks the first present of a swapchain; true the first time.
bool MarkFirstPresent(VkSwapchainKHR handle) {
  const std::lock_guard lock(g_proxy_mutex);
  for (auto& proxy : g_proxies) {
    if (proxy.handle != handle) continue;
    if (proxy.first_present_logged) return false;
    proxy.first_present_logged = true;
    return true;
  }
  return false;
}

// ---- Frame generation (phase 4) ------------------------------------------------------------
// One frame generation context, for the live frame generation swapchain. RecordFrame
// records AMD's prepare step into the game's command buffer and keeps the frame in
// g_pending until the game submits that command buffer. Each present of the swapchain
// configures the newest submitted frame (ConfigureForPresentLocked), and AMD's swapchain
// calls GenerateFrame from inside that present to record the in-between frame. For a
// present without a new frame (menus, loading screens, a frame the upscaler skipped) AMD
// copies the game's frame instead (generation with reset); after kPauseAfterStalePresents
// of those in a row, generation is switched off in AMD's swapchain until gameplay frames
// come back.

constexpr std::uint32_t kEnableAfterFreshFrames = 3u;
constexpr std::uint32_t kPauseAfterStalePresents = 60u;
// Presents with prepared frames but none seen at submit before prepared frames are taken
// as submitted (in case the game records them into command buffers that are not
// submitted directly).
constexpr std::uint32_t kSubmitFallbackPresents = 120u;
constexpr std::uint32_t kFailuresBeforeStop = 3u;
constexpr std::size_t kPendingFrames = 8u;
constexpr std::uint32_t kMaxEventLines = 40u;
constexpr std::uint32_t kMaxSummaryLines = 60u;
constexpr auto kSummaryInterval = std::chrono::seconds(10);
constexpr auto kStatusInterval = std::chrono::milliseconds(1000);
constexpr const char* kConfigSection = "RENODX_DETROIT_FG";

struct PendingFrame {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  std::uint64_t id = 0u;  // 0: empty slot
  bool submitted = false;
};

// Counts over one window: the 10 s log summary, or the 1 s overlay status.
struct Window {
  std::chrono::steady_clock::time_point start = {};
  bool started = false;
  std::uint64_t output_start = 0u;  // AMD's count of presents to the real swapchain
  std::uint32_t presents = 0u;      // the game's presents through the swapchain
  std::uint32_t fresh = 0u;         // ... with a new prepared frame
  std::uint32_t generated = 0u;     // in-between frames AMD recorded
  std::uint32_t skipped = 0u;       // generation on, but no new frame: AMD copies the game's frame
  std::uint32_t ahead = 0u;         // the next frame was already prepared at this present
  std::uint32_t unsubmitted = 0u;   // prepared frames existed but none was submitted yet
  std::uint32_t several = 0u;       // more than one new frame since the previous present
  std::uint32_t prepared = 0u;      // prepare steps recorded
  std::uint32_t camera = 0u;        // ... given the game's camera (AmdCamera)
  std::uint32_t camera_stale = 0u;  // ... of those, the previous frame's camera
};

struct Generation {
  ffxContext context = nullptr;
  VkSwapchainKHR swapchain = VK_NULL_HANDLE;  // the frame generation swapchain it serves
  PFN_getLastPresentCountFFXAPI output_count = nullptr;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::uint32_t format = 0u;        // FFX surface format of the back buffer
  bool hdr = false;
  std::uint32_t debug_flags = 0u;   // ReShade.ini [RENODX_DETROIT_FG] Debug
  std::uint64_t next_frame_id = 1u;
  std::uint64_t presented_id = 0u;  // newest prepared frame configured for a present
  bool enabled = false;             // generation switched on in AMD's swapchain
  bool present_fresh = false;       // the present in progress has a new prepared frame
  bool reset_next = false;          // the next generated frame must not use older frames
  bool failed = false;              // AMD calls failed: generation paused (MarkFailedLocked, TryRecoverLocked)
  bool failed_crash = false;        // ... by a crash inside AMD's code: no more generation on this swapchain
  std::chrono::steady_clock::time_point failed_at = {};
  std::uint32_t recoveries = 0u;    // times generation tried again after errors (for this context)
  bool record_order = false;        // fallback: prepared frames count as submitted
  std::uint32_t fresh_in_row = 0u;
  std::uint32_t stale_in_row = 0u;
  std::uint32_t unsubmitted_presents = 0u;
  std::uint32_t failures_in_row = 0u;
  LARGE_INTEGER frequency = {};
  LARGE_INTEGER last_prepare = {};
  bool have_last_prepare = false;
  bool logged_first_prepare = false;
  bool logged_first_generation = false;
  bool logged_first_success = false;
  Window summary;
  Window status;
};

std::mutex g_generation_mutex;  // the context, RecordFrame, configure + present, teardown
Generation g_generation;        // guarded by g_generation_mutex
// Test build's faked shortage (TestMemoryShortageSeconds); guarded by g_generation_mutex.
bool g_test_shortage_done = false;
std::chrono::steady_clock::time_point g_test_on_since = {};

// Errors pause generation instead of ending it for the swapchain (Dec 8 2026, for 1.0.2: frame generation comes back
// after a video memory shortage). It tries again after kRetryFirstWait (doubled each time, at most kRetryLongestWait),
// once video memory is back under budget (MemoryHasRoom). A crash inside AMD's code still ends it for the swapchain.
constexpr std::uint32_t kRetryFirstWaitSeconds = 15u;
constexpr std::uint32_t kRetryLongestWaitSeconds = 300u;
std::chrono::seconds RetryWait(std::uint32_t retries_so_far) {
  std::uint32_t seconds = kRetryFirstWaitSeconds;
  for (std::uint32_t i = 0u; i < retries_so_far && seconds < kRetryLongestWaitSeconds; ++i) seconds *= 2u;
  return std::chrono::seconds(std::min(seconds, kRetryLongestWaitSeconds));
}

// Caller holds g_generation_mutex.
void MarkFailedLocked(Generation* generation, bool crash) {
  if (crash) generation->failed_crash = true;
  if (generation->failed) return;
  generation->failed = true;
  generation->failed_at = std::chrono::steady_clock::now();
}

// The end of an error line: when generation tries again, or that a crash ended it.
std::string RetryText(const Generation& generation) {
  if (generation.failed_crash) return "; frame generation is off for this swapchain (a crash in AMD's code)";
  return std::format("; frame generation pauses and tries again in {} s or later, once video memory is under budget",
                     RetryWait(generation.recoveries).count());
}

// A paused generation tries again when the wait is over and video memory has room. Caller holds g_generation_mutex
// (the present thread, before configuring).
void TryRecoverLocked(Generation* generation) {
  if (!generation->failed || generation->failed_crash || generation->context == nullptr) return;
  if (std::chrono::steady_clock::now() - generation->failed_at < RetryWait(generation->recoveries)) return;
  const MemoryUse use = QueryMemoryUse();
  if (!MemoryHasRoom(use)) return;
  ++generation->recoveries;
  generation->failed = false;
  generation->failures_in_row = 0u;
  generation->fresh_in_row = 0u;  // back on after kEnableAfterFreshFrames new frames
  generation->reset_next = true;
  LogWarning(std::format("trying frame generation again after errors (time {}); {}.", generation->recoveries,
                         DescribeMemoryUse(use)));
}
std::atomic<bool> g_generation_ready{false};
std::atomic<bool> g_submit_seen{false};  // a prepared command buffer was seen at submit
std::mutex g_pending_mutex;  // g_pending: taken alone (submits) or inside g_generation_mutex
std::array<PendingFrame, kPendingFrames> g_pending = {};
std::size_t g_pending_next = 0u;
std::mutex g_status_mutex;
std::string g_status_text;
std::atomic<std::uint32_t> g_event_lines{0u};
std::atomic<std::uint32_t> g_summary_lines{0u};

// HUD-less copy (see that section below).
FfxApiResource HudLessForPresentLocked(std::uint64_t frame_id, const Generation& generation);
void ResetHudLessFrames();
void LogHudLessSummary(double seconds, const char* user);

void SetStatus(std::string text) {
  const std::lock_guard lock(g_status_mutex);
  g_status_text = std::move(text);
}

// Why the last swapchain stayed normal (no frame generation), for the overlay while no
// frame generation swapchain reports a status. Cleared when one is created.
std::string g_idle_reason;  // guarded by g_status_mutex

void SetIdleReason(std::string text) {
  const std::lock_guard lock(g_status_mutex);
  g_idle_reason = std::move(text);
}

// A frame generation state change or problem (capped per session).
void LogEvent(reshade::log::level level, std::string_view message) {
  const std::uint32_t line = g_event_lines.fetch_add(1u, std::memory_order_relaxed);
  if (line < kMaxEventLines) Log(level, message);
  if (line + 1u == kMaxEventLines) LogInfo("further frame generation state changes are not logged.");
}

// ReShade.ini [RENODX_DETROIT_FG] Debug: 0 off (default), 1 tear lines, 2 tear lines and
// reset indicators, 3 AMD's debug view, 4 tear lines and pacing lines. Until Dec 2 2026 the
// default was 1 ("while testing"): every player without the key saw AMD's tear lines
// (code review, Dec 2).
std::uint32_t ReadDebugFlags() {
  int debug = 0;
  if (!reshade::get_config_value(nullptr, kConfigSection, "Debug", debug)) {
    reshade::set_config_value(nullptr, kConfigSection, "Debug", 0);
    debug = 0;
  }
  switch (debug) {
    case 0:  return 0u;
    case 2:  return FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES
                    | FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_RESET_INDICATORS;
    case 3:  return FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_VIEW;
    case 4:  return FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES
                    | FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_PACING_LINES;
    default: return FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES;
  }
}

std::string DescribeDebugFlags(std::uint32_t flags) {
  if (flags == 0u) return "off";
  std::string text;
  const auto add = [&text](const char* name) {
    if (!text.empty()) text += ", ";
    text += name;
  };
  if ((flags & FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES) != 0u) add("tear lines");
  if ((flags & FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_RESET_INDICATORS) != 0u) add("reset indicators");
  if ((flags & FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_VIEW) != 0u) add("debug view");
  if ((flags & FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_PACING_LINES) != 0u) add("pacing lines");
  return text;
}

void ClearPending() {
  const std::lock_guard lock(g_pending_mutex);
  g_pending = {};
  g_pending_next = 0u;
}

bool IsHdrColorSpace(VkColorSpaceKHR color_space) {
  return color_space == VK_COLOR_SPACE_HDR10_ST2084_EXT
         || color_space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
         || color_space == VK_COLOR_SPACE_BT2020_LINEAR_EXT;
}

// Called by AMD's swapchain from inside the game's present (the game's present thread,
// which holds g_generation_mutex) to record the in-between frame.
ffxReturnCode_t GenerateFrame(ffxDispatchDescFrameGeneration* params, void* user) {
  auto* generation = static_cast<Generation*>(user);
  if (params == nullptr || generation == nullptr) return FFX_API_RETURN_ERROR_PARAMETER;
  if (generation->context == nullptr || generation->failed) {
    params->numGeneratedFrames = 0u;
    return FFX_API_RETURN_ERROR;
  }
  if (!generation->present_fresh) {
    // No new rendered frame for this present. Generating with reset makes AMD copy the
    // game's frame instead of interpolating. Declining the frame instead would leave
    // AMD's copy to the screen without its wait for the game's rendering (its skip path
    // does not wait on the game queue), so it is not used.
    params->reset = true;
    ++generation->summary.skipped;
    ++generation->status.skipped;
    generation->reset_next = true;
  } else if (generation->reset_next) {
    params->reset = true;
    generation->reset_next = false;
  }
  if (!generation->logged_first_generation) {
    generation->logged_first_generation = true;
    LogInfo(std::format(
        "first frame generation call: frame {}, reset {}, command buffer 0x{:X}, source image 0x{:X} "
        "{}x{} format {} state {}, output image 0x{:X} {}x{} format {} state {}, {} frame(s), "
        "transfer function {}, luminance {:.4f}-{:.0f} nits, area {}x{} at {},{}, header next 0x{:X}.",
        params->frameID,
        params->reset ? "yes" : "no",
        reinterpret_cast<std::uintptr_t>(params->commandList),
        reinterpret_cast<std::uintptr_t>(params->presentColor.resource),
        params->presentColor.description.width,
        params->presentColor.description.height,
        params->presentColor.description.format,
        params->presentColor.state,
        reinterpret_cast<std::uintptr_t>(params->outputs[0].resource),
        params->outputs[0].description.width,
        params->outputs[0].description.height,
        params->outputs[0].description.format,
        params->outputs[0].state,
        params->numGeneratedFrames,
        params->backbufferTransferFunction,
        params->minMaxLuminance[0],
        params->minMaxLuminance[1],
        params->generationRect.width,
        params->generationRect.height,
        params->generationRect.left,
        params->generationRect.top,
        reinterpret_cast<std::uintptr_t>(params->header.pNext)));
  }
  auto& runtime = GetRuntime();
  const auto amd_command_buffer = static_cast<VkCommandBuffer>(params->commandList);
  Checkpoint(amd_command_buffer, Mark::kGenerationStart, params->frameID);
  DWORD fault = 0u;
  const auto result = GuardedDispatch(runtime.dispatch, &generation->context, &params->header, &fault);
  Checkpoint(amd_command_buffer, Mark::kGenerationDone, params->frameID);
  g_last_generated_frame.store(params->frameID, std::memory_order_relaxed);
  if (result != FFX_API_RETURN_OK) {
    params->numGeneratedFrames = 0u;
    generation->reset_next = true;
    ++generation->failures_in_row;
    if (result == kSehFault || generation->failures_in_row >= kFailuresBeforeStop) {
      MarkFailedLocked(generation, result == kSehFault);
    }
    LogEvent(reshade::log::level::error,
             "generating a frame returned " + DescribeResult(result, fault)
                 + (generation->failed ? RetryText(*generation) + "." : std::string(".")));
    return result;
  }
  generation->failures_in_row = 0u;
  if (generation->summary.generated == 0u && generation->status.generated == 0u
      && !generation->logged_first_success) {
    generation->logged_first_success = true;
    LogInfo(std::format("first frame generated (frame {}).", params->frameID));
  }
  if (generation->present_fresh) {
    ++generation->summary.generated;
    ++generation->status.generated;
  }
  return FFX_API_RETURN_OK;
}

ffxConfigureDescFrameGeneration MakeConfig(
    const Generation& generation, bool enabled, const FfxApiResource& hud_less = {}) {
  ffxConfigureDescFrameGeneration config = {};
  config.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
  config.header.pNext = nullptr;
  config.swapChain = reinterpret_cast<void*>(generation.swapchain);
  config.presentCallback = nullptr;  // AMD's own composition; the UI is kept out with HUDLessColor
  config.presentCallbackUserContext = nullptr;
  config.frameGenerationCallback = enabled ? &GenerateFrame : nullptr;
  config.frameGenerationCallbackUserContext =
      enabled ? const_cast<Generation*>(&generation) : nullptr;
  config.frameGenerationEnabled = enabled;
  config.allowAsyncWorkloads = false;
  // The frame without its UI (or nothing): AMD interpolates it and keeps the real frame's
  // pixels wherever the two differ, so the UI is not smeared.
  config.HUDLessColor = enabled ? hud_less : FfxApiResource{};
  config.flags = generation.debug_flags;
  config.onlyPresentGenerated = false;
  config.generationRect = {
      0, 0, static_cast<std::int32_t>(generation.width), static_cast<std::int32_t>(generation.height)};
  // Only the picture's area when it does not fill the screen (Dec 6 2026; Vanilla 16:9 on 21:9): AMD then maps the
  // depth and motion vectors onto that area (its interpolation rect) and leaves the bars as they are. The same area
  // whether generation is on or off, so switching it does not change the rect too.
  fg_streamline::PictureArea area;
  const bool part = PictureAreaFor({generation.width, generation.height}, &area);
  if (part) {
    config.generationRect = {static_cast<std::int32_t>(area.left), static_cast<std::int32_t>(area.top),
                             static_cast<std::int32_t>(area.width), static_cast<std::int32_t>(area.height)};
  }
  static std::atomic<std::uint64_t> logged_area{0u};
  const std::uint64_t packed = part ? (static_cast<std::uint64_t>(area.left) | (static_cast<std::uint64_t>(area.top) << 16u)
                                       | (static_cast<std::uint64_t>(area.width) << 32u)
                                       | (static_cast<std::uint64_t>(area.height) << 48u))
                                    : 0u;
  if (enabled && logged_area.exchange(packed, std::memory_order_acq_rel) != packed) {
    LogInfo(part ? std::format("AMD frame generation works on the picture's area of the screen: {}x{} at ({}, {}) "
                               "(the picture does not fill the {}x{} screen).",
                               area.width, area.height, area.left, area.top, generation.width, generation.height)
                 : std::string("the picture fills the screen again; AMD frame generation works on all of it."));
  }
  config.frameID = generation.presented_id;
  return config;
}

// The HDR peak AMD's frame generation was given (Dec 5 2026 code review, Dec 2 item 34): 0 = none (SDR, or not set up).
// Until then it was sent once, when the generation was made, so a Peak Brightness change in the overlay only reached
// AMD after the swapchain was made again. Now the present re-reads it at most once a second and re-sends it when it
// changed; never once the game has sent metadata of its own (LowerSetHdrMetadataEXT).
std::atomic<float> g_amd_hdr_peak{0.f};
std::atomic<bool> g_game_sent_hdr_metadata{false};

// [renodx-preset1] ToneMapPeakNits (the core add-on's tone mapper), 1000 when missing or implausible, at most 10000.
float ReadAmdHdrPeak() {
  float peak_nits = 0.f;
  if (!reshade::get_config_value(nullptr, "renodx-preset1", "ToneMapPeakNits", peak_nits)
      || !std::isfinite(peak_nits) || peak_nits < 80.f) {
    peak_nits = 1000.f;
  }
  return std::min(peak_nits, 10000.f);
}

// Gives AMD only (not the display) the brightness range it reads the HDR10 back buffer with.
void SendAmdHdrPeak(VkDevice device, const Proxy& proxy, float peak_nits) {
  if (proxy.functions.pOutSetHdrMetadataEXT == nullptr) return;
  VkHdrMetadataEXT metadata = {};
  metadata.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
  metadata.maxLuminance = peak_nits;
  metadata.minLuminance = 0.f;
  metadata.maxContentLightLevel = peak_nits;
  metadata.maxFrameAverageLightLevel = peak_nits;
  g_hdr_metadata_for_amd_only = true;
  proxy.functions.pOutSetHdrMetadataEXT(device, 1u, &proxy.handle, &metadata);
  g_hdr_metadata_for_amd_only = false;
}

// At a present to AMD's swapchain: re-sends the peak when the overlay changed it (checked once a second).
void RefreshAmdHdrPeak(const VkPresentInfoKHR& present_info) {
  const float sent = g_amd_hdr_peak.load(std::memory_order_acquire);
  if (!(sent > 0.f) || g_game_sent_hdr_metadata.load(std::memory_order_relaxed)) return;
  static std::atomic<std::int64_t> last_check_ms{0};
  const std::int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
  if (now_ms - last_check_ms.load(std::memory_order_relaxed) < 1000) return;
  last_check_ms.store(now_ms, std::memory_order_relaxed);
  const float peak_nits = ReadAmdHdrPeak();
  if (std::abs(peak_nits - sent) < 0.5f) return;
  for (std::uint32_t i = 0u; i < present_info.swapchainCount; ++i) {
    Proxy proxy;
    if (!FindProxy(present_info.pSwapchains[i], &proxy)) continue;
    SendAmdHdrPeak(g_setup.device, proxy, peak_nits);
  }
  g_amd_hdr_peak.store(peak_nits, std::memory_order_release);
  LogInfo(std::format("HDR peak for frame generation changed: {:.0f} -> {:.0f} nits (sent to AMD).", sent, peak_nits));
}

// The frame generation context does not depend on the swapchain (AMD's context destroy
// never touches it), so when the game replaces its swapchain (alt-tab, display change)
// the context is detached from the old one and attached to the new one, as long as the
// size, format and HDR mode match. That keeps ~300 MB of GPU resources from being freed
// and rebuilt in the middle of the game's swapchain change. Caller holds the runtime mutex.
void CreateGenerationLocked(Runtime* runtime, const Proxy& proxy) {
  const std::lock_guard lock(g_generation_mutex);
  auto& generation = g_generation;
  if (generation.context != nullptr && generation.swapchain != VK_NULL_HANDLE) {
    LogEvent(reshade::log::level::warning,
             "a second frame generation swapchain shows the game's frames as rendered.");
    return;
  }
  const bool hdr = IsHdrColorSpace(proxy.color_space);
  const std::uint32_t format = ffxApiGetSurfaceFormatVK(proxy.format);
  DWORD fault = 0u;
  if (generation.context != nullptr
      && (generation.width != proxy.extent.width || generation.height != proxy.extent.height
          || generation.format != format || generation.hdr != hdr)) {
    // Detached earlier (the GPU finished with it then); the new swapchain needs another size.
    const std::uint32_t old_width = generation.width;
    const std::uint32_t old_height = generation.height;
    const auto destroyed = GuardedDestroy(runtime->destroy, &generation.context, &fault);
    if (destroyed != FFX_API_RETURN_OK) {
      LogWarning("destroying the frame generation context returned " + DescribeResult(destroyed, fault));
    }
    LogInfo(std::format(
        "frame generation context destroyed: the new swapchain is {}x{} (was {}x{}).",
        proxy.extent.width, proxy.extent.height, old_width, old_height));
    generation = Generation{};
  }
  const bool reused = generation.context != nullptr;
  std::string version_name = "unknown";
  if (!reused) {
    generation = Generation{};
    ffxCreateContextDescFrameGenerationVersion version = {};
    version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    version.header.pNext = nullptr;
    version.version = FFX_FRAMEGENERATION_VERSION;
    // Below ReShade: the in-between frame is recorded into AMD's own command buffers,
    // which ReShade never saw allocated.
    ffxCreateBackendVKDesc backend = {};
    backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backend.header.pNext = &version.header;
    backend.deviceContext = {g_setup.device, runtime->app_physical_device, &RuntimeGetDeviceProcAddr};
    ffxCreateContextDescFrameGeneration create = {};
    create.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    create.header.pNext = &backend.header;
    // Detroit's depth is reversed (1 near, 0 far) with a far plane at 10000.
    create.flags = FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED
                   | (hdr ? FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE : 0u);
    create.displaySize = {proxy.extent.width, proxy.extent.height};
    create.maxRenderSize = {proxy.extent.width, proxy.extent.height};
    create.backBufferFormat = format;

    ffxContext context = nullptr;
    const MemoryUse memory_before = QueryMemoryUse();
    const auto created = GuardedCreate(runtime->create, &context, &create.header, &fault);
    LogInfo(std::format(
        "video memory in use before the frame generation context {}, after {}.",
        DescribeUsed(memory_before),
        DescribeUsed(QueryMemoryUse())));
    if (created != FFX_API_RETURN_OK || context == nullptr) {
      LogEvent(reshade::log::level::error,
               "could not create the frame generation context (" + DescribeResult(created, fault)
                   + "); the game's frames are shown as rendered.");
      SetStatus("Not available (see ReShade.log)");
      return;
    }
    ffxQueryGetProviderVersion provider_version = {};
    provider_version.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    if (GuardedQuery(runtime->query, &context, &provider_version.header, &fault) == FFX_API_RETURN_OK
        && provider_version.versionName != nullptr) {
      version_name = provider_version.versionName;
    }
    generation.context = context;
    generation.width = proxy.extent.width;
    generation.height = proxy.extent.height;
    generation.format = format;
    generation.hdr = hdr;
    generation.debug_flags = ReadDebugFlags();
    ResetHudLessFrames();  // frame numbers start at 1 again
    (void)QueryPerformanceFrequency(&generation.frequency);
  }

  // Attach to this swapchain; everything that belongs to one swapchain starts over.
  generation.swapchain = proxy.handle;
  generation.output_count = proxy.functions.pOutGetLastPresentCountFFXAPI;
  generation.enabled = false;
  generation.present_fresh = false;
  generation.reset_next = true;
  generation.failed = false;
  generation.failed_crash = false;
  generation.fresh_in_row = 0u;
  generation.stale_in_row = 0u;
  generation.unsubmitted_presents = 0u;
  generation.failures_in_row = 0u;
  generation.have_last_prepare = false;
  generation.summary = Window{};
  generation.status = Window{};

  // AMD's order: configure once right after creation (generation still off).
  const auto config = MakeConfig(generation, false);
  const auto configured = GuardedConfigure(runtime->configure, &generation.context, &config.header, &fault);
  if (configured != FFX_API_RETURN_OK) {
    LogEvent(reshade::log::level::error,
             "configuring frame generation returned " + DescribeResult(configured, fault)
                 + "; the game's frames are shown as rendered.");
    (void)GuardedDestroy(runtime->destroy, &generation.context, &fault);
    generation = Generation{};
    SetStatus("Not available (see ReShade.log)");
    return;
  }
  // The brightness range AMD reads the HDR10 back buffer with: the tone mapper's peak
  // (ReShade.ini [renodx-preset1] ToneMapPeakNits), given to AMD only (see
  // AmdSetHdrMetadataEXT). If the game sends its own metadata later, AMD uses that.
  g_amd_hdr_peak.store(0.f, std::memory_order_release);
  float peak_nits = 0.f;
  if (hdr && proxy.functions.pOutSetHdrMetadataEXT != nullptr) {
    peak_nits = ReadAmdHdrPeak();
    SendAmdHdrPeak(g_setup.device, proxy, peak_nits);
    g_amd_hdr_peak.store(peak_nits, std::memory_order_release);
  }

  ClearPending();
  g_generation_ready.store(true, std::memory_order_release);
  SetStatus("Waiting for gameplay frames (needs DLSS or FSR upscaling)");
  if (reused) {
    LogInfo(std::format(
        "frame generation context kept and attached to the new swapchain ({}x{}, HDR {}{}).",
        generation.width,
        generation.height,
        hdr ? "yes" : "no",
        peak_nits > 0.f ? std::format(", brightness range 0-{:.0f} nits", peak_nits) : std::string()));
  } else {
    LogInfo(std::format(
        "frame generation context created: {}x{}, format {}, HDR {}{}, version {}, debug drawing: {} "
        "(ReShade.ini [{}] Debug).",
        generation.width,
        generation.height,
        static_cast<std::uint32_t>(proxy.format),
        hdr ? "yes" : "no",
        peak_nits > 0.f ? std::format(" (brightness range 0-{:.0f} nits, for frame generation only)", peak_nits)
                        : std::string(),
        version_name,
        DescribeDebugFlags(generation.debug_flags),
        kConfigSection));
  }
}

// Before AMD's swapchain context for `swapchain` goes: generation is switched off for it
// (AMD then waits for its own work that uses the context) and the context is detached and
// kept for the next swapchain. Caller holds the runtime mutex; the caller then waits for
// all of the swapchain's presents (WaitForPresents) before destroying it.
void DetachGenerationFrom(Runtime* runtime, VkSwapchainKHR swapchain) {
  const std::lock_guard lock(g_generation_mutex);
  auto& generation = g_generation;
  if (generation.context == nullptr || generation.swapchain != swapchain) return;
  g_generation_ready.store(false, std::memory_order_release);
  DWORD fault = 0u;
  const auto config = MakeConfig(generation, false);
  const auto configured = GuardedConfigure(runtime->configure, &generation.context, &config.header, &fault);
  if (configured != FFX_API_RETURN_OK) {
    LogWarning("switching frame generation off for the old swapchain returned " + DescribeResult(configured, fault));
  }
  generation.swapchain = VK_NULL_HANDLE;
  generation.output_count = nullptr;
  generation.enabled = false;
  generation.present_fresh = false;
  ClearPending();
  SetStatus({});
  LogInfo("frame generation detached from the old swapchain (context kept).");
}

// At device destruction, after the swapchains: the context goes. Caller holds the
// runtime mutex; the GPU is idle.
void DestroyGenerationContext(Runtime* runtime) {
  const std::lock_guard lock(g_generation_mutex);
  auto& generation = g_generation;
  g_generation_ready.store(false, std::memory_order_release);
  if (generation.context == nullptr) return;
  DWORD fault = 0u;
  const auto destroyed = GuardedDestroy(runtime->destroy, &generation.context, &fault);
  if (destroyed != FFX_API_RETURN_OK) {
    LogWarning("destroying the frame generation context returned " + DescribeResult(destroyed, fault));
  }
  generation = Generation{};
  ClearPending();
  SetStatus({});
  LogInfo("frame generation context destroyed.");
}

// Picks the prepared frame for this present and configures AMD's swapchain. Caller holds
// g_generation_mutex; the present follows under the same lock.
void ConfigureForPresentLocked(Generation* generation) {
  auto& runtime = GetRuntime();
  if (!generation->record_order && !g_submit_seen.load(std::memory_order_acquire)
      && generation->unsubmitted_presents >= kSubmitFallbackPresents) {
    generation->record_order = true;
    LogEvent(reshade::log::level::warning,
             "no command buffer with a prepared frame was seen at submit; prepared frames now count "
             "as submitted once recorded.");
  }

  std::uint64_t chosen = 0u;
  std::uint32_t ready = 0u;
  bool waiting = false;  // newer prepared frames not submitted yet
  {
    const std::lock_guard lock(g_pending_mutex);
    for (const auto& frame : g_pending) {
      if (frame.id == 0u || frame.id <= generation->presented_id) continue;
      if (frame.submitted || generation->record_order) {
        ++ready;
        chosen = std::max(chosen, frame.id);
      }
    }
    for (auto& frame : g_pending) {
      if (frame.id == 0u) continue;
      if (frame.id > chosen && frame.id > generation->presented_id) {
        if (!frame.submitted && !generation->record_order) waiting = true;
        continue;
      }
      frame = {};  // configured now or older than what is on screen
    }
  }

  ++generation->summary.presents;
  ++generation->status.presents;
  const bool fresh = chosen != 0u;
  if (fresh) {
    if (generation->presented_id != 0u && chosen != generation->presented_id + 1u) {
      generation->reset_next = true;  // a prepared frame was never presented
    }
    if (ready > 1u) ++generation->summary.several;
    if (waiting) ++generation->summary.ahead;
    generation->presented_id = chosen;
    g_last_presented_frame.store(chosen, std::memory_order_relaxed);
    ++generation->fresh_in_row;
    generation->stale_in_row = 0u;
    generation->unsubmitted_presents = 0u;
    ++generation->summary.fresh;
    ++generation->status.fresh;
  } else {
    if (waiting) {
      ++generation->summary.unsubmitted;
      ++generation->unsubmitted_presents;
    }
    ++generation->stale_in_row;
    generation->fresh_in_row = 0u;
  }
  generation->present_fresh = fresh;

  TryRecoverLocked(generation);  // a pause after errors ends (Dec 8 2026)
  // Test build: one faked shortage after TestMemoryShortage seconds with generation on.
  if (const std::uint32_t test_seconds = TestMemoryShortageSeconds(); test_seconds != 0u && !g_test_shortage_done) {
    const auto now = std::chrono::steady_clock::now();
    if (!generation->enabled) {
      g_test_on_since = {};
    } else if (g_test_on_since == std::chrono::steady_clock::time_point{}) {
      g_test_on_since = now;
    } else if (now - g_test_on_since >= std::chrono::seconds(test_seconds)) {
      g_test_shortage_done = true;
      MarkFailedLocked(generation, false);
      LogEvent(reshade::log::level::error,
               "test: faked video memory shortage" + RetryText(*generation) + ".");
    }
  }
  bool enable = generation->enabled;
  if (generation->failed) {
    enable = false;
  } else if (!generation->enabled && generation->fresh_in_row >= kEnableAfterFreshFrames) {
    enable = true;
  } else if (generation->enabled && generation->stale_in_row >= kPauseAfterStalePresents) {
    enable = false;
  }

  DWORD fault = 0u;
  const FfxApiResource hud_less =
      enable && fresh ? HudLessForPresentLocked(generation->presented_id, *generation) : FfxApiResource{};
  const auto config = MakeConfig(*generation, enable, hud_less);
  const auto configured = GuardedConfigure(runtime.configure, &generation->context, &config.header, &fault);
  if (configured != FFX_API_RETURN_OK) {
    MarkFailedLocked(generation, configured == kSehFault);
    generation->present_fresh = false;
    LogEvent(reshade::log::level::error,
             "configuring frame generation for a present returned " + DescribeResult(configured, fault)
                 + RetryText(*generation) + ".");
    if (generation->enabled) {
      const auto off = MakeConfig(*generation, false);
      if (GuardedConfigure(runtime.configure, &generation->context, &off.header, &fault) == FFX_API_RETURN_OK) {
        generation->enabled = false;
      }
    }
    return;
  }
  if (enable != generation->enabled) {
    generation->enabled = enable;
    LogEvent(reshade::log::level::info,
             enable ? std::format("frame generation on (frame {}).", generation->presented_id)
                    : (generation->failed
                           ? std::string("frame generation off after an error.")
                           : std::format("frame generation paused: no new rendered frame for {} "
                                         "presents (menu, video or loading screen).",
                                         kPauseAfterStalePresents)));
  }
}

// After the present: frame rates for the overlay (every second) and a log summary
// (every 10 s). Caller holds g_generation_mutex.
void UpdateWindowsLocked(Generation* generation) {
  const auto now = std::chrono::steady_clock::now();
  const std::uint64_t output =
      generation->output_count != nullptr ? generation->output_count(generation->swapchain) : 0u;
  const auto restart = [&](Window* window) {
    *window = Window{};
    window->start = now;
    window->started = true;
    window->output_start = output;
  };
  if (!generation->status.started) restart(&generation->status);
  if (!generation->summary.started) restart(&generation->summary);

  const auto status_elapsed = now - generation->status.start;
  if (status_elapsed >= kStatusInterval) {
    const double seconds = std::chrono::duration<double>(status_elapsed).count();
    const auto& window = generation->status;
    const double rendered = window.presents / seconds;
    const double shown = static_cast<double>(output - window.output_start) / seconds;
    std::string text;
    if (generation->failed) {
      text = generation->failed_crash ? "Off after an error (see ReShade.log)"
                                      : "Paused after an error; tries again when video memory allows (see ReShade.log)";
    } else if (generation->enabled) {
      text = std::format("On: {:.0f} fps rendered, {:.0f} fps shown", rendered, shown);
    } else {
      text = std::format("Waiting for gameplay frames (needs DLSS or FSR upscaling), {:.0f} fps", rendered);
    }
    if (generation->debug_flags != 0u && !generation->failed) {
      text += " - debug: " + DescribeDebugFlags(generation->debug_flags);
    }
    SetStatus(std::move(text));
    restart(&generation->status);
    CheckMemoryUse();
  }

  const auto summary_elapsed = now - generation->summary.start;
  if (summary_elapsed >= kSummaryInterval) {
    const std::uint32_t line = g_summary_lines.fetch_add(1u, std::memory_order_relaxed);
    if (line < kMaxSummaryLines) {
      const double seconds = std::chrono::duration<double>(summary_elapsed).count();
      const auto& window = generation->summary;
      LogInfo(std::format(
          "last {:.1f} s: {} game presents ({:.1f}/s), {} shown ({:.1f}/s); generation {}; new "
          "rendered frames at {} presents, {} generated, {} presents without a new frame while "
          "on (shown twice); {} prepare steps; next frame already prepared at {} presents, more than one new "
          "frame at {}, prepared but not yet submitted at {}{}; {}.",
          seconds,
          window.presents,
          window.presents / seconds,
          output - window.output_start,
          static_cast<double>(output - window.output_start) / seconds,
          generation->failed ? "off after an error" : (generation->enabled ? "on" : "paused"),
          window.fresh,
          window.generated,
          window.skipped,
          window.prepared,
          window.ahead,
          window.several,
          window.unsubmitted,
          generation->record_order ? " (prepared frames counted at recording)" : "",
          DescribeMemoryUse(QueryMemoryUse())));
      if (const std::uint32_t uses = g_game_present_queue_window.exchange(0u, std::memory_order_relaxed);
          uses > 0u) {
        LogInfo(std::format("last {:.1f} s: the game used AMD's present queue {} times (taking turns).", seconds, uses));
      }
      LogInfo(std::format(
          "last {:.1f} s: the game's camera given with {} of {} prepare steps ({} of them the previous frame's).",
          seconds, window.camera, window.prepared, window.camera_stale));
      LogHudLessSummary(seconds, "AMD");
      if (line + 1u == kMaxSummaryLines) LogInfo("further frame generation summaries are not logged.");
    }
    restart(&generation->summary);
  }
}

// FFX's resource state for an image layout. Layouts FFX cannot express are changed to
// SHADER_READ_ONLY_OPTIMAL around the prepare step and back, as for the FSR upscaler.
struct LayoutChange {
  VkImage image = VK_NULL_HANDLE;
  VkImageSubresourceRange range = {};
  VkImageLayout original = VK_IMAGE_LAYOUT_UNDEFINED;
};

bool IsDepthStencilFormat(VkFormat format) {
  return format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT
         || format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

std::uint32_t ResolveReadState(
    const FrameImage& image, std::array<LayoutChange, 2u>* changes, std::size_t* change_count) {
  if (image.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) return FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ;
  if (image.layout == VK_IMAGE_LAYOUT_GENERAL) return FFX_API_RESOURCE_STATE_UNORDERED_ACCESS;
  VkImageSubresourceRange range = image.range;
  if (IsDepthStencilFormat(image.format)) {
    // Without separateDepthStencilLayouts both aspects change together.
    range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
  }
  (*changes)[(*change_count)++] = {image.image, range, image.layout};
  return FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ;
}

void RecordLayoutChanges(
    VkCommandBuffer command_buffer, const std::array<LayoutChange, 2u>& changes, std::size_t count, bool back) {
  if (count == 0u || g_next_cmd_pipeline_barrier == nullptr) return;
  std::array<VkImageMemoryBarrier, 2u> barriers = {};
  for (std::size_t i = 0u; i < count; ++i) {
    barriers[i] = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = back ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : changes[i].original,
        .newLayout = back ? changes[i].original : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = changes[i].image,
        .subresourceRange = changes[i].range,
    };
  }
  g_next_cmd_pipeline_barrier(
      command_buffer,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      0u,
      0u,
      nullptr,
      0u,
      nullptr,
      static_cast<std::uint32_t>(count),
      barriers.data());
}

FfxApiResource MakeReadResource(const FrameImage& image, std::uint32_t state) {
  FfxApiResourceDescription description = {};
  description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
  description.format = ffxApiGetSurfaceFormatVK(image.format);
  description.width = image.width;
  description.height = image.height;
  description.depth = 1u;
  description.mipCount = 1u;
  description.flags = FFX_API_RESOURCE_FLAGS_NONE;
  description.usage = FFX_API_RESOURCE_USAGE_READ_ONLY;
  if (ffxApiIsDepthFormat(image.format)) description.usage |= FFX_API_RESOURCE_USAGE_DEPTHTARGET;
  if (ffxApiIsStencilFormat(image.format)) description.usage |= FFX_API_RESOURCE_USAGE_STENCILTARGET;
  return ffxApiGetResourceVK(reinterpret_cast<void*>(image.image), description, state);
}

// ---- Bottom-up inputs ----------------------------------------------------------------------
// Detroit stores its render targets bottom-up (row 0 is the bottom of the view; only the
// final image is flipped for display). The upscaler never notices, as everything it reads
// and writes is flipped the same way, but frame generation matches depth and motion
// vectors against the top-down back buffer. So each prepared frame first runs a small
// compute pass (shaders/detroit_fg_flip.comp.vk.glsl) that copies the render area of both
// upside down into private images, and the vertical motion and jitter change sign.
// Everything here is created below ReShade, on first use, with g_generation_mutex held,
// and lives until the device goes (images are replaced when the render size changes).

constexpr std::uint64_t kRetireAfterFrames = 16u;  // prepared frames before an old copy is freed

struct FlipImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

struct RetiredFlip {
  FlipImage depth;
  FlipImage motion;
  std::uint64_t free_after = 0u;  // frame id
};

struct Flip {
  bool init_attempted = false;
  bool available = false;
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_view = nullptr;
  PFN_vkDestroyImageView destroy_view = nullptr;
  PFN_vkCreateSampler create_sampler = nullptr;
  PFN_vkDestroySampler destroy_sampler = nullptr;
  PFN_vkCreateDescriptorSetLayout create_set_layout = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
  PFN_vkCreateShaderModule create_shader = nullptr;
  PFN_vkDestroyShaderModule destroy_shader = nullptr;
  PFN_vkCreateComputePipelines create_pipelines = nullptr;
  PFN_vkDestroyPipeline destroy_pipeline = nullptr;
  PFN_vkCmdBindPipeline bind_pipeline = nullptr;
  PFN_vkCmdPushDescriptorSetKHR push_descriptors = nullptr;
  PFN_vkCmdPushConstants push_constants = nullptr;
  PFN_vkCmdDispatch dispatch = nullptr;
  PFN_vkDeviceWaitIdle wait_idle = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  FlipImage depth;
  FlipImage motion;
  std::vector<RetiredFlip> retired;
  bool logged_layout = false;
};

Flip g_flip;  // guarded by g_generation_mutex

template <typename T>
bool LoadDeviceFunction(const char* name, T* out) {
  *out = reinterpret_cast<T>(g_amd_get_device_proc_addr(g_setup.device, name));
  return *out != nullptr;
}

void DestroyFlipImage(FlipImage* image) {
  auto& flip = g_flip;
  if (image->view != VK_NULL_HANDLE) flip.destroy_view(g_setup.device, image->view, nullptr);
  if (image->image != VK_NULL_HANDLE) flip.destroy_image(g_setup.device, image->image, nullptr);
  if (image->memory != VK_NULL_HANDLE) flip.free_memory(g_setup.device, image->memory, nullptr);
  *image = {};
}

bool CreateFlipImage(VkFormat format, std::uint32_t width, std::uint32_t height, FlipImage* out) {
  auto& flip = g_flip;
  const VkDevice device = g_setup.device;
  VkImageCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = format;
  info.extent = {width, height, 1u};
  info.mipLevels = 1u;
  info.arrayLayers = 1u;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  FlipImage image;
  if (flip.create_image(device, &info, nullptr, &image.image) != VK_SUCCESS) return false;
  VkMemoryRequirements requirements = {};
  flip.image_requirements(device, image.image, &requirements);
  std::uint32_t type = UINT32_MAX;
  for (std::uint32_t i = 0u; i < flip.memory_properties.memoryTypeCount; ++i) {
    if ((requirements.memoryTypeBits & (1u << i)) != 0u
        && (flip.memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
      type = i;
      break;
    }
  }
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = type;
  if (type == UINT32_MAX || flip.allocate_memory(device, &allocate, nullptr, &image.memory) != VK_SUCCESS
      || flip.bind_image_memory(device, image.image, image.memory, 0u) != VK_SUCCESS) {
    DestroyFlipImage(&image);
    return false;
  }
  VkImageViewCreateInfo view = {};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = image.image;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = format;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  if (flip.create_view(device, &view, nullptr, &image.view) != VK_SUCCESS) {
    DestroyFlipImage(&image);
    return false;
  }
  *out = image;
  return true;
}

// The pipeline and its layout, once. Caller holds g_generation_mutex.
bool InitFlipLocked() {
  auto& flip = g_flip;
  if (flip.init_attempted) return flip.available;
  flip.init_attempted = true;
  const VkDevice device = g_setup.device;
  bool loaded = g_amd_get_device_proc_addr != nullptr
                && LoadDeviceFunction("vkCreateImage", &flip.create_image)
                && LoadDeviceFunction("vkDestroyImage", &flip.destroy_image)
                && LoadDeviceFunction("vkGetImageMemoryRequirements", &flip.image_requirements)
                && LoadDeviceFunction("vkAllocateMemory", &flip.allocate_memory)
                && LoadDeviceFunction("vkFreeMemory", &flip.free_memory)
                && LoadDeviceFunction("vkBindImageMemory", &flip.bind_image_memory)
                && LoadDeviceFunction("vkCreateImageView", &flip.create_view)
                && LoadDeviceFunction("vkDestroyImageView", &flip.destroy_view)
                && LoadDeviceFunction("vkCreateSampler", &flip.create_sampler)
                && LoadDeviceFunction("vkDestroySampler", &flip.destroy_sampler)
                && LoadDeviceFunction("vkCreateDescriptorSetLayout", &flip.create_set_layout)
                && LoadDeviceFunction("vkDestroyDescriptorSetLayout", &flip.destroy_set_layout)
                && LoadDeviceFunction("vkCreatePipelineLayout", &flip.create_pipeline_layout)
                && LoadDeviceFunction("vkDestroyPipelineLayout", &flip.destroy_pipeline_layout)
                && LoadDeviceFunction("vkCreateShaderModule", &flip.create_shader)
                && LoadDeviceFunction("vkDestroyShaderModule", &flip.destroy_shader)
                && LoadDeviceFunction("vkCreateComputePipelines", &flip.create_pipelines)
                && LoadDeviceFunction("vkDestroyPipeline", &flip.destroy_pipeline)
                && LoadDeviceFunction("vkCmdBindPipeline", &flip.bind_pipeline)
                && LoadDeviceFunction("vkCmdPushDescriptorSetKHR", &flip.push_descriptors)
                && LoadDeviceFunction("vkCmdPushConstants", &flip.push_constants)
                && LoadDeviceFunction("vkCmdDispatch", &flip.dispatch)
                && LoadDeviceFunction("vkDeviceWaitIdle", &flip.wait_idle);
  const auto memory_properties =
      g_setup.get_instance_proc_addr != nullptr
          ? reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceMemoryProperties"))
          : nullptr;
  if (!loaded || memory_properties == nullptr) {
    LogEvent(reshade::log::level::error,
             "the Vulkan functions for flipping the game's depth and motion vectors are missing "
             "(push descriptors?); frame generation stays off.");
    return false;
  }
  memory_properties(g_setup.physical_device, &flip.memory_properties);

  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_NEAREST;
  sampler.minFilter = VK_FILTER_NEAREST;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.maxLod = 0.f;
  if (flip.create_sampler(device, &sampler, nullptr, &flip.sampler) != VK_SUCCESS) return false;

  const std::array<VkSampler, 1u> immutable = {flip.sampler};
  const std::array<VkDescriptorSetLayoutBinding, 4u> bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, immutable.data()},
      {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, immutable.data()},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  VkDescriptorSetLayoutCreateInfo set_layout = {};
  set_layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  set_layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_layout.pBindings = bindings.data();
  if (flip.create_set_layout(device, &set_layout, nullptr, &flip.set_layout) != VK_SUCCESS) return false;

  const VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, 2u * sizeof(std::int32_t)};
  VkPipelineLayoutCreateInfo pipeline_layout = {};
  pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout.setLayoutCount = 1u;
  pipeline_layout.pSetLayouts = &flip.set_layout;
  pipeline_layout.pushConstantRangeCount = 1u;
  pipeline_layout.pPushConstantRanges = &range;
  if (flip.create_pipeline_layout(device, &pipeline_layout, nullptr, &flip.pipeline_layout) != VK_SUCCESS) {
    return false;
  }

  const auto spirv = adapter_shaders::GetFrameGenerationFlipSpirv();
  VkShaderModuleCreateInfo module_info = {};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = spirv.size_bytes();
  module_info.pCode = spirv.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (flip.create_shader(device, &module_info, nullptr, &module) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo pipeline = {};
  pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline.stage.module = module;
  pipeline.stage.pName = "main";
  pipeline.layout = flip.pipeline_layout;
  const VkResult created = flip.create_pipelines(
      device, pipeline_disk_cache::Get(device, g_amd_get_device_proc_addr), 1u, &pipeline, nullptr, &flip.pipeline);
  if (created == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
  flip.destroy_shader(device, module, nullptr);
  if (created != VK_SUCCESS) return false;
  flip.available = true;
  return true;
}

// Images at the render size; an old pair is freed kRetireAfterFrames frames later.
bool EnsureFlipImagesLocked(std::uint32_t width, std::uint32_t height, std::uint64_t frame_id) {
  auto& flip = g_flip;
  for (auto it = flip.retired.begin(); it != flip.retired.end();) {
    if (it->free_after > frame_id) {
      ++it;
      continue;
    }
    DestroyFlipImage(&it->depth);
    DestroyFlipImage(&it->motion);
    it = flip.retired.erase(it);
  }
  if (flip.width == width && flip.height == height && flip.depth.image != VK_NULL_HANDLE) return true;
  if (flip.depth.image != VK_NULL_HANDLE || flip.motion.image != VK_NULL_HANDLE) {
    flip.retired.push_back({flip.depth, flip.motion, frame_id + kRetireAfterFrames});
    flip.depth = {};
    flip.motion = {};
  }
  flip.width = 0u;
  flip.height = 0u;
  if (!CreateFlipImage(VK_FORMAT_R32_SFLOAT, width, height, &flip.depth)
      || !CreateFlipImage(VK_FORMAT_R16G16B16A16_SFLOAT, width, height, &flip.motion)) {
    DestroyFlipImage(&flip.depth);
    DestroyFlipImage(&flip.motion);
    LogEvent(reshade::log::level::error,
             std::format("could not create the {}x{} images for flipped depth and motion vectors.", width, height));
    return false;
  }
  flip.width = width;
  flip.height = height;
  LogInfo(std::format("depth and motion vectors are flipped top-down for frame generation ({}x{}).", width, height));
  return true;
}

bool IsSampledLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || layout == VK_IMAGE_LAYOUT_GENERAL
         || layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
         || layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
}

// Records the flip into the game's command buffer. Caller holds g_generation_mutex.
bool RecordFlipLocked(const FrameInputs& inputs, std::uint64_t frame_id) {
  auto& flip = g_flip;
  if (!InitFlipLocked()) return false;
  if (inputs.depth.view == VK_NULL_HANDLE || inputs.motion_vectors.view == VK_NULL_HANDLE
      || !IsSampledLayout(inputs.depth.layout) || !IsSampledLayout(inputs.motion_vectors.layout)) {
    if (!flip.logged_layout) {
      flip.logged_layout = true;
      LogEvent(reshade::log::level::warning,
               std::format("a frame was skipped: depth (layout {}) or motion vectors (layout {}) cannot be "
                           "read here.",
                           static_cast<std::int32_t>(inputs.depth.layout),
                           static_cast<std::int32_t>(inputs.motion_vectors.layout)));
    }
    return false;
  }
  if (!EnsureFlipImagesLocked(inputs.render_width, inputs.render_height, frame_id)) return false;

  const VkCommandBuffer command_buffer = inputs.command_buffer;
  const auto barrier = [](VkImage image, VkAccessFlags from_access, VkAccessFlags to_access,
                          VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier entry = {};
    entry.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    entry.srcAccessMask = from_access;
    entry.dstAccessMask = to_access;
    entry.oldLayout = from;
    entry.newLayout = to;
    entry.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    entry.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    entry.image = image;
    entry.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    return entry;
  };
  // The previous contents are not needed; the previous frame's reads finish first.
  const std::array<VkImageMemoryBarrier, 2u> to_write = {
      barrier(flip.depth.image, 0u, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
      barrier(flip.motion.image, 0u, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
  };
  g_next_cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
      nullptr, 0u, nullptr, static_cast<std::uint32_t>(to_write.size()), to_write.data());

  flip.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, flip.pipeline);
  const VkDescriptorImageInfo depth_in = {VK_NULL_HANDLE, inputs.depth.view, inputs.depth.layout};
  const VkDescriptorImageInfo motion_in = {VK_NULL_HANDLE, inputs.motion_vectors.view, inputs.motion_vectors.layout};
  const VkDescriptorImageInfo depth_out = {VK_NULL_HANDLE, flip.depth.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo motion_out = {VK_NULL_HANDLE, flip.motion.view, VK_IMAGE_LAYOUT_GENERAL};
  const auto write = [](std::uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo* info) {
    VkWriteDescriptorSet entry = {};
    entry.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    entry.dstBinding = binding;
    entry.descriptorCount = 1u;
    entry.descriptorType = type;
    entry.pImageInfo = info;
    return entry;
  };
  const std::array<VkWriteDescriptorSet, 4u> writes = {
      write(0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depth_in),
      write(1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motion_in),
      write(2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &depth_out),
      write(3u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &motion_out),
  };
  flip.push_descriptors(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, flip.pipeline_layout, 0u,
      static_cast<std::uint32_t>(writes.size()), writes.data());
  const std::array<std::int32_t, 2u> size = {
      static_cast<std::int32_t>(inputs.render_width), static_cast<std::int32_t>(inputs.render_height)};
  flip.push_constants(
      command_buffer, flip.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
      static_cast<std::uint32_t>(sizeof(size)), size.data());
  flip.dispatch(command_buffer, (inputs.render_width + 7u) / 8u, (inputs.render_height + 7u) / 8u, 1u);

  const std::array<VkImageMemoryBarrier, 2u> to_read = {
      barrier(flip.depth.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
      barrier(flip.motion.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
  };
  g_next_cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 0u,
      nullptr, 0u, nullptr, static_cast<std::uint32_t>(to_read.size()), to_read.data());
  return true;
}

// The flipped copies as AMD reads them (top-down, in SHADER_READ_ONLY_OPTIMAL).
FrameImage FlippedImage(const FlipImage& image, VkFormat format) {
  FrameImage result;
  result.image = image.image;
  result.view = image.view;
  result.format = format;
  result.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  result.range = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
  result.width = g_flip.width;
  result.height = g_flip.height;
  return result;
}

// At device destruction. Caller holds g_generation_mutex.
void DestroyFlipLocked() {
  auto& flip = g_flip;
  if (!flip.init_attempted) return;
  const VkDevice device = g_setup.device;
  if (flip.wait_idle != nullptr) (void)flip.wait_idle(device);
  if (flip.destroy_image != nullptr) {
    for (auto& retired : flip.retired) {
      DestroyFlipImage(&retired.depth);
      DestroyFlipImage(&retired.motion);
    }
    DestroyFlipImage(&flip.depth);
    DestroyFlipImage(&flip.motion);
  }
  if (flip.pipeline != VK_NULL_HANDLE) flip.destroy_pipeline(device, flip.pipeline, nullptr);
  if (flip.pipeline_layout != VK_NULL_HANDLE) flip.destroy_pipeline_layout(device, flip.pipeline_layout, nullptr);
  if (flip.set_layout != VK_NULL_HANDLE) flip.destroy_set_layout(device, flip.set_layout, nullptr);
  if (flip.sampler != VK_NULL_HANDLE) flip.destroy_sampler(device, flip.sampler, nullptr);
  g_flip = Flip{};
}

// ---- NVIDIA DLSS frame generation: per-frame inputs and frame ids ---------------------------
// With NVIDIA DLSS (step 4), every upscaled frame gets a frame id, Streamline's constants and
// the flipped depth and motion vector copies as tags (RecordFrameForStreamline, on the
// recording thread). At each present through Streamline, the newest of those frames whose
// command buffer the game has submitted is the one shown (as AMD's frames are picked); a
// present without one gets an id of its own. PC Latency markers carry these ids, so the
// present markers, the constants and the tags agree. Ids only go up.
struct StreamlineFrames {
  // Under g_pending_mutex:
  std::uint64_t next_id = 1u;
  std::uint64_t presented_id = 0u;
  bool reset_next = true;  // the next frame starts over (first frame, new swapchain, skipped frames)
  std::uint64_t last_reset_id = 0u;  // the newest frame whose constants started over
  std::uint32_t render_width = 0u;   // of the newest recorded frame
  std::uint32_t render_height = 0u;
  // Under g_generation_mutex (the recording thread):
  LARGE_INTEGER frequency = {};
  LARGE_INTEGER last_record = {};
  bool have_last_record = false;
  // The present thread's 10 s window:
  std::chrono::steady_clock::time_point window_start = {};
  bool window_started = false;
  std::uint32_t presents = 0u;
  std::uint32_t fresh = 0u;
  std::uint32_t stale = 0u;
  std::uint32_t ahead = 0u;
  std::uint32_t several = 0u;
  std::uint32_t late = 0u;
  std::uint32_t unsubmitted_presents = 0u;
};
StreamlineFrames g_sl_frames;
std::atomic<std::uint32_t> g_sl_recorded_window{0u};
std::atomic<std::uint32_t> g_sl_input_failures_window{0u};
std::atomic<bool> g_sl_record_order{false};  // no submits seen: recorded frames count as submitted
// The frame Reflex started after the last present (its SimulationStart), and whether the
// game's first submit for it (SimulationEnd, RenderSubmitStart) is still to come.
std::atomic<std::uint64_t> g_sl_simulation_id{0u};
std::atomic<bool> g_sl_frame_started{false};

bool StreamlineInputsReady() {
  return g_device_ready.load(std::memory_order_acquire) && g_setup.streamline
         && g_sl_swapchain_count.load(std::memory_order_acquire) != 0u && fg_streamline::InputsActive();
}

// A swapchain was made through Streamline: Reflex on, generation off, and the next frame
// starts over.
void OnStreamlineSwapchainCreated(const fg_streamline::SwapchainInfo& info) {
  fg_streamline::OnSwapchainCreated(info);
  const std::lock_guard lock(g_pending_mutex);
  g_sl_frames.reset_next = true;
}

// One upscaled frame for Streamline: the flipped copies (as for AMD), then its constants
// and tags. Called from RecordFrame on the recording thread.
void RecordFrameForStreamline(const FrameInputs& inputs) {
  auto& frames = g_sl_frames;
  std::uint64_t id = 0u;
  // The frame that may switch generation on starts over (see fg_streamline).
  bool reset = inputs.reset || fg_streamline::WantsResetForNextFrame();
  fg_streamline::TagImage depth;
  fg_streamline::TagImage motion;
  {
    const std::lock_guard lock(g_generation_mutex);
    if (g_next_cmd_pipeline_barrier == nullptr) return;
    LARGE_INTEGER now = {};
    if (frames.frequency.QuadPart == 0) (void)QueryPerformanceFrequency(&frames.frequency);
    if (frames.frequency.QuadPart != 0 && QueryPerformanceCounter(&now) != FALSE) {
      if (frames.have_last_record) {
        const double gap_ms = static_cast<double>(now.QuadPart - frames.last_record.QuadPart) * 1000.0
                              / static_cast<double>(frames.frequency.QuadPart);
        if (gap_ms > 200.0) reset = true;  // a long gap starts over, as for AMD
      }
      frames.last_record = now;
      frames.have_last_record = true;
    }
    {
      const std::lock_guard pending_lock(g_pending_mutex);
      id = frames.next_id++;
      if (frames.reset_next) {
        reset = true;
        frames.reset_next = false;
      }
      if (reset) frames.last_reset_id = id;
      // The HUD-less copy built later in this frame takes this id (as AMD's frame number).
      g_last_prepared_frame.store(id, std::memory_order_release);
      frames.render_width = inputs.render_width;
      frames.render_height = inputs.render_height;
    }
    if (!RecordFlipLocked(inputs, id)) return;
    const auto tag = [](const FlipImage& image, VkFormat format) {
      fg_streamline::TagImage result;
      result.image = image.image;
      result.view = image.view;
      result.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      result.width = g_flip.width;
      result.height = g_flip.height;
      result.format = format;
      result.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      result.flags = 0u;
      return result;
    };
    depth = tag(g_flip.depth, VK_FORMAT_R32_SFLOAT);
    motion = tag(g_flip.motion, VK_FORMAT_R16G16B16A16_SFLOAT);
  }

  // The copies are top-down: vertical motion and jitter change sign (as for AMD), and
  // Streamline wants the motion vectors scaled to -1..1.
  fg_streamline::FrameCamera camera;
  camera.jitter_x = inputs.jitter_x;
  camera.jitter_y = -inputs.jitter_y;
  camera.motion_vector_scale_x = inputs.motion_vector_scale_x / static_cast<float>(inputs.render_width);
  camera.motion_vector_scale_y = -inputs.motion_vector_scale_y / static_cast<float>(inputs.render_height);
  camera.camera_near = inputs.camera_near;
  camera.camera_far = inputs.camera_far;
  camera.fov_vertical = inputs.fov_vertical;
  camera.aspect = static_cast<float>(inputs.render_width) / static_cast<float>(inputs.render_height);
  camera.tan_half_fov_x = inputs.tan_half_fov_x;
  camera.tan_half_fov_y = inputs.tan_half_fov_y;
  camera.depth_c = inputs.depth_c;
  camera.reset = reset;
  camera.motion_vectors_jittered = inputs.motion_vectors_jittered;
  // The game's matrices (step 4d): Streamline gets the camera's real motion between frames.
  camera.matrices = inputs.camera;
  if (!fg_streamline::SetFrameInputs(id, camera, depth, motion, inputs.command_buffer)) {
    g_sl_input_failures_window.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  g_sl_recorded_window.fetch_add(1u, std::memory_order_relaxed);
  const std::lock_guard pending_lock(g_pending_mutex);
  g_pending[g_pending_next] = {inputs.command_buffer, id, false};
  g_pending_next = (g_pending_next + 1u) % g_pending.size();
}

// At a present through Streamline: the frame it shows. The newest frame whose command
// buffer was submitted, else (menus, loading) a new id of its own.
struct StreamlinePick {
  std::uint64_t id = 0u;
  bool fresh = false;        // a rendered frame with inputs
  bool reset = false;        // its constants started over
  std::uint32_t render_width = 0u;
  std::uint32_t render_height = 0u;
};

StreamlinePick PickStreamlineFrame() {
  auto& frames = g_sl_frames;
  std::uint64_t chosen = 0u;
  std::uint32_t ready = 0u;
  std::uint32_t late = 0u;
  bool waiting = false;
  bool fresh = false;
  StreamlinePick pick;
  const bool record_order = g_sl_record_order.load(std::memory_order_acquire);
  {
    const std::lock_guard lock(g_pending_mutex);
    for (auto& frame : g_pending) {
      if (frame.id == 0u) continue;
      if (frame.id <= frames.presented_id) {  // too late: a newer one is already on screen
        ++late;
        frame = {};
        continue;
      }
      if (frame.submitted || record_order) {
        ++ready;
        chosen = std::max(chosen, frame.id);
      }
    }
    for (auto& frame : g_pending) {
      if (frame.id == 0u) continue;
      if (frame.id > chosen) {
        if (!frame.submitted && !record_order) waiting = true;
        continue;
      }
      frame = {};  // shown now, or older than what is shown (skipped)
    }
    fresh = chosen != 0u;
    if (!fresh) chosen = frames.next_id++;
    if (ready > 1u) frames.reset_next = true;  // frames were skipped
    frames.presented_id = chosen;
    pick.id = chosen;
    pick.fresh = fresh;
    pick.reset = fresh && chosen == frames.last_reset_id;
    pick.render_width = frames.render_width;
    pick.render_height = frames.render_height;
  }
  ++frames.presents;
  if (fresh) {
    ++frames.fresh;
    frames.unsubmitted_presents = 0u;
  } else {
    ++frames.stale;
    if (waiting) ++frames.unsubmitted_presents;
  }
  if (waiting) ++frames.ahead;
  if (ready > 1u) ++frames.several;
  frames.late += late;
  if (!record_order && !g_submit_seen.load(std::memory_order_acquire) && frames.unsubmitted_presents >= 30u) {
    g_sl_record_order.store(true, std::memory_order_release);
    LogEvent(reshade::log::level::warning,
             "NVIDIA DLSS: no command buffer with a recorded frame was seen at submit; recorded frames now count as "
             "submitted.");
  }
  return pick;
}

// The next frame's id (Reflex's sleep and SimulationStart).
std::uint64_t PeekStreamlineNextId() {
  const std::lock_guard lock(g_pending_mutex);
  return g_sl_frames.next_id;
}

// The present thread's 10 s summary of the frames shown.
void LogStreamlineFrames() {
  auto& frames = g_sl_frames;
  const auto now = std::chrono::steady_clock::now();
  if (!frames.window_started) {
    frames.window_started = true;
    frames.window_start = now;
    return;
  }
  const double seconds = std::chrono::duration<double>(now - frames.window_start).count();
  if (seconds < 10.0) return;
  LogInfo(std::format(
      "NVIDIA DLSS: last {:.1f} s: {} presents through Streamline, {} with a new frame, {} without one; next frame "
      "already recorded at {} presents, several new frames at {}, {} late frame(s) dropped; {} frames given inputs, "
      "{} input failure(s).",
      seconds,
      frames.presents,
      frames.fresh,
      frames.stale,
      frames.ahead,
      frames.several,
      frames.late,
      g_sl_recorded_window.exchange(0u, std::memory_order_relaxed),
      g_sl_input_failures_window.exchange(0u, std::memory_order_relaxed)));
  LogHudLessSummary(seconds, "DLSS-G");
  frames.window_start = now;
  frames.presents = 0u;
  frames.fresh = 0u;
  frames.stale = 0u;
  frames.ahead = 0u;
  frames.several = 0u;
  frames.late = 0u;
}

// ---- HUD-less copy -------------------------------------------------------------------------
// AMD interpolates whatever it is given, the UI included, so subtitles, button prompts and
// menus smear in generated frames. Given HUDLessColor (the frame without the UI, in the back
// buffer's format and encoding), AMD interpolates that instead and puts the real frame's
// pixels back wherever the two differ (ffx_frameinterpolation_inpainting.h).
//
// How Detroit ends a frame: the core add-on's scene pass (a compute pass, which reports
// itself through OnHdrPass) tone-maps the scene into a shared RGBA16F image the size of the
// screen; Scaleform then draws the UI into that image in one or more render passes; one
// final render pass (with or without CAS) encodes it to PQ into the back buffer. So:
//   1. Right before the first render pass that draws over that image after the scene pass
//      (the UI), the image is copied (shaders/detroit_fg_hudless_snapshot.comp.vk.glsl).
//   2. Right after the render pass that writes the back buffer, the back buffer is copied
//      into one of two private images, and each pixel where the shared image changed while
//      the UI was drawn gets the scene from step 1 instead, encoded like the final pass
//      (shaders/detroit_fg_hudless_patch.comp.vk.glsl). Every other pixel is the screen
//      image bit for bit, which AMD reads as "no UI here".
// Both steps are recorded into the game's command buffer, below ReShade. The copies are
// double-buffered by frame number; a present whose frame did not get both steps gives AMD
// no copy (as before). The views, framebuffers and render passes needed to recognise these
// passes are tracked here; this layer only exists with FrameGeneration on.

constexpr VkFormat kSharedHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr std::size_t kHudSlots = 2u;     // HUD-less copies, by frame number
constexpr std::size_t kStatsSlots = 8u;   // settings and statistics, by frame number
constexpr VkDeviceSize kStatsSlotSize = 512u;
constexpr std::size_t kStatsSlotWords = static_cast<std::size_t>(kStatsSlotSize / sizeof(std::uint32_t));
constexpr std::size_t kStatsWords = 96u;  // used words per slot (see the patch shader)
constexpr std::size_t kProbeWords = 72u;  // 9 probe pixels x 8 words, from word 24
constexpr std::uint64_t kStatsEvery = 4u;  // frames with statistics (the rest skip them)
constexpr std::uint64_t kStatsDelay = 4u;  // frames before a slot is read back
constexpr std::uint64_t kOrientationCheckEvery = 30u;  // copies built between checks
constexpr std::uint32_t kMinCheckedPixels = 2000u;
constexpr std::uint32_t kMaxHudLines = 24u;
constexpr VkImageSubresourceRange kHudColorRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

std::atomic<std::uint32_t> g_hud_lines{0u};

// The copy is made while frame generation runs: AMD's, or NVIDIA's with its inputs going to
// Streamline.
bool HudReady() {
  return g_generation_ready.load(std::memory_order_acquire) || (g_setup.streamline && StreamlineInputsReady());
}

void LogHud(reshade::log::level level, std::string_view message) {
  const std::uint32_t line = g_hud_lines.fetch_add(1u, std::memory_order_relaxed);
  if (line < kMaxHudLines) Log(level, std::string("HUD-less copy: ") + std::string(message));
  if (line + 1u == kMaxHudLines) {
    LogInfo("HUD-less copy: further messages are not logged (the 10 s summaries continue).");
  }
}

std::uint64_t HandleBits(VkImage image) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(image));
}

bool IsReadableLayout(VkImageLayout layout) {
  return layout == VK_IMAGE_LAYOUT_GENERAL || layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

// -- The game's views, framebuffers and render passes (below ReShade) --

struct TrackedView {
  VkImage image = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageSubresourceRange range = {};
  VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D;  // the shaders read plain 2D views only
};

struct TrackedFramebuffer {
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  std::vector<VkImageView> views;
};

struct TrackedAttachment {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool color = false;
};

struct BackBufferImage {
  VkSwapchainKHR swapchain = VK_NULL_HANDLE;
  VkImage image = VK_NULL_HANDLE;
  VkImageUsageFlags view_usage = 0u;  // Proxy::view_usage
};

std::shared_mutex g_track_mutex;  // never held while taking g_hud_mutex
std::unordered_map<VkImageView, TrackedView> g_tracked_views;  // RGBA16F and back buffer views
std::unordered_map<VkFramebuffer, TrackedFramebuffer> g_tracked_framebuffers;  // with such a view
std::unordered_map<VkRenderPass, std::vector<TrackedAttachment>> g_tracked_render_passes;
std::vector<BackBufferImage> g_back_buffers;  // AMD's stand-in images the game draws into
VkFormat g_back_buffer_format = VK_FORMAT_UNDEFINED;
VkExtent2D g_back_buffer_extent = {};

bool IsBackBufferLocked(VkImage image) {
  for (const auto& entry : g_back_buffers) {
    if (entry.image == image) return true;
  }
  return false;
}

VkImageUsageFlags BackBufferViewUsageLocked(VkImage image) {
  for (const auto& entry : g_back_buffers) {
    if (entry.image == image) return entry.view_usage;
  }
  return 0u;
}

void RememberBackBuffers(const Proxy& proxy, const VkImage* images, std::uint32_t count) {
  if (images == nullptr || count == 0u) return;
  const std::unique_lock lock(g_track_mutex);
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (images[i] != VK_NULL_HANDLE && !IsBackBufferLocked(images[i])) {
      g_back_buffers.push_back({proxy.handle, images[i], proxy.view_usage});
    }
  }
  g_back_buffer_format = proxy.format;
  g_back_buffer_extent = proxy.extent;
}

// NVIDIA DLSS: the game draws straight into the images of the swapchain made through
// Streamline (the driver's own), so those are the back buffers here.
void RememberStreamlineBackBuffers(
    VkSwapchainKHR swapchain, const VkImage* images, std::uint32_t count, VkFormat format, VkExtent2D extent) {
  if (images == nullptr || count == 0u) return;
  const std::unique_lock lock(g_track_mutex);
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (images[i] != VK_NULL_HANDLE && !IsBackBufferLocked(images[i])) {
      g_back_buffers.push_back({swapchain, images[i], 0u});  // views stay as the game asks
    }
  }
  g_back_buffer_format = format;
  g_back_buffer_extent = extent;
}

void ForgetBackBuffers(VkSwapchainKHR swapchain) {
  const std::unique_lock lock(g_track_mutex);
  std::erase_if(g_back_buffers, [swapchain](const BackBufferImage& entry) { return entry.swapchain == swapchain; });
}

void TrackView(VkImageView view, const VkImageViewCreateInfo& info) {
  const std::unique_lock lock(g_track_mutex);
  if (info.format == kSharedHdrFormat || IsBackBufferLocked(info.image)) {
    g_tracked_views[view] = {info.image, info.format, info.subresourceRange, info.viewType};
  } else {
    g_tracked_views.erase(view);  // a reused handle
  }
}

void TrackFramebuffer(VkFramebuffer framebuffer, const VkFramebufferCreateInfo& info) {
  const std::unique_lock lock(g_track_mutex);
  g_tracked_framebuffers.erase(framebuffer);
  if ((info.flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0u || info.pAttachments == nullptr) return;
  bool tracked = false;
  for (std::uint32_t i = 0u; i < info.attachmentCount; ++i) {
    tracked = tracked || g_tracked_views.contains(info.pAttachments[i]);
  }
  if (!tracked) return;
  g_tracked_framebuffers[framebuffer] = {
      info.width, info.height, std::vector<VkImageView>(info.pAttachments, info.pAttachments + info.attachmentCount)};
}

void TrackRenderPass(VkRenderPass render_pass, const VkRenderPassCreateInfo& info) {
  std::vector<TrackedAttachment> attachments(info.pAttachments != nullptr ? info.attachmentCount : 0u);
  for (std::size_t i = 0u; i < attachments.size(); ++i) {
    const auto& description = info.pAttachments[i];
    attachments[i] = {description.format, description.loadOp, description.initialLayout, description.finalLayout, false};
  }
  for (std::uint32_t s = 0u; s < info.subpassCount && info.pSubpasses != nullptr; ++s) {
    const auto& subpass = info.pSubpasses[s];
    for (std::uint32_t c = 0u; c < subpass.colorAttachmentCount && subpass.pColorAttachments != nullptr; ++c) {
      const std::uint32_t index = subpass.pColorAttachments[c].attachment;
      if (index < attachments.size()) attachments[index].color = true;
    }
  }
  const std::unique_lock lock(g_track_mutex);
  g_tracked_render_passes[render_pass] = std::move(attachments);
}

// -- The copies --

struct HudImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;  // the view the shaders use (R32_UINT for the copies)
  VkImageView tag_view = VK_NULL_HANDLE;  // NVIDIA: a sampled view in the back buffer's format
  VkImageCreateFlags flags = 0u;
  VkImageUsageFlags usage = 0u;
};

struct RetiredHudImage {
  HudImage image;
  std::uint64_t free_after = 0u;  // HudLess::sequence
};

enum class HudPassKind { kSharedImage, kBackBuffer };

struct HudActivePass {
  HudPassKind kind = HudPassKind::kSharedImage;
  VkImage image = VK_NULL_HANDLE;
  VkImageSubresourceRange range = {};
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

// Counts over one 10 s log summary.
struct HudWindow {
  std::uint32_t built = 0u;           // copies built
  std::uint32_t sent = 0u;            // presents that gave AMD a copy
  std::uint32_t missing = 0u;         // presents with a new frame but no copy for it
  std::uint32_t no_ui_pass = 0u;      // scene passes without a UI pass after them
  std::uint32_t no_final_pass = 0u;   // scene copies without the final pass after them
  std::uint32_t layout_unknown = 0u;  // final pass in another command buffer, or layout unknown
  std::uint32_t not_restored = 0u;    // the game's compute bindings could not be put back
  std::uint32_t new_scene_image = 0u; // the UI pass drew into a different image than before
};

// What the patch shader reported for one frame.
struct HudStats {
  bool valid = false;
  std::uint64_t frame = 0u;
  bool flip = true;
  std::uint64_t pixels = 0u;
  std::uint32_t ui_pixels = 0u;
  std::uint32_t sampled = 0u;
  std::uint32_t matched = 0u;
  std::uint32_t other_sampled = 0u;
  std::uint32_t other_matched = 0u;
  std::uint32_t grey = 0u;
  std::uint32_t gamma_sum = 0u;  // x 1000
  std::uint32_t coarse = 0u;        // within 25% (the same picture)
  std::uint32_t other_coarse = 0u;
  bool swap_red_blue = false;
  bool eight_bit = false;  // SDR: an 8-bit sRGB back buffer (else 10-bit PQ)
  std::array<std::uint32_t, kProbeWords> probes = {};
};

// Back buffer formats the HUD-less copy handles: HDR10 (10-bit PQ) and SDR (8-bit sRGB).
bool IsHudLessFormat(VkFormat format) {
  return format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || format == VK_FORMAT_A2R10G10B10_UNORM_PACK32
         || format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8G8B8A8_UNORM;
}

bool IsEightBitFormat(VkFormat format) {
  return format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8G8B8A8_UNORM;
}

// Red and blue are swapped against the shader's packing (red in the lowest bits).
bool SwapsRedBlue(VkFormat format) {
  return format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 || format == VK_FORMAT_B8G8R8A8_UNORM;
}

struct HudLess {
  bool init_attempted = false;
  bool available = false;
  bool disabled = false;  // the copy did not match the screen image: AMD gets none
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements image_requirements = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_view = nullptr;
  PFN_vkDestroyImageView destroy_view = nullptr;
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements buffer_requirements = nullptr;
  PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
  PFN_vkMapMemory map_memory = nullptr;
  PFN_vkUnmapMemory unmap_memory = nullptr;
  PFN_vkCreateSampler create_sampler = nullptr;
  PFN_vkDestroySampler destroy_sampler = nullptr;
  PFN_vkCreateDescriptorSetLayout create_set_layout = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
  PFN_vkCreateShaderModule create_shader = nullptr;
  PFN_vkDestroyShaderModule destroy_shader = nullptr;
  PFN_vkCreateComputePipelines create_pipelines = nullptr;
  PFN_vkDestroyPipeline destroy_pipeline = nullptr;
  PFN_vkCmdBindPipeline bind_pipeline = nullptr;
  PFN_vkCmdPushDescriptorSetKHR push_descriptors = nullptr;
  PFN_vkCmdDispatch dispatch = nullptr;
  PFN_vkCmdCopyImage copy_image = nullptr;
  PFN_vkCmdUpdateBuffer update_buffer = nullptr;
  PFN_vkCmdCopyBuffer copy_buffer = nullptr;
  PFN_vkCmdBindDescriptorSets bind_descriptor_sets = nullptr;
  PFN_vkGetPhysicalDeviceFormatProperties format_properties = nullptr;
  VkPhysicalDeviceMemoryProperties memory_properties = {};
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout snapshot_set_layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout patch_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout snapshot_layout = VK_NULL_HANDLE;
  VkPipelineLayout patch_layout = VK_NULL_HANDLE;
  VkPipeline snapshot_pipeline = VK_NULL_HANDLE;
  VkPipeline patch_pipeline = VK_NULL_HANDLE;
  VkBuffer frame_buffer = VK_NULL_HANDLE;  // video memory: what the patch shader reads and counts
  VkDeviceMemory frame_memory = VK_NULL_HANDLE;
  VkBuffer stats_buffer = VK_NULL_HANDLE;  // host memory: frame_buffer copied back for the log
  VkDeviceMemory stats_memory = VK_NULL_HANDLE;
  std::uint32_t* stats = nullptr;  // mapped: kStatsSlots slots of kStatsSlotSize bytes

  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  VkFormat format = VK_FORMAT_UNDEFINED;   // the back buffer's
  HudImage snapshot;                       // the scene before the UI (RGBA16F)
  std::array<HudImage, kHudSlots> copies;  // the HUD-less copies AMD reads
  std::array<std::uint64_t, kHudSlots> copy_frames = {};
  std::vector<RetiredHudImage> retired;
  std::uint64_t sequence = 0u;  // scene copies recorded

  // The frame being recorded.
  bool armed = false;                        // the scene pass was recorded; the UI comes next
  VkCommandBuffer armed_command_buffer = VK_NULL_HANDLE;
  std::uint64_t snapshot_frame = 0u;         // the scene was copied for this prepared frame
  VkImage scene_image = VK_NULL_HANDLE;      // the shared RGBA16F image (seen at the UI pass)
  VkImageView scene_view = VK_NULL_HANDLE;   // the game's view of it
  VkImageSubresourceRange scene_range = {};
  VkCommandBuffer layout_command_buffer = VK_NULL_HANDLE;  // scene_layout holds in this one
  VkImageLayout scene_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  std::uint64_t last_built = 0u;
  std::unordered_map<VkCommandBuffer, HudActivePass> active;  // open render passes followed

  HudLessEncoding encoding;
  bool flip = true;  // Detroit's images are bottom-up; checked against the screen image
  std::uint64_t builds = 0u;
  HudWindow window;
  bool logged_ui_pass = false;
  bool logged_final_pass = false;
  bool logged_first_build = false;
  bool logged_first_check = false;
  bool logged_size = false;
  bool logged_layout = false;
  bool logged_not_restored = false;
  bool logged_format = false;
  std::uint32_t probe_logs = 0u;  // summaries that listed the probe pixels
  std::uint32_t failed_checks = 0u;  // checks in a row where the copy was not the screen's picture
  // The render passes of one frame in 256 (first 3 frames only), for the log.
  std::uint64_t record_frame = 0u;
  std::vector<std::string> frame_passes;
  std::vector<VkImage> seen_images;
  std::uint32_t pass_logs = 0u;
};

std::mutex g_hud_mutex;  // g_hud: taken alone, or inside g_generation_mutex
HudLess g_hud;
std::atomic<std::uint64_t> g_hud_scene_image{0u};    // g_hud.scene_image, for the barrier hook
std::atomic<std::uint32_t> g_hud_active_passes{0u};  // g_hud.active.size()

void DestroyHudImage(HudImage* image) {
  auto& hud = g_hud;
  const VkDevice device = g_setup.device;
  if (image->view != VK_NULL_HANDLE && hud.destroy_view != nullptr) hud.destroy_view(device, image->view, nullptr);
  if (image->tag_view != VK_NULL_HANDLE && hud.destroy_view != nullptr) {
    hud.destroy_view(device, image->tag_view, nullptr);
  }
  if (image->image != VK_NULL_HANDLE && hud.destroy_image != nullptr) hud.destroy_image(device, image->image, nullptr);
  if (image->memory != VK_NULL_HANDLE && hud.free_memory != nullptr) hud.free_memory(device, image->memory, nullptr);
  *image = {};
}

std::uint32_t FindHudMemoryType(std::uint32_t bits, VkMemoryPropertyFlags flags) {
  const auto& properties = g_hud.memory_properties;
  for (std::uint32_t i = 0u; i < properties.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) != 0u && (properties.memoryTypes[i].propertyFlags & flags) == flags) return i;
  }
  return UINT32_MAX;
}

bool CreateHudImage(
    VkFormat format, VkFormat view_format, VkImageCreateFlags flags, VkImageUsageFlags usage,
    std::uint32_t width, std::uint32_t height, HudImage* out) {
  auto& hud = g_hud;
  const VkDevice device = g_setup.device;
  VkImageCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.flags = flags;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = format;
  info.extent = {width, height, 1u};
  info.mipLevels = 1u;
  info.arrayLayers = 1u;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  HudImage image;
  if (hud.create_image(device, &info, nullptr, &image.image) != VK_SUCCESS) return false;
  VkMemoryRequirements requirements = {};
  hud.image_requirements(device, image.image, &requirements);
  VkMemoryAllocateInfo allocate = {};
  allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocate.allocationSize = requirements.size;
  allocate.memoryTypeIndex = FindHudMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (allocate.memoryTypeIndex == UINT32_MAX
      || hud.allocate_memory(device, &allocate, nullptr, &image.memory) != VK_SUCCESS
      || hud.bind_image_memory(device, image.image, image.memory, 0u) != VK_SUCCESS) {
    DestroyHudImage(&image);
    return false;
  }
  VkImageViewCreateInfo view = {};
  view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view.image = image.image;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D;
  view.format = view_format;
  view.subresourceRange = kHudColorRange;
  if (hud.create_view(device, &view, nullptr, &image.view) != VK_SUCCESS) {
    DestroyHudImage(&image);
    return false;
  }
  image.flags = flags;
  image.usage = usage;
  *out = image;
  return true;
}

bool CreateHudLayouts(
    std::span<const VkDescriptorSetLayoutBinding> bindings,
    VkDescriptorSetLayout* set_layout,
    VkPipelineLayout* pipeline_layout) {
  auto& hud = g_hud;
  VkDescriptorSetLayoutCreateInfo set_info = {};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  set_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  set_info.pBindings = bindings.data();
  if (hud.create_set_layout(g_setup.device, &set_info, nullptr, set_layout) != VK_SUCCESS) return false;
  // No push constants, so the game's push constant state is not disturbed.
  VkPipelineLayoutCreateInfo layout_info = {};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1u;
  layout_info.pSetLayouts = set_layout;
  return hud.create_pipeline_layout(g_setup.device, &layout_info, nullptr, pipeline_layout) == VK_SUCCESS;
}

bool CreateHudPipeline(std::span<const std::uint32_t> spirv, VkPipelineLayout layout, VkPipeline* out) {
  auto& hud = g_hud;
  const VkDevice device = g_setup.device;
  VkShaderModuleCreateInfo module_info = {};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = spirv.size_bytes();
  module_info.pCode = spirv.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (hud.create_shader(device, &module_info, nullptr, &module) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo pipeline = {};
  pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline.stage.module = module;
  pipeline.stage.pName = "main";
  pipeline.layout = layout;
  const VkResult created = hud.create_pipelines(
      device, pipeline_disk_cache::Get(device, g_amd_get_device_proc_addr), 1u, &pipeline, nullptr, out);
  if (created == VK_SUCCESS) pipeline_disk_cache::NoteCreated(spirv.data(), spirv.size_bytes());
  hud.destroy_shader(device, module, nullptr);
  return created == VK_SUCCESS;
}

// Functions, pipelines and the settings buffer, once. Caller holds g_hud_mutex.
bool InitHudLocked() {
  auto& hud = g_hud;
  if (hud.init_attempted) return hud.available;
  hud.init_attempted = true;
  const VkDevice device = g_setup.device;
  const bool loaded = g_amd_get_device_proc_addr != nullptr && g_next_cmd_pipeline_barrier != nullptr
                      && LoadDeviceFunction("vkCreateImage", &hud.create_image)
                      && LoadDeviceFunction("vkDestroyImage", &hud.destroy_image)
                      && LoadDeviceFunction("vkGetImageMemoryRequirements", &hud.image_requirements)
                      && LoadDeviceFunction("vkAllocateMemory", &hud.allocate_memory)
                      && LoadDeviceFunction("vkFreeMemory", &hud.free_memory)
                      && LoadDeviceFunction("vkBindImageMemory", &hud.bind_image_memory)
                      && LoadDeviceFunction("vkCreateImageView", &hud.create_view)
                      && LoadDeviceFunction("vkDestroyImageView", &hud.destroy_view)
                      && LoadDeviceFunction("vkCreateBuffer", &hud.create_buffer)
                      && LoadDeviceFunction("vkDestroyBuffer", &hud.destroy_buffer)
                      && LoadDeviceFunction("vkGetBufferMemoryRequirements", &hud.buffer_requirements)
                      && LoadDeviceFunction("vkBindBufferMemory", &hud.bind_buffer_memory)
                      && LoadDeviceFunction("vkMapMemory", &hud.map_memory)
                      && LoadDeviceFunction("vkUnmapMemory", &hud.unmap_memory)
                      && LoadDeviceFunction("vkCreateSampler", &hud.create_sampler)
                      && LoadDeviceFunction("vkDestroySampler", &hud.destroy_sampler)
                      && LoadDeviceFunction("vkCreateDescriptorSetLayout", &hud.create_set_layout)
                      && LoadDeviceFunction("vkDestroyDescriptorSetLayout", &hud.destroy_set_layout)
                      && LoadDeviceFunction("vkCreatePipelineLayout", &hud.create_pipeline_layout)
                      && LoadDeviceFunction("vkDestroyPipelineLayout", &hud.destroy_pipeline_layout)
                      && LoadDeviceFunction("vkCreateShaderModule", &hud.create_shader)
                      && LoadDeviceFunction("vkDestroyShaderModule", &hud.destroy_shader)
                      && LoadDeviceFunction("vkCreateComputePipelines", &hud.create_pipelines)
                      && LoadDeviceFunction("vkDestroyPipeline", &hud.destroy_pipeline)
                      && LoadDeviceFunction("vkCmdBindPipeline", &hud.bind_pipeline)
                      && LoadDeviceFunction("vkCmdPushDescriptorSetKHR", &hud.push_descriptors)
                      && LoadDeviceFunction("vkCmdDispatch", &hud.dispatch)
                      && LoadDeviceFunction("vkCmdCopyImage", &hud.copy_image)
                      && LoadDeviceFunction("vkCmdUpdateBuffer", &hud.update_buffer)
                      && LoadDeviceFunction("vkCmdCopyBuffer", &hud.copy_buffer)
                      && LoadDeviceFunction("vkCmdBindDescriptorSets", &hud.bind_descriptor_sets);
  const auto memory_properties =
      g_setup.get_instance_proc_addr != nullptr
          ? reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceMemoryProperties"))
          : nullptr;
  hud.format_properties =
      g_setup.get_instance_proc_addr != nullptr
          ? reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
                g_setup.get_instance_proc_addr(g_setup.instance, "vkGetPhysicalDeviceFormatProperties"))
          : nullptr;
  if (!loaded || memory_properties == nullptr || hud.format_properties == nullptr) {
    LogHud(reshade::log::level::warning,
           "Vulkan functions are missing; frame generation gets no HUD-less copy (the UI may smear).");
    return false;
  }
  memory_properties(g_setup.physical_device, &hud.memory_properties);

  VkSamplerCreateInfo sampler = {};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = VK_FILTER_NEAREST;
  sampler.minFilter = VK_FILTER_NEAREST;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.maxLod = 0.f;
  bool ready = hud.create_sampler(device, &sampler, nullptr, &hud.sampler) == VK_SUCCESS;
  const std::array<VkSampler, 1u> samplers = {hud.sampler};  // immutable, nearest
  const std::array<VkDescriptorSetLayoutBinding, 2u> snapshot_bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, samplers.data()},
      {1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  const std::array<VkDescriptorSetLayoutBinding, 4u> patch_bindings = {{
      {0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, samplers.data()},
      {1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, samplers.data()},
      {2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  ready = ready && CreateHudLayouts(snapshot_bindings, &hud.snapshot_set_layout, &hud.snapshot_layout)
          && CreateHudLayouts(patch_bindings, &hud.patch_set_layout, &hud.patch_layout)
          && CreateHudPipeline(
              adapter_shaders::GetFrameGenerationHudLessSnapshotSpirv(), hud.snapshot_layout, &hud.snapshot_pipeline)
          && CreateHudPipeline(
              adapter_shaders::GetFrameGenerationHudLessPatchSpirv(), hud.patch_layout, &hud.patch_pipeline);
  if (!ready) {
    LogHud(reshade::log::level::warning,
           "could not create its compute passes; frame generation gets no HUD-less copy (the UI may smear).");
    return false;
  }

  // Settings and statistics: written into the command buffer (vkCmdUpdateBuffer) into video
  // memory, where the patch shader reads and counts, then copied to host memory for the log.
  const auto create_buffer = [&](VkBufferUsageFlags usage, VkMemoryPropertyFlags memory_flags, VkBuffer* out,
                                 VkDeviceMemory* memory) {
    VkBufferCreateInfo buffer = {};
    buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer.size = kStatsSlots * kStatsSlotSize;
    buffer.usage = usage;
    buffer.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (hud.create_buffer(device, &buffer, nullptr, out) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements = {};
    hud.buffer_requirements(device, *out, &requirements);
    VkMemoryAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = FindHudMemoryType(requirements.memoryTypeBits, memory_flags);
    return allocate.memoryTypeIndex != UINT32_MAX
           && hud.allocate_memory(device, &allocate, nullptr, memory) == VK_SUCCESS
           && hud.bind_buffer_memory(device, *out, *memory, 0u) == VK_SUCCESS;
  };
  void* mapped = nullptr;
  ready = create_buffer(
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &hud.frame_buffer, &hud.frame_memory)
          && create_buffer(
              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              &hud.stats_buffer, &hud.stats_memory)
          && hud.map_memory(device, hud.stats_memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) == VK_SUCCESS
          && mapped != nullptr;
  if (!ready) {
    LogHud(reshade::log::level::warning,
           "could not create its settings buffer; frame generation gets no HUD-less copy (the UI may smear).");
    return false;
  }
  hud.stats = static_cast<std::uint32_t*>(mapped);
  std::memset(hud.stats, 0, static_cast<std::size_t>(kStatsSlots * kStatsSlotSize));
  hud.available = true;
  return true;
}

void RetireHudImage(HudImage* image, std::uint64_t free_after) {
  if (image->image == VK_NULL_HANDLE) return;
  g_hud.retired.push_back({*image, free_after});
  *image = {};
}

// The scene copy and the two HUD-less copies at the screen's size. Images replaced after a
// size change are freed kRetireAfterFrames scene copies later. Caller holds g_hud_mutex.
bool EnsureHudImagesLocked(std::uint32_t width, std::uint32_t height, VkFormat format) {
  auto& hud = g_hud;
  for (auto it = hud.retired.begin(); it != hud.retired.end();) {
    if (it->free_after > hud.sequence) {
      ++it;
      continue;
    }
    DestroyHudImage(&it->image);
    it = hud.retired.erase(it);
  }
  if (hud.width == width && hud.height == height && hud.format == format && hud.snapshot.image != VK_NULL_HANDLE) {
    return true;
  }
  RetireHudImage(&hud.snapshot, hud.sequence + kRetireAfterFrames);
  for (auto& copy : hud.copies) RetireHudImage(&copy, hud.sequence + kRetireAfterFrames);
  hud.copy_frames = {};
  hud.width = 0u;
  hud.height = 0u;
  hud.format = VK_FORMAT_UNDEFINED;

  // The copies are written through a 32-bit integer view (any GPU can store to that).
  VkFormatProperties properties = {};
  hud.format_properties(g_setup.physical_device, format, &properties);
  VkImageCreateFlags copy_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0u) {
    copy_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
  }
  bool created = CreateHudImage(
      kSharedHdrFormat, kSharedHdrFormat, 0u, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      width, height, &hud.snapshot);
  for (auto& copy : hud.copies) {
    created = created
              && CreateHudImage(
                  format, VK_FORMAT_R32_UINT, copy_flags,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                      | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  width, height, &copy);
  }
  if (!created) {
    DestroyHudImage(&hud.snapshot);
    for (auto& copy : hud.copies) DestroyHudImage(&copy);
    LogHud(reshade::log::level::error,
           std::format("could not create its {}x{} images; frame generation gets no HUD-less copy.", width, height));
    return false;
  }
  // NVIDIA DLSS: Streamline reads the copies through a view in their own format.
  if (g_setup.streamline) {
    for (auto& copy : hud.copies) {
      VkImageViewUsageCreateInfo usage = {};
      usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
      usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
      VkImageViewCreateInfo view = {};
      view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
      view.pNext = &usage;
      view.image = copy.image;
      view.viewType = VK_IMAGE_VIEW_TYPE_2D;
      view.format = format;
      view.subresourceRange = kHudColorRange;
      if (hud.create_view(g_setup.device, &view, nullptr, &copy.tag_view) != VK_SUCCESS) {
        copy.tag_view = VK_NULL_HANDLE;
        LogHud(reshade::log::level::warning,
               std::format("could not create a format {} view of a copy; DLSS-G gets no HUD-less image.",
                           static_cast<std::uint32_t>(format)));
      }
    }
  }
  hud.width = width;
  hud.height = height;
  hud.format = format;
  LogHud(reshade::log::level::info,
         std::format(
             "images ready: {}x{}, a scene copy and {} HUD-less copies in format {} (about {} MB of video memory).",
             width,
             height,
             kHudSlots,
             static_cast<std::uint32_t>(format),
             (static_cast<std::uint64_t>(width) * height * (8u + 4u * kHudSlots)) >> 20u));
  return true;
}

VkImageMemoryBarrier HudImageBarrier(
    VkImage image, const VkImageSubresourceRange& range, VkAccessFlags from_access, VkAccessFlags to_access,
    VkImageLayout from, VkImageLayout to) {
  VkImageMemoryBarrier entry = {};
  entry.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  entry.srcAccessMask = from_access;
  entry.dstAccessMask = to_access;
  entry.oldLayout = from;
  entry.newLayout = to;
  entry.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  entry.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  entry.image = image;
  entry.subresourceRange = range;
  return entry;
}

// One barrier between everything before and everything after (two of these per frame).
void HudBarrier(
    VkCommandBuffer command_buffer, VkAccessFlags memory_from, VkAccessFlags memory_to,
    const VkImageMemoryBarrier* images, std::uint32_t image_count,
    VkPipelineStageFlags extra_destination = 0u) {
  VkMemoryBarrier memory = {};
  memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  memory.srcAccessMask = memory_from;
  memory.dstAccessMask = memory_to;
  g_next_cmd_pipeline_barrier(
      command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | extra_destination,
      0u, 1u, &memory, 0u, nullptr, image_count, images);
}

// Our compute pass replaced the game's compute bindings; the layer above ReShade replays
// the game's binding calls for this command buffer. Caller holds g_hud_mutex.
void ReplayGameBindingsLocked(VkCommandBuffer command_buffer) {
  auto& hud = g_hud;
  if (g_setup.replay_compute_bindings != nullptr && hud.bind_descriptor_sets != nullptr
      && g_setup.replay_compute_bindings(hud.bind_descriptor_sets, command_buffer)) {
    return;
  }
  ++hud.window.not_restored;
  if (!hud.logged_not_restored) {
    hud.logged_not_restored = true;
    LogHud(reshade::log::level::info,
           "the game's compute bindings were not known for a command buffer, so they were not put back "
           "after the copy (only matters if the game runs compute work after its UI).");
  }
}

// Step 1, right before the UI's first render pass: copies the scene. Caller holds g_hud_mutex.
void RecordSnapshotLocked(
    VkCommandBuffer command_buffer, VkImage image, VkImageView view, const VkImageSubresourceRange& range,
    VkImageLayout layout, std::uint64_t frame) {
  auto& hud = g_hud;
  const bool readable = IsReadableLayout(layout);
  const VkImageLayout read_layout = readable ? layout : VK_IMAGE_LAYOUT_GENERAL;
  Checkpoint(command_buffer, Mark::kHudSnapshotStart, frame);
  std::array<VkImageMemoryBarrier, 2u> before = {
      HudImageBarrier(hud.snapshot.image, kHudColorRange, 0u, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL)};
  std::uint32_t count = 1u;
  if (!readable) {
    before[count++] = HudImageBarrier(image, range, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, layout,
                                      VK_IMAGE_LAYOUT_GENERAL);
  }
  HudBarrier(command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, before.data(), count);

  hud.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.snapshot_pipeline);
  const VkDescriptorImageInfo scene = {VK_NULL_HANDLE, view, read_layout};
  const VkDescriptorImageInfo snapshot = {VK_NULL_HANDLE, hud.snapshot.view, VK_IMAGE_LAYOUT_GENERAL};
  std::array<VkWriteDescriptorSet, 2u> writes = {};
  for (auto& write : writes) {
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.descriptorCount = 1u;
  }
  writes[0].dstBinding = 0u;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &scene;
  writes[1].dstBinding = 1u;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[1].pImageInfo = &snapshot;
  hud.push_descriptors(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.snapshot_layout, 0u,
      static_cast<std::uint32_t>(writes.size()), writes.data());
  hud.dispatch(command_buffer, (hud.width + 7u) / 8u, (hud.height + 7u) / 8u, 1u);

  // The copy is read at step 2; the UI pass must not write the image before it is read.
  std::array<VkImageMemoryBarrier, 1u> after = {};
  count = 0u;
  if (!readable) {
    after[count++] = HudImageBarrier(image, range, 0u, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                     VK_IMAGE_LAYOUT_GENERAL, layout);
  }
  HudBarrier(command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT, after.data(), count);
  ReplayGameBindingsLocked(command_buffer);
  Checkpoint(command_buffer, Mark::kHudSnapshotDone, frame);
}

std::array<std::uint32_t, kStatsWords> MakeHudSettingsLocked(std::uint64_t frame) {
  const auto& hud = g_hud;
  std::array<std::uint32_t, kStatsWords> words = {};
  words[0] = static_cast<std::uint32_t>(frame);
  words[1] = hud.flip ? 1u : 0u;
  words[2] = SwapsRedBlue(hud.format) ? 1u : 0u;
  words[3] = hud.encoding.limiter ? 1u : 0u;
  words[4] = std::bit_cast<std::uint32_t>(std::max(hud.encoding.peak_display, 0.f));
  words[5] = hud.encoding.to_bt2020 ? 1u : 0u;
  words[6] = std::bit_cast<std::uint32_t>(1.f);  // 1 / gamma: the game's neutral gamma
  words[7] = hud.width;
  words[8] = hud.height;
  words[16] = frame % kStatsEvery == 0u ? 1u : 0u;  // collect statistics; 9-15 start at 0
  words[19] = IsEightBitFormat(hud.format) ? 1u : 0u;  // SDR: 8-bit sRGB instead of 10-bit PQ
  return words;
}

// The newest frame at or before `frame` that collected statistics.
std::uint64_t HudStatsFrame(std::uint64_t frame) {
  return frame - frame % kStatsEvery;
}

HudStats ReadHudStatsLocked(std::uint64_t frame) {
  HudStats stats;
  const auto& hud = g_hud;
  if (hud.stats == nullptr || frame == 0u) return stats;
  const volatile std::uint32_t* words = hud.stats + (frame % kStatsSlots) * kStatsSlotWords;
  if (words[0] != static_cast<std::uint32_t>(frame)) return stats;
  stats.valid = true;
  stats.frame = frame;
  stats.flip = words[1] != 0u;
  stats.pixels = static_cast<std::uint64_t>(words[7]) * words[8];
  stats.ui_pixels = words[9];
  stats.sampled = words[10];
  stats.matched = words[11];
  stats.other_sampled = words[12];
  stats.other_matched = words[13];
  stats.grey = words[14];
  stats.gamma_sum = words[15];
  stats.coarse = words[17];
  stats.other_coarse = words[18];
  stats.swap_red_blue = words[2] != 0u;
  stats.eight_bit = words[19] != 0u;
  for (std::size_t i = 0u; i < kProbeWords; ++i) stats.probes[i] = words[24u + i];
  return stats;
}

double Share(std::uint32_t part, std::uint32_t whole) {
  return whole != 0u ? 100.0 * part / whole : 0.0;
}

std::string DescribeHudStats(const HudStats& stats) {
  std::string text = std::format(
      "frame {}: UI on {:.1f}% of the screen; scene pixels encoded like the screen image within 1% / 25%: "
      "{:.1f}% / {:.1f}% with rows {}, {:.1f}% / {:.1f}% the other way ({} pixels sampled)",
      stats.frame,
      stats.pixels != 0u ? 100.0 * stats.ui_pixels / static_cast<double>(stats.pixels) : 0.0,
      Share(stats.matched, stats.sampled),
      Share(stats.coarse, stats.sampled),
      stats.flip ? "flipped" : "as stored",
      Share(stats.other_matched, stats.other_sampled),
      Share(stats.other_coarse, stats.other_sampled),
      stats.sampled);
  if (stats.grey >= 100u) {
    text += std::format(
        "; the game's gamma looks like {:.3f} ({} grey pixels; 1.000 assumed)",
        stats.gamma_sum / 1000.0 / stats.grey,
        stats.grey);
  }
  return text;
}

double PqCodeToNits(std::uint32_t code) {
  const double p = std::pow(static_cast<double>(code) / 1023.0, 1.0 / 78.84375);
  const double denominator = 18.8515625 - 18.6875 * p;
  if (denominator <= 0.0) return 10000.0;
  return 10000.0 * std::pow(std::max(p - 0.8359375, 0.0) / denominator, 1.0 / 0.1593017578125);
}

// A packed screen pixel: nits for 10-bit PQ, the 8-bit codes for SDR.
std::string DescribeNits(std::uint32_t packed, bool swap_red_blue, bool eight_bit) {
  if (eight_bit) {
    std::uint32_t red = packed & 255u;
    const std::uint32_t green = (packed >> 8u) & 255u;
    std::uint32_t blue = (packed >> 16u) & 255u;
    if (swap_red_blue) std::swap(red, blue);
    return std::format("{},{},{}", red, green, blue);
  }
  std::uint32_t red = packed & 1023u;
  const std::uint32_t green = (packed >> 10u) & 1023u;
  std::uint32_t blue = (packed >> 20u) & 1023u;
  if (swap_red_blue) std::swap(red, blue);
  return std::format("{:.1f},{:.1f},{:.1f}", PqCodeToNits(red), PqCodeToNits(green), PqCodeToNits(blue));
}

// The 9 probe pixels (a 3 x 3 grid): the shared image before and after the UI, the screen
// image, and the screen image this copy would give from the scene, in nits (SDR: 8-bit codes).
std::string DescribeHudProbes(const HudStats& stats) {
  std::string text = std::format(
      "frame {} probe pixels (screen position: scene before UI, after UI; screen, our encode in {}):",
      stats.frame,
      stats.eight_bit ? "8-bit codes" : "nits");
  for (std::size_t k = 0u; k < 9u; ++k) {
    const std::uint32_t* p = stats.probes.data() + k * 8u;
    const auto f = [](std::uint32_t bits) { return std::bit_cast<float>(bits); };
    const bool same = p[0] == p[3] && p[1] == p[4] && p[2] == p[5];
    text += std::format(
        " [{}/6,{}/6: {:.4f},{:.4f},{:.4f}; {}; {}; {}]",
        (k % 3u) * 2u + 1u,
        (k / 3u) * 2u + 1u,
        f(p[0]),
        f(p[1]),
        f(p[2]),
        same ? std::string("same") : std::format("{:.4f},{:.4f},{:.4f}", f(p[3]), f(p[4]), f(p[5])),
        DescribeNits(p[6], stats.swap_red_blue, stats.eight_bit),
        DescribeNits(p[7], stats.swap_red_blue, stats.eight_bit));
  }
  return text;
}

// Every kOrientationCheckEvery copies: the row order that matches the screen image is used,
// and a copy that is not the same picture as the screen image at all is switched off. How
// closely the encode matches only matters under the UI (the rest is copied bit for bit), so
// it is logged, not acted on. Caller holds g_hud_mutex.
void CheckHudLocked(std::uint64_t frame) {
  auto& hud = g_hud;
  if (hud.builds % kOrientationCheckEvery != 0u || frame <= kStatsDelay) return;
  const HudStats stats = ReadHudStatsLocked(HudStatsFrame(frame - kStatsDelay));
  if (!stats.valid || stats.flip != hud.flip || stats.sampled < kMinCheckedPixels
      || stats.other_sampled < kMinCheckedPixels) {
    return;
  }
  if (!hud.logged_first_check) {
    hud.logged_first_check = true;
    LogHud(reshade::log::level::info, "first check, " + DescribeHudStats(stats) + ".");
    LogHud(reshade::log::level::info, DescribeHudProbes(stats) + ".");
  }
  const double current = Share(stats.coarse, stats.sampled);
  const double other = Share(stats.other_coarse, stats.other_sampled);
  if (other > current + 25.0) {
    hud.flip = !hud.flip;
    LogHud(reshade::log::level::warning,
           std::format("the scene matches the screen image better with rows {} ({:.0f}% against {:.0f}%); "
                       "switched.",
                       hud.flip ? "flipped" : "as stored", other, current));
  } else if (current >= 5.0 || other >= 5.0) {
    hud.failed_checks = 0u;
  } else if (++hud.failed_checks >= 3u && !hud.disabled) {
    hud.disabled = true;
    LogHud(reshade::log::level::warning,
           "the copy does not match the screen image (wrong pass?); frame generation gets no HUD-less copy from now on.");
  }
}

// Step 2, right after the render pass that wrote the back buffer. Caller holds g_hud_mutex.
void RecordBuildLocked(
    VkCommandBuffer command_buffer, VkImage back_buffer, const VkImageSubresourceRange& back_buffer_range,
    VkImageLayout back_buffer_layout, std::uint64_t frame) {
  auto& hud = g_hud;
  const HudImage& copy = hud.copies[frame % kHudSlots];
  const bool readable = IsReadableLayout(hud.scene_layout);
  const VkImageLayout read_layout = readable ? hud.scene_layout : VK_IMAGE_LAYOUT_GENERAL;
  Checkpoint(command_buffer, Mark::kHudBuildStart, frame);

  // The screen image, bit for bit.
  const std::array<VkImageMemoryBarrier, 2u> to_copy = {
      HudImageBarrier(back_buffer, back_buffer_range, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                      back_buffer_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
      HudImageBarrier(copy.image, kHudColorRange, 0u, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
  };
  HudBarrier(command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, to_copy.data(),
             static_cast<std::uint32_t>(to_copy.size()));
  VkImageCopy region = {};
  region.srcSubresource = {
      VK_IMAGE_ASPECT_COLOR_BIT, back_buffer_range.baseMipLevel, back_buffer_range.baseArrayLayer, 1u};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
  region.extent = {hud.width, hud.height, 1u};
  hud.copy_image(command_buffer, back_buffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy.image,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
  const VkDeviceSize slot_offset = (frame % kStatsSlots) * kStatsSlotSize;
  const auto settings_words = MakeHudSettingsLocked(frame);
  hud.update_buffer(command_buffer, hud.frame_buffer, slot_offset, sizeof(settings_words), settings_words.data());

  // The UI pixels get the scene from before the UI.
  std::array<VkImageMemoryBarrier, 3u> to_patch = {
      HudImageBarrier(back_buffer, back_buffer_range, 0u, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back_buffer_layout),
      HudImageBarrier(copy.image, kHudColorRange, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL),
  };
  std::uint32_t count = 2u;
  if (!readable) {
    to_patch[count++] = HudImageBarrier(hud.scene_image, hud.scene_range, VK_ACCESS_MEMORY_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT, hud.scene_layout, VK_IMAGE_LAYOUT_GENERAL);
  }
  HudBarrier(command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
             to_patch.data(), count);

  hud.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.patch_pipeline);
  const VkDescriptorImageInfo before_ui = {VK_NULL_HANDLE, hud.snapshot.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo after_ui = {VK_NULL_HANDLE, hud.scene_view, read_layout};
  const VkDescriptorImageInfo hud_less = {VK_NULL_HANDLE, copy.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo settings = {hud.frame_buffer, slot_offset, kStatsSlotSize};
  std::array<VkWriteDescriptorSet, 4u> writes = {};
  for (std::uint32_t i = 0u; i < writes.size(); ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &before_ui;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &after_ui;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[2].pImageInfo = &hud_less;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[3].pBufferInfo = &settings;
  hud.push_descriptors(
      command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, hud.patch_layout, 0u,
      static_cast<std::uint32_t>(writes.size()), writes.data());
  hud.dispatch(command_buffer, (hud.width + 7u) / 8u, (hud.height + 7u) / 8u, 1u);

  // AMD reads the copy at the present (FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ); the
  // statistics are read back on the CPU a few frames later.
  std::array<VkImageMemoryBarrier, 2u> done = {
      HudImageBarrier(copy.image, kHudColorRange, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
  };
  count = 1u;
  if (!readable) {
    done[count++] = HudImageBarrier(hud.scene_image, hud.scene_range, 0u,
                                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                    hud.scene_layout);
  }
  HudBarrier(command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
             done.data(), count);
  const VkBufferCopy readback = {slot_offset, slot_offset, sizeof(settings_words)};
  hud.copy_buffer(command_buffer, hud.frame_buffer, hud.stats_buffer, 1u, &readback);
  HudBarrier(command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT, nullptr, 0u,
             VK_PIPELINE_STAGE_HOST_BIT);
  ReplayGameBindingsLocked(command_buffer);
  Checkpoint(command_buffer, Mark::kHudBuildDone, frame);
  hud.copy_frames[frame % kHudSlots] = frame;
}

void FollowPassLocked(VkCommandBuffer command_buffer, const HudActivePass& pass) {
  g_hud.active[command_buffer] = pass;
  g_hud_active_passes.store(static_cast<std::uint32_t>(g_hud.active.size()), std::memory_order_release);
}

const char* DescribeLayout(VkImageLayout layout) {
  switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED: return "undefined";
    case VK_IMAGE_LAYOUT_GENERAL: return "general";
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: return "color attachment";
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return "shader read";
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return "transfer source";
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return "transfer destination";
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return "present";
    default: return "other";
  }
}

// A render pass is about to begin (below ReShade, before it is recorded).
void HudBeforeRenderPass(VkCommandBuffer command_buffer, const VkRenderPassBeginInfo& info) {
  struct Target {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageSubresourceRange range = {};
    TrackedAttachment attachment;
  };
  Target back_buffer;
  Target shared;
  std::uint32_t width = 0u;
  std::uint32_t height = 0u;
  VkExtent2D screen = {};
  VkFormat screen_format = VK_FORMAT_UNDEFINED;
  {
    const std::shared_lock lock(g_track_mutex);
    const auto framebuffer = g_tracked_framebuffers.find(info.framebuffer);
    if (framebuffer == g_tracked_framebuffers.end()) return;
    const auto render_pass = g_tracked_render_passes.find(info.renderPass);
    if (render_pass == g_tracked_render_passes.end()) return;
    const auto& views = framebuffer->second.views;
    const auto& attachments = render_pass->second;
    for (std::size_t i = 0u; i < std::min(views.size(), attachments.size()); ++i) {
      const auto view = g_tracked_views.find(views[i]);
      if (view == g_tracked_views.end()) continue;
      const Target target = {view->second.image, views[i], view->second.range, attachments[i]};
      if (IsBackBufferLocked(view->second.image)) {
        back_buffer = target;
      } else if (shared.image == VK_NULL_HANDLE && attachments[i].color && view->second.format == kSharedHdrFormat
                 && view->second.type == VK_IMAGE_VIEW_TYPE_2D) {
        shared = target;
      }
    }
    width = framebuffer->second.width;
    height = framebuffer->second.height;
    screen = g_back_buffer_extent;
    screen_format = g_back_buffer_format;
  }
  if (back_buffer.image == VK_NULL_HANDLE && shared.image == VK_NULL_HANDLE) return;

  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  if (hud.record_frame != 0u && hud.frame_passes.size() < 24u) {
    const Target& target = back_buffer.image != VK_NULL_HANDLE ? back_buffer : shared;
    auto seen = std::find(hud.seen_images.begin(), hud.seen_images.end(), target.image);
    if (seen == hud.seen_images.end() && hud.seen_images.size() < 32u) {
      hud.seen_images.push_back(target.image);
      seen = hud.seen_images.end() - 1;
    }
    hud.frame_passes.push_back(std::format(
        "{}x{} {} #{} load {} {}->{}{}",
        width,
        height,
        back_buffer.image != VK_NULL_HANDLE ? "back buffer" : "RGBA16F",
        seen != hud.seen_images.end() ? std::distance(hud.seen_images.begin(), seen) : -1,
        static_cast<std::int32_t>(target.attachment.load),
        DescribeLayout(target.attachment.initial),
        DescribeLayout(target.attachment.final_layout),
        hud.armed ? " (armed)" : ""));
  }
  if (back_buffer.image != VK_NULL_HANDLE) {
    FollowPassLocked(command_buffer, {HudPassKind::kBackBuffer, back_buffer.image, back_buffer.range,
                                      back_buffer.attachment.final_layout});
    if (!hud.logged_final_pass && hud.snapshot_frame != 0u) {
      hud.logged_final_pass = true;
      LogHud(reshade::log::level::info,
             std::format("the final pass draws into the back buffer ({}x{}, load op {}, layout {} after it), {} "
                         "command buffer as the UI.",
                         width,
                         height,
                         static_cast<std::int32_t>(back_buffer.attachment.load),
                         DescribeLayout(back_buffer.attachment.final_layout),
                         command_buffer == hud.layout_command_buffer ? "the same" : "another"));
    }
    return;
  }
  if (width != screen.width || height != screen.height) {
    if (hud.armed && !hud.logged_size) {
      hud.logged_size = true;
      LogHud(reshade::log::level::info,
             std::format("a {}x{} RGBA16F render pass after the scene pass is not the screen's size ({}x{}); "
                         "not taken for the UI.",
                         width, height, screen.width, screen.height));
    }
    return;
  }
  if (!hud.armed) {
    if (shared.image == hud.scene_image) {  // more UI: its layout afterwards is followed
      FollowPassLocked(command_buffer, {HudPassKind::kSharedImage, shared.image, shared.range,
                                        shared.attachment.final_layout});
    }
    return;
  }
  if (shared.attachment.load != VK_ATTACHMENT_LOAD_OP_LOAD || shared.attachment.initial == VK_IMAGE_LAYOUT_UNDEFINED) {
    return;  // does not draw over the scene
  }

  // The first render pass over the tone-mapped scene: the UI starts here.
  hud.armed = false;
  hud.snapshot_frame = 0u;
  const std::uint64_t frame = g_last_prepared_frame.load(std::memory_order_acquire);
  if (frame == 0u || frame <= hud.last_built || hud.disabled) return;  // no new upscaled frame
  if (!IsHudLessFormat(screen_format)) {
    if (!hud.logged_format) {
      hud.logged_format = true;
      LogHud(reshade::log::level::info,
             std::format("the back buffer format {} is not handled; frame generation gets no HUD-less copy.",
                         static_cast<std::uint32_t>(screen_format)));
    }
    return;
  }
  if (!InitHudLocked() || !EnsureHudImagesLocked(screen.width, screen.height, screen_format)) return;
  if (hud.scene_image != VK_NULL_HANDLE && hud.scene_image != shared.image) ++hud.window.new_scene_image;
  hud.scene_image = shared.image;
  hud.scene_view = shared.view;
  hud.scene_range = shared.range;
  g_hud_scene_image.store(HandleBits(shared.image), std::memory_order_release);
  ++hud.sequence;
  RecordSnapshotLocked(command_buffer, shared.image, shared.view, shared.range, shared.attachment.initial, frame);
  if (hud.record_frame != 0u && !hud.frame_passes.empty()) hud.frame_passes.back() += " <- scene copied";
  hud.snapshot_frame = frame;
  hud.layout_command_buffer = VK_NULL_HANDLE;
  hud.scene_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  FollowPassLocked(command_buffer, {HudPassKind::kSharedImage, shared.image, shared.range,
                                    shared.attachment.final_layout});
  if (!hud.logged_ui_pass) {
    hud.logged_ui_pass = true;
    LogHud(reshade::log::level::info,
           std::format("the UI pass was found (frame {}): {}x{} RGBA16F, layout {} before and {} after it, {} command "
                       "buffer as the scene pass; the scene is copied before it.",
                       frame,
                       width,
                       height,
                       DescribeLayout(shared.attachment.initial),
                       DescribeLayout(shared.attachment.final_layout),
                       command_buffer == hud.armed_command_buffer ? "the same" : "another"));
  }
}

// A render pass has just ended (below ReShade, after it was recorded).
void HudAfterRenderPass(VkCommandBuffer command_buffer) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const auto found = hud.active.find(command_buffer);
  if (found == hud.active.end()) return;
  const HudActivePass pass = found->second;
  hud.active.erase(found);
  g_hud_active_passes.store(static_cast<std::uint32_t>(hud.active.size()), std::memory_order_release);
  if (!HudReady()) return;
  if (pass.kind == HudPassKind::kSharedImage) {
    if (pass.image == hud.scene_image) {
      hud.layout_command_buffer = command_buffer;
      hud.scene_layout = pass.final_layout;
    }
    return;
  }

  // The final pass has written the back buffer.
  const std::uint64_t frame = hud.snapshot_frame;
  if (frame == 0u) return;
  hud.snapshot_frame = 0u;
  if (frame != g_last_prepared_frame.load(std::memory_order_acquire)) {
    ++hud.window.no_final_pass;  // a newer frame was prepared in between
    return;
  }
  if (hud.layout_command_buffer != command_buffer || hud.scene_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
    ++hud.window.layout_unknown;
    if (!hud.logged_layout) {
      hud.logged_layout = true;
      LogHud(reshade::log::level::info,
             "the final pass is in another command buffer than the UI, or the shared image's layout is not "
             "known there; no copy for that frame.");
    }
    return;
  }
  RecordBuildLocked(command_buffer, pass.image, pass.range, pass.final_layout, frame);
  hud.last_built = frame;
  ++hud.builds;
  ++hud.window.built;
  if (!hud.logged_first_build) {
    hud.logged_first_build = true;
    LogHud(reshade::log::level::info,
           std::format("first copy built (frame {}, shared image layout {} at the final pass); frame generation gets it with "
                       "that frame's present.",
                       frame,
                       DescribeLayout(hud.scene_layout)));
  }
  if (hud.record_frame == frame) {
    ++hud.pass_logs;
    std::string passes;
    for (const auto& pass : hud.frame_passes) passes += (passes.empty() ? "" : " | ") + pass;
    LogHud(reshade::log::level::info,
           std::format("render passes of frame {} with RGBA16F or back buffer targets: {}.", frame, passes));
    hud.record_frame = 0u;
  }
  CheckHudLocked(frame);
}

// A pipeline barrier was recorded; it may change the shared image's layout.
void HudAfterBarrier(VkCommandBuffer command_buffer, std::uint32_t count, const VkImageMemoryBarrier* barriers) {
  const std::uint64_t scene = g_hud_scene_image.load(std::memory_order_acquire);
  if (scene == 0u || barriers == nullptr) return;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (HandleBits(barriers[i].image) != scene) continue;
    const std::lock_guard lock(g_hud_mutex);
    if (g_hud.scene_image == barriers[i].image) {
      g_hud.layout_command_buffer = command_buffer;
      g_hud.scene_layout = barriers[i].newLayout;
    }
  }
}

// A command buffer starts over: render passes left open in it (reset while recording) end.
void HudCommandBufferBegun(VkCommandBuffer command_buffer) {
  if (g_hud_active_passes.load(std::memory_order_acquire) == 0u) return;
  const std::lock_guard lock(g_hud_mutex);
  g_hud.active.erase(command_buffer);
  g_hud_active_passes.store(static_cast<std::uint32_t>(g_hud.active.size()), std::memory_order_release);
}

// The copy for the frame being presented, if it was built. Caller holds g_generation_mutex.
FfxApiResource HudLessForPresentLocked(std::uint64_t frame_id, const Generation& generation) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const std::size_t slot = frame_id % kHudSlots;
  if (hud.disabled || frame_id == 0u || hud.copy_frames[slot] != frame_id || hud.copies[slot].image == VK_NULL_HANDLE
      || hud.width != generation.width || hud.height != generation.height
      || ffxApiGetSurfaceFormatVK(hud.format) != generation.format) {
    ++hud.window.missing;
    return {};
  }
  ++hud.window.sent;
  FfxApiResourceDescription description = {};
  description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
  description.format = generation.format;
  description.width = hud.width;
  description.height = hud.height;
  description.depth = 1u;
  description.mipCount = 1u;
  description.flags = FFX_API_RESOURCE_FLAGS_NONE;
  description.usage = FFX_API_RESOURCE_USAGE_READ_ONLY;
  return ffxApiGetResourceVK(
      reinterpret_cast<void*>(hud.copies[slot].image), description, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
}

// NVIDIA DLSS: the copy for the frame being presented through Streamline, if it was built
// for that frame and fits the swapchain. Ends in SHADER_READ_ONLY_OPTIMAL (RecordBuildLocked).
bool StreamlineHudLessForPresent(std::uint64_t frame_id, VkFormat format, VkExtent2D extent, fg_streamline::TagImage* out) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const std::size_t slot = frame_id % kHudSlots;
  const HudImage& copy = hud.copies[slot];
  if (hud.disabled || frame_id == 0u || hud.copy_frames[slot] != frame_id || copy.image == VK_NULL_HANDLE
      || copy.tag_view == VK_NULL_HANDLE || hud.width != extent.width || hud.height != extent.height
      || hud.format != format) {
    ++hud.window.missing;
    return false;
  }
  ++hud.window.sent;
  out->image = copy.image;
  out->view = copy.tag_view;
  out->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  out->width = hud.width;
  out->height = hud.height;
  out->format = hud.format;
  out->usage = copy.usage;
  out->flags = copy.flags;
  return true;
}

// A new frame generation context numbers its frames from 1 again.
void ResetHudLessFrames() {
  const std::lock_guard lock(g_hud_mutex);
  g_hud.copy_frames = {};
  g_hud.last_built = 0u;
  g_hud.snapshot_frame = 0u;
  g_hud.armed = false;
}

// For the 10 s summary. Caller holds g_generation_mutex.
void LogHudLessSummary(double seconds, const char* user) {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  const HudWindow window = hud.window;
  hud.window = {};
  if (!hud.init_attempted && window.no_ui_pass == 0u && window.missing == 0u) return;
  std::string text = std::format(
      "last {:.1f} s: HUD-less copy built for {} frames and given to {} at {} presents ({} presents of a new "
      "frame without one)",
      seconds,
      window.built,
      user,
      window.sent,
      window.missing);
  if (hud.disabled) text += "; switched off (it did not match the screen image)";
  if (window.no_ui_pass != 0u) text += std::format("; {} scene passes without a UI pass after them", window.no_ui_pass);
  if (window.no_final_pass != 0u) {
    text += std::format("; {} scene copies without the final pass after them", window.no_final_pass);
  }
  if (window.layout_unknown != 0u) {
    text += std::format("; {} final passes skipped (other command buffer or layout unknown)", window.layout_unknown);
  }
  if (window.new_scene_image != 0u) {
    text += std::format("; the UI went into a different image {} times", window.new_scene_image);
  }
  if (window.not_restored != 0u) {
    text += std::format("; game compute bindings not put back {} times", window.not_restored);
  }
  const HudStats stats =
      ReadHudStatsLocked(hud.last_built > kStatsDelay ? HudStatsFrame(hud.last_built - kStatsDelay) : 0u);
  if (stats.valid) text += "; " + DescribeHudStats(stats);
  LogInfo(text + ".");
  if (stats.valid && hud.probe_logs < 6u) {
    ++hud.probe_logs;
    LogInfo("HUD-less copy: " + DescribeHudProbes(stats) + ".");
  }
}

// At device destruction, with the GPU idle.
void DestroyHudLess() {
  const std::lock_guard lock(g_hud_mutex);
  auto& hud = g_hud;
  g_hud_scene_image.store(0u, std::memory_order_release);
  g_hud_active_passes.store(0u, std::memory_order_release);
  const VkDevice device = g_setup.device;
  for (auto& retired : hud.retired) DestroyHudImage(&retired.image);
  DestroyHudImage(&hud.snapshot);
  for (auto& copy : hud.copies) DestroyHudImage(&copy);
  if (hud.stats != nullptr && hud.unmap_memory != nullptr) hud.unmap_memory(device, hud.stats_memory);
  if (hud.stats_buffer != VK_NULL_HANDLE && hud.destroy_buffer != nullptr) {
    hud.destroy_buffer(device, hud.stats_buffer, nullptr);
  }
  if (hud.stats_memory != VK_NULL_HANDLE && hud.free_memory != nullptr) hud.free_memory(device, hud.stats_memory, nullptr);
  if (hud.frame_buffer != VK_NULL_HANDLE && hud.destroy_buffer != nullptr) {
    hud.destroy_buffer(device, hud.frame_buffer, nullptr);
  }
  if (hud.frame_memory != VK_NULL_HANDLE && hud.free_memory != nullptr) hud.free_memory(device, hud.frame_memory, nullptr);
  if (hud.snapshot_pipeline != VK_NULL_HANDLE) hud.destroy_pipeline(device, hud.snapshot_pipeline, nullptr);
  if (hud.patch_pipeline != VK_NULL_HANDLE) hud.destroy_pipeline(device, hud.patch_pipeline, nullptr);
  if (hud.snapshot_layout != VK_NULL_HANDLE) hud.destroy_pipeline_layout(device, hud.snapshot_layout, nullptr);
  if (hud.patch_layout != VK_NULL_HANDLE) hud.destroy_pipeline_layout(device, hud.patch_layout, nullptr);
  if (hud.snapshot_set_layout != VK_NULL_HANDLE) hud.destroy_set_layout(device, hud.snapshot_set_layout, nullptr);
  if (hud.patch_set_layout != VK_NULL_HANDLE) hud.destroy_set_layout(device, hud.patch_set_layout, nullptr);
  if (hud.sampler != VK_NULL_HANDLE) hud.destroy_sampler(device, hud.sampler, nullptr);
  hud = HudLess{};
  const std::unique_lock track_lock(g_track_mutex);
  g_tracked_views.clear();
  g_tracked_framebuffers.clear();
  g_tracked_render_passes.clear();
  g_back_buffers.clear();
}

// -- Entry points below ReShade (FrameGeneration on only) --

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateImageView(
    VkDevice device, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkImageView* view) {
  const auto next = NextFunction<PFN_vkCreateImageView>(Next::kCreateImageView);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  // A view of AMD's stand-in image for an SDR (mutable-format) swapchain: AMD's image also
  // allows storage, which a view format such as B8G8R8A8_SRGB does not support, so the view
  // gets the usage the game asked the swapchain for, as on a real swapchain image.
  const VkImageViewCreateInfo* use = info;
  VkImageViewCreateInfo limited = {};
  VkImageViewUsageCreateInfo view_usage = {};
  if (info != nullptr && info->image != VK_NULL_HANDLE) {
    VkImageUsageFlags usage = 0u;
    {
      const std::shared_lock lock(g_track_mutex);
      usage = BackBufferViewUsageLocked(info->image);
    }
    if (usage != 0u && !HasStructure(info->pNext, VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO)) {
      view_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
      view_usage.pNext = info->pNext;
      view_usage.usage = usage;
      limited = *info;
      limited.pNext = &view_usage;
      use = &limited;
    }
  }
  const VkResult result = next(device, use, allocator, view);
  if (result == VK_SUCCESS && info != nullptr && view != nullptr && *view != VK_NULL_HANDLE) TrackView(*view, *info);
  return result;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroyImageView(
    VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator) {
  if (view != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_track_mutex);
    g_tracked_views.erase(view);
  }
  const auto next = NextFunction<PFN_vkDestroyImageView>(Next::kDestroyImageView);
  if (next != nullptr) next(device, view, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateFramebuffer(
    VkDevice device, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks* allocator,
    VkFramebuffer* framebuffer) {
  const auto next = NextFunction<PFN_vkCreateFramebuffer>(Next::kCreateFramebuffer);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(device, info, allocator, framebuffer);
  if (result == VK_SUCCESS && info != nullptr && framebuffer != nullptr && *framebuffer != VK_NULL_HANDLE) {
    TrackFramebuffer(*framebuffer, *info);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroyFramebuffer(
    VkDevice device, VkFramebuffer framebuffer, const VkAllocationCallbacks* allocator) {
  if (framebuffer != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_track_mutex);
    g_tracked_framebuffers.erase(framebuffer);
  }
  const auto next = NextFunction<PFN_vkDestroyFramebuffer>(Next::kDestroyFramebuffer);
  if (next != nullptr) next(device, framebuffer, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateRenderPass(
    VkDevice device, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks* allocator,
    VkRenderPass* render_pass) {
  const auto next = NextFunction<PFN_vkCreateRenderPass>(Next::kCreateRenderPass);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(device, info, allocator, render_pass);
  if (result == VK_SUCCESS && info != nullptr && render_pass != nullptr && *render_pass != VK_NULL_HANDLE) {
    TrackRenderPass(*render_pass, *info);
  }
  return result;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroyRenderPass(
    VkDevice device, VkRenderPass render_pass, const VkAllocationCallbacks* allocator) {
  if (render_pass != VK_NULL_HANDLE) {
    const std::unique_lock lock(g_track_mutex);
    g_tracked_render_passes.erase(render_pass);
  }
  const auto next = NextFunction<PFN_vkDestroyRenderPass>(Next::kDestroyRenderPass);
  if (next != nullptr) next(device, render_pass, allocator);
}

VKAPI_ATTR void VKAPI_CALL LowerCmdBeginRenderPass(
    VkCommandBuffer command_buffer, const VkRenderPassBeginInfo* info, VkSubpassContents contents) {
  if (info != nullptr && HudReady()) HudBeforeRenderPass(command_buffer, *info);
  const auto next = NextFunction<PFN_vkCmdBeginRenderPass>(Next::kCmdBeginRenderPass);
  if (next != nullptr) next(command_buffer, info, contents);
}

VKAPI_ATTR void VKAPI_CALL LowerCmdEndRenderPass(VkCommandBuffer command_buffer) {
  const auto next = NextFunction<PFN_vkCmdEndRenderPass>(Next::kCmdEndRenderPass);
  if (next != nullptr) next(command_buffer);
  if (g_hud_active_passes.load(std::memory_order_acquire) != 0u) HudAfterRenderPass(command_buffer);
}

VKAPI_ATTR void VKAPI_CALL LowerCmdPipelineBarrier(
    VkCommandBuffer command_buffer,
    VkPipelineStageFlags source_stages,
    VkPipelineStageFlags destination_stages,
    VkDependencyFlags dependency_flags,
    std::uint32_t memory_barrier_count,
    const VkMemoryBarrier* memory_barriers,
    std::uint32_t buffer_barrier_count,
    const VkBufferMemoryBarrier* buffer_barriers,
    std::uint32_t image_barrier_count,
    const VkImageMemoryBarrier* image_barriers) {
  const auto next = NextFunction<PFN_vkCmdPipelineBarrier>(Next::kCmdPipelineBarrier);
  if (next != nullptr) {
    next(command_buffer, source_stages, destination_stages, dependency_flags, memory_barrier_count,
         memory_barriers, buffer_barrier_count, buffer_barriers, image_barrier_count, image_barriers);
  }
  if (image_barrier_count != 0u && g_hud_scene_image.load(std::memory_order_relaxed) != 0u) {
    HudAfterBarrier(command_buffer, image_barrier_count, image_barriers);
  }
}

// Waits for AMD's presents, then destroys the context and the swapchain (AMD's order).
// Caller holds the runtime mutex.
void DestroyProxyLocked(Runtime* runtime, Proxy* proxy, const VkAllocationCallbacks* allocator) {
  ForgetBackBuffers(proxy->handle);
  DWORD fault = 0u;
  // Frame generation is switched off for this swapchain first (AMD's shutdown order);
  // the context is kept for the next swapchain.
  DetachGenerationFrom(runtime, proxy->handle);
  if (proxy->context != nullptr) {
    ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK wait = {};
    wait.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
    const auto waited = GuardedDispatch(runtime->dispatch, &proxy->context, &wait.header, &fault);
    if (waited != FFX_API_RETURN_OK) {
      LogWarning("waiting for the last presents before destroying returned " + DescribeResult(waited, fault));
    }
    const auto destroyed = GuardedDestroy(runtime->destroy, &proxy->context, &fault);
    if (destroyed != FFX_API_RETURN_OK) {
      LogWarning("destroying the swapchain context returned " + DescribeResult(destroyed, fault));
    }
    proxy->context = nullptr;
  }
  if (proxy->functions.pOutDestroySwapchainFFXAPI != nullptr
      && !GuardedDestroySwapchain(
          proxy->functions.pOutDestroySwapchainFFXAPI, proxy->device, proxy->handle, allocator, &fault)) {
    LogError(std::format("destroying the frame generation swapchain crashed (exception 0x{:08X})", fault));
  }
}

std::atomic<bool> g_logged_old_swapchain{false};

// ---- Swapchain entry points below ReShade -------------------------------------------------

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* create_info,
    const VkAllocationCallbacks* allocator,
    VkSwapchainKHR* swapchain) {
  const auto next = NextFunction<PFN_vkCreateSwapchainKHR>(Next::kCreateSwapchain);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  // NVIDIA DLSS: the device goes to Streamline at the first swapchain (the device is fully
  // set up by now; see fg_streamline::ConnectDevice).
  if (g_setup.streamline && g_device_ready.load(std::memory_order_acquire) && device == g_setup.device
      && g_setup.streamline_connect != nullptr
      && !g_streamline_connect_called.exchange(true, std::memory_order_acq_rel)) {
    g_setup.streamline_connect();
  }
  // NVIDIA DLSS: the game's HDR swapchain through Streamline's.
  if (g_setup.streamline && g_device_ready.load(std::memory_order_acquire) && device == g_setup.device
      && create_info != nullptr && swapchain != nullptr) {
    return CreateThroughStreamline(next, device, create_info, allocator, swapchain);
  }
  if (!g_device_ready.load(std::memory_order_acquire) || device != g_setup.device
      || create_info == nullptr || swapchain == nullptr || g_setup.streamline) {
    return next(device, create_info, allocator, swapchain);
  }
  auto& runtime = GetRuntime();
  const std::lock_guard lock(runtime.mutex);
  if (!runtime.load_attempted) {
    runtime.load_attempted = true;
    runtime.available = LoadRuntimeLocked(&runtime);
    LogInfo(runtime.available ? "AMD runtime loaded." : "AMD runtime not available.");
  }
  // A frame generation swapchain being replaced (oldSwapchain) is retired first, whatever
  // becomes of the new one: the driver must never get AMD's handle as oldSwapchain. From
  // here on, every path creates from `info`.
  VkSwapchainCreateInfoKHR info = *create_info;
  bool replaces_normal = false;
  if (info.oldSwapchain != VK_NULL_HANDLE) {
    Proxy old;
    if (TakeProxy(info.oldSwapchain, &old)) {
      // AMD would destroy the old swapchain as a real one, so retire it here instead;
      // the game's later vkDestroySwapchainKHR on it becomes a no-op.
      DestroyProxyLocked(&runtime, &old, allocator);
      {
        const std::lock_guard proxy_lock(g_proxy_mutex);
        g_retired.push_back(old.handle);  // its private data stays until it is destroyed
        UpdateCountsLocked();
      }
      info.oldSwapchain = VK_NULL_HANDLE;
      LogInfo("the old frame generation swapchain was retired early (replaced via oldSwapchain).");
    } else {
      replaces_normal = true;
    }
  }
  if (!runtime.available || runtime.disabled) {
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }
  if (replaces_normal) {
    LogOnce(g_logged_old_swapchain,
            reshade::log::level::info,
            "a swapchain that replaces a normal swapchain stays normal.");
    SetIdleReason("Not running for this window (restart the game; see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  // SDR: a mutable-format swapchain. AMD's images get the flag and the game's view formats
  // while AMD's swapchain is created (AmdCreateImage).
  const bool mutable_format = (info.flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0u;
  std::vector<VkFormat> view_formats;
  if (mutable_format) {
    for (const auto* item = static_cast<const VkBaseInStructure*>(info.pNext); item != nullptr; item = item->pNext) {
      if (item->sType != VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) continue;
      const auto* list = reinterpret_cast<const VkImageFormatListCreateInfo*>(item);
      if (list->pViewFormats != nullptr) {
        view_formats.assign(list->pViewFormats, list->pViewFormats + list->viewFormatCount);
      }
    }
    if (!view_formats.empty()
        && std::find(view_formats.begin(), view_formats.end(), info.imageFormat) == view_formats.end()) {
      view_formats.push_back(info.imageFormat);
    }
  }

  ffxCreateContextDescFrameGenerationSwapChainVersionVK version = {};
  version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
  version.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;
  VkSwapchainKHR created = VK_NULL_HANDLE;
  ffxCreateContextDescFrameGenerationSwapChainVK desc = {};
  desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
  desc.header.pNext = &version.header;
  desc.physicalDevice = runtime.app_physical_device;
  desc.device = device;
  desc.swapchain = &created;
  desc.allocator = const_cast<VkAllocationCallbacks*>(allocator);
  desc.createInfo = info;
  desc.gameQueue = {g_setup.game_queue, g_setup.game_family, nullptr};
  desc.asyncComputeQueue = {VK_NULL_HANDLE, 0u, nullptr};
  desc.presentQueue = {g_setup.present_queue, g_setup.present_family, nullptr};
  desc.imageAcquireQueue = {g_setup.acquire_queue, g_setup.acquire_family, nullptr};

  ffxContext context = nullptr;
  DWORD fault = 0u;
  const MemoryUse memory_before = QueryMemoryUse();
  g_mutable_images = MutableImageRequest{};
  if (mutable_format) {
    g_mutable_images.active = true;
    g_mutable_images.format = info.imageFormat;
    g_mutable_images.extent = info.imageExtent;
    g_mutable_images.view_formats = view_formats;
  }
  const auto created_result = GuardedCreate(runtime.create, &context, &desc.header, &fault);
  const MutableImageRequest mutable_images = g_mutable_images;
  g_mutable_images = MutableImageRequest{};
  if (created_result != FFX_API_RETURN_OK || created == VK_NULL_HANDLE || context == nullptr) {
    LogError("could not create the frame generation swapchain (" + DescribeResult(created_result, fault)
             + "); using a normal swapchain.");
    if (created_result == kSehFault) runtime.disabled = true;
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  Proxy proxy;
  proxy.handle = created;
  proxy.device = device;
  proxy.context = context;
  proxy.extent = info.imageExtent;
  proxy.format = info.imageFormat;
  proxy.color_space = info.imageColorSpace;
  if (mutable_format) {
    // AMD's stand-in images are made with transfer, sampled, storage and colour use.
    constexpr VkImageUsageFlags kStandInUsage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    proxy.view_usage = info.imageUsage & kStandInUsage;
  }
  proxy.functions.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
  const auto queried = GuardedQuery(runtime.query, &proxy.context, &proxy.functions.header, &fault);
  const auto& f = proxy.functions;
  if (queried != FFX_API_RETURN_OK || f.pOutDestroySwapchainFFXAPI == nullptr
      || f.pOutGetSwapchainImagesKHR == nullptr || f.pOutAcquireNextImageKHR == nullptr
      || f.pOutQueuePresentKHR == nullptr) {
    LogError("the frame generation swapchain did not provide its functions ("
             + DescribeResult(queried, fault) + "); frame generation is off for this session.");
    DestroyProxyLocked(&runtime, &proxy, allocator);
    runtime.disabled = true;
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  // The swapchain must come from the DLL whose imports were routed below ReShade; a
  // driver-provided one would send its Vulkan calls through ReShade.
  HMODULE provider = nullptr;
  (void)GetModuleHandleExW(
      GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
      reinterpret_cast<LPCWSTR>(f.pOutQueuePresentKHR),
      &provider);
  if (provider != runtime.frame_generation) {
    LogError("the frame generation swapchain came from " + ModuleName(provider)
             + " instead of amd_fidelityfx_framegeneration_vk.dll; frame generation is off for this "
               "session.");
    DestroyProxyLocked(&runtime, &proxy, allocator);
    runtime.disabled = true;
    SetIdleReason("Not available (see ReShade.log)");
    return next(device, &info, allocator, swapchain);
  }

  // SDR: every stand-in image the game gets must allow the game's view formats; if AMD's
  // images were not seen being created, the swapchain stays normal.
  if (mutable_format) {
    std::string formats;
    for (const VkFormat format : view_formats) {
      formats += formats.empty() ? "" : ", ";
      formats += std::to_string(static_cast<std::uint32_t>(format));
    }
    if (mutable_images.patched < info.minImageCount) {
      LogError(std::format(
          "SDR swapchain {}x{} (format {}): only {} of AMD's images could be made mutable-format; "
          "using a normal swapchain.",
          info.imageExtent.width, info.imageExtent.height, static_cast<std::uint32_t>(info.imageFormat),
          mutable_images.patched));
      DestroyProxyLocked(&runtime, &proxy, allocator);
      SetIdleReason("Not running on SDR (see ReShade.log)");
      return next(device, &info, allocator, swapchain);
    }
    LogInfo(std::format(
        "SDR swapchain {}x{} (format {}, usage 0x{:X}): {} of AMD's images made mutable-format (view "
        "formats {}{}); the game's views of them get usage 0x{:X}.",
        info.imageExtent.width, info.imageExtent.height, static_cast<std::uint32_t>(info.imageFormat),
        static_cast<std::uint32_t>(info.imageUsage), mutable_images.patched,
        formats.empty() ? "any compatible" : formats,
        mutable_images.without_list > 0u ? std::format("; {} without the list", mutable_images.without_list) : "",
        static_cast<std::uint32_t>(proxy.view_usage)));
  }

  ffxQueryGetProviderVersion provider_version = {};
  provider_version.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
  const bool have_version =
      GuardedQuery(runtime.query, &proxy.context, &provider_version.header, &fault) == FFX_API_RETURN_OK
      && provider_version.versionName != nullptr;

  {
    const std::lock_guard proxy_lock(g_proxy_mutex);
    g_proxies.push_back(proxy);
    UpdateCountsLocked();
  }
  *swapchain = created;
  std::string chain;
  for (auto* next_info = static_cast<const VkBaseInStructure*>(create_info->pNext); next_info != nullptr;
       next_info = next_info->pNext) {
    chain += chain.empty() ? "" : ", ";
    chain += std::to_string(static_cast<std::uint32_t>(next_info->sType));
    // VkSurfaceFullScreenExclusiveInfoEXT (vulkan_win32.h): sType, pNext, fullScreenExclusive.
    if (static_cast<std::uint32_t>(next_info->sType) == 1000255000u) {
      struct FullScreenExclusiveInfo {
        VkStructureType sType;
        const void* pNext;
        std::int32_t mode;
      };
      static constexpr std::array<const char*, 4u> kModes = {
          "default", "allowed", "disallowed", "application-controlled"};
      const std::int32_t mode = reinterpret_cast<const FullScreenExclusiveInfo*>(next_info)->mode;
      chain += std::format(
          " (full-screen exclusive: {})",
          mode >= 0 && mode < 4 ? kModes[static_cast<std::size_t>(mode)] : "?");
    }
  }
  LogInfo(std::format(
      "frame generation swapchain created: {}x{} format {} color space {}, {} images, present "
      "mode {}, version {}, create extensions: {}; video memory in use {} before, {} after; {}.",
      info.imageExtent.width,
      info.imageExtent.height,
      static_cast<std::uint32_t>(info.imageFormat),
      static_cast<std::uint32_t>(info.imageColorSpace),
      info.minImageCount,
      static_cast<std::uint32_t>(info.presentMode),
      have_version ? provider_version.versionName : "unknown",
      chain.empty() ? "none" : chain,
      DescribeUsed(memory_before),
      DescribeUsed(QueryMemoryUse()),
      DescribeMemoryUse(QueryMemoryUse())));
  // AMD's first calls and the game's first presents and acquires on each new swapchain go
  // to the log.
  g_count_create_semaphore.Reset();
  g_count_get_counter.Reset();
  g_count_wait_semaphores.Reset();
  g_count_queue_submit.Reset();
  g_present_log_budget.store(kLoggedSwapchainCalls, std::memory_order_relaxed);
  g_acquire_log_budget.store(kLoggedSwapchainCalls, std::memory_order_relaxed);
  SetIdleReason({});
  CreateGenerationLocked(&runtime, proxy);
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL LowerDestroySwapchainKHR(
    VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks* allocator) {
  const auto next = NextFunction<PFN_vkDestroySwapchainKHR>(Next::kDestroySwapchain);
  if (FindStreamlineSwapchain(swapchain, nullptr)) {
    fg_streamline::SwapchainFunctions streamline;
    {
      const std::lock_guard lock(g_sl_swapchain_mutex);
      std::erase_if(g_sl_swapchains, [swapchain](const StreamlineSwapchain& entry) { return entry.handle == swapchain; });
      UpdateStreamlineCountsLocked();
    }
    {
      const std::lock_guard proxy_lock(g_proxy_mutex);
      ErasePrivateDataLocked(swapchain);
    }
    ForgetBackBuffers(swapchain);
    if (fg_streamline::GetSwapchainFunctions(&streamline)) {
      fg_streamline::BeforeSwapchainChange();  // generation off first
      streamline.destroy(device, swapchain, allocator);
    }
    LogInfo(std::format("Streamline swapchain 0x{:X} destroyed.", reinterpret_cast<std::uintptr_t>(swapchain)));
    return;
  }
  if (swapchain != VK_NULL_HANDLE && g_device_ready.load(std::memory_order_acquire)) {
    auto& runtime = GetRuntime();
    const std::lock_guard lock(runtime.mutex);
    {
      const std::lock_guard proxy_lock(g_proxy_mutex);
      const auto retired = std::find(g_retired.begin(), g_retired.end(), swapchain);
      if (retired != g_retired.end()) {
        g_retired.erase(retired);
        ErasePrivateDataLocked(swapchain);
        UpdateCountsLocked();
        return;
      }
    }
    Proxy proxy;
    if (TakeProxy(swapchain, &proxy)) {
      DestroyProxyLocked(&runtime, &proxy, allocator);
      {
        const std::lock_guard proxy_lock(g_proxy_mutex);
        ErasePrivateDataLocked(swapchain);
      }
      LogInfo("frame generation swapchain destroyed.");
      return;
    }
  }
  if (next != nullptr) next(device, swapchain, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerGetSwapchainImagesKHR(
    VkDevice device, VkSwapchainKHR swapchain, std::uint32_t* count, VkImage* images) {
  StreamlineSwapchain entry;
  if (FindStreamlineSwapchain(swapchain, &entry)) {
    fg_streamline::SwapchainFunctions streamline;
    if (!fg_streamline::GetSwapchainFunctions(&streamline)) return VK_ERROR_INITIALIZATION_FAILED;
    const VkResult result = streamline.get_images(device, swapchain, count, images);
    if (images != nullptr && count != nullptr && result >= 0) {
      RememberStreamlineBackBuffers(swapchain, images, *count, entry.format, entry.extent);  // HUD-less copy
    }
    if (images != nullptr && count != nullptr) {
      static std::atomic<std::uint32_t> logged{0u};
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 3u) {
        LogInfo(std::format(
            "Streamline swapchain 0x{:X}: {} image(s) for the game (result {}).",
            reinterpret_cast<std::uintptr_t>(swapchain),
            *count,
            static_cast<int>(result)));
      }
    }
    return result;
  }
  Proxy proxy;
  if (FindProxy(swapchain, &proxy)) {
    const VkResult result = proxy.functions.pOutGetSwapchainImagesKHR(device, swapchain, count, images);
    if ((result == VK_SUCCESS || result == VK_INCOMPLETE) && images != nullptr && count != nullptr) {
      RememberBackBuffers(proxy, images, *count);  // for the HUD-less copy
    }
    return result;
  }
  const auto next = NextFunction<PFN_vkGetSwapchainImagesKHR>(Next::kGetSwapchainImages);
  return next != nullptr ? next(device, swapchain, count, images) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerAcquireNextImageKHR(
    VkDevice device,
    VkSwapchainKHR swapchain,
    std::uint64_t timeout,
    VkSemaphore semaphore,
    VkFence fence,
    std::uint32_t* image_index) {
  if (FindStreamlineSwapchain(swapchain, nullptr)) {
    fg_streamline::SwapchainFunctions streamline;
    if (!fg_streamline::GetSwapchainFunctions(&streamline)) return VK_ERROR_INITIALIZATION_FAILED;
    return streamline.acquire(device, swapchain, timeout, semaphore, fence, image_index);
  }
  Proxy proxy;
  if (FindProxy(swapchain, &proxy)) {
    const bool logged = g_acquire_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0;
    if (logged) {
      LogInfo(std::format(
          "game acquire on the frame generation swapchain: semaphore 0x{:X}, fence 0x{:X}, thread {} ...",
          reinterpret_cast<std::uintptr_t>(semaphore),
          reinterpret_cast<std::uintptr_t>(fence),
          GetCurrentThreadId()));
    }
    const VkResult result = proxy.functions.pOutAcquireNextImageKHR(
        device, swapchain, timeout, semaphore, fence, image_index);
    if (logged) {
      LogInfo(std::format(
          "... acquire returned {}, image {}.",
          static_cast<std::int32_t>(result),
          image_index != nullptr ? *image_index : UINT32_MAX));
    }
    return result;
  }
  const auto next = NextFunction<PFN_vkAcquireNextImageKHR>(Next::kAcquireNextImage);
  return next != nullptr ? next(device, swapchain, timeout, semaphore, fence, image_index)
                         : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerAcquireNextImage2KHR(
    VkDevice device, const VkAcquireNextImageInfoKHR* acquire_info, std::uint32_t* image_index) {
  // Streamline has no vkAcquireNextImage2KHR: its vkAcquireNextImageKHR takes the same.
  if (acquire_info != nullptr && FindStreamlineSwapchain(acquire_info->swapchain, nullptr)) {
    fg_streamline::SwapchainFunctions streamline;
    if (!fg_streamline::GetSwapchainFunctions(&streamline)) return VK_ERROR_INITIALIZATION_FAILED;
    return streamline.acquire(
        device,
        acquire_info->swapchain,
        acquire_info->timeout,
        acquire_info->semaphore,
        acquire_info->fence,
        image_index);
  }
  Proxy proxy;
  if (acquire_info != nullptr && FindProxy(acquire_info->swapchain, &proxy)) {
    return proxy.functions.pOutAcquireNextImageKHR(
        device,
        acquire_info->swapchain,
        acquire_info->timeout,
        acquire_info->semaphore,
        acquire_info->fence,
        image_index);
  }
  const auto next = NextFunction<PFN_vkAcquireNextImage2KHR>(Next::kAcquireNextImage2);
  return next != nullptr ? next(device, acquire_info, image_index) : VK_ERROR_INITIALIZATION_FAILED;
}

std::atomic<bool> g_logged_present_next{false};
std::atomic<bool> g_logged_present_queue{false};
std::atomic<bool> g_logged_present_split{false};

// Presents one swapchain of `present_info` (index `index`) through AMD's swapchain.
VkResult PresentOne(
    VkQueue queue, const VkPresentInfoKHR& present_info, std::uint32_t index, bool wait, const Proxy& proxy) {
  VkPresentInfoKHR single = {};
  single.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  single.pNext = nullptr;  // AMD's swapchain does not take present extensions
  single.waitSemaphoreCount = wait ? present_info.waitSemaphoreCount : 0u;
  single.pWaitSemaphores = wait ? present_info.pWaitSemaphores : nullptr;
  single.swapchainCount = 1u;
  single.pSwapchains = &present_info.pSwapchains[index];
  single.pImageIndices = &present_info.pImageIndices[index];
  single.pResults = nullptr;
  return proxy.functions.pOutQueuePresentKHR(queue, &single);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* present_info) {
  const auto next = NextFunction<PFN_vkQueuePresentKHR>(Next::kQueuePresent);
  // NVIDIA DLSS: a present that includes one of Streamline's swapchains goes to Streamline
  // whole (it passes any other swapchain on to the driver itself).
  if (present_info != nullptr && g_sl_swapchain_count.load(std::memory_order_acquire) != 0u) {
    bool streamline_swapchain = false;
    for (std::uint32_t i = 0u; i < present_info->swapchainCount && !streamline_swapchain; ++i) {
      streamline_swapchain = FindStreamlineSwapchain(present_info->pSwapchains[i], nullptr);
    }
    fg_streamline::SwapchainFunctions streamline;
    if (streamline_swapchain && fg_streamline::GetSwapchainFunctions(&streamline)) {
      // The frame this present shows, and its PC Latency markers (step 4).
      const bool inputs = StreamlineInputsReady();
      std::uint64_t frame_id = 0u;
      if (inputs) {
        const StreamlinePick pick = PickStreamlineFrame();
        frame_id = pick.id;
        // The frame without the UI (step 4c): DLSS-G interpolates that and keeps the UI sharp.
        if (pick.fresh) {
          StreamlineSwapchain entry;
          bool found = false;
          for (std::uint32_t i = 0u; i < present_info->swapchainCount && !found; ++i) {
            found = FindStreamlineSwapchain(present_info->pSwapchains[i], &entry);
          }
          fg_streamline::TagImage hud_less;
          const bool have = found && StreamlineHudLessForPresent(pick.id, entry.format, entry.extent, &hud_less);
          // The picture's area when it does not fill the screen (Dec 6 2026; Vanilla 16:9 on 21:9).
          fg_streamline::PictureArea area;
          const bool part = found && PictureAreaFor(entry.extent, &area);
          fg_streamline::SetHudLessTag(pick.id, have ? &hud_less : nullptr, part ? &area : nullptr);
        }
        // Generation on or off for this present (step 4b).
        fg_streamline::BeforePresent(pick.id, pick.fresh, pick.reset, pick.render_width, pick.render_height);
        fg_streamline::SetMarker(fg_streamline::Marker::kRenderSubmitEnd, frame_id);
        fg_streamline::SetMarker(fg_streamline::Marker::kPresentStart, frame_id);
      }
      const VkResult result = streamline.present(queue, present_info);
      if (inputs) {
        fg_streamline::SetMarker(fg_streamline::Marker::kPresentEnd, frame_id);
        const std::uint64_t next_id = PeekStreamlineNextId();
        g_sl_simulation_id.store(next_id, std::memory_order_release);
        g_sl_frame_started.store(true, std::memory_order_release);
        fg_streamline::AfterPresent(next_id, result);
        LogStreamlineFrames();
      }
      static std::atomic<std::uint32_t> logged{0u};
      static std::atomic<std::uint32_t> failures{0u};
      if (logged.fetch_add(1u, std::memory_order_relaxed) < 3u
          || (result < 0 && failures.fetch_add(1u, std::memory_order_relaxed) < 10u)) {
        LogInfo(std::format(
            "present through Streamline: result {} (thread {}, {}).",
            static_cast<int>(result),
            GetCurrentThreadId(),
            DescribeQueue(queue)));
      }
      return result;
    }
  }
  if (present_info == nullptr || g_proxy_count.load(std::memory_order_acquire) == 0u) {
    return next != nullptr ? next(queue, present_info) : VK_ERROR_INITIALIZATION_FAILED;
  }
  std::uint32_t proxies = 0u;
  for (std::uint32_t i = 0u; i < present_info->swapchainCount; ++i) {
    if (FindProxy(present_info->pSwapchains[i], nullptr)) ++proxies;
  }
  if (proxies == 0u) return next != nullptr ? next(queue, present_info) : VK_ERROR_INITIALIZATION_FAILED;
  RefreshAmdHdrPeak(*present_info);  // Peak Brightness changed in the overlay (Dec 5 2026 code review)

  if (present_info->pNext != nullptr) {
    std::string types;
    for (auto* chained = static_cast<const VkBaseInStructure*>(present_info->pNext); chained != nullptr;
         chained = chained->pNext) {
      if (!types.empty()) types += ", ";
      types += std::to_string(static_cast<std::uint32_t>(chained->sType));
    }
    LogOnce(g_logged_present_next,
            reshade::log::level::warning,
            "present extensions are not passed to the frame generation swapchain (structure types "
                + types + ").");
  }
  if (queue != g_setup.game_queue) {
    LogOnce(g_logged_present_queue,
            reshade::log::level::warning,
            "the game presented from a queue other than the one the frame generation swapchain was "
            "set up with.");
  }

  // A present fence (VK_EXT_swapchain_maintenance1) is signalled by an empty submit on
  // the same queue after the present, as AMD's swapchain does not take it.
  const VkFence* present_fences = nullptr;
#ifdef VK_EXT_swapchain_maintenance1
  for (auto* chained = static_cast<const VkBaseInStructure*>(present_info->pNext); chained != nullptr;
       chained = chained->pNext) {
    if (chained->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
      present_fences = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(chained)->pFences;
    }
  }
#endif

  VkResult combined = VK_SUCCESS;
  bool waited = false;
  for (std::uint32_t i = 0u; i < present_info->swapchainCount; ++i) {
    VkResult result = VK_SUCCESS;
    Proxy proxy;
    if (FindProxy(present_info->pSwapchains[i], &proxy)) {
      // Frame generation: choose this present's frame and configure AMD's swapchain, then
      // present under the same lock (AMD records the in-between frame inside the present).
      std::unique_lock generation_lock(g_generation_mutex, std::defer_lock);
      if (g_generation_ready.load(std::memory_order_acquire)) {
        generation_lock.lock();
        if (g_generation.context != nullptr && g_generation.swapchain == proxy.handle) {
          ConfigureForPresentLocked(&g_generation);
        } else {
          generation_lock.unlock();
        }
      }
      const bool logged = g_present_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0;
      if (logged) {
        LogInfo(std::format(
            "game present on the frame generation swapchain: image {}, waits {} ({}), {}, frame "
            "generation {}, thread {} ...",
            present_info->pImageIndices != nullptr ? present_info->pImageIndices[i] : UINT32_MAX,
            !waited ? present_info->waitSemaphoreCount : 0u,
            !waited ? DescribeHandles(present_info->pWaitSemaphores, present_info->waitSemaphoreCount)
                    : std::string("none"),
            DescribeQueue(queue),
            generation_lock.owns_lock() ? (g_generation.enabled ? "on" : "off") : "not attached",
            GetCurrentThreadId()));
      }
      result = PresentOne(queue, *present_info, i, !waited, proxy);
      if (logged) LogInfo(std::format("... present returned {}.", static_cast<std::int32_t>(result)));
      if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("the game's present");
      if (generation_lock.owns_lock()) {
        UpdateWindowsLocked(&g_generation);
        generation_lock.unlock();
      }
      if (MarkFirstPresent(proxy.handle)) {
        LogInfo(std::format(
            "first present through the frame generation swapchain (result {}).",
            static_cast<std::int32_t>(result)));
      }
    } else if (next != nullptr) {
      if (present_info->swapchainCount > 1u) {
        LogOnce(g_logged_present_split,
                reshade::log::level::warning,
                "a present of several swapchains was split between frame generation and normal "
                "swapchains.");
      }
      VkPresentInfoKHR single = *present_info;
      single.pNext = nullptr;
      single.waitSemaphoreCount = waited ? 0u : present_info->waitSemaphoreCount;
      single.pWaitSemaphores = waited ? nullptr : present_info->pWaitSemaphores;
      single.swapchainCount = 1u;
      single.pSwapchains = &present_info->pSwapchains[i];
      single.pImageIndices = &present_info->pImageIndices[i];
      single.pResults = nullptr;
      result = next(queue, &single);
    }
    waited = true;
    if (present_fences != nullptr && present_fences[i] != VK_NULL_HANDLE && g_next_queue_submit != nullptr) {
      (void)g_next_queue_submit(queue, 0u, nullptr, present_fences[i]);
    }
    if (present_info->pResults != nullptr) present_info->pResults[i] = result;
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  return combined;
}

std::atomic<bool> g_logged_hdr{false};

VKAPI_ATTR void VKAPI_CALL LowerSetHdrMetadataEXT(
    VkDevice device,
    std::uint32_t count,
    const VkSwapchainKHR* swapchains,
    const VkHdrMetadataEXT* metadata) {
  const auto next = NextFunction<PFN_vkSetHdrMetadataEXT>(Next::kSetHdrMetadata);
  for (std::uint32_t i = 0u; i < count && swapchains != nullptr && metadata != nullptr; ++i) {
    if (IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(swapchains[i]))) {
      LogOnce(g_logged_hdr,
              reshade::log::level::warning,
              "HDR metadata for Streamline's swapchain handle is not passed to the driver.");
      continue;
    }
    Proxy proxy;
    if (FindProxy(swapchains[i], &proxy)) {
      g_game_sent_hdr_metadata.store(true, std::memory_order_relaxed);  // the game's own range from now on
      if (!g_logged_hdr.exchange(true, std::memory_order_relaxed)) {
        LogInfo(std::format(
            "HDR metadata passed to the frame generation swapchain: max luminance {:.0f} nits, max "
            "content light {:.0f} nits.",
            metadata[i].maxLuminance,
            metadata[i].maxContentLightLevel));
      }
      if (proxy.functions.pOutSetHdrMetadataEXT != nullptr) {
        proxy.functions.pOutSetHdrMetadataEXT(device, 1u, &swapchains[i], &metadata[i]);
      }
    } else if (next != nullptr) {
      next(device, 1u, &swapchains[i], &metadata[i]);
    }
  }
}

VKAPI_ATTR VkResult VKAPI_CALL LowerGetSwapchainStatusKHR(VkDevice device, VkSwapchainKHR swapchain) {
  if (FindProxy(swapchain, nullptr) || IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(swapchain))) {
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkGetSwapchainStatusKHR>(Next::kGetSwapchainStatus);
  return next != nullptr ? next(device, swapchain) : VK_SUCCESS;
}

#ifdef VK_EXT_swapchain_maintenance1
std::atomic<bool> g_logged_release{false};
VKAPI_ATTR VkResult VKAPI_CALL LowerReleaseSwapchainImagesEXT(
    VkDevice device, const VkReleaseSwapchainImagesInfoEXT* release_info) {
  if (release_info != nullptr
      && (FindProxy(release_info->swapchain, nullptr)
          || IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(release_info->swapchain)))) {
    LogOnce(g_logged_release,
            reshade::log::level::warning,
            "vkReleaseSwapchainImagesEXT on the frame generation swapchain was ignored.");
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkReleaseSwapchainImagesEXT>(Next::kReleaseSwapchainImages);
  return next != nullptr ? next(device, release_info) : VK_SUCCESS;
}
#endif

#ifdef VK_KHR_present_wait
std::atomic<bool> g_logged_wait{false};
VKAPI_ATTR VkResult VKAPI_CALL LowerWaitForPresentKHR(
    VkDevice device, VkSwapchainKHR swapchain, std::uint64_t present_id, std::uint64_t timeout) {
  if (FindProxy(swapchain, nullptr) || IsStreamlineProxyHandle(reinterpret_cast<std::uint64_t>(swapchain))) {
    LogOnce(g_logged_wait,
            reshade::log::level::warning,
            "vkWaitForPresentKHR on the frame generation swapchain returns at once.");
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkWaitForPresentKHR>(Next::kWaitForPresent);
  return next != nullptr ? next(device, swapchain, present_id, timeout) : VK_SUCCESS;
}
#endif

// ---- Other uses of the handle ------------------------------------------------------------
// Functions outside the swapchain extension that take a swapchain handle, or any object
// handle with its type. For AMD's swapchains they are answered here (see PrivateData).

std::atomic<bool> g_logged_private_data{false};
std::atomic<bool> g_logged_debug_name{false};
std::atomic<bool> g_logged_full_screen{false};

template <Next kWhich>
VKAPI_ATTR VkResult VKAPI_CALL LowerSetPrivateData(
    VkDevice device, VkObjectType type, std::uint64_t object, VkPrivateDataSlot slot, std::uint64_t value) {
  if (type == VK_OBJECT_TYPE_SWAPCHAIN_KHR && object != 0u
      && (g_handle_count.load(std::memory_order_acquire) != 0u
          || g_sl_proxy_count.load(std::memory_order_acquire) != 0u)) {
    const std::lock_guard lock(g_proxy_mutex);
    if (IsFrameGenerationHandleLocked(object) || IsStreamlineProxyHandle(object)) {
      const auto key = reinterpret_cast<std::uint64_t>(slot);
      const auto it = std::find_if(g_private_data.begin(), g_private_data.end(), [&](const PrivateData& entry) {
        return entry.object == object && entry.slot == key;
      });
      if (it != g_private_data.end()) {
        it->value = value;
      } else {
        g_private_data.push_back({object, key, value});
      }
      LogOnce(g_logged_private_data,
              reshade::log::level::info,
              "ReShade's data for the frame generation swapchain (Vulkan private data) is kept here, "
              "not in the driver.");
      return VK_SUCCESS;
    }
  }
  const auto next = NextFunction<PFN_vkSetPrivateData>(kWhich);
  return next != nullptr ? next(device, type, object, slot, value) : VK_ERROR_OUT_OF_HOST_MEMORY;
}

template <Next kWhich>
VKAPI_ATTR void VKAPI_CALL LowerGetPrivateData(
    VkDevice device, VkObjectType type, std::uint64_t object, VkPrivateDataSlot slot, std::uint64_t* value) {
  if (type == VK_OBJECT_TYPE_SWAPCHAIN_KHR && object != 0u
      && (g_handle_count.load(std::memory_order_acquire) != 0u
          || g_sl_proxy_count.load(std::memory_order_acquire) != 0u)) {
    const std::lock_guard lock(g_proxy_mutex);
    if (IsFrameGenerationHandleLocked(object) || IsStreamlineProxyHandle(object)) {
      const auto key = reinterpret_cast<std::uint64_t>(slot);
      std::uint64_t found = 0u;
      for (const auto& entry : g_private_data) {
        if (entry.object == object && entry.slot == key) found = entry.value;
      }
      if (value != nullptr) *value = found;
      return;
    }
  }
  const auto next = NextFunction<PFN_vkGetPrivateData>(kWhich);
  if (next != nullptr) {
    next(device, type, object, slot, value);
  } else if (value != nullptr) {
    *value = 0u;
  }
}

void LogDebugNameSkipped() {
  LogOnce(g_logged_debug_name,
          reshade::log::level::info,
          "a debug name or tag for the frame generation swapchain was not passed to the driver.");
}

VKAPI_ATTR VkResult VKAPI_CALL LowerSetDebugUtilsObjectNameEXT(
    VkDevice device, const VkDebugUtilsObjectNameInfoEXT* name_info) {
  if (name_info != nullptr && name_info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR
      && IsFrameGenerationHandle(name_info->objectHandle)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkSetDebugUtilsObjectNameEXT>(Next::kSetDebugUtilsObjectName);
  return next != nullptr ? next(device, name_info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerSetDebugUtilsObjectTagEXT(
    VkDevice device, const VkDebugUtilsObjectTagInfoEXT* tag_info) {
  if (tag_info != nullptr && tag_info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR
      && IsFrameGenerationHandle(tag_info->objectHandle)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkSetDebugUtilsObjectTagEXT>(Next::kSetDebugUtilsObjectTag);
  return next != nullptr ? next(device, tag_info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerDebugMarkerSetObjectNameEXT(
    VkDevice device, const VkDebugMarkerObjectNameInfoEXT* name_info) {
  if (name_info != nullptr && name_info->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_SWAPCHAIN_KHR_EXT
      && IsFrameGenerationHandle(name_info->object)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkDebugMarkerSetObjectNameEXT>(Next::kDebugMarkerSetObjectName);
  return next != nullptr ? next(device, name_info) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerDebugMarkerSetObjectTagEXT(
    VkDevice device, const VkDebugMarkerObjectTagInfoEXT* tag_info) {
  if (tag_info != nullptr && tag_info->objectType == VK_DEBUG_REPORT_OBJECT_TYPE_SWAPCHAIN_KHR_EXT
      && IsFrameGenerationHandle(tag_info->object)) {
    LogDebugNameSkipped();
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PFN_vkDebugMarkerSetObjectTagEXT>(Next::kDebugMarkerSetObjectTag);
  return next != nullptr ? next(device, tag_info) : VK_SUCCESS;
}

// VK_EXT_full_screen_exclusive (declared here so vulkan_win32.h is not needed).
using PfnFullScreenExclusive = VkResult(VKAPI_PTR*)(VkDevice, VkSwapchainKHR);

template <Next kWhich>
VKAPI_ATTR VkResult VKAPI_CALL LowerFullScreenExclusiveModeEXT(VkDevice device, VkSwapchainKHR swapchain) {
  if (IsFrameGenerationHandle(HandleValue(swapchain))) {
    LogOnce(g_logged_full_screen,
            reshade::log::level::warning,
            "exclusive full-screen requests for the frame generation swapchain are answered here and "
            "not passed to the driver.");
    return VK_SUCCESS;
  }
  const auto next = NextFunction<PfnFullScreenExclusive>(kWhich);
  return next != nullptr ? next(device, swapchain) : VK_ERROR_INITIALIZATION_FAILED;
}

// The game's (and ReShade's, and the add-ons') calls on a queue: on AMD's present or image
// acquire queue they wait their turn (see "Shared queues").
void NoteGameQueueUse(VkQueue queue, const char* call) {
  if (queue != VK_NULL_HANDLE && g_setup.streamline) {
    for (std::size_t i = 0u; i < g_setup.streamline_queues.size(); ++i) {
      if (queue != g_setup.streamline_queues[i]) continue;
      if (g_game_streamline_queue_uses[i].fetch_add(1u, std::memory_order_relaxed) < 3u) {
        LogInfo(std::format(
            "the game used one of Streamline's queues ({}, {}, thread {}); they take turns on it.",
            DescribeQueue(queue),
            call,
            GetCurrentThreadId()));
      }
      return;
    }
  }
  if (queue == VK_NULL_HANDLE || queue != g_setup.present_queue) return;
  g_game_present_queue_window.fetch_add(1u, std::memory_order_relaxed);
  const std::uint32_t uses = g_game_present_queue_uses.fetch_add(1u, std::memory_order_relaxed);
  if (uses < 5u) {
    LogInfo(std::format(
        "the game used AMD's present queue ({}, thread {}); the game and AMD take turns on it.",
        call,
        GetCurrentThreadId()));
  }
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueueSubmit(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
  const auto next = NextFunction<PFN_vkQueueSubmit>(Next::kQueueSubmit);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueSubmit");
  return next(queue, count, submits, fence);
}

template <Next kWhich>
VKAPI_ATTR VkResult VKAPI_CALL LowerQueueSubmit2(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
  const auto next = NextFunction<PFN_vkQueueSubmit2>(kWhich);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueSubmit2");
  return next(queue, count, submits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueueBindSparse(
    VkQueue queue, std::uint32_t count, const VkBindSparseInfo* binds, VkFence fence) {
  const auto next = NextFunction<PFN_vkQueueBindSparse>(Next::kQueueBindSparse);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueBindSparse");
  return next(queue, count, binds, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL LowerQueueWaitIdle(VkQueue queue) {
  const auto next = NextFunction<PFN_vkQueueWaitIdle>(Next::kQueueWaitIdle);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (const auto waited = WaitQueueWithFence(queue)) {  // NVIDIA DLSS (see the function)
    NoteGameQueueUse(queue, "vkQueueWaitIdle");
    return *waited;
  }
  const QueueGuard guard(queue);
  if (guard.locked()) NoteGameQueueUse(queue, "vkQueueWaitIdle");
  return next(queue);
}

// The game's whole-device wait would need every queue to itself, including the one AMD's
// presenter thread is using; instead each queue is waited for in turn, under its lock.
std::atomic<bool> g_logged_game_device_wait{false};

VKAPI_ATTR VkResult VKAPI_CALL LowerDeviceWaitIdle(VkDevice device) {
  const auto next = NextFunction<PFN_vkDeviceWaitIdle>(Next::kDeviceWaitIdle);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (!g_device_ready.load(std::memory_order_acquire) || device != g_setup.device
      || g_next_get_device_proc_addr == nullptr) {
    return next(device);
  }
  // NVIDIA DLSS: Streamline's own device wait first (its swapchain work is flushed, then
  // its queues and the game's main queue are waited for, under their locks).
  if (g_sl_swapchain_count.load(std::memory_order_acquire) != 0u) {
    fg_streamline::SwapchainFunctions streamline;
    if (fg_streamline::GetSwapchainFunctions(&streamline)) (void)streamline.device_wait_idle(device);
  }
  const auto wait_queue =
      reinterpret_cast<PFN_vkQueueWaitIdle>(g_next_get_device_proc_addr(device, "vkQueueWaitIdle"));
  if (wait_queue == nullptr) return next(device);
  std::vector<VkQueue> queues;
  {
    const std::lock_guard lock(g_queue_mutex);
    for (const auto& known : g_known_queues) queues.push_back(known.queue);
  }
  // Without the game's queue list, the driver's own whole-device wait is all there is.
  if (queues.empty()) return next(device);
  for (const VkQueue queue : {g_setup.game_queue, g_setup.present_queue, g_setup.acquire_queue}) {
    if (queue != VK_NULL_HANDLE && std::find(queues.begin(), queues.end(), queue) == queues.end()) {
      queues.push_back(queue);
    }
  }
  VkResult combined = VK_SUCCESS;
  for (const VkQueue queue : queues) {
    VkResult result = VK_SUCCESS;
    if (const auto waited = WaitQueueWithFence(queue)) {  // NVIDIA DLSS (see the function)
      result = *waited;
    } else {
      const QueueGuard guard(queue);
      result = wait_queue(queue);
    }
    if (result == VK_ERROR_DEVICE_LOST) ReportGpuCrash("the game's device wait (" + DescribeQueue(queue) + ")");
    if (result != VK_SUCCESS && combined == VK_SUCCESS) combined = result;
  }
  LogOnce(g_logged_game_device_wait,
          reshade::log::level::info,
          std::format(
              "the game's whole-device waits wait for its {} queues one at a time (AMD's present thread "
              "shares one of them).",
              queues.size()));
  return combined;
}

// Pipeline timing (Dec 7 2026, test builds only; bug_watch.hpp): the driver's time per pipeline-creation call.
VKAPI_ATTR VkResult VKAPI_CALL LowerCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache cache, std::uint32_t count, const VkGraphicsPipelineCreateInfo* infos,
    const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
  const auto next = NextFunction<PFN_vkCreateGraphicsPipelines>(Next::kCreateGraphicsPipelines);
  const std::uint64_t start = bug_watch::NowUs();
  const VkResult result = next(device, cache, count, infos, allocator, pipelines);
  bug_watch::NoteDriverPipelines(count, bug_watch::NowUs() - start, cache != VK_NULL_HANDLE);
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerCreateComputePipelines(
    VkDevice device, VkPipelineCache cache, std::uint32_t count, const VkComputePipelineCreateInfo* infos,
    const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
  const auto next = NextFunction<PFN_vkCreateComputePipelines>(Next::kCreateComputePipelines);
  const std::uint64_t start = bug_watch::NowUs();
  const VkResult result = next(device, cache, count, infos, allocator, pipelines);
  bug_watch::NoteDriverPipelines(count, bug_watch::NowUs() - start, cache != VK_NULL_HANDLE);
  return result;
}

struct LowerEntry {
  const char* name;
  Next which;
  PFN_vkVoidFunction hook;
};

const std::array kLowerEntries = {
#ifdef DETROIT_TEST_TOOLS
    LowerEntry{"vkCreateGraphicsPipelines", Next::kCreateGraphicsPipelines,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateGraphicsPipelines)},
    LowerEntry{"vkCreateComputePipelines", Next::kCreateComputePipelines,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateComputePipelines)},
#endif
    LowerEntry{"vkCreateSwapchainKHR", Next::kCreateSwapchain,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateSwapchainKHR)},
    LowerEntry{"vkDestroySwapchainKHR", Next::kDestroySwapchain,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroySwapchainKHR)},
    LowerEntry{"vkGetSwapchainImagesKHR", Next::kGetSwapchainImages,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetSwapchainImagesKHR)},
    LowerEntry{"vkAcquireNextImageKHR", Next::kAcquireNextImage,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerAcquireNextImageKHR)},
    LowerEntry{"vkAcquireNextImage2KHR", Next::kAcquireNextImage2,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerAcquireNextImage2KHR)},
    LowerEntry{"vkQueuePresentKHR", Next::kQueuePresent,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueuePresentKHR)},
    LowerEntry{"vkSetHdrMetadataEXT", Next::kSetHdrMetadata,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetHdrMetadataEXT)},
    LowerEntry{"vkGetSwapchainStatusKHR", Next::kGetSwapchainStatus,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetSwapchainStatusKHR)},
#ifdef VK_EXT_swapchain_maintenance1
    LowerEntry{"vkReleaseSwapchainImagesEXT", Next::kReleaseSwapchainImages,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerReleaseSwapchainImagesEXT)},
#endif
#ifdef VK_KHR_present_wait
    LowerEntry{"vkWaitForPresentKHR", Next::kWaitForPresent,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerWaitForPresentKHR)},
#endif
    LowerEntry{"vkSetPrivateData", Next::kSetPrivateData,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetPrivateData<Next::kSetPrivateData>)},
    LowerEntry{"vkSetPrivateDataEXT", Next::kSetPrivateDataExt,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetPrivateData<Next::kSetPrivateDataExt>)},
    LowerEntry{"vkGetPrivateData", Next::kGetPrivateData,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetPrivateData<Next::kGetPrivateData>)},
    LowerEntry{"vkGetPrivateDataEXT", Next::kGetPrivateDataExt,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetPrivateData<Next::kGetPrivateDataExt>)},
    LowerEntry{"vkSetDebugUtilsObjectNameEXT", Next::kSetDebugUtilsObjectName,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetDebugUtilsObjectNameEXT)},
    LowerEntry{"vkSetDebugUtilsObjectTagEXT", Next::kSetDebugUtilsObjectTag,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerSetDebugUtilsObjectTagEXT)},
    LowerEntry{"vkDebugMarkerSetObjectNameEXT", Next::kDebugMarkerSetObjectName,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDebugMarkerSetObjectNameEXT)},
    LowerEntry{"vkDebugMarkerSetObjectTagEXT", Next::kDebugMarkerSetObjectTag,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDebugMarkerSetObjectTagEXT)},
    LowerEntry{"vkAcquireFullScreenExclusiveModeEXT", Next::kAcquireFullScreenExclusive,
               reinterpret_cast<PFN_vkVoidFunction>(
                   &LowerFullScreenExclusiveModeEXT<Next::kAcquireFullScreenExclusive>)},
    LowerEntry{"vkReleaseFullScreenExclusiveModeEXT", Next::kReleaseFullScreenExclusive,
               reinterpret_cast<PFN_vkVoidFunction>(
                   &LowerFullScreenExclusiveModeEXT<Next::kReleaseFullScreenExclusive>)},
    LowerEntry{"vkAllocateMemory", Next::kAllocateMemory,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerAllocateMemory)},
    LowerEntry{"vkBeginCommandBuffer", Next::kBeginCommandBuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerBeginCommandBuffer)},
    LowerEntry{"vkEndCommandBuffer", Next::kEndCommandBuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerEndCommandBuffer)},
    LowerEntry{"vkGetDeviceQueue", Next::kGetDeviceQueue,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetDeviceQueue)},
    LowerEntry{"vkGetDeviceQueue2", Next::kGetDeviceQueue2,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerGetDeviceQueue2)},
    LowerEntry{"vkQueueSubmit", Next::kQueueSubmit,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueSubmit)},
    LowerEntry{"vkQueueSubmit2", Next::kQueueSubmit2,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueSubmit2<Next::kQueueSubmit2>)},
    LowerEntry{"vkQueueSubmit2KHR", Next::kQueueSubmit2Khr,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueSubmit2<Next::kQueueSubmit2Khr>)},
    LowerEntry{"vkQueueBindSparse", Next::kQueueBindSparse,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueBindSparse)},
    LowerEntry{"vkQueueWaitIdle", Next::kQueueWaitIdle,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerQueueWaitIdle)},
    LowerEntry{"vkDeviceWaitIdle", Next::kDeviceWaitIdle,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDeviceWaitIdle)},
    LowerEntry{"vkCreateImageView", Next::kCreateImageView,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateImageView)},
    LowerEntry{"vkDestroyImageView", Next::kDestroyImageView,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroyImageView)},
    LowerEntry{"vkCreateFramebuffer", Next::kCreateFramebuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateFramebuffer)},
    LowerEntry{"vkDestroyFramebuffer", Next::kDestroyFramebuffer,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroyFramebuffer)},
    LowerEntry{"vkCreateRenderPass", Next::kCreateRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCreateRenderPass)},
    LowerEntry{"vkDestroyRenderPass", Next::kDestroyRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerDestroyRenderPass)},
    LowerEntry{"vkCmdBeginRenderPass", Next::kCmdBeginRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCmdBeginRenderPass)},
    LowerEntry{"vkCmdEndRenderPass", Next::kCmdEndRenderPass,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCmdEndRenderPass)},
    LowerEntry{"vkCmdPipelineBarrier", Next::kCmdPipelineBarrier,
               reinterpret_cast<PFN_vkVoidFunction>(&LowerCmdPipelineBarrier)},
};

VKAPI_ATTR VkResult VKAPI_CALL LowerBeginCommandBuffer(
    VkCommandBuffer command_buffer, const VkCommandBufferBeginInfo* info) {
  const auto next = NextFunction<PFN_vkBeginCommandBuffer>(Next::kBeginCommandBuffer);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = next(command_buffer, info);
  if (result == VK_SUCCESS) HudCommandBufferBegun(command_buffer);
  if (result == VK_SUCCESS && g_breadcrumbs.load(std::memory_order_acquire)) {
    CommandBufferMark(command_buffer, Mark::kCommandBufferBegin, BeginSerial(command_buffer));
  }
  return result;
}

VKAPI_ATTR VkResult VKAPI_CALL LowerEndCommandBuffer(VkCommandBuffer command_buffer) {
  const auto next = NextFunction<PFN_vkEndCommandBuffer>(Next::kEndCommandBuffer);
  if (next == nullptr) return VK_ERROR_INITIALIZATION_FAILED;
  if (g_breadcrumbs.load(std::memory_order_acquire)) {
    CommandBufferMark(command_buffer, Mark::kCommandBufferEnd, FindSerial(command_buffer));
  }
  return next(command_buffer);
}

VKAPI_ATTR void VKAPI_CALL LowerGetDeviceQueue(
    VkDevice device, std::uint32_t family, std::uint32_t index, VkQueue* queue) {
  const auto next = NextFunction<PFN_vkGetDeviceQueue>(Next::kGetDeviceQueue);
  if (next == nullptr) {
    if (queue != nullptr) *queue = VK_NULL_HANDLE;
    return;
  }
  next(device, family, index, queue);
  if (queue != nullptr) RememberQueue(*queue, family, index);
}

VKAPI_ATTR void VKAPI_CALL LowerGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue) {
  const auto next = NextFunction<PFN_vkGetDeviceQueue2>(Next::kGetDeviceQueue2);
  if (next == nullptr) {
    if (queue != nullptr) *queue = VK_NULL_HANDLE;
    return;
  }
  next(device, info, queue);
  if (queue != nullptr && info != nullptr) RememberQueue(*queue, info->queueFamilyIndex, info->queueIndex);
}

// What ReShade gets as its next layer's vkGetDeviceProcAddr.
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL LowerGetDeviceProcAddr(VkDevice device, const char* name) {
  if (name == nullptr || g_next_get_device_proc_addr == nullptr) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    return reinterpret_cast<PFN_vkVoidFunction>(&LowerGetDeviceProcAddr);
  }
  const PFN_vkVoidFunction next = g_next_get_device_proc_addr(device, name);
  if (next == nullptr) return nullptr;
  for (const auto& entry : kLowerEntries) {
    if (std::strcmp(name, entry.name) != 0) continue;
    g_next[static_cast<std::size_t>(entry.which)].store(next, std::memory_order_release);
    return entry.hook;
  }
  return next;
}

}  // namespace

std::string VideoMemoryText() { return DescribeMemoryUse(QueryMemoryUse()); }

void CheckVideoMemory() { CheckMemoryUse(); }

bool VideoMemoryHasRoom() { return MemoryHasRoom(QueryMemoryUse()); }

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
  // The kept frame generation context and the flip resources go last, with the GPU idle.
  if (const auto wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(
          g_amd_get_device_proc_addr != nullptr ? g_amd_get_device_proc_addr(device, "vkDeviceWaitIdle")
                                                 : nullptr);
      wait_idle != nullptr) {
    (void)wait_idle(device);
  }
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
