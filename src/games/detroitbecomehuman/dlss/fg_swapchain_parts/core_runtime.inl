// Logging, the layer below ReShade, shared queues, AMD's runtime and its Vulkan imports.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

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
  // Looked up once per device and thread (Dec 10 2026, release skim: four lookups on every game vkQueueWaitIdle).
  struct Procs {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr get = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkQueueSubmit submit = nullptr;
  };
  static thread_local Procs procs;
  if (procs.device != device || procs.get != get) {
    procs.device = device;
    procs.get = get;
    procs.create_fence = reinterpret_cast<PFN_vkCreateFence>(get(device, "vkCreateFence"));
    procs.destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(get(device, "vkDestroyFence"));
    procs.wait_for_fences = reinterpret_cast<PFN_vkWaitForFences>(get(device, "vkWaitForFences"));
    procs.submit = reinterpret_cast<PFN_vkQueueSubmit>(get(device, "vkQueueSubmit"));
  }
  const auto create_fence = procs.create_fence;
  const auto destroy_fence = procs.destroy_fence;
  const auto wait_for_fences = procs.wait_for_fences;
  const auto submit = procs.submit;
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

