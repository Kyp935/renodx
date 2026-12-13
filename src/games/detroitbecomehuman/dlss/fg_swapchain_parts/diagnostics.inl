// Video memory and GPU crash diagnostics, AMD command buffers.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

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

// The same, asked at most once a second (Dec 10 2026, release skim: while frame generation was paused for video memory
// the budget was queried on every present). A "no" is kept for a second; a "yes" is asked again next time.
bool MemoryHasRoomThrottled() {
  static std::atomic<std::int64_t> last_no_ms{INT64_MIN / 2};
  const std::int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
  if (now_ms - last_no_ms.load(std::memory_order_relaxed) < 1000) return false;
  if (MemoryHasRoom(QueryMemoryUse())) return true;
  last_no_ms.store(now_ms, std::memory_order_relaxed);
  return false;
}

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

