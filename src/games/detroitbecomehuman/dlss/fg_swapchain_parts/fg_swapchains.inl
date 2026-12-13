// Frame generation swapchains and their life cycle.
// Part of fg_swapchain.cpp: included at its original place inside it (rebuild Phase 2, Dec 11 2026: the code
// was moved unchanged, in the same order; not a standalone header).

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

// Dec 10 2026 review: a frame generation swapchain replaced through oldSwapchain is destroyed at once and kept only in
// g_retired, so a later call on its handle (Vulkan allows presenting an image already acquired from the old swapchain)
// fell through to the driver with AMD's object in place of a driver swapchain: a crash. Such calls now get
// VK_ERROR_OUT_OF_DATE_KHR. Cheap when nothing is retired.
bool IsRetiredHandle(VkSwapchainKHR swapchain) {
  if (swapchain == VK_NULL_HANDLE
      || g_handle_count.load(std::memory_order_acquire) == g_proxy_count.load(std::memory_order_acquire)) {
    return false;
  }
  const std::lock_guard lock(g_proxy_mutex);
  return std::find(g_retired.begin(), g_retired.end(), swapchain) != g_retired.end();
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
  if (!MemoryHasRoomThrottled()) return;
  ++generation->recoveries;
  generation->failed = false;
  generation->failures_in_row = 0u;
  generation->fresh_in_row = 0u;  // back on after kEnableAfterFreshFrames new frames
  generation->reset_next = true;
  LogWarning(std::format("trying frame generation again after errors (time {}); {}.", generation->recoveries,
                         DescribeMemoryUse(QueryMemoryUse())));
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

std::atomic<float> g_effective_peak_nits{0.f};  // SetEffectivePeakNits (Dec 10 2026 review)

// The tone mapper's peak (SetEffectivePeakNits: Auto or Manual, as the overlay resolved it); before that is known,
// [renodx-preset1] ToneMapPeakNits. 1000 when missing or implausible, at most 10000.
float ReadAmdHdrPeak() {
  float peak_nits = g_effective_peak_nits.load(std::memory_order_acquire);
  if (!std::isfinite(peak_nits) || peak_nits < 80.f) {
    peak_nits = 0.f;
    if (!reshade::get_config_value(nullptr, "renodx-preset1", "ToneMapPeakNits", peak_nits)
        || !std::isfinite(peak_nits) || peak_nits < 80.f) {
      peak_nits = 1000.f;
    }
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

