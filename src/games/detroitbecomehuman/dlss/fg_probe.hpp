// Frame generation groundwork, phase 1 (read-only, log only).
//
// Logs what AMD FSR Frame Generation's swapchain will need to know about the game:
// the GPU's queue families and which of them can present, the queues Detroit creates,
// which queues it submits to and presents from, the back buffer and display refresh
// rate, presents per upscaled frame, present intervals, and other overlay / Vulkan
// layer DLLs loaded in the game. Adds no hooks and changes nothing in rendering.
//
// Lines start with "Detroit FG probe". The device description is written at
// vkCreateDevice (layer code) and logged at the next present; the rest is logged from
// the effects add-on's present and execute_command_list events: queue and back buffer
// once per change, one sample of consecutive presents during gameplay, and a summary
// every 10 s. Everything stops after kMaxSummaryLines summaries.
#pragma once

#include <Windows.h>
#include <tlhelp32.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cwctype>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include <include/reshade.hpp>

#include "./ssgi_state.hpp"

namespace renodx::games::detroitbecomehuman::dlss::fg_probe {

// Off for release (Nov 30): phase 1 groundwork, its answers are in the handoffs. It logged
// every 10 s for 5 minutes, also with frame generation off.
inline constexpr bool kEnabled = false;
inline constexpr std::uint32_t kMaxSummaryLines = 30u;
inline constexpr std::uint32_t kMaxChangeLines = 20u;   // queue / back buffer changes
inline constexpr auto kSummaryInterval = std::chrono::seconds(10);
inline constexpr std::size_t kMaxQueues = 64u;
inline constexpr std::size_t kSampleLength = 24u;        // consecutive presents in the sample
inline constexpr std::uint32_t kSampleAfterFrames = 300u;  // upscaled frames before sampling

struct QueueEntry {
  std::uint64_t queue = 0u;  // VkQueue
  std::uint32_t family = 0u;
  std::uint32_t index = 0u;
};

namespace internal {

inline std::mutex mutex;
inline std::string device_text;
inline bool device_text_pending = false;
// Written once at device creation before queue_count is published (release), read
// lock-free by the submit counter after loading queue_count (acquire).
inline std::array<QueueEntry, kMaxQueues> queues = {};
inline std::atomic<std::size_t> queue_count{0u};
inline std::uint64_t graphics_queue = 0u;
inline std::atomic<bool> finished{false};

// Submitted command buffers per queue (execute_command_list), and those on queues the
// table does not know.
inline std::array<std::atomic<std::uint32_t>, kMaxQueues> submits = {};
inline std::atomic<std::uint32_t> unknown_submits{0u};
inline std::atomic<std::uint64_t> total_submits{0u};

// Present statistics (guarded by mutex).
inline bool modules_logged = false;
inline std::uint32_t change_lines = 0u;
inline std::uint32_t summary_lines = 0u;
inline std::uint64_t last_queue = 0u;
inline bool have_last_queue = false;
inline std::array<std::uint64_t, 6u> last_back_buffer = {};
inline bool have_last_back_buffer = false;
inline std::chrono::steady_clock::time_point window_start = {};
inline std::chrono::steady_clock::time_point last_present = {};
inline bool have_last_present = false;
inline std::uint32_t last_frame_count = 0u;
inline bool have_last_frame_count = false;
inline std::uint64_t last_total_submits = 0u;
inline std::uint32_t frames_seen = 0u;  // upscaled frames counted by the probe so far
inline std::uint32_t presents = 0u;
inline std::array<std::uint32_t, 4u> new_frames_histogram = {};  // 0, 1, 2, 3+ per present
inline std::array<std::uint32_t, 8u> interval_histogram = {};
inline double interval_sum_ms = 0.0;
inline double interval_max_ms = 0.0;
inline double interval_min_ms = 0.0;
inline std::uint32_t intervals = 0u;
inline std::uint32_t presents_without_submits = 0u;

struct SampleEntry {
  std::uint32_t back_buffer = 0u;
  std::uint32_t new_frames = 0u;
  double interval_ms = 0.0;
  std::uint32_t thread = 0u;
  std::uint64_t submits = 0u;
  std::int32_t queue_slot = -1;
};
inline std::array<SampleEntry, kSampleLength> sample = {};
inline std::size_t sample_size = 0u;
inline bool sample_done = false;

// Interval buckets in ms: <1, 1-4, 4-8, 8-12, 12-17, 17-25, 25-34, 34+.
inline constexpr std::array<double, 7u> kIntervalEdges = {1.0, 4.0, 8.0, 12.0, 17.0, 25.0, 34.0};

inline std::int32_t FindQueueSlot(std::uint64_t queue) {
  const std::size_t count = queue_count.load(std::memory_order_acquire);
  for (std::size_t i = 0u; i < count; ++i) {
    if (queues[i].queue == queue) return static_cast<std::int32_t>(i);
  }
  return -1;
}

inline std::string QueueName(std::int32_t slot) {
  if (slot < 0) return "?";
  const auto& entry = queues[static_cast<std::size_t>(slot)];
  return std::format("f{}i{}", entry.family, entry.index);
}

inline bool ContainsInsensitive(std::wstring_view text, std::wstring_view needle) {
  if (needle.empty() || text.size() < needle.size()) return false;
  for (std::size_t start = 0u; start + needle.size() <= text.size(); ++start) {
    bool match = true;
    for (std::size_t i = 0u; i < needle.size() && match; ++i) {
      match = std::towlower(text[start + i]) == std::towlower(needle[i]);
    }
    if (match) return true;
  }
  return false;
}

inline std::string Narrow(std::wstring_view text) {
  std::string result;
  result.reserve(text.size());
  for (const wchar_t c : text) {
    result.push_back((c >= 0x20 && c < 0x7F) ? static_cast<char>(c) : '?');
  }
  return result;
}

// Overlay, capture and Vulkan layer DLLs in the process (Steam, Epic, RTSS, OBS, TikTok
// LIVE Studio's game_detour_64.dll and the like).
inline std::string LoadedOverlayModules() {
  static constexpr std::array<std::wstring_view, 7u> kPatterns = {
      L"layer", L"overlay", L"rtss", L"graphics-hook", L"obs-vulkan", L"detour", L"capture"};
  const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0u);
  if (snapshot == INVALID_HANDLE_VALUE) return "(module list unavailable)";
  std::string result;
  MODULEENTRY32W entry = {};
  entry.dwSize = sizeof(entry);
  for (BOOL ok = Module32FirstW(snapshot, &entry); ok != FALSE;
       ok = Module32NextW(snapshot, &entry)) {
    const std::wstring_view name(entry.szModule);
    bool wanted = false;
    for (const auto pattern : kPatterns) {
      if (ContainsInsensitive(name, pattern)) {
        wanted = true;
        break;
      }
    }
    if (!wanted) continue;
    if (!result.empty()) result += ", ";
    result += Narrow(name);
  }
  CloseHandle(snapshot);
  return result.empty() ? "(none)" : result;
}

inline std::uint32_t DisplayRefreshHz(HWND window) {
  if (window == nullptr) return 0u;
  const HMONITOR monitor = MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
  if (monitor == nullptr) return 0u;
  MONITORINFOEXW info = {};
  info.cbSize = sizeof(info);
  if (GetMonitorInfoW(monitor, &info) == FALSE) return 0u;
  DEVMODEW mode = {};
  mode.dmSize = sizeof(mode);
  if (EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) == FALSE) return 0u;
  return static_cast<std::uint32_t>(mode.dmDisplayFrequency);
}

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, text.c_str());
}

}  // namespace internal

// Called by the layer code right after vkCreateDevice. `text` describes the GPU and its
// queue families; `entries` maps the game's queues to family and index.
inline void SetDeviceInfo(
    std::string text, const QueueEntry* entries, std::size_t count, std::uint64_t graphics_queue) {
  if constexpr (!kEnabled) return;
  const std::lock_guard lock(internal::mutex);
  internal::device_text = std::move(text);
  internal::device_text_pending = true;
  const std::size_t used = count < kMaxQueues ? count : kMaxQueues;
  internal::queue_count.store(0u, std::memory_order_release);
  for (std::size_t i = 0u; i < used; ++i) internal::queues[i] = entries[i];
  internal::graphics_queue = graphics_queue;
  internal::queue_count.store(used, std::memory_order_release);
}

// Called from the effects add-on's execute_command_list event (any thread).
inline void OnSubmit(reshade::api::command_queue* queue) {
  if constexpr (!kEnabled) return;
  if (internal::finished.load(std::memory_order_relaxed) || queue == nullptr) return;
  internal::total_submits.fetch_add(1u, std::memory_order_relaxed);
  const std::int32_t slot = internal::FindQueueSlot(queue->get_native());
  if (slot >= 0) {
    internal::submits[static_cast<std::size_t>(slot)].fetch_add(1u, std::memory_order_relaxed);
  } else {
    internal::unknown_submits.fetch_add(1u, std::memory_order_relaxed);
  }
}

// Called from the effects add-on's present event.
inline void OnPresent(reshade::api::command_queue* queue, reshade::api::swapchain* swapchain) {
  if constexpr (!kEnabled) return;
  if (internal::finished.load(std::memory_order_relaxed)) return;
  using Clock = std::chrono::steady_clock;
  const auto now = Clock::now();
  const std::lock_guard lock(internal::mutex);

  if (internal::device_text_pending) {
    internal::device_text_pending = false;
    internal::Log(internal::device_text);
  }
  if (!internal::modules_logged) {
    internal::modules_logged = true;
    internal::Log("Detroit FG probe: overlay / layer DLLs loaded: "
                  + internal::LoadedOverlayModules());
  }

  // Which queue presents (once per change).
  const std::uint64_t native_queue = queue != nullptr ? queue->get_native() : 0u;
  const std::int32_t queue_slot = internal::FindQueueSlot(native_queue);
  if ((!internal::have_last_queue || native_queue != internal::last_queue)
      && internal::change_lines < kMaxChangeLines) {
    internal::have_last_queue = true;
    internal::last_queue = native_queue;
    ++internal::change_lines;
    const std::string where =
        queue_slot >= 0
            ? std::format(
                  "family {} index {}",
                  internal::queues[static_cast<std::size_t>(queue_slot)].family,
                  internal::queues[static_cast<std::size_t>(queue_slot)].index)
            : std::string("family unknown");
    internal::Log(std::format(
        "Detroit FG probe: present queue 0x{:X} ({}), ReShade queue type 0x{:X}, "
        "same as the game's graphics queue: {}",
        native_queue,
        where,
        queue != nullptr ? static_cast<std::uint32_t>(queue->get_type()) : 0u,
        (internal::graphics_queue != 0u && native_queue == internal::graphics_queue) ? "yes"
                                                                                       : "no"));
  }

  // Back buffer and display (once per change).
  std::uint32_t back_buffer_index = 0u;
  if (swapchain != nullptr) {
    back_buffer_index = swapchain->get_current_back_buffer_index();
    const auto back_buffer = swapchain->get_current_back_buffer();
    const auto desc = swapchain->get_device()->get_resource_desc(back_buffer);
    const auto window = static_cast<HWND>(swapchain->get_hwnd());
    const std::array<std::uint64_t, 6u> signature = {
        desc.texture.width,
        desc.texture.height,
        static_cast<std::uint64_t>(desc.texture.format),
        static_cast<std::uint64_t>(swapchain->get_color_space()),
        swapchain->get_back_buffer_count(),
        reinterpret_cast<std::uint64_t>(window)};
    if ((!internal::have_last_back_buffer || signature != internal::last_back_buffer)
        && internal::change_lines < kMaxChangeLines) {
      internal::have_last_back_buffer = true;
      internal::last_back_buffer = signature;
      ++internal::change_lines;
      internal::Log(std::format(
          "Detroit FG probe: back buffer {}x{} format {} color space {}, {} back buffers, "
          "display refresh {} Hz",
          desc.texture.width,
          desc.texture.height,
          static_cast<std::uint32_t>(desc.texture.format),
          static_cast<std::uint32_t>(swapchain->get_color_space()),
          swapchain->get_back_buffer_count(),
          internal::DisplayRefreshHz(window)));
    }
  }

  // Per present: new upscaled frames, interval, submits since the previous present.
  if (internal::presents == 0u) internal::window_start = now;
  ++internal::presents;
  const std::uint32_t frame_count = ssgi::g_upscaled_frame_count.load(std::memory_order_relaxed);
  std::uint32_t new_frames = 0u;
  if (internal::have_last_frame_count) new_frames = frame_count - internal::last_frame_count;
  internal::last_frame_count = frame_count;
  internal::have_last_frame_count = true;
  internal::frames_seen += new_frames;
  ++internal::new_frames_histogram[new_frames < 3u ? new_frames : 3u];

  const std::uint64_t total_submits = internal::total_submits.load(std::memory_order_relaxed);
  const std::uint64_t submits_since = total_submits - internal::last_total_submits;
  internal::last_total_submits = total_submits;
  if (submits_since == 0u) ++internal::presents_without_submits;

  double interval_ms = 0.0;
  if (internal::have_last_present) {
    interval_ms = std::chrono::duration<double, std::milli>(now - internal::last_present).count();
    internal::interval_sum_ms += interval_ms;
    if (internal::intervals == 0u || interval_ms > internal::interval_max_ms) {
      internal::interval_max_ms = interval_ms;
    }
    if (internal::intervals == 0u || interval_ms < internal::interval_min_ms) {
      internal::interval_min_ms = interval_ms;
    }
    ++internal::intervals;
    std::size_t bucket = 0u;
    while (bucket < internal::kIntervalEdges.size() && interval_ms >= internal::kIntervalEdges[bucket]) {
      ++bucket;
    }
    ++internal::interval_histogram[bucket];
  }
  internal::last_present = now;
  internal::have_last_present = true;

  // One sample of consecutive presents once gameplay has been running a while.
  if (!internal::sample_done && internal::frames_seen >= kSampleAfterFrames) {
    internal::sample[internal::sample_size++] = {
        .back_buffer = back_buffer_index,
        .new_frames = new_frames,
        .interval_ms = interval_ms,
        .thread = static_cast<std::uint32_t>(GetCurrentThreadId()),
        .submits = submits_since,
        .queue_slot = queue_slot,
    };
    if (internal::sample_size == kSampleLength) {
      internal::sample_done = true;
      std::string text = "Detroit FG probe: present sample (back buffer / new frames / ms since "
                         "previous / thread / command buffers submitted since previous / queue):";
      for (const auto& entry : internal::sample) {
        text += std::format(
            " [{} {} {:.2f} {} {} {}]",
            entry.back_buffer,
            entry.new_frames,
            entry.interval_ms,
            entry.thread,
            entry.submits,
            internal::QueueName(entry.queue_slot));
      }
      internal::Log(text);
    }
  }

  // Summary every 10 s.
  const auto elapsed = now - internal::window_start;
  if (elapsed < kSummaryInterval) return;
  const double seconds = std::chrono::duration<double>(elapsed).count();
  std::string submits_text;
  const std::size_t count = internal::queue_count.load(std::memory_order_acquire);
  for (std::size_t i = 0u; i < count; ++i) {
    const std::uint32_t n = internal::submits[i].exchange(0u, std::memory_order_relaxed);
    if (n == 0u) continue;
    submits_text += std::format(" {}={}", internal::QueueName(static_cast<std::int32_t>(i)), n);
  }
  const std::uint32_t unknown = internal::unknown_submits.exchange(0u, std::memory_order_relaxed);
  if (unknown != 0u) submits_text += std::format(" unknown={}", unknown);
  if (submits_text.empty()) submits_text = " none";
  const auto& f = internal::new_frames_histogram;
  const auto& h = internal::interval_histogram;
  ++internal::summary_lines;
  internal::Log(std::format(
      "Detroit FG probe: last {:.1f} s: {} presents ({:.1f}/s); new upscaled frames per present "
      "0:{} 1:{} 2:{} 3+:{}; presents with no submit since the previous: {}; interval avg "
      "{:.2f} ms, min {:.2f}, max {:.2f}; intervals <1:{} 1-4:{} 4-8:{} 8-12:{} 12-17:{} "
      "17-25:{} 25-34:{} 34+:{} ms; command buffers by queue:{}",
      seconds,
      internal::presents,
      seconds > 0.0 ? internal::presents / seconds : 0.0,
      f[0], f[1], f[2], f[3],
      internal::presents_without_submits,
      internal::intervals > 0u ? internal::interval_sum_ms / internal::intervals : 0.0,
      internal::interval_min_ms,
      internal::interval_max_ms,
      h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7],
      submits_text));
  internal::presents = 0u;
  internal::new_frames_histogram = {};
  internal::interval_histogram = {};
  internal::interval_sum_ms = 0.0;
  internal::interval_max_ms = 0.0;
  internal::interval_min_ms = 0.0;
  internal::intervals = 0u;
  internal::presents_without_submits = 0u;
  if (internal::summary_lines >= kMaxSummaryLines) {
    internal::finished.store(true, std::memory_order_relaxed);
    internal::Log("Detroit FG probe: finished (summary limit reached).");
  }
}

}  // namespace renodx::games::detroitbecomehuman::dlss::fg_probe
