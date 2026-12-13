/*
 * SPDX-License-Identifier: MIT
 *
 * Bug watch (Dec 7 2026, the author: "i want to catch as much bugs as possible. Make the bug marker key the capslock key").
 * TEST BUILD ONLY: every function returns at once unless kTestLogs (test_tools.hpp). Log prefix "Detroit bug watch:".
 *
 *   - Bug marker: Caps Lock (game focused) logs a "MARK n" block (the time, the shadow state now, the frame pacing of
 *     the last seconds; addon.cpp adds the settings and video memory) and saves a ReShade screenshot "MARK-nn".
 *   - Shadow watch (from the contact pass, adapter_runtime.cpp RecordContactShadows): what ran each frame (sun contact
 *     shadows, RT sun shadows, lamp shadows), the pass status and why it changed, on / off flips, blinks (off for 1-3
 *     frames, then back), jumps of the RT shadowed share between frames, and the contact pass's GPU time by what ran.
 *     A 10-s summary line; status changes and blinks as their own lines (limited per session).
 *   - Hitches: present-to-present gaps over 4x the normal frame time (and 50 ms); a 60-s frame pacing line.
 *   - Crash trace: a vectored exception handler writes serious exceptions (access violation, stack overflow, ...) with
 *     the module and offset to dgi-crash-trace.txt in the game folder (plain file writes: safe while crashing). These
 *     are first-chance: the game may handle some itself. Fast-fail exits (0xC0000409) never reach it.
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <vector>

#include "../contact_state.hpp"
#include "../test_tools.hpp"

namespace renodx::games::detroitbecomehuman::dlss::bug_watch {

inline void Log(const std::string& text) {
  if (contact::g_log_hook != nullptr) contact::g_log_hook(("Detroit bug watch: " + text).c_str());
}

inline std::string ClockText() {
  SYSTEMTIME t = {};
  GetLocalTime(&t);
  return std::format("{:02}:{:02}:{:02}.{:03}", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
}

// ---- shadow watch ---------------------------------------------------------------------------------------------------
enum Kind : std::uint32_t { kSun = 0u, kRt = 1u, kLamps = 2u, kKinds = 3u };
inline constexpr const char* kKindName[kKinds] = {"sun contact", "RT sun", "lamps"};
// contact::Status values 0..6.
inline constexpr const char* kStatusName[7] = {"off", "waiting for the camera", "no sun", "active", "unavailable",
                                               "waiting for the upscaler", "active without a sun"};
inline constexpr std::uint32_t kChangeLines = 60u;    // status-change lines per session
inline constexpr std::uint32_t kBlinkLines = 40u;     // blink lines per session
inline constexpr std::uint32_t kBlinkMaxFrames = 3u;  // off this many frames or fewer, then on again = a blink
inline constexpr float kShareJump = 15.f;             // RT shadowed share change between frames, percentage points

struct ShadowWatch {
  std::mutex mutex;
  // What the frame being recorded ran (NoteRun, then NoteStatus closes the frame).
  bool pending = false;
  std::array<bool, kKinds> run = {};
  bool hold = false;
  // Frame to frame.
  std::array<bool, kKinds> prev_on = {};
  std::array<std::uint32_t, kKinds> off_run = {};
  std::uint32_t prev_status = 0xFFFFFFFFu;
  std::uint32_t status_run = 0u;
  std::uint32_t last_mix = 0u;
  bool have_share = false;
  float last_share = 0.f;
  // The 10-s window.
  std::uint64_t window_start = 0u;
  std::uint32_t frames = 0u;
  std::array<std::uint32_t, 7> status_frames = {};
  std::array<std::uint32_t, kKinds> on_frames = {};
  std::array<std::uint32_t, kKinds> flips = {};
  std::array<std::uint32_t, kKinds> blinks = {};
  std::uint32_t holds = 0u;
  std::uint32_t status_changes = 0u;
  std::uint32_t share_jumps = 0u;
  float share_jump_max = 0.f;
  std::array<std::uint32_t, 16> gpu_count = {};
  std::array<double, 16> gpu_sum = {};
  std::array<float, 16> gpu_max = {};
  // Session.
  std::uint64_t total_frames = 0u;
  std::array<std::uint64_t, kKinds> total_blinks = {};
  std::uint64_t total_share_jumps = 0u;
  std::uint32_t change_lines = 0u;
  std::uint32_t blink_lines = 0u;
};
inline ShadowWatch g_shadows;

// Bits of a "mix": what ran in a frame (1 sun contact, 2 RT trace, 4 lamps, 8 RT held without a new trace).
inline std::string MixName(std::uint32_t mix) {
  if (mix == 0u) return "nothing";
  std::string text;
  const auto add = [&](const char* part) {
    if (!text.empty()) text += "+";
    text += part;
  };
  if ((mix & 1u) != 0u) add("sun");
  if ((mix & 2u) != 0u) add("RT");
  if ((mix & 8u) != 0u) add("RT held");
  if ((mix & 4u) != 0u) add("lamps");
  return text;
}

inline const char* StatusName(std::uint32_t status) { return status < 7u ? kStatusName[status] : "?"; }

// The contact pass is about to record (or return): what runs this frame.
inline void NoteRun(bool sun, bool rt, bool hold, bool lamps) {
  if constexpr (!kTestLogs) return;
  const std::lock_guard lock(g_shadows.mutex);
  g_shadows.pending = true;
  g_shadows.run = {sun, rt, lamps};
  g_shadows.hold = hold;
}

// The contact pass's GPU time (ms) of an earlier recording; counted under the last frame's mix.
inline void NoteGpu(double ms) {
  if constexpr (!kTestLogs) return;
  const std::lock_guard lock(g_shadows.mutex);
  const auto mix = g_shadows.last_mix & 15u;
  ++g_shadows.gpu_count[mix];
  g_shadows.gpu_sum[mix] += ms;
  g_shadows.gpu_max[mix] = std::max(g_shadows.gpu_max[mix], static_cast<float>(ms));
}

// RT sun shadows' counters for one frame: pixels traced, of them in shadow.
inline void NoteRtShare(std::uint32_t traced, std::uint32_t shadowed) {
  if constexpr (!kTestLogs) return;
  if (traced < 1000u) return;
  const float share = 100.f * static_cast<float>(shadowed) / static_cast<float>(traced);
  const std::lock_guard lock(g_shadows.mutex);
  if (g_shadows.have_share) {
    const float jump = std::abs(share - g_shadows.last_share);
    if (jump > kShareJump) {
      ++g_shadows.share_jumps;
      ++g_shadows.total_share_jumps;
      g_shadows.share_jump_max = std::max(g_shadows.share_jump_max, jump);
    }
  }
  g_shadows.have_share = true;
  g_shadows.last_share = share;
}

// Caller holds the mutex.
inline std::string ShadowWindowText(const ShadowWatch& w) {
  std::string gpu;
  for (std::uint32_t mix = 0u; mix < 16u; ++mix) {
    if (w.gpu_count[mix] == 0u) continue;
    gpu += std::format("{}{} {:.2f} / {:.2f} ms ({})", gpu.empty() ? "" : ", ", MixName(mix),
                       w.gpu_sum[mix] / static_cast<double>(w.gpu_count[mix]), w.gpu_max[mix], w.gpu_count[mix]);
  }
  return std::format(
      "{} frames; status: active {}, active without a sun {}, no sun {}, waiting for the camera {}, unavailable {}, "
      "off {} (changes {}); ran: sun contact {}, RT sun {} (held without a new trace {}), lamps {}; switched on / off: "
      "sun contact {}, RT sun {}, lamps {}; blinks (off 1-3 frames): sun contact {}, RT sun {}, lamps {}; RT shadowed "
      "share jumps over {:.0f} points {} (largest {:.0f}); contact pass GPU time by what ran (average / peak): {}",
      w.frames, w.status_frames[3], w.status_frames[6], w.status_frames[2], w.status_frames[1], w.status_frames[4],
      w.status_frames[0], w.status_changes, w.on_frames[kSun], w.on_frames[kRt], w.holds, w.on_frames[kLamps],
      w.flips[kSun], w.flips[kRt], w.flips[kLamps], w.blinks[kSun], w.blinks[kRt], w.blinks[kLamps], kShareJump,
      w.share_jumps, w.share_jump_max, gpu.empty() ? std::string("not measured") : gpu);
}

// Caller holds the mutex.
inline void ResetShadowWindow(ShadowWatch& w, std::uint64_t now) {
  w.window_start = now;
  w.frames = 0u;
  w.status_frames = {};
  w.on_frames = {};
  w.flips = {};
  w.blinks = {};
  w.holds = 0u;
  w.status_changes = 0u;
  w.share_jumps = 0u;
  w.share_jump_max = 0.f;
  w.gpu_count = {};
  w.gpu_sum = {};
  w.gpu_max = {};
}

// The contact pass ends this frame with this status (contact::Status). Called once per recording.
inline void NoteStatus(std::uint32_t status) {
  if constexpr (!kTestLogs) return;
  std::vector<std::string> lines;
  {
    auto& w = g_shadows;
    const std::lock_guard lock(w.mutex);
    const auto now = GetTickCount64();
    if (w.window_start == 0u) w.window_start = now;
    std::array<bool, kKinds> on = {};
    bool hold = false;
    if (w.pending) {
      on = w.run;
      hold = w.hold;
    }
    on[kRt] = on[kRt] || hold;
    w.pending = false;
    w.run = {};
    w.hold = false;
    ++w.frames;
    ++w.total_frames;
    ++w.status_frames[std::min<std::uint32_t>(status, 6u)];
    if (hold) ++w.holds;
    w.last_mix = (on[kSun] ? 1u : 0u) | ((on[kRt] && !hold) ? 2u : 0u) | (on[kLamps] ? 4u : 0u) | (hold ? 8u : 0u);
    // Status changes, with how long the old one lasted.
    if (w.prev_status != 0xFFFFFFFFu && status != w.prev_status) {
      ++w.status_changes;
      if (w.change_lines < kChangeLines) {
        ++w.change_lines;
        lines.push_back(std::format("shadow pass status: {} -> {} (after {} frames){}", StatusName(w.prev_status),
                                    StatusName(status), w.status_run,
                                    w.change_lines == kChangeLines ? "; more changes only counted" : ""));
      }
      w.status_run = 0u;
    }
    w.prev_status = status;
    ++w.status_run;
    // On / off flips and blinks.
    for (std::uint32_t k = 0u; k < kKinds; ++k) {
      if (on[k]) ++w.on_frames[k];
      if (on[k] != w.prev_on[k]) ++w.flips[k];
      if (on[k]) {
        if (w.off_run[k] > 0u && w.off_run[k] <= kBlinkMaxFrames) {
          ++w.blinks[k];
          ++w.total_blinks[k];
          if (w.blink_lines < kBlinkLines) {
            ++w.blink_lines;
            lines.push_back(std::format("{} shadows blinked: off for {} frame(s), then back (status now {}){}",
                                        kKindName[k], w.off_run[k], StatusName(status),
                                        w.blink_lines == kBlinkLines ? "; more blinks only counted" : ""));
          }
        }
        w.off_run[k] = 0u;
      } else if (w.prev_on[k] || w.off_run[k] > 0u) {
        w.off_run[k] = std::min<std::uint32_t>(w.off_run[k] + 1u, 100000u);
      }
      w.prev_on[k] = on[k];
    }
    if (now >= w.window_start + 10000u) {
      if (w.frames != w.status_frames[0]) lines.push_back("shadows over 10 s: " + ShadowWindowText(w));
      ResetShadowWindow(w, now);
    }
  }
  for (const auto& line : lines) Log(line);
}

inline std::string ShadowMarkText() {
  const std::lock_guard lock(g_shadows.mutex);
  const auto& w = g_shadows;
  return std::format(
      "shadow pass now: {} (for {} frames), running: sun contact {}, RT sun {}, lamps {}; this window so far: {}; "
      "session: {} frames, blinks sun contact {}, RT sun {}, lamps {}, RT share jumps {}",
      StatusName(w.prev_status), w.status_run, w.prev_on[kSun] ? "yes" : "no", w.prev_on[kRt] ? "yes" : "no",
      w.prev_on[kLamps] ? "yes" : "no", ShadowWindowText(w), w.total_frames, w.total_blinks[kSun],
      w.total_blinks[kRt], w.total_blinks[kLamps], w.total_share_jumps);
}

// ---- hitches and frame pacing ---------------------------------------------------------------------------------------
inline constexpr std::uint32_t kHitchLines = 60u;

struct Pacing {
  LARGE_INTEGER frequency = {};
  LARGE_INTEGER last = {};
  bool have_last = false;
  double normal_ms = 0.0;  // smoothed frame time of normal frames
  std::uint64_t window_start = 0u;
  std::vector<float> window;  // frame times of this 60-s window
  std::uint32_t window_hitches = 0u;
  std::uint32_t window_pauses = 0u;
  std::array<float, 512> recent = {};  // ring of the last frame times (for the marker)
  std::uint32_t recent_next = 0u;
  std::uint32_t recent_count = 0u;
  std::uint32_t hitch_lines = 0u;
  std::uint64_t total_hitches = 0u;
  std::uint64_t frame = 0u;
};
inline Pacing g_pacing;

inline void NotePresent() {
  auto& p = g_pacing;
  LARGE_INTEGER t = {};
  QueryPerformanceCounter(&t);
  if (p.frequency.QuadPart == 0) QueryPerformanceFrequency(&p.frequency);
  const auto now = GetTickCount64();
  if (p.window_start == 0u) p.window_start = now;
  ++p.frame;
  if (p.have_last) {
    const double ms = 1000.0 * static_cast<double>(t.QuadPart - p.last.QuadPart) / static_cast<double>(p.frequency.QuadPart);
    p.recent[p.recent_next] = static_cast<float>(ms);
    p.recent_next = (p.recent_next + 1u) % static_cast<std::uint32_t>(p.recent.size());
    p.recent_count = std::min<std::uint32_t>(p.recent_count + 1u, static_cast<std::uint32_t>(p.recent.size()));
    if (ms >= 2000.0) {
      ++p.window_pauses;  // loading, alt-tab, a breakpoint: not a hitch
    } else {
      p.window.push_back(static_cast<float>(ms));
      if (p.normal_ms > 0.0 && ms > std::max(50.0, 4.0 * p.normal_ms)) {
        ++p.window_hitches;
        ++p.total_hitches;
        if (p.hitch_lines < kHitchLines) {
          ++p.hitch_lines;
          Log(std::format("hitch: a frame took {:.0f} ms (normal {:.1f} ms), present {}{}", ms, p.normal_ms, p.frame,
                          p.hitch_lines == kHitchLines ? "; more hitches only counted" : ""));
        }
      } else {
        p.normal_ms = p.normal_ms > 0.0 ? p.normal_ms * 0.95 + ms * 0.05 : ms;
      }
    }
  }
  p.last = t;
  p.have_last = true;
  if (now >= p.window_start + 60000u) {
    if (!p.window.empty()) {
      std::vector<float> sorted = p.window;
      std::sort(sorted.begin(), sorted.end());
      double sum = 0.0;
      for (const float v : sorted) sum += v;
      const float p99 = sorted[std::min<std::size_t>(sorted.size() - 1u, sorted.size() * 99u / 100u)];
      Log(std::format("frame pacing over 60 s: {} frames, average {:.1f} ms ({:.0f} fps), 1 % slowest from {:.1f} ms, "
                      "worst {:.0f} ms, hitches {}, pauses over 2 s {} (session hitches {})",
                      sorted.size(), sum / static_cast<double>(sorted.size()),
                      1000.0 * static_cast<double>(sorted.size()) / std::max(sum, 1.0), p99, sorted.back(),
                      p.window_hitches, p.window_pauses, p.total_hitches));
    }
    p.window.clear();
    p.window_hitches = 0u;
    p.window_pauses = 0u;
    p.window_start = now;
  }
}

inline std::string PacingMarkText() {
  const auto& p = g_pacing;
  const std::uint32_t n = std::min<std::uint32_t>(p.recent_count, 240u);
  if (n == 0u) return "frame pacing: no frames yet";
  double sum = 0.0;
  float worst = 0.f;
  for (std::uint32_t i = 0u; i < n; ++i) {
    const auto index = (p.recent_next + static_cast<std::uint32_t>(p.recent.size()) - 1u - i) % p.recent.size();
    sum += p.recent[index];
    worst = std::max(worst, p.recent[index]);
  }
  return std::format("frame pacing, last {} presents: average {:.1f} ms, worst {:.0f} ms; session hitches {}", n,
                     sum / static_cast<double>(n), worst, p.total_hitches);
}

// ---- crash trace ----------------------------------------------------------------------------------------------------
inline char g_trace_path[MAX_PATH] = {};
inline volatile LONG g_trace_count = 0;
inline constexpr LONG kTraceLines = 20;

inline void TraceWrite(const char* text) {
  if (g_trace_path[0] == '\0') return;
  const HANDLE file = CreateFileA(g_trace_path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                  OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return;
  DWORD written = 0;
  (void)WriteFile(file, text, static_cast<DWORD>(std::strlen(text)), &written, nullptr);
  CloseHandle(file);
}

inline LONG CALLBACK OnException(EXCEPTION_POINTERS* info) {
  if (info == nullptr || info->ExceptionRecord == nullptr) return EXCEPTION_CONTINUE_SEARCH;
  const DWORD code = info->ExceptionRecord->ExceptionCode;
  switch (code) {
    case EXCEPTION_ACCESS_VIOLATION:
    case EXCEPTION_STACK_OVERFLOW:
    case EXCEPTION_ILLEGAL_INSTRUCTION:
    case EXCEPTION_PRIV_INSTRUCTION:
    case EXCEPTION_INT_DIVIDE_BY_ZERO:
    case EXCEPTION_IN_PAGE_ERROR:
    case 0xC0000374u:  // heap corruption
      break;
    default:
      return EXCEPTION_CONTINUE_SEARCH;
  }
  const LONG n = InterlockedIncrement(&g_trace_count);
  if (n > kTraceLines) return EXCEPTION_CONTINUE_SEARCH;
  const auto* address = info->ExceptionRecord->ExceptionAddress;
  HMODULE module = nullptr;
  char module_name[MAX_PATH] = "unknown module";
  std::uintptr_t offset = reinterpret_cast<std::uintptr_t>(address);
  if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         static_cast<LPCSTR>(address), &module)
      && module != nullptr) {
    char full[MAX_PATH] = {};
    if (GetModuleFileNameA(module, full, MAX_PATH) != 0u) {
      const char* slash = std::strrchr(full, '\\');
      std::snprintf(module_name, sizeof(module_name), "%s", slash != nullptr ? slash + 1 : full);
    }
    offset -= reinterpret_cast<std::uintptr_t>(module);
  }
  const char* access = "";
  std::uintptr_t target = 0u;
  if ((code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR)
      && info->ExceptionRecord->NumberParameters >= 2u) {
    const auto kind = info->ExceptionRecord->ExceptionInformation[0];
    access = kind == 0u ? " reading" : (kind == 1u ? " writing" : " executing");
    target = info->ExceptionRecord->ExceptionInformation[1];
  }
  SYSTEMTIME t = {};
  GetLocalTime(&t);
  char line[640];
  std::snprintf(line, sizeof(line),
                "%02u:%02u:%02u.%03u thread %lu: exception 0x%08lX%s 0x%llX in %s +0x%llX (first chance: the game may "
                "handle it; a crash right after makes it the cause)%s\r\n",
                t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, GetCurrentThreadId(), code, access,
                static_cast<unsigned long long>(target), module_name, static_cast<unsigned long long>(offset),
                n == kTraceLines ? " [no more lines this session]" : "");
  TraceWrite(line);
  return EXCEPTION_CONTINUE_SEARCH;
}

inline void InstallCrashTrace() {
  static std::atomic_bool installed{false};
  if (installed.exchange(true)) return;
  char exe[MAX_PATH] = {};
  if (GetModuleFileNameA(nullptr, exe, MAX_PATH) == 0u) return;
  char* slash = std::strrchr(exe, '\\');
  if (slash == nullptr) return;
  slash[1] = '\0';
  std::snprintf(g_trace_path, sizeof(g_trace_path), "%sdgi-crash-trace.txt", exe);
  TraceWrite(std::format("---- session start {} (test build; serious exceptions, first chance) ----\r\n", ClockText())
                 .c_str());
  if (AddVectoredExceptionHandler(0u, &OnException) != nullptr) {
    Log(std::string("crash trace on: serious exceptions go to ") + g_trace_path);
  }
}

// ---- pipeline creation timing (Dec 7 2026, the author: "Yes, add timing"; for the precompile work) -----------------------
// Below ReShade (fg_swapchain.cpp's lower layer, only with frame generation on): every vkCreate*Pipelines that reaches
// the driver (the game's, the add-ons' clones and ReShade's own), timed around the driver call. Through ReShade (the
// create_pipeline and init_pipeline events, addon.cpp): from the first create event of a call to its first init event
// on the same thread, which holds the driver call plus the add-on handlers that run in between.
struct PipelineTiming {
  std::atomic<std::uint64_t> driver_calls{0u};
  std::atomic<std::uint64_t> driver_pipelines{0u};
  std::atomic<std::uint64_t> driver_us{0u};
  std::atomic<std::uint64_t> driver_max_us{0u};
  std::atomic<std::uint64_t> driver_with_cache{0u};  // calls that passed a VkPipelineCache
  std::atomic<std::uint64_t> event_calls{0u};
  std::atomic<std::uint64_t> event_pipelines{0u};
  std::atomic<std::uint64_t> event_us{0u};
  std::atomic<std::uint64_t> event_max_us{0u};
  std::atomic<std::uint64_t> total_driver_pipelines{0u};
  std::atomic<std::uint64_t> total_driver_us{0u};
};
inline PipelineTiming g_pipelines;
inline thread_local std::uint64_t t_pipeline_create_us = 0u;

inline std::uint64_t NowUs() {
  static const std::int64_t frequency = [] {
    LARGE_INTEGER f = {};
    QueryPerformanceFrequency(&f);
    return f.QuadPart;
  }();
  LARGE_INTEGER t = {};
  QueryPerformanceCounter(&t);
  return static_cast<std::uint64_t>(t.QuadPart * 1000000 / std::max<std::int64_t>(frequency, 1));
}

inline void AtomicMax(std::atomic<std::uint64_t>& target, std::uint64_t value) {
  std::uint64_t seen = target.load(std::memory_order_relaxed);
  while (value > seen && !target.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
  }
}

inline void NoteDriverPipelines(std::uint32_t count, std::uint64_t us, bool with_cache) {
  if constexpr (!kTestLogs) return;
  auto& t = g_pipelines;
  t.driver_calls.fetch_add(1u, std::memory_order_relaxed);
  t.driver_pipelines.fetch_add(count, std::memory_order_relaxed);
  t.driver_us.fetch_add(us, std::memory_order_relaxed);
  AtomicMax(t.driver_max_us, us);
  if (with_cache) t.driver_with_cache.fetch_add(1u, std::memory_order_relaxed);
  t.total_driver_pipelines.fetch_add(count, std::memory_order_relaxed);
  t.total_driver_us.fetch_add(us, std::memory_order_relaxed);
}

// ReShade events (addon.cpp registers these in test builds).
inline void NotePipelineCreateEvent() {
  if constexpr (!kTestLogs) return;
  if (t_pipeline_create_us == 0u) t_pipeline_create_us = NowUs();
}
inline void NotePipelineInitEvent() {
  if constexpr (!kTestLogs) return;
  auto& t = g_pipelines;
  t.event_pipelines.fetch_add(1u, std::memory_order_relaxed);
  if (t_pipeline_create_us == 0u) return;  // the rest of a call's pipelines, or one made without a create event
  const std::uint64_t us = NowUs() - t_pipeline_create_us;
  t_pipeline_create_us = 0u;
  t.event_calls.fetch_add(1u, std::memory_order_relaxed);
  t.event_us.fetch_add(us, std::memory_order_relaxed);
  AtomicMax(t.event_max_us, us);
}

inline void LogPipelineWindow() {
  auto& t = g_pipelines;
  const auto driver_calls = t.driver_calls.exchange(0u);
  const auto driver_pipelines = t.driver_pipelines.exchange(0u);
  const auto driver_us = t.driver_us.exchange(0u);
  const auto driver_max = t.driver_max_us.exchange(0u);
  const auto with_cache = t.driver_with_cache.exchange(0u);
  const auto event_calls = t.event_calls.exchange(0u);
  const auto event_pipelines = t.event_pipelines.exchange(0u);
  const auto event_us = t.event_us.exchange(0u);
  const auto event_max = t.event_max_us.exchange(0u);
  if (driver_calls == 0u && event_pipelines == 0u) return;
  Log(std::format(
      "pipelines over 10 s: through ReShade (game calls, create to init event) {} pipelines in {} calls, {:.1f} ms "
      "(longest call {:.1f} ms); at the driver (below ReShade: the game's, the add-ons' clones, ReShade's own) {} "
      "pipelines in {} calls, {:.1f} ms (longest {:.1f} ms), calls with a pipeline cache {}; session at the driver "
      "{} pipelines, {:.0f} ms",
      event_pipelines, event_calls, event_us / 1000.0, event_max / 1000.0, driver_pipelines, driver_calls,
      driver_us / 1000.0, driver_max / 1000.0, with_cache, t.total_driver_pipelines.load(),
      t.total_driver_us.load() / 1000.0));
}

// ---- the marker key and the per-present work ------------------------------------------------------------------------
inline std::uint32_t g_marks = 0u;

// From the present event (test build). Returns the mark number when Caps Lock was pressed this present, else 0; the
// caller adds its own lines (settings, video memory) and saves the screenshot.
inline std::uint32_t OnPresent(HWND window) {
  if constexpr (!kTestLogs) return 0u;
  InstallCrashTrace();
  NotePresent();
  {
    static std::uint64_t pipeline_log_ms = 0u;
    const auto now_ms = GetTickCount64();
    if (pipeline_log_ms == 0u) pipeline_log_ms = now_ms;
    if (now_ms >= pipeline_log_ms + 10000u) {
      pipeline_log_ms = now_ms;
      LogPipelineWindow();
    }
  }
  static bool key_was_down = false;
  const bool focused = window != nullptr && GetForegroundWindow() == window;
  const bool down = focused && (GetAsyncKeyState(VK_CAPITAL) & 0x8000) != 0;
  const bool pressed = down && !key_was_down;
  key_was_down = down;
  if (!pressed) return 0u;
  const std::uint32_t mark = ++g_marks;
  Log(std::format("MARK {} at {} (Caps Lock): the tester marked this moment. Screenshot MARK-{:02}.", mark, ClockText(),
                  mark));
  Log(std::format("MARK {}: {}", mark, ShadowMarkText()));
  Log(std::format("MARK {}: {}", mark, PacingMarkText()));
  TraceWrite(std::format("{} MARK {} (Caps Lock)\r\n", ClockText(), mark).c_str());
  return mark;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::bug_watch
