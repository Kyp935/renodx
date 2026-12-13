#ifndef SRC_GAMES_DETROITBECOMEHUMAN_FRAME_LIMITER_HPP_
#define SRC_GAMES_DETROITBECOMEHUMAN_FRAME_LIMITER_HPP_

// Frame limit (effects add-on only).
//
// A timed wait after each of the game's presents (ReShade's finish_present event), so the
// game starts its next frame on a steady cadence. Waiting there, at the start of the next
// frame, keeps the input delay low (the game reads input after the wait).
//
// The limit counts frames on screen. While frame generation adds frames to every game
// present, the game itself is held to the limit divided by the multiplier (2x: half; DLSS-G
// multi frame generation, Dec 13 2026: 3x a third, 4x a quarter ...); while it is off
// (menus, pause, loading) to the full limit. Generated frames are presented below ReShade (AMD's present
// thread, Streamline's pacer), so only the game's own presents pass through here.
//
// With the limit off, AfterGamePresent returns at once and nothing is created.

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

#include <include/reshade.hpp>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace renodx::games::detroitbecomehuman::frame_limiter {

namespace internal {

inline constexpr float kMinFps = 10.f;  // the background cap can go this low
inline constexpr float kMaxFps = 1000.f;
inline constexpr double kSummarySeconds = 10.0;
inline constexpr std::uint32_t kMaxSummaryLines = 6u;  // the first minute after a change of limit

inline std::int64_t Now() {
  LARGE_INTEGER value;
  QueryPerformanceCounter(&value);
  return value.QuadPart;
}

inline std::int64_t Frequency() {
  static const std::int64_t frequency = [] {
    LARGE_INTEGER value;
    QueryPerformanceFrequency(&value);
    return value.QuadPart;
  }();
  return frequency;
}

// Frames on screen per game present while frame generation runs (Dec 13 2026, multi frame generation): 2 for AMD FSR
// and DLSS-G 2x; fg_streamline sets 3 .. 6 while DLSS-G generates more. Any thread.
inline std::atomic<std::uint32_t> g_frames_per_game_frame{2u};

struct State {
  std::int64_t next = 0;  // QPC time the game's next frame may start; 0 = not running
  bool last_generating = false;  // Dec 10 2026 review: the cadence restarts when frame generation starts or stops
  std::uint32_t last_multiplier = 2u;  // Dec 13 2026: ... and when the multiplier changes
  float logged_fps = 0.f;  // the limit last logged; 0 = off
  HANDLE timer = nullptr;
  bool timer_tried = false;
  // The 10 s summary.
  std::int64_t summary_start = 0;
  std::uint32_t summary_lines = 0u;
  std::uint32_t presents = 0u;
  std::uint32_t generating_presents = 0u;
  std::uint32_t waits = 0u;
  std::uint32_t late = 0u;
  double wait_ms_total = 0.0;
  double wait_ms_max = 0.0;
};

inline State& GetState() {
  static State state;
  return state;
}

inline std::atomic_flag& Busy() {
  static std::atomic_flag busy = ATOMIC_FLAG_INIT;
  return busy;
}

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit frame limit: " + text).c_str());
}

inline void ResetSummary(State& state, std::int64_t now) {
  state.summary_start = now;
  state.presents = 0u;
  state.generating_presents = 0u;
  state.waits = 0u;
  state.late = 0u;
  state.wait_ms_total = 0.0;
  state.wait_ms_max = 0.0;
}

// Waits until `deadline` (QPC). A high-resolution waitable timer covers most of the wait;
// the last half millisecond is a short spin, because timers can wake a little late (a high-
// resolution timer is usually within ~0.3 ms). Without one, Sleep(1) until 2 ms are left.
inline void WaitUntil(State& state, std::int64_t deadline) {
  const std::int64_t frequency = Frequency();
  if (!state.timer_tried) {
    state.timer_tried = true;
    state.timer = CreateWaitableTimerExW(
        nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    Log(state.timer != nullptr
            ? "using a high-resolution timer."
            : "no high-resolution timer on this Windows version; using Sleep (less exact).");
  }
  const std::int64_t spin_margin = frequency / 2000;   // 0.5 ms
  const std::int64_t sleep_margin = frequency / 500;   // 2 ms, without the timer
  for (;;) {
    const std::int64_t remaining = deadline - Now();
    if (remaining <= 0) return;
    if (remaining > spin_margin && state.timer != nullptr) {
      // Relative due time in 100 ns units (negative means relative).
      const std::int64_t sleep_100ns = (remaining - spin_margin) * 10000000 / frequency;
      LARGE_INTEGER due;
      due.QuadPart = -std::max<std::int64_t>(sleep_100ns, 1);
      if (SetWaitableTimer(state.timer, &due, 0, nullptr, nullptr, FALSE) != FALSE) {
        (void)WaitForSingleObject(state.timer, INFINITE);
        continue;
      }
    }
    if (remaining > sleep_margin && state.timer == nullptr) {
      Sleep(1);
      continue;
    }
    YieldProcessor();
  }
}

class BusyGuard {
 public:
  BusyGuard() : owned_(!Busy().test_and_set(std::memory_order_acquire)) {}
  ~BusyGuard() {
    if (owned_) Busy().clear(std::memory_order_release);
  }
  BusyGuard(const BusyGuard&) = delete;
  BusyGuard& operator=(const BusyGuard&) = delete;
  [[nodiscard]] bool Owned() const { return owned_; }

 private:
  bool owned_;
};

}  // namespace internal

// After each of the game's presents (ReShade's finish_present), on the game's present
// thread. `target_fps`: frames on screen per second, 0 = off. `generating`: frame
// generation adds a frame to every game present right now.
inline void AfterGamePresent(float target_fps, bool generating) {
  using namespace internal;
  const internal::BusyGuard guard;
  if (!guard.Owned()) return;  // another thread is already waiting
  State& state = GetState();

  if (!(target_fps >= 1.f)) {
    if (state.logged_fps != 0.f) {
      Log("off.");
      state.logged_fps = 0.f;
    }
    state.next = 0;
    state.summary_start = 0;
    return;
  }

  const float fps = std::clamp(target_fps, kMinFps, kMaxFps);
  if (fps != state.logged_fps) {
    Log(std::format(
        "{:.0f} fps on screen. While frame generation runs, the game is held to {:.1f} fps ({}x).",
        fps,
        fps / static_cast<float>(std::clamp(g_frames_per_game_frame.load(std::memory_order_acquire), 2u, 8u)),
        std::clamp(g_frames_per_game_frame.load(std::memory_order_acquire), 2u, 8u)));
    state.logged_fps = fps;
    state.next = 0;  // start a new cadence
    state.summary_lines = 0u;  // a minute of summaries after each change
  }

  const std::uint32_t multiplier =
      std::clamp(g_frames_per_game_frame.load(std::memory_order_acquire), 2u, 8u);
  if (generating != state.last_generating || (generating && multiplier != state.last_multiplier)) {
    // Dec 10 2026 review: the old cadence was set for the other interval (2x or 1/2x): with generation just stopped,
    // the next frame waited up to two frame times (a hitch at every pause / unpause). Start a new cadence.
    // Dec 13 2026: the same when the DLSS-G multiplier changes.
    if (generating && multiplier != state.last_multiplier) {
      Log(std::format(
          "{:.0f} fps on screen with {}x frame generation: the game is held to {:.1f} fps.",
          fps, multiplier, fps / static_cast<float>(multiplier)));
    }
    state.last_generating = generating;
    state.last_multiplier = multiplier;
    state.next = 0;
  }
  const std::int64_t frequency = Frequency();
  const double game_fps = generating ? fps / static_cast<double>(multiplier) : static_cast<double>(fps);
  const auto interval = static_cast<std::int64_t>(std::llround(static_cast<double>(frequency) / game_fps));
  const std::int64_t now = Now();

  if (state.summary_start == 0) ResetSummary(state, now);
  ++state.presents;
  if (generating) ++state.generating_presents;

  if (state.next == 0 || now - state.next > interval) {
    // First frame, or more than a whole frame late (a loading hitch, alt-tab): start a new
    // cadence from now instead of letting frames through in a burst to catch up.
    if (state.next != 0) ++state.late;
    state.next = now + interval;
  } else {
    if (now < state.next) {
      WaitUntil(state, state.next);
      const double waited_ms = static_cast<double>(Now() - now) * 1000.0 / static_cast<double>(frequency);
      ++state.waits;
      state.wait_ms_total += waited_ms;
      state.wait_ms_max = std::max(state.wait_ms_max, waited_ms);
    }
    state.next += interval;
  }

  const double seconds = static_cast<double>(Now() - state.summary_start) / static_cast<double>(frequency);
  if (seconds >= kSummarySeconds) {
    if (state.summary_lines < kMaxSummaryLines) {
      ++state.summary_lines;
      Log(std::format(
          "last {:.1f} s: {} game presents ({:.1f}/s), {} of them while frame generation ran; "
          "waited at {} presents, {:.2f} ms average, {:.2f} ms longest; {} frame(s) more than a frame late "
          "(no wait, the cadence restarted).",
          seconds,
          state.presents,
          state.presents / seconds,
          state.generating_presents,
          state.waits,
          state.waits != 0u ? state.wait_ms_total / state.waits : 0.0,
          state.wait_ms_max,
          state.late));
    }
    ResetSummary(state, Now());
  }
}

// The limit wanted now, in frames on screen per second (0 = off): the overlay's frame limit, or
// the background cap while the game window is not in front. Set by the add-on at every game
// present (addon.cpp OnFinishPresent).
inline std::atomic<float> g_target_fps{0.f};

namespace internal {
// Until this QPC time the NVIDIA DLSS path does the waiting (BeforeReflexSleep).
inline std::atomic<std::int64_t> g_streamline_owned_until{0};
}  // namespace internal

// NVIDIA DLSS frame generation: fg_streamline::AfterPresent calls this just before Reflex's
// sleep. The wait then comes before the frame's simulation-start marker, so Reflex and DLSS-G
// see it as idle time instead of game CPU time. The add-on's finish_present stands aside while
// this path runs (StreamlineOwnsWait).
inline void BeforeReflexSleep(bool generating) {
  internal::g_streamline_owned_until.store(
      internal::Now() + internal::Frequency() / 4, std::memory_order_release);
  AfterGamePresent(g_target_fps.load(std::memory_order_acquire), generating);
}

// Frames on screen per game present while generation runs (Dec 13 2026, DLSS-G multi frame generation): 2 .. 6.
// fg_streamline calls this when it switches DLSS-G on; AMD FSR keeps the default 2.
inline void SetFramesPerGameFrame(std::uint32_t frames) {
  internal::g_frames_per_game_frame.store(std::clamp(frames, 2u, 8u), std::memory_order_release);
}

// True while the NVIDIA DLSS path waits for each present (it ran within the last 250 ms).
inline bool StreamlineOwnsWait() {
  return internal::Now() < internal::g_streamline_owned_until.load(std::memory_order_acquire);
}

}  // namespace renodx::games::detroitbecomehuman::frame_limiter

#endif  // SRC_GAMES_DETROITBECOMEHUMAN_FRAME_LIMITER_HPP_
