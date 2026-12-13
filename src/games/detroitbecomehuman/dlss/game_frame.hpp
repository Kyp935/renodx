#pragma once
// The game's own frame number (Dec 12 2026, notes\Reference\Exe map.md "Design for DGI: tag captures with the game's
// frame number"): DetroitBecomeHuman.exe keeps its graphics device object at the global exe + 0x2a18398 (Epic build);
// the device's int at +0xe78 is +1 in every GfxDevice_BeginFrame (0x14065ca90). The render thread runs BeginFrame N,
// then the frame's command stream (the worker threads record inside it), then EndFrame N submits and presents; so a
// command buffer recorded while the value is N belongs to frame N. Epic build and (Dec 13 2026) Steam Build 12158144
// (exe_build.hpp; the Steam global found by matching two separate Epic references to it, both giving the same address).
// Before use, the instruction at a known reference site must load exactly that global (a wrong table never reads a
// wrong pointer). Nothing here writes to the game.
//
// Test builds also count, per 5 s, how the number moves at each present and what it is at each main-camera capture
// (the check the design asks for before any fix relies on it).

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <format>

#include <cstring>

#include <include/reshade.hpp>

#include "exe_build.hpp"

namespace renodx::games::detroitbecomehuman::dlss::game_frame {

// The device global, and a site that loads it with `mov rax, [rip + disp32]` (48 8B 05 disp32), per build.
inline constexpr exe_build::Rva kDeviceGlobal = {0x2A18398u, 0x2A17300u};
inline constexpr exe_build::Rva kDeviceGlobalLoadSite = {0x150E55u, 0x1507B5u};
inline constexpr std::uintptr_t kFrameNumberOffset = 0xe78u;
inline std::uintptr_t g_device_global_rva = 0u;  // set by Supported()

inline std::atomic<int> g_supported{0};  // 0 not checked yet, 1 a supported build, -1 another exe
inline std::atomic<std::uintptr_t> g_checked_device{0u};  // the device pointer whose page was checked readable

[[nodiscard]] inline bool Supported() {
  const int state = g_supported.load(std::memory_order_acquire);
  if (state != 0) return state > 0;
  bool ok = false;
  const auto* module = reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
  const exe_build::Build build = exe_build::Detect();
  const std::uintptr_t global = kDeviceGlobal.Get(build);
  const std::uintptr_t site = kDeviceGlobalLoadSite.Get(build);
  if (module != nullptr && global != 0u && site != 0u) {
    // The site must be `mov rax, [rip + disp32]` whose target is the global.
    const std::uint8_t* code = module + site;
    std::int32_t disp = 0;
    std::memcpy(&disp, code + 3, 4u);
    ok = code[0] == 0x48u && code[1] == 0x8Bu && code[2] == 0x05u
         && static_cast<std::uintptr_t>(static_cast<std::intptr_t>(site + 7u) + disp) == global;
  }
  if (ok) g_device_global_rva = global;
  g_supported.store(ok ? 1 : -1, std::memory_order_release);
  reshade::log::message(ok ? reshade::log::level::info : reshade::log::level::warning,
                        std::format("Detroit game frame: {} ({}): the game's frame number is {}.",
                                    exe_build::Name(build), ok ? "device global checked" : "no known device global",
                                    ok ? "used" : "not used; the older timing rules apply")
                            .c_str());
  return ok;
}

// The game's frame number now; false before the game made its device, or on another exe.
[[nodiscard]] inline bool Read(std::uint32_t* out) {
  if (out == nullptr || !Supported()) return false;
  const auto* module = reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
  const std::uintptr_t device =
      *reinterpret_cast<const volatile std::uintptr_t*>(module + g_device_global_rva);
  if (device == 0u) return false;
  if (device != g_checked_device.load(std::memory_order_acquire)) {
    // A new pointer (first read, or the game made its device again): its page must be committed and readable.
    MEMORY_BASIC_INFORMATION info = {};
    if (VirtualQuery(reinterpret_cast<const void*>(device + kFrameNumberOffset), &info, sizeof(info)) == 0
        || info.State != MEM_COMMIT
        || (info.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE)) == 0
        || (info.Protect & PAGE_GUARD) != 0) {
      return false;
    }
    g_checked_device.store(device, std::memory_order_release);
  }
  *out = *reinterpret_cast<const volatile std::uint32_t*>(device + kFrameNumberOffset);
  return true;
}

#ifdef DETROIT_TEST_TOOLS
// The probe (test builds): presents and main-camera captures, read against the game's number.
struct Probe {
  std::atomic<std::uint32_t> last_present_frame{0u};
  std::atomic<bool> have_present{false};
  std::atomic<std::uint64_t> presents{0u}, step0{0u}, step1{0u}, step_more{0u}, unreadable{0u};
  std::atomic<std::uint64_t> captures{0u}, capture_next{0u}, capture_same{0u}, capture_other{0u};
  std::atomic<std::uint64_t> next_log_ms{0u};
};
inline Probe& GetProbe() {
  static Probe probe;
  return probe;
}

// A main-camera capture (the layer's S_PASS capture): the number should be the last presented frame + 1.
inline void NoteCapture() {
  std::uint32_t frame = 0u;
  auto& p = GetProbe();
  if (!Read(&frame) || !p.have_present.load(std::memory_order_acquire)) return;
  p.captures.fetch_add(1u, std::memory_order_relaxed);
  const std::uint32_t presented = p.last_present_frame.load(std::memory_order_acquire);
  (frame == presented + 1u ? p.capture_next : frame == presented ? p.capture_same : p.capture_other)
      .fetch_add(1u, std::memory_order_relaxed);
}

// The game's present (ReShade's present event, inside the game's EndFrame): the number should rise by one each time.
inline void NotePresent(std::uint64_t now_ms) {
  auto& p = GetProbe();
  std::uint32_t frame = 0u;
  p.presents.fetch_add(1u, std::memory_order_relaxed);
  if (!Read(&frame)) {
    p.unreadable.fetch_add(1u, std::memory_order_relaxed);
  } else {
    if (p.have_present.load(std::memory_order_acquire)) {
      const std::uint32_t step = frame - p.last_present_frame.load(std::memory_order_acquire);
      (step == 0u ? p.step0 : step == 1u ? p.step1 : p.step_more).fetch_add(1u, std::memory_order_relaxed);
    }
    p.last_present_frame.store(frame, std::memory_order_release);
    p.have_present.store(true, std::memory_order_release);
  }
  std::uint64_t due = p.next_log_ms.load(std::memory_order_relaxed);
  if (due == 0u) {
    p.next_log_ms.store(now_ms + 5000u, std::memory_order_relaxed);
    return;
  }
  if (now_ms < due || !p.next_log_ms.compare_exchange_strong(due, now_ms + 5000u)) return;
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit game frame probe (5 s): presents {} (number unreadable {}); the game's frame number rose "
                  "by 1 at {} presents, by 0 at {}, by more at {} (now {}); main-camera captures {}: number = last "
                  "presented + 1 {}, = last presented {}, other {}",
                  p.presents.exchange(0u), p.unreadable.exchange(0u), p.step1.exchange(0u), p.step0.exchange(0u),
                  p.step_more.exchange(0u), p.last_present_frame.load(), p.captures.exchange(0u),
                  p.capture_next.exchange(0u), p.capture_same.exchange(0u), p.capture_other.exchange(0u))
          .c_str());
}
#endif

}  // namespace renodx::games::detroitbecomehuman::dlss::game_frame
