/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit Jitter Pattern (Dec 3 2026; the author: "FSR at ultra perf looks very aliased/shimmery", then "Longer jitter").
 *
 * The game's camera jitter has 8 positions (log "Detroit jitter pattern": period 8 at 1148x480). AMD (FSR 3.1 docs,
 * "Camera jitter": Halton[2,3], "Ultra Performance 3.0x = 72", custom ratio n: ceil(8 * n^2)) and NVIDIA (DLSS
 * Programming Guide 3.7.1.1: Total Phases = 8 x (target / render)^2, minimum 72 at Ultra Performance) ask for many
 * more, so at low render scales the upscaler cannot fill the screen's pixels and edges shimmer.
 *
 * Where the game makes it (Ghidra, Dec 3 2026): FUN_14016c940 (RVA 0x16C940) picks the jitter for a frame,
 * void(context*, float out[2], uint frame): a switch on the pattern mode, modes 0-3 fixed tables of 2/4/6/8 positions in
 * [0, 1) (Detroit uses mode 3), modes 4-17 Halton(2, 3) through FUN_140603bc0 with 2..1024 positions. Its only caller
 * FUN_14016c790 centres the result (u - 0.5), scales it to the render size, and the game builds every view and object
 * matrix with it, so the jitter must change here (the vertex shaders use per-object _mModelViewProj from the CPU).
 *
 * This replaces that picker with AMD's own formula (ffxFsr3UpscalerGetJitterOffset: Halton(index % phases + 1, 2 / 3);
 * the - 0.5 is the game's caller's) and AMD's phase count for the render scale. Patched once at start (restart to
 * change), only after the function's first bytes match this build; nothing else in the game changes.
 */

#pragma once

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>

#include <include/reshade.hpp>

#include "exe_build.hpp"

namespace renodx::games::detroitbecomehuman::dlss::jitter_patch {

// Epic RVA 0x16C940; Steam Build 12158144 0x16C2A0 (Dec 13 2026, exe_build.hpp: the same bytes found once).
inline constexpr exe_build::Rva kPattern = {0x16C940u, 0x16C2A0u};
// FUN_14016c940's first bytes in the Epic build (and the analysed copy): mov [rsp+10],rbx; push rdi; sub rsp,20;
// mov rax,[rcx]; mov rdi,rdx; mov ebx,r8d; movsxd rdx,[rax+0C]; cmp edx,11.
inline constexpr std::uint8_t kExpectedStart[] = {0x48, 0x89, 0x5C, 0x24, 0x10, 0x57, 0x48, 0x83, 0xEC,
                                                  0x20, 0x48, 0x8B, 0x01, 0x48, 0x8B, 0xFA, 0x41, 0x8B,
                                                  0xD8, 0x48, 0x63, 0x50, 0x0C, 0x83, 0xFA, 0x11};
inline constexpr std::size_t kJumpSize = 14u;  // jmp qword ptr [rip+0]; dq target
static_assert(sizeof(kExpectedStart) >= kJumpSize);

inline std::atomic<std::uint32_t> g_phases{8u};
inline std::atomic<bool> g_installed{false};

// Radical inverse of index in base (Halton), in (0, 1) for index >= 1.
[[nodiscard]] inline float Halton(std::uint32_t index, std::uint32_t base) {
  float fraction = 1.f;
  float result = 0.f;
  while (index > 0u) {
    fraction /= static_cast<float>(base);
    result += fraction * static_cast<float>(index % base);
    index /= base;
  }
  return result;
}

// AMD's phase count for a render scale (render / screen): ceil(8 * (screen / render)^2), at least 8.
[[nodiscard]] inline std::uint32_t PhasesFor(float render_scale) {
  if (!(render_scale > 0.05f) || !(render_scale <= 1.f)) return 8u;
  const float ratio = 1.f / render_scale;
  return std::clamp(static_cast<std::uint32_t>(std::ceil(8.f * ratio * ratio - 1e-3f)), 8u, 1024u);
}

// Replaces FUN_14016c940: same arguments (Windows x64: rcx = context, rdx = out, r8d = frame), same output range.
inline void PatternReplacement(void* /*context*/, float* out, std::uint32_t frame) {
  if (out == nullptr) return;
  const std::uint32_t phases = std::max(1u, g_phases.load(std::memory_order_relaxed));
  const std::uint32_t index = frame % phases + 1u;
  out[0] = Halton(index, 2u);
  out[1] = Halton(index, 3u);
}

// Patches the game's pattern picker (once, at start). False (nothing changed) when this exe's bytes differ.
inline bool Install(float render_scale) {
  if (g_installed.load(std::memory_order_acquire)) return true;
  auto* module = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module == nullptr) return false;
  const std::uintptr_t rva = kPattern.Get();
  auto* target = module + rva;
  if (rva == 0u || std::memcmp(target, kExpectedStart, sizeof(kExpectedStart)) != 0) {
    reshade::log::message(reshade::log::level::warning,
                          "Detroit jitter: this DetroitBecomeHuman.exe is not the build the jitter patch was made for "
                          "(its pattern function differs); the game's own jitter is kept.");
    return false;
  }
  const std::uint32_t phases = PhasesFor(render_scale);
  g_phases.store(phases, std::memory_order_relaxed);
  std::uint8_t jump[kJumpSize] = {0xFF, 0x25, 0x00, 0x00, 0x00, 0x00};
  const auto destination = reinterpret_cast<std::uint64_t>(&PatternReplacement);
  std::memcpy(jump + 6, &destination, sizeof(destination));
  DWORD old_protect = 0u;
  if (VirtualProtect(target, kJumpSize, PAGE_EXECUTE_READWRITE, &old_protect) == FALSE) {
    reshade::log::message(reshade::log::level::warning,
                          "Detroit jitter: could not unprotect the game's pattern function; the game's own jitter is kept.");
    return false;
  }
  std::memcpy(target, jump, kJumpSize);
  DWORD restored = 0u;
  (void)VirtualProtect(target, kJumpSize, old_protect, &restored);
  (void)FlushInstructionCache(GetCurrentProcess(), target, kJumpSize);
  g_installed.store(true, std::memory_order_release);
  reshade::log::message(
      reshade::log::level::info,
      std::format("Detroit jitter: AMD / NVIDIA Halton(2,3) pattern with {} positions (the game's own has 8), for "
                  "render scale {:.3f}",
                  phases, render_scale)
          .c_str());
  return true;
}

}  // namespace renodx::games::detroitbecomehuman::dlss::jitter_patch
