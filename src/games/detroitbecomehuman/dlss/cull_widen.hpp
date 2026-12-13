/*
 * SPDX-License-Identifier: MIT
 *
 * Wider Culling (Dec 9 2026; the RT window's "Wider Culling", RtPocWiderCulling, Off by default). the author: "more
 * real-time off-screen data, including directly behind the Player camera".
 *
 * Found Dec 9 2026 with the culling probe (cull_probe.hpp; Eden Club, Epic build): the main camera's view block (heap)
 * holds _mView, the projection, the camera position, then a frustum object (+0x90): six view-space planes (xyz unit
 * normal pointing out, w distance; inside when dot(n, p) + w <= 0): near (0, 0, 1, 0.1), far (0, 0, -1, -10000),
 * left, right, bottom, top (w 0: through the eye). FUN_1405FCE20 (RVA 0x5FCE20; frustum*, const float* projection,
 * float, float) builds such an object from a projection, once per frame for the main camera (14 callers: shadow views,
 * lights, ...); FUN_1405EE1C0 (RVA 0x5EE1C0; bool (const box*, const planes*)) tests an object's box against the six
 * planes (FUN_1405EE440 per plane), ~1,600 times a frame, from 12 call sites.
 *
 * Dec 9 2026 ~17:00 first version: after the game built the MAIN camera's frustum (perspective, wider than 4:3), its
 * near and four side planes were moved out by R metres IN the game's object. the author, 30 m, at night in the street:
 * "map disappears when looking at certain angle" (buildings in front of the camera gone over part of the screen). The
 * game uses that frustum for more than the box test (the 12 callers include other systems, and other code may read
 * the planes or copies of them), so changing it in place changed more than which objects are drawn.
 *
 * Dec 9 2026 evening (mode 0, the default): the game's planes are still widened in place (the draw list is built from
 * copies of them that the box test never sees unchanged, so only that widens it), and a hook on the box test gives
 * the game's own planes back to the call sites left out: site 11 (exe+0xBA5598), which tests every object against the
 * main camera's planes for visibility + camera distance (LOD / streaming), not for drawing. Test builds:
 * "widensites=0x..." picks the sites, "widenmode=1" tries the research variant (the game's planes untouched, only
 * exact copies widened in the box test: it left the draw list unwidened). The box test hook runs through a register-
 * saving thunk (its callers rely on rcx surviving the call).
 *
 * Hooked only when the setting is on with ray tracing on at the game's start; Off = never hooked. The bytes at both
 * RVAs are checked first, so an unknown game build is never patched. Dec 13 2026: Steam Build 12158144 has its own
 * addresses (exe_build.hpp; the same bytes found once each in the Steam exe). F12 (RT paused) or the setting back to Off
 * leave the hooks in place with R = 0: pass-through.
 */

#pragma once

#include <Windows.h>
#include <intrin.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <mutex>
#include <string>

#include <include/reshade.hpp>

#include <detours.h>

#include "exe_build.hpp"

namespace renodx::games::detroitbecomehuman::dlss::cull_widen {

inline void Log(const std::string& text) {
  reshade::log::message(reshade::log::level::info, ("Detroit wider culling: " + text).c_str());
}

inline constexpr exe_build::Rva kFrustumBuild = {0x5FCE20u, 0x5FCD40u};
inline constexpr std::uint8_t kFrustumBuildStart[] = {0x48, 0x8B, 0xC4, 0x55, 0x48, 0x8D, 0x68, 0xC8, 0x48, 0x81, 0xEC,
                                                      0x30, 0x01, 0x00, 0x00, 0x0F, 0x28, 0x05};
inline constexpr exe_build::Rva kBoxTest = {0x5EE1C0u, 0x5EE0E0u};
inline constexpr std::uint8_t kBoxTestStart[] = {0x48, 0x83, 0xEC, 0x48, 0x4C, 0x8B, 0xC2, 0x0F, 0x29, 0x74,
                                                 0x24, 0x30, 0x4C, 0x8B, 0xCA, 0x48, 0x8D, 0x54, 0x24, 0x20};
// The box test's 12 call sites (return addresses, exe RVAs; Epic build, then the same sites in Steam Build 12158144).
// Bit i of the site mask = site i; bit 12 = any other caller.
inline constexpr std::array<std::uintptr_t, 12> kSitesEpic = {
    0x140185u, 0x140192u, 0x14020Fu, 0x14025Bu, 0x141D0Fu, 0x14988Au,
    0x275E5Cu, 0x2813A3u, 0x2B868Eu, 0x2B909Bu, 0x5ED1D5u, 0xBA5598u};
inline constexpr std::array<std::uintptr_t, 12> kSitesSteam = {
    0x13FAE5u, 0x13FAF2u, 0x13FB6Fu, 0x13FBBBu, 0x14166Fu, 0x1491EAu,
    0x27572Cu, 0x280C73u, 0x2B7F5Eu, 0x2B896Bu, 0x5ED0F5u, 0xBA5418u};
[[nodiscard]] inline const std::array<std::uintptr_t, 12>& Sites() {
  return exe_build::Detect() == exe_build::Build::kSteam ? kSitesSteam : kSitesEpic;
}
inline constexpr std::uint32_t kAllSites = 0x1FFFu;
// Site 11 (exe+0xBA5598, the function at 0x140BA533A) is left out by default (Dec 9 2026 evening): it tests every object
// against the main camera's planes, then takes its distance from the camera (+0x80 of the view block) - visibility and
// distance for LOD / streaming, not the draw list. With the wider planes ~89 % of its objects passed only because of
// them (Eden Club front), so objects behind the camera competed with the view. It was thought to cause 'map disappears
// when looking at certain angle' at 30 m and the broken rigging and crashes at 60 m; later shown NOT to be the cause of
// the vanishing (notes\Features\RT off-screen objects.md), so leaving it out rests on no proven cause (band-aid list,
// notes\Workflow\Band-aids.md).
inline constexpr std::uint32_t kDefaultSites = kAllSites & ~(1u << 11u);

using FrustumBuild = void (*)(void* frustum, const float* projection, float a, float b);
using BoxTest = bool (*)(const void* box, const float* planes);
inline FrustumBuild g_frustum_build_original = nullptr;
inline BoxTest g_box_test_original = nullptr;
inline std::atomic<float> g_widen{0.f};                 // metres; 0 = the game's own planes
inline std::atomic<int> g_mode{0};                       // 0 the game's planes, sites left out (default); 1 box test only (test)
inline std::atomic<std::uint32_t> g_sites{kDefaultSites};  // call sites that get the wider box
inline std::atomic<std::uint64_t> g_widened{0u};        // main-camera frustums widened (per 5 s, test log)
inline std::atomic<std::uint64_t> g_frustum_calls{0u};  // frustums built (per 5 s, test log)
inline std::mutex g_install_mutex;
inline int g_install_state = 0;  // 0 not tried, 1 hooked, -1 failed (not tried again)
inline std::uintptr_t g_exe_base = 0u;

// The main camera's latest frustums (the main view and its 287x120 copy, this and the last frame): the game's planes
// and the widened copy. Written by the builder hook, read by the box test hook (seqlock: odd = being written).
struct MainPlanes {
  std::atomic<std::uint32_t> seq{0u};
  float game[24] = {};
  float wide[24] = {};
};
inline std::array<MainPlanes, 4> g_main;
inline std::atomic<std::uint32_t> g_main_next{0u};
inline std::mutex g_main_write_mutex;

// Per call site (test logs): box tests on the main camera's planes, and objects that passed only with the wider box.
inline std::array<std::atomic<std::uint64_t>, 13> g_site_tests = {};
inline std::array<std::atomic<std::uint64_t>, 13> g_site_extra = {};
inline std::array<std::atomic<std::uint64_t>, 13> g_site_kept_game = {};  // not allowed: the game's box used

inline int SiteIndex(std::uintptr_t return_address) {
  const std::uintptr_t rva = return_address - g_exe_base;
  const auto& sites = Sites();
  for (std::size_t i = 0u; i < sites.size(); ++i) {
    if (sites[i] == rva) return static_cast<int>(i);
  }
  return 12;
}

// The widened copy of the planes: near w = -R (up to R metres behind the eye), the four sides R metres further out.
// Test builds (Dec 9 2026 evening, the author's spot: the club's interior vanished): "widennear=" / "widenside=" metres for the
// near plane / the four side planes on their own (-1 = the setting's metres).
inline std::atomic<float> g_widen_near{-1.f};
inline std::atomic<float> g_widen_side{-1.f};
inline std::atomic<std::uintptr_t> g_main_frustum{0u};  // the main camera's frustum object last built (test log)

inline void Widen(const float* game, float* wide, float r) {
  std::memcpy(wide, game, sizeof(float) * 24u);
  const float near_test = g_widen_near.load(std::memory_order_relaxed);
  const float side_test = g_widen_side.load(std::memory_order_relaxed);
  // Dec 9 2026 ~20:50: the near plane stays the game's by default. the author's spot (Eden Club tube room, 30 m): moving
  // it behind the camera made the club's interior vanish (side planes alone: fine; near plane alone: gone). Test
  // builds' "widennear=R" still moves it, to find what reads it.
  const float r_near = near_test >= 0.f ? near_test : 0.f;
  const float r_side = side_test >= 0.f ? side_test : r;
  if (r_near > 0.f) wide[3] = -r_near;
  for (int p = 2; p < 6; ++p) wide[p * 4 + 3] -= r_side;
}

inline void SetNearSideTest(float near_metres, float side_metres) {
  g_widen_near.store(near_metres, std::memory_order_relaxed);
  g_widen_side.store(side_metres, std::memory_order_relaxed);
}

inline bool IsMainCamera(const float* planes, const float* projection) {
  // Perspective (w = -z), and wider than 4:3: the main camera (and its 287x120 copy); lamp views are square.
  if (projection[11] != -1.f || projection[15] != 0.f || !(projection[0] > 0.f)) return false;
  if (!(projection[5] / projection[0] > 1.4f)) {
    // Dec 10 2026 (release skim): say once when a 4:3-ish main camera is the reason nothing widens (lamp views are 1:1).
    static std::atomic<bool> narrow_logged{false};
    const float aspect = projection[5] / projection[0];
    if (aspect > 1.05f && !narrow_logged.exchange(true, std::memory_order_relaxed)) {
      Log(std::format("off for this screen shape ({:.2f}:1; it needs wider than 1.4:1).", aspect));
    }
    return false;
  }
  // Only when the planes look as found (near (0, 0, 1, w), 0 < w < 1): never touch another layout.
  return std::abs(planes[2] - 1.f) < 1e-3f && planes[3] > 0.f && planes[3] < 1.f;
}

// Dec 9 2026 ~21:00 (finding what reads the widened near plane): the builder's callers that build a main-camera
// frustum, by return address (test log), and "widennearcallers=0x..." (hex mask over the first 8 such callers in the
// order first seen; 0xFF all): the near plane moves only for those (with "widennear=R").
inline std::array<std::atomic<std::uintptr_t>, 8> g_main_callers = {};
inline std::array<std::atomic<std::uint64_t>, 8> g_main_caller_builds = {};
inline std::array<std::atomic<std::uintptr_t>, 8> g_main_caller_frustum = {};
inline std::atomic<std::uint32_t> g_near_callers{0xFFu};

inline int MainCallerIndex(std::uintptr_t return_address) {
  for (std::size_t i = 0u; i < g_main_callers.size(); ++i) {
    std::uintptr_t seen = g_main_callers[i].load(std::memory_order_relaxed);
    if (seen == return_address) return static_cast<int>(i);
    if (seen == 0u && g_main_callers[i].compare_exchange_strong(seen, return_address)) return static_cast<int>(i);
    if (seen == return_address) return static_cast<int>(i);
  }
  return -1;
}

inline void SetNearCallers(std::uint32_t mask) { g_near_callers.store(mask & 0xFFu, std::memory_order_relaxed); }

inline void FrustumBuildHook(void* frustum, const float* projection, float a, float b) {
  g_frustum_build_original(frustum, projection, a, b);
  g_frustum_calls.fetch_add(1u, std::memory_order_relaxed);
  const float r = g_widen.load(std::memory_order_relaxed);
  if (!(r > 0.f) || frustum == nullptr || projection == nullptr) return;
  auto* planes = static_cast<float*>(frustum);
  if (!IsMainCamera(planes, projection)) return;
  g_main_frustum.store(reinterpret_cast<std::uintptr_t>(frustum), std::memory_order_relaxed);
  const int caller = MainCallerIndex(reinterpret_cast<std::uintptr_t>(_ReturnAddress()));
  if (caller >= 0) {
    g_main_caller_builds[caller].fetch_add(1u, std::memory_order_relaxed);
    g_main_caller_frustum[caller].store(reinterpret_cast<std::uintptr_t>(frustum), std::memory_order_relaxed);
  }
  const bool near_here = caller >= 0 && (g_near_callers.load(std::memory_order_relaxed) & (1u << caller)) != 0u;
  {
    const std::lock_guard lock(g_main_write_mutex);
    auto& slot = g_main[g_main_next.fetch_add(1u, std::memory_order_relaxed) % g_main.size()];
    slot.seq.fetch_add(1u, std::memory_order_acq_rel);  // odd: being written
    std::memcpy(slot.game, planes, sizeof(slot.game));
    Widen(planes, slot.wide, r);
    if (!near_here) slot.wide[3] = planes[3];  // this caller keeps the game's near plane
    slot.seq.fetch_add(1u, std::memory_order_release);  // even: ready
    // Mode 0 (the default since Dec 9 2026 ~19:20): the game's own planes move out, so the draw list (built from
    // copies of them the box test never sees unchanged) widens; the box test hook gives the game's planes back to
    // the call sites left out (site 11).
    if (g_mode.load(std::memory_order_relaxed) == 0) std::memcpy(planes, slot.wide, sizeof(slot.wide));
  }
  g_widened.fetch_add(1u, std::memory_order_relaxed);
}

// Mode 0: finds the game's planes behind these widened ones (by content). False: not the main camera's widened planes.
inline bool FindGame(const float* planes, float* game) {
  float given[24];
  std::memcpy(given, planes, sizeof(given));
  for (auto& slot : g_main) {
    const std::uint32_t s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0u || (s1 & 1u) != 0u) continue;
    if (std::memcmp(slot.wide, given, sizeof(given)) != 0) continue;
    std::memcpy(game, slot.game, sizeof(float) * 24u);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (slot.seq.load(std::memory_order_relaxed) == s1) return true;
  }
  return false;
}

// Finds the widened copy of these planes (the main camera's, by content). False: not the main camera's.
inline bool FindWide(const float* planes, float* wide) {
  float given[24];
  std::memcpy(given, planes, sizeof(given));
  for (auto& slot : g_main) {
    const std::uint32_t s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0u || (s1 & 1u) != 0u) continue;
    if (std::memcmp(slot.game, given, sizeof(given)) != 0) continue;
    std::memcpy(wide, slot.wide, sizeof(float) * 24u);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (slot.seq.load(std::memory_order_relaxed) == s1) return true;
  }
  return false;
}

// Called from the register-saving thunk below (MakeBoxTestThunk) with the caller's return address.
inline bool BoxTestHook(const void* box, const float* planes, std::uintptr_t return_address) {
  const float r = g_widen.load(std::memory_order_relaxed);
  if (r > 0.f && planes != nullptr && g_mode.load(std::memory_order_relaxed) == 0) {
    alignas(16) float game[24];
    if (FindGame(planes, game)) {
      const int site = SiteIndex(return_address);
      g_site_tests[site].fetch_add(1u, std::memory_order_relaxed);
      if ((g_sites.load(std::memory_order_relaxed) & (1u << site)) == 0u) {
        g_site_kept_game[site].fetch_add(1u, std::memory_order_relaxed);
        return g_box_test_original(box, game);
      }
#ifdef DETROIT_TEST_TOOLS
      const bool wide_pass = g_box_test_original(box, planes);
      if (wide_pass && !g_box_test_original(box, game)) g_site_extra[site].fetch_add(1u, std::memory_order_relaxed);
      return wide_pass;
#endif
    }
    return g_box_test_original(box, planes);
  }
  if (r > 0.f && planes != nullptr && g_mode.load(std::memory_order_relaxed) == 1) {
    alignas(16) float wide[24];
    if (FindWide(planes, wide)) {
      const int site = SiteIndex(return_address);
      g_site_tests[site].fetch_add(1u, std::memory_order_relaxed);
      if ((g_sites.load(std::memory_order_relaxed) & (1u << site)) == 0u) {
        g_site_kept_game[site].fetch_add(1u, std::memory_order_relaxed);
        return g_box_test_original(box, planes);
      }
      const bool wide_pass = g_box_test_original(box, wide);
#ifdef DETROIT_TEST_TOOLS
      if (wide_pass && !g_box_test_original(box, planes)) g_site_extra[site].fetch_add(1u, std::memory_order_relaxed);
#endif
      return wide_pass;
    }
  }
  return g_box_test_original(box, planes);
}

// The box test's callers rely on more than the calling convention (Dec 9 2026 evening, crash at exe+0x2813AB reading
// through rcx right after the call at site 7): the game was compiled knowing FUN_1405EE1C0 leaves rcx (and others)
// untouched, so a plain C++ hook that changes rcx crashes it. The hook therefore goes through this thunk, which keeps
// rcx, rdx, r8-r11 and xmm0-xmm5 as they were and returns only al:
//   push rcx, rdx, r8, r9, r10, r11; sub rsp, 0x88; movups [rsp+0x20..0x70], xmm0..xmm5
//   mov r8, [rsp+0xB8] (the caller's return address); mov rax, BoxTestHook; call rax
//   movups xmm0..xmm5, [rsp+0x20..0x70]; add rsp, 0x88; pop r11, r10, r9, r8, rdx, rcx; ret
// (rsp is 16-byte aligned at the call: 8 on entry + 6 pushes + 0x88.)
inline void* MakeBoxTestThunk() {
  std::uint8_t code[] = {
      0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,  // push rcx rdx r8 r9 r10 r11
      0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00,                    // sub rsp, 0x88
      0x0F, 0x11, 0x44, 0x24, 0x20, 0x0F, 0x11, 0x4C, 0x24, 0x30,  // movups [rsp+0x20], xmm0; [rsp+0x30], xmm1
      0x0F, 0x11, 0x54, 0x24, 0x40, 0x0F, 0x11, 0x5C, 0x24, 0x50,  // xmm2, xmm3
      0x0F, 0x11, 0x64, 0x24, 0x60, 0x0F, 0x11, 0x6C, 0x24, 0x70,  // xmm4, xmm5
      0x4C, 0x8B, 0x84, 0x24, 0xB8, 0x00, 0x00, 0x00,              // mov r8, [rsp+0xB8]
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,                          // mov rax, imm64 (BoxTestHook)
      0xFF, 0xD0,                                                  // call rax
      0x0F, 0x10, 0x44, 0x24, 0x20, 0x0F, 0x10, 0x4C, 0x24, 0x30,  // movups xmm0, [rsp+0x20]; xmm1
      0x0F, 0x10, 0x54, 0x24, 0x40, 0x0F, 0x10, 0x5C, 0x24, 0x50,  // xmm2, xmm3
      0x0F, 0x10, 0x64, 0x24, 0x60, 0x0F, 0x10, 0x6C, 0x24, 0x70,  // xmm4, xmm5
      0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00,                    // add rsp, 0x88
      0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59,  // pop r11 r10 r9 r8 rdx rcx
      0xC3};                                                       // ret
  const auto hook = reinterpret_cast<std::uint64_t>(&BoxTestHook);
  std::memcpy(code + 57, &hook, sizeof(hook));
  void* memory = VirtualAlloc(nullptr, sizeof(code), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (memory == nullptr) return nullptr;
  std::memcpy(memory, code, sizeof(code));
  DWORD old = 0;
  if (!VirtualProtect(memory, sizeof(code), PAGE_EXECUTE_READ, &old)) {
    VirtualFree(memory, 0, MEM_RELEASE);
    return nullptr;
  }
  FlushInstructionCache(GetCurrentProcess(), memory, sizeof(code));
  return memory;
}

// Hooks the frustum builder and the box test (once; later calls return the first result). Called at startup only
// (addon.cpp, the same point as the other exe patches, before the game draws), with the current thread given to
// Detours as the test builds did: suspending the game's other threads from there could stop one that holds the heap
// lock.
inline bool InstallSlotCounter();
inline bool InstallFrustumHook() {
  std::lock_guard lock(g_install_mutex);
  if (g_install_state != 0) return g_install_state > 0;
  g_install_state = -1;
  auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  const std::uintptr_t frustum_rva = kFrustumBuild.Get();
  const std::uintptr_t box_rva = kBoxTest.Get();
  if (base == nullptr || frustum_rva == 0u || box_rva == 0u
      || std::memcmp(base + frustum_rva, kFrustumBuildStart, sizeof(kFrustumBuildStart)) != 0
      || std::memcmp(base + box_rva, kBoxTestStart, sizeof(kBoxTestStart)) != 0) {
    Log("the frustum builder's or box test's bytes do not match (another game build?): not hooked, the setting does "
        "nothing");
    return false;
  }
  g_exe_base = reinterpret_cast<std::uintptr_t>(base);
  g_frustum_build_original = reinterpret_cast<FrustumBuild>(base + frustum_rva);
  g_box_test_original = reinterpret_cast<BoxTest>(base + box_rva);
  void* const box_thunk = MakeBoxTestThunk();
  if (box_thunk == nullptr) {
    Log("the box test thunk could not be made: not hooked, the setting does nothing");
    return false;
  }
  bool ok = DetourTransactionBegin() == NO_ERROR && DetourUpdateThread(GetCurrentThread()) == NO_ERROR
            && DetourAttach(reinterpret_cast<PVOID*>(&g_frustum_build_original),
                            reinterpret_cast<PVOID>(&FrustumBuildHook)) == NO_ERROR
            && DetourAttach(reinterpret_cast<PVOID*>(&g_box_test_original), box_thunk)
                   == NO_ERROR;
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    if (!ok) (void)DetourTransactionAbort();
    g_frustum_build_original = nullptr;
    g_box_test_original = nullptr;
    Log("hook failed: the setting does nothing this session");
    return false;
  }
  g_install_state = 1;
  Log("frustum builder (exe+0x5FCE20) and box test (exe+0x5EE1C0) hooked; the game's planes are never changed");
#ifdef DETROIT_TEST_TOOLS
  (void)InstallSlotCounter();  // Dec 11 2026: counting the draw-list slots (test builds)
#endif
  return true;
}

[[nodiscard]] inline bool Hooked() {
  std::lock_guard lock(g_install_mutex);
  return g_install_state > 0;
}

// The setting's metres (0 = the game's own planes). Only once hooked (turning it on from Off applies at the next
// start; the distance and Off apply at once).
inline void SetWiden(float metres) {
  g_widen.store(metres > 0.f && std::isfinite(metres) && Hooked() ? metres : 0.f, std::memory_order_relaxed);
}

// Test builds: "widenmode=0|1" and "widensites=0x1FFF".
inline void SetMode(int mode) { g_mode.store(mode == 1 ? 1 : 0, std::memory_order_relaxed); }
inline void SetSites(std::uint32_t mask) { g_sites.store(mask & kAllSites, std::memory_order_relaxed); }

// The choices of the RT window's "Wider Culling": Off, 15 m, 30 m. 60 m was removed Dec 9 2026: in the busy park
// (Shades of Color) characters behind the camera came out with broken rigging and the game crashed twice in its own
// draw code (nvoglv64 null read from exe+0x64829f; exe+0x66e2f8 at exit), never at 30 m (park, Eden Club, The
// Hostage). Likely past the game's streaming range behind the camera: it draws characters it has unloaded. An old 3
// (60 m) in the ini runs as 30 m.
[[nodiscard]] inline float ChoiceMetres(float choice) {
  constexpr float kMetres[] = {0.f, 15.f, 30.f, 30.f};
  const int index = static_cast<int>(choice + 0.5f);
  return index >= 0 && index < 4 ? kMetres[index] : 0.f;
}

// ---- Draw-list slot counter (Dec 11 2026, test builds; [[Culling and occlusion]] "Open") -----------------------------
// The game puts visible objects into fixed per-frame arrays: FUN_14014BF80 / FUN_14014C050 (object*, list*, value) hand
// out an atomic index (+0xDC, or +0xEC when object+0x3D is set) below a limit (+0xD8 / +0xE8) of *(list+0x10), and
// return -1 when the array is full (the object is dropped from that list). Suspect for the alternate-frame flicker with
// Wider Culling: more objects pass, the arrays fill, and which objects get -1 depends on the jobs' order. These hooks only
// count (calls, -1 returns, the largest index asked for vs the limit); the result is the game's own.
inline constexpr std::uintptr_t kSlotARva = 0x14BF80u;
inline constexpr std::uintptr_t kSlotBRva = 0x14C050u;
inline constexpr std::uint8_t kSlotAStart[] = {0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x7C, 0x24, 0x10, 0x48,
                                               0x8B, 0x42, 0x10, 0x41, 0x83, 0xC9, 0xFF, 0x80, 0x79, 0x3D, 0x00};
inline constexpr std::uint8_t kSlotBStart[] = {0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x7C, 0x24, 0x10, 0x48,
                                               0x8B, 0x42, 0x10, 0x41, 0x83, 0xCA, 0xFF, 0x80, 0x79, 0x3D, 0x00};
using SlotTake = std::uint32_t (*)(void* object, void* list, void* value);
inline SlotTake g_slot_a_original = nullptr;
inline SlotTake g_slot_b_original = nullptr;
inline std::array<std::atomic<std::uint64_t>, 2> g_slot_calls = {};   // [0] the +0xDC arrays, [1] the +0xEC ones
inline std::array<std::atomic<std::uint64_t>, 2> g_slot_full = {};    // -1 returned (dropped)
inline std::array<std::atomic<std::uint32_t>, 2> g_slot_limit = {};   // the last limit seen
inline std::array<std::atomic<std::uint32_t>, 2> g_slot_most = {};    // the largest index asked for (per 5 s)
inline std::atomic<std::uint64_t> g_slot_full_frames{0u};              // frames (by the +0xDC counter's restarts) with any -1

inline std::uint32_t SlotCount(SlotTake original, void* object, void* list, void* value) {
  const std::uint32_t r = original(object, list, value);
  if (object == nullptr || list == nullptr) return r;
  const auto* lists = *reinterpret_cast<std::uint8_t* const*>(static_cast<std::uint8_t*>(list) + 0x10);
  if (lists == nullptr) return r;
  const int k = *(static_cast<const std::uint8_t*>(object) + 0x3D) != 0u ? 1 : 0;
  const std::uint32_t asked = *reinterpret_cast<const std::uint32_t*>(lists + (k == 0 ? 0xDC : 0xEC));
  const std::uint32_t limit = *reinterpret_cast<const std::uint32_t*>(lists + (k == 0 ? 0xD8 : 0xE8));
  g_slot_calls[k].fetch_add(1u, std::memory_order_relaxed);
  g_slot_limit[k].store(limit, std::memory_order_relaxed);
  std::uint32_t most = g_slot_most[k].load(std::memory_order_relaxed);
  while (asked > most && !g_slot_most[k].compare_exchange_weak(most, asked, std::memory_order_relaxed)) {
  }
  if (r == 0xFFFFFFFFu) g_slot_full[k].fetch_add(1u, std::memory_order_relaxed);
  return r;
}
inline std::uint32_t SlotAHook(void* object, void* list, void* value) { return SlotCount(g_slot_a_original, object, list, value); }
inline std::uint32_t SlotBHook(void* object, void* list, void* value) { return SlotCount(g_slot_b_original, object, list, value); }

// Same register-keeping thunk as the box test's (the callers may rely on rcx, rdx, r8-r11, xmm0-5 surviving), but rcx,
// rdx and r8 go to the hook unchanged (the function's three arguments) and eax is returned.
inline void* MakeSlotThunk(void* hook_function) {
  std::uint8_t code[] = {
      0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,  // push rcx rdx r8 r9 r10 r11
      0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00,                    // sub rsp, 0x88
      0x0F, 0x11, 0x44, 0x24, 0x20, 0x0F, 0x11, 0x4C, 0x24, 0x30,  // movups [rsp+0x20], xmm0; [rsp+0x30], xmm1
      0x0F, 0x11, 0x54, 0x24, 0x40, 0x0F, 0x11, 0x5C, 0x24, 0x50,  // xmm2, xmm3
      0x0F, 0x11, 0x64, 0x24, 0x60, 0x0F, 0x11, 0x6C, 0x24, 0x70,  // xmm4, xmm5
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,                          // mov rax, imm64 (the hook)
      0xFF, 0xD0,                                                  // call rax
      0x0F, 0x10, 0x44, 0x24, 0x20, 0x0F, 0x10, 0x4C, 0x24, 0x30,  // movups xmm0, [rsp+0x20]; xmm1
      0x0F, 0x10, 0x54, 0x24, 0x40, 0x0F, 0x10, 0x5C, 0x24, 0x50,  // xmm2, xmm3
      0x0F, 0x10, 0x64, 0x24, 0x60, 0x0F, 0x10, 0x6C, 0x24, 0x70,  // xmm4, xmm5
      0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00,                    // add rsp, 0x88
      0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59,  // pop r11 r10 r9 r8 rdx rcx
      0xC3};                                                       // ret
  const auto hook = reinterpret_cast<std::uint64_t>(hook_function);
  std::memcpy(code + 49, &hook, sizeof(hook));
  void* memory = VirtualAlloc(nullptr, sizeof(code), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (memory == nullptr) return nullptr;
  std::memcpy(memory, code, sizeof(code));
  DWORD old = 0;
  if (!VirtualProtect(memory, sizeof(code), PAGE_EXECUTE_READ, &old)) {
    VirtualFree(memory, 0, MEM_RELEASE);
    return nullptr;
  }
  FlushInstructionCache(GetCurrentProcess(), memory, sizeof(code));
  return memory;
}

// Test builds only, after the frustum hook: hooks both slot functions (counting only). False: not hooked.
inline bool InstallSlotCounter() {
  auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (base == nullptr || std::memcmp(base + kSlotARva, kSlotAStart, sizeof(kSlotAStart)) != 0
      || std::memcmp(base + kSlotBRva, kSlotBStart, sizeof(kSlotBStart)) != 0) {
    Log("draw-list slot counter: the functions' bytes do not match (another game build?): not hooked");
    return false;
  }
  g_slot_a_original = reinterpret_cast<SlotTake>(base + kSlotARva);
  g_slot_b_original = reinterpret_cast<SlotTake>(base + kSlotBRva);
  void* const thunk_a = MakeSlotThunk(reinterpret_cast<void*>(&SlotAHook));
  void* const thunk_b = MakeSlotThunk(reinterpret_cast<void*>(&SlotBHook));
  if (thunk_a == nullptr || thunk_b == nullptr) return false;
  const bool ok = DetourTransactionBegin() == NO_ERROR && DetourUpdateThread(GetCurrentThread()) == NO_ERROR
                  && DetourAttach(reinterpret_cast<PVOID*>(&g_slot_a_original), thunk_a) == NO_ERROR
                  && DetourAttach(reinterpret_cast<PVOID*>(&g_slot_b_original), thunk_b) == NO_ERROR;
  if (!ok || DetourTransactionCommit() != NO_ERROR) {
    if (!ok) (void)DetourTransactionAbort();
    Log("draw-list slot counter: hook failed");
    return false;
  }
  Log("draw-list slot counter: exe+0x14BF80 and exe+0x14C050 hooked (counting only)");
  return true;
}

inline std::string SlotText() {
  if (g_slot_a_original == nullptr) return "draw-list slots: not counted";
  std::string text = "draw-list slots (per 5 s; -1 = full, the object dropped from that list):";
  for (int k = 0; k < 2; ++k) {
    text += std::format(" {} arrays: {} asked, {} dropped, largest index asked {} of a limit {};", k == 0 ? "+0xDC" : "+0xEC",
                        g_slot_calls[k].exchange(0u), g_slot_full[k].exchange(0u), g_slot_most[k].exchange(0u),
                        g_slot_limit[k].load());
  }
  return text;
}
inline std::string WidenText() {
  std::string callers;
  for (std::size_t i = 0u; i < g_main_callers.size(); ++i) {
    const std::uintptr_t at = g_main_callers[i].load(std::memory_order_relaxed);
    if (at == 0u) continue;
    callers += std::format("{}caller {} exe+0x{:X}: {} builds, frustum 0x{:X}{}", callers.empty() ? "" : "; ", i,
                           at - g_exe_base, g_main_caller_builds[i].exchange(0u, std::memory_order_relaxed),
                           g_main_caller_frustum[i].load(std::memory_order_relaxed),
                           (g_near_callers.load(std::memory_order_relaxed) & (1u << i)) != 0u ? " (near moved)" : "");
  }
  std::string sites;
  for (std::size_t i = 0u; i < g_site_tests.size(); ++i) {
    const std::uint64_t tests = g_site_tests[i].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t extra = g_site_extra[i].exchange(0u, std::memory_order_relaxed);
    const std::uint64_t kept = g_site_kept_game[i].exchange(0u, std::memory_order_relaxed);
    if (tests == 0u) continue;
    sites += std::format("{}{}: {} tests, {} extra, {} kept the game's", sites.empty() ? "" : "; ",
                         i < Sites().size() ? std::format("site {} exe+0x{:X}", i, Sites()[i]) : std::string("other"),
                         tests, extra, kept);
  }
  return std::format("wider culling ({:.1f} m, near {:.1f}, sides {:.1f}, mode {}, sites 0x{:X}; main frustum at 0x{:X}): "
                     "main-camera frustums widened {}, frustums built {}; main-camera builders: {}; box tests on the main "
                     "camera's planes by call site: {}; {}",
                     g_widen.load(std::memory_order_relaxed), g_widen_near.load(std::memory_order_relaxed),
                     g_widen_side.load(std::memory_order_relaxed), g_mode.load(std::memory_order_relaxed),
                     g_sites.load(std::memory_order_relaxed), g_main_frustum.load(std::memory_order_relaxed),
                     g_widened.exchange(0u), g_frustum_calls.exchange(0u),
                     callers.empty() ? std::string("none") : callers, sites.empty() ? std::string("none") : sites,
                     SlotText());
}

}  // namespace renodx::games::detroitbecomehuman::dlss::cull_widen
