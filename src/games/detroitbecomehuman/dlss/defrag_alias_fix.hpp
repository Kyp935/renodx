/*
 * SPDX-License-Identifier: MIT
 *
 * Detroit memory tidy-up fix (Dec 3 2026, all builds). the author: "the game crashed when i went to the main menu", with
 * Ultrawide on at the Quality render scale ("i switched back to ultra performance mode and it stopped crashing").
 *
 * What goes wrong (game code, Epic build; found with call stacks and the disassembly, Dec 3 2026):
 * - Every frame the game tidies its GPU memory (0x14035D790 -> 0x140666740, switched on by default at settings+0x1205).
 *   0x140665CD0 picks up to 50 textures and buffers a frame; its memory manager then moves some of them to new places.
 * - Moving a texture (0x140665F60): it makes a copy (0x140679930), copies the pixels, then swaps the copy into the old
 *   texture (0x140679BF0). The swap also points every texture in the old one's group (+0xF8, +0x2E8) at the new
 *   image (0x140679B30 copies the image handle at +0x128 and remakes their views).
 * - For ordinary textures the group is the same image's other views, so that is right. The render targets are
 *   different: the game makes them as memory-sharing ("alias", VK_IMAGE_CREATE_ALIAS_BIT) images, one image each, in
 *   one group. When the tidy-up moved the 230x7744 fog render target, the 3440x1440 screen and UI targets were pointed
 *   at it, the game drew a 3440x1440 frame buffer into a 230-wide image, and the GPU stopped (Xid 13, "WIDTH CT
 *   Violation", then VK_ERROR_DEVICE_LOST). Logged: width_check.hpp, wip\rt-poc\captures\*-2026-12-03-*.
 * - It only happens when that render target sits where the tidy-up wants to move it: Ultrawide at a high render scale
 *   (bigger targets) with the memory DGI's other work leaves; it began after the RT and release builds were merged.
 *
 * The fix: the tidy-up's pick (0x140665DA0, "test byte [rbx+0x314], 0x20 / jne skip", the game's own "do not move"
 * test) also skips textures made as alias images. The game sets that with bit 31 of the texture's +0x110 flags, the
 * same bit its image creation (0x14067A6E6) turns into VK_IMAGE_CREATE_ALIAS_BIT. Those stay where they are, as the
 * game's own pinned textures do; everything else is tidied as before. Nothing on screen changes.
 *
 * Patched once when the add-on loads (before the game draws), only when the bytes match this build. Dec 13 2026: Steam
 * Build 12158144 too (exe_build.hpp): the same 35 bytes found once in the Steam exe, 0x740 lower (the "do not move"
 * test reads the same +0x314 offset there). The jump in the
 * game is one aligned 8-byte write; the new test runs in a small block of memory next to the game.
 */

#pragma once

#include <Windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>

#include <include/reshade.hpp>

#include "exe_build.hpp"

namespace renodx::games::detroitbecomehuman::dlss::defrag_alias_fix {

// Epic build addresses; Steam Build 12158144 has the same code at kSteamShift lower (each site matched once).
inline constexpr std::uintptr_t kCheckRva = 0x665DA0u;     // test byte ptr [rbx+0x314], 0x20
inline constexpr std::uintptr_t kContinueRva = 0x665DA9u;  // add the texture to the tidy-up's list
inline constexpr std::uintptr_t kSkipRva = 0x665E00u;      // next texture
inline constexpr std::uintptr_t kSteamShift = 0x740u;      // Epic 0x665D86 -> Steam 0x665646 (check 0x665660, skip 0x6656C0)
// 0x140665D86..0x140665DA9: mov rax,[rbx]; mov rcx,rbx; call [rax+18h]; test al,al; jne +16h; mov rax,[rbx];
// mov rcx,rbx; call [rax+10h]; test al,al; je +60h; test byte [rbx+314h],20h; jne +57h.
inline constexpr std::uintptr_t kExpectedRva = 0x665D86u;
inline constexpr std::uint8_t kExpected[] = {0x48, 0x8B, 0x03, 0x48, 0x8B, 0xCB, 0xFF, 0x50, 0x18, 0x84, 0xC0, 0x75,
                                             0x16, 0x48, 0x8B, 0x03, 0x48, 0x8B, 0xCB, 0xFF, 0x50, 0x10, 0x84, 0xC0,
                                             0x74, 0x60, 0xF6, 0x83, 0x14, 0x03, 0x00, 0x00, 0x20, 0x75, 0x57};
static_assert(kExpectedRva + sizeof(kExpected) == kContinueRva);

inline std::atomic<std::uint32_t> g_kept{0u};  // alias textures the tidy-up passed over (written by the game thread)
inline std::atomic<bool> g_installed{false};

// Memory within +-2 GB of the game (the jump in the game is a 5-byte relative jump). nullptr when none is free.
inline std::uint8_t* AllocateNear(std::uintptr_t anchor, std::size_t size) {
  SYSTEM_INFO info = {};
  GetSystemInfo(&info);
  const std::uintptr_t granularity = info.dwAllocationGranularity != 0u ? info.dwAllocationGranularity : 0x10000u;
  constexpr std::uintptr_t kReach = 0x7FF00000u;
  const std::uintptr_t lowest = anchor > kReach ? anchor - kReach : granularity;
  const std::uintptr_t highest = anchor + kReach;
  // Below the game first (the usual free space), then above it.
  for (int direction = 0; direction < 2; ++direction) {
    std::uintptr_t address = (anchor & ~(granularity - 1u));
    for (int tries = 0; tries < 4096; ++tries) {
      if (direction == 0) {
        if (address < lowest + granularity) break;
        address -= granularity;
      } else {
        address += granularity;
        if (address + size > highest) break;
      }
      MEMORY_BASIC_INFORMATION region = {};
      if (VirtualQuery(reinterpret_cast<void*>(address), &region, sizeof(region)) == 0u) continue;
      if (region.State != MEM_FREE) {
        // Skip the whole used region.
        const auto start = reinterpret_cast<std::uintptr_t>(region.AllocationBase != nullptr ? region.AllocationBase
                                                                                               : region.BaseAddress);
        const auto end = reinterpret_cast<std::uintptr_t>(region.BaseAddress) + region.RegionSize;
        if (direction == 0 && start > granularity) {
          address = (start & ~(granularity - 1u));
        } else if (direction == 1) {
          address = ((end + granularity - 1u) & ~(granularity - 1u)) - granularity;
        }
        continue;
      }
      void* block = VirtualAlloc(reinterpret_cast<void*>(address), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
      if (block != nullptr) return static_cast<std::uint8_t*>(block);
    }
  }
  return nullptr;
}

// Patches the tidy-up's pick (once, when the add-on loads). False (nothing changed) when this exe differs.
inline bool Install() {
  if (g_installed.load(std::memory_order_acquire)) return true;
  auto* module = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module == nullptr) return false;
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(module + dos->e_lfanew);
  const exe_build::Build build = exe_build::Detect();
  const std::uintptr_t shift = build == exe_build::Build::kSteam ? kSteamShift : 0u;
  if (nt->Signature != IMAGE_NT_SIGNATURE || build == exe_build::Build::kUnknown
      || nt->OptionalHeader.SizeOfImage <= kSkipRva - shift
      || std::memcmp(module + kExpectedRva - shift, kExpected, sizeof(kExpected)) != 0) {
    reshade::log::message(reshade::log::level::warning,
                          "Detroit memory fix: this DetroitBecomeHuman.exe is not the build the fix was made for; "
                          "the game's memory tidy-up is left as it is (the Ultrawide menu crash can happen).");
    return false;
  }
  auto* check = module + kCheckRva - shift;
  const auto check_address = reinterpret_cast<std::uintptr_t>(check);
  if ((check_address & 7u) != 0u) return false;  // the jump goes in with one aligned 8-byte write

  constexpr std::size_t kCaveSize = 0x1000u;
  std::uint8_t* cave = AllocateNear(check_address, kCaveSize);
  if (cave == nullptr) {
    reshade::log::message(reshade::log::level::warning,
                          "Detroit memory fix: no free memory next to the game; the game's memory tidy-up is left as "
                          "it is (the Ultrawide menu crash can happen).");
    return false;
  }

  // The new test (offsets in the comments):
  // 00 test byte ptr [rbx+0x314], 0x20   the game's own "do not move" test
  // 07 jne skip
  // 09 test byte ptr [rbx+0x113], 0x80   bit 31 of the +0x110 flags: made as an alias image
  // 10 jne kept
  // 12 jmp [rip+0] -> continue           (rax and the flags are not read at either target)
  // 20 kept: mov rax, &g_kept
  // 2A lock inc dword ptr [rax]
  // 2D skip: jmp [rip+0] -> next texture
  std::uint8_t code[0x3B] = {
      0xF6, 0x83, 0x14, 0x03, 0x00, 0x00, 0x20,  // 00
      0x75, 0x24,                                // 07 -> 2D
      0xF6, 0x83, 0x13, 0x01, 0x00, 0x00, 0x80,  // 09
      0x75, 0x0E,                                // 10 -> 20
      0xFF, 0x25, 0x00, 0x00, 0x00, 0x00,        // 12
      0, 0, 0, 0, 0, 0, 0, 0,                    // 18: continue address
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,        // 20: mov rax, imm64
      0xF0, 0xFF, 0x00,                          // 2A
      0xFF, 0x25, 0x00, 0x00, 0x00, 0x00,        // 2D
      0, 0, 0, 0, 0, 0, 0, 0,                    // 33: skip address
  };
  const std::uint64_t continue_address = reinterpret_cast<std::uint64_t>(module + kContinueRva - shift);
  const std::uint64_t skip_address = reinterpret_cast<std::uint64_t>(module + kSkipRva - shift);
  const std::uint64_t counter_address = reinterpret_cast<std::uint64_t>(&g_kept);
  static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t));
  std::memcpy(code + 0x18, &continue_address, 8);
  std::memcpy(code + 0x22, &counter_address, 8);
  std::memcpy(code + 0x33, &skip_address, 8);
  std::memset(cave, 0xCC, kCaveSize);
  std::memcpy(cave, code, sizeof(code));
  DWORD cave_protection = 0u;
  if (VirtualProtect(cave, kCaveSize, PAGE_EXECUTE_READ, &cave_protection) == FALSE) {
    (void)VirtualFree(cave, 0u, MEM_RELEASE);
    return false;
  }
  (void)FlushInstructionCache(GetCurrentProcess(), cave, kCaveSize);

  // jmp rel32 cave; int3 x3 (the old jne's last byte at +8 is never reached).
  const auto relative = static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(cave))
                        - static_cast<std::int64_t>(check_address + 5u);
  if (relative > INT32_MAX || relative < INT32_MIN) {
    (void)VirtualFree(cave, 0u, MEM_RELEASE);
    return false;
  }
  const auto relative32 = static_cast<std::int32_t>(relative);
  std::uint8_t jump[8] = {0xE9, 0, 0, 0, 0, 0xCC, 0xCC, 0xCC};
  std::memcpy(jump + 1, &relative32, 4);
  LONG64 original = 0;
  LONG64 replacement = 0;
  std::memcpy(&original, kExpected + (kCheckRva - kExpectedRva), 8);
  std::memcpy(&replacement, jump, 8);

  DWORD old_protection = 0u;
  if (VirtualProtect(check, 8u, PAGE_EXECUTE_READWRITE, &old_protection) == FALSE) {
    (void)VirtualFree(cave, 0u, MEM_RELEASE);
    return false;
  }
  const bool written = InterlockedCompareExchange64(reinterpret_cast<volatile LONG64*>(check), replacement, original)
                       == original;
  DWORD restored = 0u;
  (void)VirtualProtect(check, 8u, old_protection, &restored);
  (void)FlushInstructionCache(GetCurrentProcess(), check, 8u);
  if (!written) {
    (void)VirtualFree(cave, 0u, MEM_RELEASE);
    reshade::log::message(reshade::log::level::warning,
                          "Detroit memory fix: the game's code changed while patching; left as it is.");
    return false;
  }
  g_installed.store(true, std::memory_order_release);
  reshade::log::message(reshade::log::level::info,
                        "Detroit memory fix: the game's memory tidy-up now leaves its shared render targets in place "
                        "(the Ultrawide menu crash).");
  return true;
}

// Logs the first time the tidy-up passes over a render target, then at most every 10 minutes. The count is how often
// one was offered (the tidy-up looks at every texture in turn, 50 a frame); before the fix each could have been moved.
inline void Report() {
  if (!g_installed.load(std::memory_order_relaxed)) return;
  static std::uint32_t logged = 0u;
  static auto last = std::chrono::steady_clock::time_point{};
  const std::uint32_t kept = g_kept.load(std::memory_order_relaxed);
  if (kept == logged) return;
  const auto now = std::chrono::steady_clock::now();
  if (last != std::chrono::steady_clock::time_point{} && now - last < std::chrono::minutes(10)) return;
  last = now;
  logged = kept;
  reshade::log::message(reshade::log::level::info,
                        std::format("Detroit memory fix: the game's memory tidy-up has passed over its shared render "
                                    "targets {} times so far (they stay in place).",
                                    kept)
                            .c_str());
}

}  // namespace renodx::games::detroitbecomehuman::dlss::defrag_alias_fix
