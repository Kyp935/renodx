#pragma once
// Which DetroitBecomeHuman.exe is running (Dec 13 2026, the author: "we have the steam exe, can't we fix it for the steam exe
// too?"). The patches that work on fixed addresses in the exe (game frame number, Wider Culling, the defrag alias fix,
// the jitter pattern, the resolution-scale check) used to know only the Epic build. Their Steam Build 12158144
// addresses were found by matching each Epic site's bytes (RIP-relative and branch displacements masked) in the Steam
// exe: every site matched exactly once (the scratch script steam_map.py, notes\Reference\Exe\Exe map.md "Steam build").
// Each patch still checks the expected bytes at its address before touching anything, so an unknown or changed exe is
// never patched. Nothing here writes to the game.

#include <windows.h>

#include <atomic>
#include <cstdint>

namespace renodx::games::detroitbecomehuman::dlss::exe_build {

enum class Build : int { kUnknown = -1, kEpic = 1, kSteam = 2 };

// PE header facts of the two supported exes (also in supported_build.hpp / ultrawide.hpp).
inline constexpr std::uint32_t kEpicTimestamp = 0x64DD157Eu;
inline constexpr std::uint32_t kEpicImageSize = 0x0388F000u;
inline constexpr std::uint32_t kSteamTimestamp = 0x64DD1BF3u;  // Steam Build 12158144
inline constexpr std::uint32_t kSteamImageSize = 0x038C1000u;

inline std::atomic<int> g_build{0};  // 0 not checked yet

[[nodiscard]] inline Build Detect() {
  const int cached = g_build.load(std::memory_order_acquire);
  if (cached != 0) return static_cast<Build>(cached);
  Build build = Build::kUnknown;
  const auto* module = reinterpret_cast<const std::uint8_t*>(GetModuleHandleW(nullptr));
  if (module != nullptr) {
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
    if (dos->e_magic == IMAGE_DOS_SIGNATURE) {
      const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(module + dos->e_lfanew);
      if (nt->Signature == IMAGE_NT_SIGNATURE) {
        const std::uint32_t stamp = nt->FileHeader.TimeDateStamp;
        const std::uint32_t size = nt->OptionalHeader.SizeOfImage;
        if (stamp == kEpicTimestamp && size == kEpicImageSize) build = Build::kEpic;
        if (stamp == kSteamTimestamp && size == kSteamImageSize) build = Build::kSteam;
      }
    }
  }
  g_build.store(static_cast<int>(build), std::memory_order_release);
  return build;
}

[[nodiscard]] inline const char* Name(Build build) {
  switch (build) {
    case Build::kEpic: return "Epic build";
    case Build::kSteam: return "Steam Build 12158144";
    default: return "an unknown exe";
  }
}

// One address per build (0 = none).
struct Rva {
  std::uintptr_t epic = 0u;
  std::uintptr_t steam = 0u;
  [[nodiscard]] std::uintptr_t Get(Build build) const {
    return build == Build::kEpic ? epic : (build == Build::kSteam ? steam : 0u);
  }
  [[nodiscard]] std::uintptr_t Get() const { return Get(Detect()); }
};

}  // namespace renodx::games::detroitbecomehuman::dlss::exe_build
