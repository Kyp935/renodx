/*
 * SPDX-License-Identifier: MIT
 */

#pragma once

// Beyond-Ultra game settings (effects add-on; every setting Off = "Game" by default).
//
// Detroit keeps a table of values per graphics option and quality level (Low, Medium, High,
// Ultra), built once at startup (FUN_14015cd00 in the Epic exe; see tools\ghidra-work and
// NEXT-AGENT-PROMPT-15.md "Beyond Ultra"). Each level is a row of 5 floats, the four rows of an
// option 32 bytes apart on the heap. Whenever the game applies its options (at startup and at
// every main menu <-> game transition), FUN_14015e600 reads the row of the chosen level and
// writes the values into its settings block:
//   SHADOW_QUALITY      [1] x 8192, x 5792 (shadow map sizes), [2] x 2048 (+1.5 GB at 2x, 3440x1440)
//   MODEL_QUALITY       [0] = LOD distance factor (0.8 / 1 / 1.5 / 2)
//   TEXTURE_QUALITY     [4] = texture streaming memory, MB (1024 / 1512 / 2048 / 2560)
//   VOLUMETRIC_LIGHTING [0] = volumetric grid cell size, pixels (12 / 10 / 8 / 8; smaller = finer)
// This file only changes the Ultra row of those options, in place, after finding all four rows
// of each by their exact stock values (so another game version is left alone). No hooks, no code
// patches; the game picks the values up the next time it applies its options.
// Reads and writes go through ReadProcessMemory / WriteProcessMemory on this process, so memory
// the game frees in the meantime makes them fail instead of crashing.

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <include/reshade.hpp>

namespace renodx::games::detroitbecomehuman::quality_table {

using Row = std::array<float, 5>;
using Rows = std::array<Row, 4>;  // Low, Medium, High, Ultra

enum Option : int { kShadow = 0, kModel = 1, kTexture = 2, kVolumetric = 3, kOptionCount = 4 };

inline constexpr std::array<Rows, kOptionCount> kStock = {{
    {{{0.f, 0.8f, 1.f, 0.f, 0.f}, {0.f, 1.f, 1.f, 0.f, 0.f}, {1.f, 1.2f, 2.f, 0.f, 0.f}, {1.f, 1.4f, 4.f, 0.f, 0.f}}},
    {{{0.8f, 30.f, 0.f, 0.f, 0.f}, {1.f, 20.f, 0.f, 0.f, 0.f}, {1.5f, 15.f, 0.f, 0.f, 0.f}, {2.f, 10.f, 0.f, 0.f, 0.f}}},
    {{{0.f, 4.f, 256.f, 256.f, 1024.f},
      {1.f, 2.f, 1024.f, 1024.f, 1512.f},
      {2.f, 1.f, 2147483648.f, 2147483648.f, 2048.f},
      {2.f, 1.f, 2147483648.f, 2147483648.f, 2560.f}}},
    {{{12.f, 1.f, 0.f, 0.f, 0.f}, {10.f, 1.f, 0.f, 0.f, 0.f}, {8.f, 1.f, 0.f, 0.f, 0.f}, {8.f, 0.f, 0.f, 0.f, 0.f}}},
}};
inline constexpr std::array<const char*, kOptionCount> kNames = {
    "shadows", "model detail", "texture memory", "volumetric lighting"};
inline constexpr std::uintptr_t kRowStride = 32u;

// Settings (written by the add-on's settings, read by the worker).
inline std::atomic<int> g_shadow{0};      // 0 Game, 1 = 1.5x, 2 = 2x
inline std::atomic<int> g_model{0};       // 0 Game, 1 = 1.5x, 2 = 2x
inline std::atomic<int> g_texture{0};     // 0 Game (2.5 GB), 1 = 3 GB, 2 = 4 GB, 3 = 6 GB
inline std::atomic<int> g_volumetric{0};  // 0 Game (8), 1 = 6, 2 = 4

// The Ultra row for an option at a setting (0 = Game: the stock row).
[[nodiscard]] inline Row UltraFor(int option, int s) {
  Row row = kStock[option][3];
  switch (option) {
    case kShadow: {
      const float f = s == 2 ? 2.f : (s == 1 ? 1.5f : 1.f);
      row[1] *= f;  // 1.4 x 2 x 5792 = 16217 texels, under the 16384 limit of every GPU
      row[2] *= f;
      break;
    }
    case kModel: {
      row[0] *= s == 2 ? 2.f : (s == 1 ? 1.5f : 1.f);
      break;
    }
    case kTexture: {
      row[4] = s == 3 ? 6144.f : (s == 2 ? 4096.f : (s == 1 ? 3072.f : row[4]));
      break;
    }
    case kVolumetric: {
      row[0] = s == 2 ? 4.f : (s == 1 ? 6.f : row[0]);
      break;
    }
    default:
      break;
  }
  return row;
}

inline constexpr std::array<int, kOptionCount> kSettingCounts = {3, 3, 4, 3};

[[nodiscard]] inline int SettingOf(int option) {
  switch (option) {
    case kShadow: return g_shadow.load(std::memory_order_relaxed);
    case kModel: return g_model.load(std::memory_order_relaxed);
    case kTexture: return g_texture.load(std::memory_order_relaxed);
    case kVolumetric: return g_volumetric.load(std::memory_order_relaxed);
    default: return 0;
  }
}

[[nodiscard]] inline Row WantedUltra(int option) { return UltraFor(option, SettingOf(option)); }

// Dec 5 2026 code review (Dec 2 item 30): the Ultra row is written only while it holds the game's stock values or a
// row DGI itself writes for one of the settings, so memory that merely starts like the table is never overwritten.
[[nodiscard]] inline bool IsKnownUltra(int option, const std::uint8_t* at) {
  for (int s = 0; s < kSettingCounts[option]; ++s) {
    const Row row = UltraFor(option, s);
    if (std::memcmp(at, row.data(), sizeof(Row)) == 0) return true;
  }
  return false;
}

[[nodiscard]] inline bool AnyOn() {
  return g_shadow.load(std::memory_order_relaxed) != 0 || g_model.load(std::memory_order_relaxed) != 0
         || g_texture.load(std::memory_order_relaxed) != 0 || g_volumetric.load(std::memory_order_relaxed) != 0;
}

namespace internal {

inline std::mutex g_mutex;
inline std::array<std::uintptr_t, kOptionCount> g_low_row{};  // address of each option's Low row; 0 = not found
inline std::atomic<bool> g_worker_running{false};
inline std::atomic<std::uint32_t> g_generation{0u};  // bumped by every settings change
inline std::string g_status = "Off";

[[nodiscard]] inline bool ReadSelf(std::uintptr_t address, void* out, std::size_t size) {
  SIZE_T done = 0;
  return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(address), out, size, &done) != FALSE
         && done == size;
}

[[nodiscard]] inline bool WriteSelf(std::uintptr_t address, const void* data, std::size_t size) {
  SIZE_T done = 0;
  return WriteProcessMemory(GetCurrentProcess(), reinterpret_cast<LPVOID>(address), data, size, &done) != FALSE
         && done == size;
}

[[nodiscard]] inline bool RowEquals(const std::uint8_t* at, const Row& row) {
  return std::memcmp(at, row.data(), sizeof(Row)) == 0;
}

// The Low, Medium and High rows at `low` still hold the stock values (the Ultra row is ours).
[[nodiscard]] inline bool StillThere(int option, std::uintptr_t low) {
  std::array<std::uint8_t, kRowStride * 3u> buffer{};
  if (!ReadSelf(low, buffer.data(), buffer.size())) return false;
  for (int level = 0; level < 3; ++level) {
    if (!RowEquals(buffer.data() + level * kRowStride, kStock[option][level])) return false;
  }
  return true;
}

// One pass over committed, private, read-write memory, 1 MB at a time. Fills g_low_row for
// every option found (all three lower rows must match; the Ultra row may already be ours).
inline void Search() {
  std::array<std::uint32_t, kOptionCount> key{};  // the Low row's second float, as bits
  for (int o = 0; o < kOptionCount; ++o) std::memcpy(&key[o], &kStock[o][0][1], 4);
  std::vector<std::uint8_t> buffer(1u << 20);
  constexpr std::size_t kOverlap = kRowStride * 3u + sizeof(Row);  // Low, Medium, High and the Ultra row's values
  std::array<std::uintptr_t, kOptionCount> found{};
  int remaining = kOptionCount;
  SYSTEM_INFO info{};
  GetSystemInfo(&info);
  auto address = reinterpret_cast<std::uintptr_t>(info.lpMinimumApplicationAddress);
  const auto end = reinterpret_cast<std::uintptr_t>(info.lpMaximumApplicationAddress);
  MEMORY_BASIC_INFORMATION mbi{};
  while (address < end && remaining > 0
         && VirtualQuery(reinterpret_cast<LPCVOID>(address), &mbi, sizeof(mbi)) == sizeof(mbi)) {
    const auto base = reinterpret_cast<std::uintptr_t>(mbi.BaseAddress);
    const std::uintptr_t region_end = base + mbi.RegionSize;
    if (mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE && mbi.Protect == PAGE_READWRITE) {
      for (std::uintptr_t chunk = base; chunk < region_end && remaining > 0;) {
        const std::size_t size = static_cast<std::size_t>(std::min<std::uintptr_t>(buffer.size(), region_end - chunk));
        if (size >= kOverlap && ReadSelf(chunk, buffer.data(), size)) {
          for (std::size_t i = 0; i + kOverlap <= size; i += 16u) {
            std::uint32_t word;
            std::memcpy(&word, buffer.data() + i + 4u, 4u);
            for (int o = 0; o < kOptionCount; ++o) {
              if (found[o] != 0u || word != key[o]) continue;
              const std::uint8_t* at = buffer.data() + i;
              if (RowEquals(at, kStock[o][0]) && RowEquals(at + kRowStride, kStock[o][1])
                  && RowEquals(at + kRowStride * 2u, kStock[o][2]) && IsKnownUltra(o, at + kRowStride * 3u)) {
                found[o] = chunk + i;
                --remaining;
              }
            }
          }
        }
        if (size <= kOverlap) break;
        chunk += size - kOverlap;  // rows that straddle two chunks are seen in the next one
      }
    }
    address = region_end;
  }
  const std::lock_guard lock(g_mutex);
  for (int o = 0; o < kOptionCount; ++o) {
    if (found[o] != 0u) g_low_row[o] = found[o];
  }
}

// Writes every found option's Ultra row (the wanted values, or the stock ones for "Game").
// Returns the number of options written; forgets rows that are gone.
inline int Apply(std::string* report) {
  const std::lock_guard lock(g_mutex);
  int written = 0;
  for (int o = 0; o < kOptionCount; ++o) {
    const std::uintptr_t low = g_low_row[o];
    if (low == 0u) continue;
    if (!StillThere(o, low)) {
      g_low_row[o] = 0u;
      continue;
    }
    const Row want = WantedUltra(o);
    Row have{};
    if (!ReadSelf(low + kRowStride * 3u, have.data(), sizeof(Row))) continue;
    if (!IsKnownUltra(o, reinterpret_cast<const std::uint8_t*>(have.data()))) {  // someone else's values now: leave them, forget the place
      g_low_row[o] = 0u;
      continue;
    }
    if (std::memcmp(have.data(), want.data(), sizeof(Row)) != 0
        && !WriteSelf(low + kRowStride * 3u, want.data(), sizeof(Row))) {
      continue;
    }
    ++written;
    if (report != nullptr && want != kStock[o][3]) {
      if (!report->empty()) *report += ", ";
      *report += kNames[o];
    }
  }
  return written;
}

[[nodiscard]] inline bool AllFound() {
  const std::lock_guard lock(g_mutex);
  for (const auto row : g_low_row) {
    if (row == 0u) return false;
  }
  return true;
}

[[nodiscard]] inline bool AnyFound() {
  const std::lock_guard lock(g_mutex);
  for (const auto row : g_low_row) {
    if (row != 0u) return true;
  }
  return false;
}

inline void SetStatus(std::string text) {
  const std::lock_guard lock(g_mutex);
  if (text != g_status) {
    reshade::log::message(reshade::log::level::info, std::format("Detroit quality table: {}", text).c_str());
    g_status = std::move(text);
  }
}

// Searches, then applies; then re-applies after each settings change until none is pending.
// Ends when nothing is left to do. The game builds the whole table in one go (FUN_14015cd00), so
// a search that finds any of it is the last one; only while nothing is found yet (the add-on
// loaded before the table was built) it searches again every 3 s, for up to 2 minutes.
// Dec 10 2026 review: on an exe where the table is never found, every search read all of the game's writable memory
// (several GB) every 3 s, 40 times, and again after each settings change. Now the waits grow (3, 6, 12, 24, 24 ... s)
// over the same ~2 minutes, and once a session's search window ran out, a later settings change searches only once.
inline std::atomic<bool> g_search_gave_up{false};

inline void Worker() {
  const auto started = std::chrono::steady_clock::now();
  const bool gave_up_before = g_search_gave_up.load(std::memory_order_acquire);
  std::uint32_t wait_seconds = 3u;
  for (int attempt = 0; attempt < 40; ++attempt) {
    if (!AllFound()) Search();
    if (AnyFound() || !AnyOn()) break;
    if (gave_up_before || std::chrono::steady_clock::now() - started > std::chrono::seconds(120)) {
      g_search_gave_up.store(true, std::memory_order_release);
      break;
    }
    SetStatus("Looking for the game's quality table");
    std::this_thread::sleep_for(std::chrono::seconds(wait_seconds));
    wait_seconds = std::min(wait_seconds * 2u, 24u);
  }
  std::uint32_t applied_generation = ~0u;
  while (true) {
    const std::uint32_t generation = g_generation.load(std::memory_order_acquire);
    if (generation == applied_generation) break;
    std::string changed;
    const int written = Apply(&changed);
    applied_generation = generation;
    if (written == 0) {
      SetStatus(AnyOn() ? "Not found (another game version?); nothing changed" : "Off");
    } else if (changed.empty()) {
      SetStatus("Off (the game's own values are back)");
    } else {
      SetStatus(std::format("Set ({}); takes effect when the game next loads (main menu, then Continue)",
                            changed));
    }
  }
  g_worker_running.store(false, std::memory_order_release);
  // A change that arrived while finishing: start again.
  if (g_generation.load(std::memory_order_acquire) != applied_generation) {
    bool expected = false;
    if (g_worker_running.compare_exchange_strong(expected, true)) std::thread(Worker).detach();
  }
}

}  // namespace internal

// Call after any of the four settings changes (and once at startup). Does nothing while every
// setting is "Game" and nothing was changed before.
inline void OnSettingsChanged() {
  internal::g_generation.fetch_add(1u, std::memory_order_acq_rel);
  bool touched_before = false;
  {
    const std::lock_guard lock(internal::g_mutex);
    for (const auto row : internal::g_low_row) touched_before |= row != 0u;
  }
  if (!AnyOn() && !touched_before) return;
  bool expected = false;
  if (internal::g_worker_running.compare_exchange_strong(expected, true)) {
    std::thread(internal::Worker).detach();
  }
}

[[nodiscard]] inline std::string StatusText() {
  const std::lock_guard lock(internal::g_mutex);
  return internal::g_status;
}

}  // namespace renodx::games::detroitbecomehuman::quality_table
